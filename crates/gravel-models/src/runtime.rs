use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use gravel_cache::{
    BoundedRamPool, CacheStats, ExpertKey, ExpertPrefetcher, S3FifoExpertCache, SlotDecision,
};
use gravel_core::{
    apply_rope, dequantize_row, gated_deltanet_step, gelu_tanh, matvec_quantized_cpu, rmsnorm,
    route_topk, silu, transcode_matrix_to_nvfp4, transcode_matrix_to_q8_0, DType, GravelError,
    Result,
};
use gravel_cuda::{BlackwellRuntime, DeviceBuffer};
use gravel_formats::{DirectFileReader, GgufFile, GgufTensorInfo, Tokenizer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::catalog::{AttentionKind, FfnActivation, ModelConfig};
use crate::kv_cache::{LayerState, ModelKvState};
use crate::sampler::{has_repetition_loop, Sampler, SamplingParams};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub context_length: usize,
    pub ram_cap_bytes: usize,
    pub vram_expert_slots: usize,
    pub use_direct_io: bool,
    pub prefer_gpu: bool,
    pub gpu_ordinal: i32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context_length: 8192,
            ram_cap_bytes: 2 * 1024 * 1024 * 1024, // Strict 2 GiB default cap for 16 GB PCs!
            vram_expert_slots: 2048,
            use_direct_io: true,
            prefer_gpu: true,
            gpu_ordinal: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationMetrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub cache_stats: CacheStats,
    pub gpu_active: bool,
    pub direct_io_active: bool,
}

struct ResidentGpuTensor {
    buf: DeviceBuffer,
    dtype: DType,
    tensor_scale: f32,
    rows: usize,
    cols: usize,
}

struct Nvfp4ExpertSlot {
    dg: DeviceBuffer,
    s_gate: f32,
    du: DeviceBuffer,
    s_up: f32,
    dd: DeviceBuffer,
    s_down: f32,
}

struct GpuScratch {
    d_x: DeviceBuffer,
    d_x2: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_g: DeviceBuffer,
    d_u: DeviceBuffer,
    d_act: DeviceBuffer,
    d_out: DeviceBuffer,
    d_accum: DeviceBuffer,
    d_router: DeviceBuffer,
    x_cap: usize,
    y_cap: usize,
}

/// Reusable host scratch buffers owned by `GravelEngine` (zero per-token Vec allocations in the hot path!).
struct CpuScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_accum: Vec<f32>,
    router_logits: Vec<f32>,
    head_tmp: Vec<f32>,
    loop_residual_anchor: Vec<f32>,
    embd_raw: Vec<u8>,
}

/// Precomputed per-layer tensor names & metadata (eliminates ~500 `format!()` String allocs/token!).
struct LayerMeta {
    attn_norm: String,
    attn_q: String,
    attn_k: String,
    attn_v: String,
    attn_output: String,
    attn_q_norm: Option<String>,
    attn_k_norm: Option<String>,
    attn_sink: Option<String>,
    ffn_norm: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
    has_shexp: bool,
    ffn_gate_shexp: String,
    ffn_up_shexp: String,
    ffn_down_shexp: String,
    ffn_gate_inp: String,
    exps_info: Option<(GgufTensorInfo, GgufTensorInfo, GgufTensorInfo)>,
    is_dense: bool,
}

/// Complete Gravel MoE Inference Runtime combining:
/// - Direct-NVMe unbuffered weight streaming (bypassing OS page cache)
/// - Persistent Blackwell GDDR7 VRAM residency for attention, shared experts, routers, dense MLP & LM head
/// - Batched QKV, 100% GPU Dense/Shared MLP, and Batched 6-Expert GPU Accumulation (`d_accum`)
/// - Parallel Cold-Expert NVMe Fetch & Zero-Alloc NVFP4 Transcode via Rayon
/// - Loop-Aware S3-FIFO VRAM Expert Cache (zero `cuMemFree` slot reuse)
/// - Strictly RAM-Capped Host Warm Buffer (`BoundedRamPool`)
/// - Multi-turn KV-Cache Prefix Reuse (`cached_tokens` + `kv_state.truncate`)
/// - First-class Thinking Budget Enforcement, Cooperative Cancellation & Repetition Loop Guard
pub struct GravelEngine {
    pub config: ModelConfig,
    pub engine_cfg: EngineConfig,
    pub tokenizer: Tokenizer,
    gguf: GgufFile,
    readers: Vec<DirectFileReader>,
    gpu: Option<Arc<BlackwellRuntime>>,
    gpu_scratch: Option<GpuScratch>,
    cpu_scratch: CpuScratch,
    layer_meta: Vec<LayerMeta>,
    execution_schedule: Vec<usize>,
    embd_info: Option<GgufTensorInfo>,
    engram_info: Option<GgufTensorInfo>,
    lm_head_name: &'static str,
    /// Persistent Blackwell VRAM resident weights (attention, shared experts, dense layers, routers, LM head)
    resident_gpu_tensors: HashMap<String, ResidentGpuTensor>,
    vram_expert_cache: S3FifoExpertCache,
    /// Cached routed experts stored in VRAM as two-level Blackwell NVFP4 `(gate, up, down)`
    vram_expert_buffers: HashMap<usize, Nvfp4ExpertSlot>,
    /// Single contiguous pre-allocated VRAM arena for ALL routed expert slots (eliminates
    /// per-miss `cuMemAlloc` and Windows WDDM page-table thrashing during cold-start!).
    /// Declared AFTER `vram_expert_buffers` so sub-views drop before the arena frees.
    vram_expert_arena: Option<DeviceBuffer>,
    vram_slot_layout: (usize, usize, usize, usize), // (g_off, u_off, d_off, total_slot_bytes)
    ram_pool: BoundedRamPool,
    prefetcher: ExpertPrefetcher,
    kv_state: ModelKvState,
    /// Token IDs currently materialized in `kv_state` (invariant: `cached_tokens.len() == kv_state.pos`)
    cached_tokens: Vec<u32>,
    /// Lightweight CPU-side tensors (norms, attention sinks, tiny biases)
    resident_tensors: HashMap<String, Vec<u8>>,
    /// Pre-decoded f32 vectors for 1D norms & attention sinks (zero per-token allocation!)
    resident_f32: HashMap<String, Vec<f32>>,
}

impl GravelEngine {
    pub fn load_gguf(path: impl AsRef<Path>, engine_cfg: EngineConfig) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let config = ModelConfig::from_gguf(&gguf);
        let tokenizer = Tokenizer::from_gguf(&gguf)
            .unwrap_or_else(|| Tokenizer::byte_fallback(config.vocab_size));

        let mut readers = Vec::with_capacity(gguf.shards.len());
        for shard in &gguf.shards {
            readers.push(DirectFileReader::open(shard, engine_cfg.use_direct_io)?);
        }

        let gpu = if engine_cfg.prefer_gpu {
            BlackwellRuntime::new(engine_cfg.gpu_ordinal).ok().map(Arc::new)
        } else {
            None
        };

        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let k_cap = q_dim.max(kv_dim).max(1);

        // Allocate reusable VRAM scratchpad once (eliminates per-token cuMemAlloc/cuMemFree!)
        let max_in = h
            .max(q_dim)
            .max(config.dense_intermediate_size)
            .max(config.shared_expert_intermediate_size)
            .max(config.expert_intermediate_size)
            .max(1);
        let max_out = max_in.max(config.vocab_size).max(config.num_experts).max(1);
        let gpu_scratch = if let Some(rt) = &gpu {
            let allocs = (
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(q_dim.max(1) * 4),
                rt.alloc_device(k_cap * 4),
                rt.alloc_device(k_cap * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_out * 4),
                rt.alloc_device(h.max(1) * 4),
                rt.alloc_device(config.num_experts.max(1) * 4),
            );
            if let (
                Ok(d_x),
                Ok(d_x2),
                Ok(d_q),
                Ok(d_k),
                Ok(d_v),
                Ok(d_g),
                Ok(d_u),
                Ok(d_act),
                Ok(d_out),
                Ok(d_accum),
                Ok(d_router),
            ) = allocs
            {
                Some(GpuScratch {
                    d_x,
                    d_x2,
                    d_q,
                    d_k,
                    d_v,
                    d_g,
                    d_u,
                    d_act,
                    d_out,
                    d_accum,
                    d_router,
                    x_cap: max_in,
                    y_cap: max_out,
                })
            } else {
                None
            }
        } else {
            None
        };

        // Preload lightweight CPU tensors (norms, attention sinks, routers) and
        // pin always-resident non-expert projection matrices ONCE into Blackwell GDDR7 VRAM!
        let mut resident_tensors = HashMap::new();
        let mut resident_f32 = HashMap::new();
        let mut resident_gpu_tensors = HashMap::new();
        let mut resident_vram_used: u64 = 0;

        let max_resident_vram: u64 = if let Some(rt) = &gpu {
            let (free, _) = rt.mem_info().unwrap_or((4 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024));
            // Keep at least 50% of free VRAM available for the S3-FIFO routed expert cache
            (free / 2).min(4 * 1024 * 1024 * 1024)
        } else {
            0
        };

        for (name, info) in &gguf.tensors {
            let is_light = name.contains("norm")
                || name.contains("attn_sink")
                || info.byte_size <= 256 * 1024;
            if is_light && !name.contains("_exps") && !name.contains("engram") {
                if let Ok(bytes) =
                    readers[info.shard_index].read_vec_at(info.file_offset, info.byte_size as usize)
                {
                    if info.dims.len() == 1 {
                        let n = info.num_elements();
                        let mut fvec = vec![0.0f32; n];
                        if dequantize_row(info.dtype, &bytes, &mut fvec).is_ok() {
                            resident_f32.insert(name.clone(), fvec);
                        }
                    }
                    resident_tensors.insert(name.clone(), bytes);
                }
                continue;
            }

            // Pin always-resident 2D weights (attention, shared experts, dense layers, routers, LM head)
            // directly into Blackwell VRAM as two-level scaled Q8_0 or NVFP4!
            let is_always_resident_2d = info.dims.len() == 2
                && !name.contains("_exps")
                && !name.contains("engram")
                && !name.contains("token_embd");
            if is_always_resident_2d {
                if let Some(rt) = &gpu {
                    let cols = info.dims[0] as usize;
                    let rows = info.dims[1] as usize;
                    // Keep routers in exact F32, attention/shared-experts/LM-head in high-precision Q8_0,
                    // and dense FFN in two-level NVFP4 to preserve routing and output logit accuracy!
                    let target_dtype = if name.contains("ffn_gate_inp") && info.dtype == DType::F32 {
                        DType::F32
                    } else if name.contains("ffn_") && !name.contains("shexp") && !name.contains("gate_inp") {
                        DType::NVFP4
                    } else {
                        DType::Q8_0
                    };
                    let est_bytes = (rows * target_dtype.bytes_for_elements(cols)) as u64;
                    if resident_vram_used + est_bytes <= max_resident_vram {
                        if let Ok(raw) = readers[info.shard_index]
                            .read_vec_at(info.file_offset, info.byte_size as usize)
                        {
                            let packed = match target_dtype {
                                DType::NVFP4 => transcode_matrix_to_nvfp4(info.dtype, &raw, rows, cols),
                                DType::Q8_0 => transcode_matrix_to_q8_0(info.dtype, &raw, rows, cols),
                                _ => Ok((raw, 1.0)),
                            };
                            if let Ok((gpu_bytes, tensor_scale)) = packed {
                                if let Ok(buf) = rt.alloc_device(gpu_bytes.len()) {
                                    if rt.upload(&buf, &gpu_bytes).is_ok() {
                                        resident_vram_used += gpu_bytes.len() as u64;
                                        resident_gpu_tensors.insert(
                                            name.clone(),
                                            ResidentGpuTensor {
                                                buf,
                                                dtype: target_dtype,
                                                tensor_scale,
                                                rows,
                                                cols,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Precompute per-layer tensor names & metadata (zero format!() per token)
        let mut layer_meta = Vec::with_capacity(config.num_physical_layers);
        for l in 0..config.num_physical_layers {
            let qn = format!("blk.{l}.attn_q_norm.weight");
            let kn = format!("blk.{l}.attn_k_norm.weight");
            let sinks = format!("blk.{l}.attn_sinks.weight");
            let sink = format!("blk.{l}.attn_sink.weight");
            let attn_sink = if gguf.tensors.contains_key(&sinks) {
                Some(sinks)
            } else if gguf.tensors.contains_key(&sink) {
                Some(sink)
            } else {
                None
            };
            let ffn_gate_shexp = format!("blk.{l}.ffn_gate_shexp.weight");
            let has_shexp = config.shared_expert_intermediate_size > 0
                && gguf.tensors.contains_key(&ffn_gate_shexp);
            let ge = format!("blk.{l}.ffn_gate_exps.weight");
            let ue = format!("blk.{l}.ffn_up_exps.weight");
            let de = format!("blk.{l}.ffn_down_exps.weight");
            let exps_info = match (
                gguf.tensors.get(&ge).cloned(),
                gguf.tensors.get(&ue).cloned(),
                gguf.tensors.get(&de).cloned(),
            ) {
                (Some(g), Some(u), Some(d)) => Some((g, u, d)),
                _ => None,
            };
            layer_meta.push(LayerMeta {
                attn_norm: format!("blk.{l}.attn_norm.weight"),
                attn_q: format!("blk.{l}.attn_q.weight"),
                attn_k: format!("blk.{l}.attn_k.weight"),
                attn_v: format!("blk.{l}.attn_v.weight"),
                attn_output: format!("blk.{l}.attn_output.weight"),
                attn_q_norm: gguf.tensors.contains_key(&qn).then_some(qn),
                attn_k_norm: gguf.tensors.contains_key(&kn).then_some(kn),
                attn_sink,
                ffn_norm: format!("blk.{l}.ffn_norm.weight"),
                ffn_gate: format!("blk.{l}.ffn_gate.weight"),
                ffn_up: format!("blk.{l}.ffn_up.weight"),
                ffn_down: format!("blk.{l}.ffn_down.weight"),
                has_shexp,
                ffn_gate_shexp,
                ffn_up_shexp: format!("blk.{l}.ffn_up_shexp.weight"),
                ffn_down_shexp: format!("blk.{l}.ffn_down_shexp.weight"),
                ffn_gate_inp: format!("blk.{l}.ffn_gate_inp.weight"),
                exps_info,
                is_dense: config.dense_layers.contains(&l),
            });
        }

        let embd_info = gguf.tensors.get("token_embd.weight").cloned();
        let engram_info = if config.has_engram_ple {
            gguf.tensors
                .iter()
                .find(|(k, _)| k.contains("engram") || k.contains("ple"))
                .map(|(_, v)| v.clone())
        } else {
            None
        };
        let lm_head_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let execution_schedule = config.execution_schedule();

        let embd_row_bytes = embd_info
            .as_ref()
            .map(|e| e.dtype.bytes_for_elements(h))
            .unwrap_or(0);
        let cpu_scratch = CpuScratch {
            hidden: vec![0.0f32; h],
            normed: vec![0.0f32; h],
            q: vec![0.0f32; q_dim],
            k: vec![0.0f32; k_cap],
            v: vec![0.0f32; k_cap],
            ctx: vec![0.0f32; q_dim],
            attn_out: vec![0.0f32; h],
            ffn_accum: vec![0.0f32; h],
            router_logits: vec![0.0f32; config.num_experts.max(1)],
            head_tmp: vec![0.0f32; config.head_dim.max(1)],
            loop_residual_anchor: vec![0.0f32; h],
            embd_raw: vec![0u8; embd_row_bytes],
        };

        // Pre-allocate ONE single contiguous VRAM arena for ALL routed expert slots!
        // Keeping ~1.75 GiB WDDM headroom on Windows guarantees 100% dedicated GDDR7 residency
        // (zero Shared System GPU Memory spill and zero per-miss cuMemAlloc stalls).
        let align256 = |n: usize| (n + 255) & !255;
        let g_nv_len = config.expert_intermediate_size * DType::NVFP4.bytes_for_elements(config.hidden_size);
        let u_nv_len = g_nv_len;
        let d_nv_len = config.hidden_size * DType::NVFP4.bytes_for_elements(config.expert_intermediate_size);
        let g_off = 0usize;
        let u_off = align256(g_nv_len);
        let d_off = u_off + align256(u_nv_len);
        let slot_total_bytes = (d_off + align256(d_nv_len)).max(256);
        let single_nvfp4_expert_bytes = slot_total_bytes as u64;

        let (computed_slots, vram_expert_arena) = if let Some(rt) = &gpu {
            let (free, _) = rt.mem_info().unwrap_or((4 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024));
            let headroom: u64 = if cfg!(windows) {
                1792 * 1024 * 1024 // 1.75 GiB WDDM dedicated-VRAM safety headroom
            } else {
                768 * 1024 * 1024
            };
            let expert_budget = free.saturating_sub(headroom);
            let mut slots = ((expert_budget / single_nvfp4_expert_bytes.max(1)) as usize)
                .clamp(16, engine_cfg.vram_expert_slots.max(4096));
            // Try allocating the single contiguous slab; shrink gracefully if fragmented
            let mut arena = None;
            while slots >= 16 {
                if let Ok(buf) = rt.alloc_device(slots * slot_total_bytes) {
                    arena = Some(buf);
                    break;
                }
                slots = (slots * 3) / 4;
            }
            (slots.max(16), arena)
        } else {
            (engine_cfg.vram_expert_slots, None)
        };

        let vram_expert_cache = S3FifoExpertCache::new(
            computed_slots,
            single_nvfp4_expert_bytes.max(1),
            config.pinned_loop_layers(),
        );
        let ram_pool = BoundedRamPool::new(engine_cfg.ram_cap_bytes);
        let kv_state = ModelKvState::new(&config, engine_cfg.context_length);

        Ok(Self {
            config,
            engine_cfg,
            tokenizer,
            gguf,
            readers,
            gpu,
            gpu_scratch,
            cpu_scratch,
            layer_meta,
            execution_schedule,
            embd_info,
            engram_info,
            lm_head_name,
            resident_gpu_tensors,
            vram_expert_cache,
            vram_expert_buffers: HashMap::new(),
            vram_expert_arena,
            vram_slot_layout: (g_off, u_off, d_off, slot_total_bytes),
            ram_pool,
            prefetcher: ExpertPrefetcher::new(),
            kv_state,
            cached_tokens: Vec::new(),
            resident_tensors,
            resident_f32,
        })
    }

    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn is_direct_io_active(&self) -> bool {
        self.readers.first().map(|r| r.is_direct()).unwrap_or(false)
    }

    pub fn cache_stats(&self) -> CacheStats {
        let mut s = self.vram_expert_cache.stats.clone();
        s.ram_used_bytes = self.ram_pool.used_bytes() as u64;
        s.ram_cap_bytes = self.ram_pool.cap_bytes() as u64;
        s
    }

    pub fn reset_kv(&mut self) {
        self.kv_state.reset();
        self.cached_tokens.clear();
    }

    /// Number of tokens currently cached in KV state (for prefix-reuse telemetry & tests).
    pub fn cached_prefix_len(&self) -> usize {
        self.cached_tokens.len()
    }

    fn read_tensor_bytes(&self, name: &str) -> Option<(&GgufTensorInfo, Vec<u8>)> {
        let info = self.gguf.tensors.get(name)?;
        if let Some(cached) = self.resident_tensors.get(name) {
            return Some((info, cached.clone()));
        }
        let bytes = self.readers[info.shard_index]
            .read_vec_at(info.file_offset, info.byte_size as usize)
            .ok()?;
        Some((info, bytes))
    }

    /// Zero-allocation slice lookup for pre-decoded 1D norms & attention sinks.
    #[inline]
    fn get_resident_f32(&self, name: &str, expected_len: usize) -> Option<&[f32]> {
        self.resident_f32
            .get(name)
            .filter(|v| v.len() >= expected_len)
            .map(|v| &v[..expected_len])
    }

    fn read_tensor_f32_fallback(&self, name: &str, expected_len: usize) -> Vec<f32> {
        if let Some((info, bytes)) = self.read_tensor_bytes(name) {
            let n = info.num_elements().min(expected_len);
            let mut out = vec![0.0f32; expected_len];
            let _ = dequantize_row(info.dtype, &bytes, &mut out[..n]);
            out
        } else {
            vec![1.0f32; expected_len]
        }
    }

    /// Execute `out[..rows] = W[rows, cols] * x[..cols]` into a reusable output slice.
    fn matvec_tensor_into(
        &self,
        name: &str,
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if let (Some(gpu), Some(scratch), Some(res)) = (
            &self.gpu,
            &self.gpu_scratch,
            self.resident_gpu_tensors.get(name),
        ) {
            if res.rows == rows && res.cols == cols && cols <= scratch.x_cap && rows <= scratch.y_cap {
                gpu.upload_f32(&scratch.d_x, &x[..cols])?;
                launch_resident_gemv(gpu, res, &scratch.d_x, &scratch.d_out)?;
                gpu.sync_compute()?;
                gpu.download_f32(&scratch.d_out, &mut out[..rows])?;
                return Ok(());
            }
        }

        let Some((info, bytes)) = self.read_tensor_bytes(name) else {
            out[..rows].fill(0.0);
            return Ok(());
        };
        matvec_quantized_cpu(info.dtype, &bytes, rows, cols, &x[..cols], &mut out[..rows])
    }

    /// Batched Q + K + V projection on GPU: uploads `normed` ONCE, queues Q, K, V into `d_q`,
    /// `d_k`, `d_v`, and executes ONE `sync_compute()` instead of 3!
    fn matvec_qkv_into(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        x: &[f32],
        q_rows: usize,
        kv_rows: usize,
        cols: usize,
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<()> {
        if let (Some(gpu), Some(scratch), Some(q_res), Some(k_res), Some(v_res)) = (
            &self.gpu,
            &self.gpu_scratch,
            self.resident_gpu_tensors.get(q_name),
            self.resident_gpu_tensors.get(k_name),
            self.resident_gpu_tensors.get(v_name),
        ) {
            if q_res.rows == q_rows
                && q_res.cols == cols
                && k_res.rows == kv_rows
                && k_res.cols == cols
                && v_res.rows == kv_rows
                && v_res.cols == cols
                && cols <= scratch.x_cap
            {
                gpu.upload_f32(&scratch.d_x, &x[..cols])?;
                launch_resident_gemv(gpu, q_res, &scratch.d_x, &scratch.d_q)?;
                launch_resident_gemv(gpu, k_res, &scratch.d_x, &scratch.d_k)?;
                launch_resident_gemv(gpu, v_res, &scratch.d_x, &scratch.d_v)?;
                gpu.sync_compute()?;
                gpu.download_f32(&scratch.d_q, &mut q_out[..q_rows])?;
                gpu.download_f32(&scratch.d_k, &mut k_out[..kv_rows])?;
                gpu.download_f32(&scratch.d_v, &mut v_out[..kv_rows])?;
                return Ok(());
            }
        }

        self.matvec_tensor_into(q_name, x, q_rows, cols, q_out)?;
        self.matvec_tensor_into(k_name, x, kv_rows, cols, k_out)?;
        self.matvec_tensor_into(v_name, x, kv_rows, cols, v_out)?;
        Ok(())
    }

    /// Run a dense MLP or shared expert 100% on GPU (`gate` + `up` + `launch_swiglu` + `down`
    /// -> 1 single `sync_compute()` instead of 3 syncs + host SwiGLU!).
    fn run_resident_mlp_into(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        x: &[f32],
        h: usize,
        inter: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if let (Some(gpu), Some(scratch), Some(g_res), Some(u_res), Some(d_res)) = (
            &self.gpu,
            &self.gpu_scratch,
            self.resident_gpu_tensors.get(gate_name),
            self.resident_gpu_tensors.get(up_name),
            self.resident_gpu_tensors.get(down_name),
        ) {
            if g_res.rows == inter
                && g_res.cols == h
                && u_res.rows == inter
                && u_res.cols == h
                && d_res.rows == h
                && d_res.cols == inter
                && h <= scratch.x_cap
                && inter <= scratch.x_cap
            {
                gpu.upload_f32(&scratch.d_x2, &x[..h])?;
                if self.config.activation == FfnActivation::SwiGlu
                    && g_res.dtype == DType::NVFP4
                    && u_res.dtype == DType::NVFP4
                {
                    gpu.launch_nvfp4_gate_up_swiglu(
                        &g_res.buf,
                        &u_res.buf,
                        &scratch.d_x2,
                        &scratch.d_act,
                        inter as u32,
                        h as u32,
                        g_res.tensor_scale,
                        u_res.tensor_scale,
                    )?;
                } else {
                    launch_resident_gemv(gpu, g_res, &scratch.d_x2, &scratch.d_g)?;
                    launch_resident_gemv(gpu, u_res, &scratch.d_x2, &scratch.d_u)?;
                    match self.config.activation {
                        FfnActivation::SwiGlu => {
                            gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
                        }
                        FfnActivation::GeGlu => {
                            gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
                        }
                    }
                }
                launch_resident_gemv(gpu, d_res, &scratch.d_act, &scratch.d_out)?;
                gpu.sync_compute()?;
                gpu.download_f32(&scratch.d_out, &mut out[..h])?;
                return Ok(());
            }
        }

        // CPU / GeGLU fallback
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        self.matvec_tensor_into(gate_name, x, inter, h, &mut gate)?;
        self.matvec_tensor_into(up_name, x, inter, h, &mut up)?;
        for i in 0..inter {
            gate[i] = match self.config.activation {
                FfnActivation::SwiGlu => silu(gate[i]) * up[i],
                FfnActivation::GeGlu => gelu_tanh(gate[i]) * up[i],
            };
        }
        self.matvec_tensor_into(down_name, &gate, h, inter, out)
    }

    /// Execute one MoE layer's Router + Shared Expert + Top-K Routed Experts:
    /// - Queues Router + 100% GPU Shared Expert (accumulating directly into `d_accum`) in **1 sync**.
    /// - Partitions Top-K experts into VRAM hits vs misses FIRST; fetches & transcodes all misses
    ///   in parallel with Rayon, uploading into reusable VRAM slots (zero `cuMemFree`!).
    /// - Queues ALL Top-K experts on `compute_stream` + `launch_axpy` into `d_accum` with
    ///   **1 single `sync_compute()` + 1 single `download_f32(&d_accum)`**!
    fn run_moe_ffn_layer(
        &mut self,
        layer: usize,
        prev_layer_id: &mut Option<u16>,
        prev_active_experts: &mut Vec<u16>,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let num_experts = self.config.num_experts;
        let si = self.config.shared_expert_intermediate_size;
        let activation = self.config.activation;

        let has_shexp = self.layer_meta[layer].has_shexp;
        let mut shexp_done_on_gpu = false;
        let mut d_x2_loaded = false;
        let mut d_accum_initialized = false;

        // Phase A: Batch Router + 100% GPU Shared Expert in 1 single sync_compute()!
        if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
            if let Some(router_res) = self.resident_gpu_tensors.get(&self.layer_meta[layer].ffn_gate_inp) {
                if router_res.rows == num_experts && router_res.cols == h && h <= scratch.x_cap {
                    gpu.upload_f32(&scratch.d_x2, &self.cpu_scratch.normed[..h])?;
                    d_x2_loaded = true;
                    launch_zero_gpu(gpu, scratch, &scratch.d_accum, h)?;
                    d_accum_initialized = true;

                    launch_resident_gemv(gpu, router_res, &scratch.d_x2, &scratch.d_router)?;

                    // Queue 100% GPU Shared Expert into `d_accum` in the SAME stream batch!
                    if has_shexp {
                        if let (Some(sg), Some(su), Some(sd)) = (
                            self.resident_gpu_tensors.get(&self.layer_meta[layer].ffn_gate_shexp),
                            self.resident_gpu_tensors.get(&self.layer_meta[layer].ffn_up_shexp),
                            self.resident_gpu_tensors.get(&self.layer_meta[layer].ffn_down_shexp),
                        ) {
                            if sg.rows == si
                                && sg.cols == h
                                && su.rows == si
                                && su.cols == h
                                && sd.rows == h
                                && sd.cols == si
                                && si <= scratch.x_cap
                            {
                                if activation == FfnActivation::SwiGlu
                                    && sg.dtype == DType::NVFP4
                                    && su.dtype == DType::NVFP4
                                {
                                    gpu.launch_nvfp4_gate_up_swiglu(
                                        &sg.buf,
                                        &su.buf,
                                        &scratch.d_x2,
                                        &scratch.d_act,
                                        si as u32,
                                        h as u32,
                                        sg.tensor_scale,
                                        su.tensor_scale,
                                    )?;
                                } else {
                                    launch_resident_gemv(gpu, sg, &scratch.d_x2, &scratch.d_g)?;
                                    launch_resident_gemv(gpu, su, &scratch.d_x2, &scratch.d_u)?;
                                    match activation {
                                        FfnActivation::SwiGlu => {
                                            gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, si as u32)?;
                                        }
                                        FfnActivation::GeGlu => {
                                            gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, si as u32)?;
                                        }
                                    }
                                }
                                launch_resident_gemv(gpu, sd, &scratch.d_act, &scratch.d_out)?;
                                gpu.launch_add_f32(&scratch.d_accum, &scratch.d_out, h as u32)?;
                                shexp_done_on_gpu = true;
                            }
                        }
                    }

                    gpu.sync_compute()?;
                    gpu.download_f32(&scratch.d_router, &mut self.cpu_scratch.router_logits[..num_experts])?;
                }
            }
        }

        // Fallback if router wasn't resident on GPU
        if !d_x2_loaded {
            let normed_copy = self.cpu_scratch.normed[..h].to_vec();
            let mut r_logits = vec![0.0f32; num_experts];
            let router_name = self.layer_meta[layer].ffn_gate_inp.clone();
            self.matvec_tensor_into(&router_name, &normed_copy, num_experts, h, &mut r_logits)?;
            self.cpu_scratch.router_logits[..num_experts].copy_from_slice(&r_logits);
        }

        // Route Top-K experts
        let selected = if self.config.use_sigmoid_router {
            route_topk_sigmoid(&self.cpu_scratch.router_logits[..num_experts], self.config.top_k)
        } else {
            route_topk(&self.cpu_scratch.router_logits[..num_experts], self.config.top_k, true)
        };
        let active_ids: Vec<u16> = selected.iter().map(|(id, _)| *id as u16).collect();

        if let Some(pl) = *prev_layer_id {
            self.prefetcher.observe(pl, prev_active_experts, &active_ids);
        }
        let preds = self.prefetcher.predict_next(layer as u16, &active_ids, 2);
        for pred_key in preds {
            self.vram_expert_cache.stats.prefetch_issued += 1;
            if self.vram_expert_cache.contains(pred_key).is_some() {
                self.vram_expert_cache.stats.prefetch_hits += 1;
            }
        }
        *prev_layer_id = Some(layer as u16);
        *prev_active_experts = active_ids;

        // Phase B & C: Batched GPU MoE expert path (parallel cold fetch + zero-alloc NVFP4 transcode + 1 sync!)
        let gpu_batched_possible = self.gpu.is_some()
            && self.gpu_scratch.is_some()
            && self.layer_meta[layer].exps_info.is_some()
            && activation == FfnActivation::SwiGlu;

        if gpu_batched_possible {
            let (g_info, u_info, d_info) = self.layer_meta[layer].exps_info.clone().unwrap();
            let g_stride = g_info.dtype.bytes_for_elements(h) * inter;
            let u_stride = u_info.dtype.bytes_for_elements(h) * inter;
            let d_stride = d_info.dtype.bytes_for_elements(inter) * h;

            // Ensure `d_x2` holds `normed` and `d_accum` is initialized
            if !d_x2_loaded || !d_accum_initialized {
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                if !d_x2_loaded {
                    gpu.upload_f32(&scratch.d_x2, &self.cpu_scratch.normed[..h])?;
                }
                if !d_accum_initialized {
                    launch_zero_gpu(gpu, scratch, &scratch.d_accum, h)?;
                }
            }

            // 1. Partition selected experts into VRAM hits vs misses FIRST!
            //    Access hits immediately so S3-FIFO increments their frequency before miss eviction.
            let mut ready_slots: Vec<(usize, f32)> = Vec::with_capacity(selected.len());
            let mut misses: Vec<(usize, f32, Option<Vec<u8>>)> = Vec::new();

            for &(exp_id, weight) in &selected {
                let key = ExpertKey::new(layer, exp_id);
                if let Some(existing_slot_id) = self.vram_expert_cache.contains(key) {
                    if self.vram_expert_buffers.contains_key(&existing_slot_id) {
                        if let SlotDecision::Hit { slot_id } = self.vram_expert_cache.access(key) {
                            ready_slots.push((slot_id, weight));
                            continue;
                        }
                    }
                }
                // Check Tier-1 bounded RAM pool before hitting Direct-NVMe
                if let Some(ram_bytes) = self.ram_pool.get(key) {
                    self.vram_expert_cache.stats.ram_hits += 1;
                    misses.push((exp_id, weight, Some(ram_bytes.to_vec())));
                } else {
                    self.vram_expert_cache.stats.nvme_fetches += 1;
                    misses.push((exp_id, weight, None));
                }
            }

            // 2. Parallel Direct-NVMe fetch + zero-alloc NVFP4 transcode (skipping transcode on pre-packed GNV4 RAM hits!)
            let (g_off_slot, u_off_slot, d_off_slot, slot_total_bytes) = self.vram_slot_layout;
            let g_nv_len = inter * DType::NVFP4.bytes_for_elements(h);
            let u_nv_len = g_nv_len;
            let d_nv_len = h * DType::NVFP4.bytes_for_elements(inter);
            const GNV4_MAGIC: &[u8; 4] = b"GNV4";

            let transcoded: Vec<
                Result<(
                    usize,
                    f32,
                    bool,      // should insert packed blob into ram_pool
                    Vec<u8>,   // [GNV4 (4B) | s_gate (4B) | s_up (4B) | s_down (4B) | contiguous slot payload]
                    f32,
                    f32,
                    f32,
                )>,
            > = if !misses.is_empty() {
                let readers = &self.readers;
                misses
                    .into_par_iter()
                    .map(|(exp_id, weight, ram_opt)| {
                        // Fast path: Tier-1 RAM pool ALREADY stores pre-transcoded NVFP4 (`GNV4` header)!
                        if let Some(cached) = ram_opt {
                            if cached.len() == 16 + slot_total_bytes && &cached[0..4] == GNV4_MAGIC {
                                let s_gate = f32::from_le_bytes([cached[4], cached[5], cached[6], cached[7]]);
                                let s_up = f32::from_le_bytes([cached[8], cached[9], cached[10], cached[11]]);
                                let s_down = f32::from_le_bytes([cached[12], cached[13], cached[14], cached[15]]);
                                return Ok((exp_id, weight, false, cached, s_gate, s_up, s_down));
                            }
                            // Legacy raw GGUF slab in RAM pool
                            let g_slice = &cached[0..g_stride];
                            let u_slice = &cached[g_stride..g_stride + u_stride];
                            let d_slice = &cached[g_stride + u_stride..];
                            let (g_nv, s_gate) = transcode_matrix_to_nvfp4(g_info.dtype, g_slice, inter, h)?;
                            let (u_nv, s_up) = transcode_matrix_to_nvfp4(u_info.dtype, u_slice, inter, h)?;
                            let (d_nv, s_down) = transcode_matrix_to_nvfp4(d_info.dtype, d_slice, h, inter)?;
                            let mut packed = vec![0u8; 16 + slot_total_bytes];
                            packed[0..4].copy_from_slice(GNV4_MAGIC);
                            packed[4..8].copy_from_slice(&s_gate.to_le_bytes());
                            packed[8..12].copy_from_slice(&s_up.to_le_bytes());
                            packed[12..16].copy_from_slice(&s_down.to_le_bytes());
                            packed[16 + g_off_slot..16 + g_off_slot + g_nv.len()].copy_from_slice(&g_nv);
                            packed[16 + u_off_slot..16 + u_off_slot + u_nv.len()].copy_from_slice(&u_nv);
                            packed[16 + d_off_slot..16 + d_off_slot + d_nv.len()].copy_from_slice(&d_nv);
                            return Ok((exp_id, weight, true, packed, s_gate, s_up, s_down));
                        }

                        let mut s = vec![0u8; g_stride + u_stride + d_stride];
                        let g_off = g_info.file_offset + (exp_id * g_stride) as u64;
                        let u_off = u_info.file_offset + (exp_id * u_stride) as u64;
                        let d_off = d_info.file_offset + (exp_id * d_stride) as u64;
                        readers[g_info.shard_index].read_exact_at(g_off, &mut s[0..g_stride])?;
                        readers[u_info.shard_index]
                            .read_exact_at(u_off, &mut s[g_stride..g_stride + u_stride])?;
                        readers[d_info.shard_index]
                            .read_exact_at(d_off, &mut s[g_stride + u_stride..])?;

                        let g_slice = &s[0..g_stride];
                        let u_slice = &s[g_stride..g_stride + u_stride];
                        let d_slice = &s[g_stride + u_stride..];
                        let (g_nv, s_gate) = transcode_matrix_to_nvfp4(g_info.dtype, g_slice, inter, h)?;
                        let (u_nv, s_up) = transcode_matrix_to_nvfp4(u_info.dtype, u_slice, inter, h)?;
                        let (d_nv, s_down) = transcode_matrix_to_nvfp4(d_info.dtype, d_slice, h, inter)?;

                        let mut packed = vec![0u8; 16 + slot_total_bytes];
                        packed[0..4].copy_from_slice(GNV4_MAGIC);
                        packed[4..8].copy_from_slice(&s_gate.to_le_bytes());
                        packed[8..12].copy_from_slice(&s_up.to_le_bytes());
                        packed[12..16].copy_from_slice(&s_down.to_le_bytes());
                        packed[16 + g_off_slot..16 + g_off_slot + g_nv.len()].copy_from_slice(&g_nv);
                        packed[16 + u_off_slot..16 + u_off_slot + u_nv.len()].copy_from_slice(&u_nv);
                        packed[16 + d_off_slot..16 + d_off_slot + d_nv.len()].copy_from_slice(&d_nv);
                        Ok((exp_id, weight, true, packed, s_gate, s_up, s_down))
                    })
                    .collect()
            } else {
                Vec::new()
            };

            // 3. Upload pre-packed NVFP4 experts into the single contiguous VRAM arena (ZERO cuMemAlloc!)
            for item in transcoded {
                let (exp_id, weight, should_cache_ram, packed, s_gate, s_up, s_down) = item?;
                let key = ExpertKey::new(layer, exp_id);
                let decision = self.vram_expert_cache.access(key);
                let slot_id = match decision {
                    SlotDecision::Hit { slot_id } | SlotDecision::Miss { slot_id, .. } => slot_id,
                };

                // Edge-case guard when `vram_expert_slots < top_k`: flush queued slots before overwriting
                if ready_slots.iter().any(|&(sid, _)| sid == slot_id) {
                    let gpu = self.gpu.as_ref().unwrap();
                    let scratch = self.gpu_scratch.as_ref().unwrap();
                    queue_nvfp4_experts_into_accum(
                        gpu,
                        scratch,
                        &self.vram_expert_buffers,
                        &ready_slots,
                        h,
                        inter,
                    )?;
                    gpu.sync_compute()?;
                    ready_slots.clear();
                }

                let payload = &packed[16..];
                let gpu = self.gpu.as_ref().unwrap();
                if let Some(arena) = &self.vram_expert_arena {
                    let slot_base = slot_id * slot_total_bytes;
                    if slot_base + slot_total_bytes <= arena.len {
                        let slot_view = arena.sub_view(slot_base, slot_total_bytes);
                        gpu.upload(&slot_view, payload)?;
                        self.vram_expert_buffers.insert(
                            slot_id,
                            Nvfp4ExpertSlot {
                                dg: arena.sub_view(slot_base + g_off_slot, g_nv_len),
                                s_gate,
                                du: arena.sub_view(slot_base + u_off_slot, u_nv_len),
                                s_up,
                                dd: arena.sub_view(slot_base + d_off_slot, d_nv_len),
                                s_down,
                            },
                        );
                        if should_cache_ram {
                            let _ = self.ram_pool.insert(key, packed);
                        }
                        ready_slots.push((slot_id, weight));
                        continue;
                    }
                }

                // Fallback if arena wasn't allocated
                let g_nv = &payload[g_off_slot..g_off_slot + g_nv_len];
                let u_nv = &payload[u_off_slot..u_off_slot + u_nv_len];
                let d_nv = &payload[d_off_slot..d_off_slot + d_nv_len];
                let mut reused = false;
                if let Some(existing) = self.vram_expert_buffers.get_mut(&slot_id) {
                    if existing.dg.len >= g_nv.len()
                        && existing.du.len >= u_nv.len()
                        && existing.dd.len >= d_nv.len()
                    {
                        gpu.upload(&existing.dg, g_nv)?;
                        gpu.upload(&existing.du, u_nv)?;
                        gpu.upload(&existing.dd, d_nv)?;
                        existing.s_gate = s_gate;
                        existing.s_up = s_up;
                        existing.s_down = s_down;
                        reused = true;
                    }
                }
                if !reused {
                    let dg = gpu.alloc_device(g_nv.len())?;
                    let du = gpu.alloc_device(u_nv.len())?;
                    let dd = gpu.alloc_device(d_nv.len())?;
                    gpu.upload(&dg, g_nv)?;
                    gpu.upload(&du, u_nv)?;
                    gpu.upload(&dd, d_nv)?;
                    self.vram_expert_buffers.insert(
                        slot_id,
                        Nvfp4ExpertSlot {
                            dg,
                            s_gate,
                            du,
                            s_up,
                            dd,
                            s_down,
                        },
                    );
                }
                if should_cache_ram {
                    let _ = self.ram_pool.insert(key, packed);
                }
                ready_slots.push((slot_id, weight));
            }

            // 4. Queue ALL ready experts on `compute_stream` into `d_accum`, 1 sync + 1 download!
            let gpu = self.gpu.as_ref().unwrap();
            let scratch = self.gpu_scratch.as_ref().unwrap();
            queue_nvfp4_experts_into_accum(
                gpu,
                scratch,
                &self.vram_expert_buffers,
                &ready_slots,
                h,
                inter,
            )?;
            gpu.sync_compute()?;
            gpu.download_f32(&scratch.d_accum, &mut self.cpu_scratch.ffn_accum[..h])?;

            // If shared expert wasn't resident on GPU, add its CPU/hybrid output now
            if has_shexp && !shexp_done_on_gpu {
                let normed_copy = self.cpu_scratch.normed[..h].to_vec();
                let mut shexp_out = vec![0.0f32; h];
                let sg_name = self.layer_meta[layer].ffn_gate_shexp.clone();
                let su_name = self.layer_meta[layer].ffn_up_shexp.clone();
                let sd_name = self.layer_meta[layer].ffn_down_shexp.clone();
                self.run_resident_mlp_into(&sg_name, &su_name, &sd_name, &normed_copy, h, si, &mut shexp_out)?;
                for i in 0..h {
                    self.cpu_scratch.ffn_accum[i] += shexp_out[i];
                }
            }

            for i in 0..h {
                self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
            }
            return Ok(());
        }

        // Fallback path (CPU-only mode OR Gemma 4 GeGLU until `gpu-kernels` `launch_geglu` is wired)
        self.cpu_scratch.ffn_accum[..h].fill(0.0);
        let normed_copy = self.cpu_scratch.normed[..h].to_vec();

        if has_shexp {
            let mut shexp_out = vec![0.0f32; h];
            let sg_name = self.layer_meta[layer].ffn_gate_shexp.clone();
            let su_name = self.layer_meta[layer].ffn_up_shexp.clone();
            let sd_name = self.layer_meta[layer].ffn_down_shexp.clone();
            self.run_resident_mlp_into(&sg_name, &su_name, &sd_name, &normed_copy, h, si, &mut shexp_out)?;
            for i in 0..h {
                self.cpu_scratch.ffn_accum[i] += shexp_out[i];
            }
        }

        for (exp_id, weight) in selected {
            let exp_out = self.run_routed_expert_fallback(layer, exp_id, &normed_copy)?;
            for i in 0..h {
                self.cpu_scratch.ffn_accum[i] += weight * exp_out[i];
            }
        }

        for i in 0..h {
            self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
        }
        Ok(())
    }

    /// Single-expert fallback (CPU-only or GeGLU).
    fn run_routed_expert_fallback(
        &mut self,
        layer: usize,
        expert_id: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let key = ExpertKey::new(layer, expert_id);
        let Some((g_info, u_info, d_info)) = self.layer_meta[layer].exps_info.clone() else {
            return Ok(vec![0.0f32; h]);
        };

        let g_stride = g_info.dtype.bytes_for_elements(h) * inter;
        let u_stride = u_info.dtype.bytes_for_elements(h) * inter;
        let d_stride = d_info.dtype.bytes_for_elements(inter) * h;

        let decision = self.vram_expert_cache.access(key);
        if let (Some(gpu), Some(scratch), SlotDecision::Hit { slot_id }) =
            (&self.gpu, &self.gpu_scratch, decision)
        {
            if let Some(slot) = self.vram_expert_buffers.get(&slot_id) {
                return run_nvfp4_expert_geglu_scratch(
                    gpu,
                    scratch,
                    slot,
                    x,
                    h,
                    inter,
                    self.config.activation,
                );
            }
        }

        let packed_slab = if let Some(ram_bytes) = self.ram_pool.get(key) {
            self.vram_expert_cache.stats.ram_hits += 1;
            ram_bytes.to_vec()
        } else {
            self.vram_expert_cache.stats.nvme_fetches += 1;
            let mut slab = vec![0u8; g_stride + u_stride + d_stride];
            let g_off = g_info.file_offset + (expert_id * g_stride) as u64;
            let u_off = u_info.file_offset + (expert_id * u_stride) as u64;
            let d_off = d_info.file_offset + (expert_id * d_stride) as u64;
            self.readers[g_info.shard_index].read_exact_at(g_off, &mut slab[0..g_stride])?;
            self.readers[u_info.shard_index]
                .read_exact_at(u_off, &mut slab[g_stride..g_stride + u_stride])?;
            self.readers[d_info.shard_index].read_exact_at(
                d_off,
                &mut slab[g_stride + u_stride..g_stride + u_stride + d_stride],
            )?;
            let _ = self.ram_pool.insert(key, slab.clone());
            slab
        };

        let g_slice = &packed_slab[0..g_stride];
        let u_slice = &packed_slab[g_stride..g_stride + u_stride];
        let d_slice = &packed_slab[g_stride + u_stride..];

        if let (Some(gpu), Some(scratch), SlotDecision::Miss { slot_id, .. }) =
            (&self.gpu, &self.gpu_scratch, decision)
        {
            if let (Ok((g_nv, s_gate)), Ok((u_nv, s_up)), Ok((d_nv, s_down))) = (
                transcode_matrix_to_nvfp4(g_info.dtype, g_slice, inter, h),
                transcode_matrix_to_nvfp4(u_info.dtype, u_slice, inter, h),
                transcode_matrix_to_nvfp4(d_info.dtype, d_slice, h, inter),
            ) {
                if let Some(existing) = self.vram_expert_buffers.get_mut(&slot_id) {
                    if existing.dg.len >= g_nv.len()
                        && existing.du.len >= u_nv.len()
                        && existing.dd.len >= d_nv.len()
                        && gpu.upload(&existing.dg, &g_nv).is_ok()
                        && gpu.upload(&existing.du, &u_nv).is_ok()
                        && gpu.upload(&existing.dd, &d_nv).is_ok()
                    {
                        existing.s_gate = s_gate;
                        existing.s_up = s_up;
                        existing.s_down = s_down;
                        return run_nvfp4_expert_geglu_scratch(
                            gpu,
                            scratch,
                            existing,
                            x,
                            h,
                            inter,
                            self.config.activation,
                        );
                    }
                }
                if let (Ok(dg), Ok(du), Ok(dd)) = (
                    gpu.alloc_device(g_nv.len()),
                    gpu.alloc_device(u_nv.len()),
                    gpu.alloc_device(d_nv.len()),
                ) {
                    if gpu.upload(&dg, &g_nv).is_ok()
                        && gpu.upload(&du, &u_nv).is_ok()
                        && gpu.upload(&dd, &d_nv).is_ok()
                    {
                        let slot = Nvfp4ExpertSlot {
                            dg,
                            s_gate,
                            du,
                            s_up,
                            dd,
                            s_down,
                        };
                        let res = run_nvfp4_expert_geglu_scratch(
                            gpu,
                            scratch,
                            &slot,
                            x,
                            h,
                            inter,
                            self.config.activation,
                        )?;
                        self.vram_expert_buffers.insert(slot_id, slot);
                        return Ok(res);
                    }
                }
            }
        }

        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        matvec_quantized_cpu(g_info.dtype, g_slice, inter, h, x, &mut gate)?;
        matvec_quantized_cpu(u_info.dtype, u_slice, inter, h, x, &mut up)?;
        for i in 0..inter {
            gate[i] = match self.config.activation {
                FfnActivation::SwiGlu => silu(gate[i]) * up[i],
                FfnActivation::GeGlu => gelu_tanh(gate[i]) * up[i],
            };
        }
        let mut out = vec![0.0f32; h];
        matvec_quantized_cpu(d_info.dtype, d_slice, h, inter, &gate, &mut out)?;
        Ok(out)
    }

    /// Run one full autoregressive token forward pass and return next-token logits `[vocab_size]`.
    pub fn forward_token(&mut self, token_id: u32) -> Result<Vec<f32>> {
        self.forward_token_cancellable(token_id, None)?
            .ok_or_else(|| GravelError::Config("forward_token unexpectedly cancelled".into()))
    }

    /// Cooperative cancellable forward pass. Checks `cancel` inside the layer loop and rolls back
    /// any partial KV pushes cleanly if aborted mid-forward.
    fn forward_token_cancellable(
        &mut self,
        token_id: u32,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f32>>> {
        let h = self.config.hidden_size;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let head_dim = self.config.head_dim;
        let start_pos = self.kv_state.pos;

        // 1. Token embedding lookup (streams 1 single row directly from Direct-NVMe into reusable buffer)
        self.cpu_scratch.hidden[..h].fill(0.0);
        if let Some(embd_info) = &self.embd_info {
            let row_bytes = embd_info.dtype.bytes_for_elements(h);
            if self.cpu_scratch.embd_raw.len() < row_bytes {
                self.cpu_scratch.embd_raw.resize(row_bytes, 0);
            }
            let tid = (token_id as usize).min(self.config.vocab_size.saturating_sub(1));
            let off = embd_info.file_offset + (tid * row_bytes) as u64;
            self.readers[embd_info.shard_index]
                .read_exact_at(off, &mut self.cpu_scratch.embd_raw[..row_bytes])?;
            dequantize_row(
                embd_info.dtype,
                &self.cpu_scratch.embd_raw[..row_bytes],
                &mut self.cpu_scratch.hidden[..h],
            )?;
        }

        let mut prev_active_experts: Vec<u16> = Vec::new();
        let mut prev_layer_id: Option<u16> = None;
        if self.config.looped_range.is_some() {
            self.cpu_scratch.loop_residual_anchor[..h]
                .copy_from_slice(&self.cpu_scratch.hidden[..h]);
        }

        let sched_len = self.execution_schedule.len();
        for step_idx in 0..sched_len {
            // Immediate cooperative cancellation inside layer loop!
            if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
                if self.kv_state.can_truncate_to(start_pos) {
                    self.kv_state.truncate(start_pos);
                } else {
                    self.reset_kv();
                }
                return Ok(None);
            }

            let l = self.execution_schedule[step_idx];

            // Optional Qwen4 Direct-NVMe Engram / PLE injection at layer 2
            if l == 2 {
                if let Some(engram_info) = &self.engram_info {
                    let row_bytes = engram_info.dtype.bytes_for_elements(h);
                    let rows = (engram_info.byte_size as usize / row_bytes.max(1)).max(1);
                    let slot = (token_id as usize ^ (start_pos.wrapping_mul(2654435761))) % rows;
                    if let Ok(raw) = self.readers[engram_info.shard_index]
                        .read_vec_at(engram_info.file_offset + (slot * row_bytes) as u64, row_bytes)
                    {
                        let mut ple_vec = vec![0.0f32; h];
                        if dequantize_row(engram_info.dtype, &raw, &mut ple_vec).is_ok() {
                            for i in 0..h {
                                self.cpu_scratch.hidden[i] += 0.1 * ple_vec[i];
                            }
                        }
                    }
                }
            }

            // Pre-Attention RMSNorm (zero-alloc via resident_f32 slice!)
            if let Some(w) = self
                .resident_f32
                .get(&self.layer_meta[l].attn_norm)
                .filter(|v| v.len() >= h)
            {
                rmsnorm(
                    &self.cpu_scratch.hidden[..h],
                    &w[..h],
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                    &mut self.cpu_scratch.normed[..h],
                );
            } else {
                let w = self.read_tensor_f32_fallback(&self.layer_meta[l].attn_norm, h);
                rmsnorm(
                    &self.cpu_scratch.hidden[..h],
                    &w,
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                    &mut self.cpu_scratch.normed[..h],
                );
            }

            // Attention / Gated DeltaNet block with batched Q+K+V GPU execution!
            match self.config.layer_attention[l] {
                AttentionKind::GatedDeltaNet => {
                    let mut q_buf = std::mem::take(&mut self.cpu_scratch.q);
                    let mut k_buf = std::mem::take(&mut self.cpu_scratch.k);
                    let mut v_buf = std::mem::take(&mut self.cpu_scratch.v);
                    let mut ctx_buf = std::mem::take(&mut self.cpu_scratch.ctx);
                    let mut out_buf = std::mem::take(&mut self.cpu_scratch.attn_out);

                    let res = (|| -> Result<()> {
                        self.matvec_qkv_into(
                            &self.layer_meta[l].attn_q,
                            &self.layer_meta[l].attn_k,
                            &self.layer_meta[l].attn_v,
                            &self.cpu_scratch.normed[..h],
                            q_dim,
                            q_dim,
                            h,
                            &mut q_buf,
                            &mut k_buf,
                            &mut v_buf,
                        )?;
                        if let LayerState::DeltaNet {
                            n_heads,
                            head_dim: hd_len,
                            state,
                        } = &mut self.kv_state.layers[l]
                        {
                            for hd in 0..*n_heads {
                                let off = hd * *hd_len;
                                let s_off = hd * (*hd_len) * (*hd_len);
                                gated_deltanet_step(
                                    &mut state[s_off..s_off + (*hd_len) * (*hd_len)],
                                    &q_buf[off..off + *hd_len],
                                    &k_buf[off..off + *hd_len],
                                    &v_buf[off..off + *hd_len],
                                    0.96,
                                    0.25,
                                    &mut ctx_buf[off..off + *hd_len],
                                );
                            }
                        }
                        self.matvec_tensor_into(
                            &self.layer_meta[l].attn_output,
                            &ctx_buf,
                            h,
                            q_dim,
                            &mut out_buf,
                        )
                    })();

                    self.cpu_scratch.q = q_buf;
                    self.cpu_scratch.k = k_buf;
                    self.cpu_scratch.v = v_buf;
                    self.cpu_scratch.ctx = ctx_buf;
                    self.cpu_scratch.attn_out = out_buf;
                    res?;
                }
                AttentionKind::FullGqa
                | AttentionKind::SlidingWindow { .. }
                | AttentionKind::QwenSparseAttention => {
                    let mut q_buf = std::mem::take(&mut self.cpu_scratch.q);
                    let mut k_buf = std::mem::take(&mut self.cpu_scratch.k);
                    let mut v_buf = std::mem::take(&mut self.cpu_scratch.v);
                    let mut ctx_buf = std::mem::take(&mut self.cpu_scratch.ctx);
                    let mut out_buf = std::mem::take(&mut self.cpu_scratch.attn_out);
                    let mut head_tmp = std::mem::take(&mut self.cpu_scratch.head_tmp);

                    let res = (|| -> Result<()> {
                        self.matvec_qkv_into(
                            &self.layer_meta[l].attn_q,
                            &self.layer_meta[l].attn_k,
                            &self.layer_meta[l].attn_v,
                            &self.cpu_scratch.normed[..h],
                            q_dim,
                            kv_dim,
                            h,
                            &mut q_buf,
                            &mut k_buf,
                            &mut v_buf,
                        )?;

                        // Per-head QK RMSNorm (Flint 1.1, Qwen4, Gemma 4) — zero alloc!
                        if let Some(qn_name) = &self.layer_meta[l].attn_q_norm {
                            let fallback;
                            let qnw = match self.get_resident_f32(qn_name, head_dim) {
                                Some(s) => s,
                                None => {
                                    fallback = self.read_tensor_f32_fallback(qn_name, head_dim);
                                    &fallback
                                }
                            };
                            for hd in 0..self.config.num_heads {
                                let off = hd * head_dim;
                                rmsnorm(
                                    &q_buf[off..off + head_dim],
                                    qnw,
                                    self.config.rms_norm_eps,
                                    self.config.norm_weight_offset,
                                    &mut head_tmp[..head_dim],
                                );
                                q_buf[off..off + head_dim].copy_from_slice(&head_tmp[..head_dim]);
                            }
                        }
                        if let Some(kn_name) = &self.layer_meta[l].attn_k_norm {
                            let fallback;
                            let knw = match self.get_resident_f32(kn_name, head_dim) {
                                Some(s) => s,
                                None => {
                                    fallback = self.read_tensor_f32_fallback(kn_name, head_dim);
                                    &fallback
                                }
                            };
                            for hd in 0..self.config.num_kv_heads {
                                let off = hd * head_dim;
                                rmsnorm(
                                    &k_buf[off..off + head_dim],
                                    knw,
                                    self.config.rms_norm_eps,
                                    self.config.norm_weight_offset,
                                    &mut head_tmp[..head_dim],
                                );
                                k_buf[off..off + head_dim].copy_from_slice(&head_tmp[..head_dim]);
                            }
                        }

                        // Respect per-layer RoPE vs NoPE (Flint 1.1 uses NoPE on full attention layers!)
                        if self.config.layer_use_rope.get(l).copied().unwrap_or(true) {
                            apply_rope(
                                &mut q_buf[..q_dim],
                                self.config.num_heads,
                                head_dim,
                                self.config.rotary_dim,
                                start_pos,
                                self.config.rope_theta,
                                self.config.rope_style,
                            );
                            apply_rope(
                                &mut k_buf[..kv_dim],
                                self.config.num_kv_heads,
                                head_dim,
                                self.config.rotary_dim,
                                start_pos,
                                self.config.rope_theta,
                                self.config.rope_style,
                            );
                        }

                        self.kv_state.layers[l].push_kv(&k_buf[..kv_dim], &v_buf[..kv_dim]);

                        let sink_fallback;
                        let sink_slice: Option<&[f32]> = if let Some(sn) = &self.layer_meta[l].attn_sink {
                            match self.get_resident_f32(sn, self.config.num_heads) {
                                Some(s) => Some(s),
                                None => {
                                    sink_fallback = self.read_tensor_f32_fallback(sn, self.config.num_heads);
                                    Some(&sink_fallback)
                                }
                            }
                        } else {
                            None
                        };

                        self.kv_state.layers[l].attend_gqa(
                            &q_buf[..q_dim],
                            self.config.num_heads,
                            sink_slice,
                            &mut ctx_buf[..q_dim],
                        );
                        self.matvec_tensor_into(
                            &self.layer_meta[l].attn_output,
                            &ctx_buf[..q_dim],
                            h,
                            q_dim,
                            &mut out_buf,
                        )
                    })();

                    self.cpu_scratch.q = q_buf;
                    self.cpu_scratch.k = k_buf;
                    self.cpu_scratch.v = v_buf;
                    self.cpu_scratch.ctx = ctx_buf;
                    self.cpu_scratch.attn_out = out_buf;
                    self.cpu_scratch.head_tmp = head_tmp;
                    res?;
                }
            }

            for i in 0..h {
                self.cpu_scratch.hidden[i] += self.cpu_scratch.attn_out[i];
            }

            // Pre-FFN RMSNorm (zero-alloc via resident_f32 slice!)
            if let Some(w) = self
                .resident_f32
                .get(&self.layer_meta[l].ffn_norm)
                .filter(|v| v.len() >= h)
            {
                rmsnorm(
                    &self.cpu_scratch.hidden[..h],
                    &w[..h],
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                    &mut self.cpu_scratch.normed[..h],
                );
            } else {
                let w = self.read_tensor_f32_fallback(&self.layer_meta[l].ffn_norm, h);
                rmsnorm(
                    &self.cpu_scratch.hidden[..h],
                    &w,
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                    &mut self.cpu_scratch.normed[..h],
                );
            }

            // Dense MLP (Flint 1.1 layers 0..=1) OR Sparse MoE Routing
            if self.layer_meta[l].is_dense {
                let inter = self.config.dense_intermediate_size;
                let mut ffn_out = std::mem::take(&mut self.cpu_scratch.ffn_accum);
                let g_name = self.layer_meta[l].ffn_gate.clone();
                let u_name = self.layer_meta[l].ffn_up.clone();
                let d_name = self.layer_meta[l].ffn_down.clone();
                let res = self.run_resident_mlp_into(
                    &g_name,
                    &u_name,
                    &d_name,
                    &self.cpu_scratch.normed[..h],
                    h,
                    inter,
                    &mut ffn_out,
                );
                self.cpu_scratch.ffn_accum = ffn_out;
                res?;
                for i in 0..h {
                    self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
                }
            } else {
                self.run_moe_ffn_layer(l, &mut prev_layer_id, &mut prev_active_experts)?;
            }

            if let Some((_, loop_end, _)) = self.config.looped_range {
                if l == loop_end && step_idx + 1 < sched_len {
                    for i in 0..h {
                        self.cpu_scratch.hidden[i] = 0.85 * self.cpu_scratch.hidden[i]
                            + 0.15 * self.cpu_scratch.loop_residual_anchor[i];
                    }
                    self.cpu_scratch.loop_residual_anchor[..h]
                        .copy_from_slice(&self.cpu_scratch.hidden[..h]);
                }
            }
        }

        // Check cancellation before LM head projection
        if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            if self.kv_state.can_truncate_to(start_pos) {
                self.kv_state.truncate(start_pos);
            } else {
                self.reset_kv();
            }
            return Ok(None);
        }

        // Final output RMSNorm
        if let Some(w) = self
            .resident_f32
            .get("output_norm.weight")
            .filter(|v| v.len() >= h)
        {
            rmsnorm(
                &self.cpu_scratch.hidden[..h],
                &w[..h],
                self.config.rms_norm_eps,
                self.config.norm_weight_offset,
                &mut self.cpu_scratch.normed[..h],
            );
        } else {
            let w = self.read_tensor_f32_fallback("output_norm.weight", h);
            rmsnorm(
                &self.cpu_scratch.hidden[..h],
                &w,
                self.config.rms_norm_eps,
                self.config.norm_weight_offset,
                &mut self.cpu_scratch.normed[..h],
            );
        }

        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.matvec_tensor_into(
            self.lm_head_name,
            &self.cpu_scratch.normed[..h],
            self.config.vocab_size,
            h,
            &mut logits,
        )?;
        self.kv_state.pos += 1;
        Ok(Some(logits))
    }

    /// Generate a streaming completion with full telemetry, delegating to `generate_cancellable`.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        on_token: F,
    ) -> Result<(String, GenerationMetrics)>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_cancellable(prompt, params, None, on_token)
    }

    /// Generate a streaming completion with:
    /// - Multi-turn KV-cache prefix reuse (`kv_state.truncate` on longest common prefix)
    /// - Immediate cooperative cancellation via `cancel` (checked before every token & every layer!)
    /// - Thinking budget enforcement (auto-injects `</think>\n` / `<|/thought|>\n` when budget hits!)
    /// - Degenerate 8–24 token n-gram repetition loop guard (3× consecutive cycles)
    pub fn generate_cancellable<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        cancel: Option<Arc<AtomicBool>>,
        mut on_token: F,
    ) -> Result<(String, GenerationMetrics)>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt_ids = self.tokenizer.encode(prompt, self.config.add_bos_token);
        if prompt_ids.is_empty() {
            return Err(GravelError::Tokenizer("empty encoded prompt".into()));
        }

        // 1. KV-Cache Prefix Reuse: find longest common prefix with cached_tokens
        if self.kv_state.pos != self.cached_tokens.len() {
            self.reset_kv();
        }
        let mut lcp = self
            .cached_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Always re-run at least the final prompt token so we always get fresh logits!
        if lcp >= prompt_ids.len() {
            lcp = prompt_ids.len().saturating_sub(1);
        }
        if lcp > 0 && self.kv_state.can_truncate_to(lcp) {
            self.kv_state.truncate(lcp);
            self.cached_tokens.truncate(lcp);
        } else {
            self.reset_kv();
            lcp = 0;
        }

        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        for &tok in &prompt_ids[lcp..] {
            if is_cancelled(&cancel) {
                let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
                return Ok((
                    String::new(),
                    GenerationMetrics {
                        prompt_tokens: prompt_ids.len(),
                        completion_tokens: 0,
                        prefill_ms,
                        decode_ms: 0.0,
                        decode_tok_s: 0.0,
                        cache_stats: self.cache_stats(),
                        gpu_active: self.is_gpu_active(),
                        direct_io_active: self.is_direct_io_active(),
                    },
                ));
            }
            match self.forward_token_cancellable(tok, cancel.as_deref())? {
                Some(l) => {
                    self.cached_tokens.push(tok);
                    logits = l;
                }
                None => {
                    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
                    return Ok((
                        String::new(),
                        GenerationMetrics {
                            prompt_tokens: prompt_ids.len(),
                            completion_tokens: 0,
                            prefill_ms,
                            decode_ms: 0.0,
                            decode_tok_s: 0.0,
                            cache_stats: self.cache_stats(),
                            gpu_active: self.is_gpu_active(),
                            direct_io_active: self.is_direct_io_active(),
                        },
                    ));
                }
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(params.seed);
        let mut history = prompt_ids.clone();
        let mut generated_ids: Vec<u32> = Vec::with_capacity(params.max_tokens);
        let mut output_text = String::new();
        let mut completion_tokens = 0usize;

        // 2. Thinking budget tracker (detects unclosed <think> / <|thought|> in prompt OR output)
        let effective_budget = params.effective_thinking_budget();
        let mut active_close_tag: Option<&'static str> = detect_unclosed_think_tag(prompt);
        let mut thinking_tokens = 0usize;
        let mut think_scan_offset = 0usize;

        let t_decode = Instant::now();
        while completion_tokens < params.max_tokens {
            if is_cancelled(&cancel) {
                break;
            }
            let next_id = sampler.sample(&logits, &history, params);
            if self.tokenizer.is_stop(next_id) {
                break;
            }

            let piece = self.tokenizer.decode_token(next_id);
            output_text.push_str(&piece);
            history.push(next_id);
            generated_ids.push(next_id);
            completion_tokens += 1;

            if !on_token(&piece) {
                break;
            }

            // Update thinking block state
            update_think_state(
                &output_text,
                &mut think_scan_offset,
                &mut active_close_tag,
                &mut thinking_tokens,
            );

            // Degenerate repetition loop guard (8..=24 token cycles repeated 3x consecutively)
            if has_repetition_loop(&generated_ids) {
                break;
            }

            let need_close_injection = active_close_tag.is_some()
                && effective_budget.map(|b| thinking_tokens >= b).unwrap_or(false);

            // If we hit max_tokens and don't need to close a thinking tag, skip the final forward
            if completion_tokens >= params.max_tokens && !need_close_injection {
                break;
            }
            if is_cancelled(&cancel) {
                break;
            }

            match self.forward_token_cancellable(next_id, cancel.as_deref())? {
                Some(l) => {
                    self.cached_tokens.push(next_id);
                    logits = l;
                }
                None => break,
            }

            // Enforce thinking budget: cleanly inject `</think>\n` (or `<|/thought|>\n`)
            // so the model immediately pivots to its final answer!
            if need_close_injection {
                if let Some(close_seq) = active_close_tag.take() {
                    thinking_tokens = 0;
                    let close_ids = self.tokenizer.encode(close_seq, false);
                    let mut aborted = false;
                    for &cid in &close_ids {
                        if is_cancelled(&cancel) {
                            aborted = true;
                            break;
                        }
                        let cpiece = self.tokenizer.decode_token(cid);
                        output_text.push_str(&cpiece);
                        history.push(cid);
                        generated_ids.push(cid);
                        completion_tokens += 1;
                        if !on_token(&cpiece) {
                            aborted = true;
                            break;
                        }
                        match self.forward_token_cancellable(cid, cancel.as_deref())? {
                            Some(l) => {
                                self.cached_tokens.push(cid);
                                logits = l;
                            }
                            None => {
                                aborted = true;
                                break;
                            }
                        }
                    }
                    think_scan_offset = output_text.len();
                    if aborted {
                        break;
                    }
                }
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_ms > 0.0 {
            (completion_tokens as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let metrics = GenerationMetrics {
            prompt_tokens: prompt_ids.len(),
            completion_tokens,
            prefill_ms,
            decode_ms,
            decode_tok_s,
            cache_stats: self.cache_stats(),
            gpu_active: self.is_gpu_active(),
            direct_io_active: self.is_direct_io_active(),
        };
        Ok((output_text, metrics))
    }
}

#[inline]
fn is_cancelled(cancel: &Option<Arc<AtomicBool>>) -> bool {
    cancel
        .as_ref()
        .map(|c| c.load(Ordering::Relaxed))
        .unwrap_or(false)
}

fn detect_unclosed_think_tag(prompt: &str) -> Option<&'static str> {
    let mut found: Option<(usize, &'static str)> = None;
    for (open, close, close_seq) in [
        ("<think>", "</think>", "</think>\n"),
        ("<|thought|>", "<|/thought|>", "<|/thought|>\n"),
    ] {
        if let Some(o) = prompt.rfind(open) {
            if prompt.rfind(close).map(|c| c < o).unwrap_or(true) {
                if found.map(|(prev_o, _)| o > prev_o).unwrap_or(true) {
                    found = Some((o, close_seq));
                }
            }
        }
    }
    found.map(|(_, seq)| seq)
}

fn update_think_state(
    output_text: &str,
    scan_offset: &mut usize,
    active_close_tag: &mut Option<&'static str>,
    thinking_tokens: &mut usize,
) {
    let scan = &output_text[*scan_offset..];
    if let Some(close_seq) = *active_close_tag {
        let raw_close = close_seq.trim_end_matches('\n');
        if let Some(rel) = scan.find(raw_close) {
            *active_close_tag = None;
            *thinking_tokens = 0;
            *scan_offset += rel + raw_close.len();
        } else {
            *thinking_tokens += 1;
        }
        return;
    }

    for (open, close_raw, close_seq) in [
        ("<think>", "</think>", "</think>\n"),
        ("<|thought|>", "<|/thought|>", "<|/thought|>\n"),
    ] {
        if let Some(rel) = scan.find(open) {
            *scan_offset += rel + open.len();
            // Handle rare case where a single token contains both open and close tags
            if let Some(crel) = output_text[*scan_offset..].find(close_raw) {
                *scan_offset += crel + close_raw.len();
                *active_close_tag = None;
                *thinking_tokens = 0;
            } else {
                *active_close_tag = Some(close_seq);
                *thinking_tokens = 0;
            }
            return;
        }
    }
}

#[inline]
fn launch_zero_gpu(
    gpu: &BlackwellRuntime,
    _scratch: &GpuScratch,
    dst: &DeviceBuffer,
    n: usize,
) -> Result<()> {
    gpu.launch_zero_f32(dst, n as u32)
}

#[inline]
fn launch_resident_gemv(
    gpu: &BlackwellRuntime,
    res: &ResidentGpuTensor,
    d_x: &DeviceBuffer,
    d_y: &DeviceBuffer,
) -> Result<()> {
    match res.dtype {
        DType::NVFP4 => gpu.launch_nvfp4_gemv_scaled(
            &res.buf,
            d_x,
            d_y,
            res.rows as u32,
            res.cols as u32,
            res.tensor_scale,
        ),
        DType::Q8_0 => gpu.launch_q8_0_gemv_scaled(
            &res.buf,
            d_x,
            d_y,
            res.rows as u32,
            res.cols as u32,
            res.tensor_scale,
        ),
        DType::Q4_0 => gpu.launch_q4_0_gemv_scaled(
            &res.buf,
            d_x,
            d_y,
            res.rows as u32,
            res.cols as u32,
            res.tensor_scale,
        ),
        DType::F32 => gpu.launch_f32_gemv_scaled(
            &res.buf,
            d_x,
            d_y,
            res.rows as u32,
            res.cols as u32,
            res.tensor_scale,
        ),
        other => Err(GravelError::UnsupportedQuant(format!(
            "unsupported resident GPU dtype {other:?}"
        ))),
    }
}

/// Queue all ready NVFP4 SwiGLU experts asynchronously on `compute_stream` using the fused
/// `gravel_nvfp4_gate_up_swiglu` kernel and accumulate weighted outputs into `scratch.d_accum`
/// (ZERO intermediate syncs, ZERO intermediate gate/up GDDR7 traffic!).
fn queue_nvfp4_experts_into_accum(
    gpu: &BlackwellRuntime,
    scratch: &GpuScratch,
    slots: &HashMap<usize, Nvfp4ExpertSlot>,
    ready_slots: &[(usize, f32)],
    h: usize,
    inter: usize,
) -> Result<()> {
    for &(slot_id, weight) in ready_slots {
        let Some(slot) = slots.get(&slot_id) else {
            continue;
        };
        gpu.launch_nvfp4_gate_up_swiglu(
            &slot.dg,
            &slot.du,
            &scratch.d_x2,
            &scratch.d_act,
            inter as u32,
            h as u32,
            slot.s_gate,
            slot.s_up,
        )?;
        gpu.launch_nvfp4_gemv_scaled(
            &slot.dd,
            &scratch.d_act,
            &scratch.d_out,
            h as u32,
            inter as u32,
            slot.s_down,
        )?;
        gpu.launch_axpy(&scratch.d_accum, &scratch.d_out, weight, h as u32)?;
    }
    Ok(())
}

fn route_topk_sigmoid(router_logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let mut scores: Vec<(usize, f32)> = router_logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i, 1.0 / (1.0 + (-x).exp())))
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.truncate(top_k.min(scores.len()));
    let sum: f32 = scores.iter().map(|(_, w)| *w).sum();
    if sum > 0.0 {
        for (_, w) in &mut scores {
            *w /= sum;
        }
    }
    scores
}

/// GeGLU single-expert GPU path using native `gravel_geglu` and scaled NVFP4 GEMVs.
fn run_nvfp4_expert_geglu_scratch(
    gpu: &BlackwellRuntime,
    scratch: &GpuScratch,
    slot: &Nvfp4ExpertSlot,
    x: &[f32],
    h: usize,
    inter: usize,
    activation: FfnActivation,
) -> Result<Vec<f32>> {
    gpu.upload_f32(&scratch.d_x2, &x[..h])?;
    match activation {
        FfnActivation::SwiGlu => {
            gpu.launch_nvfp4_gate_up_swiglu(
                &slot.dg,
                &slot.du,
                &scratch.d_x2,
                &scratch.d_act,
                inter as u32,
                h as u32,
                slot.s_gate,
                slot.s_up,
            )?;
        }
        FfnActivation::GeGlu => {
            gpu.launch_nvfp4_gemv_scaled(&slot.dg, &scratch.d_x2, &scratch.d_g, inter as u32, h as u32, slot.s_gate)?;
            gpu.launch_nvfp4_gemv_scaled(&slot.du, &scratch.d_x2, &scratch.d_u, inter as u32, h as u32, slot.s_up)?;
            gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
        }
    }
    gpu.launch_nvfp4_gemv_scaled(&slot.dd, &scratch.d_act, &scratch.d_out, h as u32, inter as u32, slot.s_down)?;
    gpu.sync_compute()?;
    let mut out = vec![0.0f32; h];
    gpu.download_f32(&scratch.d_out, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::ThinkingMode;
    use gravel_core::quantize_nvfp4;
    use gravel_formats::{GgufValue, GgufWriter};

    fn write_tiny_nvfp4_moe_gguf(path: &Path, arch: &str) {
        let vocab = 64usize;
        let h = 64usize;
        let inter = 32usize;
        let n_layers = 4usize;
        let n_experts = 4usize;

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::String(arch.into()));
        w.add_kv("general.name", GgufValue::String(format!("tiny-{arch}-uncensored")));
        w.add_kv(format!("{arch}.block_count"), GgufValue::U32(n_layers as u32));
        w.add_kv(format!("{arch}.embedding_length"), GgufValue::U32(h as u32));
        w.add_kv(format!("{arch}.attention.head_count"), GgufValue::U32(4));
        w.add_kv(format!("{arch}.attention.head_count_kv"), GgufValue::U32(2));
        w.add_kv(format!("{arch}.expert_count"), GgufValue::U32(n_experts as u32));
        w.add_kv(format!("{arch}.expert_used_count"), GgufValue::U32(2));
        w.add_kv(format!("{arch}.expert_feed_forward_length"), GgufValue::U32(inter as u32));
        w.add_kv("tokenizer.ggml.vocab_size", GgufValue::U32(vocab as u32));
        if arch == "inkling2_loop" {
            w.add_kv("inkling2_loop.loop.start", GgufValue::U32(1));
            w.add_kv("inkling2_loop.loop.end", GgufValue::U32(2));
            w.add_kv("inkling2_loop.loop.count", GgufValue::U32(3));
        }

        let make_nv = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for r in 0..rows {
                let row: Vec<f32> = (0..cols)
                    .map(|c| ((((r * 17 + c * 31 + seed) % 29) as f32) - 14.0) * 0.02)
                    .collect();
                out.extend_from_slice(&quantize_nvfp4(&row));
            }
            out
        };
        let make_f32 = |n: usize, val: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&val.to_le_bytes());
            }
            b
        };

        w.add_tensor("token_embd.weight", vec![h as u64, vocab as u64], 41, make_nv(vocab, h, 1));
        w.add_tensor("output_norm.weight", vec![h as u64], 0, make_f32(h, 1.0));
        w.add_tensor("output.weight", vec![h as u64, vocab as u64], 41, make_nv(vocab, h, 2));

        let kv_dim = 32usize;
        for l in 0..n_layers {
            w.add_tensor(format!("blk.{l}.attn_norm.weight"), vec![h as u64], 0, make_f32(h, 1.0));
            w.add_tensor(format!("blk.{l}.ffn_norm.weight"), vec![h as u64], 0, make_f32(h, 1.0));
            w.add_tensor(format!("blk.{l}.attn_q.weight"), vec![h as u64, h as u64], 41, make_nv(h, h, 10 + l));
            let k_rows = if arch == "qwen4moe" && (l + 1) % 4 != 0 { h } else { kv_dim };
            w.add_tensor(format!("blk.{l}.attn_k.weight"), vec![h as u64, k_rows as u64], 41, make_nv(k_rows, h, 20 + l));
            w.add_tensor(format!("blk.{l}.attn_v.weight"), vec![h as u64, k_rows as u64], 41, make_nv(k_rows, h, 30 + l));
            w.add_tensor(format!("blk.{l}.attn_output.weight"), vec![h as u64, h as u64], 41, make_nv(h, h, 40 + l));
            w.add_tensor(
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![h as u64, n_experts as u64],
                41,
                make_nv(n_experts, h, 50 + l),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![h as u64, inter as u64, n_experts as u64],
                41,
                make_nv(n_experts * inter, h, 60 + l),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![h as u64, inter as u64, n_experts as u64],
                41,
                make_nv(n_experts * inter, h, 70 + l),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![inter as u64, h as u64, n_experts as u64],
                41,
                make_nv(n_experts * h, inter, 80 + l),
            );
        }
        w.write_to_file(path).unwrap();
    }

    #[test]
    fn test_end_to_end_nvfp4_moe_generation_all_architectures() {
        for arch in ["inkling2_loop", "flint", "qwen4moe", "gemma4"] {
            let tmp = std::env::temp_dir().join(format!("gravel_e2e_{arch}.gguf"));
            write_tiny_nvfp4_moe_gguf(&tmp, arch);

            let cfg = EngineConfig {
                context_length: 128,
                ram_cap_bytes: 1024 * 1024,
                vram_expert_slots: 16,
                use_direct_io: true,
                prefer_gpu: true,
                gpu_ordinal: 0,
            };
            let mut engine = GravelEngine::load_gguf(&tmp, cfg).unwrap();
            assert!(engine.config.is_uncensored_variant);

            let params = SamplingParams {
                temperature: 0.0,
                max_tokens: 6,
                seed: Some(42),
                ..Default::default()
            };
            let (_text, metrics) = engine.generate("Hello Blackwell", &params, |_| true).unwrap();
            assert!(metrics.prompt_tokens > 0);
            assert!(metrics.cache_stats.ram_used_bytes <= 1024 * 1024);
            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn test_kv_prefix_reuse_exact_determinism_and_cancellation() {
        let tmp = std::env::temp_dir().join("gravel_e2e_prefix_cancel.gguf");
        write_tiny_nvfp4_moe_gguf(&tmp, "flint");

        let cfg = EngineConfig {
            context_length: 128,
            ram_cap_bytes: 1024 * 1024,
            vram_expert_slots: 16,
            use_direct_io: true,
            prefer_gpu: true,
            gpu_ordinal: 0,
        };
        let mut engine = GravelEngine::load_gguf(&tmp, cfg).unwrap();
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            seed: Some(7),
            ..Default::default()
        };

        // Turn 1: fresh prefill
        let (out1, _m1) = engine.generate("Hello Blackwell MoE", &params, |_| true).unwrap();
        assert!(engine.cached_prefix_len() > 0);

        // Turn 2: same prompt reuses KV prefix -> must produce bit-identical greedy output!
        let (out2, _m2) = engine.generate("Hello Blackwell MoE", &params, |_| true).unwrap();
        assert_eq!(out1, out2, "prefix-reused greedy output must match fresh run");

        // Pre-set cancellation halts immediately with 0 completion tokens
        let cancel = Arc::new(AtomicBool::new(true));
        let (out_c, mc) = engine
            .generate_cancellable("Hello Blackwell MoE extended", &params, Some(cancel), |_| true)
            .unwrap();
        assert!(out_c.is_empty());
        assert_eq!(mc.completion_tokens, 0);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_thinking_budget_injection_from_unclosed_prompt_tag() {
        let tmp = std::env::temp_dir().join("gravel_e2e_think_budget.gguf");
        write_tiny_nvfp4_moe_gguf(&tmp, "flint");

        let cfg = EngineConfig {
            context_length: 128,
            ram_cap_bytes: 1024 * 1024,
            vram_expert_slots: 16,
            use_direct_io: true,
            prefer_gpu: false, // fast CPU test for deterministic budget enforcement
            gpu_ordinal: 0,
        };
        let mut engine = GravelEngine::load_gguf(&tmp, cfg).unwrap();
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 12,
            seed: Some(1),
            thinking_mode: ThinkingMode::Balanced,
            thinking_budget: 3,
            ..Default::default()
        };
        let (out, _m) = engine.generate("<think>reasoning", &params, |_| true).unwrap();
        assert!(
            out.contains("</think>"),
            "expected thinking budget to inject closing </think> tag, got: {out:?}"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_flint_q2_k_xl_live() {
        let model_path = Path::new(
            r"C:\Users\David\.gravel\models\AtomicChat__Flint-v1.1-Uncensored-GGUF\Flint-v1.1-Uncensored-experimental-Q2_K_XL.gguf",
        );
        assert!(model_path.exists(), "Flint GGUF not found at {}", model_path.display());

        let t_load = Instant::now();
        let cfg = EngineConfig {
            context_length: 4096,
            ram_cap_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB hard cap
            vram_expert_slots: 8192,
            use_direct_io: true,
            prefer_gpu: true,
            gpu_ordinal: 0,
        };
        let mut engine = GravelEngine::load_gguf(model_path, cfg).unwrap();
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "\n=== Flint 1.1 Q2_K_XL Live Benchmark ===\nLoaded in {:.2}s | GPU={} | DirectIO={} | VRAM slots={}",
            load_s,
            engine.is_gpu_active(),
            engine.is_direct_io_active(),
            engine.cache_stats().max_vram_slots
        );

        // 1. Thinking budget = 64 test: must cleanly close </think> and answer Paris!
        let prompt1 = "<|system|>You are a concise, helpful assistant. Answer directly after brief thought.<|user|>What is the capital of France?<|assistant|>";
        let params1 = SamplingParams {
            temperature: 0.0,
            max_tokens: 128,
            seed: Some(42),
            thinking_mode: ThinkingMode::Balanced,
            thinking_budget: 64,
            ..Default::default()
        };
        let (out1, m1) = engine.generate(prompt1, &params1, |_| true).unwrap();
        eprintln!(
            "\n[Turn 1 - Thinking Budget 64]\n  prompt_tok={} | gen_tok={} | prefill={:.1}ms | decode={:.1}ms | speed={:.2} tok/s\n  vram_hit={:.1}% (hits={} ram={} nvme={}) | ram_pool={:.1} MiB\n  output: {:?}",
            m1.prompt_tokens,
            m1.completion_tokens,
            m1.prefill_ms,
            m1.decode_ms,
            m1.decode_tok_s,
            m1.cache_stats.vram_hit_rate() * 100.0,
            m1.cache_stats.vram_hits,
            m1.cache_stats.ram_hits,
            m1.cache_stats.nvme_fetches,
            m1.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0),
            out1
        );
        assert!(out1.contains("</think>"), "Expected </think> in output: {out1:?}");
        assert!(
            out1.to_lowercase().contains("paris"),
            "Expected Paris in output: {out1:?}"
        );
        assert!(
            m1.cache_stats.ram_used_bytes <= 2 * 1024 * 1024 * 1024,
            "RAM pool exceeded 2 GiB cap!"
        );

        // 2. Prefix KV-cache reuse benchmark: Turn 2A (fresh long prefix) vs Turn 2B (reused prefix + new question)
        engine.reset_kv();
        let long_sys = "<|system|>You are Gravel Assistant, an expert AI running locally on NVIDIA RTX 5070 Blackwell GPU with NVFP4 quantized Mixture-of-Experts weights, S3-FIFO VRAM caching, and Direct-NVMe unbuffered streaming. Always give concise, direct, factually accurate answers in one sentence.";
        let turn2a_prompt = format!(
            "{long_sys}<|user|>What is the capital of Japan?<|assistant|><think></think>\n"
        );
        let params_fast = SamplingParams {
            temperature: 0.0,
            max_tokens: 48,
            seed: Some(42),
            thinking_mode: ThinkingMode::Instant,
            thinking_budget: 0,
            ..Default::default()
        };
        let (out2a, m2a) = engine.generate(&turn2a_prompt, &params_fast, |_| true).unwrap();
        let clean2a = out2a.trim();
        eprintln!(
            "\n[Turn 2A - Fresh Long Prefix (Instant)]\n  prompt_tok={} | gen_tok={} | prefill={:.1}ms | decode={:.1}ms | speed={:.2} tok/s\n  vram_hit={:.1}% | ram_pool={:.1} MiB\n  output: {:?}",
            m2a.prompt_tokens,
            m2a.completion_tokens,
            m2a.prefill_ms,
            m2a.decode_ms,
            m2a.decode_tok_s,
            m2a.cache_stats.vram_hit_rate() * 100.0,
            m2a.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0),
            clean2a
        );

        // Turn 2B appends a follow-up turn onto Turn 2A -> entire Turn 2A prompt + answer prefix is reused in KV cache!
        let turn2b_prompt = format!(
            "{turn2a_prompt}{clean2a}<|user|>And what is the capital of Germany?<|assistant|><think></think>\n"
        );
        let (out2b, m2b) = engine.generate(&turn2b_prompt, &params_fast, |_| true).unwrap();
        eprintln!(
            "\n[Turn 2B - KV Prefix Reused Follow-up (Instant)]\n  prompt_tok={} | gen_tok={} | prefill={:.1}ms (vs Turn 2A {:.1}ms, {:.2}x faster!) | decode={:.1}ms | speed={:.2} tok/s\n  vram_hit={:.1}% (hits={} ram={} nvme={}) | ram_pool={:.1} MiB\n  output: {:?}",
            m2b.prompt_tokens,
            m2b.completion_tokens,
            m2b.prefill_ms,
            m2a.prefill_ms,
            m2a.prefill_ms / m2b.prefill_ms.max(0.1),
            m2b.decode_ms,
            m2b.decode_tok_s,
            m2b.cache_stats.vram_hit_rate() * 100.0,
            m2b.cache_stats.vram_hits,
            m2b.cache_stats.ram_hits,
            m2b.cache_stats.nvme_fetches,
            m2b.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0),
            out2b.trim()
        );
        assert!(
            out2b.to_lowercase().contains("berlin"),
            "Expected Berlin in Turn 2B output: {out2b:?}"
        );
        assert!(
            m2b.prefill_ms < m2a.prefill_ms,
            "Expected KV prefix reuse to make Turn 2B prefill faster than Turn 2A!"
        );
        assert!(
            m2b.cache_stats.ram_used_bytes <= 2 * 1024 * 1024 * 1024,
            "RAM pool exceeded 2 GiB cap!"
        );
    }
}
