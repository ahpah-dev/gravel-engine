use std::collections::HashMap;
use std::path::Path;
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
use serde::{Deserialize, Serialize};

use crate::catalog::{AttentionKind, FfnActivation, ModelConfig};
use crate::kv_cache::{LayerState, ModelKvState};
use crate::sampler::{Sampler, SamplingParams};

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
    d_g: DeviceBuffer,
    d_u: DeviceBuffer,
    d_act: DeviceBuffer,
    d_out: DeviceBuffer,
    x_cap: usize,
    y_cap: usize,
}

/// Complete Gravel MoE Inference Runtime combining:
/// - Direct-NVMe unbuffered weight streaming (bypassing OS page cache)
/// - Persistent Blackwell GDDR7 VRAM residency for attention, shared experts, routers, dense MLP & LM head
/// - Loop-Aware S3-FIFO VRAM Expert Cache (transcodes ANY GGML K-quant/IQ-quant expert to native Blackwell NVFP4!)
/// - Strictly RAM-Capped Host Warm Buffer (`BoundedRamPool`)
/// - Online Cross-Layer Speculative Expert Prefetcher
pub struct GravelEngine {
    pub config: ModelConfig,
    pub engine_cfg: EngineConfig,
    pub tokenizer: Tokenizer,
    gguf: GgufFile,
    readers: Vec<DirectFileReader>,
    gpu: Option<Arc<BlackwellRuntime>>,
    gpu_scratch: Option<GpuScratch>,
    /// Persistent Blackwell VRAM resident weights (attention, shared experts, dense layers, LM head)
    resident_gpu_tensors: HashMap<String, ResidentGpuTensor>,
    vram_expert_cache: S3FifoExpertCache,
    /// Cached routed experts stored in VRAM as two-level Blackwell NVFP4 `(gate, up, down)`
    vram_expert_buffers: HashMap<usize, Nvfp4ExpertSlot>,
    ram_pool: BoundedRamPool,
    prefetcher: ExpertPrefetcher,
    kv_state: ModelKvState,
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

        // Allocate reusable VRAM scratchpad once (eliminates per-token cuMemAlloc/cuMemFree!)
        let max_in = config
            .hidden_size
            .max(config.num_heads * config.head_dim)
            .max(config.dense_intermediate_size)
            .max(config.shared_expert_intermediate_size)
            .max(config.expert_intermediate_size);
        let max_out = max_in.max(config.vocab_size).max(config.num_experts);
        let gpu_scratch = if let Some(rt) = &gpu {
            if let (Ok(d_x), Ok(d_x2), Ok(d_g), Ok(d_u), Ok(d_act), Ok(d_out)) = (
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_out * 4),
            ) {
                Some(GpuScratch {
                    d_x,
                    d_x2,
                    d_g,
                    d_u,
                    d_act,
                    d_out,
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

        // Compute dynamic VRAM slot budget for the S3-FIFO routed expert cache
        let single_nvfp4_expert_bytes = (config.expert_intermediate_size
            * DType::NVFP4.bytes_for_elements(config.hidden_size)
            * 2
            + config.hidden_size * DType::NVFP4.bytes_for_elements(config.expert_intermediate_size))
            as u64;

        let computed_slots = if let Some(rt) = &gpu {
            let (free, _) = rt.mem_info().unwrap_or((4 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024));
            let expert_budget = free.saturating_sub(640 * 1024 * 1024); // keep 640 MiB headroom
            ((expert_budget / single_nvfp4_expert_bytes.max(1)) as usize)
                .clamp(16, engine_cfg.vram_expert_slots.max(8192))
        } else {
            engine_cfg.vram_expert_slots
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
            resident_gpu_tensors,
            vram_expert_cache,
            vram_expert_buffers: HashMap::new(),
            ram_pool,
            prefetcher: ExpertPrefetcher::new(),
            kv_state,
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

    fn read_tensor_f32(&self, name: &str, expected_len: usize) -> Vec<f32> {
        if let Some(cached) = self.resident_f32.get(name) {
            if cached.len() >= expected_len {
                return cached[..expected_len].to_vec();
            }
        }
        if let Some((info, bytes)) = self.read_tensor_bytes(name) {
            let n = info.num_elements().min(expected_len);
            let mut out = vec![0.0f32; expected_len];
            let _ = dequantize_row(info.dtype, &bytes, &mut out[..n]);
            out
        } else {
            vec![1.0f32; expected_len]
        }
    }

    /// Execute `y[rows] = W[rows, cols] * x[cols]` — uses zero-alloc persistent Blackwell VRAM
    /// tensor when resident, else quantized CPU fallback!
    fn matvec_tensor(&self, name: &str, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if let (Some(gpu), Some(scratch), Some(res)) =
            (&self.gpu, &self.gpu_scratch, self.resident_gpu_tensors.get(name))
        {
            if res.rows == rows && res.cols == cols && cols <= scratch.x_cap && rows <= scratch.y_cap {
                gpu.upload_f32(&scratch.d_x, &x[..cols])?;
                match res.dtype {
                    DType::NVFP4 => {
                        gpu.launch_nvfp4_gemv(&res.buf, &scratch.d_x, &scratch.d_out, rows as u32, cols as u32)?
                    }
                    DType::Q8_0 => {
                        gpu.launch_q8_0_gemv(&res.buf, &scratch.d_x, &scratch.d_out, rows as u32, cols as u32)?
                    }
                    DType::Q4_0 => {
                        gpu.launch_q4_0_gemv(&res.buf, &scratch.d_x, &scratch.d_out, rows as u32, cols as u32)?
                    }
                    DType::F32 => {
                        gpu.launch_f32_gemv(&res.buf, &scratch.d_x, &scratch.d_out, rows as u32, cols as u32)?
                    }
                    _ => {}
                }
                gpu.sync_compute()?;
                let mut out = vec![0.0f32; rows];
                gpu.download_f32(&scratch.d_out, &mut out)?;
                if res.tensor_scale != 1.0 {
                    let s = res.tensor_scale;
                    for v in &mut out {
                        *v *= s;
                    }
                }
                return Ok(out);
            }
        }

        let Some((info, bytes)) = self.read_tensor_bytes(name) else {
            return Ok(vec![0.0f32; rows]);
        };
        let mut y = vec![0.0f32; rows];
        matvec_quantized_cpu(info.dtype, &bytes, rows, cols, x, &mut y)?;
        Ok(y)
    }

    /// Fetch a single routed expert's `(gate, up, down)` weight slices through Gravel's 3-tier
    /// hierarchy and execute on Blackwell NVFP4 PTX!
    fn run_routed_expert(
        &mut self,
        layer: usize,
        expert_id: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let key = ExpertKey::new(layer, expert_id);

        let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");

        let (Some(g_info), Some(u_info), Some(d_info)) = (
            self.gguf.tensors.get(&gate_name).cloned(),
            self.gguf.tensors.get(&up_name).cloned(),
            self.gguf.tensors.get(&down_name).cloned(),
        ) else {
            return Ok(vec![0.0f32; h]);
        };

        let g_stride = g_info.dtype.bytes_for_elements(h) * inter;
        let u_stride = u_info.dtype.bytes_for_elements(h) * inter;
        let d_stride = d_info.dtype.bytes_for_elements(inter) * h;

        let decision = self.vram_expert_cache.access(key);

        // Tier 0 HIT: Expert already resident in Blackwell GDDR7 VRAM as two-level NVFP4!
        if let (Some(gpu), Some(scratch), SlotDecision::Hit { slot_id }) =
            (&self.gpu, &self.gpu_scratch, decision)
        {
            if let Some(slot) = self.vram_expert_buffers.get(&slot_id) {
                return run_nvfp4_expert_scratch(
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

        // Miss: check Tier 1 Hard-Capped RAM pool, else fetch from Tier 2 Direct-NVMe!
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

        // Promote into Blackwell VRAM slot transcoded into two-level native NVFP4 so ALL subsequent hits
        // run at full Blackwell GDDR7 speed with zero FP8 micro-scale underflow and zero cuMemFree churn!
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
                        return run_nvfp4_expert_scratch(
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
                        let res = run_nvfp4_expert_scratch(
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

        // Quantized CPU expert evaluation fallback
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
        let h = self.config.hidden_size;
        let pos = self.kv_state.pos;

        // 1. Token embedding lookup (streams 1 single row directly from Direct-NVMe)
        let mut hidden = vec![0.0f32; h];
        if let Some(embd_info) = self.gguf.tensors.get("token_embd.weight").cloned() {
            let row_bytes = embd_info.dtype.bytes_for_elements(h);
            let tid = (token_id as usize).min(self.config.vocab_size.saturating_sub(1));
            let off = embd_info.file_offset + (tid * row_bytes) as u64;
            let raw = self.readers[embd_info.shard_index].read_vec_at(off, row_bytes)?;
            dequantize_row(embd_info.dtype, &raw, &mut hidden)?;
        }

        let schedule = self.config.execution_schedule();
        let mut prev_active_experts: Vec<u16> = Vec::new();
        let mut prev_layer_id: Option<u16> = None;
        let mut loop_residual_anchor = hidden.clone();

        for (step_idx, &l) in schedule.iter().enumerate() {
            // Optional Qwen4 Direct-NVMe Engram / PLE injection at layer 2
            if l == 2 && self.config.has_engram_ple {
                if let Some(engram_info) = self
                    .gguf
                    .tensors
                    .iter()
                    .find(|(k, _)| k.contains("engram") || k.contains("ple"))
                    .map(|(_, v)| v.clone())
                {
                    let row_bytes = engram_info.dtype.bytes_for_elements(h);
                    let rows = (engram_info.byte_size as usize / row_bytes.max(1)).max(1);
                    let slot = (token_id as usize ^ (pos.wrapping_mul(2654435761))) % rows;
                    if let Ok(raw) = self.readers[engram_info.shard_index]
                        .read_vec_at(engram_info.file_offset + (slot * row_bytes) as u64, row_bytes)
                    {
                        let mut ple_vec = vec![0.0f32; h];
                        if dequantize_row(engram_info.dtype, &raw, &mut ple_vec).is_ok() {
                            for i in 0..h {
                                hidden[i] += 0.1 * ple_vec[i];
                            }
                        }
                    }
                }
            }

            // Pre-Attention RMSNorm
            let attn_norm_w = self.read_tensor_f32(&format!("blk.{l}.attn_norm.weight"), h);
            let mut normed = vec![0.0f32; h];
            rmsnorm(
                &hidden,
                &attn_norm_w,
                self.config.rms_norm_eps,
                self.config.norm_weight_offset,
                &mut normed,
            );

            // Attention / Gated DeltaNet block
            let q_dim = self.config.num_heads * self.config.head_dim;
            let kv_dim = self.config.num_kv_heads * self.config.head_dim;

            let attn_out = match self.config.layer_attention[l] {
                AttentionKind::GatedDeltaNet => {
                    let q = self.matvec_tensor(&format!("blk.{l}.attn_q.weight"), &normed, q_dim, h)?;
                    let k = self.matvec_tensor(&format!("blk.{l}.attn_k.weight"), &normed, q_dim, h)?;
                    let v = self.matvec_tensor(&format!("blk.{l}.attn_v.weight"), &normed, q_dim, h)?;
                    let mut raw_out = vec![0.0f32; q_dim];
                    if let LayerState::DeltaNet {
                        n_heads,
                        head_dim,
                        state,
                    } = &mut self.kv_state.layers[l]
                    {
                        for hd in 0..*n_heads {
                            let off = hd * *head_dim;
                            let s_off = hd * (*head_dim) * (*head_dim);
                            gated_deltanet_step(
                                &mut state[s_off..s_off + (*head_dim) * (*head_dim)],
                                &q[off..off + *head_dim],
                                &k[off..off + *head_dim],
                                &v[off..off + *head_dim],
                                0.96,
                                0.25,
                                &mut raw_out[off..off + *head_dim],
                            );
                        }
                    }
                    self.matvec_tensor(&format!("blk.{l}.attn_output.weight"), &raw_out, h, q_dim)?
                }
                AttentionKind::FullGqa
                | AttentionKind::SlidingWindow { .. }
                | AttentionKind::QwenSparseAttention => {
                    let mut q = self.matvec_tensor(&format!("blk.{l}.attn_q.weight"), &normed, q_dim, h)?;
                    let mut k = self.matvec_tensor(&format!("blk.{l}.attn_k.weight"), &normed, kv_dim, h)?;
                    let v = self.matvec_tensor(&format!("blk.{l}.attn_v.weight"), &normed, kv_dim, h)?;

                    // Per-head QK RMSNorm (Flint 1.1, Qwen4, Gemma 4)
                    let qn_name = format!("blk.{l}.attn_q_norm.weight");
                    if self.gguf.tensors.contains_key(&qn_name) {
                        let qnw = self.read_tensor_f32(&qn_name, self.config.head_dim);
                        let mut tmp = vec![0.0f32; self.config.head_dim];
                        for hd in 0..self.config.num_heads {
                            let off = hd * self.config.head_dim;
                            rmsnorm(
                                &q[off..off + self.config.head_dim],
                                &qnw,
                                self.config.rms_norm_eps,
                                self.config.norm_weight_offset,
                                &mut tmp,
                            );
                            q[off..off + self.config.head_dim].copy_from_slice(&tmp);
                        }
                    }
                    let kn_name = format!("blk.{l}.attn_k_norm.weight");
                    if self.gguf.tensors.contains_key(&kn_name) {
                        let knw = self.read_tensor_f32(&kn_name, self.config.head_dim);
                        let mut tmp = vec![0.0f32; self.config.head_dim];
                        for hd in 0..self.config.num_kv_heads {
                            let off = hd * self.config.head_dim;
                            rmsnorm(
                                &k[off..off + self.config.head_dim],
                                &knw,
                                self.config.rms_norm_eps,
                                self.config.norm_weight_offset,
                                &mut tmp,
                            );
                            k[off..off + self.config.head_dim].copy_from_slice(&tmp);
                        }
                    }

                    // Respect per-layer RoPE vs NoPE (Flint 1.1 uses NoPE on full attention layers!)
                    if self.config.layer_use_rope.get(l).copied().unwrap_or(true) {
                        apply_rope(
                            &mut q,
                            self.config.num_heads,
                            self.config.head_dim,
                            self.config.rotary_dim,
                            pos,
                            self.config.rope_theta,
                            self.config.rope_style,
                        );
                        apply_rope(
                            &mut k,
                            self.config.num_kv_heads,
                            self.config.head_dim,
                            self.config.rotary_dim,
                            pos,
                            self.config.rope_theta,
                            self.config.rope_style,
                        );
                    }

                    self.kv_state.layers[l].push_kv(&k, &v);
                    let sink = if self.gguf.tensors.contains_key(&format!("blk.{l}.attn_sinks.weight")) {
                        Some(self.read_tensor_f32(&format!("blk.{l}.attn_sinks.weight"), self.config.num_heads))
                    } else if self.gguf.tensors.contains_key(&format!("blk.{l}.attn_sink.weight")) {
                        Some(self.read_tensor_f32(&format!("blk.{l}.attn_sink.weight"), self.config.num_heads))
                    } else {
                        None
                    };
                    let mut ctx = vec![0.0f32; q_dim];
                    self.kv_state.layers[l].attend_gqa(
                        &q,
                        self.config.num_heads,
                        sink.as_deref(),
                        &mut ctx,
                    );
                    self.matvec_tensor(&format!("blk.{l}.attn_output.weight"), &ctx, h, q_dim)?
                }
            };

            for i in 0..h {
                hidden[i] += attn_out[i];
            }

            // Pre-FFN RMSNorm
            let ffn_norm_w = self.read_tensor_f32(&format!("blk.{l}.ffn_norm.weight"), h);
            rmsnorm(
                &hidden,
                &ffn_norm_w,
                self.config.rms_norm_eps,
                self.config.norm_weight_offset,
                &mut normed,
            );

            // Dense MLP (Flint 1.1 layers 0..=1) OR Sparse MoE Routing
            if self.config.dense_layers.contains(&l) {
                let inter = self.config.dense_intermediate_size;
                let mut gate = self.matvec_tensor(&format!("blk.{l}.ffn_gate.weight"), &normed, inter, h)?;
                let up = self.matvec_tensor(&format!("blk.{l}.ffn_up.weight"), &normed, inter, h)?;
                for i in 0..inter {
                    gate[i] = silu(gate[i]) * up[i];
                }
                let down = self.matvec_tensor(&format!("blk.{l}.ffn_down.weight"), &gate, h, inter)?;
                for i in 0..h {
                    hidden[i] += down[i];
                }
            } else {
                let mut ffn_accum = vec![0.0f32; h];

                // Shared always-on expert (Flint 1.1, Qwen4-35B-A3B, Gemma 4 26B A4B)
                if self.config.shared_expert_intermediate_size > 0
                    && self.gguf.tensors.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight"))
                {
                    let si = self.config.shared_expert_intermediate_size;
                    let mut sg = self.matvec_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &normed, si, h)?;
                    let su = self.matvec_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &normed, si, h)?;
                    for i in 0..si {
                        sg[i] = match self.config.activation {
                            FfnActivation::SwiGlu => silu(sg[i]) * su[i],
                            FfnActivation::GeGlu => gelu_tanh(sg[i]) * su[i],
                        };
                    }
                    let sd = self.matvec_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &sg, h, si)?;
                    for i in 0..h {
                        ffn_accum[i] += sd[i];
                    }
                }

                // Router logits -> Top-K selection (supports both Softmax and Flint 1.1 Sigmoid gating!)
                let router_logits = self.matvec_tensor(
                    &format!("blk.{l}.ffn_gate_inp.weight"),
                    &normed,
                    self.config.num_experts,
                    h,
                )?;
                let selected = if self.config.use_sigmoid_router {
                    route_topk_sigmoid(&router_logits, self.config.top_k)
                } else {
                    route_topk(&router_logits, self.config.top_k, true)
                };
                let active_ids: Vec<u16> = selected.iter().map(|(id, _)| *id as u16).collect();

                if let Some(pl) = prev_layer_id {
                    self.prefetcher.observe(pl, &prev_active_experts, &active_ids);
                }

                let preds = self.prefetcher.predict_next(l as u16, &active_ids, 2);
                for pred_key in preds {
                    self.vram_expert_cache.stats.prefetch_issued += 1;
                    if self.vram_expert_cache.contains(pred_key).is_some() {
                        self.vram_expert_cache.stats.prefetch_hits += 1;
                    }
                }

                for (exp_id, weight) in selected {
                    let exp_out = self.run_routed_expert(l, exp_id, &normed)?;
                    for i in 0..h {
                        ffn_accum[i] += weight * exp_out[i];
                    }
                }

                for i in 0..h {
                    hidden[i] += ffn_accum[i];
                }

                prev_layer_id = Some(l as u16);
                prev_active_experts = active_ids;
            }

            if let Some((_, loop_end, _)) = self.config.looped_range {
                if l == loop_end && step_idx + 1 < schedule.len() {
                    for i in 0..h {
                        hidden[i] = 0.85 * hidden[i] + 0.15 * loop_residual_anchor[i];
                    }
                    loop_residual_anchor.copy_from_slice(&hidden);
                }
            }
        }

        let out_norm_w = self.read_tensor_f32("output_norm.weight", h);
        let mut final_norm = vec![0.0f32; h];
        rmsnorm(
            &hidden,
            &out_norm_w,
            self.config.rms_norm_eps,
            self.config.norm_weight_offset,
            &mut final_norm,
        );

        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let logits = self.matvec_tensor(lm_head_name, &final_norm, self.config.vocab_size, h)?;
        self.kv_state.pos += 1;
        Ok(logits)
    }

    /// Generate a streaming completion with full telemetry.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        mut on_token: F,
    ) -> Result<(String, GenerationMetrics)>
    where
        F: FnMut(&str) -> bool,
    {
        self.reset_kv();
        let prompt_ids = self.tokenizer.encode(prompt, self.config.add_bos_token);
        if prompt_ids.is_empty() {
            return Err(GravelError::Tokenizer("empty encoded prompt".into()));
        }

        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        for &tok in &prompt_ids {
            logits = self.forward_token(tok)?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(params.seed);
        let mut history = prompt_ids.clone();
        let mut output_text = String::new();
        let mut completion_tokens = 0usize;

        let t_decode = Instant::now();
        for _ in 0..params.max_tokens {
            let next_id = sampler.sample(&logits, &history, params);
            if self.tokenizer.is_stop(next_id) {
                break;
            }
            let piece = self.tokenizer.decode_token(next_id);
            output_text.push_str(&piece);
            history.push(next_id);
            completion_tokens += 1;
            if !on_token(&piece) {
                break;
            }
            logits = self.forward_token(next_id)?;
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

fn run_nvfp4_expert_scratch(
    gpu: &BlackwellRuntime,
    scratch: &GpuScratch,
    slot: &Nvfp4ExpertSlot,
    x: &[f32],
    h: usize,
    inter: usize,
    activation: FfnActivation,
) -> Result<Vec<f32>> {
    // Gate projection needs exact pre-activation scale: SiLU(s_gate * (W_g_nv * x)) == SiLU(W_g_nv * (s_gate * x))
    if slot.s_gate != 1.0 {
        let x_gate: Vec<f32> = x[..h].iter().map(|&v| v * slot.s_gate).collect();
        gpu.upload_f32(&scratch.d_x, &x_gate)?;
        gpu.upload_f32(&scratch.d_x2, &x[..h])?;
        gpu.launch_nvfp4_gemv(&slot.dg, &scratch.d_x, &scratch.d_g, inter as u32, h as u32)?;
        gpu.launch_nvfp4_gemv(&slot.du, &scratch.d_x2, &scratch.d_u, inter as u32, h as u32)?;
    } else {
        gpu.upload_f32(&scratch.d_x, &x[..h])?;
        gpu.launch_nvfp4_gemv(&slot.dg, &scratch.d_x, &scratch.d_g, inter as u32, h as u32)?;
        gpu.launch_nvfp4_gemv(&slot.du, &scratch.d_x, &scratch.d_u, inter as u32, h as u32)?;
    }

    match activation {
        FfnActivation::SwiGlu => {
            gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
        }
        FfnActivation::GeGlu => {
            gpu.sync_compute()?;
            let mut g_host = vec![0.0f32; inter];
            let mut u_host = vec![0.0f32; inter];
            gpu.download_f32(&scratch.d_g, &mut g_host)?;
            gpu.download_f32(&scratch.d_u, &mut u_host)?;
            for i in 0..inter {
                g_host[i] = gelu_tanh(g_host[i]) * u_host[i];
            }
            gpu.upload_f32(&scratch.d_act, &g_host)?;
        }
    }

    gpu.launch_nvfp4_gemv(&slot.dd, &scratch.d_act, &scratch.d_out, h as u32, inter as u32)?;
    gpu.sync_compute()?;
    let mut out = vec![0.0f32; h];
    gpu.download_f32(&scratch.d_out, &mut out)?;
    let out_scale = slot.s_up * slot.s_down;
    if out_scale != 1.0 {
        for v in &mut out {
            *v *= out_scale;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
