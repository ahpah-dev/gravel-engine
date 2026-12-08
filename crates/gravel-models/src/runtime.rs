use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gravel_cache::{
    BoundedRamPool, CacheStats, ExpertKey, ExpertPrefetcher, S3FifoExpertCache, SlotDecision,
};
use gravel_core::{
    apply_rope, dequantize_row, gated_deltanet_step, gelu_tanh, matvec_quantized_cpu, rmsnorm,
    route_topk, silu, transcode_matrix_to_nvfp4, transcode_matrix_to_q8_0, DType, GravelError,
    Result, RopeStyle,
};
use gravel_cuda::{BlackwellRuntime, DeviceBuffer, PinnedHostBuffer};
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

struct GpuExpertSlot {
    dg: DeviceBuffer,
    g_dtype: DType,
    s_gate: f32,
    du: DeviceBuffer,
    u_dtype: DType,
    s_up: f32,
    dd: DeviceBuffer,
    d_dtype: DType,
    s_down: f32,
}

#[derive(Debug, Clone, Copy)]
struct LayerExpertLayout {
    g_gpu_dtype: DType,
    u_gpu_dtype: DType,
    d_gpu_dtype: DType,
    g_is_native: bool,
    u_is_native: bool,
    d_is_native: bool,
    g_bytes: usize,
    u_bytes: usize,
    d_bytes: usize,
    g_off: usize,
    u_off: usize,
    d_off: usize,
    slot_bytes: usize,
    arena_base: usize,
    vram_slots: usize,
}

impl LayerExpertLayout {
    #[inline]
    fn is_fully_native(&self) -> bool {
        self.g_is_native && self.u_is_native && self.d_is_native
    }
}

struct PinnedStaging {
    h_in: PinnedHostBuffer,
    h_out: PinnedHostBuffer,
    h_q: PinnedHostBuffer,
    h_k: PinnedHostBuffer,
    h_v: PinnedHostBuffer,
    h_experts: Vec<PinnedHostBuffer>,
}

struct GpuKvLayer {
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    max_slots: usize,
    sliding_window: Option<usize>,
    seq_len: usize,
}

struct GpuScratch {
    d_hidden: DeviceBuffer,
    d_ctx: DeviceBuffer,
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
    /// Small dedicated VRAM streaming ring (`top_k * max_slot_bytes`, ~8 MiB) so tail experts
    /// execute on GPU via async pinned H2D with ZERO VRAM eviction, ZERO D2H, and ZERO syncs!
    d_stream_ring: DeviceBuffer,
    stream_slot_stride: usize,
    staging: Mutex<PinnedStaging>,
    x_cap: usize,
    y_cap: usize,
    /// Capacity in f32 elements of `d_g`, `d_u`, and `d_act` (`>= top_k * inter` for batched MoE!)
    batch_act_cap: usize,
}

/// Per-size-class slab pool inside `PinnedRamPool` (zero padding waste across mixed-quant layers!).
struct PinnedSizeClass {
    slot_stride: usize,
    chunk_slots: usize,
    allocated_slots: usize,
    chunks: Vec<PinnedHostBuffer>,
    free_slots: VecDeque<usize>,
    deferred_free: Vec<usize>,
    in_flight: Vec<usize>,
    map: HashMap<ExpertKey, (usize, usize)>,
    order: VecDeque<ExpertKey>,
}

impl PinnedSizeClass {
    fn new(slot_stride: usize) -> Self {
        let stride = slot_stride.max(256);
        let chunk_slots = ((32 * 1024 * 1024) / stride).clamp(1, 32);
        Self {
            slot_stride: stride,
            chunk_slots,
            allocated_slots: 0,
            chunks: Vec::new(),
            free_slots: VecDeque::new(),
            deferred_free: Vec::new(),
            in_flight: Vec::new(),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    #[inline]
    fn slot_ptr(&self, slot_idx: usize) -> *mut u8 {
        let chunk_idx = slot_idx / self.chunk_slots;
        let within = slot_idx % self.chunk_slots;
        unsafe { self.chunks[chunk_idx].ptr.add(within * self.slot_stride) }
    }

    #[inline]
    fn on_compute_synced(&mut self) {
        for s in self.deferred_free.drain(..) {
            self.free_slots.push_back(s);
        }
        self.in_flight.clear();
    }

    #[inline]
    fn mark_in_flight(&mut self, slot_idx: usize) {
        if !self.in_flight.contains(&slot_idx) {
            self.in_flight.push(slot_idx);
        }
    }

    #[inline]
    fn defer_free(&mut self, slot_idx: usize) {
        self.mark_in_flight(slot_idx);
        self.deferred_free.push(slot_idx);
    }
}

/// Strictly RAM-capped, page-locked (`cuMemHostAlloc`) Multi-Bucket Tier-1 Expert RAM Arena.
///
/// Packs every layer at its EXACT `slot_bytes` (zero padding waste!) across shared `cap_bytes`
/// (`<= 2.0 GiB`), eliminating Windows `VirtualAlloc` page faults AND CPU `memcpy` on RAM hits!
struct PinnedRamPool {
    gpu: Arc<BlackwellRuntime>,
    cap_bytes: usize,
    allocated_bytes: usize,
    buckets: HashMap<usize, PinnedSizeClass>,
    alloc_capped: bool,
}

impl PinnedRamPool {
    fn new(gpu: Arc<BlackwellRuntime>, cap_bytes: usize, min_slot_bytes: usize) -> Option<Self> {
        if cap_bytes < min_slot_bytes.max(256) {
            return None;
        }
        Some(Self {
            gpu,
            cap_bytes,
            allocated_bytes: 0,
            buckets: HashMap::new(),
            alloc_capped: false,
        })
    }

    #[inline]
    fn used_bytes(&self) -> usize {
        self.allocated_bytes
    }

    #[inline]
    fn on_compute_synced(&mut self) {
        for b in self.buckets.values_mut() {
            b.on_compute_synced();
        }
    }

    #[inline]
    fn defer_free(&mut self, slot_bytes: usize, slot_idx: usize) {
        if let Some(b) = self.buckets.get_mut(&slot_bytes) {
            b.defer_free(slot_idx);
        }
    }

    /// Look up a resident expert for zero-copy streaming DMA (marks slot in-flight).
    fn get_for_stream(&mut self, key: ExpertKey, slot_bytes: usize) -> Option<(*const u8, usize)> {
        let b = self.buckets.get_mut(&slot_bytes)?;
        let &(slot_idx, len) = b.map.get(&key)?;
        if len != slot_bytes {
            return None;
        }
        b.mark_in_flight(slot_idx);
        Some((b.slot_ptr(slot_idx) as *const u8, len))
    }

    /// Remove a resident expert for VRAM promotion (defers slot recycling until next GPU sync).
    fn take_for_promotion(
        &mut self,
        key: ExpertKey,
        slot_bytes: usize,
    ) -> Option<(*const u8, usize)> {
        let b = self.buckets.get_mut(&slot_bytes)?;
        let &(slot_idx, len) = b.map.get(&key)?;
        if len != slot_bytes {
            return None;
        }
        b.map.remove(&key);
        b.defer_free(slot_idx);
        Some((b.slot_ptr(slot_idx) as *const u8, len))
    }

    /// Claim a writable pinned slot of exact size `slot_bytes` (reusing free slots, lazily
    /// growing ~32 MiB chunks up to shared `cap_bytes`, or FIFO-evicting inside this size class).
    /// Returns `(slot_idx, ptr, evicted_victim: Option<(ExpertKey, Vec<u8>)>)` so evicted Tier-1A
    /// pinned experts can spill cleanly into Tier-1B pageable RAM instead of being lost to NVMe!
    fn claim_slot(
        &mut self,
        slot_bytes: usize,
        victim_slab: Option<&mut BoundedRamPool>,
    ) -> Option<(usize, *mut u8, Option<(ExpertKey, Vec<u8>)>)> {
        let stride = slot_bytes.max(256);
        let b = self
            .buckets
            .entry(stride)
            .or_insert_with(|| PinnedSizeClass::new(stride));

        if let Some(slot_idx) = b.free_slots.pop_front() {
            b.mark_in_flight(slot_idx);
            return Some((slot_idx, b.slot_ptr(slot_idx), None));
        }

        if !self.alloc_capped && self.allocated_bytes + stride <= self.cap_bytes {
            let rem_slots = (self.cap_bytes - self.allocated_bytes) / stride;
            let n = b.chunk_slots.min(rem_slots);
            if n > 0 {
                let bytes = n * stride;
                match self.gpu.alloc_pinned(bytes) {
                    Ok(buf) => {
                        let base = b.allocated_slots;
                        b.chunks.push(buf);
                        b.allocated_slots += n;
                        self.allocated_bytes += bytes;
                        for i in 1..n {
                            b.free_slots.push_back(base + i);
                        }
                        b.mark_in_flight(base);
                        return Some((base, b.slot_ptr(base), None));
                    }
                    Err(_) => {
                        self.alloc_capped = true;
                    }
                }
            }
        }

        let attempts = b.order.len();
        for _ in 0..attempts {
            let cand_key = b.order.pop_front()?;
            let Some(&(slot_idx, len)) = b.map.get(&cand_key) else {
                continue;
            };
            if b.in_flight.contains(&slot_idx) {
                b.order.push_back(cand_key);
                continue;
            }
            b.map.remove(&cand_key);
            let ptr = b.slot_ptr(slot_idx);
            let victim = if let Some(pool) = victim_slab {
                let mut slab = pool.alloc_slab(len);
                unsafe {
                    slab.copy_from_slice(std::slice::from_raw_parts(ptr as *const u8, len));
                }
                Some((cand_key, slab))
            } else {
                None
            };
            b.mark_in_flight(slot_idx);
            return Some((slot_idx, ptr, victim));
        }
        None
    }

    /// Commit a freshly Direct-NVMe-populated pinned slot into Tier-1 RAM!
    fn commit_slot(&mut self, key: ExpertKey, slot_bytes: usize, slot_idx: usize) {
        if let Some(b) = self.buckets.get_mut(&slot_bytes.max(256)) {
            if let Some((old_slot, _)) = b.map.insert(key, (slot_idx, slot_bytes)) {
                if old_slot != slot_idx {
                    b.defer_free(old_slot);
                }
            }
            b.order.push_back(key);
            b.mark_in_flight(slot_idx);
        }
    }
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
    logits: Vec<f32>,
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
#[derive(Debug, Clone, Default)]
pub struct StepProfile {
    pub tokens: u64,
    pub embd_ms: f64,
    pub qkv_ms: f64,
    pub attn_cpu_ms: f64,
    pub attn_out_ms: f64,
    pub dense_mlp_ms: f64,
    pub moe_router_shexp_ms: f64,
    pub moe_nvme_ms: f64,
    pub moe_evict_dma_ms: f64,
    pub moe_gpu_ms: f64,
    pub lm_head_ms: f64,
    pub sampler_ms: f64,
}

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
    /// Per-layer native-quant expert layouts (exact byte sizes & offsets into `vram_expert_arena`)
    layer_expert_layouts: Vec<Option<LayerExpertLayout>>,
    /// Per-layer Loop-Aware S3-FIFO VRAM caches (eliminates cross-layer thrashing & VRAM padding!)
    layer_vram_caches: Vec<Option<S3FifoExpertCache>>,
    /// Per-layer cached routed experts stored natively in VRAM `(gate, up, down)`
    /// Declared BEFORE `vram_expert_arena` so all sub-views drop before the arena frees.
    layer_vram_buffers: Vec<HashMap<usize, GpuExpertSlot>>,
    /// Single contiguous pre-allocated VRAM arena for ALL routed expert slots across all MoE layers
    /// (zero per-miss `cuMemAlloc` and zero Windows WDDM Shared Memory spill!).
    vram_expert_arena: Option<DeviceBuffer>,
    /// Frequency counter for non-VRAM tail experts: promotes a tail expert into the VRAM arena
    /// only after `>= 4` hits so 1-hit cold experts stream via `d_stream_ring` without thrashing VRAM!
    tail_hit_counts: HashMap<ExpertKey, u8>,
    /// Zero-copy page-locked Tier-1 RAM arena (active on GPU runs — eliminates CPU memcpy + VirtualAlloc!)
    pinned_ram_pool: Option<PinnedRamPool>,
    /// Fallback pageable RAM pool (used only for CPU-only / non-native transcoded experts)
    ram_pool: BoundedRamPool,
    prefetcher: ExpertPrefetcher,
    kv_state: ModelKvState,
    /// Token IDs currently materialized in `kv_state` (invariant: `cached_tokens.len() == kv_state.pos`)
    cached_tokens: Vec<u32>,
    /// Lightweight CPU-side tensors (norms, attention sinks, tiny biases)
    resident_tensors: HashMap<String, Vec<u8>>,
    /// Pre-decoded f32 vectors for 1D norms & attention sinks (zero per-token allocation!)
    resident_f32: HashMap<String, Vec<f32>>,
    /// GPU-resident 1D f32 norms & attention sinks (~700 KiB total — enables 100% GPU attention!)
    resident_gpu_f32: HashMap<String, DeviceBuffer>,
    /// Per-layer FP16 GPU KV-cache (eliminates CPU GQA + 3/4 WDDM syncs per layer!)
    gpu_kv_caches: Vec<Option<GpuKvLayer>>,
    pub profile: StepProfile,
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

        // Allocate reusable VRAM scratchpad + page-locked pinned host staging ONCE
        // (moved after layer_meta + expert layouts so `h_experts` knows exact `max_slot_bytes`!)
        let max_in = h
            .max(q_dim)
            .max(config.dense_intermediate_size)
            .max(config.shared_expert_intermediate_size)
            .max(config.expert_intermediate_size)
            .max(1);
        let max_out = max_in.max(config.vocab_size).max(config.num_experts).max(1);

        // Preload lightweight CPU tensors (norms, attention sinks, routers) and
        // pin always-resident non-expert projection matrices ONCE into Blackwell GDDR7 VRAM
        // using ZERO-TRANSCODE native GGML GPU kernels whenever supported!
        let mut resident_tensors = HashMap::new();
        let mut resident_f32 = HashMap::new();
        let mut resident_gpu_f32 = HashMap::new();
        let mut resident_gpu_tensors = HashMap::new();
        let mut resident_vram_used: u64 = 0;

        let max_resident_vram: u64 = if let Some(rt) = &gpu {
            let (free, _) = rt.mem_info().unwrap_or((4 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024));
            // Keep at least 50% of free VRAM available for the routed expert arena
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
                            if let Some(rt) = &gpu {
                                if let Ok(dbuf) = rt.alloc_device(fvec.len() * 4) {
                                    if rt.upload_f32(&dbuf, &fvec).is_ok() {
                                        resident_gpu_f32.insert(name.clone(), dbuf);
                                    }
                                }
                            }
                            resident_f32.insert(name.clone(), fvec);
                        }
                    }
                    resident_tensors.insert(name.clone(), bytes);
                }
                continue;
            }

            // Pin always-resident 2D weights (attention, shared experts, dense layers, routers, LM head)
            // directly into Blackwell VRAM — ZERO CPU transcoding for all 15 native GPU dtypes!
            let is_always_resident_2d = info.dims.len() == 2
                && !name.contains("_exps")
                && !name.contains("engram")
                && !name.contains("token_embd");
            if is_always_resident_2d {
                if let Some(rt) = &gpu {
                    let cols = info.dims[0] as usize;
                    let rows = info.dims[1] as usize;
                    let use_native = BlackwellRuntime::supports_native_gpu_dtype(info.dtype, cols);
                    let target_dtype = if use_native {
                        info.dtype
                    } else if name.contains("ffn_gate_inp") && info.dtype == DType::F32 {
                        DType::F32
                    } else if name.contains("ffn_") && !name.contains("shexp") && !name.contains("gate_inp") {
                        DType::NVFP4
                    } else {
                        DType::Q8_0
                    };
                    let est_bytes = if use_native {
                        info.byte_size
                    } else {
                        (rows * target_dtype.bytes_for_elements(cols)) as u64
                    };
                    if resident_vram_used + est_bytes <= max_resident_vram {
                        if let Ok(raw) = readers[info.shard_index]
                            .read_vec_at(info.file_offset, info.byte_size as usize)
                        {
                            let packed = if use_native {
                                Ok((raw, 1.0f32))
                            } else {
                                match target_dtype {
                                    DType::NVFP4 => transcode_matrix_to_nvfp4(info.dtype, &raw, rows, cols),
                                    DType::Q8_0 => transcode_matrix_to_q8_0(info.dtype, &raw, rows, cols),
                                    _ => Ok((raw, 1.0)),
                                }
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
            logits: vec![0.0f32; config.vocab_size.max(1)],
        };

        // Compute exact native-quant expert byte layout for EVERY MoE layer!
        // Zero NVFP4 bloat: IQ2_XXS uses 728 KiB instead of 1,728 KiB (2.37x smaller!).
        let align256 = |n: usize| (n + 255) & !255;
        let inter = config.expert_intermediate_size;
        let num_experts = config.num_experts.max(1);
        let mut layer_expert_layouts: Vec<Option<LayerExpertLayout>> =
            Vec::with_capacity(config.num_physical_layers);
        let mut max_slot_bytes: usize = 256;
        let mut total_all_experts_bytes: u64 = 0;
        let mut moe_layer_indices: Vec<usize> = Vec::new();

        for (l, meta) in layer_meta.iter().enumerate() {
            if let Some((g_info, u_info, d_info)) = &meta.exps_info {
                let g_is_native = BlackwellRuntime::supports_native_gpu_dtype(g_info.dtype, h);
                let u_is_native = BlackwellRuntime::supports_native_gpu_dtype(u_info.dtype, h);
                let d_is_native = BlackwellRuntime::supports_native_gpu_dtype(d_info.dtype, inter);
                let g_gpu_dtype = if g_is_native { g_info.dtype } else { DType::NVFP4 };
                let u_gpu_dtype = if u_is_native { u_info.dtype } else { DType::NVFP4 };
                let d_gpu_dtype = if d_is_native { d_info.dtype } else { DType::NVFP4 };
                let g_bytes = inter * g_gpu_dtype.bytes_for_elements(h);
                let u_bytes = inter * u_gpu_dtype.bytes_for_elements(h);
                let d_bytes = h * d_gpu_dtype.bytes_for_elements(inter);
                let g_off = 0usize;
                let u_off = align256(g_bytes);
                let d_off = u_off + align256(u_bytes);
                let slot_bytes = align256(d_off + d_bytes).max(256);
                max_slot_bytes = max_slot_bytes.max(slot_bytes);
                total_all_experts_bytes += (num_experts as u64) * (slot_bytes as u64);
                moe_layer_indices.push(l);
                layer_expert_layouts.push(Some(LayerExpertLayout {
                    g_gpu_dtype,
                    u_gpu_dtype,
                    d_gpu_dtype,
                    g_is_native,
                    u_is_native,
                    d_is_native,
                    g_bytes,
                    u_bytes,
                    d_bytes,
                    g_off,
                    u_off,
                    d_off,
                    slot_bytes,
                    arena_base: 0,
                    vram_slots: 0,
                }));
            } else {
                layer_expert_layouts.push(None);
            }
        }

        // Allocate per-layer FP16 GPU KV-cache (~228 MiB for Flint 1.1 at 8192 ctx!)
        // Enables 100% GPU attention (QK-norm + RoPE + KV-push + Flash-Decode GQA + O-proj)
        // with ZERO CPU round-trips!
        let mut gpu_kv_caches: Vec<Option<GpuKvLayer>> =
            Vec::with_capacity(config.num_physical_layers);
        let mut gpu_kv_budget: usize = 384 * 1024 * 1024;
        for l in 0..config.num_physical_layers {
            let mut allocated = None;
            if let Some(rt) = &gpu {
                if config.head_dim > 0 && config.head_dim <= 256 {
                    let cap_opt = match config.layer_attention[l] {
                        AttentionKind::SlidingWindow { window, .. } => {
                            Some((window.min(engine_cfg.context_length).max(1), Some(window)))
                        }
                        AttentionKind::FullGqa | AttentionKind::QwenSparseAttention => {
                            Some((engine_cfg.context_length.max(1), None))
                        }
                        AttentionKind::GatedDeltaNet => None,
                    };
                    if let Some((cap, sw)) = cap_opt {
                        let kv_bytes = cap * kv_dim.max(1) * 2; // FP16
                        if kv_bytes * 2 <= gpu_kv_budget {
                            if let (Ok(d_k), Ok(d_v)) =
                                (rt.alloc_device(kv_bytes), rt.alloc_device(kv_bytes))
                            {
                                gpu_kv_budget = gpu_kv_budget.saturating_sub(kv_bytes * 2);
                                allocated = Some(GpuKvLayer {
                                    d_k,
                                    d_v,
                                    max_slots: cap,
                                    sliding_window: sw,
                                    seq_len: 0,
                                });
                            }
                        }
                    }
                }
            }
            gpu_kv_caches.push(allocated);
        }

        // Allocate reusable GPU scratchpad + page-locked pinned host staging ONCE!
        let batch_act_cap = max_in.max(config.top_k.max(1) * inter.max(1));
        let gpu_scratch = if let Some(rt) = &gpu {
            let allocs_base = (
                rt.alloc_device(h.max(1) * 4),
                rt.alloc_device(q_dim.max(1) * 4),
            );
            let allocs = (
                rt.alloc_device(max_in * 4),
                rt.alloc_device(max_in * 4),
                rt.alloc_device(q_dim.max(1) * 4),
                rt.alloc_device(k_cap * 4),
                rt.alloc_device(k_cap * 4),
                rt.alloc_device(batch_act_cap * 4),
                rt.alloc_device(batch_act_cap * 4),
                rt.alloc_device(batch_act_cap * 4),
                rt.alloc_device(max_out * 4),
                rt.alloc_device(h.max(1) * 4),
                rt.alloc_device(config.num_experts.max(1) * 4),
            );
            let pinned_allocs = (
                rt.alloc_pinned(max_in * 4),
                rt.alloc_pinned(max_out * 4),
                rt.alloc_pinned(q_dim.max(1) * 4),
                rt.alloc_pinned(k_cap * 4),
                rt.alloc_pinned(k_cap * 4),
            );
            let exp_buf_count = config.top_k.clamp(1, 8);
            let mut h_experts = Vec::with_capacity(exp_buf_count);
            let mut exp_ok = true;
            for _ in 0..exp_buf_count {
                match rt.alloc_pinned(max_slot_bytes) {
                    Ok(p) => h_experts.push(p),
                    Err(_) => {
                        exp_ok = false;
                        break;
                    }
                }
            }
            let d_stream_ring_res = rt.alloc_device(exp_buf_count * max_slot_bytes);
            if exp_ok {
                if let (
                    (Ok(d_hidden), Ok(d_ctx), Ok(d_stream_ring)),
                    (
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
                    ),
                    (Ok(h_in), Ok(h_out), Ok(h_q), Ok(h_k), Ok(h_v)),
                ) = ((allocs_base.0, allocs_base.1, d_stream_ring_res), allocs, pinned_allocs)
                {
                    Some(GpuScratch {
                        d_hidden,
                        d_ctx,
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
                        d_stream_ring,
                        stream_slot_stride: max_slot_bytes,
                        staging: Mutex::new(PinnedStaging {
                            h_in,
                            h_out,
                            h_q,
                            h_k,
                            h_v,
                            h_experts,
                        }),
                        x_cap: max_in,
                        y_cap: max_out,
                        batch_act_cap,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Pre-allocate ONE single contiguous VRAM arena partitioned across all MoE layers
        // with exact per-layer native expert sizes!
        // Keeping ~1.5 GiB WDDM headroom on Windows guarantees 100% dedicated GDDR7 residency
        // (~7.6–8.2 GiB arena on RTX 5070 = 67–72% of ALL Flint 1.1 experts in GDDR7!).
        let pinned_set: std::collections::HashSet<u16> =
            config.pinned_loop_layers().into_iter().collect();
        let explicit_small_cap = if engine_cfg.vram_expert_slots < 2048 {
            Some(engine_cfg.vram_expert_slots.max(1))
        } else {
            None
        };

        let mut vram_expert_arena: Option<DeviceBuffer> = None;
        if let Some(rt) = &gpu {
            if !moe_layer_indices.is_empty() && total_all_experts_bytes > 0 {
                let (free, _) =
                    rt.mem_info().unwrap_or((4 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024));
                let headroom: u64 = if cfg!(windows) {
                    1280 * 1024 * 1024 // 1.25 GiB WDDM headroom prevents output.weight spill to System RAM!
                } else {
                    512 * 1024 * 1024
                };
                let mut budget = free.saturating_sub(headroom).min(total_all_experts_bytes);

                // Respect explicit small slot cap (e.g. unit tests)
                if let Some(cap) = explicit_small_cap {
                    let avg_slot = (total_all_experts_bytes / (moe_layer_indices.len() * num_experts) as u64).max(256);
                    budget = budget.min(cap as u64 * avg_slot);
                }

                // Partition budget proportionally (giving pinned looped layers priority!)
                let mut scale = 1.0f64;
                for _attempt in 0..8 {
                    let try_budget = ((budget as f64) * scale) as u64;
                    if try_budget < max_slot_bytes as u64 {
                        break;
                    }
                    // Assign slots per MoE layer
                    let mut pinned_bytes: u64 = 0;
                    let mut non_pinned_bytes: u64 = 0;
                    for &l in &moe_layer_indices {
                        let full = (num_experts as u64) * (layer_expert_layouts[l].unwrap().slot_bytes as u64);
                        if pinned_set.contains(&(l as u16)) {
                            pinned_bytes += full;
                        } else {
                            non_pinned_bytes += full;
                        }
                    }

                    let (pinned_ratio, non_pinned_ratio) = if pinned_bytes > 0 && try_budget > pinned_bytes {
                        let rem = try_budget - pinned_bytes;
                        (1.0f64, ((rem as f64) / (non_pinned_bytes.max(1) as f64)).min(1.0))
                    } else {
                        let r = ((try_budget as f64) / (total_all_experts_bytes as f64)).min(1.0);
                        (r, r)
                    };

                    let mut cursor = 0usize;
                    let mut planned: Vec<(usize, usize, usize)> = Vec::with_capacity(moe_layer_indices.len());
                    for &l in &moe_layer_indices {
                        let lay = layer_expert_layouts[l].unwrap();
                        let ratio = if pinned_set.contains(&(l as u16)) {
                            pinned_ratio
                        } else {
                            non_pinned_ratio
                        };
                        let mut slots = ((num_experts as f64) * ratio).floor() as usize;
                        slots = slots.clamp(1, num_experts);
                        if let Some(cap) = explicit_small_cap {
                            let per_layer_cap = (cap / moe_layer_indices.len()).max(1);
                            slots = slots.min(per_layer_cap);
                        }
                        let bytes = slots * lay.slot_bytes;
                        if (cursor as u64) + (bytes as u64) > try_budget && slots > 1 {
                            slots = (((try_budget.saturating_sub(cursor as u64)) / lay.slot_bytes as u64) as usize)
                                .clamp(1, num_experts);
                        }
                        let final_bytes = slots * lay.slot_bytes;
                        planned.push((l, cursor, slots));
                        cursor += final_bytes;
                    }

                    if cursor > 0 {
                        if let Ok(arena) = rt.alloc_device(cursor) {
                            for (l, base, slots) in planned {
                                if let Some(lay) = &mut layer_expert_layouts[l] {
                                    lay.arena_base = base;
                                    lay.vram_slots = slots;
                                }
                            }
                            vram_expert_arena = Some(arena);
                            break;
                        }
                    }
                    scale *= 0.85;
                }
            }
        }

        // Build per-layer S3-FIFO caches & VRAM slot maps
        let mut layer_vram_caches: Vec<Option<S3FifoExpertCache>> =
            Vec::with_capacity(config.num_physical_layers);
        let mut layer_vram_buffers: Vec<HashMap<usize, GpuExpertSlot>> =
            Vec::with_capacity(config.num_physical_layers);
        for l in 0..config.num_physical_layers {
            if let Some(lay) = layer_expert_layouts[l] {
                let slots = if lay.vram_slots > 0 {
                    lay.vram_slots
                } else {
                    (engine_cfg.vram_expert_slots / moe_layer_indices.len().max(1)).clamp(1, num_experts)
                };
                let pin_iter: Vec<u16> = if pinned_set.contains(&(l as u16)) {
                    vec![l as u16]
                } else {
                    Vec::new()
                };
                layer_vram_caches.push(Some(S3FifoExpertCache::new(
                    slots,
                    lay.slot_bytes as u64,
                    pin_iter,
                )));
            } else {
                layer_vram_caches.push(None);
            }
            layer_vram_buffers.push(HashMap::new());
        }

        // On Windows WDDM, cap page-locked `cuMemHostAlloc` at 1.0 GiB so WDDM never evicts
        // resident GDDR7 tensors (like the 252 MiB LM head!) to System RAM, and give the remaining
        // budget (up to strict `ram_cap_bytes`, <= 2.0 GiB total) to pageable Tier-1B `ram_pool`!
        let pinned_cap_bytes = if cfg!(windows) {
            engine_cfg.ram_cap_bytes.min(1280 * 1024 * 1024)
        } else {
            engine_cfg.ram_cap_bytes
        };
        let pinned_ram_pool = if let Some(rt) = &gpu {
            if !moe_layer_indices.is_empty() && max_slot_bytes > 256 {
                PinnedRamPool::new(Arc::clone(rt), pinned_cap_bytes, max_slot_bytes)
            } else {
                None
            }
        } else {
            None
        };
        let pageable_cap_bytes = if pinned_ram_pool.is_some() {
            engine_cfg.ram_cap_bytes.saturating_sub(pinned_cap_bytes)
        } else {
            engine_cfg.ram_cap_bytes
        };
        let ram_pool = BoundedRamPool::new(pageable_cap_bytes);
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
            layer_expert_layouts,
            layer_vram_caches,
            layer_vram_buffers,
            vram_expert_arena,
            tail_hit_counts: HashMap::new(),
            pinned_ram_pool,
            ram_pool,
            prefetcher: ExpertPrefetcher::new(),
            kv_state,
            cached_tokens: Vec::new(),
            resident_tensors,
            resident_f32,
            resident_gpu_f32,
            gpu_kv_caches,
            profile: StepProfile::default(),
        })
    }

    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn is_direct_io_active(&self) -> bool {
        self.readers.first().map(|r| r.is_direct()).unwrap_or(false)
    }

    pub fn cache_stats(&self) -> CacheStats {
        let mut s = CacheStats::default();
        for c in self.layer_vram_caches.iter().flatten() {
            s.vram_hits += c.stats.vram_hits;
            s.ram_hits += c.stats.ram_hits;
            s.nvme_fetches += c.stats.nvme_fetches;
            s.evictions += c.stats.evictions;
            s.prefetch_issued += c.stats.prefetch_issued;
            s.prefetch_hits += c.stats.prefetch_hits;
            s.vram_used_bytes += c.stats.vram_used_bytes;
            s.vram_capacity_bytes += c.stats.vram_capacity_bytes;
            s.pinned_slots += c.stats.pinned_slots;
            s.active_vram_slots += c.stats.active_vram_slots;
            s.max_vram_slots += c.stats.max_vram_slots;
        }
        s.ram_used_bytes = self
            .pinned_ram_pool
            .as_ref()
            .map(|p| p.used_bytes())
            .unwrap_or(0) as u64
            + self.ram_pool.used_bytes() as u64;
        s.ram_cap_bytes = self.engine_cfg.ram_cap_bytes as u64;
        s
    }

    pub fn reset_kv(&mut self) {
        self.kv_state.reset();
        for gkv in self.gpu_kv_caches.iter_mut().flatten() {
            gkv.seq_len = 0;
        }
        self.cached_tokens.clear();
    }

    fn truncate_kv_to(&mut self, new_pos: usize) {
        self.kv_state.truncate(new_pos);
        for gkv in self.gpu_kv_caches.iter_mut().flatten() {
            gkv.seq_len = gkv.seq_len.min(new_pos);
        }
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

    /// Execute `out[..rows] = W[rows, cols] * x[..cols]` into a reusable output slice
    /// using async pinned staging (1 single `sync_compute()` total!).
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
                let mut st = scratch.staging.lock().unwrap();
                st.h_in.as_mut_f32_slice()[..cols].copy_from_slice(&x[..cols]);
                gpu.upload_f32_compute_async(&scratch.d_x, &st.h_in, cols)?;
                launch_resident_gemv(gpu, res, &scratch.d_x, &scratch.d_out)?;
                gpu.download_f32_compute_async(&scratch.d_out, &mut st.h_out, rows)?;
                gpu.sync_compute()?;
                out[..rows].copy_from_slice(&st.h_out.as_f32_slice()[..rows]);
                return Ok(());
            }
        }

        let Some((info, bytes)) = self.read_tensor_bytes(name) else {
            out[..rows].fill(0.0);
            return Ok(());
        };
        matvec_quantized_cpu(info.dtype, &bytes, rows, cols, &x[..cols], &mut out[..rows])
    }

    /// Batched Q + K + V projection on GPU: async pinned upload + Q/K/V GEMVs + 3 async pinned
    /// downloads -> **1 single `sync_compute()`** total!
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
                let mut st = scratch.staging.lock().unwrap();
                st.h_in.as_mut_f32_slice()[..cols].copy_from_slice(&x[..cols]);
                gpu.upload_f32_compute_async(&scratch.d_x, &st.h_in, cols)?;
                launch_resident_gemv(gpu, q_res, &scratch.d_x, &scratch.d_q)?;
                launch_resident_gemv(gpu, k_res, &scratch.d_x, &scratch.d_k)?;
                launch_resident_gemv(gpu, v_res, &scratch.d_x, &scratch.d_v)?;
                gpu.download_f32_compute_async(&scratch.d_q, &mut st.h_q, q_rows)?;
                gpu.download_f32_compute_async(&scratch.d_k, &mut st.h_k, kv_rows)?;
                gpu.download_f32_compute_async(&scratch.d_v, &mut st.h_v, kv_rows)?;
                gpu.sync_compute()?;
                q_out[..q_rows].copy_from_slice(&st.h_q.as_f32_slice()[..q_rows]);
                k_out[..kv_rows].copy_from_slice(&st.h_k.as_f32_slice()[..kv_rows]);
                v_out[..kv_rows].copy_from_slice(&st.h_v.as_f32_slice()[..kv_rows]);
                return Ok(());
            }
        }

        self.matvec_tensor_into(q_name, x, q_rows, cols, q_out)?;
        self.matvec_tensor_into(k_name, x, kv_rows, cols, k_out)?;
        self.matvec_tensor_into(v_name, x, kv_rows, cols, v_out)?;
        Ok(())
    }

    /// Run a dense MLP or shared expert 100% on GPU (`gate` + `up` + activation + `down` +
    /// pinned async upload/download -> **1 single `sync_compute()`** total!).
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
                let mut st = scratch.staging.lock().unwrap();
                st.h_in.as_mut_f32_slice()[..h].copy_from_slice(&x[..h]);
                gpu.upload_f32_compute_async(&scratch.d_x2, &st.h_in, h)?;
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
                gpu.download_f32_compute_async(&scratch.d_out, &mut st.h_out, h)?;
                gpu.sync_compute()?;
                out[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                return Ok(());
            }
        }

        // CPU fallback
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

    /// Execute one MoE layer's Router + Shared Expert + Top-K Routed Experts with
    /// ZERO-TRANSCODE native GGML GPU kernels, exact per-layer contiguous VRAM arena,
    /// batched Exclusive Victim D2H, and zero-sync GPU residual pipelining!
    fn run_moe_ffn_layer(
        &mut self,
        layer: usize,
        prev_layer_id: &mut Option<u16>,
        prev_active_experts: &mut Vec<u16>,
        d_hidden_live: &mut bool,
        d_x2_preloaded: bool,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let num_experts = self.config.num_experts;
        let si = self.config.shared_expert_intermediate_size;
        let activation = self.config.activation;

        let has_shexp = self.layer_meta[layer].has_shexp;
        let mut shexp_done_on_gpu = false;
        let mut d_x2_loaded = d_x2_preloaded;
        let mut d_accum_has_data = false;
        let mut phase_a_synced = false;

        // Phase A: Batch (previous layer's queued work + this layer's GPU attention +)
        //          Router + 100% GPU Shared Expert -> ONE single `sync_compute()`!
        let t_phase_a = Instant::now();
        if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
            if let Some(router_res) = self.resident_gpu_tensors.get(&self.layer_meta[layer].ffn_gate_inp) {
                if router_res.rows == num_experts && router_res.cols == h && h <= scratch.x_cap {
                    let mut st = scratch.staging.lock().unwrap();
                    if !d_x2_loaded {
                        st.h_in.as_mut_f32_slice()[..h].copy_from_slice(&self.cpu_scratch.normed[..h]);
                        gpu.upload_f32_compute_async(&scratch.d_x2, &st.h_in, h)?;
                        d_x2_loaded = true;
                    }

                    launch_resident_gemv(gpu, router_res, &scratch.d_x2, &scratch.d_router)?;
                    // Start router logits D2H + record `ev_router_ready` BEFORE Shared Expert
                    // so CPU wakes up and starts routing/DMA/NVMe WHILE RTX 5070 runs Shared Expert!
                    gpu.download_f32_compute_async(&scratch.d_router, &mut st.h_out, num_experts)?;
                    gpu.record_router_ready()?;

                    // Queue 100% GPU Shared Expert DIRECTLY into `d_accum` (eliminates BOTH
                    // `launch_zero_f32` AND `launch_add_f32` — 94 fewer launches/tok!)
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
                                && si <= scratch.batch_act_cap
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
                                    if sg.dtype == su.dtype
                                        && sg.tensor_scale == 1.0
                                        && su.tensor_scale == 1.0
                                        && BlackwellRuntime::supports_batched_moe_dtype(sg.dtype, h)
                                    {
                                        gpu.launch_moe_gate_up_batched(
                                            sg.dtype,
                                            &[sg.buf.ptr],
                                            &[su.buf.ptr],
                                            &scratch.d_x2,
                                            &scratch.d_g,
                                            &scratch.d_u,
                                            si as u32,
                                            h as u32,
                                            1.0,
                                        )?;
                                    } else {
                                        launch_resident_gemv(gpu, sg, &scratch.d_x2, &scratch.d_g)?;
                                        launch_resident_gemv(gpu, su, &scratch.d_x2, &scratch.d_u)?;
                                    }
                                    match activation {
                                        FfnActivation::SwiGlu => {
                                            gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, si as u32)?;
                                        }
                                        FfnActivation::GeGlu => {
                                            gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, si as u32)?;
                                        }
                                    }
                                }
                                // Write shared-expert output directly into `d_accum`!
                                launch_resident_gemv(gpu, sd, &scratch.d_act, &scratch.d_accum)?;
                                shexp_done_on_gpu = true;
                                d_accum_has_data = true;
                            }
                        }
                    }

                    gpu.sync_router_ready()?;
                    phase_a_synced = true;
                    self.cpu_scratch.router_logits[..num_experts]
                        .copy_from_slice(&st.h_out.as_f32_slice()[..num_experts]);
                }
            }
        }
        if phase_a_synced {
            if let Some(pool) = &mut self.pinned_ram_pool {
                pool.on_compute_synced();
            }
        }

        // Fallback if router wasn't resident on GPU
        if !d_x2_loaded {
            if *d_hidden_live {
                if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                    let mut st = scratch.staging.lock().unwrap();
                    gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                    gpu.sync_compute()?;
                    self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                    *d_hidden_live = false;
                }
            }
            let normed_copy = self.cpu_scratch.normed[..h].to_vec();
            let mut r_logits = vec![0.0f32; num_experts];
            let router_name = self.layer_meta[layer].ffn_gate_inp.clone();
            self.matvec_tensor_into(&router_name, &normed_copy, num_experts, h, &mut r_logits)?;
            self.cpu_scratch.router_logits[..num_experts].copy_from_slice(&r_logits);
        }
        self.profile.moe_router_shexp_ms += t_phase_a.elapsed().as_secs_f64() * 1000.0;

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
            let pl_idx = pred_key.layer as usize;
            if let Some(Some(c)) = self.layer_vram_caches.get_mut(pl_idx) {
                c.stats.prefetch_issued += 1;
                if c.contains(pred_key).is_some() {
                    c.stats.prefetch_hits += 1;
                }
            }
        }
        *prev_layer_id = Some(layer as u16);
        *prev_active_experts = active_ids;

        // Phase B & C: Batched Zero-Transcode Native GPU MoE path (both SwiGLU & GeGLU!)
        let gpu_batched_possible = self.gpu.is_some()
            && self.gpu_scratch.is_some()
            && self.layer_meta[layer].exps_info.is_some()
            && self.layer_expert_layouts[layer].is_some()
            && self.layer_vram_caches[layer].is_some();

        if gpu_batched_possible {
            let (g_info, u_info, d_info) = self.layer_meta[layer].exps_info.clone().unwrap();
            let layout = self.layer_expert_layouts[layer].unwrap();
            let g_disk_stride = g_info.dtype.bytes_for_elements(h) * inter;
            let u_disk_stride = u_info.dtype.bytes_for_elements(h) * inter;
            let d_disk_stride = d_info.dtype.bytes_for_elements(inter) * h;

            // Ensure `d_x2` holds `normed`
            if !d_x2_loaded {
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                let mut st = scratch.staging.lock().unwrap();
                st.h_in.as_mut_f32_slice()[..h].copy_from_slice(&self.cpu_scratch.normed[..h]);
                gpu.upload_f32_compute_async(&scratch.d_x2, &st.h_in, h)?;
            }

            let can_write_hidden = *d_hidden_live && !(has_shexp && !shexp_done_on_gpu);
            let fully_native = layout.is_fully_native();

            // 1. Two-pass partition for TRUE 3-WAY HARDWARE OVERLAP:
            //    Pass 1: Collect all VRAM-arena hits (`vram_hits`) immediately.
            //    Pass 2: Issue ZERO-COPY pinned H2D transfers onto `dma_stream` for Tier-1 RAM hits
            //            and claim writable pinned slots for cold Tier-2 NVMe misses!
            let mut vram_hits: Vec<(usize, f32)> = Vec::with_capacity(selected.len());
            let mut misses_to_resolve: Vec<(usize, f32)> = Vec::new();
            let mut stage2_vram_slots: Vec<(usize, f32)> = Vec::new();
            let mut stage2_stream_slots: Vec<(GpuExpertSlot, f32)> = Vec::new();
            // (exp_id, weight, promote_to_vram, optional_pinned_slot: Option<(slot_idx, ptr_usize)>, fallback_vec)
            let mut nvme_misses: Vec<(usize, f32, bool, Option<(usize, usize)>, Vec<u8>)> =
                Vec::new();
            let mut stream_idx_next = 0usize;
            let mut h_exp_idx_next = 0usize;
            let mut dma_queued = false;
            let mut dma_synced_from_compute = phase_a_synced;

            let t_partition_dma = Instant::now();
            // Pass 1: Identify all VRAM hits first
            {
                let cache = self.layer_vram_caches[layer].as_mut().unwrap();
                for &(exp_id, weight) in &selected {
                    let key = ExpertKey::new(layer, exp_id);
                    if let Some(existing_slot_id) = cache.contains(key) {
                        if self.layer_vram_buffers[layer].contains_key(&existing_slot_id) {
                            if let SlotDecision::Hit { slot_id } = cache.access(key) {
                                vram_hits.push((slot_id, weight));
                                continue;
                            }
                        }
                    }
                    misses_to_resolve.push((exp_id, weight));
                }
            }

            // FAST PATH (majority of warm layers!): 100% VRAM hit -> ONE 3-kernel batched launch
            // straight into `d_hidden`, ZERO DMA, ZERO sync!!
            if misses_to_resolve.is_empty() {
                self.profile.moe_evict_dma_ms += t_partition_dma.elapsed().as_secs_f64() * 1000.0;
                let t_gpu_exp = Instant::now();
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                launch_moe_batch_group(
                    gpu,
                    scratch,
                    &self.layer_vram_buffers[layer],
                    &vram_hits,
                    &[],
                    h,
                    inter,
                    activation,
                    &mut d_accum_has_data,
                    can_write_hidden,
                )?;
                if can_write_hidden {
                    self.profile.moe_gpu_ms += t_gpu_exp.elapsed().as_secs_f64() * 1000.0;
                    return Ok(());
                }
                {
                    let mut st = scratch.staging.lock().unwrap();
                    gpu.download_f32_compute_async(&scratch.d_accum, &mut st.h_out, h)?;
                    gpu.sync_compute()?;
                    self.cpu_scratch.ffn_accum[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                }
                if let Some(pool) = &mut self.pinned_ram_pool {
                    pool.on_compute_synced();
                }
                self.profile.moe_gpu_ms += t_gpu_exp.elapsed().as_secs_f64() * 1000.0;
                // Fall through to shared-expert CPU fallback below
                if has_shexp && !shexp_done_on_gpu {
                    if *d_hidden_live {
                        let mut st = scratch.staging.lock().unwrap();
                        gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                        gpu.sync_compute()?;
                        self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                        *d_hidden_live = false;
                    }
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

            // Pass 2: Resolve misses (Zero-Copy Pinned Tier-1 RAM hits -> immediate `dma_stream`!)
            {
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                let max_stream_slots = scratch.d_stream_ring.len / scratch.stream_slot_stride.max(1);
                for &(exp_id, weight) in &misses_to_resolve {
                    let key = ExpertKey::new(layer, exp_id);
                    let vram_has_free = !self.layer_vram_caches[layer].as_ref().unwrap().is_full();
                    let promote_to_vram = if vram_has_free {
                        true
                    } else {
                        let cnt = self.tail_hit_counts.entry(key).or_insert(0);
                        *cnt = cnt.saturating_add(1);
                        if *cnt >= 4 {
                            self.tail_hit_counts.remove(&key);
                            true
                        } else {
                            false
                        }
                    };

                    // (b1) Zero-Copy Pinned Tier-1 RAM Hit -> direct `dma_stream` H2D (0 memcpy!)
                    if fully_native {
                        if let Some(pool) = &mut self.pinned_ram_pool {
                            if promote_to_vram && self.vram_expert_arena.is_some() {
                                if let Some((src_ptr, payload_len)) =
                                    pool.take_for_promotion(key, layout.slot_bytes)
                                {
                                    self.layer_vram_caches[layer].as_mut().unwrap().stats.ram_hits += 1;
                                    let slot_id = match self.layer_vram_caches[layer]
                                        .as_mut()
                                        .unwrap()
                                        .access(key)
                                    {
                                        SlotDecision::Hit { slot_id }
                                        | SlotDecision::Miss { slot_id, .. } => slot_id,
                                    };
                                    // Edge-case guard when `layer_vram_slots < top_k`
                                    if vram_hits.iter().any(|&(sid, _)| sid == slot_id)
                                        || stage2_vram_slots.iter().any(|&(sid, _)| sid == slot_id)
                                    {
                                        if !vram_hits.is_empty() {
                                            launch_moe_batch_group(
                                                gpu,
                                                scratch,
                                                &self.layer_vram_buffers[layer],
                                                &vram_hits,
                                                &[],
                                                h,
                                                inter,
                                                activation,
                                                &mut d_accum_has_data,
                                                false,
                                            )?;
                                            vram_hits.clear();
                                        }
                                        if dma_queued {
                                            gpu.sync_dma_into_compute()?;
                                            dma_queued = false;
                                        }
                                        if !stage2_vram_slots.is_empty() || !stage2_stream_slots.is_empty() {
                                            launch_moe_batch_group(
                                                gpu,
                                                scratch,
                                                &self.layer_vram_buffers[layer],
                                                &stage2_vram_slots,
                                                &stage2_stream_slots,
                                                h,
                                                inter,
                                                activation,
                                                &mut d_accum_has_data,
                                                false,
                                            )?;
                                            stage2_vram_slots.clear();
                                            stage2_stream_slots.clear();
                                            stream_idx_next = 0;
                                        }
                                        gpu.sync_compute()?;
                                        dma_synced_from_compute = true;
                                    }
                                    let arena = self.vram_expert_arena.as_ref().unwrap();
                                    let slot_base = layout.arena_base + slot_id * layout.slot_bytes;
                                    if slot_base + layout.slot_bytes <= arena.len {
                                        if !dma_synced_from_compute {
                                            gpu.sync_compute_into_dma()?;
                                            dma_synced_from_compute = true;
                                        }
                                        let slot_view = arena.sub_view(slot_base, layout.slot_bytes);
                                        unsafe {
                                            gpu.upload_pinned_ptr_async(
                                                &slot_view,
                                                src_ptr,
                                                payload_len,
                                                true,
                                            )?;
                                        }
                                        dma_queued = true;
                                        self.layer_vram_buffers[layer].insert(
                                            slot_id,
                                            GpuExpertSlot {
                                                dg: arena.sub_view(slot_base + layout.g_off, layout.g_bytes),
                                                g_dtype: layout.g_gpu_dtype,
                                                s_gate: 1.0,
                                                du: arena.sub_view(slot_base + layout.u_off, layout.u_bytes),
                                                u_dtype: layout.u_gpu_dtype,
                                                s_up: 1.0,
                                                dd: arena.sub_view(slot_base + layout.d_off, layout.d_bytes),
                                                d_dtype: layout.d_gpu_dtype,
                                                s_down: 1.0,
                                            },
                                        );
                                        stage2_vram_slots.push((slot_id, weight));
                                        continue;
                                    }
                                }
                            } else if let Some((src_ptr, payload_len)) =
                                pool.get_for_stream(key, layout.slot_bytes)
                            {
                                self.layer_vram_caches[layer].as_mut().unwrap().stats.ram_hits += 1;
                                if stream_idx_next >= max_stream_slots {
                                    if !vram_hits.is_empty() {
                                        launch_moe_batch_group(
                                            gpu, scratch, &self.layer_vram_buffers[layer],
                                            &vram_hits, &[], h, inter, activation, &mut d_accum_has_data, false,
                                        )?;
                                        vram_hits.clear();
                                    }
                                    if dma_queued {
                                        gpu.sync_dma_into_compute()?;
                                    }
                                    launch_moe_batch_group(
                                        gpu, scratch, &self.layer_vram_buffers[layer],
                                        &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                                    )?;
                                    stage2_vram_slots.clear();
                                    stage2_stream_slots.clear();
                                    gpu.sync_compute()?;
                                    stream_idx_next = 0;
                                    dma_synced_from_compute = true;
                                }
                                if !dma_synced_from_compute {
                                    gpu.sync_compute_into_dma()?;
                                    dma_synced_from_compute = true;
                                }
                                let sidx = stream_idx_next;
                                stream_idx_next += 1;
                                let ring_off = sidx * scratch.stream_slot_stride;
                                let dst_view = scratch.d_stream_ring.sub_view(ring_off, payload_len);
                                unsafe {
                                    gpu.upload_pinned_ptr_async(&dst_view, src_ptr, payload_len, true)?;
                                }
                                dma_queued = true;
                                stage2_stream_slots.push((
                                    GpuExpertSlot {
                                        dg: scratch.d_stream_ring.sub_view(ring_off + layout.g_off, layout.g_bytes),
                                        g_dtype: layout.g_gpu_dtype,
                                        s_gate: 1.0,
                                        du: scratch.d_stream_ring.sub_view(ring_off + layout.u_off, layout.u_bytes),
                                        u_dtype: layout.u_gpu_dtype,
                                        s_up: 1.0,
                                        dd: scratch.d_stream_ring.sub_view(ring_off + layout.d_off, layout.d_bytes),
                                        d_dtype: layout.d_gpu_dtype,
                                        s_down: 1.0,
                                    },
                                    weight,
                                ));
                                continue;
                            }
                        }
                        // (b2) Tier-1B Pageable RAM Hit (overflow from 1 GiB Tier-1A Pinned RAM!)
                        //      Still 10x faster than NVMe & consumes ZERO WDDM GPU commit!
                        let ram_hit_len = self
                            .ram_pool
                            .get(key)
                            .filter(|s| s.len() == layout.slot_bytes)
                            .map(|s| s.len());
                        if let Some(payload_len) = ram_hit_len {
                            self.layer_vram_caches[layer].as_mut().unwrap().stats.ram_hits += 1;
                            if promote_to_vram && self.vram_expert_arena.is_some() {
                                let packed = self.ram_pool.take(key).unwrap();
                                let slot_id = match self.layer_vram_caches[layer]
                                    .as_mut()
                                    .unwrap()
                                    .access(key)
                                {
                                    SlotDecision::Hit { slot_id }
                                    | SlotDecision::Miss { slot_id, .. } => slot_id,
                                };
                                if vram_hits.iter().any(|&(sid, _)| sid == slot_id)
                                    || stage2_vram_slots.iter().any(|&(sid, _)| sid == slot_id)
                                {
                                    if !vram_hits.is_empty() {
                                        launch_moe_batch_group(
                                            gpu, scratch, &self.layer_vram_buffers[layer],
                                            &vram_hits, &[], h, inter, activation, &mut d_accum_has_data, false,
                                        )?;
                                        vram_hits.clear();
                                    }
                                    if dma_queued {
                                        gpu.sync_dma_into_compute()?;
                                        dma_queued = false;
                                    }
                                    if !stage2_vram_slots.is_empty() || !stage2_stream_slots.is_empty() {
                                        launch_moe_batch_group(
                                            gpu, scratch, &self.layer_vram_buffers[layer],
                                            &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                                        )?;
                                        stage2_vram_slots.clear();
                                        stage2_stream_slots.clear();
                                        stream_idx_next = 0;
                                    }
                                    gpu.sync_compute()?;
                                    dma_synced_from_compute = true;
                                }
                                let arena = self.vram_expert_arena.as_ref().unwrap();
                                let slot_base = layout.arena_base + slot_id * layout.slot_bytes;
                                if slot_base + layout.slot_bytes <= arena.len {
                                    let slot_view = arena.sub_view(slot_base, layout.slot_bytes);
                                    {
                                        let mut st = scratch.staging.lock().unwrap();
                                        if h_exp_idx_next >= st.h_experts.len() {
                                            gpu.sync_compute()?;
                                            h_exp_idx_next = 0;
                                        }
                                        let pbuf = &mut st.h_experts[h_exp_idx_next];
                                        h_exp_idx_next += 1;
                                        pbuf.as_mut_slice()[..payload_len].copy_from_slice(&packed);
                                        gpu.upload_bytes_compute_async(&slot_view, pbuf, payload_len)?;
                                    }
                                    self.layer_vram_buffers[layer].insert(
                                        slot_id,
                                        GpuExpertSlot {
                                            dg: arena.sub_view(slot_base + layout.g_off, layout.g_bytes),
                                            g_dtype: layout.g_gpu_dtype,
                                            s_gate: 1.0,
                                            du: arena.sub_view(slot_base + layout.u_off, layout.u_bytes),
                                            u_dtype: layout.u_gpu_dtype,
                                            s_up: 1.0,
                                            dd: arena.sub_view(slot_base + layout.d_off, layout.d_bytes),
                                            d_dtype: layout.d_gpu_dtype,
                                            s_down: 1.0,
                                        },
                                    );
                                    self.ram_pool.recycle_slab(packed);
                                    stage2_vram_slots.push((slot_id, weight));
                                    continue;
                                }
                                self.ram_pool.recycle_slab(packed);
                            } else {
                                let ram_slice = self.ram_pool.get(key).unwrap();
                                if stream_idx_next >= max_stream_slots {
                                    if !vram_hits.is_empty() {
                                        launch_moe_batch_group(
                                            gpu, scratch, &self.layer_vram_buffers[layer],
                                            &vram_hits, &[], h, inter, activation, &mut d_accum_has_data, false,
                                        )?;
                                        vram_hits.clear();
                                    }
                                    if dma_queued {
                                        gpu.sync_dma_into_compute()?;
                                        dma_queued = false;
                                    }
                                    launch_moe_batch_group(
                                        gpu, scratch, &self.layer_vram_buffers[layer],
                                        &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                                    )?;
                                    stage2_vram_slots.clear();
                                    stage2_stream_slots.clear();
                                    gpu.sync_compute()?;
                                    stream_idx_next = 0;
                                    dma_synced_from_compute = true;
                                }
                                let sidx = stream_idx_next;
                                stream_idx_next += 1;
                                let ring_off = sidx * scratch.stream_slot_stride;
                                let dst_view = scratch.d_stream_ring.sub_view(ring_off, payload_len);
                                {
                                    let mut st = scratch.staging.lock().unwrap();
                                    if h_exp_idx_next >= st.h_experts.len() {
                                        gpu.sync_compute()?;
                                        h_exp_idx_next = 0;
                                    }
                                    let pbuf = &mut st.h_experts[h_exp_idx_next];
                                    h_exp_idx_next += 1;
                                    pbuf.as_mut_slice()[..payload_len].copy_from_slice(ram_slice);
                                    gpu.upload_bytes_compute_async(&dst_view, pbuf, payload_len)?;
                                }
                                stage2_stream_slots.push((
                                    GpuExpertSlot {
                                        dg: scratch.d_stream_ring.sub_view(ring_off + layout.g_off, layout.g_bytes),
                                        g_dtype: layout.g_gpu_dtype,
                                        s_gate: 1.0,
                                        du: scratch.d_stream_ring.sub_view(ring_off + layout.u_off, layout.u_bytes),
                                        u_dtype: layout.u_gpu_dtype,
                                        s_up: 1.0,
                                        dd: scratch.d_stream_ring.sub_view(ring_off + layout.d_off, layout.d_bytes),
                                        d_dtype: layout.d_gpu_dtype,
                                        s_down: 1.0,
                                    },
                                    weight,
                                ));
                                continue;
                            }
                        }
                    }

                    // (c) Tier-2 Direct-NVMe Cold Miss: claim an exact-size pinned slot directly!
                    self.layer_vram_caches[layer].as_mut().unwrap().stats.nvme_fetches += 1;
                    let capture_victim = self.ram_pool.cap_bytes() >= layout.slot_bytes;
                    let pinned_target = if fully_native {
                        let victim_pool = if capture_victim {
                            Some(&mut self.ram_pool)
                        } else {
                            None
                        };
                        if let Some((sidx, ptr, victim)) = self
                            .pinned_ram_pool
                            .as_mut()
                            .and_then(|p| p.claim_slot(layout.slot_bytes, victim_pool))
                        {
                            if let Some((vkey, vdata)) = victim {
                                let _ = self.ram_pool.insert(vkey, vdata);
                            }
                            Some((sidx, ptr as usize))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let fallback_buf = if fully_native && pinned_target.is_none() {
                        self.ram_pool.alloc_slab(layout.slot_bytes)
                    } else {
                        Vec::new()
                    };
                    nvme_misses.push((exp_id, weight, promote_to_vram, pinned_target, fallback_buf));
                }
            }
            self.profile.moe_evict_dma_ms += t_partition_dma.elapsed().as_secs_f64() * 1000.0;

            // =========================================================================
            // TRUE 3-WAY HARDWARE OVERLAP:
            //   Launch ALL VRAM-hit experts on `compute_stream` RIGHT NOW so Blackwell SMs
            //   compute VRAM hits IN PARALLEL with `dma_stream` PCIe H2D transfers AND
            //   CPU Rayon Direct-NVMe reads!
            // =========================================================================
            if !vram_hits.is_empty() {
                let t_gpu_stage1 = Instant::now();
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                launch_moe_batch_group(
                    gpu,
                    scratch,
                    &self.layer_vram_buffers[layer],
                    &vram_hits,
                    &[],
                    h,
                    inter,
                    activation,
                    &mut d_accum_has_data,
                    false,
                )?;
                vram_hits.clear();
                self.profile.moe_gpu_ms += t_gpu_stage1.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Parallel 8-handle QD=8 Direct-NVMe fetch directly into pinned slots!
            let t_nvme = Instant::now();
            const GNV4_MAGIC: &[u8; 4] = b"GNV4";

            let fetched: Vec<Result<(usize, f32, bool, Option<(usize, usize)>, Vec<u8>, f32, f32, f32)>> =
                if !nvme_misses.is_empty() {
                    let readers = &self.readers;
                    nvme_misses
                        .into_par_iter()
                        .map(|(exp_id, weight, promote_to_vram, pinned_target, mut slot_buf)| {
                            if fully_native {
                                let g_off = g_info.file_offset + (exp_id * g_disk_stride) as u64;
                                let u_off = u_info.file_offset + (exp_id * u_disk_stride) as u64;
                                let d_off = d_info.file_offset + (exp_id * d_disk_stride) as u64;

                                let target_slice: &mut [u8] = if let Some((_, ptr_addr)) = pinned_target {
                                    unsafe {
                                        std::slice::from_raw_parts_mut(
                                            ptr_addr as *mut u8,
                                            layout.slot_bytes,
                                        )
                                    }
                                } else {
                                    if slot_buf.len() != layout.slot_bytes {
                                        slot_buf.resize(layout.slot_bytes, 0);
                                    }
                                    &mut slot_buf[..]
                                };

                                let (g_part, rest) = target_slice.split_at_mut(layout.u_off);
                                let (u_part, d_part) = rest.split_at_mut(layout.d_off - layout.u_off);
                                let g_dst = &mut g_part[layout.g_off..layout.g_off + layout.g_bytes];
                                let u_dst = &mut u_part[0..layout.u_bytes];
                                let d_dst = &mut d_part[0..layout.d_bytes];
                                let (rg, (ru, rd)) = rayon::join(
                                    || readers[g_info.shard_index].read_exact_at(g_off, g_dst),
                                    || {
                                        rayon::join(
                                            || readers[u_info.shard_index].read_exact_at(u_off, u_dst),
                                            || readers[d_info.shard_index].read_exact_at(d_off, d_dst),
                                        )
                                    },
                                );
                                rg?;
                                ru?;
                                rd?;
                                return Ok((
                                    exp_id,
                                    weight,
                                    promote_to_vram,
                                    pinned_target,
                                    slot_buf,
                                    1.0,
                                    1.0,
                                    1.0,
                                ));
                            }

                            // Mixed / fallback path (non-native GGUF quant requiring NVFP4 transcode)
                            let mut raw_g = vec![0u8; g_disk_stride];
                            let mut raw_u = vec![0u8; u_disk_stride];
                            let mut raw_d = vec![0u8; d_disk_stride];
                            readers[g_info.shard_index].read_exact_at(
                                g_info.file_offset + (exp_id * g_disk_stride) as u64,
                                &mut raw_g,
                            )?;
                            readers[u_info.shard_index].read_exact_at(
                                u_info.file_offset + (exp_id * u_disk_stride) as u64,
                                &mut raw_u,
                            )?;
                            readers[d_info.shard_index].read_exact_at(
                                d_info.file_offset + (exp_id * d_disk_stride) as u64,
                                &mut raw_d,
                            )?;
                            let (g_out, s_gate) = if layout.g_is_native {
                                (raw_g, 1.0)
                            } else {
                                transcode_matrix_to_nvfp4(g_info.dtype, &raw_g, inter, h)?
                            };
                            let (u_out, s_up) = if layout.u_is_native {
                                (raw_u, 1.0)
                            } else {
                                transcode_matrix_to_nvfp4(u_info.dtype, &raw_u, inter, h)?
                            };
                            let (d_out, s_down) = if layout.d_is_native {
                                (raw_d, 1.0)
                            } else {
                                transcode_matrix_to_nvfp4(d_info.dtype, &raw_d, h, inter)?
                            };
                            let mut packed = vec![0u8; 16 + layout.slot_bytes];
                            packed[0..4].copy_from_slice(GNV4_MAGIC);
                            packed[4..8].copy_from_slice(&s_gate.to_le_bytes());
                            packed[8..12].copy_from_slice(&s_up.to_le_bytes());
                            packed[12..16].copy_from_slice(&s_down.to_le_bytes());
                            packed[16 + layout.g_off..16 + layout.g_off + g_out.len()].copy_from_slice(&g_out);
                            packed[16 + layout.u_off..16 + layout.u_off + u_out.len()].copy_from_slice(&u_out);
                            packed[16 + layout.d_off..16 + layout.d_off + d_out.len()].copy_from_slice(&d_out);
                            Ok((exp_id, weight, true, None, packed, s_gate, s_up, s_down))
                        })
                        .collect()
                } else {
                    Vec::new()
                };

            self.profile.moe_nvme_ms += t_nvme.elapsed().as_secs_f64() * 1000.0;

            // 3. Zero-Copy Async Pinned H2D DMA for freshly NVMe-fetched experts!
            let t_dma = Instant::now();
            for item in fetched {
                let (exp_id, weight, promote_to_vram, pinned_target, packed, s_gate, s_up, s_down) =
                    item?;
                let key = ExpertKey::new(layer, exp_id);
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                let max_stream_slots = scratch.d_stream_ring.len / scratch.stream_slot_stride.max(1);

                // Fast Zero-Copy Pinned Slot path (0 CPU memcpy, 0 heap alloc!)
                if let Some((pslot_idx, ptr_addr)) = pinned_target {
                    let src_ptr = ptr_addr as *const u8;
                    let payload_len = layout.slot_bytes;
                    if !promote_to_vram {
                        if stream_idx_next >= max_stream_slots {
                            if dma_queued {
                                gpu.sync_dma_into_compute()?;
                            }
                            launch_moe_batch_group(
                                gpu, scratch, &self.layer_vram_buffers[layer],
                                &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                            )?;
                            stage2_vram_slots.clear();
                            stage2_stream_slots.clear();
                            gpu.sync_compute()?;
                            stream_idx_next = 0;
                            dma_synced_from_compute = true;
                        }
                        if !dma_synced_from_compute {
                            gpu.sync_compute_into_dma()?;
                            dma_synced_from_compute = true;
                        }
                        let sidx = stream_idx_next;
                        stream_idx_next += 1;
                        let ring_off = sidx * scratch.stream_slot_stride;
                        let dst_view = scratch.d_stream_ring.sub_view(ring_off, payload_len);
                        unsafe {
                            gpu.upload_pinned_ptr_async(&dst_view, src_ptr, payload_len, true)?;
                        }
                        dma_queued = true;
                        if let Some(pool) = &mut self.pinned_ram_pool {
                            pool.commit_slot(key, payload_len, pslot_idx);
                        }
                        stage2_stream_slots.push((
                            GpuExpertSlot {
                                dg: scratch.d_stream_ring.sub_view(ring_off + layout.g_off, layout.g_bytes),
                                g_dtype: layout.g_gpu_dtype,
                                s_gate,
                                du: scratch.d_stream_ring.sub_view(ring_off + layout.u_off, layout.u_bytes),
                                u_dtype: layout.u_gpu_dtype,
                                s_up,
                                dd: scratch.d_stream_ring.sub_view(ring_off + layout.d_off, layout.d_bytes),
                                d_dtype: layout.d_gpu_dtype,
                                s_down,
                            },
                            weight,
                        ));
                        continue;
                    }

                    // Promote / initial-fill directly from pinned slot -> `vram_expert_arena` on `dma_stream`!
                    if let Some(arena) = &self.vram_expert_arena {
                        let slot_id = {
                            let cache = self.layer_vram_caches[layer].as_mut().unwrap();
                            match cache.access(key) {
                                SlotDecision::Hit { slot_id } | SlotDecision::Miss { slot_id, .. } => {
                                    slot_id
                                }
                            }
                        };
                        if stage2_vram_slots.iter().any(|&(sid, _)| sid == slot_id) {
                            if dma_queued {
                                gpu.sync_dma_into_compute()?;
                                dma_queued = false;
                            }
                            launch_moe_batch_group(
                                gpu, scratch, &self.layer_vram_buffers[layer],
                                &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                            )?;
                            stage2_vram_slots.clear();
                            stage2_stream_slots.clear();
                            gpu.sync_compute()?;
                            stream_idx_next = 0;
                            dma_synced_from_compute = true;
                        }
                        let slot_base = layout.arena_base + slot_id * layout.slot_bytes;
                        if slot_base + layout.slot_bytes <= arena.len {
                            if !dma_synced_from_compute {
                                gpu.sync_compute_into_dma()?;
                                dma_synced_from_compute = true;
                            }
                            let slot_view = arena.sub_view(slot_base, layout.slot_bytes);
                            unsafe {
                                gpu.upload_pinned_ptr_async(&slot_view, src_ptr, payload_len, true)?;
                            }
                            dma_queued = true;
                            if let Some(pool) = &mut self.pinned_ram_pool {
                                pool.defer_free(payload_len, pslot_idx);
                            }
                            self.layer_vram_buffers[layer].insert(
                                slot_id,
                                GpuExpertSlot {
                                    dg: arena.sub_view(slot_base + layout.g_off, layout.g_bytes),
                                    g_dtype: layout.g_gpu_dtype,
                                    s_gate,
                                    du: arena.sub_view(slot_base + layout.u_off, layout.u_bytes),
                                    u_dtype: layout.u_gpu_dtype,
                                    s_up,
                                    dd: arena.sub_view(slot_base + layout.d_off, layout.d_bytes),
                                    d_dtype: layout.d_gpu_dtype,
                                    s_down,
                                },
                            );
                            stage2_vram_slots.push((slot_id, weight));
                            continue;
                        }
                    }
                    // Fallback if no arena: defer free pinned slot after copying
                    let payload = unsafe { std::slice::from_raw_parts(src_ptr, payload_len) };
                    let slot_id = match self.layer_vram_caches[layer].as_mut().unwrap().access(key) {
                        SlotDecision::Hit { slot_id } | SlotDecision::Miss { slot_id, .. } => slot_id,
                    };
                    let g_slice = &payload[layout.g_off..layout.g_off + layout.g_bytes];
                    let u_slice = &payload[layout.u_off..layout.u_off + layout.u_bytes];
                    let d_slice = &payload[layout.d_off..layout.d_off + layout.d_bytes];
                    let dg = gpu.alloc_device(g_slice.len())?;
                    let du = gpu.alloc_device(u_slice.len())?;
                    let dd = gpu.alloc_device(d_slice.len())?;
                    gpu.upload(&dg, g_slice)?;
                    gpu.upload(&du, u_slice)?;
                    gpu.upload(&dd, d_slice)?;
                    if let Some(pool) = &mut self.pinned_ram_pool {
                        pool.defer_free(payload_len, pslot_idx);
                    }
                    self.layer_vram_buffers[layer].insert(
                        slot_id,
                        GpuExpertSlot {
                            dg,
                            g_dtype: layout.g_gpu_dtype,
                            s_gate,
                            du,
                            u_dtype: layout.u_gpu_dtype,
                            s_up,
                            dd,
                            d_dtype: layout.d_gpu_dtype,
                            s_down,
                        },
                    );
                    stage2_vram_slots.push((slot_id, weight));
                    continue;
                }

                // Fallback pageable path (tiny caps / non-native transcoded models)
                let payload: &[u8] = if fully_native { &packed[..] } else { &packed[16..] };
                if !promote_to_vram && fully_native {
                    let sidx = {
                        let mut st = scratch.staging.lock().unwrap();
                        if h_exp_idx_next >= st.h_experts.len() {
                            gpu.sync_compute()?;
                            h_exp_idx_next = 0;
                        }
                        let idx = h_exp_idx_next;
                        h_exp_idx_next += 1;
                        let ring_off = idx * scratch.stream_slot_stride;
                        let dst_view = scratch.d_stream_ring.sub_view(ring_off, payload.len());
                        let pbuf = &mut st.h_experts[idx];
                        pbuf.as_mut_slice()[..payload.len()].copy_from_slice(payload);
                        gpu.upload_bytes_compute_async(&dst_view, pbuf, payload.len())?;
                        idx
                    };
                    let ring_off = sidx * scratch.stream_slot_stride;
                    stage2_stream_slots.push((
                        GpuExpertSlot {
                            dg: scratch.d_stream_ring.sub_view(ring_off + layout.g_off, layout.g_bytes),
                            g_dtype: layout.g_gpu_dtype,
                            s_gate,
                            du: scratch.d_stream_ring.sub_view(ring_off + layout.u_off, layout.u_bytes),
                            u_dtype: layout.u_gpu_dtype,
                            s_up,
                            dd: scratch.d_stream_ring.sub_view(ring_off + layout.d_off, layout.d_bytes),
                            d_dtype: layout.d_gpu_dtype,
                            s_down,
                        },
                        weight,
                    ));
                    let _ = self.ram_pool.insert(key, packed);
                    continue;
                }

                let slot_id = {
                    let cache = self.layer_vram_caches[layer].as_mut().unwrap();
                    match cache.access(key) {
                        SlotDecision::Hit { slot_id } | SlotDecision::Miss { slot_id, .. } => slot_id,
                    }
                };
                if stage2_vram_slots.iter().any(|&(sid, _)| sid == slot_id) {
                    if dma_queued {
                        gpu.sync_dma_into_compute()?;
                        dma_queued = false;
                    }
                    launch_moe_batch_group(
                        gpu, scratch, &self.layer_vram_buffers[layer],
                        &stage2_vram_slots, &stage2_stream_slots, h, inter, activation, &mut d_accum_has_data, false,
                    )?;
                    stage2_vram_slots.clear();
                    stage2_stream_slots.clear();
                    gpu.sync_compute()?;
                    h_exp_idx_next = 0;
                    stream_idx_next = 0;
                    dma_synced_from_compute = true;
                }
                if let Some(arena) = &self.vram_expert_arena {
                    let slot_base = layout.arena_base + slot_id * layout.slot_bytes;
                    if slot_base + layout.slot_bytes <= arena.len {
                        let slot_view = arena.sub_view(slot_base, layout.slot_bytes);
                        {
                            let mut st = scratch.staging.lock().unwrap();
                            if h_exp_idx_next >= st.h_experts.len() {
                                gpu.sync_compute()?;
                                h_exp_idx_next = 0;
                            }
                            let pbuf = &mut st.h_experts[h_exp_idx_next];
                            h_exp_idx_next += 1;
                            pbuf.as_mut_slice()[..payload.len()].copy_from_slice(payload);
                            gpu.upload_bytes_compute_async(&slot_view, pbuf, payload.len())?;
                        }
                        self.layer_vram_buffers[layer].insert(
                            slot_id,
                            GpuExpertSlot {
                                dg: arena.sub_view(slot_base + layout.g_off, layout.g_bytes),
                                g_dtype: layout.g_gpu_dtype,
                                s_gate,
                                du: arena.sub_view(slot_base + layout.u_off, layout.u_bytes),
                                u_dtype: layout.u_gpu_dtype,
                                s_up,
                                dd: arena.sub_view(slot_base + layout.d_off, layout.d_bytes),
                                d_dtype: layout.d_gpu_dtype,
                                s_down,
                            },
                        );
                        self.ram_pool.recycle_slab(packed);
                        stage2_vram_slots.push((slot_id, weight));
                        continue;
                    }
                }
                let g_slice = &payload[layout.g_off..layout.g_off + layout.g_bytes];
                let u_slice = &payload[layout.u_off..layout.u_off + layout.u_bytes];
                let d_slice = &payload[layout.d_off..layout.d_off + layout.d_bytes];
                let dg = gpu.alloc_device(g_slice.len())?;
                let du = gpu.alloc_device(u_slice.len())?;
                let dd = gpu.alloc_device(d_slice.len())?;
                gpu.upload(&dg, g_slice)?;
                gpu.upload(&du, u_slice)?;
                gpu.upload(&dd, d_slice)?;
                self.layer_vram_buffers[layer].insert(
                    slot_id,
                    GpuExpertSlot {
                        dg,
                        g_dtype: layout.g_gpu_dtype,
                        s_gate,
                        du,
                        u_dtype: layout.u_gpu_dtype,
                        s_up,
                        dd,
                        d_dtype: layout.d_gpu_dtype,
                        s_down,
                    },
                );
                self.ram_pool.recycle_slab(packed);
                stage2_vram_slots.push((slot_id, weight));
            }
            self.profile.moe_evict_dma_ms += t_dma.elapsed().as_secs_f64() * 1000.0;

            // 4. GPU-side hardware event wait (`dma_stream` -> `compute_stream`, ZERO CPU sync!)
            //    then launch Stage-2 streamed/promoted experts in ONE 3-kernel batch -> `d_hidden`!
            let t_gpu_exp = Instant::now();
            let gpu = self.gpu.as_ref().unwrap();
            let scratch = self.gpu_scratch.as_ref().unwrap();
            if dma_queued {
                gpu.sync_dma_into_compute()?;
            }
            if !stage2_vram_slots.is_empty() || !stage2_stream_slots.is_empty() {
                launch_moe_batch_group(
                    gpu,
                    scratch,
                    &self.layer_vram_buffers[layer],
                    &stage2_vram_slots,
                    &stage2_stream_slots,
                    h,
                    inter,
                    activation,
                    &mut d_accum_has_data,
                    can_write_hidden,
                )?;
            } else if can_write_hidden && d_accum_has_data {
                gpu.launch_add_f32(&scratch.d_hidden, &scratch.d_accum, h as u32)?;
            }

            if can_write_hidden {
                self.profile.moe_gpu_ms += t_gpu_exp.elapsed().as_secs_f64() * 1000.0;
                return Ok(());
            }

            {
                let mut st = scratch.staging.lock().unwrap();
                gpu.download_f32_compute_async(&scratch.d_accum, &mut st.h_out, h)?;
                gpu.sync_compute()?;
                self.cpu_scratch.ffn_accum[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
            }
            if let Some(pool) = &mut self.pinned_ram_pool {
                pool.on_compute_synced();
            }
            self.profile.moe_gpu_ms += t_gpu_exp.elapsed().as_secs_f64() * 1000.0;

            // If shared expert wasn't resident on GPU, add its CPU/hybrid output now
            if has_shexp && !shexp_done_on_gpu {
                if *d_hidden_live {
                    let mut st = scratch.staging.lock().unwrap();
                    gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                    gpu.sync_compute()?;
                    self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                    *d_hidden_live = false;
                }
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

        // Pure CPU-only fallback path (when no NVIDIA GPU is available)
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
            let exp_out = self.run_routed_expert_cpu_fallback(layer, exp_id, &normed_copy)?;
            for i in 0..h {
                self.cpu_scratch.ffn_accum[i] += weight * exp_out[i];
            }
        }

        for i in 0..h {
            self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
        }
        Ok(())
    }

    /// Single-expert CPU-only fallback (when running without a GPU).
    fn run_routed_expert_cpu_fallback(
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

        let packed_slab = if let Some(ram_bytes) = self.ram_pool.get(key) {
            if let Some(Some(c)) = self.layer_vram_caches.get_mut(layer) {
                c.stats.ram_hits += 1;
            }
            ram_bytes.to_vec()
        } else {
            if let Some(Some(c)) = self.layer_vram_caches.get_mut(layer) {
                c.stats.nvme_fetches += 1;
            }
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
        if self.forward_token_into_scratch(token_id, None, true)? {
            Ok(self.cpu_scratch.logits[..self.config.vocab_size].to_vec())
        } else {
            Err(GravelError::Config("forward_token unexpectedly cancelled".into()))
        }
    }

    /// Cooperative cancellable forward pass writing next-token logits into `self.cpu_scratch.logits`
    /// with ZERO per-token `Vec<f32>` allocation! When `compute_logits == false` (non-final prefill
    /// tokens), skips the 252 MiB LM Head + 600 KiB D2H completely!
    fn forward_token_into_scratch(
        &mut self,
        token_id: u32,
        cancel: Option<&AtomicBool>,
        compute_logits: bool,
    ) -> Result<bool> {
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

        // Upload initial hidden state ONCE to GPU `d_hidden` so the ENTIRE transformer forward
        // pass stays resident in GDDR7 (100% GPU Attention + Zero-Sync Dense/MoE Pipelining)!
        let mut d_hidden_live = false;
        if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
            if h <= scratch.x_cap {
                let mut st = scratch.staging.lock().unwrap();
                st.h_in.as_mut_f32_slice()[..h].copy_from_slice(&self.cpu_scratch.hidden[..h]);
                gpu.upload_f32_compute_async(&scratch.d_hidden, &st.h_in, h)?;
                d_hidden_live = true;
            }
        }

        let is_neox = matches!(self.config.rope_style, RopeStyle::NeoX);
        let sched_len = self.execution_schedule.len();
        for step_idx in 0..sched_len {
            // Immediate cooperative cancellation inside layer loop!
            if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
                if let Some(gpu) = &self.gpu {
                    let _ = gpu.sync_compute();
                }
                if self.kv_state.can_truncate_to(start_pos) {
                    self.truncate_kv_to(start_pos);
                } else {
                    self.reset_kv();
                }
                return Ok(false);
            }

            let l = self.execution_schedule[step_idx];

            // Optional Qwen4 Direct-NVMe Engram / PLE injection at layer 2
            if l == 2 {
                if let Some(engram_info) = &self.engram_info {
                    if d_hidden_live {
                        if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                            let mut st = scratch.staging.lock().unwrap();
                            gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                            gpu.sync_compute()?;
                            self.cpu_scratch.hidden[..h]
                                .copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                            d_hidden_live = false;
                        }
                    }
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

            // =========================================================================
            // FAST PATH: 100% GPU Attention Block (ZERO syncs, ZERO CPU round-trips!)
            //   rmsnorm -> Q,K,V -> QK-norm+RoPE -> FP16 KV-push -> Flash-Decode GQA
            //   -> O-proj -> residual add into `d_hidden`
            // =========================================================================
            let gpu_attn_ready = self.gpu.is_some()
                && self.gpu_scratch.is_some()
                && self.gpu_kv_caches[l].is_some()
                && self.resident_gpu_f32.contains_key(&self.layer_meta[l].attn_norm)
                && self
                    .resident_gpu_tensors
                    .get(&self.layer_meta[l].attn_q)
                    .map(|r| r.rows == q_dim && r.cols == h)
                    .unwrap_or(false)
                && self
                    .resident_gpu_tensors
                    .get(&self.layer_meta[l].attn_k)
                    .map(|r| r.rows == kv_dim && r.cols == h)
                    .unwrap_or(false)
                && self
                    .resident_gpu_tensors
                    .get(&self.layer_meta[l].attn_v)
                    .map(|r| r.rows == kv_dim && r.cols == h)
                    .unwrap_or(false)
                && self
                    .resident_gpu_tensors
                    .get(&self.layer_meta[l].attn_output)
                    .map(|r| r.rows == h && r.cols == q_dim)
                    .unwrap_or(false)
                && self.layer_meta[l]
                    .attn_q_norm
                    .as_ref()
                    .map(|k| self.resident_gpu_f32.contains_key(k))
                    .unwrap_or(true)
                && self.layer_meta[l]
                    .attn_k_norm
                    .as_ref()
                    .map(|k| self.resident_gpu_f32.contains_key(k))
                    .unwrap_or(true)
                && self.layer_meta[l]
                    .attn_sink
                    .as_ref()
                    .map(|k| self.resident_gpu_f32.contains_key(k))
                    .unwrap_or(true);

            let mut attn_res_pending = false;
            if gpu_attn_ready {
                let t_attn_q = Instant::now();
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                if !d_hidden_live {
                    let mut st = scratch.staging.lock().unwrap();
                    st.h_in.as_mut_f32_slice()[..h].copy_from_slice(&self.cpu_scratch.hidden[..h]);
                    gpu.upload_f32_compute_async(&scratch.d_hidden, &st.h_in, h)?;
                    d_hidden_live = true;
                }
                let d_anorm = &self.resident_gpu_f32[&self.layer_meta[l].attn_norm];
                let q_res = &self.resident_gpu_tensors[&self.layer_meta[l].attn_q];
                let k_res = &self.resident_gpu_tensors[&self.layer_meta[l].attn_k];
                let v_res = &self.resident_gpu_tensors[&self.layer_meta[l].attn_v];
                let o_res = &self.resident_gpu_tensors[&self.layer_meta[l].attn_output];
                let d_qnorm = self.layer_meta[l]
                    .attn_q_norm
                    .as_ref()
                    .and_then(|k| self.resident_gpu_f32.get(k));
                let d_knorm = self.layer_meta[l]
                    .attn_k_norm
                    .as_ref()
                    .and_then(|k| self.resident_gpu_f32.get(k));
                let d_sinks = self.layer_meta[l]
                    .attn_sink
                    .as_ref()
                    .and_then(|k| self.resident_gpu_f32.get(k));
                let use_rope = self.config.layer_use_rope.get(l).copied().unwrap_or(true);

                gpu.launch_add_rmsnorm(
                    &scratch.d_hidden,
                    None,
                    d_anorm,
                    &scratch.d_x,
                    h as u32,
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                )?;
                if q_res.dtype == k_res.dtype
                    && k_res.dtype == v_res.dtype
                    && q_res.tensor_scale == 1.0
                    && k_res.tensor_scale == 1.0
                    && v_res.tensor_scale == 1.0
                    && BlackwellRuntime::supports_batched_moe_dtype(q_res.dtype, h)
                {
                    gpu.launch_qkv_batched(
                        q_res.dtype,
                        &q_res.buf,
                        &k_res.buf,
                        &v_res.buf,
                        &scratch.d_x,
                        &scratch.d_q,
                        &scratch.d_k,
                        &scratch.d_v,
                        q_dim as u32,
                        kv_dim as u32,
                        h as u32,
                    )?;
                } else {
                    launch_resident_gemv(gpu, q_res, &scratch.d_x, &scratch.d_q)?;
                    launch_resident_gemv(gpu, k_res, &scratch.d_x, &scratch.d_k)?;
                    launch_resident_gemv(gpu, v_res, &scratch.d_x, &scratch.d_v)?;
                }

                let gkv = self.gpu_kv_caches[l].as_mut().unwrap();
                let slot = gkv.seq_len % gkv.max_slots;
                gpu.launch_qk_rope_kv_push_f16(
                    &scratch.d_q,
                    &scratch.d_k,
                    &scratch.d_v,
                    d_qnorm,
                    d_knorm,
                    &gkv.d_k,
                    &gkv.d_v,
                    self.config.num_heads as u32,
                    self.config.num_kv_heads as u32,
                    head_dim as u32,
                    self.config.rotary_dim as u32,
                    start_pos as u32,
                    slot as u32,
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                    self.config.rope_theta,
                    use_rope,
                    is_neox,
                )?;
                gkv.seq_len += 1;
                self.kv_state.layers[l].bump_seq_len_gpu();

                let active_len = match gkv.sliding_window {
                    Some(w) => gkv.seq_len.min(w).min(gkv.max_slots),
                    None => gkv.seq_len.min(gkv.max_slots),
                };
                let start_logical = gkv.seq_len.saturating_sub(active_len);
                gpu.launch_flash_decode_gqa_f16(
                    &scratch.d_q,
                    &gkv.d_k,
                    &gkv.d_v,
                    d_sinks,
                    &scratch.d_ctx,
                    self.config.num_heads as u32,
                    self.config.num_kv_heads as u32,
                    head_dim as u32,
                    gkv.max_slots as u32,
                    start_logical as u32,
                    gkv.seq_len as u32,
                )?;
                launch_resident_gemv(gpu, o_res, &scratch.d_ctx, &scratch.d_out)?;
                // Fuse `d_hidden += d_out` into the immediately following 4-warp `gravel_add_rmsnorm`!
                if self.resident_gpu_f32.contains_key(&self.layer_meta[l].ffn_norm) {
                    attn_res_pending = true;
                } else {
                    gpu.launch_add_f32(&scratch.d_hidden, &scratch.d_out, h as u32)?;
                }
                self.profile.qkv_ms += t_attn_q.elapsed().as_secs_f64() * 1000.0;
            } else {
                // Fallback path (DeltaNet / CPU-only / uncached KV)
                if d_hidden_live {
                    if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                        let mut st = scratch.staging.lock().unwrap();
                        gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                        gpu.sync_compute()?;
                        self.cpu_scratch.hidden[..h]
                            .copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                        d_hidden_live = false;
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

                        let mut t_qkv = 0.0f64;
                        let mut t_acpu = 0.0f64;
                        let mut t_aout = 0.0f64;
                        let res = (|| -> Result<()> {
                            let t0 = Instant::now();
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
                            t_qkv = t0.elapsed().as_secs_f64() * 1000.0;
                            let t1 = Instant::now();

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
                            t_acpu = t1.elapsed().as_secs_f64() * 1000.0;
                            let t2 = Instant::now();
                            let r = self.matvec_tensor_into(
                                &self.layer_meta[l].attn_output,
                                &ctx_buf[..q_dim],
                                h,
                                q_dim,
                                &mut out_buf,
                            );
                            t_aout = t2.elapsed().as_secs_f64() * 1000.0;
                            r
                        })();

                        self.profile.qkv_ms += t_qkv;
                        self.profile.attn_cpu_ms += t_acpu;
                        self.profile.attn_out_ms += t_aout;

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
            }

            // =========================================================================
            // Pre-FFN RMSNorm + Dense MLP / Sparse MoE (ZERO-SYNC GPU Pipelined!)
            // =========================================================================
            let gpu_ffn_norm_ok = d_hidden_live
                && self.gpu.is_some()
                && self.gpu_scratch.is_some()
                && self.resident_gpu_f32.contains_key(&self.layer_meta[l].ffn_norm);

            if gpu_ffn_norm_ok {
                let gpu = self.gpu.as_ref().unwrap();
                let scratch = self.gpu_scratch.as_ref().unwrap();
                let d_fnorm = &self.resident_gpu_f32[&self.layer_meta[l].ffn_norm];
                gpu.launch_add_rmsnorm(
                    &scratch.d_hidden,
                    if attn_res_pending {
                        Some(&scratch.d_out)
                    } else {
                        None
                    },
                    d_fnorm,
                    &scratch.d_x2,
                    h as u32,
                    self.config.rms_norm_eps,
                    self.config.norm_weight_offset,
                )?;

                if self.layer_meta[l].is_dense {
                    let inter = self.config.dense_intermediate_size;
                    if let (Some(g_res), Some(u_res), Some(d_res)) = (
                        self.resident_gpu_tensors.get(&self.layer_meta[l].ffn_gate),
                        self.resident_gpu_tensors.get(&self.layer_meta[l].ffn_up),
                        self.resident_gpu_tensors.get(&self.layer_meta[l].ffn_down),
                    ) {
                        if g_res.rows == inter
                            && g_res.cols == h
                            && u_res.rows == inter
                            && u_res.cols == h
                            && d_res.rows == h
                            && d_res.cols == inter
                            && inter <= scratch.x_cap
                        {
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
                            gpu.launch_add_f32(&scratch.d_hidden, &scratch.d_out, h as u32)?;
                        } else {
                            // Dimension mismatch fallback
                            let mut st = scratch.staging.lock().unwrap();
                            gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                            gpu.download_f32_compute_async(&scratch.d_x2, &mut st.h_in, h)?;
                            gpu.sync_compute()?;
                            self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                            self.cpu_scratch.normed[..h].copy_from_slice(&st.h_in.as_f32_slice()[..h]);
                            drop(st);
                            d_hidden_live = false;
                            let mut ffn_out = std::mem::take(&mut self.cpu_scratch.ffn_accum);
                            let g_name = self.layer_meta[l].ffn_gate.clone();
                            let u_name = self.layer_meta[l].ffn_up.clone();
                            let d_name = self.layer_meta[l].ffn_down.clone();
                            let res = self.run_resident_mlp_into(&g_name, &u_name, &d_name, &self.cpu_scratch.normed[..h], h, inter, &mut ffn_out);
                            self.cpu_scratch.ffn_accum = ffn_out;
                            res?;
                            for i in 0..h {
                                self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
                            }
                        }
                    } else {
                        let mut st = scratch.staging.lock().unwrap();
                        gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                        gpu.download_f32_compute_async(&scratch.d_x2, &mut st.h_in, h)?;
                        gpu.sync_compute()?;
                        self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                        self.cpu_scratch.normed[..h].copy_from_slice(&st.h_in.as_f32_slice()[..h]);
                        drop(st);
                        d_hidden_live = false;
                        let mut ffn_out = std::mem::take(&mut self.cpu_scratch.ffn_accum);
                        let g_name = self.layer_meta[l].ffn_gate.clone();
                        let u_name = self.layer_meta[l].ffn_up.clone();
                        let d_name = self.layer_meta[l].ffn_down.clone();
                        let res = self.run_resident_mlp_into(&g_name, &u_name, &d_name, &self.cpu_scratch.normed[..h], h, inter, &mut ffn_out);
                        self.cpu_scratch.ffn_accum = ffn_out;
                        res?;
                        for i in 0..h {
                            self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_accum[i];
                        }
                    }
                } else {
                    self.run_moe_ffn_layer(
                        l,
                        &mut prev_layer_id,
                        &mut prev_active_experts,
                        &mut d_hidden_live,
                        true,
                    )?;
                }
            } else {
                if d_hidden_live {
                    if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                        let mut st = scratch.staging.lock().unwrap();
                        gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                        gpu.sync_compute()?;
                        self.cpu_scratch.hidden[..h]
                            .copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                        d_hidden_live = false;
                    }
                }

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
                    self.run_moe_ffn_layer(
                        l,
                        &mut prev_layer_id,
                        &mut prev_active_experts,
                        &mut d_hidden_live,
                        false,
                    )?;
                }
            }

            if let Some((_, loop_end, _)) = self.config.looped_range {
                if l == loop_end && step_idx + 1 < sched_len {
                    if d_hidden_live {
                        if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                            let mut st = scratch.staging.lock().unwrap();
                            gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                            gpu.sync_compute()?;
                            self.cpu_scratch.hidden[..h]
                                .copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                            d_hidden_live = false;
                        }
                    }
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
            if let Some(gpu) = &self.gpu {
                let _ = gpu.sync_compute();
            }
            if self.kv_state.can_truncate_to(start_pos) {
                self.truncate_kv_to(start_pos);
            } else {
                self.reset_kv();
            }
            return Ok(false);
        }

        // Non-final prefill tokens: skip the 252 MiB LM Head + 600 KiB D2H completely!
        if !compute_logits {
            self.profile.tokens += 1;
            self.kv_state.pos += 1;
            return Ok(true);
        }

        // Final output RMSNorm + LM Head in 1 single GPU sync into reusable `cpu_scratch.logits`!
        let t_lm = Instant::now();
        let vocab = self.config.vocab_size;
        if self.cpu_scratch.logits.len() < vocab {
            self.cpu_scratch.logits.resize(vocab, 0.0);
        }
        let gpu_lm_done = if d_hidden_live {
            if let (Some(gpu), Some(scratch), Some(d_out_norm), Some(lm_res)) = (
                &self.gpu,
                &self.gpu_scratch,
                self.resident_gpu_f32.get("output_norm.weight"),
                self.resident_gpu_tensors.get(self.lm_head_name),
            ) {
                if lm_res.rows == vocab
                    && lm_res.cols == h
                    && h <= scratch.x_cap
                    && vocab <= scratch.y_cap
                {
                    gpu.launch_add_rmsnorm(
                        &scratch.d_hidden,
                        None,
                        d_out_norm,
                        &scratch.d_x,
                        h as u32,
                        self.config.rms_norm_eps,
                        self.config.norm_weight_offset,
                    )?;
                    launch_resident_gemv(gpu, lm_res, &scratch.d_x, &scratch.d_out)?;
                    let mut st = scratch.staging.lock().unwrap();
                    gpu.download_f32_compute_async(&scratch.d_out, &mut st.h_out, vocab)?;
                    gpu.sync_compute()?;
                    self.cpu_scratch.logits[..vocab]
                        .copy_from_slice(&st.h_out.as_f32_slice()[..vocab]);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if gpu_lm_done {
            if let Some(pool) = &mut self.pinned_ram_pool {
                pool.on_compute_synced();
            }
        }
        if !gpu_lm_done {
            if d_hidden_live {
                if let (Some(gpu), Some(scratch)) = (&self.gpu, &self.gpu_scratch) {
                    let mut st = scratch.staging.lock().unwrap();
                    gpu.download_f32_compute_async(&scratch.d_hidden, &mut st.h_out, h)?;
                    gpu.sync_compute()?;
                    self.cpu_scratch.hidden[..h].copy_from_slice(&st.h_out.as_f32_slice()[..h]);
                }
            }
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
            let mut logits_buf = std::mem::take(&mut self.cpu_scratch.logits);
            let res = self.matvec_tensor_into(
                self.lm_head_name,
                &self.cpu_scratch.normed[..h],
                vocab,
                h,
                &mut logits_buf[..vocab],
            );
            self.cpu_scratch.logits = logits_buf;
            res?;
        }
        self.profile.lm_head_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
        self.profile.tokens += 1;
        self.kv_state.pos += 1;
        Ok(true)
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
            self.truncate_kv_to(lcp);
            self.cached_tokens.truncate(lcp);
        } else {
            self.reset_kv();
            lcp = 0;
        }

        let t_prefill = Instant::now();
        let prefill_slice = &prompt_ids[lcp..];
        let last_prefill_idx = prefill_slice.len().saturating_sub(1);
        for (p_idx, &tok) in prefill_slice.iter().enumerate() {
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
            let need_logits = p_idx == last_prefill_idx;
            if self.forward_token_into_scratch(tok, cancel.as_deref(), need_logits)? {
                self.cached_tokens.push(tok);
            } else {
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
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(params.seed);
        let mut history = prompt_ids.clone();
        let mut generated_ids: Vec<u32> = Vec::with_capacity(params.max_tokens);
        let mut output_text = String::new();
        let mut completion_tokens = 0usize;
        let vocab = self.config.vocab_size;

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
            let t_samp = Instant::now();
            let next_id = sampler.sample(&self.cpu_scratch.logits[..vocab], &history, params);
            self.profile.sampler_ms += t_samp.elapsed().as_secs_f64() * 1000.0;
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

            if self.forward_token_into_scratch(
                next_id,
                cancel.as_deref(),
                !need_close_injection,
            )? {
                self.cached_tokens.push(next_id);
            } else {
                break;
            }

            // Enforce thinking budget: cleanly inject `</think>\n` (or `<|/thought|>\n`)
            // so the model immediately pivots to its final answer!
            if need_close_injection {
                if let Some(close_seq) = active_close_tag.take() {
                    thinking_tokens = 0;
                    let close_ids = self.tokenizer.encode(close_seq, false);
                    let last_c_idx = close_ids.len().saturating_sub(1);
                    let mut aborted = false;
                    for (c_idx, &cid) in close_ids.iter().enumerate() {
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
                        if self.forward_token_into_scratch(
                            cid,
                            cancel.as_deref(),
                            c_idx == last_c_idx,
                        )? {
                            self.cached_tokens.push(cid);
                        } else {
                            aborted = true;
                            break;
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
    gpu.launch_gemv_native(
        res.dtype,
        &res.buf,
        d_x,
        d_y,
        res.rows as u32,
        res.cols as u32,
        res.tensor_scale,
    )
}

fn queue_one_gpu_expert(
    gpu: &BlackwellRuntime,
    scratch: &GpuScratch,
    slot: &GpuExpertSlot,
    weight: f32,
    h: usize,
    inter: usize,
    activation: FfnActivation,
) -> Result<()> {
    if activation == FfnActivation::SwiGlu
        && slot.g_dtype == DType::NVFP4
        && slot.u_dtype == DType::NVFP4
    {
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
    } else {
        gpu.launch_gemv_native(
            slot.g_dtype,
            &slot.dg,
            &scratch.d_x2,
            &scratch.d_g,
            inter as u32,
            h as u32,
            slot.s_gate,
        )?;
        gpu.launch_gemv_native(
            slot.u_dtype,
            &slot.du,
            &scratch.d_x2,
            &scratch.d_u,
            inter as u32,
            h as u32,
            slot.s_up,
        )?;
        match activation {
            FfnActivation::SwiGlu => {
                gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
            }
            FfnActivation::GeGlu => {
                gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, inter as u32)?;
            }
        }
    }
    gpu.launch_gemv_native(
        slot.d_dtype,
        &slot.dd,
        &scratch.d_act,
        &scratch.d_out,
        h as u32,
        inter as u32,
        slot.s_down,
    )?;
    gpu.launch_axpy(&scratch.d_accum, &scratch.d_out, weight, h as u32)
}

/// Execute a batch of `1..=8` experts (from VRAM arena and/or `d_stream_ring`) in **3 kernel
/// launches total** (`gravel_moe_gate_up` -> `swiglu/geglu` -> `gravel_moe_down_accum`) whenever
/// all experts share uniform native GGML dtypes (`7.98x` faster than serial 31-launch loops!).
///
/// Automatically falls back to `queue_one_gpu_expert` for NVFP4 or non-256-aligned dimensions.
#[allow(clippy::too_many_arguments)]
fn launch_moe_batch_group(
    gpu: &BlackwellRuntime,
    scratch: &GpuScratch,
    slots: &HashMap<usize, GpuExpertSlot>,
    vram_slots: &[(usize, f32)],
    stream_slots: &[(GpuExpertSlot, f32)],
    h: usize,
    inter: usize,
    activation: FfnActivation,
    d_accum_has_data: &mut bool,
    write_to_hidden: bool,
) -> Result<()> {
    let mut group: Vec<(&GpuExpertSlot, f32)> =
        Vec::with_capacity(vram_slots.len() + stream_slots.len());
    for &(sid, w) in vram_slots {
        if let Some(slot) = slots.get(&sid) {
            group.push((slot, w));
        }
    }
    for (slot, w) in stream_slots {
        group.push((slot, *w));
    }
    if group.is_empty() {
        if write_to_hidden && *d_accum_has_data {
            gpu.launch_add_f32(&scratch.d_hidden, &scratch.d_accum, h as u32)?;
        }
        return Ok(());
    }

    let k = group.len();
    let first = group[0].0;
    let g_dtype = first.g_dtype;
    let d_dtype = first.d_dtype;
    let can_batch = k <= 8
        && k * inter <= scratch.batch_act_cap
        && BlackwellRuntime::supports_batched_moe_dtype(g_dtype, h)
        && BlackwellRuntime::supports_batched_moe_dtype(d_dtype, inter)
        && group.iter().all(|(s, _)| {
            s.g_dtype == g_dtype
                && s.u_dtype == g_dtype
                && s.d_dtype == d_dtype
                && s.s_gate == 1.0
                && s.s_up == 1.0
                && s.s_down == 1.0
        });

    if can_batch {
        let mut g_ptrs = [0u64; 8];
        let mut u_ptrs = [0u64; 8];
        let mut d_ptrs = [0u64; 8];
        let mut rws = [0.0f32; 8];
        for (i, &(s, w)) in group.iter().enumerate() {
            g_ptrs[i] = s.dg.ptr;
            u_ptrs[i] = s.du.ptr;
            d_ptrs[i] = s.dd.ptr;
            rws[i] = w;
        }
        gpu.launch_moe_gate_up_batched(
            g_dtype,
            &g_ptrs[..k],
            &u_ptrs[..k],
            &scratch.d_x2,
            &scratch.d_g,
            &scratch.d_u,
            inter as u32,
            h as u32,
            1.0,
        )?;
        match activation {
            FfnActivation::SwiGlu => {
                gpu.launch_swiglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, (k * inter) as u32)?;
            }
            FfnActivation::GeGlu => {
                gpu.launch_geglu(&scratch.d_g, &scratch.d_u, &scratch.d_act, (k * inter) as u32)?;
            }
        }
        if write_to_hidden {
            let acc_opt = if *d_accum_has_data {
                Some(&scratch.d_accum)
            } else {
                None
            };
            gpu.launch_moe_down_accum_batched(
                d_dtype,
                &d_ptrs[..k],
                &rws[..k],
                &scratch.d_act,
                acc_opt,
                Some(&scratch.d_hidden),
                h as u32,
                inter as u32,
            )?;
        } else {
            if !*d_accum_has_data {
                launch_zero_gpu(gpu, scratch, &scratch.d_accum, h)?;
                *d_accum_has_data = true;
            }
            gpu.launch_moe_down_accum_batched(
                d_dtype,
                &d_ptrs[..k],
                &rws[..k],
                &scratch.d_act,
                Some(&scratch.d_accum),
                None,
                h as u32,
                inter as u32,
            )?;
        }
        return Ok(());
    }

    // Fallback path (NVFP4 / mixed dtypes / tiny test dimensions < 256)
    if !*d_accum_has_data {
        launch_zero_gpu(gpu, scratch, &scratch.d_accum, h)?;
        *d_accum_has_data = true;
    }
    for (slot, weight) in group {
        queue_one_gpu_expert(gpu, scratch, slot, weight, h, inter, activation)?;
    }
    if write_to_hidden {
        gpu.launch_add_f32(&scratch.d_hidden, &scratch.d_accum, h as u32)?;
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

        // Turn 3: 64-token warm generation to measure steady-state tok/s and Exclusive RAM Victim hits!
        let before_stats = engine.cache_stats();
        engine.profile = StepProfile::default();
        let turn3_prompt = format!(
            "{turn2b_prompt}{}<|user|>Explain in 3 concise bullet points why Mixture-of-Experts models are fast.<|assistant|><think></think>\n",
            out2b.trim()
        );
        let params_warm = SamplingParams {
            temperature: 0.0,
            max_tokens: 64,
            seed: Some(42),
            thinking_mode: ThinkingMode::Instant,
            thinking_budget: 0,
            ..Default::default()
        };
        let (out3, m3) = engine.generate(&turn3_prompt, &params_warm, |_| true).unwrap();
        let dv_hits = m3.cache_stats.vram_hits - before_stats.vram_hits;
        let dr_hits = m3.cache_stats.ram_hits - before_stats.ram_hits;
        let dn_fetches = m3.cache_stats.nvme_fetches - before_stats.nvme_fetches;
        let d_tot = (dv_hits + dr_hits + dn_fetches).max(1) as f64;
        eprintln!(
            "\n[Turn 3 - 64-Token Warm Decode]\n  prompt_tok={} | gen_tok={} | prefill={:.1}ms | decode={:.1}ms | speed={:.2} tok/s\n  turn3_tiers: vram={:.1}% ({}) ram_victim={:.1}% ({}) nvme={:.1}% ({}) | ram_pool={:.1} MiB\n  output: {:?}",
            m3.prompt_tokens,
            m3.completion_tokens,
            m3.prefill_ms,
            m3.decode_ms,
            m3.decode_tok_s,
            dv_hits as f64 * 100.0 / d_tot,
            dv_hits,
            dr_hits as f64 * 100.0 / d_tot,
            dr_hits,
            dn_fetches as f64 * 100.0 / d_tot,
            dn_fetches,
            m3.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0),
            out3.trim()
        );
        let p = &engine.profile;
        let n = p.tokens.max(1) as f64;
        eprintln!(
            "  [Turn 3 Profile per-token avg ({} toks)]: qkv={:.2}ms | attn_cpu={:.2}ms | attn_out={:.2}ms | router+shexp={:.2}ms | nvme={:.2}ms | evict+dma={:.2}ms | moe_gpu={:.2}ms | lm_head={:.2}ms",
            p.tokens,
            p.qkv_ms / n,
            p.attn_cpu_ms / n,
            p.attn_out_ms / n,
            p.moe_router_shexp_ms / n,
            p.moe_nvme_ms / n,
            p.moe_evict_dma_ms / n,
            p.moe_gpu_ms / n,
            p.lm_head_ms / n,
        );
        assert!(
            m3.cache_stats.ram_used_bytes <= 2 * 1024 * 1024 * 1024,
            "RAM pool exceeded 2 GiB cap!"
        );

        // Turn 4: 64-token steady-state warm decode (reusing full conversation KV prefix!)
        let before4 = engine.cache_stats();
        engine.profile = StepProfile::default();
        let turn4_prompt = format!(
            "{turn3_prompt}{}<|user|>Now give 2 short tips for running MoE LLMs fast on a 12GB GPU.<|assistant|><think></think>\n",
            out3.trim()
        );
        let (out4, m4) = engine.generate(&turn4_prompt, &params_warm, |_| true).unwrap();
        let dv4 = m4.cache_stats.vram_hits - before4.vram_hits;
        let dr4 = m4.cache_stats.ram_hits - before4.ram_hits;
        let dn4 = m4.cache_stats.nvme_fetches - before4.nvme_fetches;
        let dt4 = (dv4 + dr4 + dn4).max(1) as f64;
        eprintln!(
            "\n[Turn 4 - 64-Token Steady-State Warm Decode]\n  prompt_tok={} | gen_tok={} | prefill={:.1}ms | decode={:.1}ms | speed={:.2} tok/s\n  turn4_tiers: vram={:.1}% ({}) ram={:.1}% ({}) nvme={:.1}% ({}) | ram_pool={:.1} MiB\n  output: {:?}",
            m4.prompt_tokens,
            m4.completion_tokens,
            m4.prefill_ms,
            m4.decode_ms,
            m4.decode_tok_s,
            dv4 as f64 * 100.0 / dt4,
            dv4,
            dr4 as f64 * 100.0 / dt4,
            dr4,
            dn4 as f64 * 100.0 / dt4,
            dn4,
            m4.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0),
            out4.trim()
        );
        let p4 = &engine.profile;
        let n4 = p4.tokens.max(1) as f64;
        eprintln!(
            "  [Turn 4 Profile per-token avg ({} toks)]: qkv={:.2}ms | attn_cpu={:.2}ms | attn_out={:.2}ms | router+shexp={:.2}ms | nvme={:.2}ms | evict+dma={:.2}ms | moe_gpu={:.2}ms | lm_head={:.2}ms",
            p4.tokens,
            p4.qkv_ms / n4,
            p4.attn_cpu_ms / n4,
            p4.attn_out_ms / n4,
            p4.moe_router_shexp_ms / n4,
            p4.moe_nvme_ms / n4,
            p4.moe_evict_dma_ms / n4,
            p4.moe_gpu_ms / n4,
            p4.lm_head_ms / n4,
        );
        assert!(
            m4.cache_stats.ram_used_bytes <= 2 * 1024 * 1024 * 1024,
            "RAM pool exceeded 2 GiB cap!"
        );
    }
}
