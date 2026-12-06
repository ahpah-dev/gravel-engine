use serde::{Deserialize, Serialize};

use crate::hardware::{GpuProfile, HostHardware};
use crate::quant::DType;

/// Summary of an MoE model's memory geometry fed into Gravel's 3-tier Blackwell planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMemoryProfile {
    pub name: String,
    pub arch_tag: String,
    pub quant: DType,
    pub num_physical_layers: usize,
    pub num_logical_layers: usize,
    pub looped_layer_range: Option<(usize, usize, usize)>, // (start, end_inclusive, loops)
    pub num_moe_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub has_shared_expert: bool,
    pub active_params_b: f64,
    pub total_params_b: f64,
    pub always_resident_bytes: u64, // Embeddings + Attention + Shared Experts + Routers + Norms + LM Head
    pub single_expert_bytes: u64,
    pub total_experts_bytes: u64,
    pub engram_ple_bytes: u64,      // Qwen4 20.5B N-gram table (streamed directly from NVMe!)
    pub kv_cache_bytes_per_1k_ctx: u64,
}

/// Gravel's concrete 3-tier execution & memory budget plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementPlan {
    pub model_name: String,
    pub gpu_name: String,
    pub sm_arch: String,
    pub quant: DType,
    pub kv_dtype: DType,
    pub context_length: usize,

    // Tier 0: Blackwell GDDR7 VRAM
    pub vram_budget_bytes: u64,
    pub vram_always_resident_bytes: u64,
    pub vram_kv_cache_bytes: u64,
    pub vram_expert_cache_bytes: u64,
    pub vram_cached_expert_slots: usize,
    pub total_expert_slots: usize,
    pub vram_expert_coverage_pct: f64,
    pub looped_core_pinned: bool,

    // Tier 1: Hard-Capped Host RAM (Pinned DMA Staging Ring + Hot Spillover)
    pub ram_cap_bytes: u64,
    pub ram_pinned_ring_bytes: u64,
    pub ram_warm_expert_bytes: u64,
    pub ram_os_pagecache_bypassed: bool,

    // Tier 2: Direct-NVMe Unbuffered Streaming
    pub nvme_cold_expert_bytes: u64,
    pub nvme_engram_streamed_bytes: u64,

    // Performance projection
    pub expected_vram_hit_rate: f64,
    pub estimated_decode_tok_s: f64,
    pub estimated_prefill_tok_s: f64,
    pub notes: Vec<String>,
}

/// Compute Gravel's Blackwell-optimized, strictly RAM-capped placement plan.
pub fn plan_placement(
    model: &ModelMemoryProfile,
    gpu: &GpuProfile,
    host: &HostHardware,
    context_length: usize,
    ram_cap_override_bytes: Option<u64>,
    vram_reserve_bytes: u64,
) -> PlacementPlan {
    let kv_dtype = if gpu.native_fp8 { DType::FP8E4M3 } else { DType::F16 };
    let kv_scale = if kv_dtype == DType::FP8E4M3 { 0.5 } else { 1.0 };
    let kv_bytes = ((model.kv_cache_bytes_per_1k_ctx as f64)
        * (context_length as f64 / 1024.0)
        * kv_scale) as u64;

    // Reserve headroom for CUDA context, WDDM desktop compositor, and activation scratchpads.
    let vram_budget = gpu.vram_bytes.saturating_sub(vram_reserve_bytes);
    let fixed_vram = model.always_resident_bytes + kv_bytes;
    let vram_for_experts = vram_budget.saturating_sub(fixed_vram);

    let total_slots = model.num_moe_layers * model.num_experts;
    let single = model.single_expert_bytes.max(1);
    let vram_slots = ((vram_for_experts / single) as usize).min(total_slots);
    let vram_expert_bytes = (vram_slots as u64) * single;
    let coverage = if total_slots > 0 {
        (vram_slots as f64 / total_slots as f64) * 100.0
    } else {
        100.0
    };

    // Check if Inkling 2 Mini's looped core (layers 6..=17) fits inside the VRAM expert budget.
    let looped_core_pinned = if let Some((l0, l1, _)) = model.looped_layer_range {
        let looped_slots = (l1 - l0 + 1) * model.num_experts;
        vram_slots >= looped_slots
    } else {
        false
    };

    // Strict RAM Cap: keep host RAM usage tiny (default 2 GiB on 16 GiB systems!).
    let ram_cap = ram_cap_override_bytes.unwrap_or_else(|| host.recommended_ram_cap_bytes());
    // Double-buffered pinned staging ring for async PCIe Gen5 DMA transfers (256 MiB - 512 MiB).
    let pinned_ring = (ram_cap / 4).clamp(128 * 1024 * 1024, 512 * 1024 * 1024);
    let remaining_expert_bytes = model.total_experts_bytes.saturating_sub(vram_expert_bytes);
    let ram_warm_budget = ram_cap.saturating_sub(pinned_ring);
    let ram_warm_bytes = remaining_expert_bytes.min(ram_warm_budget);
    let nvme_cold_bytes = remaining_expert_bytes.saturating_sub(ram_warm_bytes);

    // Power-law / Zipfian MoE expert locality model (S3-FIFO + loop-aware weighting):
    // In real MoE decoding, ~35% of experts handle ~75-85% of activations; pinning Inkling's
    // 3x looped core boosts effective hit rate even further.
    let frac = (coverage / 100.0).clamp(0.0, 1.0);
    let mut hit_rate = if frac >= 0.999 {
        1.0
    } else {
        // Zipfian locality curve: hit_rate ≈ frac^0.42
        frac.powf(0.42).clamp(0.0, 0.995)
    };
    if looped_core_pinned && hit_rate < 0.99 {
        hit_rate = (hit_rate + 0.08).min(0.99);
    }

    // Estimate decode tok/s:
    // Active bytes read per token from VRAM + expected miss transfer cost over PCIe/NVMe
    // (overlapped ~65% with compute via Gravel's dual-stream speculative prefetcher).
    let active_bytes_per_tok =
        (model.active_params_b * 1e9 * (model.quant.bits_per_weight() / 8.0)) as f64;
    let vram_time_s = active_bytes_per_tok / (gpu.mem_bandwidth_gbps * 0.78 * 1e9);

    let active_experts_per_tok = (model.num_logical_layers.min(model.num_moe_layers * 3) as f64)
        * (model.top_k as f64);
    let miss_experts = active_experts_per_tok * (1.0 - hit_rate);
    let miss_bytes = miss_experts * (single as f64);

    // Misses split between Tier 1 warm RAM (PCIe speed) and Tier 2 Direct-NVMe
    let warm_share = if remaining_expert_bytes > 0 {
        (ram_warm_bytes as f64 / remaining_expert_bytes as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let eff_miss_bw_gbps = warm_share * gpu.pcie_h2d_gbps
        + (1.0 - warm_share) * host.nvme_read_gbps.min(gpu.pcie_h2d_gbps);
    // Speculative layer-ahead prefetch hides ~65% of miss latency behind active compute
    let exposed_miss_s = if eff_miss_bw_gbps > 0.0 {
        (miss_bytes / (eff_miss_bw_gbps * 1e9)) * 0.35
    } else {
        0.0
    };

    let engram_s = if model.engram_ple_bytes > 0 {
        // Direct-NVMe 4KB-aligned single-block lookup (~0.12 ms per token, overlapped)
        0.00012
    } else {
        0.0
    };

    let total_tok_s = 1.0 / (vram_time_s + exposed_miss_s + engram_s).max(1e-5);
    let prefill_tok_s = total_tok_s * if gpu.native_nvfp4 { 14.5 } else { 9.0 };

    let mut notes = Vec::new();
    if gpu.is_blackwell {
        notes.push(format!(
            "Blackwell {} detected: enabling native NVFP4/FP8 tensor paths + FP8 KV-cache",
            gpu.sm_arch()
        ));
    }
    if looped_core_pinned {
        notes.push(
            "Loop-Aware Pinning ACTIVE: middle looped transformer core pinned in VRAM for 3x hit multiplier"
                .into(),
        );
    }
    if model.engram_ple_bytes > 0 {
        notes.push(format!(
            "Direct-NVMe Engram/PLE streaming: {:.1} GiB N-gram table read with zero host RAM cache bloat",
            model.engram_ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    }
    notes.push(format!(
        "Strict Low-RAM Mode: Gravel capped at {:.2} GiB host RAM (OS page cache bypassed via Direct-I/O)",
        ram_cap as f64 / (1024.0 * 1024.0 * 1024.0)
    ));

    PlacementPlan {
        model_name: model.name.clone(),
        gpu_name: gpu.name.clone(),
        sm_arch: gpu.sm_arch(),
        quant: model.quant,
        kv_dtype,
        context_length,
        vram_budget_bytes: vram_budget,
        vram_always_resident_bytes: model.always_resident_bytes,
        vram_kv_cache_bytes: kv_bytes,
        vram_expert_cache_bytes: vram_expert_bytes,
        vram_cached_expert_slots: vram_slots,
        total_expert_slots: total_slots,
        vram_expert_coverage_pct: coverage,
        looped_core_pinned,
        ram_cap_bytes: ram_cap,
        ram_pinned_ring_bytes: pinned_ring,
        ram_warm_expert_bytes: ram_warm_bytes,
        ram_os_pagecache_bypassed: true,
        nvme_cold_expert_bytes: nvme_cold_bytes,
        nvme_engram_streamed_bytes: model.engram_ple_bytes,
        expected_vram_hit_rate: hit_rate,
        estimated_decode_tok_s: total_tok_s,
        estimated_prefill_tok_s: prefill_tok_s,
        notes,
    }
}
