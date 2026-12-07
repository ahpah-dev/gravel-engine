use gravel_core::{f32_to_fp8_e4m3, FP8_E4M3_LUT};
use rayon::prelude::*;

use crate::catalog::{AttentionKind, ModelConfig};

/// Per-layer FP8 E4M3FN quantized KV-cache (2× smaller than FP16 for 12 GB Blackwell GPUs)
/// with sliding-window ring indexing AND constant-memory Gated DeltaNet recurrent state!
pub enum LayerState {
    KvCache {
        max_slots: usize,
        n_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        k_fp8: Vec<u8>,
        v_fp8: Vec<u8>,
        k_scales: Vec<f32>,
        v_scales: Vec<f32>,
        seq_len: usize,
    },
    DeltaNet {
        n_heads: usize,
        head_dim: usize,
        /// Recurrent matrix state `[n_heads, head_dim, head_dim]` — constant size even at 1M context!
        state: Vec<f32>,
    },
}

pub struct ModelKvState {
    pub layers: Vec<LayerState>,
    pub pos: usize,
}

impl ModelKvState {
    pub fn new(cfg: &ModelConfig, context_cap: usize) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for l in 0..cfg.num_physical_layers {
            match cfg.layer_attention[l] {
                AttentionKind::GatedDeltaNet => {
                    layers.push(LayerState::DeltaNet {
                        n_heads: cfg.num_heads,
                        head_dim: cfg.head_dim,
                        state: vec![0.0f32; cfg.num_heads * cfg.head_dim * cfg.head_dim],
                    });
                }
                AttentionKind::SlidingWindow { window, .. } => {
                    let cap = window.min(context_cap).max(1);
                    let stride = cap * cfg.num_kv_heads * cfg.head_dim;
                    layers.push(LayerState::KvCache {
                        max_slots: cap,
                        n_kv_heads: cfg.num_kv_heads,
                        head_dim: cfg.head_dim,
                        sliding_window: Some(window),
                        k_fp8: vec![0u8; stride],
                        v_fp8: vec![0u8; stride],
                        k_scales: vec![1.0f32; cap * cfg.num_kv_heads],
                        v_scales: vec![1.0f32; cap * cfg.num_kv_heads],
                        seq_len: 0,
                    });
                }
                AttentionKind::FullGqa | AttentionKind::QwenSparseAttention => {
                    let cap = context_cap.max(1);
                    let stride = cap * cfg.num_kv_heads * cfg.head_dim;
                    layers.push(LayerState::KvCache {
                        max_slots: cap,
                        n_kv_heads: cfg.num_kv_heads,
                        head_dim: cfg.head_dim,
                        sliding_window: None,
                        k_fp8: vec![0u8; stride],
                        v_fp8: vec![0u8; stride],
                        k_scales: vec![1.0f32; cap * cfg.num_kv_heads],
                        v_scales: vec![1.0f32; cap * cfg.num_kv_heads],
                        seq_len: 0,
                    });
                }
            }
        }
        Self { layers, pos: 0 }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for layer in &mut self.layers {
            match layer {
                LayerState::KvCache { seq_len, .. } => *seq_len = 0,
                LayerState::DeltaNet { state, .. } => state.fill(0.0),
            }
        }
    }

    /// Check whether this KV state can be losslessly truncated back to `new_pos`
    /// (true when `new_pos <= self.pos`, no recurrent DeltaNet layers need rewinding,
    /// and no sliding-window ring buffer has overwritten slots needed for `0..new_pos`).
    pub fn can_truncate_to(&self, new_pos: usize) -> bool {
        if new_pos == 0 {
            return true;
        }
        if new_pos > self.pos {
            return false;
        }
        for layer in &self.layers {
            match layer {
                LayerState::DeltaNet { .. } => {
                    if new_pos != self.pos {
                        return false;
                    }
                }
                LayerState::KvCache {
                    max_slots, seq_len, ..
                } => {
                    // Exact truncation requires either no ring wrap-around yet or no rewind.
                    if *seq_len > *max_slots && new_pos < *seq_len {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Truncate KV cache positions back to `new_pos` for O(1) multi-turn prefix reuse
    /// or mid-forward cancellation rollback.
    pub fn truncate(&mut self, new_pos: usize) {
        if new_pos == 0 {
            self.reset();
            return;
        }
        self.pos = self.pos.min(new_pos);
        for layer in &mut self.layers {
            match layer {
                LayerState::KvCache { seq_len, .. } => {
                    *seq_len = (*seq_len).min(new_pos);
                }
                LayerState::DeltaNet { state, .. } => {
                    if new_pos == 0 {
                        state.fill(0.0);
                    }
                }
            }
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::KvCache {
                    k_fp8,
                    v_fp8,
                    k_scales,
                    v_scales,
                    ..
                } => k_fp8.len() + v_fp8.len() + (k_scales.len() + v_scales.len()) * 4,
                LayerState::DeltaNet { state, .. } => state.len() * 4,
            })
            .sum()
    }
}

impl LayerState {
    /// Increment logical sequence length when KV storage is managed in GPU FP16 VRAM
    /// (keeps `ModelKvState::can_truncate_to` and `truncate` 100% consistent).
    #[inline]
    pub fn bump_seq_len_gpu(&mut self) {
        if let LayerState::KvCache { seq_len, .. } = self {
            *seq_len += 1;
        }
    }

    /// Append K and V vectors `[n_kv_heads * head_dim]` compressed into FP8 E4M3FN.
    pub fn push_kv(&mut self, k: &[f32], v: &[f32]) {
        if let LayerState::KvCache {
            max_slots,
            n_kv_heads,
            head_dim,
            k_fp8,
            v_fp8,
            k_scales,
            v_scales,
            seq_len,
            ..
        } = self
        {
            let slot = *seq_len % *max_slots;
            for h in 0..*n_kv_heads {
                let src_off = h * *head_dim;
                let k_slice = &k[src_off..src_off + *head_dim];
                let v_slice = &v[src_off..src_off + *head_dim];

                let k_amax = k_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let v_amax = v_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let ks = if k_amax > 0.0 { k_amax / 448.0 } else { 1.0 };
                let vs = if v_amax > 0.0 { v_amax / 448.0 } else { 1.0 };
                k_scales[slot * *n_kv_heads + h] = ks;
                v_scales[slot * *n_kv_heads + h] = vs;

                let dst_off = (slot * *n_kv_heads + h) * *head_dim;
                let inv_k = 1.0 / ks;
                let inv_v = 1.0 / vs;
                for d in 0..*head_dim {
                    k_fp8[dst_off + d] = f32_to_fp8_e4m3(k_slice[d] * inv_k);
                    v_fp8[dst_off + d] = f32_to_fp8_e4m3(v_slice[d] * inv_v);
                }
            }
            *seq_len += 1;
        }
    }

    /// Compute online Flash-Decode GQA output across active KV slots (with optional Flint 1.1 learned attention sink).
    /// Uses O(1) `FP8_E4M3_LUT`, factored head scales, and Rayon head-level parallelism for `active_len >= 64`.
    pub fn attend_gqa(&self, q: &[f32], n_heads: usize, sink_logits: Option<&[f32]>, out: &mut [f32]) {
        let LayerState::KvCache {
            max_slots,
            n_kv_heads,
            head_dim,
            sliding_window,
            k_fp8,
            v_fp8,
            k_scales,
            v_scales,
            seq_len,
        } = self
        else {
            return;
        };

        let max_slots = *max_slots;
        let n_kv_heads = *n_kv_heads;
        let head_dim = *head_dim;
        let seq_len = *seq_len;

        let active_len = match sliding_window {
            Some(w) => seq_len.min(*w).min(max_slots),
            None => seq_len.min(max_slots),
        };
        let start_logical = seq_len.saturating_sub(active_len);
        let group = (n_heads / n_kv_heads.max(1)).max(1);
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let lut = &FP8_E4M3_LUT;

        let compute_head = |h: usize, out_h: &mut [f32]| {
            let kvh = h / group;
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            out_h.fill(0.0);

            let mut m_i = sink_logits.map(|s| s[h]).unwrap_or(f32::NEG_INFINITY);
            let mut l_i = if sink_logits.is_some() { 1.0f32 } else { 0.0f32 };

            for logical_pos in start_logical..seq_len {
                let slot = logical_pos % max_slots;
                let scale_idx = slot * n_kv_heads + kvh;
                let ks = k_scales[scale_idx];
                let vs = v_scales[scale_idx];
                let off = scale_idx * head_dim;
                let k_row = &k_fp8[off..off + head_dim];
                let v_row = &v_fp8[off..off + head_dim];

                let mut dot0 = 0.0f32;
                let mut dot1 = 0.0f32;
                let mut dot2 = 0.0f32;
                let mut dot3 = 0.0f32;
                let mut d = 0usize;
                while d + 4 <= head_dim {
                    dot0 += q_h[d] * lut[k_row[d] as usize];
                    dot1 += q_h[d + 1] * lut[k_row[d + 1] as usize];
                    dot2 += q_h[d + 2] * lut[k_row[d + 2] as usize];
                    dot3 += q_h[d + 3] * lut[k_row[d + 3] as usize];
                    d += 4;
                }
                let mut dot = (dot0 + dot1) + (dot2 + dot3);
                while d < head_dim {
                    dot += q_h[d] * lut[k_row[d] as usize];
                    d += 1;
                }
                let score = dot * ks * inv_sqrt_d;
                let m_new = m_i.max(score);
                let alpha = (m_i - m_new).exp();
                let p = (score - m_new).exp();
                l_i = l_i * alpha + p;
                m_i = m_new;

                let pv = p * vs;
                let mut dv = 0usize;
                while dv + 4 <= head_dim {
                    out_h[dv] = out_h[dv] * alpha + pv * lut[v_row[dv] as usize];
                    out_h[dv + 1] = out_h[dv + 1] * alpha + pv * lut[v_row[dv + 1] as usize];
                    out_h[dv + 2] = out_h[dv + 2] * alpha + pv * lut[v_row[dv + 2] as usize];
                    out_h[dv + 3] = out_h[dv + 3] * alpha + pv * lut[v_row[dv + 3] as usize];
                    dv += 4;
                }
                while dv < head_dim {
                    out_h[dv] = out_h[dv] * alpha + pv * lut[v_row[dv] as usize];
                    dv += 1;
                }
            }

            if l_i > 0.0 {
                let inv_l = 1.0 / l_i;
                for v in out_h.iter_mut() {
                    *v *= inv_l;
                }
            }
        };

        if active_len >= 64 && n_heads >= 4 {
            out[..n_heads * head_dim]
                .par_chunks_mut(head_dim)
                .enumerate()
                .for_each(|(h, out_h)| compute_head(h, out_h));
        } else {
            for (h, out_h) in out[..n_heads * head_dim].chunks_mut(head_dim).enumerate() {
                compute_head(h, out_h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{FfnActivation, ModelFamily};
    use gravel_core::RopeStyle;

    fn test_config(window: Option<usize>) -> ModelConfig {
        let attn = match window {
            Some(w) => AttentionKind::SlidingWindow {
                window: w,
                has_sinks: false,
            },
            None => AttentionKind::FullGqa,
        };
        ModelConfig {
            name: "test-kv".into(),
            family: ModelFamily::GenericMoe,
            vocab_size: 32,
            hidden_size: 64,
            num_physical_layers: 1,
            looped_range: None,
            dense_layers: vec![],
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rotary_dim: 16,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            rms_norm_eps: 1e-6,
            norm_weight_offset: 0.0,
            num_experts: 4,
            top_k: 2,
            expert_intermediate_size: 32,
            shared_expert_intermediate_size: 0,
            dense_intermediate_size: 64,
            activation: FfnActivation::SwiGlu,
            max_context: 256,
            has_engram_ple: false,
            has_mtp_head: false,
            is_uncensored_variant: false,
            use_sigmoid_router: false,
            add_bos_token: false,
            layer_attention: vec![attn],
            layer_use_rope: vec![true],
        }
    }

    #[test]
    fn test_kv_truncate_and_parallel_gqa_consistency() {
        let cfg = test_config(None);
        let mut kv = ModelKvState::new(&cfg, 256);
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;

        // Push 80 positions (exercises Rayon parallel path active_len >= 64)
        for p in 0..80usize {
            let k: Vec<f32> = (0..kv_dim).map(|i| (((p * 7 + i * 3) % 19) as f32 - 9.0) * 0.1).collect();
            let v: Vec<f32> = (0..kv_dim).map(|i| (((p * 11 + i * 5) % 23) as f32 - 11.0) * 0.1).collect();
            kv.layers[0].push_kv(&k, &v);
            kv.pos += 1;
        }
        let q: Vec<f32> = (0..q_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();
        let mut out_full = vec![0.0f32; q_dim];
        kv.layers[0].attend_gqa(&q, cfg.num_heads, None, &mut out_full);
        assert!(out_full.iter().all(|v| v.is_finite()));

        // Truncate back to 20, re-push 20..80 identically, verify identical output!
        assert!(kv.can_truncate_to(20));
        kv.truncate(20);
        assert_eq!(kv.pos, 20);
        for p in 20..80usize {
            let k: Vec<f32> = (0..kv_dim).map(|i| (((p * 7 + i * 3) % 19) as f32 - 9.0) * 0.1).collect();
            let v: Vec<f32> = (0..kv_dim).map(|i| (((p * 11 + i * 5) % 23) as f32 - 11.0) * 0.1).collect();
            kv.layers[0].push_kv(&k, &v);
            kv.pos += 1;
        }
        let mut out_after = vec![0.0f32; q_dim];
        kv.layers[0].attend_gqa(&q, cfg.num_heads, None, &mut out_after);
        for i in 0..q_dim {
            assert!(
                (out_full[i] - out_after[i]).abs() < 1e-5,
                "KV truncate replay mismatch at {i}: {} vs {}",
                out_full[i],
                out_after[i]
            );
        }
    }

    #[test]
    fn test_sliding_window_truncate_safety() {
        let cfg = test_config(Some(16));
        let mut kv = ModelKvState::new(&cfg, 256);
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let z = vec![0.1f32; kv_dim];
        for _ in 0..10 {
            kv.layers[0].push_kv(&z, &z);
            kv.pos += 1;
        }
        // No wrap-around yet (10 <= 16) -> safe to truncate anywhere in 0..=10
        assert!(kv.can_truncate_to(5));
        for _ in 10..20 {
            kv.layers[0].push_kv(&z, &z);
            kv.pos += 1;
        }
        // Wrapped around (20 > 16) -> cannot rewind to 10, only 0 or 20
        assert!(!kv.can_truncate_to(10));
        assert!(kv.can_truncate_to(0));
        assert!(kv.can_truncate_to(20));
    }
}
