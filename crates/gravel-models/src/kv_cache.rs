use gravel_core::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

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

        let active_len = match sliding_window {
            Some(w) => (*seq_len).min(*w).min(*max_slots),
            None => (*seq_len).min(*max_slots),
        };
        let start_logical = seq_len.saturating_sub(active_len);
        let group = (n_heads / (*n_kv_heads).max(1)).max(1);
        let inv_sqrt_d = 1.0 / (*head_dim as f32).sqrt();

        for h in 0..n_heads {
            let kvh = h / group;
            let q_h = &q[h * *head_dim..(h + 1) * *head_dim];
            let out_h = &mut out[h * *head_dim..(h + 1) * *head_dim];
            out_h.fill(0.0);

            let mut m_i = sink_logits.map(|s| s[h]).unwrap_or(f32::NEG_INFINITY);
            let mut l_i = if sink_logits.is_some() { 1.0f32 } else { 0.0f32 };

            for logical_pos in start_logical..*seq_len {
                let slot = logical_pos % *max_slots;
                let ks = k_scales[slot * *n_kv_heads + kvh];
                let vs = v_scales[slot * *n_kv_heads + kvh];
                let off = (slot * *n_kv_heads + kvh) * *head_dim;

                let mut dot = 0.0f32;
                for d in 0..*head_dim {
                    dot += q_h[d] * fp8_e4m3_to_f32(k_fp8[off + d]) * ks;
                }
                let score = dot * inv_sqrt_d;
                let m_new = m_i.max(score);
                let alpha = (m_i - m_new).exp();
                let p = (score - m_new).exp();
                l_i = l_i * alpha + p;
                m_i = m_new;

                for d in 0..*head_dim {
                    let vv = fp8_e4m3_to_f32(v_fp8[off + d]) * vs;
                    out_h[d] = out_h[d] * alpha + p * vv;
                }
            }

            if l_i > 0.0 {
                let inv_l = 1.0 / l_i;
                for v in out_h.iter_mut() {
                    *v *= inv_l;
                }
            }
        }
    }
}
