/// Numerically stable RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * (weight[i] + weight_offset)`.
/// Set `weight_offset = 1.0` for Gemma 4 RMSNorm and `0.0` for standard Llama/Qwen/Inkling/Flint RMSNorm.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, weight_offset: f32, out: &mut [f32]) {
    let n = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * (weight[i] + weight_offset);
    }
}

/// In-place numerically stable softmax.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Fast tanh approximation of GELU (used by Gemma 4 GeGLU blocks).
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

/// Rotary Position Embedding style across our supported MoE architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RopeStyle {
    /// Interleaved adjacent pairs `(2i, 2i+1)`
    Interleaved,
    /// NeoX / Qwen / Gemma split-half `(i, i + rot_dim/2)`
    NeoX,
}

/// Apply RoPE (including Gemma 4 Proportional RoPE when `rotary_dim < head_dim`).
/// Precomputes `(sin, cos)` per frequency once and applies across all heads!
pub fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
    style: RopeStyle,
) {
    let rdim = rotary_dim.min(head_dim);
    let half = rdim / 2;
    let pos_f = pos as f32;
    let inv_rdim = 2.0f32 / (rdim.max(1) as f32);
    match style {
        RopeStyle::Interleaved => {
            for i in 0..half {
                let angle = pos_f / theta.powf(i as f32 * inv_rdim);
                let (s, c) = angle.sin_cos();
                let idx0 = 2 * i;
                let idx1 = idx0 + 1;
                for h in 0..n_heads {
                    let base = h * head_dim;
                    let x0 = vec[base + idx0];
                    let x1 = vec[base + idx1];
                    vec[base + idx0] = x0 * c - x1 * s;
                    vec[base + idx1] = x0 * s + x1 * c;
                }
            }
        }
        RopeStyle::NeoX => {
            for i in 0..half {
                let angle = pos_f / theta.powf(i as f32 * inv_rdim);
                let (s, c) = angle.sin_cos();
                for h in 0..n_heads {
                    let base = h * head_dim;
                    let x0 = vec[base + i];
                    let x1 = vec[base + i + half];
                    vec[base + i] = x0 * c - x1 * s;
                    vec[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/// Select Top-K routed experts with optional post-selection renormalization.
pub fn route_topk(router_logits: &[f32], top_k: usize, renorm: bool) -> Vec<(usize, f32)> {
    let mut probs = router_logits.to_vec();
    softmax_inplace(&mut probs);

    let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(top_k.min(indexed.len()));

    if renorm {
        let sum: f32 = indexed.iter().map(|(_, w)| *w).sum();
        if sum > 0.0 {
            for (_, w) in &mut indexed {
                *w /= sum;
            }
        }
    }
    indexed
}

/// L2 vector dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Gated DeltaNet single-token linear attention recurrence (Qwen4-35B-A3B).
///
/// Updates recurrent matrix state `S[head_dim, head_dim]` in-place:
/// `S_t = decay * S_{t-1} + beta * (v_t - S_{t-1}^T k_t) outer k_t`
/// `o_t = S_t^T q_t`
pub fn gated_deltanet_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let d = q.len();
    debug_assert_eq!(state.len(), d * d);

    // 1. Apply decay and compute predicted value pred = S^T * k
    let mut pred = vec![0.0f32; d];
    for r in 0..d {
        let row = &mut state[r * d..(r + 1) * d];
        let mut dot = 0.0f32;
        for c in 0..d {
            row[c] *= decay;
            dot += row[c] * k[c];
        }
        pred[r] = dot;
    }

    // 2. Delta rule rank-1 update: S[r, c] += beta * (v[r] - pred[r]) * k[c]
    // 3. Output projection: out[r] = sum_c S[r, c] * q[c]
    for r in 0..d {
        let delta = beta * (v[r] - pred[r]);
        let row = &mut state[r * d..(r + 1) * d];
        let mut o = 0.0f32;
        for c in 0..d {
            row[c] += delta * k[c];
            o += row[c] * q[c];
        }
        out[r] = o;
    }
}
