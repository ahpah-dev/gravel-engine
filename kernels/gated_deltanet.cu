// Copyright 2026 Gravel Engine Contributors — Apache-2.0
// Qwen4-35B-A3B Gated DeltaNet fused recurrent state-update kernel.
// Constant O(head_dim^2) VRAM state per layer regardless of 1M token context!

#include "gravel_blackwell.cuh"

namespace gravel {

__global__ void gated_deltanet_step_kernel(
    float* __restrict__ state,      // [n_heads, head_dim, head_dim]
    const float* __restrict__ q,    // [n_heads, head_dim]
    const float* __restrict__ k,    // [n_heads, head_dim]
    const float* __restrict__ v,    // [n_heads, head_dim]
    const float* __restrict__ decay,// [n_heads]
    const float* __restrict__ beta, // [n_heads]
    float* __restrict__ out,        // [n_heads, head_dim]
    uint32_t head_dim
) {
    const uint32_t h = blockIdx.x;
    const uint32_t row = threadIdx.x;
    if (row >= head_dim) return;

    float* s_row = state + (static_cast<size_t>(h) * head_dim + row) * head_dim;
    const float* q_h = q + h * head_dim;
    const float* k_h = k + h * head_dim;
    const float* v_h = v + h * head_dim;
    const float g = decay[h];
    const float b = beta[h];

    float pred = 0.0f;
    for (uint32_t c = 0; c < head_dim; ++c) {
        const float sc = s_row[c] * g;
        s_row[c] = sc;
        pred = fmaf(sc, k_h[c], pred);
    }

    const float delta = b * (v_h[row] - pred);
    float o = 0.0f;
    for (uint32_t c = 0; c < head_dim; ++c) {
        const float updated = fmaf(delta, k_h[c], s_row[c]);
        s_row[c] = updated;
        o = fmaf(updated, q_h[c], o);
    }
    out[h * head_dim + row] = o;
}

} // namespace gravel
