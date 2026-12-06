// Copyright 2026 Gravel Engine Contributors — Apache-2.0
// Blackwell Flash-Decode GQA with FP8 E4M3 KV-Cache, Sliding Window (Flint 1.1 / Gemma 4),
// and Learned Attention Sinks (Flint 1.1).

#include "gravel_blackwell.cuh"
#include <math.h>

namespace gravel {

__global__ void fp8_gqa_sliding_sink_decode_kernel(
    const float* __restrict__ q,          // [n_heads, head_dim]
    const uint8_t* __restrict__ k_fp8,    // [seq_len, n_kv_heads, head_dim]
    const uint8_t* __restrict__ v_fp8,    // [seq_len, n_kv_heads, head_dim]
    const float* __restrict__ k_scales,   // [seq_len, n_kv_heads]
    const float* __restrict__ v_scales,   // [seq_len, n_kv_heads]
    const float* __restrict__ sink_logit, // optional [n_heads] learned attention sink
    float* __restrict__ out,              // [n_heads, head_dim]
    uint32_t seq_len,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t sliding_window               // 0 = full attention, >0 = sliding window size
) {
    const uint32_t head = blockIdx.x;
    if (head >= n_heads) return;

    const uint32_t kv_head = head / (n_heads / n_kv_heads);
    const uint32_t tid = threadIdx.x;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const float* q_h = q + head * head_dim;

    const uint32_t start_pos =
        (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;

    // Online softmax (FlashAttention-style single pass, zero O(seq_len) scratchpad!)
    float m_i = sink_logit ? sink_logit[head] : -1e30f;
    float l_i = sink_logit ? 1.0f : 0.0f;
    float acc = 0.0f;

    for (uint32_t pos = start_pos; pos < seq_len; ++pos) {
        const size_t kv_off = (static_cast<size_t>(pos) * n_kv_heads + kv_head) * head_dim;
        const float ks = k_scales[pos * n_kv_heads + kv_head];
        const float vs = v_scales[pos * n_kv_heads + kv_head];

        float partial = 0.0f;
        if (tid < head_dim) {
            partial = q_h[tid] * decode_fp8_e4m3(k_fp8[kv_off + tid]) * ks;
        }
        float score = warp_reduce_sum(partial) * inv_sqrt_d;
        score = __shfl_sync(0xffffffffu, score, 0);

        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        if (tid < head_dim) {
            const float vv = decode_fp8_e4m3(v_fp8[kv_off + tid]) * vs;
            acc = acc * alpha + p * vv;
        }
    }

    if (tid < head_dim) {
        out[head * head_dim + tid] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    }
}

} // namespace gravel
