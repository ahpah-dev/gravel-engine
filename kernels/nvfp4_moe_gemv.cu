// Copyright 2026 Gravel Engine Contributors — Apache-2.0
// Blackwell sm_120 NVFP4 fused MoE expert GEMV + SwiGLU / GeGLU kernels

#include "gravel_blackwell.cuh"
#include <math.h>

namespace gravel {

/// Fused Blackwell NVFP4 Gate+Up+SwiGLU expert projection for single-token MoE decode.
/// Uses native `cvt.rn.f16x2.e2m1x2` on sm_120 (RTX 5070 / 5070 Ti / 5080 / 5090).
__global__ void nvfp4_fused_moe_gate_up_swiglu_kernel(
    const Nvfp4Block16* __restrict__ w_gate,
    const Nvfp4Block16* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t intermediate_dim,
    uint32_t hidden_dim,
    bool use_geglu // true for Gemma 4 26B A4B, false for Inkling 2 / Flint 1.1 / Qwen4
) {
    const uint32_t row = blockIdx.x;
    if (row >= intermediate_dim) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t blocks_per_row = (hidden_dim + 15u) >> 4;
    const Nvfp4Block16* g_row = w_gate + static_cast<size_t>(row) * blocks_per_row;
    const Nvfp4Block16* u_row = w_up   + static_cast<size_t>(row) * blocks_per_row;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
        const Nvfp4Block16 bg = g_row[b];
        const Nvfp4Block16 bu = u_row[b];
        const float sg = decode_fp8_e4m3(bg.scale_e4m3);
        const float su = decode_fp8_e4m3(bu.scale_e4m3);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        const uint32_t base = b << 4;

        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const float2 wg = decode_e2m1_pair(bg.packed_e2m1[i]);
            const float2 wu = decode_e2m1_pair(bu.packed_e2m1[i]);
            const uint32_t c0 = base + (i << 1);
            const float x0 = (c0 < hidden_dim) ? x[c0] : 0.0f;
            const float x1 = (c0 + 1u < hidden_dim) ? x[c0 + 1u] : 0.0f;
            dot_g = fmaf(wg.x, x0, fmaf(wg.y, x1, dot_g));
            dot_u = fmaf(wu.x, x0, fmaf(wu.y, x1, dot_u));
        }
        acc_g = fmaf(dot_g, sg, acc_g);
        acc_u = fmaf(dot_u, su, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);

    if (lane == 0) {
        float act;
        if (use_geglu) {
            const float k = 0.7978845608f * (acc_g + 0.044715f * acc_g * acc_g * acc_g);
            act = 0.5f * acc_g * (1.0f + tanhf(k));
        } else {
            act = acc_g / (1.0f + expf(-acc_g));
        }
        out[row] = act * acc_u;
    }
}

} // namespace gravel

extern "C" void gravel_launch_nvfp4_moe_gate_up(
    const void* w_gate,
    const void* w_up,
    const float* x,
    float* out,
    uint32_t intermediate_dim,
    uint32_t hidden_dim,
    int use_geglu,
    cudaStream_t stream
) {
    gravel::nvfp4_fused_moe_gate_up_swiglu_kernel<<<intermediate_dim, 32, 0, stream>>>(
        reinterpret_cast<const gravel::Nvfp4Block16*>(w_gate),
        reinterpret_cast<const gravel::Nvfp4Block16*>(w_up),
        x,
        out,
        intermediate_dim,
        hidden_dim,
        use_geglu != 0
    );
}
