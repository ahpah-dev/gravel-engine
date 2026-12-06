// Copyright 2026 Gravel Engine Contributors — Apache-2.0
// Native NVIDIA Blackwell (sm_120) microscaling primitives (NVFP4 E2M1 + FP8 E4M3 + MXFP8)

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace gravel {

struct __align__(1) Nvfp4Block16 {
    uint8_t scale_e4m3;
    uint8_t packed_e2m1[8]; // 16 x 4-bit E2M1 values
};

struct __align__(1) Mxfp8Block32 {
    uint8_t scale_e8m0;
    uint8_t elems_e4m3[32];
};

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t b) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 decode_e2m1_pair(uint8_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // Blackwell sm_120 native hardware FP4 -> FP16x2 conversion instruction!
    uint32_t f16x2;
    uint32_t in_byte = static_cast<uint32_t>(packed);
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(f16x2) : "r"(in_byte));
    __half2 h2 = *reinterpret_cast<__half2*>(&f16x2);
    return __half22float2(h2);
#else
    constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(kLut[packed & 0x0Fu], kLut[packed >> 4]);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

} // namespace gravel
