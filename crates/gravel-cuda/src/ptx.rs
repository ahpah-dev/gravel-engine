//! Hand-crafted PTX kernels JIT-compiled by the NVIDIA Driver directly to native
//! Blackwell (`sm_120`) SASS at runtime — zero build-time `nvcc` required.

/// Embedded Gravel PTX module containing Blackwell-optimized MoE inference kernels:
/// - `gravel_nvfp4_gemv`          : High-throughput coalesced NVFP4 (E2M1 + FP8 E4M3) GEMV
/// - `gravel_nvfp4_gemv_scaled`   : NVFP4 GEMV with fused register-level output scaling
/// - `gravel_nvfp4_gate_up_swiglu`: Fused NVFP4 Gate+Up GEMV + scaled SiLU-gated SwiGLU
/// - `gravel_q8_0_gemv`           : Coalesced GGUF Q8_0 warp-cooperative GEMV
/// - `gravel_q8_0_gemv_scaled`    : Q8_0 GEMV with fused register-level output scaling
/// - `gravel_q4_0_gemv`           : Coalesced GGUF Q4_0 warp-cooperative GEMV
/// - `gravel_q4_0_gemv_scaled`    : Q4_0 GEMV with fused register-level output scaling
/// - `gravel_f32_gemv`            : Vectorized float4 FP32 GEMV
/// - `gravel_f32_gemv_scaled`     : FP32 GEMV with fused register-level output scaling
/// - `gravel_rmsnorm`             : RMSNorm with configurable weight offset (0.0 standard, 1.0 Gemma 4)
/// - `gravel_swiglu`              : Fused SiLU-gated SwiGLU activation
/// - `gravel_geglu`               : Fused tanh-GELU GeGLU activation (Gemma 4)
/// - `gravel_axpy`                : MoE expert weighted residual accumulation (`dst += alpha * src`)
/// - `gravel_zero_f32`            : Fast GPU buffer zeroing (`dst[i] = 0.0`)
/// - `gravel_add_f32`             : Elementwise residual addition (`dst[i] += src[i]`)
/// - `gravel_bw_copy`             : GDDR7 memory bandwidth probe kernel
pub const GRAVEL_KERNELS_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// Device helper: decode FP8 E4M3FN byte -> f32 (branch-free, zero LUT memory)
// ============================================================================
.func (.reg .f32 f_out) dev_fp8_e4m3_to_f32(
    .reg .u32 b_in
) {
    .reg .pred %p0;
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;

    and.b32 %r0, b_in, 0x80;
    shl.b32 %r0, %r0, 24;            // sign bit at bit 31
    and.b32 %r1, b_in, 0x7F;         // exp:mant
    shr.u32 %r2, %r1, 3;             // exp (0..15)
    and.b32 %r3, %r1, 0x07;          // mant (0..7)

    // Normal path: ((exp + 120) << 23) | (mant << 20) | sign
    shl.b32 %r4, %r1, 20;
    add.u32 %r4, %r4, 0x3C000000;    // 120 << 23
    or.b32 %r4, %r4, %r0;
    mov.b32 %f0, %r4;

    // Subnormal path (exp == 0): sign | (mant * 2^-9)
    cvt.rn.f32.u32 %f1, %r3;
    mul.f32 %f1, %f1, 0f3B000000;    // 1.0 / 512.0
    mov.b32 %r5, %f1;
    or.b32 %r5, %r5, %r0;
    mov.b32 %f1, %r5;

    setp.eq.u32 %p0, %r2, 0;
    selp.f32 f_out, %f1, %f0, %p0;
    ret;
}

// ============================================================================
// Device helper: decode 4 packed E2M1 nibbles (low 16 bits of q16) in-register
// via PRMT byte-table + cvt.f32.f16 (ZERO constant-cache stalls!) and FMA with
// (x0, x1, x2, x3).
//   lut0 = 0x3E3C3800  (f16 hi-bytes for 0.0, 0.5, 1.0, 1.5)
//   lut1 = 0x46444240  (f16 hi-bytes for 2.0, 3.0, 4.0, 6.0)
// ============================================================================
.func (.reg .f32 acc_out) dev_e2m1_dot4(
    .reg .u32 q16,
    .reg .f32 x0,
    .reg .f32 x1,
    .reg .f32 x2,
    .reg .f32 x3,
    .reg .u32 lut0,
    .reg .u32 lut1,
    .reg .f32 acc_in
) {
    .reg .b16 %h<4>;
    .reg .b32 %r<10>;
    .reg .f32 %f<6>;

    and.b32 %r0, q16, 0x7777;
    prmt.b32 %r1, lut0, lut1, %r0;          // 4 f16 hi-bytes: [m3, m2, m1, m0]
    mov.b32 %r8, 0;
    prmt.b32 %r2, %r8, %r1, 0x5040;         // [|h1|, |h0|]
    prmt.b32 %r3, %r8, %r1, 0x7060;         // [|h3|, |h2|]

    shl.b32 %r4, q16, 12;
    and.b32 %r4, %r4, 0x00008000;
    shl.b32 %r5, q16, 24;
    and.b32 %r5, %r5, 0x80000000;
    or.b32 %r2, %r2, %r4;
    or.b32 %r2, %r2, %r5;

    shl.b32 %r6, q16, 4;
    and.b32 %r6, %r6, 0x00008000;
    shl.b32 %r7, q16, 16;
    and.b32 %r7, %r7, 0x80000000;
    or.b32 %r3, %r3, %r6;
    or.b32 %r3, %r3, %r7;

    mov.b32 {%h0, %h1}, %r2;
    mov.b32 {%h2, %h3}, %r3;
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;

    fma.rn.f32 %f4, %f0, x0, acc_in;
    fma.rn.f32 %f4, %f1, x1, %f4;
    fma.rn.f32 %f4, %f2, x2, %f4;
    fma.rn.f32 acc_out, %f3, x3, %f4;
    ret;
}

// ============================================================================
// Device helper: NVFP4 dot product of half a block (8 elements: 1 u32 nibbles
// + 2x v4.f32 x), multiplied by pre-decoded FP8 scale.
// ============================================================================
.func (.reg .f32 acc_out) dev_nvfp4_half8_full(
    .reg .f32 scale,
    .reg .u32 nibs,
    .reg .u64 x_ptr,
    .reg .u32 lut0,
    .reg .u32 lut1,
    .reg .f32 acc_in
) {
    .reg .u32 %r0;
    .reg .f32 %f<6>;

    mov.f32 %f0, 0.0;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [x_ptr];
    call (%f0), dev_e2m1_dot4, (nibs, %f1, %f2, %f3, %f4, lut0, lut1, %f0);

    shr.u32 %r0, nibs, 16;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [x_ptr + 16];
    call (%f0), dev_e2m1_dot4, (%r0, %f1, %f2, %f3, %f4, lut0, lut1, %f0);

    fma.rn.f32 acc_out, %f0, scale, acc_in;
    ret;
}

// ============================================================================
// Device helper: NVFP4 dot product of one 16-element block with full v4.f32 x
// ============================================================================
.func (.reg .f32 acc_out) dev_nvfp4_block16_full(
    .reg .u32 scale_u8,
    .reg .u32 nibs_lo,
    .reg .u32 nibs_hi,
    .reg .u64 x_ptr,
    .reg .u32 lut0,
    .reg .u32 lut1,
    .reg .f32 acc_in
) {
    .reg .u32 %r<2>;
    .reg .f32 %f<8>;

    call (%f0), dev_fp8_e4m3_to_f32, (scale_u8);
    mov.f32 %f1, 0.0;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [x_ptr];
    call (%f1), dev_e2m1_dot4, (nibs_lo, %f2, %f3, %f4, %f5, lut0, lut1, %f1);

    shr.u32 %r0, nibs_lo, 16;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [x_ptr + 16];
    call (%f1), dev_e2m1_dot4, (%r0, %f2, %f3, %f4, %f5, lut0, lut1, %f1);

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [x_ptr + 32];
    call (%f1), dev_e2m1_dot4, (nibs_hi, %f2, %f3, %f4, %f5, lut0, lut1, %f1);

    shr.u32 %r1, nibs_hi, 16;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [x_ptr + 48];
    call (%f1), dev_e2m1_dot4, (%r1, %f2, %f3, %f4, %f5, lut0, lut1, %f1);

    fma.rn.f32 acc_out, %f1, %f0, acc_in;
    ret;
}

// ============================================================================
// Device helper: NVFP4 dot product of one 16-element block with arbitrary
// alignment & bounds check (used for tail / non-multiple-of-16 columns)
// ============================================================================
.func (.reg .f32 acc_out) dev_nvfp4_block16_tail(
    .reg .u64 blk_ptr,
    .reg .u64 x_base,
    .reg .u32 base_col,
    .reg .u32 cols,
    .reg .u32 lut0,
    .reg .u32 lut1,
    .reg .f32 acc_in
) {
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<10>;

    ld.global.u8 %r0, [blk_ptr];
    call (%f0), dev_fp8_e4m3_to_f32, (%r0);

    // Pack bytes 1..4 into nibs_lo (%r8) and bytes 5..8 into nibs_hi (%r9)
    ld.global.u8 %r1, [blk_ptr + 1];
    ld.global.u8 %r2, [blk_ptr + 2];
    ld.global.u8 %r3, [blk_ptr + 3];
    ld.global.u8 %r4, [blk_ptr + 4];
    shl.b32 %r2, %r2, 8;
    shl.b32 %r3, %r3, 16;
    shl.b32 %r4, %r4, 24;
    or.b32 %r8, %r1, %r2;
    or.b32 %r8, %r8, %r3;
    or.b32 %r8, %r8, %r4;

    ld.global.u8 %r1, [blk_ptr + 5];
    ld.global.u8 %r2, [blk_ptr + 6];
    ld.global.u8 %r3, [blk_ptr + 7];
    ld.global.u8 %r4, [blk_ptr + 8];
    shl.b32 %r2, %r2, 8;
    shl.b32 %r3, %r3, 16;
    shl.b32 %r4, %r4, 24;
    or.b32 %r9, %r1, %r2;
    or.b32 %r9, %r9, %r3;
    or.b32 %r9, %r9, %r4;

    add.u32 %r10, base_col, 16;
    setp.le.u32 %p0, %r10, cols;
    @!%p0 bra NV_TAIL_PARTIAL;

    mul.wide.u32 %rd0, base_col, 4;
    add.u64 %rd0, x_base, %rd0;
    call (acc_out), dev_nvfp4_block16_full, (%r0, %r8, %r9, %rd0, lut0, lut1, acc_in);
    ret;

NV_TAIL_PARTIAL:
    // Partial final block (< 16 valid elements): load 4 groups of 4 with bounds predication
    mov.f32 %f1, 0.0;
    mov.u32 %r11, 0;
NV_TP_LOOP:
    setp.ge.u32 %p1, %r11, 4;
    @%p1 bra NV_TP_DONE;

    shl.b32 %r12, %r11, 2;
    add.u32 %r12, base_col, %r12;    // c0

    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0;
    mov.f32 %f5, 0.0;

    setp.lt.u32 %p2, %r12, cols;
    @%p2 mul.wide.u32 %rd1, %r12, 4;
    @%p2 add.u64 %rd1, x_base, %rd1;
    @%p2 ld.global.f32 %f2, [%rd1];

    add.u32 %r13, %r12, 1;
    setp.lt.u32 %p2, %r13, cols;
    @%p2 mul.wide.u32 %rd1, %r13, 4;
    @%p2 add.u64 %rd1, x_base, %rd1;
    @%p2 ld.global.f32 %f3, [%rd1];

    add.u32 %r13, %r12, 2;
    setp.lt.u32 %p2, %r13, cols;
    @%p2 mul.wide.u32 %rd1, %r13, 4;
    @%p2 add.u64 %rd1, x_base, %rd1;
    @%p2 ld.global.f32 %f4, [%rd1];

    add.u32 %r13, %r12, 3;
    setp.lt.u32 %p2, %r13, cols;
    @%p2 mul.wide.u32 %rd1, %r13, 4;
    @%p2 add.u64 %rd1, x_base, %rd1;
    @%p2 ld.global.f32 %f5, [%rd1];

    // Select 16-bit nibble group: r11=0->r8 lo, 1->r8 hi, 2->r9 lo, 3->r9 hi
    and.b32 %r14, %r11, 2;
    setp.eq.u32 %p3, %r14, 0;
    selp.u32 %r15, %r8, %r9, %p3;
    and.b32 %r14, %r11, 1;
    setp.ne.u32 %p4, %r14, 0;
    @%p4 shr.u32 %r15, %r15, 16;

    call (%f1), dev_e2m1_dot4, (%r15, %f2, %f3, %f4, %f5, lut0, lut1, %f1);
    add.u32 %r11, %r11, 1;
    bra NV_TP_LOOP;

NV_TP_DONE:
    fma.rn.f32 acc_out, %f1, %f0, acc_in;
    ret;
}

// ============================================================================
// Device helper: Q8_0 8-element dot product (2 packed u32 of i8 + 2 v4.f32 x)
// ============================================================================
.func (.reg .f32 acc_out) dev_q8_dot8(
    .reg .u32 q0,
    .reg .u32 q1,
    .reg .u64 x_ptr,
    .reg .f32 scale,
    .reg .f32 acc_in
) {
    .reg .s32 %s<4>;
    .reg .f32 %f<10>;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [x_ptr];
    bfe.s32 %s0, q0, 0, 8;
    bfe.s32 %s1, q0, 8, 8;
    bfe.s32 %s2, q0, 16, 8;
    bfe.s32 %s3, q0, 24, 8;
    cvt.rn.f32.s32 %f4, %s0;
    cvt.rn.f32.s32 %f5, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    cvt.rn.f32.s32 %f7, %s3;
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [x_ptr + 16];
    bfe.s32 %s0, q1, 0, 8;
    bfe.s32 %s1, q1, 8, 8;
    bfe.s32 %s2, q1, 16, 8;
    bfe.s32 %s3, q1, 24, 8;
    cvt.rn.f32.s32 %f4, %s0;
    cvt.rn.f32.s32 %f5, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    cvt.rn.f32.s32 %f7, %s3;
    fma.rn.f32 %f8, %f4, %f0, %f8;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;

    fma.rn.f32 acc_out, %f8, scale, acc_in;
    ret;
}

// ============================================================================
// Device helper: Q4_0 8-element dot product (1 u32 = 4 nibble bytes -> 4 lo + 4 hi)
// ============================================================================
.func (.reg .f32 acc_out) dev_q4_dot8(
    .reg .u32 q,
    .reg .u64 x_lo_ptr,
    .reg .u64 x_hi_ptr,
    .reg .f32 scale,
    .reg .f32 acc_in
) {
    .reg .b32 %s<4>;
    .reg .f32 %f<10>;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [x_lo_ptr];
    bfe.u32 %s0, q, 0, 4;
    bfe.u32 %s1, q, 8, 4;
    bfe.u32 %s2, q, 16, 4;
    bfe.u32 %s3, q, 24, 4;
    sub.s32 %s0, %s0, 8;
    sub.s32 %s1, %s1, 8;
    sub.s32 %s2, %s2, 8;
    sub.s32 %s3, %s3, 8;
    cvt.rn.f32.s32 %f4, %s0;
    cvt.rn.f32.s32 %f5, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    cvt.rn.f32.s32 %f7, %s3;
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [x_hi_ptr];
    bfe.u32 %s0, q, 4, 4;
    bfe.u32 %s1, q, 12, 4;
    bfe.u32 %s2, q, 20, 4;
    bfe.u32 %s3, q, 28, 4;
    sub.s32 %s0, %s0, 8;
    sub.s32 %s1, %s1, 8;
    sub.s32 %s2, %s2, 8;
    sub.s32 %s3, %s3, 8;
    cvt.rn.f32.s32 %f4, %s0;
    cvt.rn.f32.s32 %f5, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    cvt.rn.f32.s32 %f7, %s3;
    fma.rn.f32 %f8, %f4, %f0, %f8;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;

    fma.rn.f32 acc_out, %f8, scale, acc_in;
    ret;
}

// ============================================================================
// 1A. High-Throughput Coalesced NVFP4 GEMV (1..4 warps/CTA, 1 warp per row,
//     2 lanes/block = 16 blocks/iter = 144B coalesced + 100% contiguous x!)
//     Supports both legacy Grid=(rows), Block=(32) AND fast Grid=(ceil(rows/4)),
//     Block=(128) automatically via ntid.x >> 5!
// ============================================================================
.visible .entry gravel_nvfp4_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .shared .align 4 .u32 smem_nv[152];   // 4 warps x 38 u32 (144B + 8B pad)
    .reg .pred %p<6>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;                  // warps_per_cta
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                  // warp_id (0..3)
    and.b32 %r6, %r4, 31;                 // lane (0..31)
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;        // row = ctaid.x * warps_per_cta + warp_id
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra NV1_DONE;

    add.u32 %r8, %r2, 15;
    shr.u32 %r8, %r8, 4;                  // blocks_per_row
    mul.lo.u32 %r9, %r8, 9;               // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;             // row_ptr

    mov.u32 %r28, 0x3E3C3800;             // lut0
    mov.u32 %r29, 0x46444240;             // lut1
    mov.f32 %f1, 0.0;                     // lane accumulator
    mov.u32 %r10, 0;                      // b_chunk = 0

    // Fast path requires 4-byte aligned row_ptr and warp_id < 4
    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra NV1_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra NV1_TAIL;

    // Precompute warp smem base & 2-lanes-per-block offsets
    mov.u64 %rd6, smem_nv;
    mul.lo.u32 %r12, %r5, 152;            // warp_id * 38 * 4
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;             // warp_smem

    shl.b32 %r13, %r6, 2;                 // lane * 4
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;             // smem_wr = warp_smem + lane*4

    // k = lane >> 1 (0..15), half = lane & 1 (0..1)
    shr.u32 %r14, %r6, 1;
    and.b32 %r15, %r6, 1;
    mul.lo.u32 %r16, %r14, 9;             // scale byte offset = k * 9
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd14, %rd6, %rd7;            // smem_scale_rd

    shl.b32 %r17, %r15, 2;                // half * 4
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 1;                // nib_off = k*9 + 1 + half*4
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd9, %rd6, %rd7;             // smem_nib_rd
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;                // bit shift (0, 8, 16, 24)
    setp.lt.u32 %p2, %r6, 4;              // lanes 0..3 load words 32..35

    mov.u64 %rd10, %rd5;                  // chunk_ptr = row_ptr
    shl.b32 %r20, %r6, 5;                 // lane * 32 bytes (8 f32s, 100% contiguous!)
    cvt.u64.u32 %rd11, %r20;
    add.u64 %rd11, %rd2, %rd11;           // x_lane_ptr = x + lane*32

NV1_FAST_LOOP:
    add.u32 %r21, %r10, 16;
    setp.gt.u32 %p3, %r21, %r8;           // b_chunk + 16 > blocks_per_row?
    @%p3 bra NV1_TAIL;
    shl.b32 %r22, %r21, 4;                // (b_chunk + 16) * 16
    setp.gt.u32 %p3, %r22, %r2;           // exceeds cols?
    @%p3 bra NV1_TAIL;

    // 2 coalesced 32-bit global loads for 16 blocks (144 bytes = 36 u32)
    cvt.u64.u32 %rd12, %r13;
    add.u64 %rd12, %rd10, %rd12;
    ld.global.u32 %r23, [%rd12];
    st.shared.u32 [%rd8], %r23;
    @%p2 ld.global.u32 %r24, [%rd12 + 128];
    @%p2 st.shared.u32 [%rd8 + 128], %r24;
    bar.warp.sync 0xffffffff;

    ld.shared.u8 %r25, [%rd14];           // FP8 scale (broadcast across lane pair)
    call (%f3), dev_fp8_e4m3_to_f32, (%r25);
    ld.shared.u32 %r23, [%rd9];
    ld.shared.u32 %r24, [%rd9 + 4];
    shf.r.clamp.b32 %r26, %r23, %r24, %r19; // 4 nibble bytes (8 E2M1 weights)

    call (%f1), dev_nvfp4_half8_full, (%f3, %r26, %rd11, %r28, %r29, %f1);

    add.u32 %r10, %r10, 16;
    add.u64 %rd10, %rd10, 144;
    add.u64 %rd11, %rd11, 1024;           // 256 f32s
    bra NV1_FAST_LOOP;

NV1_TAIL:
    add.u32 %r10, %r10, %r6;                 // b = b_chunk + lane
NV1_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra NV1_REDUCE;

    mul.wide.u32 %rd12, %r10, 9;
    add.u64 %rd12, %rd5, %rd12;              // blk_ptr
    shl.b32 %r18, %r10, 4;                   // base_col
    call (%f1), dev_nvfp4_block16_tail, (%rd12, %rd2, %r18, %r2, %r28, %r29, %f1);

    add.u32 %r10, %r10, 32;
    bra NV1_TAIL_LOOP;

NV1_REDUCE:
    shfl.sync.down.b32 %f2, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd13, %r7, 4;
    @%p5 add.u64 %rd13, %rd3, %rd13;
    @%p5 st.global.f32 [%rd13], %f1;

NV1_DONE:
    ret;
}

// ============================================================================
// 1B. Scaled NVFP4 GEMV: y[row] = scale * dot(W_nvfp4[row], x)
// ============================================================================
.visible .entry gravel_nvfp4_gemv_scaled(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .shared .align 4 .u32 smem_nvs[152];
    .reg .pred %p<6>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f4, [p_scale];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra NVS_DONE;

    add.u32 %r8, %r2, 15;
    shr.u32 %r8, %r8, 4;
    mul.lo.u32 %r9, %r8, 9;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;

    mov.u32 %r28, 0x3E3C3800;
    mov.u32 %r29, 0x46444240;
    mov.f32 %f1, 0.0;
    mov.u32 %r10, 0;

    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra NVS_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra NVS_TAIL;

    mov.u64 %rd6, smem_nvs;
    mul.lo.u32 %r12, %r5, 152;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;

    shl.b32 %r13, %r6, 2;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;

    shr.u32 %r14, %r6, 1;
    and.b32 %r15, %r6, 1;
    mul.lo.u32 %r16, %r14, 9;
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd14, %rd6, %rd7;

    shl.b32 %r17, %r15, 2;
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 1;
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd9, %rd6, %rd7;
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;
    setp.lt.u32 %p2, %r6, 4;

    mov.u64 %rd10, %rd5;
    shl.b32 %r20, %r6, 5;
    cvt.u64.u32 %rd11, %r20;
    add.u64 %rd11, %rd2, %rd11;

NVS_FAST_LOOP:
    add.u32 %r21, %r10, 16;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra NVS_TAIL;
    shl.b32 %r22, %r21, 4;
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra NVS_TAIL;

    cvt.u64.u32 %rd12, %r13;
    add.u64 %rd12, %rd10, %rd12;
    ld.global.u32 %r23, [%rd12];
    st.shared.u32 [%rd8], %r23;
    @%p2 ld.global.u32 %r24, [%rd12 + 128];
    @%p2 st.shared.u32 [%rd8 + 128], %r24;
    bar.warp.sync 0xffffffff;

    ld.shared.u8 %r25, [%rd14];
    call (%f3), dev_fp8_e4m3_to_f32, (%r25);
    ld.shared.u32 %r23, [%rd9];
    ld.shared.u32 %r24, [%rd9 + 4];
    shf.r.clamp.b32 %r26, %r23, %r24, %r19;

    call (%f1), dev_nvfp4_half8_full, (%f3, %r26, %rd11, %r28, %r29, %f1);

    add.u32 %r10, %r10, 16;
    add.u64 %rd10, %rd10, 144;
    add.u64 %rd11, %rd11, 1024;
    bra NVS_FAST_LOOP;

NVS_TAIL:
    add.u32 %r10, %r10, %r6;
NVS_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra NVS_REDUCE;

    mul.wide.u32 %rd12, %r10, 9;
    add.u64 %rd12, %rd5, %rd12;
    shl.b32 %r18, %r10, 4;
    call (%f1), dev_nvfp4_block16_tail, (%rd12, %rd2, %r18, %r2, %r28, %r29, %f1);

    add.u32 %r10, %r10, 32;
    bra NVS_TAIL_LOOP;

NVS_REDUCE:
    shfl.sync.down.b32 %f2, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f2;

    mul.f32 %f1, %f1, %f4;
    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd13, %r7, 4;
    @%p5 add.u64 %rd13, %rd3, %rd13;
    @%p5 st.global.f32 [%rd13], %f1;

NVS_DONE:
    ret;
}

// ============================================================================
// 1C. Fused NVFP4 Gate+Up GEMV + Scaled SwiGLU (ZERO intermediate GDDR7 writes!)
//     out[row] = SiLU(scale_gate * dot(W_gate[row], x)) * (scale_up * dot(W_up[row], x))
//     2 lanes/block (144B/iter) -> loads x ONCE (100% contiguous) & reuses for both!
// ============================================================================
.visible .entry gravel_nvfp4_gate_up_swiglu(
    .param .u64 p_w_gate,
    .param .u64 p_w_up,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale_gate,
    .param .f32 p_scale_up
) {
    .shared .align 4 .u32 smem_g[152];    // 4 warps x 38 u32
    .shared .align 4 .u32 smem_u[152];    // 4 warps x 38 u32
    .reg .pred %p<6>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_w_gate];
    ld.param.u64 %rd2, [p_w_up];
    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f12, [p_scale_gate];
    ld.param.f32 %f13, [p_scale_up];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                  // warp_id
    and.b32 %r6, %r4, 31;                 // lane
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;        // row
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra FGU_DONE;

    add.u32 %r8, %r2, 15;
    shr.u32 %r8, %r8, 4;                  // blocks_per_row
    mul.lo.u32 %r9, %r8, 9;               // row_stride
    mul.wide.u32 %rd5, %r7, %r9;
    add.u64 %rd6, %rd1, %rd5;             // row_ptr_g
    add.u64 %rd7, %rd2, %rd5;             // row_ptr_u

    mov.u32 %r34, 0x3E3C3800;             // lut0
    mov.u32 %r35, 0x46444240;             // lut1
    mov.f32 %f1, 0.0;                     // acc_g
    mov.f32 %f2, 0.0;                     // acc_u
    mov.u32 %r10, 0;                      // b_chunk

    or.b64 %rd8, %rd6, %rd7;
    cvt.u32.u64 %r11, %rd8;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra FGU_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra FGU_TAIL;

    mul.lo.u32 %r12, %r5, 152;
    cvt.u64.u32 %rd8, %r12;
    mov.u64 %rd9, smem_g;
    add.u64 %rd9, %rd9, %rd8;             // warp_smem_g
    mov.u64 %rd10, smem_u;
    add.u64 %rd10, %rd10, %rd8;           // warp_smem_u

    shl.b32 %r13, %r6, 2;                 // lane * 4
    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd11, %rd9, %rd8;            // smem_g_wr
    add.u64 %rd12, %rd10, %rd8;           // smem_u_wr

    shr.u32 %r14, %r6, 1;                 // k = 0..15
    and.b32 %r15, %r6, 1;                 // half = 0..1
    mul.lo.u32 %r16, %r14, 9;             // scale offset = k*9
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd22, %rd9, %rd8;            // smem_g_sc
    add.u64 %rd23, %rd10, %rd8;           // smem_u_sc

    shl.b32 %r17, %r15, 2;
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 1;                // nib_off
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd8, %r18;
    add.u64 %rd13, %rd9, %rd8;            // smem_g_rd
    add.u64 %rd14, %rd10, %rd8;           // smem_u_rd
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;
    setp.lt.u32 %p2, %r6, 4;

    mov.u64 %rd15, %rd6;                  // chunk_ptr_g
    mov.u64 %rd16, %rd7;                  // chunk_ptr_u
    shl.b32 %r20, %r6, 5;                 // lane * 32 bytes (8 f32s)
    cvt.u64.u32 %rd17, %r20;
    add.u64 %rd17, %rd3, %rd17;           // x_lane_ptr

FGU_FAST_LOOP:
    add.u32 %r21, %r10, 16;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra FGU_TAIL;
    shl.b32 %r22, %r21, 4;
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra FGU_TAIL;

    cvt.u64.u32 %rd18, %r13;
    add.u64 %rd19, %rd15, %rd18;
    ld.global.u32 %r23, [%rd19];
    st.shared.u32 [%rd11], %r23;
    @%p2 ld.global.u32 %r24, [%rd19 + 128];
    @%p2 st.shared.u32 [%rd11 + 128], %r24;

    add.u64 %rd20, %rd16, %rd18;
    ld.global.u32 %r25, [%rd20];
    st.shared.u32 [%rd12], %r25;
    @%p2 ld.global.u32 %r26, [%rd20 + 128];
    @%p2 st.shared.u32 [%rd12 + 128], %r26;
    bar.warp.sync 0xffffffff;

    ld.shared.u8 %r23, [%rd22];
    ld.shared.u8 %r24, [%rd23];
    call (%f3), dev_fp8_e4m3_to_f32, (%r23); // sg
    call (%f4), dev_fp8_e4m3_to_f32, (%r24); // su

    ld.shared.u32 %r25, [%rd13];
    ld.shared.u32 %r26, [%rd13 + 4];
    shf.r.clamp.b32 %r27, %r25, %r26, %r19;  // g_nibs (8 weights)

    ld.shared.u32 %r28, [%rd14];
    ld.shared.u32 %r29, [%rd14 + 4];
    shf.r.clamp.b32 %r30, %r28, %r29, %r19;  // u_nibs (8 weights)

    mov.f32 %f5, 0.0;
    mov.f32 %f6, 0.0;

    // Shared x loads: 2x v4.f32 reused for BOTH gate and up!
    ld.global.v4.f32 {%f7, %f8, %f9, %f10}, [%rd17];
    call (%f5), dev_e2m1_dot4, (%r27, %f7, %f8, %f9, %f10, %r34, %r35, %f5);
    call (%f6), dev_e2m1_dot4, (%r30, %f7, %f8, %f9, %f10, %r34, %r35, %f6);

    shr.u32 %r31, %r27, 16;
    shr.u32 %r32, %r30, 16;
    ld.global.v4.f32 {%f7, %f8, %f9, %f10}, [%rd17 + 16];
    call (%f5), dev_e2m1_dot4, (%r31, %f7, %f8, %f9, %f10, %r34, %r35, %f5);
    call (%f6), dev_e2m1_dot4, (%r32, %f7, %f8, %f9, %f10, %r34, %r35, %f6);

    fma.rn.f32 %f1, %f5, %f3, %f1;
    fma.rn.f32 %f2, %f6, %f4, %f2;

    add.u32 %r10, %r10, 16;
    add.u64 %rd15, %rd15, 144;
    add.u64 %rd16, %rd16, 144;
    add.u64 %rd17, %rd17, 1024;
    bra FGU_FAST_LOOP;

FGU_TAIL:
    add.u32 %r10, %r10, %r6;
FGU_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra FGU_REDUCE;

    mul.wide.u32 %rd18, %r10, 9;
    add.u64 %rd19, %rd6, %rd18;
    add.u64 %rd20, %rd7, %rd18;
    shl.b32 %r18, %r10, 4;
    call (%f1), dev_nvfp4_block16_tail, (%rd19, %rd3, %r18, %r2, %r34, %r35, %f1);
    call (%f2), dev_nvfp4_block16_tail, (%rd20, %rd3, %r18, %r2, %r34, %r35, %f2);

    add.u32 %r10, %r10, 32;
    bra FGU_TAIL_LOOP;

FGU_REDUCE:
    shfl.sync.down.b32 %f7, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f7;
    shfl.sync.down.b32 %f7, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f7;
    shfl.sync.down.b32 %f7, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f7;
    shfl.sync.down.b32 %f7, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f7;
    shfl.sync.down.b32 %f7, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f7;

    shfl.sync.down.b32 %f8, %f2, 16, 31, 0xffffffff;
    add.f32 %f2, %f2, %f8;
    shfl.sync.down.b32 %f8, %f2, 8, 31, 0xffffffff;
    add.f32 %f2, %f2, %f8;
    shfl.sync.down.b32 %f8, %f2, 4, 31, 0xffffffff;
    add.f32 %f2, %f2, %f8;
    shfl.sync.down.b32 %f8, %f2, 2, 31, 0xffffffff;
    add.f32 %f2, %f2, %f8;
    shfl.sync.down.b32 %f8, %f2, 1, 31, 0xffffffff;
    add.f32 %f2, %f2, %f8;

    setp.eq.u32 %p5, %r6, 0;
    @!%p5 bra FGU_DONE;

    // Apply per-matrix scales then fused SiLU(g) * u
    mul.f32 %f1, %f1, %f12;               // g = scale_gate * (W_g * x)
    mul.f32 %f2, %f2, %f13;               // u = scale_up * (W_u * x)
    neg.f32 %f9, %f1;
    mul.f32 %f9, %f9, 0f3FB8AA3B;         // -g * log2(e)
    ex2.approx.f32 %f10, %f9;
    add.f32 %f10, %f10, 1.0;
    rcp.approx.f32 %f10, %f10;
    mul.f32 %f11, %f1, %f10;              // SiLU(g)
    mul.f32 %f11, %f11, %f2;              // SiLU(g) * u

    mul.wide.u32 %rd21, %r7, 4;
    add.u64 %rd21, %rd4, %rd21;
    st.global.f32 [%rd21], %f11;

FGU_DONE:
    ret;
}

// ============================================================================
// 2A. Coalesced GGUF Q8_0 GEMV (34B/32-elem block; 4 lanes/block = 8 blocks/iter)
// ============================================================================
.visible .entry gravel_q8_0_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .shared .align 4 .u32 smem_q8[280];   // 4 warps x 70 u32 (272B + 8B pad)
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                  // warp_id
    and.b32 %r6, %r4, 31;                 // lane
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;        // row
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra Q8_DONE;

    add.u32 %r8, %r2, 31;
    shr.u32 %r8, %r8, 5;                  // blocks_per_row
    mul.lo.u32 %r9, %r8, 34;              // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;             // row_ptr

    mov.f32 %f1, 0.0;
    mov.u32 %r10, 0;                      // b_chunk

    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra Q8_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra Q8_TAIL;

    mov.u64 %rd6, smem_q8;
    mul.lo.u32 %r12, %r5, 280;            // warp_id * 70 * 4
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;             // warp_smem

    shl.b32 %r13, %r6, 2;                 // lane * 4
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;             // smem_wr

    // 4 lanes per block: k = lane >> 2 (0..7), sub = lane & 3 (0..3)
    shr.u32 %r14, %r6, 2;
    and.b32 %r15, %r6, 3;
    mul.lo.u32 %r16, %r14, 34;            // scale byte offset in warp_smem (always 2B aligned!)
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd9, %rd6, %rd7;             // smem_scale_rd

    shl.b32 %r17, %r15, 3;                // sub * 8
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 2;                // weight byte offset
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd10, %rd6, %rd7;            // smem_w_rd
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;                // shift = 0 or 16
    setp.lt.u32 %p2, %r6, 4;              // lanes 0..3 load words 64..67

    mov.u64 %rd11, %rd5;                  // chunk_ptr
    shl.b32 %r20, %r6, 5;                 // lane * 32 bytes (8 f32s, 100% coalesced!)
    cvt.u64.u32 %rd12, %r20;
    add.u64 %rd12, %rd2, %rd12;           // x_lane_ptr

Q8_FAST_LOOP:
    add.u32 %r21, %r10, 8;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra Q8_TAIL;
    shl.b32 %r22, %r21, 5;                // (b_chunk + 8) * 32
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra Q8_TAIL;

    cvt.u64.u32 %rd13, %r13;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u32 %r23, [%rd13];
    ld.global.u32 %r24, [%rd13 + 128];
    st.shared.u32 [%rd8], %r23;
    st.shared.u32 [%rd8 + 128], %r24;
    @%p2 ld.global.u32 %r25, [%rd13 + 256];
    @%p2 st.shared.u32 [%rd8 + 256], %r25;
    bar.warp.sync 0xffffffff;

    ld.shared.b16 %h0, [%rd9];
    cvt.f32.f16 %f2, %h0;
    ld.shared.u32 %r23, [%rd10];
    ld.shared.u32 %r24, [%rd10 + 4];
    ld.shared.u32 %r25, [%rd10 + 8];
    shf.r.clamp.b32 %r26, %r23, %r24, %r19;
    shf.r.clamp.b32 %r27, %r24, %r25, %r19;

    call (%f1), dev_q8_dot8, (%r26, %r27, %rd12, %f2, %f1);

    add.u32 %r10, %r10, 8;
    add.u64 %rd11, %rd11, 272;            // 8 * 34
    add.u64 %rd12, %rd12, 1024;           // 256 f32s
    bra Q8_FAST_LOOP;

Q8_TAIL:
    add.u32 %r10, %r10, %r6;
Q8_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra Q8_REDUCE;

    mul.wide.u32 %rd13, %r10, 34;
    add.u64 %rd13, %rd5, %rd13;
    ld.global.b16 %h0, [%rd13];
    cvt.f32.f16 %f2, %h0;
    shl.b32 %r21, %r10, 5;
    mov.f32 %f3, 0.0;
    mov.u32 %r22, 0;
Q8_TI:
    setp.ge.u32 %p5, %r22, 32;
    @%p5 bra Q8_TI_DONE;
    add.u32 %r23, %r21, %r22;
    setp.ge.u32 %p5, %r23, %r2;
    @%p5 bra Q8_TI_DONE;
    add.u32 %r24, %r22, 2;
    cvt.u64.u32 %rd14, %r24;
    add.u64 %rd14, %rd13, %rd14;
    ld.global.s8 %r25, [%rd14];
    cvt.rn.f32.s32 %f4, %r25;
    mul.wide.u32 %rd15, %r23, 4;
    add.u64 %rd15, %rd2, %rd15;
    ld.global.f32 %f5, [%rd15];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r22, %r22, 1;
    bra Q8_TI;
Q8_TI_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r10, %r10, 32;
    bra Q8_TAIL_LOOP;

Q8_REDUCE:
    shfl.sync.down.b32 %f6, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;

    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd15, %r7, 4;
    @%p5 add.u64 %rd15, %rd3, %rd15;
    @%p5 st.global.f32 [%rd15], %f1;

Q8_DONE:
    ret;
}

// ============================================================================
// 2B. Scaled GGUF Q8_0 GEMV: y[row] = scale * dot(W_q8_0[row], x)
// ============================================================================
.visible .entry gravel_q8_0_gemv_scaled(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .shared .align 4 .u32 smem_q8s[280];
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f7, [p_scale];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra Q8S_DONE;

    add.u32 %r8, %r2, 31;
    shr.u32 %r8, %r8, 5;
    mul.lo.u32 %r9, %r8, 34;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r10, 0;

    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra Q8S_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra Q8S_TAIL;

    mov.u64 %rd6, smem_q8s;
    mul.lo.u32 %r12, %r5, 280;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;

    shl.b32 %r13, %r6, 2;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;

    shr.u32 %r14, %r6, 2;
    and.b32 %r15, %r6, 3;
    mul.lo.u32 %r16, %r14, 34;
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd9, %rd6, %rd7;

    shl.b32 %r17, %r15, 3;
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 2;
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd10, %rd6, %rd7;
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;
    setp.lt.u32 %p2, %r6, 4;

    mov.u64 %rd11, %rd5;
    shl.b32 %r20, %r6, 5;
    cvt.u64.u32 %rd12, %r20;
    add.u64 %rd12, %rd2, %rd12;

Q8S_FAST_LOOP:
    add.u32 %r21, %r10, 8;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra Q8S_TAIL;
    shl.b32 %r22, %r21, 5;
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra Q8S_TAIL;

    cvt.u64.u32 %rd13, %r13;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u32 %r23, [%rd13];
    ld.global.u32 %r24, [%rd13 + 128];
    st.shared.u32 [%rd8], %r23;
    st.shared.u32 [%rd8 + 128], %r24;
    @%p2 ld.global.u32 %r25, [%rd13 + 256];
    @%p2 st.shared.u32 [%rd8 + 256], %r25;
    bar.warp.sync 0xffffffff;

    ld.shared.b16 %h0, [%rd9];
    cvt.f32.f16 %f2, %h0;
    ld.shared.u32 %r23, [%rd10];
    ld.shared.u32 %r24, [%rd10 + 4];
    ld.shared.u32 %r25, [%rd10 + 8];
    shf.r.clamp.b32 %r26, %r23, %r24, %r19;
    shf.r.clamp.b32 %r27, %r24, %r25, %r19;

    call (%f1), dev_q8_dot8, (%r26, %r27, %rd12, %f2, %f1);

    add.u32 %r10, %r10, 8;
    add.u64 %rd11, %rd11, 272;
    add.u64 %rd12, %rd12, 1024;
    bra Q8S_FAST_LOOP;

Q8S_TAIL:
    add.u32 %r10, %r10, %r6;
Q8S_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra Q8S_REDUCE;

    mul.wide.u32 %rd13, %r10, 34;
    add.u64 %rd13, %rd5, %rd13;
    ld.global.b16 %h0, [%rd13];
    cvt.f32.f16 %f2, %h0;
    shl.b32 %r21, %r10, 5;
    mov.f32 %f3, 0.0;
    mov.u32 %r22, 0;
Q8S_TI:
    setp.ge.u32 %p5, %r22, 32;
    @%p5 bra Q8S_TI_DONE;
    add.u32 %r23, %r21, %r22;
    setp.ge.u32 %p5, %r23, %r2;
    @%p5 bra Q8S_TI_DONE;
    add.u32 %r24, %r22, 2;
    cvt.u64.u32 %rd14, %r24;
    add.u64 %rd14, %rd13, %rd14;
    ld.global.s8 %r25, [%rd14];
    cvt.rn.f32.s32 %f4, %r25;
    mul.wide.u32 %rd15, %r23, 4;
    add.u64 %rd15, %rd2, %rd15;
    ld.global.f32 %f5, [%rd15];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r22, %r22, 1;
    bra Q8S_TI;
Q8S_TI_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r10, %r10, 32;
    bra Q8S_TAIL_LOOP;

Q8S_REDUCE:
    shfl.sync.down.b32 %f6, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.down.b32 %f6, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;

    mul.f32 %f1, %f1, %f7;
    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd15, %r7, 4;
    @%p5 add.u64 %rd15, %rd3, %rd15;
    @%p5 st.global.f32 [%rd15], %f1;

Q8S_DONE:
    ret;
}

// ============================================================================
// 3A. Coalesced GGUF Q4_0 GEMV (18B/32-elem block; 4 lanes/block = 8 blocks/iter)
// ============================================================================
.visible .entry gravel_q4_0_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .shared .align 4 .u32 smem_q4[152];   // 4 warps x 38 u32 (144B + 8B pad)
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra Q4_DONE;

    add.u32 %r8, %r2, 31;
    shr.u32 %r8, %r8, 5;
    mul.lo.u32 %r9, %r8, 18;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r10, 0;

    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra Q4_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra Q4_TAIL;

    mov.u64 %rd6, smem_q4;
    mul.lo.u32 %r12, %r5, 152;            // warp_id * 38 * 4
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;

    shl.b32 %r13, %r6, 2;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;

    shr.u32 %r14, %r6, 2;                 // k = 0..7
    and.b32 %r15, %r6, 3;                 // sub = 0..3
    mul.lo.u32 %r16, %r14, 18;
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd9, %rd6, %rd7;             // smem_scale_rd

    shl.b32 %r17, %r15, 2;                // sub * 4
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 2;                // nibble byte offset
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd10, %rd6, %rd7;            // smem_w_rd
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;
    setp.lt.u32 %p2, %r6, 4;              // lanes 0..3 load words 32..35

    mov.u64 %rd11, %rd5;
    // x_lo_ptr = x + (k*32 + sub*4)*4, x_hi_ptr = x_lo_ptr + 64
    shl.b32 %r20, %r14, 5;
    shl.b32 %r21, %r15, 2;
    add.u32 %r20, %r20, %r21;
    shl.b32 %r20, %r20, 2;
    cvt.u64.u32 %rd12, %r20;
    add.u64 %rd12, %rd2, %rd12;           // x_lo_ptr
    add.u64 %rd13, %rd12, 64;             // x_hi_ptr

Q4_FAST_LOOP:
    add.u32 %r21, %r10, 8;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra Q4_TAIL;
    shl.b32 %r22, %r21, 5;
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra Q4_TAIL;

    cvt.u64.u32 %rd14, %r13;
    add.u64 %rd14, %rd11, %rd14;
    ld.global.u32 %r23, [%rd14];
    st.shared.u32 [%rd8], %r23;
    @%p2 ld.global.u32 %r24, [%rd14 + 128];
    @%p2 st.shared.u32 [%rd8 + 128], %r24;
    bar.warp.sync 0xffffffff;

    ld.shared.b16 %h0, [%rd9];
    cvt.f32.f16 %f2, %h0;
    ld.shared.u32 %r23, [%rd10];
    ld.shared.u32 %r24, [%rd10 + 4];
    shf.r.clamp.b32 %r25, %r23, %r24, %r19;

    call (%f1), dev_q4_dot8, (%r25, %rd12, %rd13, %f2, %f1);

    add.u32 %r10, %r10, 8;
    add.u64 %rd11, %rd11, 144;            // 8 * 18
    add.u64 %rd12, %rd12, 1024;           // 256 f32s
    add.u64 %rd13, %rd13, 1024;
    bra Q4_FAST_LOOP;

Q4_TAIL:
    add.u32 %r10, %r10, %r6;
Q4_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra Q4_REDUCE;

    mul.wide.u32 %rd14, %r10, 18;
    add.u64 %rd14, %rd5, %rd14;
    ld.global.b16 %h0, [%rd14];
    cvt.f32.f16 %f2, %h0;
    shl.b32 %r21, %r10, 5;
    mov.f32 %f3, 0.0;
    mov.u32 %r22, 0;
Q4_TI:
    setp.ge.u32 %p5, %r22, 16;
    @%p5 bra Q4_TI_DONE;
    add.u32 %r23, %r22, 2;
    cvt.u64.u32 %rd15, %r23;
    add.u64 %rd15, %rd14, %rd15;
    ld.global.u8 %r24, [%rd15];
    and.b32 %r25, %r24, 0x0F;
    sub.s32 %r25, %r25, 8;
    cvt.rn.f32.s32 %f4, %r25;
    shr.u32 %r26, %r24, 4;
    sub.s32 %r26, %r26, 8;
    cvt.rn.f32.s32 %f5, %r26;
    add.u32 %r27, %r21, %r22;
    add.u32 %r28, %r27, 16;
    setp.lt.u32 %p5, %r27, %r2;
    mov.f32 %f6, 0.0;
    @%p5 mul.wide.u32 %rd16, %r27, 4;
    @%p5 add.u64 %rd16, %rd2, %rd16;
    @%p5 ld.global.f32 %f6, [%rd16];
    fma.rn.f32 %f3, %f4, %f6, %f3;
    setp.lt.u32 %p5, %r28, %r2;
    mov.f32 %f7, 0.0;
    @%p5 mul.wide.u32 %rd17, %r28, 4;
    @%p5 add.u64 %rd17, %rd2, %rd17;
    @%p5 ld.global.f32 %f7, [%rd17];
    fma.rn.f32 %f3, %f5, %f7, %f3;
    add.u32 %r22, %r22, 1;
    bra Q4_TI;
Q4_TI_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r10, %r10, 32;
    bra Q4_TAIL_LOOP;

Q4_REDUCE:
    shfl.sync.down.b32 %f8, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;

    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd17, %r7, 4;
    @%p5 add.u64 %rd17, %rd3, %rd17;
    @%p5 st.global.f32 [%rd17], %f1;

Q4_DONE:
    ret;
}

// ============================================================================
// 3B. Scaled GGUF Q4_0 GEMV: y[row] = scale * dot(W_q4_0[row], x)
// ============================================================================
.visible .entry gravel_q4_0_gemv_scaled(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .shared .align 4 .u32 smem_q4s[152];
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f9, [p_scale];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra Q4S_DONE;

    add.u32 %r8, %r2, 31;
    shr.u32 %r8, %r8, 5;
    mul.lo.u32 %r9, %r8, 18;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r10, 0;

    cvt.u32.u64 %r11, %rd5;
    and.b32 %r11, %r11, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra Q4S_TAIL;
    setp.ge.u32 %p1, %r5, 4;
    @%p1 bra Q4S_TAIL;

    mov.u64 %rd6, smem_q4s;
    mul.lo.u32 %r12, %r5, 152;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;

    shl.b32 %r13, %r6, 2;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;

    shr.u32 %r14, %r6, 2;
    and.b32 %r15, %r6, 3;
    mul.lo.u32 %r16, %r14, 18;
    cvt.u64.u32 %rd7, %r16;
    add.u64 %rd9, %rd6, %rd7;

    shl.b32 %r17, %r15, 2;
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 2;
    and.b32 %r18, %r17, 0xFFFFFFFC;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd10, %rd6, %rd7;
    and.b32 %r19, %r17, 3;
    shl.b32 %r19, %r19, 3;
    setp.lt.u32 %p2, %r6, 4;

    mov.u64 %rd11, %rd5;
    shl.b32 %r20, %r14, 5;
    shl.b32 %r21, %r15, 2;
    add.u32 %r20, %r20, %r21;
    shl.b32 %r20, %r20, 2;
    cvt.u64.u32 %rd12, %r20;
    add.u64 %rd12, %rd2, %rd12;
    add.u64 %rd13, %rd12, 64;

Q4S_FAST_LOOP:
    add.u32 %r21, %r10, 8;
    setp.gt.u32 %p3, %r21, %r8;
    @%p3 bra Q4S_TAIL;
    shl.b32 %r22, %r21, 5;
    setp.gt.u32 %p3, %r22, %r2;
    @%p3 bra Q4S_TAIL;

    cvt.u64.u32 %rd14, %r13;
    add.u64 %rd14, %rd11, %rd14;
    ld.global.u32 %r23, [%rd14];
    st.shared.u32 [%rd8], %r23;
    @%p2 ld.global.u32 %r24, [%rd14 + 128];
    @%p2 st.shared.u32 [%rd8 + 128], %r24;
    bar.warp.sync 0xffffffff;

    ld.shared.b16 %h0, [%rd9];
    cvt.f32.f16 %f2, %h0;
    ld.shared.u32 %r23, [%rd10];
    ld.shared.u32 %r24, [%rd10 + 4];
    shf.r.clamp.b32 %r25, %r23, %r24, %r19;

    call (%f1), dev_q4_dot8, (%r25, %rd12, %rd13, %f2, %f1);

    add.u32 %r10, %r10, 8;
    add.u64 %rd11, %rd11, 144;
    add.u64 %rd12, %rd12, 1024;
    add.u64 %rd13, %rd13, 1024;
    bra Q4S_FAST_LOOP;

Q4S_TAIL:
    add.u32 %r10, %r10, %r6;
Q4S_TAIL_LOOP:
    setp.ge.u32 %p4, %r10, %r8;
    @%p4 bra Q4S_REDUCE;

    mul.wide.u32 %rd14, %r10, 18;
    add.u64 %rd14, %rd5, %rd14;
    ld.global.b16 %h0, [%rd14];
    cvt.f32.f16 %f2, %h0;
    shl.b32 %r21, %r10, 5;
    mov.f32 %f3, 0.0;
    mov.u32 %r22, 0;
Q4S_TI:
    setp.ge.u32 %p5, %r22, 16;
    @%p5 bra Q4S_TI_DONE;
    add.u32 %r23, %r22, 2;
    cvt.u64.u32 %rd15, %r23;
    add.u64 %rd15, %rd14, %rd15;
    ld.global.u8 %r24, [%rd15];
    and.b32 %r25, %r24, 0x0F;
    sub.s32 %r25, %r25, 8;
    cvt.rn.f32.s32 %f4, %r25;
    shr.u32 %r26, %r24, 4;
    sub.s32 %r26, %r26, 8;
    cvt.rn.f32.s32 %f5, %r26;
    add.u32 %r27, %r21, %r22;
    add.u32 %r28, %r27, 16;
    setp.lt.u32 %p5, %r27, %r2;
    mov.f32 %f6, 0.0;
    @%p5 mul.wide.u32 %rd16, %r27, 4;
    @%p5 add.u64 %rd16, %rd2, %rd16;
    @%p5 ld.global.f32 %f6, [%rd16];
    fma.rn.f32 %f3, %f4, %f6, %f3;
    setp.lt.u32 %p5, %r28, %r2;
    mov.f32 %f7, 0.0;
    @%p5 mul.wide.u32 %rd17, %r28, 4;
    @%p5 add.u64 %rd17, %rd2, %rd17;
    @%p5 ld.global.f32 %f7, [%rd17];
    fma.rn.f32 %f3, %f5, %f7, %f3;
    add.u32 %r22, %r22, 1;
    bra Q4S_TI;
Q4S_TI_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r10, %r10, 32;
    bra Q4S_TAIL_LOOP;

Q4S_REDUCE:
    shfl.sync.down.b32 %f8, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;
    shfl.sync.down.b32 %f8, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f8;

    mul.f32 %f1, %f1, %f9;
    setp.eq.u32 %p5, %r6, 0;
    @%p5 mul.wide.u32 %rd17, %r7, 4;
    @%p5 add.u64 %rd17, %rd3, %rd17;
    @%p5 st.global.f32 [%rd17], %f1;

Q4S_DONE:
    ret;
}

// ============================================================================
// 4A. Vectorized float4 FP32 GEMV (1..4 warps/CTA, 1 warp per row)
// ============================================================================
.visible .entry gravel_f32_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra F32_DONE;

    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;             // row_ptr

    mov.f32 %f1, 0.0;
    mov.u32 %r8, 0;

    // Fast v4.f32 path when row_ptr is 16-byte aligned
    cvt.u32.u64 %r9, %rd5;
    and.b32 %r9, %r9, 15;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra F32_TAIL;

    shl.b32 %r10, %r6, 4;                 // lane * 16 bytes
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd5, %rd6;             // w_v4_ptr
    add.u64 %rd8, %rd2, %rd6;             // x_v4_ptr

F32_FAST:
    add.u32 %r11, %r8, 128;
    setp.gt.u32 %p2, %r11, %r2;
    @%p2 bra F32_TAIL;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd7];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd8];
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;
    fma.rn.f32 %f1, %f4, %f8, %f1;
    fma.rn.f32 %f1, %f5, %f9, %f1;

    add.u32 %r8, %r8, 128;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 512;
    bra F32_FAST;

F32_TAIL:
    add.u32 %r8, %r8, %r6;
F32_LOOP:
    setp.ge.u32 %p3, %r8, %r2;
    @%p3 bra F32_REDUCE;

    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd10, %rd5, %rd9;
    add.u64 %rd11, %rd2, %rd9;
    ld.global.f32 %f2, [%rd10];
    ld.global.f32 %f3, [%rd11];
    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r8, %r8, 32;
    bra F32_LOOP;

F32_REDUCE:
    shfl.sync.down.b32 %f10, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;

    setp.eq.u32 %p4, %r6, 0;
    @%p4 mul.wide.u32 %rd9, %r7, 4;
    @%p4 add.u64 %rd9, %rd3, %rd9;
    @%p4 st.global.f32 [%rd9], %f1;

F32_DONE:
    ret;
}

// ============================================================================
// 4B. Scaled FP32 GEMV: y[row] = scale * dot(W_f32[row], x)
// ============================================================================
.visible .entry gravel_f32_gemv_scaled(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f11, [p_scale];

    mov.u32 %r3, %ntid.x;
    shr.u32 %r3, %r3, 5;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r7, %r7, %r3, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra F32S_DONE;

    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r8, 0;

    cvt.u32.u64 %r9, %rd5;
    and.b32 %r9, %r9, 15;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra F32S_TAIL;

    shl.b32 %r10, %r6, 4;
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd5, %rd6;
    add.u64 %rd8, %rd2, %rd6;

F32S_FAST:
    add.u32 %r11, %r8, 128;
    setp.gt.u32 %p2, %r11, %r2;
    @%p2 bra F32S_TAIL;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd7];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd8];
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;
    fma.rn.f32 %f1, %f4, %f8, %f1;
    fma.rn.f32 %f1, %f5, %f9, %f1;

    add.u32 %r8, %r8, 128;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 512;
    bra F32S_FAST;

F32S_TAIL:
    add.u32 %r8, %r8, %r6;
F32S_LOOP:
    setp.ge.u32 %p3, %r8, %r2;
    @%p3 bra F32S_REDUCE;

    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd10, %rd5, %rd9;
    add.u64 %rd11, %rd2, %rd9;
    ld.global.f32 %f2, [%rd10];
    ld.global.f32 %f3, [%rd11];
    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r8, %r8, 32;
    bra F32S_LOOP;

F32S_REDUCE:
    shfl.sync.down.b32 %f10, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;
    shfl.sync.down.b32 %f10, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f10;

    mul.f32 %f1, %f1, %f11;
    setp.eq.u32 %p4, %r6, 0;
    @%p4 mul.wide.u32 %rd9, %r7, 4;
    @%p4 add.u64 %rd9, %rd3, %rd9;
    @%p4 st.global.f32 [%rd9], %f1;

F32S_DONE:
    ret;
}

// ============================================================================
// 5. RMSNorm (single-block warp-reduced; supports Gemma 4 weight_offset)
//    Grid: (1, 1, 1), Block: (32, 1, 1)
// ============================================================================
.visible .entry gravel_rmsnorm(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_eps,
    .param .f32 p_offset
) {
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f1, [p_eps];
    ld.param.f32 %f2, [p_offset];

    mov.u32 %r2, %tid.x;
    mov.f32 %f3, 0.0;
    mov.u32 %r3, %r2;

RMS_SUM:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra RMS_REDUCE;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f4, [%rd5];
    fma.rn.f32 %f3, %f4, %f4, %f3;
    add.u32 %r3, %r3, 32;
    bra RMS_SUM;

RMS_REDUCE:
    shfl.sync.bfly.b32 %f5, %f3, 16, 31, 0xffffffff;
    add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 8, 31, 0xffffffff;
    add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 4, 31, 0xffffffff;
    add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 2, 31, 0xffffffff;
    add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 1, 31, 0xffffffff;
    add.f32 %f3, %f3, %f5;

    cvt.rn.f32.u32 %f6, %r1;
    div.approx.f32 %f3, %f3, %f6;
    add.f32 %f3, %f3, %f1;
    rsqrt.approx.f32 %f7, %f3;  // inv_rms

    mov.u32 %r3, %r2;
RMS_APPLY:
    setp.ge.u32 %p2, %r3, %r1;
    @%p2 bra RMS_DONE;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f8, [%rd5];
    ld.global.f32 %f9, [%rd6];
    add.f32 %f9, %f9, %f2;
    mul.f32 %f10, %f8, %f7;
    mul.f32 %f10, %f10, %f9;
    st.global.f32 [%rd7], %f10;
    add.u32 %r3, %r3, 32;
    bra RMS_APPLY;

RMS_DONE:
    ret;
}

// ============================================================================
// 6A. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// ============================================================================
.visible .entry gravel_swiglu(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SWI_DONE;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    neg.f32 %f3, %f1;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, 1.0;
    rcp.approx.f32 %f5, %f4;
    mul.f32 %f6, %f1, %f5;
    mul.f32 %f7, %f6, %f2;
    st.global.f32 [%rd7], %f7;

SWI_DONE:
    ret;
}

// ============================================================================
// 6B. Fused GeGLU: out[i] = gelu_tanh(gate[i]) * up[i]
//     gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// ============================================================================
.visible .entry gravel_geglu(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra GEGLU_DONE;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.f32 %f1, [%rd5];         // x = gate[i]
    ld.global.f32 %f2, [%rd6];         // up[i]
    mul.f32 %f3, %f1, %f1;             // x^2
    mul.f32 %f3, %f3, %f1;             // x^3
    fma.rn.f32 %f4, %f3, 0f3D372713, %f1; // x + 0.044715 * x^3
    mul.f32 %f4, %f4, 0f3F4C422A;      // * sqrt(2/pi)
    tanh.approx.f32 %f5, %f4;          // tanh(...)
    add.f32 %f5, %f5, 1.0;
    mul.f32 %f6, %f1, 0f3F000000;      // 0.5 * x
    mul.f32 %f6, %f6, %f5;             // gelu_tanh(x)
    mul.f32 %f7, %f6, %f2;             // gelu_tanh(x) * up[i]
    st.global.f32 [%rd7], %f7;

GEGLU_DONE:
    ret;
}

// ============================================================================
// 7. Weighted AXPY for MoE expert accumulation: dst[i] += alpha * src[i]
// ============================================================================
.visible .entry gravel_axpy(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_alpha,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.f32 %f1, [p_alpha];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra AXPY_DONE;

    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f4, %f1, %f3, %f2;
    st.global.f32 [%rd4], %f4;

AXPY_DONE:
    ret;
}

// ============================================================================
// 8. Zero FP32 buffer on GPU: dst[i] = 0.0
// ============================================================================
.visible .entry gravel_zero_f32(
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<7>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ZERO_DONE;

    mov.u32 %r6, 0;
    mul.wide.u32 %rd2, %r5, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r6;

ZERO_DONE:
    ret;
}

// ============================================================================
// 9. Elementwise residual add on GPU: dst[i] += src[i]
// ============================================================================
.visible .entry gravel_add_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ADD_DONE;

    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd4], %f3;

ADD_DONE:
    ret;
}

// ============================================================================
// 10. Vectorized float4 GDDR7 Bandwidth Probe (dst[i] = src[i])
// ============================================================================
.visible .entry gravel_bw_copy(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_vec4_count
) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r1, [p_vec4_count];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra BW_DONE;

    mul.wide.u32 %rd3, %r5, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

BW_DONE:
    ret;
}
"#;
