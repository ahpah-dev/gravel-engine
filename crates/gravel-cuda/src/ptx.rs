//! Hand-crafted PTX kernels JIT-compiled by the NVIDIA Driver directly to native
//! Blackwell (`sm_120`) SASS at runtime — zero build-time `nvcc` required.

/// Embedded Gravel PTX module containing Blackwell-optimized MoE inference kernels:
/// - `gravel_nvfp4_gemv` : Native NVFP4 (E2M1 + block-16 FP8 E4M3 micro-scale) GEMV
/// - `gravel_q8_0_gemv`  : GGUF Q8_0 warp-cooperative GEMV
/// - `gravel_q4_0_gemv`  : GGUF Q4_0 warp-cooperative GEMV
/// - `gravel_f32_gemv`   : FP32 GEMV (routers / small projections)
/// - `gravel_rmsnorm`    : RMSNorm with configurable weight offset (0.0 standard, 1.0 Gemma 4)
/// - `gravel_swiglu`     : Fused SiLU-gated SwiGLU activation
/// - `gravel_geglu`      : Fused tanh-GELU GeGLU activation (Gemma 4)
/// - `gravel_axpy`       : MoE expert weighted residual accumulation (`dst += alpha * src`)
/// - `gravel_bw_copy`    : GDDR7 memory bandwidth probe kernel
pub const GRAVEL_KERNELS_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

.const .align 4 .f32 c_e2m1_lut[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

// ============================================================================
// 1. Native NVFP4 (E2M1 + block-16 FP8 E4M3FN micro-scale) GEMV
//    Grid: (rows, 1, 1), Block: (32, 1, 1) - 1 warp per output row
//    Layout per 16-elem block (9 bytes): [u8 scale_e4m3, u8 nibbles[8]]
// ============================================================================
.visible .entry gravel_nvfp4_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ctaid.x;      // row index
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra NVFP4_DONE;

    mov.u32 %r4, %tid.x;        // lane 0..31
    // blocks_per_row = (cols + 15) / 16
    add.u32 %r5, %r2, 15;
    shr.u32 %r5, %r5, 4;

    // row_stride = blocks_per_row * 9
    mul.lo.u32 %r6, %r5, 9;
    mul.wide.u32 %rd4, %r3, %r6;
    add.u64 %rd5, %rd1, %rd4;   // row_ptr

    mov.f32 %f1, 0.0;           // warp-lane accumulator
    mov.u32 %r7, %r4;           // b = lane

NVFP4_BLK_LOOP:
    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra NVFP4_REDUCE;

    // blk_ptr = row_ptr + b * 9
    mul.wide.u32 %rd6, %r7, 9;
    add.u64 %rd7, %rd5, %rd6;

    // Decode FP8 E4M3FN micro-scale at blk_ptr[0]
    ld.global.u8 %r8, [%rd7];
    and.b32 %r9, %r8, 0x80;
    shl.b32 %r9, %r9, 24;       // sign bit
    shr.u32 %r10, %r8, 3;
    and.b32 %r10, %r10, 0x0F;   // exp
    and.b32 %r11, %r8, 0x07;    // mant

    setp.eq.u32 %p3, %r10, 0;
    // Normal path: f32_bits = sign | ((exp + 120) << 23) | (mant << 20)
    add.u32 %r12, %r10, 120;
    shl.b32 %r12, %r12, 23;
    shl.b32 %r13, %r11, 20;
    or.b32 %r12, %r12, %r13;
    or.b32 %r12, %r12, %r9;
    mov.b32 %f2, %r12;          // normal_scale

    // Subnormal path: mant * (1/512) with sign
    cvt.rn.f32.u32 %f3, %r11;
    mul.f32 %f3, %f3, 0f3B000000; // 1.0 / 512.0 = 0.001953125
    setp.ne.u32 %p4, %r9, 0;
    neg.f32 %f4, %f3;
    selp.f32 %f3, %f4, %f3, %p4;

    selp.f32 %f2, %f3, %f2, %p3; // final scale

    // Inner loop over 8 packed bytes (16 E2M1 weights)
    shl.b32 %r14, %r7, 4;       // base_col = b * 16
    mov.f32 %f5, 0.0;           // block dot accumulator
    mov.u32 %r15, 0;            // i = 0..7

NVFP4_INNER:
    setp.ge.u32 %p5, %r15, 8;
    @%p5 bra NVFP4_INNER_DONE;

    add.u32 %r16, %r15, 1;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r17, [%rd8];

    and.b32 %r18, %r17, 0x0F;   // lo nibble
    shr.u32 %r19, %r17, 4;      // hi nibble

    // LUT lookup in constant memory
    mov.u64 %rd14, c_e2m1_lut;
    shl.b32 %r20, %r18, 2;
    cvt.u64.u32 %rd9, %r20;
    add.u64 %rd9, %rd14, %rd9;
    ld.const.f32 %f6, [%rd9];

    shl.b32 %r21, %r19, 2;
    cvt.u64.u32 %rd10, %r21;
    add.u64 %rd10, %rd14, %rd10;
    ld.const.f32 %f7, [%rd10];

    shl.b32 %r22, %r15, 1;
    add.u32 %r22, %r14, %r22;   // col0 = base_col + 2*i
    add.u32 %r23, %r22, 1;      // col1 = col0 + 1

    setp.lt.u32 %p5, %r22, %r2;
    @%p5 mul.wide.u32 %rd11, %r22, 4;
    @%p5 add.u64 %rd11, %rd2, %rd11;
    mov.f32 %f8, 0.0;
    @%p5 ld.global.f32 %f8, [%rd11];
    fma.rn.f32 %f5, %f6, %f8, %f5;

    setp.lt.u32 %p5, %r23, %r2;
    @%p5 mul.wide.u32 %rd12, %r23, 4;
    @%p5 add.u64 %rd12, %rd2, %rd12;
    mov.f32 %f9, 0.0;
    @%p5 ld.global.f32 %f9, [%rd12];
    fma.rn.f32 %f5, %f7, %f9, %f5;

    add.u32 %r15, %r15, 1;
    bra NVFP4_INNER;

NVFP4_INNER_DONE:
    fma.rn.f32 %f1, %f5, %f2, %f1;
    add.u32 %r7, %r7, 32;
    bra NVFP4_BLK_LOOP;

NVFP4_REDUCE:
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

    setp.eq.u32 %p5, %r4, 0;
    @%p5 mul.wide.u32 %rd13, %r3, 4;
    @%p5 add.u64 %rd13, %rd3, %rd13;
    @%p5 st.global.f32 [%rd13], %f1;

NVFP4_DONE:
    ret;
}

// ============================================================================
// 2. GGUF Q8_0 GEMV (32-elem blocks: 2B f16 scale + 32B i8 = 34 bytes/block)
// ============================================================================
.visible .entry gravel_q8_0_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra Q8_DONE;

    mov.u32 %r4, %tid.x;
    add.u32 %r5, %r2, 31;
    shr.u32 %r5, %r5, 5;        // blocks_per_row
    mul.lo.u32 %r6, %r5, 34;    // row_stride
    mul.wide.u32 %rd4, %r3, %r6;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r7, %r4;

Q8_BLK_LOOP:
    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra Q8_REDUCE;

    mul.wide.u32 %rd6, %r7, 34;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;       // scale d

    shl.b32 %r8, %r7, 5;        // base_col = b * 32
    mov.f32 %f3, 0.0;
    mov.u32 %r9, 0;

Q8_INNER:
    setp.ge.u32 %p3, %r9, 32;
    @%p3 bra Q8_INNER_DONE;

    add.u32 %r10, %r8, %r9;
    setp.ge.u32 %p4, %r10, %r2;
    @%p4 bra Q8_INNER_DONE;

    add.u32 %r11, %r9, 2;
    cvt.u64.u32 %rd8, %r11;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.s8 %r12, [%rd8];
    cvt.rn.f32.s32 %f4, %r12;

    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f5, [%rd9];
    fma.rn.f32 %f3, %f4, %f5, %f3;

    add.u32 %r9, %r9, 1;
    bra Q8_INNER;

Q8_INNER_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r7, %r7, 32;
    bra Q8_BLK_LOOP;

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

    setp.eq.u32 %p4, %r4, 0;
    @%p4 mul.wide.u32 %rd10, %r3, 4;
    @%p4 add.u64 %rd10, %rd3, %rd10;
    @%p4 st.global.f32 [%rd10], %f1;

Q8_DONE:
    ret;
}

// ============================================================================
// 3. GGUF Q4_0 GEMV (32-elem blocks: 2B f16 scale + 16B nibbles = 18 bytes)
// ============================================================================
.visible .entry gravel_q4_0_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra Q4_DONE;

    mov.u32 %r4, %tid.x;
    add.u32 %r5, %r2, 31;
    shr.u32 %r5, %r5, 5;
    mul.lo.u32 %r6, %r5, 18;
    mul.wide.u32 %rd4, %r3, %r6;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r7, %r4;

Q4_BLK_LOOP:
    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra Q4_REDUCE;

    mul.wide.u32 %rd6, %r7, 18;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;

    shl.b32 %r8, %r7, 5;        // base_col = b * 32
    mov.f32 %f3, 0.0;
    mov.u32 %r9, 0;             // j = 0..15

Q4_INNER:
    setp.ge.u32 %p3, %r9, 16;
    @%p3 bra Q4_INNER_DONE;

    add.u32 %r10, %r9, 2;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r11, [%rd8];

    and.b32 %r12, %r11, 0x0F;
    sub.s32 %r12, %r12, 8;
    cvt.rn.f32.s32 %f4, %r12;

    shr.u32 %r13, %r11, 4;
    sub.s32 %r13, %r13, 8;
    cvt.rn.f32.s32 %f5, %r13;

    add.u32 %r14, %r8, %r9;     // col0 = base + j
    add.u32 %r15, %r14, 16;     // col1 = base + j + 16

    setp.lt.u32 %p4, %r14, %r2;
    mov.f32 %f6, 0.0;
    @%p4 mul.wide.u32 %rd9, %r14, 4;
    @%p4 add.u64 %rd9, %rd2, %rd9;
    @%p4 ld.global.f32 %f6, [%rd9];
    fma.rn.f32 %f3, %f4, %f6, %f3;

    setp.lt.u32 %p4, %r15, %r2;
    mov.f32 %f7, 0.0;
    @%p4 mul.wide.u32 %rd10, %r15, 4;
    @%p4 add.u64 %rd10, %rd2, %rd10;
    @%p4 ld.global.f32 %f7, [%rd10];
    fma.rn.f32 %f3, %f5, %f7, %f3;

    add.u32 %r9, %r9, 1;
    bra Q4_INNER;

Q4_INNER_DONE:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r7, %r7, 32;
    bra Q4_BLK_LOOP;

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

    setp.eq.u32 %p4, %r4, 0;
    @%p4 mul.wide.u32 %rd11, %r3, 4;
    @%p4 add.u64 %rd11, %rd3, %rd11;
    @%p4 st.global.f32 [%rd11], %f1;

Q4_DONE:
    ret;
}

// ============================================================================
// 4. FP32 GEMV (1 warp per output row)
// ============================================================================
.visible .entry gravel_f32_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra F32_DONE;

    mov.u32 %r4, %tid.x;
    mul.wide.u32 %rd4, %r3, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;

    mov.f32 %f1, 0.0;
    mov.u32 %r5, %r4;

F32_LOOP:
    setp.ge.u32 %p2, %r5, %r2;
    @%p2 bra F32_REDUCE;

    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r5, %r5, 32;
    bra F32_LOOP;

F32_REDUCE:
    shfl.sync.down.b32 %f4, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;
    shfl.sync.down.b32 %f4, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f4;

    setp.eq.u32 %p3, %r4, 0;
    @%p3 mul.wide.u32 %rd9, %r3, 4;
    @%p3 add.u64 %rd9, %rd3, %rd9;
    @%p3 st.global.f32 [%rd9], %f1;

F32_DONE:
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
// 6. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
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
    // exp(-x) = 2^(-x * log2(e)), log2(e) = 1.4426950408889634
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
// 8. Vectorized float4 GDDR7 Bandwidth Probe (dst[i] = src[i])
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
