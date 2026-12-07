//! Hand-crafted Blackwell (`sm_120`) PTX GEMV kernels for all 11 GGML 256-element K-quant & IQ-quant
//! formats used by Flint 1.1 (`Q2_K_XL`), Inkling 2 Mini, Qwen4-35B-A3B, and Gemma 4 26B A4B.
//!
//! Architecture:
//! - 4 warps per CTA (`blockDim.x = 128`, 4 output rows per CTA) for peak RTX 5070 SM occupancy.
//! - Each warp processes 1 output row; all 32 lanes map 1-to-1 onto a 256-element GGML superblock
//!   (`32 lanes × 8 elements/lane = 256 elements`), issuing coalesced `ld.global.v4.f32` vector loads
//!   on `x` with zero shared-memory barriers and zero CPU transcoding.
//! - All 8 GGML lattice/sign lookup tables (`~30 KiB` total) live permanently in RTX 5070 L2 cache.

pub const GRAVEL_GGML_KERNELS_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. IQ1_S GEMV (256 elems / 50 bytes)
//    [d:f16 (0..2), qs:u8[32] (2..34), qh:u16[8] (34..50)]
// ============================================================================
.visible .entry gravel_iq1_s_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;          // warp = 0..3
    and.b32 %r5, %r3, 31;         // lane = 0..31
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;        // row = cta*4 + warp
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ1S_DONE;

    shr.u32 %r7, %r2, 8;          // nb = cols / 256
    mul.lo.u32 %r8, %r7, 50;      // row_stride
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;     // row_ptr

    shr.u32 %r9, %r5, 2;          // ib = lane >> 2 (0..7)
    and.b32 %r10, %r5, 3;         // l  = lane & 3  (0..3)
    mul.lo.u32 %r11, %r10, 3;     // shift_qh = 3 * l
    shl.b32 %r12, %r9, 1;
    add.u32 %r12, %r12, 34;       // qh_off = 34 + ib*2
    add.u32 %r13, %r5, 2;         // qs_off = 2 + lane

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;              // b = 0..nb

IQ1S_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ1S_REDUCE;

    mul.wide.u32 %rd6, %r14, 50;
    add.u64 %rd7, %rd5, %rd6;     // blk_ptr

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;         // d

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u16 %r15, [%rd8];   // qh

    shr.u32 %r16, %r15, 12;
    and.b32 %r16, %r16, 7;
    shl.b32 %r16, %r16, 1;
    add.u32 %r16, %r16, 1;
    cvt.rn.f32.u32 %f3, %r16;
    mul.f32 %f2, %f2, %f3;        // dl = d * (2*((qh>>12)&7) + 1)

    and.b32 %r17, %r15, 0x8000;
    setp.ne.u32 %p3, %r17, 0;
    selp.f32 %f4, -0.125, 0.125, %p3; // delta

    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r18, [%rd9];    // qs[lane]

    shr.u32 %r19, %r15, %r11;
    and.b32 %r19, %r19, 7;
    shl.b32 %r19, %r19, 8;
    or.b32 %r18, %r18, %r19;      // idx

    mul.wide.u32 %rd10, %r18, 8;
    add.u64 %rd10, %rd15, %rd10;
    ld.global.u64 %rd11, [%rd10];
    mov.b64 {%r20, %r21}, %rd11;  // lo 4 bytes, hi 4 bytes

    // x_ptr = x + (b*256 + lane*8)*4
    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd12, %r22, 4;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd12];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd12 + 16];

    add.f32 %f13, %f5, %f6;
    add.f32 %f14, %f7, %f8;
    add.f32 %f13, %f13, %f14;
    add.f32 %f14, %f9, %f10;
    add.f32 %f15, %f11, %f12;
    add.f32 %f14, %f14, %f15;
    add.f32 %f13, %f13, %f14;     // sum_x
    mul.f32 %f16, %f13, %f4;      // delta * sum_x

    bfe.s32 %r24, %r20, 0, 8;  cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.s32 %r24, %r20, 8, 8;  cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.s32 %r24, %r20, 16, 8; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.s32 %r24, %r20, 24, 8; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.s32 %r24, %r21, 0, 8;  cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.s32 %r24, %r21, 8, 8;  cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.s32 %r24, %r21, 16, 8; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.s32 %r24, %r21, 24, 8; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ1S_LOOP;

IQ1S_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd13, %r6, 4;
    @%p3 add.u64 %rd13, %rd3, %rd13;
    @%p3 st.global.f32 [%rd13], %f1;

IQ1S_DONE:
    ret;
}

// ============================================================================
// 2. IQ2_XXS GEMV (256 elems / 66 bytes)
//    [d:f16 (0..2), qs: 8 x (aux8[4] + aux32_1[4]) (2..66)]
// ============================================================================
.visible .entry gravel_iq2_xxs_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid,
    .param .u64 p_ksigns
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];
    ld.param.u64 %rd16, [p_ksigns];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ2XXS_DONE;

    shr.u32 %r7, %r2, 8;          // nb
    mul.lo.u32 %r8, %r7, 66;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib32 = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3
    shl.b32 %r11, %r9, 3;
    add.u32 %r12, %r11, %r10;
    add.u32 %r12, %r12, 2;        // aux8_off = 2 + ib32*8 + l
    add.u32 %r13, %r11, 6;        // aux32_1_off = 2 + ib32*8 + 4 (2B aligned!)
    mul.lo.u32 %r28, %r10, 7;     // 7 * l

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ2XXS_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ2XXS_REDUCE;

    mul.wide.u32 %rd6, %r14, 66;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;         // d

    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u16 %r15, [%rd8];
    ld.global.u16 %r16, [%rd8 + 2];
    shl.b32 %r16, %r16, 16;
    or.b32 %r15, %r15, %r16;      // aux32_1

    shr.u32 %r17, %r15, 28;
    cvt.rn.f32.u32 %f3, %r17;
    add.f32 %f3, %f3, 0.5;
    mul.f32 %f3, %f3, 0.25;
    mul.f32 %f2, %f2, %f3;        // db

    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r18, [%rd9];    // aux8[l]
    mul.wide.u32 %rd10, %r18, 8;
    add.u64 %rd10, %rd15, %rd10;
    ld.global.u64 %rd11, [%rd10];
    mov.b64 {%r20, %r21}, %rd11;

    shr.u32 %r19, %r15, %r28;
    and.b32 %r19, %r19, 127;
    cvt.u64.u32 %rd12, %r19;
    add.u64 %rd12, %rd16, %rd12;
    ld.global.u8 %r25, [%rd12];   // signs byte

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 1;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 2;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 4;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 8;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 16;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 32;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 64;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 128; setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ2XXS_LOOP;

IQ2XXS_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ2XXS_DONE:
    ret;
}

// ============================================================================
// 3. IQ2_XS GEMV (256 elems / 74 bytes)
//    [d:f16 (0..2), qs:u16[32] (2..66), scales:u8[8] (66..74)]
// ============================================================================
.visible .entry gravel_iq2_xs_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid,
    .param .u64 p_ksigns
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];
    ld.param.u64 %rd16, [p_ksigns];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ2XS_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 74;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib32 = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3
    shr.u32 %r11, %r10, 1;        // hi_nib = l / 2 (0 or 1)
    shl.b32 %r11, %r11, 2;        // sc_shift = 0 or 4
    add.u32 %r12, %r9, 66;        // sc_off = 66 + ib32
    shl.b32 %r13, %r5, 1;
    add.u32 %r13, %r13, 2;        // q_off = 2 + lane*2

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ2XS_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ2XS_REDUCE;

    mul.wide.u32 %rd6, %r14, 74;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;         // d

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r11;
    and.b32 %r15, %r15, 15;
    cvt.rn.f32.u32 %f3, %r15;
    add.f32 %f3, %f3, 0.5;
    mul.f32 %f3, %f3, 0.25;
    mul.f32 %f2, %f2, %f3;        // dl

    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u16 %r16, [%rd9];   // q16

    and.b32 %r17, %r16, 511;
    mul.wide.u32 %rd10, %r17, 8;
    add.u64 %rd10, %rd15, %rd10;
    ld.global.u64 %rd11, [%rd10];
    mov.b64 {%r20, %r21}, %rd11;

    shr.u32 %r18, %r16, 9;
    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd12, %rd16, %rd12;
    ld.global.u8 %r25, [%rd12];   // signs

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 1;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 2;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 4;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 8;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 16;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 32;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 64;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 128; setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ2XS_LOOP;

IQ2XS_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ2XS_DONE:
    ret;
}

// ============================================================================
// 4. IQ2_S GEMV (256 elems / 82 bytes)
//    [d:f16 (0..2), qs:u8[32] (2..34), signs:u8[32] (34..66), qh:u8[8] (66..74), scales:u8[8] (74..82)]
// ============================================================================
.visible .entry gravel_iq2_s_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ2S_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 82;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib32 = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3
    shr.u32 %r11, %r10, 1;
    shl.b32 %r11, %r11, 2;        // sc_shift = 0 or 4
    shl.b32 %r28, %r10, 1;
    sub.u32 %r28, 8, %r28;        // qh_shift = 8 - 2*l
    add.u32 %r12, %r9, 74;        // sc_off = 74 + ib32
    add.u32 %r29, %r9, 66;        // qh_off = 66 + ib32
    add.u32 %r13, %r5, 2;         // qs_off = 2 + lane
    add.u32 %r30, %r5, 34;        // sg_off = 34 + lane

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ2S_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ2S_REDUCE;

    mul.wide.u32 %rd6, %r14, 82;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r11;
    and.b32 %r15, %r15, 15;
    cvt.rn.f32.u32 %f3, %r15;
    add.f32 %f3, %f3, 0.5;
    mul.f32 %f3, %f3, 0.25;
    mul.f32 %f2, %f2, %f3;        // dl

    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r16, [%rd9];    // qs[lane]

    cvt.u64.u32 %rd10, %r29;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.u8 %r17, [%rd10];   // qh[ib32]
    shl.b32 %r17, %r17, %r28;
    and.b32 %r17, %r17, 0x300;
    or.b32 %r16, %r16, %r17;      // idx

    mul.wide.u32 %rd11, %r16, 8;
    add.u64 %rd11, %rd15, %rd11;
    ld.global.u64 %rd12, [%rd11];
    mov.b64 {%r20, %r21}, %rd12;

    cvt.u64.u32 %rd14, %r30;
    add.u64 %rd14, %rd7, %rd14;
    ld.global.u8 %r25, [%rd14];   // signs[lane]

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 1;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 2;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 4;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 8;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 16;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 32;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 64;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 128; setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ2S_LOOP;

IQ2S_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ2S_DONE:
    ret;
}

// ============================================================================
// 5. IQ3_XXS GEMV (256 elems / 98 bytes)
//    [d:f16 (0..2), qs:u8[64] (2..66), sc_signs:u32[8] (66..98)]
// ============================================================================
.visible .entry gravel_iq3_xxs_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid,
    .param .u64 p_ksigns
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];
    ld.param.u64 %rd16, [p_ksigns];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ3XXS_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 98;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib32 = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3
    shl.b32 %r12, %r9, 2;
    add.u32 %r12, %r12, 66;       // sc_off = 66 + ib32*4 (2B aligned)
    shl.b32 %r13, %r5, 1;
    add.u32 %r13, %r13, 2;        // qs_off = 2 + lane*2
    mul.lo.u32 %r28, %r10, 7;     // 7 * l

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ3XXS_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ3XXS_REDUCE;

    mul.wide.u32 %rd6, %r14, 98;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u16 %r15, [%rd8];
    ld.global.u16 %r16, [%rd8 + 2];
    shl.b32 %r16, %r16, 16;
    or.b32 %r15, %r15, %r16;      // aux32

    shr.u32 %r17, %r15, 28;
    cvt.rn.f32.u32 %f3, %r17;
    add.f32 %f3, %f3, 0.5;
    mul.f32 %f3, %f3, 0.5;
    mul.f32 %f2, %f2, %f3;        // db = d * (0.5 + (aux32>>28)) * 0.5

    shr.u32 %r19, %r15, %r28;
    and.b32 %r19, %r19, 127;
    cvt.u64.u32 %rd12, %r19;
    add.u64 %rd12, %rd16, %rd12;
    ld.global.u8 %r25, [%rd12];   // signs

    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r18, [%rd9];
    ld.global.u8 %r27, [%rd9 + 1];

    mul.wide.u32 %rd10, %r18, 4;
    add.u64 %rd10, %rd15, %rd10;
    ld.global.u32 %r20, [%rd10];  // g1 (4 bytes)

    mul.wide.u32 %rd11, %r27, 4;
    add.u64 %rd11, %rd15, %rd11;
    ld.global.u32 %r21, [%rd11];  // g2 (4 bytes)

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 1;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 2;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 4;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 8;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 16;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 32;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 64;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 128; setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ3XXS_LOOP;

IQ3XXS_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ3XXS_DONE:
    ret;
}

// ============================================================================
// 6. IQ3_S GEMV (256 elems / 110 bytes)
//    [d:f16 (0..2), qs:u8[64] (2..66), qh:u8[8] (66..74), signs:u8[32] (74..106), scales:u8[4] (106..110)]
// ============================================================================
.visible .entry gravel_iq3_s_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_grid
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_grid];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ3S_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 110;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib32 = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3
    shr.u32 %r11, %r9, 1;
    add.u32 %r12, %r11, 106;      // sc_off = 106 + ib32/2
    and.b32 %r11, %r9, 1;
    shl.b32 %r11, %r11, 2;        // sc_shift = (ib32 & 1) * 4
    add.u32 %r28, %r9, 66;        // qh_off = 66 + ib32
    shl.b32 %r29, %r10, 1;
    sub.u32 %r30, 8, %r29;        // 8 - 2*l
    sub.u32 %r31, 7, %r29;        // 7 - 2*l
    shl.b32 %r13, %r5, 1;
    add.u32 %r13, %r13, 2;        // qs_off = 2 + lane*2
    add.u32 %r32, %r5, 74;        // sg_off = 74 + lane

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ3S_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ3S_REDUCE;

    mul.wide.u32 %rd6, %r14, 110;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r11;
    and.b32 %r15, %r15, 15;
    shl.b32 %r15, %r15, 1;
    add.u32 %r15, %r15, 1;
    cvt.rn.f32.u32 %f3, %r15;
    mul.f32 %f2, %f2, %f3;        // db = d * (1 + 2*sc_nib)

    cvt.u64.u32 %rd9, %r28;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u8 %r16, [%rd9];    // qh[ib32]

    cvt.u64.u32 %rd10, %r13;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.u8 %r17, [%rd10];
    ld.global.u8 %r18, [%rd10 + 1];

    shl.b32 %r19, %r16, %r30; and.b32 %r19, %r19, 256; or.b32 %r17, %r17, %r19;
    shl.b32 %r19, %r16, %r31; and.b32 %r19, %r19, 256; or.b32 %r18, %r18, %r19;

    mul.wide.u32 %rd11, %r17, 4; add.u64 %rd11, %rd15, %rd11; ld.global.u32 %r20, [%rd11];
    mul.wide.u32 %rd12, %r18, 4; add.u64 %rd12, %rd15, %rd12; ld.global.u32 %r21, [%rd12];

    cvt.u64.u32 %rd14, %r32;
    add.u64 %rd14, %rd7, %rd14;
    ld.global.u8 %r25, [%rd14];   // signs[lane]

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 1;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 2;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 4;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 8;   setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 16;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8, 8;  cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 32;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 64;  setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 8; cvt.rn.f32.u32 %f15, %r24; and.b32 %r26, %r25, 128; setp.ne.u32 %p4, %r26, 0; neg.f32 %f14, %f15; selp.f32 %f15, %f14, %f15, %p4; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ3S_LOOP;

IQ3S_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ3S_DONE:
    ret;
}

// ============================================================================
// 7. IQ4_XS GEMV (256 elems / 136 bytes)
//    [d:f16 (0..2), scales_h:u16 (2..4), scales_l:u8[4] (4..8), qs:u8[128] (8..136)]
//    136 is 8-byte aligned -> qs[lane*4] is 4-byte aligned!
// ============================================================================
.visible .entry gravel_iq4_xs_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale,
    .param .u64 p_kvalues
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];
    ld.param.u64 %rd15, [p_kvalues];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra IQ4XS_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 136;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 2;          // ib = 0..7
    and.b32 %r10, %r5, 3;         // l = 0..3 -> j = l*4..l*4+3
    shr.u32 %r11, %r9, 1;
    add.u32 %r12, %r11, 4;        // scales_l off = 4 + ib/2
    and.b32 %r11, %r9, 1;
    shl.b32 %r11, %r11, 2;        // scl_shift = (ib & 1) * 4
    shl.b32 %r28, %r9, 1;         // sch_shift = ib * 2
    shl.b32 %r13, %r5, 2;
    add.u32 %r13, %r13, 8;        // qs_off = 8 + lane*4 (4B aligned!)

    // x sub-offset within block: ib*32 + l*4
    shl.b32 %r29, %r9, 5;
    shl.b32 %r30, %r10, 2;
    add.u32 %r29, %r29, %r30;

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

IQ4XS_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra IQ4XS_REDUCE;

    mul.wide.u32 %rd6, %r14, 136;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f2, %h0;         // d
    ld.global.u16 %r15, [%rd7 + 2]; // scales_h
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r16, [%rd8];    // scales_l[ib/2]

    shr.u32 %r16, %r16, %r11;
    and.b32 %r16, %r16, 15;
    shr.u32 %r15, %r15, %r28;
    and.b32 %r15, %r15, 3;
    shl.b32 %r15, %r15, 4;
    or.b32 %r15, %r15, %r16;
    sub.s32 %r15, %r15, 32;
    cvt.rn.f32.s32 %f3, %r15;
    mul.f32 %f2, %f2, %f3;        // dl = d * (ls - 32)

    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u32 %r20, [%rd9];   // 4 bytes = 8 nibbles

    shl.b32 %r22, %r14, 8;
    add.u32 %r22, %r22, %r29;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];         // j + 0..3 (lo nibbles)
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 64]; // j + 16..19 (hi nibbles)

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0,  4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 4,  4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r20, 8,  4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 12, 4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r20, 16, 4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 20, 4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r20, 24, 4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r20, 28, 4; mul.wide.u32 %rd10, %r24, 4; add.u64 %rd10, %rd15, %rd10; ld.global.f32 %f15, [%rd10]; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra IQ4XS_LOOP;

IQ4XS_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

IQ4XS_DONE:
    ret;
}

// ============================================================================
// 8. Q2_K GEMV (256 elems / 84 bytes)
//    [scales:u8[16] (0..16), qs:u8[64] (16..80), d:f16 (80..82), dmin:f16 (82..84)]
//    84 is 4-byte aligned -> qs[q_off] is 4-byte aligned!
// ============================================================================
.visible .entry gravel_q2_k_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q2K_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 84;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    // chunk = lane>>4, sub = (lane>>2)&3, half = (lane>>1)&1, part = lane&1
    shr.u32 %r9, %r5, 4;          // chunk 0..1
    shr.u32 %r10, %r5, 2;
    and.b32 %r10, %r10, 3;        // sub 0..3
    shl.b32 %r11, %r10, 1;        // shift = sub * 2
    shr.u32 %r12, %r5, 1;         // is = lane >> 1 (0..15)
    and.b32 %r13, %r12, 1;        // half 0..1
    and.b32 %r28, %r5, 1;         // part 0..1
    // q_off = 16 + chunk*32 + half*16 + part*8
    shl.b32 %r29, %r9, 5;
    shl.b32 %r30, %r13, 4;
    shl.b32 %r31, %r28, 3;
    add.u32 %r29, %r29, %r30;
    add.u32 %r29, %r29, %r31;
    add.u32 %r29, %r29, 16;

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

Q2K_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra Q2K_REDUCE;

    mul.wide.u32 %rd6, %r14, 84;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7 + 80]; cvt.f32.f16 %f2, %h0; // d
    ld.global.b16 %h1, [%rd7 + 82]; cvt.f32.f16 %f3, %h1; // dmin

    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u8 %r15, [%rd8];
    and.b32 %r16, %r15, 15; cvt.rn.f32.u32 %f4, %r16; mul.f32 %f2, %f2, %f4; // dl
    shr.u32 %r16, %r15, 4;  cvt.rn.f32.u32 %f4, %r16; mul.f32 %f3, %f3, %f4; // ml

    cvt.u64.u32 %rd9, %r29;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u32 %r20, [%rd9];
    ld.global.u32 %r21, [%rd9 + 4];

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    add.f32 %f13, %f5, %f6; add.f32 %f14, %f7, %f8; add.f32 %f13, %f13, %f14;
    add.f32 %f14, %f9, %f10; add.f32 %f15, %f11, %f12; add.f32 %f14, %f14, %f15;
    add.f32 %f13, %f13, %f14; // sum_x

    shr.u32 %r20, %r20, %r11;
    shr.u32 %r21, %r21, %r11;
    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0,  2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8,  2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0,  2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8,  2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 2; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    neg.f32 %f3, %f3;
    fma.rn.f32 %f1, %f13, %f3, %f1;
    add.u32 %r14, %r14, 1;
    bra Q2K_LOOP;

Q2K_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

Q2K_DONE:
    ret;
}

// ============================================================================
// 9. Q4_K GEMV (256 elems / 144 bytes)
//    [d:f16 (0..2), dmin:f16 (2..4), scales:u8[12] (4..16), qs:u8[128] (16..144)]
//    144 is 16-byte aligned -> qs is 4-byte aligned!
// ============================================================================
.visible .entry gravel_q4_k_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q4K_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 144;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 3;          // chunk 0..3
    shr.u32 %r10, %r5, 2;         // is = lane >> 2 (0..7)
    and.b32 %r11, %r10, 1;        // hi = is & 1 (0 or 1)
    shl.b32 %r11, %r11, 2;        // nib_shift = 0 or 4
    and.b32 %r12, %r5, 3;         // l = 0..3
    shl.b32 %r29, %r9, 5;
    shl.b32 %r30, %r12, 3;
    add.u32 %r29, %r29, %r30;
    add.u32 %r29, %r29, 16;       // q_off = 16 + chunk*32 + l*8

    setp.lt.u32 %p4, %r10, 4;     // is < 4

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

Q4K_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra Q4K_REDUCE;

    mul.wide.u32 %rd6, %r14, 144;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];     cvt.f32.f16 %f2, %h0; // d
    ld.global.b16 %h1, [%rd7 + 2]; cvt.f32.f16 %f3, %h1; // dmin

    // get_scale_min_k4(is, blk + 4)
    @%p4 bra Q4K_SC_LO;
    // is >= 4: q[is+4], q[is-4], q[is]
    add.u32 %r15, %r10, 8;  cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.u8 %r16, [%rd8];
    cvt.u64.u32 %rd9, %r10; add.u64 %rd9, %rd7, %rd9; ld.global.u8 %r17, [%rd9];       // blk[4 + is - 4]
    add.u32 %r15, %r10, 4;  cvt.u64.u32 %rd10, %r15; add.u64 %rd10, %rd7, %rd10; ld.global.u8 %r18, [%rd10];
    and.b32 %r25, %r16, 15; shr.u32 %r17, %r17, 6; shl.b32 %r17, %r17, 4; or.b32 %r25, %r25, %r17; // sc
    shr.u32 %r26, %r16, 4;  shr.u32 %r18, %r18, 6; shl.b32 %r18, %r18, 4; or.b32 %r26, %r26, %r18; // m
    bra Q4K_SC_DONE;
Q4K_SC_LO:
    add.u32 %r15, %r10, 4; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.u8 %r25, [%rd8];
    add.u32 %r15, %r10, 8; cvt.u64.u32 %rd9, %r15; add.u64 %rd9, %rd7, %rd9; ld.global.u8 %r26, [%rd9];
    and.b32 %r25, %r25, 63;
    and.b32 %r26, %r26, 63;
Q4K_SC_DONE:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f2, %f2, %f4; // d1 = d * sc
    cvt.rn.f32.u32 %f4, %r26; mul.f32 %f3, %f3, %f4; // m1 = dmin * m

    cvt.u64.u32 %rd9, %r29;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.u32 %r20, [%rd9];
    ld.global.u32 %r21, [%rd9 + 4];
    shr.u32 %r20, %r20, %r11;
    shr.u32 %r21, %r21, %r11;

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    add.f32 %f13, %f5, %f6; add.f32 %f14, %f7, %f8; add.f32 %f13, %f13, %f14;
    add.f32 %f14, %f9, %f10; add.f32 %f15, %f11, %f12; add.f32 %f14, %f14, %f15;
    add.f32 %f13, %f13, %f14;

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0,  4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8,  4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0,  4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8,  4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 4; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    neg.f32 %f3, %f3;
    fma.rn.f32 %f1, %f13, %f3, %f1;
    add.u32 %r14, %r14, 1;
    bra Q4K_LOOP;

Q4K_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

Q4K_DONE:
    ret;
}

// ============================================================================
// 10. Q5_K GEMV (256 elems / 176 bytes)
//     [d:f16 (0..2), dmin:f16 (2..4), scales:u8[12] (4..16), qh:u8[32] (16..48), qs:u8[128] (48..176)]
//     176 is 16-byte aligned -> both qh and qs are 4-byte aligned!
// ============================================================================
.visible .entry gravel_q5_k_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q5K_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 176;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 3;          // chunk 0..3
    shr.u32 %r10, %r5, 2;         // is = 0..7
    and.b32 %r11, %r10, 1;
    shl.b32 %r11, %r11, 2;        // nib_shift = 0 or 4
    and.b32 %r12, %r5, 3;         // l = 0..3
    shl.b32 %r30, %r12, 3;
    add.u32 %r31, %r30, 16;       // qh_off = 16 + l*8
    shl.b32 %r29, %r9, 5;
    add.u32 %r29, %r29, %r30;
    add.u32 %r29, %r29, 48;       // ql_off = 48 + chunk*32 + l*8

    setp.lt.u32 %p4, %r10, 4;

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

Q5K_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra Q5K_REDUCE;

    mul.wide.u32 %rd6, %r14, 176;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7];     cvt.f32.f16 %f2, %h0;
    ld.global.b16 %h1, [%rd7 + 2]; cvt.f32.f16 %f3, %h1;

    @%p4 bra Q5K_SC_LO;
    add.u32 %r15, %r10, 8;  cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.u8 %r16, [%rd8];
    cvt.u64.u32 %rd9, %r10; add.u64 %rd9, %rd7, %rd9; ld.global.u8 %r17, [%rd9];
    add.u32 %r15, %r10, 4;  cvt.u64.u32 %rd10, %r15; add.u64 %rd10, %rd7, %rd10; ld.global.u8 %r18, [%rd10];
    and.b32 %r25, %r16, 15; shr.u32 %r17, %r17, 6; shl.b32 %r17, %r17, 4; or.b32 %r25, %r25, %r17;
    shr.u32 %r26, %r16, 4;  shr.u32 %r18, %r18, 6; shl.b32 %r18, %r18, 4; or.b32 %r26, %r26, %r18;
    bra Q5K_SC_DONE;
Q5K_SC_LO:
    add.u32 %r15, %r10, 4; cvt.u64.u32 %rd8, %r15; add.u64 %rd8, %rd7, %rd8; ld.global.u8 %r25, [%rd8];
    add.u32 %r15, %r10, 8; cvt.u64.u32 %rd9, %r15; add.u64 %rd9, %rd7, %rd9; ld.global.u8 %r26, [%rd9];
    and.b32 %r25, %r25, 63;
    and.b32 %r26, %r26, 63;
Q5K_SC_DONE:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f2, %f2, %f4;
    cvt.rn.f32.u32 %f4, %r26; mul.f32 %f3, %f3, %f4;

    cvt.u64.u32 %rd9, %r29;  add.u64 %rd9, %rd7, %rd9;
    ld.global.u32 %r20, [%rd9];     ld.global.u32 %r21, [%rd9 + 4];
    shr.u32 %r20, %r20, %r11;       shr.u32 %r21, %r21, %r11;

    cvt.u64.u32 %rd11, %r31; add.u64 %rd11, %rd7, %rd11;
    ld.global.u32 %r32, [%rd11];    ld.global.u32 %r33, [%rd11 + 4];
    shr.u32 %r32, %r32, %r10;       shr.u32 %r33, %r33, %r10; // high bit moved to bit 0 of each byte!

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    add.f32 %f13, %f5, %f6; add.f32 %f14, %f7, %f8; add.f32 %f13, %f13, %f14;
    add.f32 %f14, %f9, %f10; add.f32 %f15, %f11, %f12; add.f32 %f14, %f14, %f15;
    add.f32 %f13, %f13, %f14;

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0,  4; bfe.u32 %r34, %r32, 0,  1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8,  4; bfe.u32 %r34, %r32, 8,  1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 4; bfe.u32 %r34, %r32, 16, 1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 4; bfe.u32 %r34, %r32, 24, 1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0,  4; bfe.u32 %r34, %r33, 0,  1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8,  4; bfe.u32 %r34, %r33, 8,  1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 4; bfe.u32 %r34, %r33, 16, 1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 4; bfe.u32 %r34, %r33, 24, 1; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; cvt.rn.f32.u32 %f15, %r24; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    neg.f32 %f3, %f3;
    fma.rn.f32 %f1, %f13, %f3, %f1;
    add.u32 %r14, %r14, 1;
    bra Q5K_LOOP;

Q5K_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

Q5K_DONE:
    ret;
}

// ============================================================================
// 11. Q6_K GEMV (256 elems / 210 bytes)
//     [ql:u8[128] (0..128), qh:u8[64] (128..192), scales:i8[16] (192..208), d:f16 (208..210)]
//     210 is 2-byte aligned -> assemble u32 from 2x u16 (safe for every row/block!).
// ============================================================================
.visible .entry gravel_q6_k_gemv(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<38>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.f32 %f19, [p_scale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q6K_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 210;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;

    shr.u32 %r9, %r5, 4;          // n = 0..1
    shr.u32 %r10, %r5, 2;
    and.b32 %r10, %r10, 3;        // qpart = 0..3
    and.b32 %r11, %r5, 3;         // seg = 0..3

    // ql_off = n*64 + (qpart&1)*32 + seg*8
    shl.b32 %r12, %r9, 6;
    and.b32 %r13, %r10, 1; shl.b32 %r13, %r13, 5;
    shl.b32 %r28, %r11, 3;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r28;
    // ql_shift = (qpart >> 1) * 4
    shr.u32 %r29, %r10, 1; shl.b32 %r29, %r29, 2;

    // qh_off = 128 + n*32 + seg*8
    shl.b32 %r30, %r9, 5;
    add.u32 %r30, %r30, %r28;
    add.u32 %r30, %r30, 128;
    // qh_shift = qpart * 2
    shl.b32 %r31, %r10, 1;

    // sc_off = 192 + n*8 + qpart*2 + (seg >> 1)
    shl.b32 %r35, %r9, 3;
    add.u32 %r35, %r35, %r31;
    shr.u32 %r36, %r11, 1;
    add.u32 %r35, %r35, %r36;
    add.u32 %r35, %r35, 192;

    mov.f32 %f1, 0.0;
    mov.u32 %r14, 0;

Q6K_LOOP:
    setp.ge.u32 %p2, %r14, %r7;
    @%p2 bra Q6K_REDUCE;

    mul.wide.u32 %rd6, %r14, 210;
    add.u64 %rd7, %rd5, %rd6;

    ld.global.b16 %h0, [%rd7 + 208]; cvt.f32.f16 %f2, %h0;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd8, %rd7, %rd8;
    ld.global.s8 %r15, [%rd8];
    cvt.rn.f32.s32 %f3, %r15;
    mul.f32 %f2, %f2, %f3;        // dl = d * sc_i8

    // Load 8 bytes of ql via 4x u16 (2-byte aligned)
    cvt.u64.u32 %rd9, %r12; add.u64 %rd9, %rd7, %rd9;
    ld.global.u16 %r20, [%rd9];     ld.global.u16 %r16, [%rd9 + 2]; shl.b32 %r16, %r16, 16; or.b32 %r20, %r20, %r16;
    ld.global.u16 %r21, [%rd9 + 4]; ld.global.u16 %r16, [%rd9 + 6]; shl.b32 %r16, %r16, 16; or.b32 %r21, %r21, %r16;
    shr.u32 %r20, %r20, %r29;       shr.u32 %r21, %r21, %r29;

    // Load 8 bytes of qh via 4x u16 (2-byte aligned)
    cvt.u64.u32 %rd10, %r30; add.u64 %rd10, %rd7, %rd10;
    ld.global.u16 %r32, [%rd10];     ld.global.u16 %r16, [%rd10 + 2]; shl.b32 %r16, %r16, 16; or.b32 %r32, %r32, %r16;
    ld.global.u16 %r33, [%rd10 + 4]; ld.global.u16 %r16, [%rd10 + 6]; shl.b32 %r16, %r16, 16; or.b32 %r33, %r33, %r16;
    shr.u32 %r32, %r32, %r31;        shr.u32 %r33, %r33, %r31;

    shl.b32 %r22, %r14, 8;
    shl.b32 %r23, %r5, 3;
    add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4;
    add.u64 %rd13, %rd2, %rd13;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd13 + 16];

    mov.f32 %f16, 0.0;
    bfe.u32 %r24, %r20, 0,  4; bfe.u32 %r34, %r32, 0,  2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f5, %f16;
    bfe.u32 %r24, %r20, 8,  4; bfe.u32 %r34, %r32, 8,  2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f6, %f16;
    bfe.u32 %r24, %r20, 16, 4; bfe.u32 %r34, %r32, 16, 2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f7, %f16;
    bfe.u32 %r24, %r20, 24, 4; bfe.u32 %r34, %r32, 24, 2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f8, %f16;
    bfe.u32 %r24, %r21, 0,  4; bfe.u32 %r34, %r33, 0,  2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f9, %f16;
    bfe.u32 %r24, %r21, 8,  4; bfe.u32 %r34, %r33, 8,  2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f10, %f16;
    bfe.u32 %r24, %r21, 16, 4; bfe.u32 %r34, %r33, 16, 2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f11, %f16;
    bfe.u32 %r24, %r21, 24, 4; bfe.u32 %r34, %r33, 24, 2; shl.b32 %r34, %r34, 4; or.b32 %r24, %r24, %r34; sub.s32 %r24, %r24, 32; cvt.rn.f32.s32 %f15, %r24; fma.rn.f32 %f16, %f15, %f12, %f16;

    fma.rn.f32 %f1, %f16, %f2, %f1;
    add.u32 %r14, %r14, 1;
    bra Q6K_LOOP;

Q6K_REDUCE:
    shfl.sync.down.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.down.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;

    setp.eq.u32 %p3, %r5, 0;
    @%p3 mul.f32 %f1, %f1, %f19;
    @%p3 mul.wide.u32 %rd14, %r6, 4;
    @%p3 add.u64 %rd14, %rd3, %rd14;
    @%p3 st.global.f32 [%rd14], %f1;

Q6K_DONE:
    ret;
}

// ============================================================================
// 12. Fused Per-Head QK-RMSNorm + RoPE (Interleaved or NeoX, Optional NoPE)
//     Grid: (n_heads, 1, 1), Block: (32, 1, 1) -> 1 warp per head
//     flags: bit 0 = apply_rope, bit 1 = is_neox
// ============================================================================
.visible .entry gravel_qk_norm_rope(
    .param .u64 p_vec,
    .param .u64 p_norm_w,
    .param .u32 p_n_heads,
    .param .u32 p_head_dim,
    .param .u32 p_rotary_dim,
    .param .u32 p_pos,
    .param .f32 p_eps,
    .param .f32 p_norm_offset,
    .param .f32 p_rope_theta,
    .param .u32 p_flags
) {
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [p_vec];
    ld.param.u64 %rd2, [p_norm_w];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_head_dim];
    ld.param.u32 %r3, [p_rotary_dim];
    ld.param.u32 %r4, [p_pos];
    ld.param.f32 %f1, [p_eps];
    ld.param.f32 %f2, [p_norm_offset];
    ld.param.f32 %f3, [p_rope_theta];
    ld.param.u32 %r5, [p_flags];

    mov.u32 %r6, %ctaid.x;        // head h
    mov.u32 %r7, %tid.x;          // lane 0..31
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra QKNR_DONE;

    // head_base = vec + h * head_dim * 4
    mul.lo.u32 %r8, %r6, %r2;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;

    // Step 1: Optional per-head RMSNorm if p_norm_w != 0
    setp.eq.u64 %p2, %rd2, 0;
    @%p2 bra QKNR_ROPE;

    mov.f32 %f4, 0.0;
    mov.u32 %r9, %r7;
QKNR_SS_LOOP:
    setp.ge.u32 %p3, %r9, %r2;
    @%p3 bra QKNR_SS_RED;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f5, [%rd6];
    fma.rn.f32 %f4, %f5, %f5, %f4;
    add.u32 %r9, %r9, 32;
    bra QKNR_SS_LOOP;

QKNR_SS_RED:
    shfl.sync.bfly.b32 %f6, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f6;

    cvt.rn.f32.u32 %f7, %r2;
    div.rn.f32 %f4, %f4, %f7;
    add.f32 %f4, %f4, %f1;
    rsqrt.approx.f32 %f4, %f4;    // inv_rms

    mov.u32 %r9, %r7;
QKNR_NORM_LOOP:
    setp.ge.u32 %p3, %r9, %r2;
    @%p3 bra QKNR_NORM_SYNC;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f5, [%rd6];
    ld.global.f32 %f6, [%rd7];
    add.f32 %f6, %f6, %f2;        // w + norm_offset
    mul.f32 %f5, %f5, %f4;
    mul.f32 %f5, %f5, %f6;
    st.global.f32 [%rd6], %f5;
    add.u32 %r9, %r9, 32;
    bra QKNR_NORM_LOOP;

QKNR_NORM_SYNC:
    bar.warp.sync 0xffffffff;

    // Step 2: Optional RoPE if (flags & 1) != 0
QKNR_ROPE:
    and.b32 %r10, %r5, 1;
    setp.eq.u32 %p2, %r10, 0;
    @%p2 bra QKNR_DONE;

    min.u32 %r11, %r3, %r2;       // rdim = min(rotary_dim, head_dim)
    shr.u32 %r12, %r11, 1;        // half = rdim / 2
    setp.eq.u32 %p2, %r12, 0;
    @%p2 bra QKNR_DONE;

    and.b32 %r13, %r5, 2;
    setp.ne.u32 %p4, %r13, 0;     // p4 = is_neox

    cvt.rn.f32.u32 %f8, %r4;      // pos_f
    cvt.rn.f32.u32 %f9, %r11;     // rdim_f
    div.rn.f32 %f10, -2.0, %f9;   // -2.0 / rdim
    lg2.approx.f32 %f11, %f3;     // log2(theta)
    mul.f32 %f10, %f10, %f11;     // (-2.0 / rdim) * log2(theta)

    mov.u32 %r9, %r7;             // i = lane, lane+32, ...
QKNR_ROPE_LOOP:
    setp.ge.u32 %p3, %r9, %r12;
    @%p3 bra QKNR_DONE;

    cvt.rn.f32.u32 %f12, %r9;
    mul.f32 %f12, %f12, %f10;     // -2*i/rdim * log2(theta)
    ex2.approx.f32 %f12, %f12;    // theta^(-2*i/rdim)
    mul.f32 %f12, %f8, %f12;      // angle = pos * inv_freq
    sin.approx.f32 %f13, %f12;    // s
    cos.approx.f32 %f14, %f12;    // c

    shl.b32 %r14, %r9, 1;         // 2*i
    add.u32 %r15, %r14, 1;        // 2*i + 1
    add.u32 %r16, %r9, %r12;      // i + half
    selp.u32 %r17, %r9,  %r14, %p4; // idx0
    selp.u32 %r18, %r16, %r15, %p4; // idx1

    mul.wide.u32 %rd8, %r17, 4; add.u64 %rd8, %rd4, %rd8;
    mul.wide.u32 %rd9, %r18, 4; add.u64 %rd9, %rd4, %rd9;
    ld.global.f32 %f15, [%rd8];   // x0
    ld.global.f32 %f16, [%rd9];   // x1

    // new0 = x0*c - x1*s; new1 = x0*s + x1*c
    mul.f32 %f17, %f15, %f14;
    neg.f32 %f5, %f13;
    fma.rn.f32 %f17, %f16, %f5, %f17;
    st.global.f32 [%rd8], %f17;

    mul.f32 %f17, %f15, %f13;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    st.global.f32 [%rd9], %f17;

    add.u32 %r9, %r9, 32;
    bra QKNR_ROPE_LOOP;

QKNR_DONE:
    ret;
}

// ============================================================================
// 13. FP16 GPU KV-Cache Push (coalesced f32 -> f16 into ring slot)
//     Grid: (ceil(kv_dim/256), 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry gravel_kv_push_f16(
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u32 p_kv_dim,
    .param .u32 p_slot
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_k_cache];
    ld.param.u64 %rd4, [p_v_cache];
    ld.param.u32 %r1, [p_kv_dim];
    ld.param.u32 %r2, [p_slot];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r3, %r3, 256, %r4;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra KVPUSH_DONE;

    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f0, [%rd6];
    add.u64 %rd7, %rd2, %rd5; ld.global.f32 %f1, [%rd7];

    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;

    mul.lo.u32 %r5, %r2, %r1;
    add.u32 %r5, %r5, %r3;
    mul.wide.u32 %rd8, %r5, 2;
    add.u64 %rd9, %rd3, %rd8; st.global.b16 [%rd9], %h0;
    add.u64 %rd9, %rd4, %rd8; st.global.b16 [%rd9], %h1;

KVPUSH_DONE:
    ret;
}

// ============================================================================
// 14. Online Flash-Decode GQA (FP16 KV Cache + Optional Flint Attention Sinks)
//     Grid: (n_heads, 1, 1), Block: (32, 1, 1) -> 1 warp per query head
//     Supports ANY head_dim <= 256 (64, 96, 128, 192, 256) in registers!
// ============================================================================
.visible .entry gravel_flash_decode_gqa_f16(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_sinks,
    .param .u64 p_out,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_max_slots,
    .param .u32 p_start_pos,
    .param .u32 p_seq_len,
    .param .f32 p_inv_sqrt_d
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %fq<8>;
    .reg .f32 %fo<8>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache];
    ld.param.u64 %rd4, [p_sinks];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_max_slots];
    ld.param.u32 %r5, [p_start_pos];
    ld.param.u32 %r6, [p_seq_len];
    ld.param.f32 %f1, [p_inv_sqrt_d];

    mov.u32 %r7, %ctaid.x;        // head h
    mov.u32 %r8, %tid.x;          // lane 0..31
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra GQA_DONE;

    // group = max(1, n_heads / n_kv_heads); kvh = h / group
    div.u32 %r9, %r1, %r2;
    max.u32 %r9, %r9, 1;
    div.u32 %r10, %r7, %r9;       // kvh
    mul.lo.u32 %r11, %r2, %r3;    // kv_dim = n_kv_heads * head_dim
    mul.lo.u32 %r12, %r10, %r3;   // kvh * head_dim

    // Initialize online softmax (m_i = %f2, l_i = %f3) with optional attention sink
    setp.ne.u64 %p10, %rd4, 0;
    mov.f32 %f2, -1.0e30;
    mov.f32 %f3, 0.0;
    @%p10 mul.wide.u32 %rd8, %r7, 4;
    @%p10 add.u64 %rd8, %rd4, %rd8;
    @%p10 ld.global.f32 %f2, [%rd8];
    @%p10 mov.f32 %f3, 1.0;

    mul.lo.u32 %r21, %r7, %r3;    // h * head_dim

    // =========================================================================
    // ULTRA-FAST VECTORIZED PATH for head_dim == 128 (Flint, Qwen4, Inkling!):
    //   Each lane holds 4 contiguous dims [lane*4 .. lane*4+3]:
    //   1x ld.global.v4.f32 on Q, 1x ld.global.b64 (4x f16) on K & V per token!
    // =========================================================================
    setp.ne.u32 %p11, %r3, 128;
    @%p11 bra GQA_GENERIC;

    mul.wide.u32 %rd6, %r21, 4;
    add.u64 %rd6, %rd1, %rd6;     // q_h_ptr
    mul.wide.u32 %rd7, %r8, 16;   // lane * 16 bytes (4 floats)
    add.u64 %rd7, %rd6, %rd7;
    ld.global.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%rd7];

    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;

    mul.wide.u32 %rd9, %r8, 8;    // lane * 8 bytes (4 f16s)
    mov.u32 %r22, %r5;            // logical_pos = start_pos..seq_len
    rem.u32 %r23, %r5, %r4;       // ring slot

GQA128_LOOP:
    setp.ge.u32 %p11, %r22, %r6;
    @%p11 bra GQA128_FINISH;

    mad.lo.u32 %r13, %r23, %r11, %r12; // slot * kv_dim + kvh * 128
    mul.wide.u32 %rd10, %r13, 2;
    add.u64 %rd10, %rd10, %rd9;   // byte offset + lane*8
    add.u64 %rd11, %rd2, %rd10;   // k_ptr

    // 1 single 64-bit vectorized load = 4 contiguous FP16 K elements!
    ld.global.b64 %rd15, [%rd11];
    mov.b64 {%r14, %r15}, %rd15;
    mov.b32 {%h0, %h1}, %r14;
    cvt.f32.f16 %f5, %h0; mul.f32 %f4, %fq0, %f5;
    cvt.f32.f16 %f5, %h1; fma.rn.f32 %f4, %fq1, %f5, %f4;
    mov.b32 {%h0, %h1}, %r15;
    cvt.f32.f16 %f5, %h0; fma.rn.f32 %f4, %fq2, %f5, %f4;
    cvt.f32.f16 %f5, %h1; fma.rn.f32 %f4, %fq3, %f5, %f4;

    shfl.sync.bfly.b32 %f6, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f6;

    mul.f32 %f7, %f4, %f1;
    max.f32 %f8, %f2, %f7;
    sub.f32 %f9, %f2, %f8;
    mul.f32 %f9, %f9, 0f3fb8aa3b;
    ex2.approx.f32 %f10, %f9;
    setp.eq.f32 %p11, %f3, 0.0;
    selp.f32 %f10, 0.0, %f10, %p11;

    sub.f32 %f11, %f7, %f8;
    mul.f32 %f11, %f11, 0f3fb8aa3b;
    ex2.approx.f32 %f12, %f11;

    fma.rn.f32 %f3, %f3, %f10, %f12;
    mov.f32 %f2, %f8;

    // 1 single 64-bit vectorized load = 4 contiguous FP16 V elements!
    add.u64 %rd12, %rd3, %rd10;
    ld.global.b64 %rd15, [%rd12];
    mov.b64 {%r14, %r15}, %rd15;
    mov.b32 {%h0, %h1}, %r14;
    cvt.f32.f16 %f13, %h0; mul.f32 %fo0, %fo0, %f10; fma.rn.f32 %fo0, %f12, %f13, %fo0;
    cvt.f32.f16 %f13, %h1; mul.f32 %fo1, %fo1, %f10; fma.rn.f32 %fo1, %f12, %f13, %fo1;
    mov.b32 {%h0, %h1}, %r15;
    cvt.f32.f16 %f13, %h0; mul.f32 %fo2, %fo2, %f10; fma.rn.f32 %fo2, %f12, %f13, %fo2;
    cvt.f32.f16 %f13, %h1; mul.f32 %fo3, %fo3, %f10; fma.rn.f32 %fo3, %f12, %f13, %fo3;

    add.u32 %r22, %r22, 1;
    add.u32 %r23, %r23, 1;
    setp.ge.u32 %p11, %r23, %r4;
    selp.u32 %r23, 0, %r23, %p11;
    bra GQA128_LOOP;

GQA128_FINISH:
    setp.gt.f32 %p11, %f3, 0.0;
    div.rn.f32 %f14, 1.0, %f3;
    selp.f32 %f14, %f14, 0.0, %p11;
    mul.f32 %fo0, %fo0, %f14;
    mul.f32 %fo1, %fo1, %f14;
    mul.f32 %fo2, %fo2, %f14;
    mul.f32 %fo3, %fo3, %f14;
    mul.wide.u32 %rd13, %r21, 4;
    add.u64 %rd13, %rd5, %rd13;
    mul.wide.u32 %rd14, %r8, 16;
    add.u64 %rd13, %rd13, %rd14;
    st.global.v4.f32 [%rd13], {%fo0, %fo1, %fo2, %fo3};
    ret;

GQA_GENERIC:
    // Predicates for up to 8 chunks of 32 dims (head_dim <= 256)
    add.u32 %r13, %r8, 0;   setp.lt.u32 %p2, %r13, %r3;
    add.u32 %r14, %r8, 32;  setp.lt.u32 %p3, %r14, %r3;
    add.u32 %r15, %r8, 64;  setp.lt.u32 %p4, %r15, %r3;
    add.u32 %r16, %r8, 96;  setp.lt.u32 %p5, %r16, %r3;
    add.u32 %r17, %r8, 128; setp.lt.u32 %p6, %r17, %r3;
    add.u32 %r18, %r8, 160; setp.lt.u32 %p7, %r18, %r3;
    add.u32 %r19, %r8, 192; setp.lt.u32 %p8, %r19, %r3;
    add.u32 %r20, %r8, 224; setp.lt.u32 %p9, %r20, %r3;

    // Load q_h into registers %fq0..%fq7 and zero accumulators %fo0..%fo7
    mul.wide.u32 %rd6, %r21, 4;
    add.u64 %rd6, %rd1, %rd6;     // q_h_ptr
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd6, %rd7;     // q_h_ptr + lane*4

    mov.f32 %fq0, 0.0; mov.f32 %fq1, 0.0; mov.f32 %fq2, 0.0; mov.f32 %fq3, 0.0;
    mov.f32 %fq4, 0.0; mov.f32 %fq5, 0.0; mov.f32 %fq6, 0.0; mov.f32 %fq7, 0.0;
    @%p2 ld.global.f32 %fq0, [%rd7];
    @%p3 ld.global.f32 %fq1, [%rd7 + 128];
    @%p4 ld.global.f32 %fq2, [%rd7 + 256];
    @%p5 ld.global.f32 %fq3, [%rd7 + 384];
    @%p6 ld.global.f32 %fq4, [%rd7 + 512];
    @%p7 ld.global.f32 %fq5, [%rd7 + 640];
    @%p8 ld.global.f32 %fq6, [%rd7 + 768];
    @%p9 ld.global.f32 %fq7, [%rd7 + 896];

    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;

    // Precompute lane byte offset for f16 loads: lane * 2
    mul.wide.u32 %rd9, %r8, 2;

    mov.u32 %r22, %r5;            // logical_pos = start_pos..seq_len
    rem.u32 %r23, %r5, %r4;       // initial ring slot = start_pos % max_slots (ONCE outside loop!)
    setp.le.u32 %p10, %r3, 128;   // fast path when head_dim <= 128 (skip chunks 4..7!)
GQA_LOOP:
    setp.ge.u32 %p11, %r22, %r6;
    @%p11 bra GQA_FINISH;

    mad.lo.u32 %r13, %r23, %r11, %r12; // elem_base = slot * kv_dim + kvh * head_dim
    mul.wide.u32 %rd10, %r13, 2;
    add.u64 %rd10, %rd10, %rd9;   // byte offset + lane*2
    add.u64 %rd11, %rd2, %rd10;   // k_ptr

    mov.f32 %f4, 0.0;             // partial dot
    @%p2 ld.global.b16 %h0, [%rd11];       @%p2 cvt.f32.f16 %f5, %h0; @%p2 fma.rn.f32 %f4, %fq0, %f5, %f4;
    @%p3 ld.global.b16 %h0, [%rd11 + 64];  @%p3 cvt.f32.f16 %f5, %h0; @%p3 fma.rn.f32 %f4, %fq1, %f5, %f4;
    @%p4 ld.global.b16 %h0, [%rd11 + 128]; @%p4 cvt.f32.f16 %f5, %h0; @%p4 fma.rn.f32 %f4, %fq2, %f5, %f4;
    @%p5 ld.global.b16 %h0, [%rd11 + 192]; @%p5 cvt.f32.f16 %f5, %h0; @%p5 fma.rn.f32 %f4, %fq3, %f5, %f4;
    @%p10 bra GQA_DOT_RED;
    @%p6 ld.global.b16 %h0, [%rd11 + 256]; @%p6 cvt.f32.f16 %f5, %h0; @%p6 fma.rn.f32 %f4, %fq4, %f5, %f4;
    @%p7 ld.global.b16 %h0, [%rd11 + 320]; @%p7 cvt.f32.f16 %f5, %h0; @%p7 fma.rn.f32 %f4, %fq5, %f5, %f4;
    @%p8 ld.global.b16 %h0, [%rd11 + 384]; @%p8 cvt.f32.f16 %f5, %h0; @%p8 fma.rn.f32 %f4, %fq6, %f5, %f4;
    @%p9 ld.global.b16 %h0, [%rd11 + 448]; @%p9 cvt.f32.f16 %f5, %h0; @%p9 fma.rn.f32 %f4, %fq7, %f5, %f4;

GQA_DOT_RED:
    // Warp-wide butterfly sum -> all 32 lanes get identical dot!
    shfl.sync.bfly.b32 %f6, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f6;

    // score = dot * inv_sqrt_d
    mul.f32 %f7, %f4, %f1;
    max.f32 %f8, %f2, %f7;        // m_new
    sub.f32 %f9, %f2, %f8;        // m_i - m_new
    mul.f32 %f9, %f9, 0f3fb8aa3b; // * LOG2E
    ex2.approx.f32 %f10, %f9;     // alpha
    // Guard first step when l_i == 0.0
    setp.eq.f32 %p11, %f3, 0.0;
    selp.f32 %f10, 0.0, %f10, %p11;

    sub.f32 %f11, %f7, %f8;       // score - m_new
    mul.f32 %f11, %f11, 0f3fb8aa3b;
    ex2.approx.f32 %f12, %f11;    // p

    fma.rn.f32 %f3, %f3, %f10, %f12; // l_i = l_i * alpha + p
    mov.f32 %f2, %f8;             // m_i = m_new

    // Accumulate V: fo_k = fo_k * alpha + p * v_k
    add.u64 %rd12, %rd3, %rd10;   // v_ptr
    @%p2 ld.global.b16 %h1, [%rd12];       @%p2 cvt.f32.f16 %f13, %h1; @%p2 mul.f32 %fo0, %fo0, %f10; @%p2 fma.rn.f32 %fo0, %f12, %f13, %fo0;
    @%p3 ld.global.b16 %h1, [%rd12 + 64];  @%p3 cvt.f32.f16 %f13, %h1; @%p3 mul.f32 %fo1, %fo1, %f10; @%p3 fma.rn.f32 %fo1, %f12, %f13, %fo1;
    @%p4 ld.global.b16 %h1, [%rd12 + 128]; @%p4 cvt.f32.f16 %f13, %h1; @%p4 mul.f32 %fo2, %fo2, %f10; @%p4 fma.rn.f32 %fo2, %f12, %f13, %fo2;
    @%p5 ld.global.b16 %h1, [%rd12 + 192]; @%p5 cvt.f32.f16 %f13, %h1; @%p5 mul.f32 %fo3, %fo3, %f10; @%p5 fma.rn.f32 %fo3, %f12, %f13, %fo3;
    @%p10 bra GQA_NEXT;
    @%p6 ld.global.b16 %h1, [%rd12 + 256]; @%p6 cvt.f32.f16 %f13, %h1; @%p6 mul.f32 %fo4, %fo4, %f10; @%p6 fma.rn.f32 %fo4, %f12, %f13, %fo4;
    @%p7 ld.global.b16 %h1, [%rd12 + 320]; @%p7 cvt.f32.f16 %f13, %h1; @%p7 mul.f32 %fo5, %fo5, %f10; @%p7 fma.rn.f32 %fo5, %f12, %f13, %fo5;
    @%p8 ld.global.b16 %h1, [%rd12 + 384]; @%p8 cvt.f32.f16 %f13, %h1; @%p8 mul.f32 %fo6, %fo6, %f10; @%p8 fma.rn.f32 %fo6, %f12, %f13, %fo6;
    @%p9 ld.global.b16 %h1, [%rd12 + 448]; @%p9 cvt.f32.f16 %f13, %h1; @%p9 mul.f32 %fo7, %fo7, %f10; @%p9 fma.rn.f32 %fo7, %f12, %f13, %fo7;

GQA_NEXT:
    add.u32 %r22, %r22, 1;
    add.u32 %r23, %r23, 1;
    setp.ge.u32 %p11, %r23, %r4;
    selp.u32 %r23, 0, %r23, %p11;
    bra GQA_LOOP;

GQA_FINISH:
    setp.gt.f32 %p11, %f3, 0.0;
    div.rn.f32 %f14, 1.0, %f3;
    selp.f32 %f14, %f14, 0.0, %p11;

    mul.wide.u32 %rd13, %r21, 4;
    add.u64 %rd13, %rd5, %rd13;
    mul.wide.u32 %rd14, %r8, 4;
    add.u64 %rd13, %rd13, %rd14;

    @%p2 mul.f32 %fo0, %fo0, %f14; @%p2 st.global.f32 [%rd13],       %fo0;
    @%p3 mul.f32 %fo1, %fo1, %f14; @%p3 st.global.f32 [%rd13 + 128], %fo1;
    @%p4 mul.f32 %fo2, %fo2, %f14; @%p4 st.global.f32 [%rd13 + 256], %fo2;
    @%p5 mul.f32 %fo3, %fo3, %f14; @%p5 st.global.f32 [%rd13 + 384], %fo3;
    @%p6 mul.f32 %fo4, %fo4, %f14; @%p6 st.global.f32 [%rd13 + 512], %fo4;
    @%p7 mul.f32 %fo5, %fo5, %f14; @%p7 st.global.f32 [%rd13 + 640], %fo5;
    @%p8 mul.f32 %fo6, %fo6, %f14; @%p8 st.global.f32 [%rd13 + 768], %fo6;
    @%p9 mul.f32 %fo7, %fo7, %f14; @%p9 st.global.f32 [%rd13 + 896], %fo7;

GQA_DONE:
    ret;
}
"#;
