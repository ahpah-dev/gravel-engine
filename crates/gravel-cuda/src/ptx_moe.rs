//! Batched Multi-Expert MoE PTX kernels & 4-warp Fused Add-RMSNorm for Blackwell (`sm_120`).
//!
//! Instead of issuing 30 separate kernel launches per MoE layer (5 launches × 6 experts = 1,410
//! launches/token on Flint 1.1), this module builds:
//! 1. `gravel_moe_gate_up_<fmt>` — 1 single launch for ALL `2 * K` gate+up matrices across all
//!    active experts (`Grid = (ceil(inter/4), K, 2)` = 1,536 CTAs saturating all 48 RTX 5070 SMs,
//!    sharing `x` in L2 cache with zero metadata H2D copies!).
//! 2. `gravel_moe_down_accum_<fmt>` — 1 single launch for ALL `K` down projections + router
//!    weighting + shared-expert accumulation + residual add directly into `d_hidden` with ONLY
//!    1 warp reduction per output row (eliminates 282 `launch_axpy` + 47 `launch_add_f32` calls!).
//! 3. `gravel_add_rmsnorm` — 4-warp (128-thread) fused `hidden += res; out = rmsnorm(hidden, w)`.
//!
//! All 11 GGML 256-element K-quant and IQ-quant inner loops are extracted programmatically from
//! our oracle-verified `GRAVEL_GGML_KERNELS_PTX` so there is zero logic duplication.

use crate::ptx_ggml::GRAVEL_GGML_KERNELS_PTX;

struct GgmlFmtSpec {
    name: &'static str,
    tag: &'static str,
    block_bytes: u32,
    extra_tables: u8, // 0, 1, or 2
}

const GGML_SPECS: &[GgmlFmtSpec] = &[
    GgmlFmtSpec { name: "iq1_s",   tag: "IQ1S",   block_bytes: 50,  extra_tables: 1 },
    GgmlFmtSpec { name: "iq2_xxs", tag: "IQ2XXS", block_bytes: 66,  extra_tables: 2 },
    GgmlFmtSpec { name: "iq2_xs",  tag: "IQ2XS",  block_bytes: 74,  extra_tables: 2 },
    GgmlFmtSpec { name: "iq2_s",   tag: "IQ2S",   block_bytes: 82,  extra_tables: 1 },
    GgmlFmtSpec { name: "iq3_xxs", tag: "IQ3XXS", block_bytes: 98,  extra_tables: 2 },
    GgmlFmtSpec { name: "iq3_s",   tag: "IQ3S",   block_bytes: 110, extra_tables: 1 },
    GgmlFmtSpec { name: "iq4_xs",  tag: "IQ4XS",  block_bytes: 136, extra_tables: 1 },
    GgmlFmtSpec { name: "q2_k",    tag: "Q2K",    block_bytes: 84,  extra_tables: 0 },
    GgmlFmtSpec { name: "q4_k",    tag: "Q4K",    block_bytes: 144, extra_tables: 0 },
    GgmlFmtSpec { name: "q5_k",    tag: "Q5K",    block_bytes: 176, extra_tables: 0 },
    GgmlFmtSpec { name: "q6_k",    tag: "Q6K",    block_bytes: 210, extra_tables: 0 },
];

/// Extract the verified setup+loop body of `gravel_{name}_gemv` between
/// `add.u64 %rd5, %rd1, %rd4;` and `{tag}_REDUCE:` from `GRAVEL_GGML_KERNELS_PTX`.
fn extract_verified_body(name: &str, tag: &str) -> &'static str {
    let entry_marker = format!(".visible .entry gravel_{name}_gemv(");
    let entry_pos = GRAVEL_GGML_KERNELS_PTX
        .find(&entry_marker)
        .unwrap_or_else(|| panic!("missing PTX entry {entry_marker}"));
    let after_entry = &GRAVEL_GGML_KERNELS_PTX[entry_pos..];

    let start_anchor = "add.u64 %rd5, %rd1, %rd4;";
    let start_pos = after_entry
        .find(start_anchor)
        .unwrap_or_else(|| panic!("missing row_ptr anchor in {name}"));
    let after_anchor = &after_entry[start_pos + start_anchor.len()..];
    // Skip remainder of the anchor line (e.g. optional comment)
    let nl = after_anchor.find('\n').unwrap_or(0);
    let body_start = &after_anchor[nl + 1..];

    let end_anchor = format!("{tag}_REDUCE:");
    let end_pos = body_start
        .find(&end_anchor)
        .unwrap_or_else(|| panic!("missing {end_anchor} in {name}"));
    &body_start[..end_pos]
}

/// Build the complete PTX module containing:
/// - `gravel_add_rmsnorm` (4-warp fused residual add + RMSNorm)
/// - 11 `dev_<fmt>_row_dot` inlined device helpers
/// - 11 `gravel_moe_gate_up_<fmt>` batched Gate+Up kernels (`K <= 8`)
/// - 11 `gravel_moe_down_accum_<fmt>` batched Down+RouterWeight+ResidualAdd kernels (`K <= 8`)
pub fn build_gravel_moe_ptx() -> String {
    let mut out = String::with_capacity(96 * 1024);
    out.push_str(
        r#".version 8.0
.target sm_80
.address_size 64

// ============================================================================
// Fused 4-Warp (128-thread) Residual-Add + RMSNorm:
//   if p_res != 0: hidden[i] += res[i]
//   out[i] = hidden[i] * rsqrt(mean(hidden^2) + eps) * (w[i] + offset)
// Grid: (1, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry gravel_add_rmsnorm(
    .param .u64 p_hidden,
    .param .u64 p_res,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_eps,
    .param .f32 p_offset
) {
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_hidden];
    ld.param.u64 %rd2, [p_res];
    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f1, [p_eps];
    ld.param.f32 %f2, [p_offset];

    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31
    setp.ne.u64 %p2, %rd2, 0;     // has_res

    mov.f32 %f3, 0.0;             // thread ss
    mov.u32 %r5, %r2;             // i = tid
ARMS_P1:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ARMS_RED;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f4, [%rd6];
    @%p2 add.u64 %rd7, %rd2, %rd5;
    @%p2 ld.global.f32 %f5, [%rd7];
    @%p2 add.f32 %f4, %f4, %f5;
    @%p2 st.global.f32 [%rd6], %f4;
    fma.rn.f32 %f3, %f4, %f4, %f3;
    add.u32 %r5, %r5, 128;
    bra ARMS_P1;

ARMS_RED:
    shfl.sync.down.b32 %f6, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f6;
    shfl.sync.down.b32 %f6, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f6;
    shfl.sync.down.b32 %f6, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f6;
    shfl.sync.down.b32 %f6, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f6;
    shfl.sync.down.b32 %f6, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f6;

    setp.eq.u32 %p3, %r4, 0;
    mov.u64 %rd8, sm_ss;
    mul.wide.u32 %rd9, %r3, 4;
    add.u64 %rd9, %rd8, %rd9;
    @%p3 st.shared.f32 [%rd9], %f3;
    bar.sync 0;

    ld.shared.f32 %f7, [%rd8];
    ld.shared.f32 %f8, [%rd8 + 4];
    ld.shared.f32 %f9, [%rd8 + 8];
    ld.shared.f32 %f10, [%rd8 + 12];
    add.f32 %f7, %f7, %f8;
    add.f32 %f9, %f9, %f10;
    add.f32 %f7, %f7, %f9;        // total_ss

    cvt.rn.f32.u32 %f8, %r1;
    div.rn.f32 %f7, %f7, %f8;
    add.f32 %f7, %f7, %f1;
    rsqrt.approx.f32 %f7, %f7;    // inv_rms

    mov.u32 %r5, %r2;
ARMS_P2:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ARMS_DONE;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd10, %rd3, %rd5;
    add.u64 %rd11, %rd4, %rd5;
    ld.global.f32 %f4, [%rd6];
    ld.global.f32 %f5, [%rd10];
    add.f32 %f5, %f5, %f2;        // w + offset
    mul.f32 %f4, %f4, %f7;
    mul.f32 %f4, %f4, %f5;
    st.global.f32 [%rd11], %f4;
    add.u32 %r5, %r5, 128;
    bra ARMS_P2;

ARMS_DONE:
    ret;
}

// ============================================================================
// Fused QK-Norm + RoPE (Q & K) + FP16 KV-Cache Push (3 launches -> 1 launch!)
// Grid: (n_heads + n_kv_heads, 1, 1), Block: (32, 1, 1)
// flags: bit 0 = apply_rope, bit 1 = is_neox
// ============================================================================
.visible .entry gravel_qk_rope_kv_push_f16(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_q_norm,
    .param .u64 p_k_norm,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_rotary_dim,
    .param .u32 p_pos,
    .param .u32 p_slot,
    .param .f32 p_eps,
    .param .f32 p_norm_offset,
    .param .f32 p_rope_theta,
    .param .u32 p_flags
) {
    .reg .pred %p<7>;
    .reg .b16 %h<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<18>;

    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r20, [p_n_kv_heads];
    ld.param.u32 %r2, [p_head_dim];
    ld.param.u32 %r3, [p_rotary_dim];
    ld.param.u32 %r4, [p_pos];
    ld.param.u32 %r21, [p_slot];
    ld.param.f32 %f1, [p_eps];
    ld.param.f32 %f2, [p_norm_offset];
    ld.param.f32 %f3, [p_rope_theta];
    ld.param.u32 %r5, [p_flags];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;          // lane 0..31
    add.u32 %r22, %r1, %r20;
    setp.ge.u32 %p1, %r6, %r22;
    @%p1 bra QKVP_DONE;

    // p6 = is_k_head (ctaid.x >= n_heads)
    setp.ge.u32 %p6, %r6, %r1;
    @%p6 bra QKVP_SEL_K;
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_q_norm];
    mov.u32 %r23, %r6;            // local head idx
    bra QKVP_COMMON;
QKVP_SEL_K:
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_k_norm];
    sub.u32 %r23, %r6, %r1;       // kvh = ctaid.x - n_heads

QKVP_COMMON:
    mul.lo.u32 %r8, %r23, %r2;    // head_elem_off = local_h * head_dim
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;     // head_base

    // Step 1: Optional per-head RMSNorm if norm_w != 0
    setp.eq.u64 %p2, %rd2, 0;
    @%p2 bra QKVP_ROPE;

    mov.f32 %f4, 0.0;
    mov.u32 %r9, %r7;
QKVP_SS_LOOP:
    setp.ge.u32 %p3, %r9, %r2;
    @%p3 bra QKVP_SS_RED;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f5, [%rd6];
    fma.rn.f32 %f4, %f5, %f5, %f4;
    add.u32 %r9, %r9, 32;
    bra QKVP_SS_LOOP;

QKVP_SS_RED:
    shfl.sync.bfly.b32 %f6, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f6;

    cvt.rn.f32.u32 %f7, %r2;
    div.rn.f32 %f4, %f4, %f7;
    add.f32 %f4, %f4, %f1;
    rsqrt.approx.f32 %f4, %f4;

    mov.u32 %r9, %r7;
QKVP_NORM_LOOP:
    setp.ge.u32 %p3, %r9, %r2;
    @%p3 bra QKVP_NORM_SYNC;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f5, [%rd6];
    ld.global.f32 %f6, [%rd7];
    add.f32 %f6, %f6, %f2;
    mul.f32 %f5, %f5, %f4;
    mul.f32 %f5, %f5, %f6;
    st.global.f32 [%rd6], %f5;
    add.u32 %r9, %r9, 32;
    bra QKVP_NORM_LOOP;

QKVP_NORM_SYNC:
    bar.warp.sync 0xffffffff;

    // Step 2: Optional RoPE if (flags & 1) != 0
QKVP_ROPE:
    and.b32 %r10, %r5, 1;
    setp.eq.u32 %p2, %r10, 0;
    @%p2 bra QKVP_MAYBE_PUSH;

    min.u32 %r11, %r3, %r2;
    shr.u32 %r12, %r11, 1;
    setp.eq.u32 %p2, %r12, 0;
    @%p2 bra QKVP_MAYBE_PUSH;

    and.b32 %r13, %r5, 2;
    setp.ne.u32 %p4, %r13, 0;

    cvt.rn.f32.u32 %f8, %r4;
    cvt.rn.f32.u32 %f9, %r11;
    div.rn.f32 %f10, -2.0, %f9;
    lg2.approx.f32 %f11, %f3;
    mul.f32 %f10, %f10, %f11;

    mov.u32 %r9, %r7;
QKVP_ROPE_LOOP:
    setp.ge.u32 %p3, %r9, %r12;
    @%p3 bra QKVP_ROPE_SYNC;

    cvt.rn.f32.u32 %f12, %r9;
    mul.f32 %f12, %f12, %f10;
    ex2.approx.f32 %f12, %f12;
    mul.f32 %f12, %f8, %f12;
    sin.approx.f32 %f13, %f12;
    cos.approx.f32 %f14, %f12;

    shl.b32 %r14, %r9, 1;
    add.u32 %r15, %r14, 1;
    add.u32 %r16, %r9, %r12;
    selp.u32 %r17, %r9,  %r14, %p4;
    selp.u32 %r18, %r16, %r15, %p4;

    mul.wide.u32 %rd8, %r17, 4; add.u64 %rd8, %rd4, %rd8;
    mul.wide.u32 %rd9, %r18, 4; add.u64 %rd9, %rd4, %rd9;
    ld.global.f32 %f15, [%rd8];
    ld.global.f32 %f16, [%rd9];

    mul.f32 %f17, %f15, %f14;
    neg.f32 %f5, %f13;
    fma.rn.f32 %f17, %f16, %f5, %f17;
    st.global.f32 [%rd8], %f17;

    mul.f32 %f17, %f15, %f13;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    st.global.f32 [%rd9], %f17;

    add.u32 %r9, %r9, 32;
    bra QKVP_ROPE_LOOP;

QKVP_ROPE_SYNC:
    bar.warp.sync 0xffffffff;

    // Step 3: For KV heads only, convert K & V to FP16 and push straight into KV cache slot!
QKVP_MAYBE_PUSH:
    @!%p6 bra QKVP_DONE;

    ld.param.u64 %rd10, [p_v];
    ld.param.u64 %rd11, [p_k_cache];
    ld.param.u64 %rd12, [p_v_cache];
    add.u64 %rd10, %rd10, %rd3;   // v_head_base

    mul.lo.u32 %r14, %r20, %r2;   // kv_dim = n_kv_heads * head_dim
    mul.lo.u32 %r15, %r21, %r14;  // slot * kv_dim
    add.u32 %r15, %r15, %r8;      // slot * kv_dim + kvh * head_dim
    mul.wide.u32 %rd13, %r15, 2;
    add.u64 %rd11, %rd11, %rd13;  // k_cache_head_base
    add.u64 %rd12, %rd12, %rd13;  // v_cache_head_base

    mov.u32 %r9, %r7;
QKVP_PUSH_LOOP:
    setp.ge.u32 %p3, %r9, %r2;
    @%p3 bra QKVP_DONE;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd4, %rd5;  ld.global.f32 %f5, [%rd6];
    add.u64 %rd7, %rd10, %rd5; ld.global.f32 %f6, [%rd7];
    cvt.rn.f16.f32 %h0, %f5;
    cvt.rn.f16.f32 %h1, %f6;
    mul.wide.u32 %rd8, %r9, 2;
    add.u64 %rd14, %rd11, %rd8; st.global.b16 [%rd14], %h0;
    add.u64 %rd15, %rd12, %rd8; st.global.b16 [%rd15], %h1;
    add.u32 %r9, %r9, 32;
    bra QKVP_PUSH_LOOP;

QKVP_DONE:
    ret;
}

"#,
    );

    for spec in GGML_SPECS {
        let body = extract_verified_body(spec.name, spec.tag);
        let (fn_t_params, fn_t_moves, entry_t_params, entry_t_loads, call_t_args) =
            match spec.extra_tables {
                0 => ("", "", "", "", ""),
                1 => (
                    ",\n    .reg .u64 in_t1",
                    "    mov.u64 %rd15, in_t1;\n",
                    ",\n    .param .u64 p_t1",
                    "    ld.param.u64 %rd_t1, [p_t1];\n",
                    ", %rd_t1",
                ),
                2 => (
                    ",\n    .reg .u64 in_t1,\n    .reg .u64 in_t2",
                    "    mov.u64 %rd15, in_t1;\n    mov.u64 %rd16, in_t2;\n",
                    ",\n    .param .u64 p_t1,\n    .param .u64 p_t2",
                    "    ld.param.u64 %rd_t1, [p_t1];\n    ld.param.u64 %rd_t2, [p_t2];\n",
                    ", %rd_t1, %rd_t2",
                ),
                _ => unreachable!(),
            };

        // 1. Device helper function returning lane partial dot product `%f1`
        out.push_str(&format!(
            r#".func (.reg .f32 out_dot) dev_{name}_row_dot(
    .reg .u64 in_row_ptr,
    .reg .u64 in_x_ptr,
    .reg .u32 in_nb,
    .reg .u32 in_lane{fn_t_params}
) {{
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<38>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<22>;

    mov.u64 %rd5, in_row_ptr;
    mov.u64 %rd2, in_x_ptr;
    mov.u32 %r7, in_nb;
    mov.u32 %r5, in_lane;
{fn_t_moves}{body}
{tag}_REDUCE:
    mov.f32 out_dot, %f1;
    ret;
}}

"#,
            name = spec.name,
            tag = spec.tag,
        ));

        // 2. Batched Multi-Expert Gate+Up Kernel: Grid = (ceil(rows/4), K, 2), Block = (128, 1, 1)
        out.push_str(&format!(
            r#".visible .entry gravel_moe_gate_up_{name}(
    .param .u64 p_g0, .param .u64 p_g1, .param .u64 p_g2, .param .u64 p_g3,
    .param .u64 p_g4, .param .u64 p_g5, .param .u64 p_g6, .param .u64 p_g7,
    .param .u64 p_u0, .param .u64 p_u1, .param .u64 p_u2, .param .u64 p_u3,
    .param .u64 p_u4, .param .u64 p_u5, .param .u64 p_u6, .param .u64 p_u7,
    .param .u64 p_x,
    .param .u64 p_g_out,
    .param .u64 p_u_out,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_scale{entry_t_params}
) {{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd_w<9>;
    .reg .b64 %rd_x, %rd_y, %rd_row, %rd_off, %rd_t1, %rd_t2;
    .reg .f32 %f1, %f2, %f_sc;

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp 0..3
    and.b32 %r3, %r1, 31;         // lane 0..31
    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 2;
    add.u32 %r4, %r4, %r2;        // row
    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra MGU_DONE;

    mov.u32 %r6, %ctaid.y;        // expert index e = 0..7
    mov.u32 %r7, %ctaid.z;        // gu: 0 = gate, 1 = up
    setp.ne.u32 %p2, %r7, 0;
    @%p2 bra MGU_LOAD_UP;
    ld.param.u64 %rd_w0, [p_g0]; ld.param.u64 %rd_w1, [p_g1];
    ld.param.u64 %rd_w2, [p_g2]; ld.param.u64 %rd_w3, [p_g3];
    ld.param.u64 %rd_w4, [p_g4]; ld.param.u64 %rd_w5, [p_g5];
    ld.param.u64 %rd_w6, [p_g6]; ld.param.u64 %rd_w7, [p_g7];
    ld.param.u64 %rd_y, [p_g_out];
    bra MGU_SELECT;
MGU_LOAD_UP:
    ld.param.u64 %rd_w0, [p_u0]; ld.param.u64 %rd_w1, [p_u1];
    ld.param.u64 %rd_w2, [p_u2]; ld.param.u64 %rd_w3, [p_u3];
    ld.param.u64 %rd_w4, [p_u4]; ld.param.u64 %rd_w5, [p_u5];
    ld.param.u64 %rd_w6, [p_u6]; ld.param.u64 %rd_w7, [p_u7];
    ld.param.u64 %rd_y, [p_u_out];

MGU_SELECT:
    mov.u64 %rd_w8, %rd_w0;
    setp.eq.u32 %p3, %r6, 1; selp.u64 %rd_w8, %rd_w1, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 2; selp.u64 %rd_w8, %rd_w2, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 3; selp.u64 %rd_w8, %rd_w3, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 4; selp.u64 %rd_w8, %rd_w4, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 5; selp.u64 %rd_w8, %rd_w5, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 6; selp.u64 %rd_w8, %rd_w6, %rd_w8, %p3;
    setp.eq.u32 %p3, %r6, 7; selp.u64 %rd_w8, %rd_w7, %rd_w8, %p3;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %r8, [p_cols];
    ld.param.f32 %f_sc, [p_scale];
{entry_t_loads}    shr.u32 %r9, %r8, 8;          // nb
    mul.lo.u32 %r10, %r9, {block_bytes};
    mul.wide.u32 %rd_off, %r4, %r10;
    add.u64 %rd_row, %rd_w8, %rd_off;

    call (%f1), dev_{name}_row_dot, (%rd_row, %rd_x, %r9, %r3{call_t_args});

    shfl.sync.down.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p3, %r3, 0;
    @%p3 mul.f32 %f1, %f1, %f_sc;
    @%p3 mad.lo.u32 %r11, %r6, %r5, %r4; // e * rows + row
    @%p3 mul.wide.u32 %rd_off, %r11, 4;
    @%p3 add.u64 %rd_y, %rd_y, %rd_off;
    @%p3 st.global.f32 [%rd_y], %f1;

MGU_DONE:
    ret;
}}

"#,
            name = spec.name,
            block_bytes = spec.block_bytes,
        ));

        // 3. Batched Multi-Expert Down + Weighted Accum + Residual Add:
        //    Grid = (ceil(rows/4), 1, 1), Block = (128, 1, 1)
        out.push_str(&format!(
            r#".visible .entry gravel_moe_down_accum_{name}(
    .param .u64 p_d0, .param .u64 p_d1, .param .u64 p_d2, .param .u64 p_d3,
    .param .u64 p_d4, .param .u64 p_d5, .param .u64 p_d6, .param .u64 p_d7,
    .param .f32 p_rw0, .param .f32 p_rw1, .param .f32 p_rw2, .param .f32 p_rw3,
    .param .f32 p_rw4, .param .f32 p_rw5, .param .f32 p_rw6, .param .f32 p_rw7,
    .param .u64 p_x_batch,
    .param .u64 p_accum,
    .param .u64 p_hidden,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_k{entry_t_params}
) {{
    .reg .pred %p<5>;
    .reg .b32 %r<12>;
    .reg .b64 %rd_d<9>;
    .reg .b64 %rd_xb, %rd_acc, %rd_hid, %rd_roff, %rd_row, %rd_x, %rd_off, %rd_t1, %rd_t2;
    .reg .f32 %f_rw<9>;
    .reg .f32 %f_tot, %f_part, %f_tmp, %f_acc, %f_h;

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp 0..3
    and.b32 %r3, %r1, 31;         // lane 0..31
    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 2;
    add.u32 %r4, %r4, %r2;        // row
    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra MDA_DONE;

    ld.param.u64 %rd_d0, [p_d0]; ld.param.u64 %rd_d1, [p_d1];
    ld.param.u64 %rd_d2, [p_d2]; ld.param.u64 %rd_d3, [p_d3];
    ld.param.u64 %rd_d4, [p_d4]; ld.param.u64 %rd_d5, [p_d5];
    ld.param.u64 %rd_d6, [p_d6]; ld.param.u64 %rd_d7, [p_d7];
    ld.param.f32 %f_rw0, [p_rw0]; ld.param.f32 %f_rw1, [p_rw1];
    ld.param.f32 %f_rw2, [p_rw2]; ld.param.f32 %f_rw3, [p_rw3];
    ld.param.f32 %f_rw4, [p_rw4]; ld.param.f32 %f_rw5, [p_rw5];
    ld.param.f32 %f_rw6, [p_rw6]; ld.param.f32 %f_rw7, [p_rw7];

    ld.param.u64 %rd_xb, [p_x_batch];
    ld.param.u64 %rd_acc, [p_accum];
    ld.param.u64 %rd_hid, [p_hidden];
    ld.param.u32 %r6, [p_cols];
    ld.param.u32 %r7, [p_k];
{entry_t_loads}    shr.u32 %r8, %r6, 8;          // nb
    mul.lo.u32 %r9, %r8, {block_bytes};
    mul.wide.u32 %rd_roff, %r4, %r9; // row byte offset

    mov.f32 %f_tot, 0.0;
    mov.u32 %r10, 0;              // e = 0..k
MDA_LOOP:
    setp.ge.u32 %p2, %r10, %r7;
    @%p2 bra MDA_REDUCE;

    mov.u64 %rd_d8, %rd_d0; mov.f32 %f_rw8, %f_rw0;
    setp.eq.u32 %p3, %r10, 1; selp.u64 %rd_d8, %rd_d1, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw1, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 2; selp.u64 %rd_d8, %rd_d2, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw2, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 3; selp.u64 %rd_d8, %rd_d3, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw3, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 4; selp.u64 %rd_d8, %rd_d4, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw4, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 5; selp.u64 %rd_d8, %rd_d5, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw5, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 6; selp.u64 %rd_d8, %rd_d6, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw6, %f_rw8, %p3;
    setp.eq.u32 %p3, %r10, 7; selp.u64 %rd_d8, %rd_d7, %rd_d8, %p3; selp.f32 %f_rw8, %f_rw7, %f_rw8, %p3;

    add.u64 %rd_row, %rd_d8, %rd_roff;
    mul.lo.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd_off, %r11, 4;
    add.u64 %rd_x, %rd_xb, %rd_off;

    call (%f_part), dev_{name}_row_dot, (%rd_row, %rd_x, %r8, %r3{call_t_args});
    fma.rn.f32 %f_tot, %f_part, %f_rw8, %f_tot;

    add.u32 %r10, %r10, 1;
    bra MDA_LOOP;

MDA_REDUCE:
    shfl.sync.down.b32 %f_tmp, %f_tot, 16, 31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_tmp;
    shfl.sync.down.b32 %f_tmp, %f_tot, 8,  31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_tmp;
    shfl.sync.down.b32 %f_tmp, %f_tot, 4,  31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_tmp;
    shfl.sync.down.b32 %f_tmp, %f_tot, 2,  31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_tmp;
    shfl.sync.down.b32 %f_tmp, %f_tot, 1,  31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_tmp;

    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra MDA_DONE;

    mul.wide.u32 %rd_off, %r4, 4;
    setp.ne.u64 %p4, %rd_acc, 0;
    @%p4 add.u64 %rd_acc, %rd_acc, %rd_off;
    @%p4 ld.global.f32 %f_acc, [%rd_acc];
    @%p4 add.f32 %f_tot, %f_tot, %f_acc;

    setp.ne.u64 %p4, %rd_hid, 0;
    @%p4 bra MDA_WRITE_HID;
    st.global.f32 [%rd_acc], %f_tot;
    bra MDA_DONE;

MDA_WRITE_HID:
    add.u64 %rd_hid, %rd_hid, %rd_off;
    ld.global.f32 %f_h, [%rd_hid];
    add.f32 %f_h, %f_h, %f_tot;
    st.global.f32 [%rd_hid], %f_h;

MDA_DONE:
    ret;
}}

.visible .entry gravel_qkv_{name}(
    .param .u64 p_wq,
    .param .u64 p_wk,
    .param .u64 p_wv,
    .param .u64 p_x,
    .param .u64 p_yq,
    .param .u64 p_yk,
    .param .u64 p_yv,
    .param .u32 p_q_rows,
    .param .u32 p_kv_rows,
    .param .u32 p_cols{entry_t_params}
) {{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd_w, %rd_x, %rd_y, %rd_row, %rd_off, %rd_t1, %rd_t2;
    .reg .f32 %f1, %f2;

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp 0..3
    and.b32 %r3, %r1, 31;         // lane 0..31
    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 2;
    add.u32 %r4, %r4, %r2;        // global row g

    ld.param.u32 %r5, [p_q_rows];
    ld.param.u32 %r6, [p_kv_rows];
    add.u32 %r7, %r5, %r6;        // q + kv
    add.u32 %r8, %r7, %r6;        // q + 2*kv
    setp.ge.u32 %p1, %r4, %r8;
    @%p1 bra QKV_DONE;

    setp.lt.u32 %p2, %r4, %r5;
    @%p2 bra QKV_SEL_Q;
    setp.lt.u32 %p3, %r4, %r7;
    @%p3 bra QKV_SEL_K;
    // V
    ld.param.u64 %rd_w, [p_wv];
    ld.param.u64 %rd_y, [p_yv];
    sub.u32 %r9, %r4, %r7;
    bra QKV_RUN;
QKV_SEL_Q:
    ld.param.u64 %rd_w, [p_wq];
    ld.param.u64 %rd_y, [p_yq];
    mov.u32 %r9, %r4;
    bra QKV_RUN;
QKV_SEL_K:
    ld.param.u64 %rd_w, [p_wk];
    ld.param.u64 %rd_y, [p_yk];
    sub.u32 %r9, %r4, %r5;

QKV_RUN:
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %r10, [p_cols];
{entry_t_loads}    shr.u32 %r10, %r10, 8;        // nb
    mul.lo.u32 %r11, %r10, {block_bytes};
    mul.wide.u32 %rd_off, %r9, %r11;
    add.u64 %rd_row, %rd_w, %rd_off;

    call (%f1), dev_{name}_row_dot, (%rd_row, %rd_x, %r10, %r3{call_t_args});

    shfl.sync.down.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p3, %r3, 0;
    @%p3 mul.wide.u32 %rd_off, %r9, 4;
    @%p3 add.u64 %rd_y, %rd_y, %rd_off;
    @%p3 st.global.f32 [%rd_y], %f1;

QKV_DONE:
    ret;
}}

"#,
            name = spec.name,
            block_bytes = spec.block_bytes,
        ));
    }

    out
}
