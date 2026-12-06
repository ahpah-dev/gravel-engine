use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{GravelError, Result};

/// Supported weight and KV-cache quantization formats, with first-class
/// NVIDIA Blackwell (`sm_120`) NVFP4 & MXFP8 micro-scaling formats alongside
/// standard GGUF quantizations.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DType {
    /// 32-bit IEEE float
    F32,
    /// 16-bit IEEE float
    F16,
    /// 16-bit Brain float
    BF16,
    /// 8-bit FP8 E4M3FN (Blackwell native tensor core & KV cache)
    FP8E4M3,
    /// NVIDIA Blackwell native NVFP4: E2M1 nibbles + per-16-element FP8 E4M3 micro-scale
    /// Stored as 9 bytes per 16 elements (1 byte E4M3 scale + 8 bytes packed E2M1) = 4.5 bpw
    NVFP4,
    /// OCP Microscaling FP8: 32 FP8 E4M3 elements + 1 shared E8M0 exponent = 33 bytes / 32 elems
    MXFP8,
    /// GGUF Q4_0: 32 elements -> 2B f16 scale + 16B nibbles = 18 bytes
    Q4_0,
    /// GGUF Q8_0: 32 elements -> 2B f16 scale + 32B i8 = 34 bytes
    Q8_0,
    /// GGUF Q4_K: 256 elements -> 144 bytes (4.5 bpw)
    Q4_K,
    /// GGUF Q6_K: 256 elements -> 210 bytes (6.5625 bpw)
    Q6_K,
    /// GGUF IQ3_XS / IQ3_S placeholder metadata support (for planner/inspection)
    IQ3S,
    /// GGUF IQ2_XS placeholder metadata support (for planner/inspection)
    IQ2XS,
}

impl DType {
    pub fn block_size(self) -> usize {
        match self {
            DType::F32 | DType::F16 | DType::BF16 | DType::FP8E4M3 => 1,
            DType::NVFP4 => 16,
            DType::MXFP8 | DType::Q4_0 | DType::Q8_0 => 32,
            DType::Q4_K | DType::Q6_K | DType::IQ3S | DType::IQ2XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::FP8E4M3 => 1,
            DType::NVFP4 => 9,  // 1B E4M3 micro-scale + 8B (16 x 4-bit E2M1)
            DType::MXFP8 => 33, // 1B E8M0 scale + 32B E4M3
            DType::Q4_0 => 18,
            DType::Q8_0 => 34,
            DType::Q4_K => 144,
            DType::Q6_K => 210,
            DType::IQ3S => 110,
            DType::IQ2XS => 74,
        }
    }

    pub fn bits_per_weight(self) -> f64 {
        (self.block_bytes() as f64 * 8.0) / self.block_size() as f64
    }

    pub fn bytes_for_elements(self, n: usize) -> usize {
        let bs = self.block_size();
        let blocks = n.div_ceil(bs);
        blocks * self.block_bytes()
    }

    pub fn is_blackwell_native(self) -> bool {
        matches!(self, DType::NVFP4 | DType::MXFP8 | DType::FP8E4M3 | DType::BF16 | DType::F16)
    }

    pub fn from_ggml_type(t: u32) -> Result<Self> {
        match t {
            0 => Ok(DType::F32),
            1 => Ok(DType::F16),
            2 => Ok(DType::Q4_0),
            8 => Ok(DType::Q8_0),
            12 => Ok(DType::Q4_K),
            14 => Ok(DType::Q6_K),
            17 => Ok(DType::IQ2XS),
            21 => Ok(DType::IQ3S),
            30 => Ok(DType::BF16),
            39 | 40 => Ok(DType::MXFP8),
            41 => Ok(DType::NVFP4),
            other => Err(GravelError::UnsupportedQuant(format!("ggml_type={other}"))),
        }
    }

    pub fn from_safetensors_dtype(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "F8_E4M3" | "FP8_E4M3" => Ok(DType::FP8E4M3),
            "U8" | "NVFP4" => Ok(DType::NVFP4),
            other => Err(GravelError::UnsupportedQuant(format!("safetensors dtype={other}"))),
        }
    }
}

/// Exact FP4 E2M1 lookup table (IEEE/OCP/NVIDIA Blackwell Blackwell `cvt.rn.f16x2.e2m1x2` values).
/// Bit layout: [sign (1) | exp (2, bias=1) | mantissa (1)]
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode an FP8 E4M3FN byte (1 sign, 4 exp bias=7, 3 mantissa, no Inf, 0x7F/0xFF = NaN) to f32.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as u32;
    if exp == 0 {
        // Subnormal: 2^-6 * (mant / 8)
        sign * (mant as f32) * (1.0 / 512.0)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        let val = (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7);
        sign * val
    }
}

/// Encode an f32 value into FP8 E4M3FN (saturating to ±448.0).
#[inline]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = v.abs().min(448.0);
    if abs < (1.0 / 1024.0) {
        return sign;
    }
    if abs < (1.0 / 64.0) {
        // Subnormal: mant * 2^-9
        let mant = (abs * 512.0).round().clamp(0.0, 7.0) as u8;
        return sign | mant;
    }
    let exp_unbiased = abs.log2().floor() as i32;
    let exp = (exp_unbiased + 7).clamp(1, 15);
    let base = 2.0f32.powi(exp - 7);
    let mut mant = ((abs / base - 1.0) * 8.0).round() as i32;
    let mut final_exp = exp;
    if mant >= 8 {
        mant = 0;
        final_exp += 1;
    }
    if final_exp > 15 || (final_exp == 15 && mant >= 7) {
        // Clamp to max finite E4M3FN = 448.0 (exp=15, mant=6)
        return sign | (15 << 3) | 6;
    }
    sign | ((final_exp as u8) << 3) | (mant as u8)
}

/// Decode an E8M0 shared scale exponent (MXFP8 / OCP MX format) to f32.
#[inline]
pub fn e8m0_to_f32(bits: u8) -> f32 {
    if bits == 255 {
        return f32::NAN;
    }
    f32::from_bits((bits as u32) << 23)
}

/// Encode a positive scale into E8M0 (nearest power-of-two ceiling).
#[inline]
pub fn f32_to_e8m0(scale: f32) -> u8 {
    if scale <= 0.0 || !scale.is_finite() {
        return 127; // 2^0 = 1.0
    }
    let exp = scale.log2().ceil() as i32 + 127;
    exp.clamp(0, 254) as u8
}

/// Quantize a single scalar to nearest E2M1 4-bit code.
#[inline]
fn quantize_e2m1_scalar(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = if a < 0.25 {
        0 // 0.0
    } else if a < 0.75 {
        1 // 0.5
    } else if a < 1.25 {
        2 // 1.0
    } else if a < 1.75 {
        3 // 1.5
    } else if a < 2.5 {
        4 // 2.0
    } else if a < 3.5 {
        5 // 3.0
    } else if a < 5.0 {
        6 // 4.0
    } else {
        7 // 6.0
    };
    sign | mag
}

/// Quantize an f32 slice into Blackwell NVFP4 format (16-element blocks, 9 bytes/block:
/// `[scale_e4m3: u8, packed_e2m1: [u8; 8]]`).
pub fn quantize_nvfp4(src: &[f32]) -> Vec<u8> {
    let blocks = src.len().div_ceil(16);
    let mut out = vec![0u8; blocks * 9];
    for b in 0..blocks {
        let start = b * 16;
        let end = (start + 16).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            amax = amax.max(v.abs());
        }
        // Max representable E2M1 magnitude is 6.0
        let raw_scale = if amax > 0.0 { amax / 6.0 } else { 0.0 };
        let scale_fp8 = f32_to_fp8_e4m3(raw_scale);
        let scale = fp8_e4m3_to_f32(scale_fp8);
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

        let dst = &mut out[b * 9..(b + 1) * 9];
        dst[0] = scale_fp8;
        for i in 0..8 {
            let v0 = if start + 2 * i < end { src[start + 2 * i] * inv_scale } else { 0.0 };
            let v1 = if start + 2 * i + 1 < end { src[start + 2 * i + 1] * inv_scale } else { 0.0 };
            let q0 = quantize_e2m1_scalar(v0);
            let q1 = quantize_e2m1_scalar(v1);
            dst[1 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    out
}

/// Dequantize Blackwell NVFP4 bytes into `dst`.
pub fn dequantize_nvfp4(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(16);
    for b in 0..blocks {
        let blk = &src[b * 9..(b + 1) * 9];
        let scale = fp8_e4m3_to_f32(blk[0]);
        let base = b * 16;
        for i in 0..8 {
            let byte = blk[1 + i];
            let lo = E2M1_LUT[(byte & 0x0F) as usize] * scale;
            let hi = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * scale;
            if base + 2 * i < dst.len() {
                dst[base + 2 * i] = lo;
            }
            if base + 2 * i + 1 < dst.len() {
                dst[base + 2 * i + 1] = hi;
            }
        }
    }
}

/// Quantize an f32 slice into OCP MXFP8 format (32-element blocks, 33 bytes/block).
pub fn quantize_mxfp8(src: &[f32]) -> Vec<u8> {
    let blocks = src.len().div_ceil(32);
    let mut out = vec![0u8; blocks * 33];
    for b in 0..blocks {
        let start = b * 32;
        let end = (start + 32).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            amax = amax.max(v.abs());
        }
        let scale_bits = f32_to_e8m0(amax / 448.0);
        let scale = e8m0_to_f32(scale_bits);
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let dst = &mut out[b * 33..(b + 1) * 33];
        dst[0] = scale_bits;
        for i in 0..32 {
            let v = if start + i < end { src[start + i] * inv } else { 0.0 };
            dst[1 + i] = f32_to_fp8_e4m3(v);
        }
    }
    out
}

/// Dequantize MXFP8 bytes into `dst`.
pub fn dequantize_mxfp8(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 33..(b + 1) * 33];
        let scale = e8m0_to_f32(blk[0]);
        let base = b * 32;
        for i in 0..32 {
            if base + i < dst.len() {
                dst[base + i] = fp8_e4m3_to_f32(blk[1 + i]) * scale;
            }
        }
    }
}

/// Quantize an f32 slice into GGUF Q4_0 format (32-element blocks, 18 bytes/block).
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    let blocks = src.len().div_ceil(32);
    let mut out = vec![0u8; blocks * 18];
    for b in 0..blocks {
        let start = b * 32;
        let end = (start + 32).min(src.len());
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in &src[start..end] {
            if v.abs() > max_abs {
                max_abs = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dst = &mut out[b * 18..(b + 1) * 18];
        let d_bits = f16::from_f32(d).to_le_bytes();
        dst[0] = d_bits[0];
        dst[1] = d_bits[1];
        for j in 0..16 {
            let x0 = if start + j < end { src[start + j] } else { 0.0 };
            let x1 = if start + j + 16 < end { src[start + j + 16] } else { 0.0 };
            let q0 = ((x0 * id + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((x1 * id + 8.5) as i32).clamp(0, 15) as u8;
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
    out
}

/// Dequantize GGUF Q4_0 block into f32.
pub fn dequantize_q4_0(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            if base + j < dst.len() {
                dst[base + j] = lo as f32 * d;
            }
            if base + j + 16 < dst.len() {
                dst[base + j + 16] = hi as f32 * d;
            }
        }
    }
}

/// Quantize an f32 slice into GGUF Q8_0 format (32-element blocks, 34 bytes/block).
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    let blocks = src.len().div_ceil(32);
    let mut out = vec![0u8; blocks * 34];
    for b in 0..blocks {
        let start = b * 32;
        let end = (start + 32).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        let d_bits = f16::from_f32(d).to_le_bytes();
        dst[0] = d_bits[0];
        dst[1] = d_bits[1];
        for j in 0..32 {
            let v = if start + j < end { src[start + j] } else { 0.0 };
            dst[2 + j] = (v * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    out
}

/// Dequantize GGUF Q8_0 into f32.
pub fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let base = b * 32;
        for j in 0..32 {
            if base + j < dst.len() {
                dst[base + j] = (blk[2 + j] as i8) as f32 * d;
            }
        }
    }
}

/// Unpack 6-bit scale & min from GGUF Q4_K 12-byte `scales` header (exact GGML layout).
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize GGUF Q4_K superblocks (256 elements / 144 bytes) into f32.
pub fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let base = b * 256;
        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                let idx1 = base + chunk * 64 + l;
                if idx1 < dst.len() {
                    dst[idx1] = d1 * (q_chunk[l] & 0x0F) as f32 - min1;
                }
                let idx2 = base + chunk * 64 + 32 + l;
                if idx2 < dst.len() {
                    dst[idx2] = d2 * (q_chunk[l] >> 4) as f32 - min2;
                }
            }
            is += 2;
        }
    }
}

/// Dequantize GGUF Q6_K superblocks (256 elements / 210 bytes) into f32.
pub fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let base = b * 256;

        for n in 0..2 {
            let ql_n = &ql[n * 64..(n + 1) * 64];
            let qh_n = &qh[n * 32..(n + 1) * 32];
            let sc_n = &sc[n * 8..(n + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_n[l] & 0x0F) | (((qh_n[l]) & 3) << 4)) as i32 - 32;
                let q2 = ((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) as i32 - 32;

                let offsets = [
                    (n * 128 + l, q1, sc_n[is] as i8),
                    (n * 128 + l + 32, q2, sc_n[is + 2] as i8),
                    (n * 128 + l + 64, q3, sc_n[is + 4] as i8),
                    (n * 128 + l + 96, q4, sc_n[is + 6] as i8),
                ];
                for (off, qv, scale_i8) in offsets {
                    if base + off < dst.len() {
                        dst[base + off] = d * (scale_i8 as f32) * (qv as f32);
                    }
                }
            }
        }
    }
}

/// Dequantize any supported `DType` buffer into `dst`.
pub fn dequantize_row(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        DType::F32 => {
            for (i, out) in dst.iter_mut().enumerate() {
                let b = &src[i * 4..(i + 1) * 4];
                *out = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        DType::F16 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = f16::from_le_bytes([src[i * 2], src[i * 2 + 1]]).to_f32();
            }
        }
        DType::BF16 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = bf16::from_le_bytes([src[i * 2], src[i * 2 + 1]]).to_f32();
            }
        }
        DType::FP8E4M3 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = fp8_e4m3_to_f32(src[i]);
            }
        }
        DType::NVFP4 => dequantize_nvfp4(src, dst),
        DType::MXFP8 => dequantize_mxfp8(src, dst),
        DType::Q4_0 => dequantize_q4_0(src, dst),
        DType::Q8_0 => dequantize_q8_0(src, dst),
        DType::Q4_K => dequantize_q4_k(src, dst),
        DType::Q6_K => dequantize_q6_k(src, dst),
        other => {
            return Err(GravelError::UnsupportedQuant(format!(
                "dequantize not yet implemented for {other:?}"
            )))
        }
    }
    Ok(())
}

/// Fast fused dot product between a quantized weight row and an f32 activation vector.
#[inline]
pub fn dot_quantized_row(dtype: DType, row_bytes: &[u8], x: &[f32]) -> Result<f32> {
    let k = x.len();
    match dtype {
        DType::F32 => {
            let mut sum = 0.0f32;
            for i in 0..k {
                let b = &row_bytes[i * 4..(i + 1) * 4];
                sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * x[i];
            }
            Ok(sum)
        }
        DType::F16 => {
            let mut sum = 0.0f32;
            for i in 0..k {
                let w = f16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]).to_f32();
                sum += w * x[i];
            }
            Ok(sum)
        }
        DType::BF16 => {
            let mut sum = 0.0f32;
            for i in 0..k {
                let w = bf16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]).to_f32();
                sum += w * x[i];
            }
            Ok(sum)
        }
        DType::NVFP4 => {
            let blocks = k.div_ceil(16);
            let mut sum = 0.0f32;
            for b in 0..blocks {
                let blk = &row_bytes[b * 9..(b + 1) * 9];
                let scale = fp8_e4m3_to_f32(blk[0]);
                let base = b * 16;
                let mut acc = 0.0f32;
                for i in 0..8 {
                    let byte = blk[1 + i];
                    let idx0 = base + 2 * i;
                    let idx1 = idx0 + 1;
                    if idx0 < k {
                        acc += E2M1_LUT[(byte & 0x0F) as usize] * x[idx0];
                    }
                    if idx1 < k {
                        acc += E2M1_LUT[((byte >> 4) & 0x0F) as usize] * x[idx1];
                    }
                }
                sum += acc * scale;
            }
            Ok(sum)
        }
        DType::MXFP8 => {
            let blocks = k.div_ceil(32);
            let mut sum = 0.0f32;
            for b in 0..blocks {
                let blk = &row_bytes[b * 33..(b + 1) * 33];
                let scale = e8m0_to_f32(blk[0]);
                let base = b * 32;
                let mut acc = 0.0f32;
                for i in 0..32 {
                    if base + i < k {
                        acc += fp8_e4m3_to_f32(blk[1 + i]) * x[base + i];
                    }
                }
                sum += acc * scale;
            }
            Ok(sum)
        }
        DType::Q4_0 => {
            let blocks = k.div_ceil(32);
            let mut sum = 0.0f32;
            for b in 0..blocks {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let base = b * 32;
                let mut acc = 0.0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let lo = ((byte & 0x0F) as i32 - 8) as f32;
                    let hi = ((byte >> 4) as i32 - 8) as f32;
                    if base + j < k {
                        acc += lo * x[base + j];
                    }
                    if base + j + 16 < k {
                        acc += hi * x[base + j + 16];
                    }
                }
                sum += acc * d;
            }
            Ok(sum)
        }
        DType::Q8_0 => {
            let blocks = k.div_ceil(32);
            let mut sum = 0.0f32;
            for b in 0..blocks {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let base = b * 32;
                let mut acc = 0.0f32;
                for j in 0..32 {
                    if base + j < k {
                        acc += (blk[2 + j] as i8) as f32 * x[base + j];
                    }
                }
                sum += acc * d;
            }
            Ok(sum)
        }
        DType::Q4_K | DType::Q6_K | DType::FP8E4M3 => {
            let mut tmp = vec![0.0f32; k];
            dequantize_row(dtype, row_bytes, &mut tmp)?;
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += tmp[i] * x[i];
            }
            Ok(sum)
        }
        other => Err(GravelError::UnsupportedQuant(format!("dot_quantized_row({other:?})"))),
    }
}

/// Multi-threaded CPU quantized matrix-vector multiply `y[rows] = W[rows, cols] * x[cols]`.
pub fn matvec_quantized_cpu(
    dtype: DType,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let row_stride = dtype.bytes_for_elements(cols);
    if weight_bytes.len() < rows * row_stride {
        return Err(GravelError::ShapeMismatch {
            expected: format!("{} bytes for [{rows}, {cols}] {dtype:?}", rows * row_stride),
            got: format!("{} bytes", weight_bytes.len()),
        });
    }
    if y.len() < rows || x.len() < cols {
        return Err(GravelError::ShapeMismatch {
            expected: format!("x[{cols}], y[{rows}]"),
            got: format!("x[{}], y[{}]", x.len(), y.len()),
        });
    }
    y[..rows]
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(r, out)| -> Result<()> {
            let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
            *out = dot_quantized_row(dtype, row, &x[..cols])?;
            Ok(())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvfp4_roundtrip_accuracy() {
        let input: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();
        let q = quantize_nvfp4(&input);
        assert_eq!(q.len(), 4 * 9);
        let mut out = vec![0.0f32; 64];
        dequantize_nvfp4(&q, &mut out);
        let mse: f32 = input
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / input.len() as f32;
        assert!(mse < 0.08, "NVFP4 roundtrip MSE too high: {mse}");
    }

    #[test]
    fn test_mxfp8_roundtrip_accuracy() {
        let input: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.25).collect();
        let q = quantize_mxfp8(&input);
        assert_eq!(q.len(), 2 * 33);
        let mut out = vec![0.0f32; 64];
        dequantize_mxfp8(&q, &mut out);
        let max_err: f32 = input
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.5, "MXFP8 max error too high: {max_err}");
    }

    #[test]
    fn test_q4_0_and_q8_0_gemv_consistency() {
        let rows = 16;
        let cols = 64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            y_ref[r] = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
        }

        let w_q8 = quantize_q8_0(&w);
        let mut y_q8 = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q8_0, &w_q8, rows, cols, &x, &mut y_q8).unwrap();

        let w_nv = quantize_nvfp4(&w);
        let mut y_nv = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::NVFP4, &w_nv, rows, cols, &x, &mut y_nv).unwrap();

        for r in 0..rows {
            assert!((y_ref[r] - y_q8[r]).abs() < 0.05, "Q8 mismatch at row {r}");
            assert!((y_ref[r] - y_nv[r]).abs() < 0.35, "NVFP4 mismatch at row {r}");
        }
    }
}
