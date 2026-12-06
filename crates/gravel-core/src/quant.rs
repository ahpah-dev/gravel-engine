use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{GravelError, Result};
use crate::iq_tables::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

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
    /// GGUF Q4_1: 32 elements -> 2B f16 d + 2B f16 m + 16B nibbles = 20 bytes
    Q4_1,
    /// GGUF Q5_0: 32 elements -> 2B f16 d + 4B qh + 16B qs = 22 bytes
    Q5_0,
    /// GGUF Q5_1: 32 elements -> 2B f16 d + 2B f16 m + 4B qh + 16B qs = 24 bytes
    Q5_1,
    /// GGUF Q8_0: 32 elements -> 2B f16 scale + 32B i8 = 34 bytes
    Q8_0,
    /// GGUF Q2_K: 256 elements -> 84 bytes
    Q2_K,
    /// GGUF Q3_K: 256 elements -> 110 bytes
    Q3_K,
    /// GGUF Q4_K: 256 elements -> 144 bytes (4.5 bpw)
    Q4_K,
    /// GGUF Q5_K: 256 elements -> 176 bytes (5.5 bpw)
    Q5_K,
    /// GGUF Q6_K: 256 elements -> 210 bytes (6.5625 bpw)
    Q6_K,
    /// GGUF IQ2_XXS: 256 elements -> 66 bytes (2.0625 bpw)
    IQ2XXS,
    /// GGUF IQ2_XS: 256 elements -> 74 bytes (2.3125 bpw)
    IQ2XS,
    /// GGUF IQ2_S: 256 elements -> 82 bytes (2.5625 bpw)
    IQ2S,
    /// GGUF IQ3_XXS: 256 elements -> 98 bytes (3.0625 bpw)
    IQ3XXS,
    /// GGUF IQ3_S: 256 elements -> 110 bytes (3.4375 bpw)
    IQ3S,
    /// GGUF IQ1_S: 256 elements -> 50 bytes (1.5625 bpw)
    IQ1S,
    /// GGUF IQ1_M: 256 elements -> 56 bytes (1.75 bpw)
    IQ1M,
    /// GGUF IQ4_NL: 32 elements -> 18 bytes (4.5 bpw)
    IQ4NL,
    /// GGUF IQ4_XS: 256 elements -> 136 bytes (4.25 bpw)
    IQ4XS,
}

impl DType {
    pub fn block_size(self) -> usize {
        match self {
            DType::F32 | DType::F16 | DType::BF16 | DType::FP8E4M3 => 1,
            DType::NVFP4 => 16,
            DType::MXFP8
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::IQ4NL => 32,
            DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ2S
            | DType::IQ3XXS
            | DType::IQ3S
            | DType::IQ1S
            | DType::IQ1M
            | DType::IQ4XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::FP8E4M3 => 1,
            DType::NVFP4 => 9,   // 1B E4M3 micro-scale + 8B (16 x 4-bit E2M1)
            DType::MXFP8 => 33,  // 1B E8M0 scale + 32B E4M3
            DType::Q4_0 => 18,
            DType::Q4_1 => 20,
            DType::Q5_0 => 22,
            DType::Q5_1 => 24,
            DType::Q8_0 => 34,
            DType::Q2_K => 84,
            DType::Q3_K => 110,
            DType::Q4_K => 144,
            DType::Q5_K => 176,
            DType::Q6_K => 210,
            DType::IQ2XXS => 66,
            DType::IQ2XS => 74,
            DType::IQ2S => 82,
            DType::IQ3XXS => 98,
            DType::IQ3S => 110,
            DType::IQ1S => 50,
            DType::IQ1M => 56,
            DType::IQ4NL => 18,
            DType::IQ4XS => 136,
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
            3 => Ok(DType::Q4_1),
            6 => Ok(DType::Q5_0),
            7 => Ok(DType::Q5_1),
            8 => Ok(DType::Q8_0),
            10 => Ok(DType::Q2_K),
            11 => Ok(DType::Q3_K),
            12 => Ok(DType::Q4_K),
            13 => Ok(DType::Q5_K),
            14 => Ok(DType::Q6_K),
            16 => Ok(DType::IQ2XXS),
            17 => Ok(DType::IQ2XS),
            18 => Ok(DType::IQ3XXS),
            19 => Ok(DType::IQ1S),
            20 => Ok(DType::IQ4NL),
            21 => Ok(DType::IQ3S),
            22 => Ok(DType::IQ2S),
            23 => Ok(DType::IQ4XS),
            29 => Ok(DType::IQ1M),
            30 => Ok(DType::BF16),
            38 => Ok(DType::FP8E4M3),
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

/// Precomputed 256-entry FP8 E4M3FN -> f32 lookup table (1 sign, 4 exp bias=7, 3 mantissa,
/// no Inf, 0x7F/0xFF = NaN) for O(1) branch-free decoding inside attention and dequant loops.
pub const FP8_E4M3_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let bits = i as u8;
        let sign_bit = ((bits & 0x80) as u32) << 24;
        let exp = ((bits >> 3) & 0x0F) as u32;
        let mant = (bits & 0x07) as u32;
        lut[i] = if exp == 0 {
            // Subnormal: ±(mant / 512.0), preserving signed zero for mant == 0
            let mag = (mant as f32) * (1.0 / 512.0);
            if sign_bit != 0 { -mag } else { mag }
        } else if exp == 15 && mant == 7 {
            f32::NAN
        } else {
            // Exact IEEE-754 f32 bit construction:
            // exponent = (exp - 7) + 127 = exp + 120; 3-bit mantissa placed in bits [22..20]
            f32::from_bits(sign_bit | ((exp + 120) << 23) | (mant << 20))
        };
        i += 1;
    }
    lut
};

/// Decode an FP8 E4M3FN byte (1 sign, 4 exp bias=7, 3 mantissa, no Inf, 0x7F/0xFF = NaN) to f32
/// via O(1) lookup in `FP8_E4M3_LUT`.
#[inline(always)]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    FP8_E4M3_LUT[bits as usize]
}

/// Encode an f32 value into FP8 E4M3FN (saturating to ±448.0) using fast IEEE-754 bit extraction.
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
    let fbits = abs.to_bits();
    let exp_unbiased = ((fbits >> 23) & 0xFF) as i32 - 127;
    let exp = (exp_unbiased + 7).clamp(1, 15);
    // Exact 2^(exp - 7) via IEEE-754 exponent bits (no powi/log2 calls!)
    let base = f32::from_bits(((exp + 120) as u32) << 23);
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

/// Quantize an f32 slice into Blackwell NVFP4 format directly into `out` (zero allocation!).
/// `out` must have length at least `src.len().div_ceil(16) * 9`.
pub fn quantize_nvfp4_scaled_into(src: &[f32], tensor_scale: f32, out: &mut [u8]) {
    let inv_tensor = if tensor_scale > 0.0 && tensor_scale.is_finite() {
        1.0 / tensor_scale
    } else {
        1.0
    };
    let blocks = src.len().div_ceil(16);
    let full_blocks = src.len() / 16;

    // Fast path for complete 16-element blocks (eliminates inner bounds checks)
    for b in 0..full_blocks {
        let blk_src = &src[b * 16..(b + 1) * 16];
        let mut amax = 0.0f32;
        for &v in blk_src {
            amax = amax.max(v.abs());
        }
        let raw_scale = if amax > 0.0 {
            (amax * inv_tensor) / 6.0
        } else {
            0.0
        };
        let scale_fp8 = f32_to_fp8_e4m3(raw_scale);
        let scale = FP8_E4M3_LUT[scale_fp8 as usize];
        let inv_scale = if scale > 0.0 { inv_tensor / scale } else { 0.0 };

        let dst = &mut out[b * 9..(b + 1) * 9];
        dst[0] = scale_fp8;
        for i in 0..8 {
            let q0 = quantize_e2m1_scalar(blk_src[2 * i] * inv_scale);
            let q1 = quantize_e2m1_scalar(blk_src[2 * i + 1] * inv_scale);
            dst[1 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }

    // Remainder partial block (when src.len() is not a multiple of 16)
    for b in full_blocks..blocks {
        let start = b * 16;
        let end = (start + 16).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            amax = amax.max(v.abs());
        }
        let raw_scale = if amax > 0.0 {
            (amax * inv_tensor) / 6.0
        } else {
            0.0
        };
        let scale_fp8 = f32_to_fp8_e4m3(raw_scale);
        let scale = FP8_E4M3_LUT[scale_fp8 as usize];
        let inv_scale = if scale > 0.0 { inv_tensor / scale } else { 0.0 };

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
}

/// Quantize an f32 slice into Blackwell NVFP4 format (16-element blocks, 9 bytes/block:
/// `[scale_e4m3: u8, packed_e2m1: [u8; 8]]`) with an explicit per-tensor FP32 global scale
/// (NVIDIA Blackwell two-level NVFP4 micro-scaling, preventing FP8 E4M3 underflow on small weights).
pub fn quantize_nvfp4_scaled(src: &[f32], tensor_scale: f32) -> Vec<u8> {
    let blocks = src.len().div_ceil(16);
    let mut out = vec![0u8; blocks * 9];
    quantize_nvfp4_scaled_into(src, tensor_scale, &mut out);
    out
}

/// Quantize an f32 slice into Blackwell NVFP4 format (unit tensor scale = 1.0).
pub fn quantize_nvfp4(src: &[f32]) -> Vec<u8> {
    quantize_nvfp4_scaled(src, 1.0)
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

/// Quantize an f32 slice into GGUF Q8_0 format directly into `out` (zero allocation!).
/// `out` must have length at least `src.len().div_ceil(32) * 34`.
pub fn quantize_q8_0_scaled_into(src: &[f32], tensor_scale: f32, out: &mut [u8]) {
    let inv_tensor = if tensor_scale > 0.0 && tensor_scale.is_finite() {
        1.0 / tensor_scale
    } else {
        1.0
    };
    let blocks = src.len().div_ceil(32);
    let full_blocks = src.len() / 32;
    for b in 0..full_blocks {
        let blk_src = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk_src {
            amax = amax.max(v.abs());
        }
        let d = (amax * inv_tensor) / 127.0;
        let id = if d != 0.0 { inv_tensor / d } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        let d_bits = f16::from_f32(d).to_le_bytes();
        dst[0] = d_bits[0];
        dst[1] = d_bits[1];
        for j in 0..32 {
            dst[2 + j] = (blk_src[j] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    for b in full_blocks..blocks {
        let start = b * 32;
        let end = (start + 32).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            amax = amax.max(v.abs());
        }
        let d = (amax * inv_tensor) / 127.0;
        let id = if d != 0.0 { inv_tensor / d } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        let d_bits = f16::from_f32(d).to_le_bytes();
        dst[0] = d_bits[0];
        dst[1] = d_bits[1];
        for j in 0..32 {
            let v = if start + j < end { src[start + j] } else { 0.0 };
            dst[2 + j] = (v * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Quantize an f32 slice into GGUF Q8_0 format (32-element blocks, 34 bytes/block)
/// with an optional global FP32 tensor scale so tiny weights stay in normal FP16 range.
pub fn quantize_q8_0_scaled(src: &[f32], tensor_scale: f32) -> Vec<u8> {
    let blocks = src.len().div_ceil(32);
    let mut out = vec![0u8; blocks * 34];
    quantize_q8_0_scaled_into(src, tensor_scale, &mut out);
    out
}

/// Quantize an f32 slice into GGUF Q8_0 format (unit tensor scale = 1.0).
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    quantize_q8_0_scaled(src, 1.0)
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

/// Dequantize GGUF Q4_1 (32 elems / 20 bytes).
pub fn dequantize_q4_1(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[4 + j];
            if base + j < dst.len() {
                dst[base + j] = (byte & 0x0F) as f32 * d + m;
            }
            if base + j + 16 < dst.len() {
                dst[base + j + 16] = (byte >> 4) as f32 * d + m;
            }
        }
    }
}

/// Dequantize GGUF Q5_0 (32 elems / 22 bytes).
pub fn dequantize_q5_0(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[6 + j];
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let x0 = ((byte & 0x0F) as i32 | xh0) - 16;
            let x1 = ((byte >> 4) as i32 | xh1) - 16;
            if base + j < dst.len() {
                dst[base + j] = x0 as f32 * d;
            }
            if base + j + 16 < dst.len() {
                dst[base + j + 16] = x1 as f32 * d;
            }
        }
    }
}

/// Dequantize GGUF Q5_1 (32 elems / 24 bytes).
pub fn dequantize_q5_1(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 24..(b + 1) * 24];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[8 + j];
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let x0 = (byte & 0x0F) as i32 | xh0;
            let x1 = (byte >> 4) as i32 | xh1;
            if base + j < dst.len() {
                dst[base + j] = x0 as f32 * d + m;
            }
            if base + j + 16 < dst.len() {
                dst[base + j + 16] = x1 as f32 * d + m;
            }
        }
    }
}

/// Dequantize GGUF Q2_K (256 elems / 84 bytes).
pub fn dequantize_q2_k(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    let full_blocks = dst.len() / 256;
    for b in 0..full_blocks {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let min = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        let out_blk = &mut dst[b * 256..(b + 1) * 256];
        let mut out_idx = 0usize;
        let mut is = 0usize;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * (sc1 & 0x0F) as f32;
                let ml1 = min * (sc1 >> 4) as f32;
                for l in 0..16 {
                    out_blk[out_idx + l] = dl1 * (((q[l] >> shift) & 3) as f32) - ml1;
                }
                out_idx += 16;
                let sc2 = scales[is];
                is += 1;
                let dl2 = d * (sc2 & 0x0F) as f32;
                let ml2 = min * (sc2 >> 4) as f32;
                for l in 0..16 {
                    out_blk[out_idx + l] = dl2 * (((q[l + 16] >> shift) & 3) as f32) - ml2;
                }
                out_idx += 16;
            }
        }
    }
    for b in full_blocks..blocks {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let min = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        let mut out_idx = b * 256;
        let mut is = 0usize;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * (sc1 & 0x0F) as f32;
                let ml1 = min * (sc1 >> 4) as f32;
                for l in 0..16 {
                    if out_idx < dst.len() {
                        dst[out_idx] = dl1 * (((q[l] >> shift) & 3) as f32) - ml1;
                    }
                    out_idx += 1;
                }
                let sc2 = scales[is];
                is += 1;
                let dl2 = d * (sc2 & 0x0F) as f32;
                let ml2 = min * (sc2 >> 4) as f32;
                for l in 0..16 {
                    if out_idx < dst.len() {
                        dst[out_idx] = dl2 * (((q[l + 16] >> shift) & 3) as f32) - ml2;
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF Q3_K (256 elems / 110 bytes).
pub fn dequantize_q3_k(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for b in 0..blocks {
        let blk = &src[b * 110..(b + 1) * 110];
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let sc_raw = &blk[96..108];
        let d_all = f16::from_le_bytes([blk[108], blk[109]]).to_f32();

        let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
        let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
        let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
        let aux = [
            (a0 & KMASK2) | ((tmp & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i8; 16];
        for k in 0..4 {
            let bytes = aux[k].to_le_bytes();
            for j in 0..4 {
                scales[k * 4 + j] = bytes[j] as i8;
            }
        }

        let mut out_idx = b * 256;
        let mut is = 0usize;
        let mut m = 1u8;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let dl1 = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                    if out_idx < dst.len() {
                        dst[out_idx] = dl1 * qv as f32;
                    }
                    out_idx += 1;
                }
                let dl2 = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    if out_idx < dst.len() {
                        dst[out_idx] = dl2 * qv as f32;
                    }
                    out_idx += 1;
                }
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Dequantize GGUF Q5_K (256 elems / 176 bytes).
pub fn dequantize_q5_k(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut out_idx = b * 256;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                let qv = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                if out_idx < dst.len() {
                    dst[out_idx] = d1 * qv as f32 - min1;
                }
                out_idx += 1;
            }
            for l in 0..32 {
                let qv = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                if out_idx < dst.len() {
                    dst[out_idx] = d2 * qv as f32 - min2;
                }
                out_idx += 1;
            }
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
}

/// Dequantize GGUF IQ2_XXS (256 elems / 66 bytes).
pub fn dequantize_iq2_xxs(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 66..(b + 1) * 66];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..66];
        let mut out_idx = b * 256;
        for ib32 in 0..8 {
            let off = ib32 * 8;
            let aux8 = &qs[off..off + 4];
            let aux32_1 = u32::from_le_bytes([qs[off + 4], qs[off + 5], qs[off + 6], qs[off + 7]]);
            let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    if out_idx < dst.len() {
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx] = db * grid[j] as f32 * s;
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF IQ2_XS (256 elems / 74 bytes).
pub fn dequantize_iq2_xs(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 74..(b + 1) * 74];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        let mut out_idx = b * 256;
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let qoff = (4 * ib32 + l) * 2;
                let q16 = u16::from_le_bytes([qs[qoff], qs[qoff + 1]]);
                let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    if out_idx < dst.len() {
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx] = dl * grid[j] as f32 * s;
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF IQ2_S (256 elems / 82 bytes).
pub fn dequantize_iq2_s(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 82..(b + 1) * 82];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs_all = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut out_idx = b * 256;
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            let qs = &qs_all[ib32 * 4..ib32 * 4 + 4];
            let signs = &signs_all[ib32 * 4..ib32 * 4 + 4];
            for l in 0..4 {
                let dl = db[l / 2];
                let idx = (qs[l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    if out_idx < dst.len() {
                        let s = if (signs[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx] = dl * grid[j] as f32 * s;
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF IQ3_XXS (256 elems / 98 bytes).
pub fn dequantize_iq3_xxs(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 98..(b + 1) * 98];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs_all = &blk[2..66];
        let sc_signs = &blk[66..98];
        let mut out_idx = b * 256;
        for ib32 in 0..8 {
            let off = ib32 * 4;
            let aux32 = u32::from_le_bytes([sc_signs[off], sc_signs[off + 1], sc_signs[off + 2], sc_signs[off + 3]]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    if out_idx + j < dst.len() {
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j] = db * g1[j] as f32 * s;
                    }
                    if out_idx + j + 4 < dst.len() {
                        let s = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j + 4] = db * g2[j] as f32 * s;
                    }
                }
                out_idx += 8;
            }
        }
    }
}

/// Dequantize GGUF IQ3_S (256 elems / 110 bytes).
pub fn dequantize_iq3_s(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 110..(b + 1) * 110];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs_all = &blk[2..66];
        let qh_all = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];
        let mut out_idx = b * 256;
        for pair in 0..4 {
            let db1 = d * (1 + 2 * (scales[pair] & 0x0F) as i32) as f32;
            let db2 = d * (1 + 2 * (scales[pair] >> 4) as i32) as f32;
            let qs1 = &qs_all[pair * 16..pair * 16 + 8];
            let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
            let s1 = &signs_all[pair * 8..pair * 8 + 4];
            let s2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
            let qh0 = qh_all[pair * 2] as usize;
            let qh1 = qh_all[pair * 2 + 1] as usize;

            for l in 0..4 {
                let g1 = IQ3S_GRID[(qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256)].to_le_bytes();
                let g2 = IQ3S_GRID[(qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256)].to_le_bytes();
                for j in 0..4 {
                    if out_idx + j < dst.len() {
                        let sg = if (s1[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j] = db1 * g1[j] as f32 * sg;
                    }
                    if out_idx + j + 4 < dst.len() {
                        let sg = if (s1[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j + 4] = db1 * g2[j] as f32 * sg;
                    }
                }
                out_idx += 8;
            }
            for l in 0..4 {
                let g1 = IQ3S_GRID[(qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256)].to_le_bytes();
                let g2 = IQ3S_GRID[(qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256)].to_le_bytes();
                for j in 0..4 {
                    if out_idx + j < dst.len() {
                        let sg = if (s2[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j] = db2 * g1[j] as f32 * sg;
                    }
                    if out_idx + j + 4 < dst.len() {
                        let sg = if (s2[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                        dst[out_idx + j + 4] = db2 * g2[j] as f32 * sg;
                    }
                }
                out_idx += 8;
            }
        }
    }
}

/// Dequantize GGUF IQ1_S (256 elems / 50 bytes).
pub fn dequantize_iq1_s(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 50..(b + 1) * 50];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs_all = &blk[2..34];
        let qh_all = &blk[34..50];
        let mut out_idx = b * 256;
        for ib in 0..8 {
            let qh = u16::from_le_bytes([qh_all[ib * 2], qh_all[ib * 2 + 1]]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            for l in 0..4 {
                let idx = (qs[l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    if out_idx < dst.len() {
                        dst[out_idx] = dl * ((grid[j] as i8) as f32 + delta);
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF IQ1_M (256 elems / 56 bytes).
pub fn dequantize_iq1_m(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 56..(b + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc_bytes = &blk[48..56];
        let sc = [
            u16::from_le_bytes([sc_bytes[0], sc_bytes[1]]),
            u16::from_le_bytes([sc_bytes[2], sc_bytes[3]]),
            u16::from_le_bytes([sc_bytes[4], sc_bytes[5]]),
            u16::from_le_bytes([sc_bytes[6], sc_bytes[7]]),
        ];
        let scale_bits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16::from_bits(scale_bits).to_f32();
        let mut out_idx = b * 256;
        for ib in 0..8 {
            let s_val = sc[ib / 2];
            let shift = 6 * (ib % 2);
            let dl1 = d * (2 * ((s_val >> shift) & 7) + 1) as f32;
            let dl2 = d * (2 * ((s_val >> (shift + 3)) & 7) + 1) as f32;
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let idxs = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let deltas = [
                if (qh[0] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qh[0] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qh[1] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qh[1] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idxs[l]].to_le_bytes();
                for j in 0..8 {
                    if out_idx < dst.len() {
                        dst[out_idx] = dl * ((grid[j] as i8) as f32 + deltas[l]);
                    }
                    out_idx += 1;
                }
            }
        }
    }
}

/// Dequantize GGUF IQ4_NL (32 elems / 18 bytes).
pub fn dequantize_iq4_nl(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(32);
    for b in 0..blocks {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[2 + j];
            if base + j < dst.len() {
                dst[base + j] = d * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            }
            if base + j + 16 < dst.len() {
                dst[base + j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            }
        }
    }
}

/// Dequantize GGUF IQ4_XS (256 elems / 136 bytes).
pub fn dequantize_iq4_xs(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len().div_ceil(256);
    for b in 0..blocks {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        let base = b * 256;
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let qs = &qs_all[ib * 16..ib * 16 + 16];
            let sub = base + ib * 32;
            for j in 0..16 {
                let byte = qs[j];
                if sub + j < dst.len() {
                    dst[sub + j] = dl * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                }
                if sub + j + 16 < dst.len() {
                    dst[sub + j + 16] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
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
        DType::Q4_1 => dequantize_q4_1(src, dst),
        DType::Q5_0 => dequantize_q5_0(src, dst),
        DType::Q5_1 => dequantize_q5_1(src, dst),
        DType::Q8_0 => dequantize_q8_0(src, dst),
        DType::Q2_K => dequantize_q2_k(src, dst),
        DType::Q3_K => dequantize_q3_k(src, dst),
        DType::Q4_K => dequantize_q4_k(src, dst),
        DType::Q5_K => dequantize_q5_k(src, dst),
        DType::Q6_K => dequantize_q6_k(src, dst),
        DType::IQ2XXS => dequantize_iq2_xxs(src, dst),
        DType::IQ2XS => dequantize_iq2_xs(src, dst),
        DType::IQ2S => dequantize_iq2_s(src, dst),
        DType::IQ3XXS => dequantize_iq3_xxs(src, dst),
        DType::IQ3S => dequantize_iq3_s(src, dst),
        DType::IQ1S => dequantize_iq1_s(src, dst),
        DType::IQ1M => dequantize_iq1_m(src, dst),
        DType::IQ4NL => dequantize_iq4_nl(src, dst),
        DType::IQ4XS => dequantize_iq4_xs(src, dst),
    }
    Ok(())
}

/// Parallel single-pass L1-cache-resident transcode from any GGML/K-quant/IQ-quant matrix into
/// two-level native Blackwell `NVFP4` (4.5 bpw), returning `(packed_nvfp4_bytes, tensor_scale_f32)`.
///
/// Estimates `tensor_scale` from up to 16 evenly spaced rows (with 7× headroom below FP8 E4M3FN's
/// 448.0 ceiling and >4000× headroom above its normal floor), eliminating multi-megabyte temp
/// allocations during cold-expert promotion while preventing FP8 micro-scale underflow.
pub fn transcode_matrix_to_nvfp4(
    dtype: DType,
    src: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, f32)> {
    if dtype == DType::NVFP4 {
        return Ok((src.to_vec(), 1.0));
    }
    let in_stride = dtype.bytes_for_elements(cols);
    let out_stride = DType::NVFP4.bytes_for_elements(cols);

    // Fast 16-row stride sample to anchor the FP32 global scale (tiny L1 buffer, zero big alloc)
    let sample_count = rows.min(16).max(1);
    let step = (rows / sample_count).max(1);
    let mut sample_buf = vec![0.0f32; cols];
    let mut sample_amax = 0.0f32;
    for s in 0..sample_count {
        let r = (s * step).min(rows.saturating_sub(1));
        let src_row = &src[r * in_stride..(r + 1) * in_stride];
        dequantize_row(dtype, src_row, &mut sample_buf)?;
        for &v in &sample_buf {
            sample_amax = sample_amax.max(v.abs());
        }
    }
    // Map sample_amax to FP8 block scale ~64.0 (7x headroom up to 448.0, 4096x down to 0.0156)
    let tensor_scale = if sample_amax > 0.0 {
        sample_amax / (6.0 * 64.0)
    } else {
        1.0
    };

    let mut out = vec![0u8; rows * out_stride];
    out.par_chunks_mut(out_stride)
        .enumerate()
        .try_for_each_init(
            || vec![0.0f32; cols],
            |tmp, (r, dst_row)| -> Result<()> {
                let src_row = &src[r * in_stride..(r + 1) * in_stride];
                dequantize_row(dtype, src_row, tmp)?;
                quantize_nvfp4_scaled_into(tmp, tensor_scale, dst_row);
                Ok(())
            },
        )?;
    Ok((out, tensor_scale))
}

/// Parallel row-wise transcode from any GGML quant matrix into native `Q8_0` for high-precision
/// resident attention & LM-head projections on Blackwell PTX, returning `(bytes, tensor_scale_f32)`.
///
/// Uses L1-resident per-thread scratch buffers (zero multi-GB intermediate f32 allocations)
/// so even 150K-vocab LM heads transcode within strict 2 GiB host RAM caps.
pub fn transcode_matrix_to_q8_0(
    dtype: DType,
    src: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, f32)> {
    if dtype == DType::Q8_0 {
        return Ok((src.to_vec(), 1.0));
    }
    let in_stride = dtype.bytes_for_elements(cols);
    let out_stride = DType::Q8_0.bytes_for_elements(cols);

    // Parallel exact global amax scan using per-thread L1 buffers (zero giant f32 allocation!)
    let global_amax = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |tmp, r| -> Result<f32> {
                let src_row = &src[r * in_stride..(r + 1) * in_stride];
                dequantize_row(dtype, src_row, tmp)?;
                let mut m = 0.0f32;
                for &v in tmp.iter() {
                    m = m.max(v.abs());
                }
                Ok(m)
            },
        )
        .try_reduce(|| 0.0f32, |a, b| Ok(a.max(b)))?;

    // Keep Q8_0 FP16 scales solidly in full normal range even for 1e-3 weights
    let tensor_scale = if global_amax > 0.0 && global_amax < 0.25 {
        global_amax / 4.0
    } else {
        1.0
    };

    let mut out = vec![0u8; rows * out_stride];
    out.par_chunks_mut(out_stride)
        .enumerate()
        .try_for_each_init(
            || vec![0.0f32; cols],
            |tmp, (r, dst_row)| -> Result<()> {
                let src_row = &src[r * in_stride..(r + 1) * in_stride];
                dequantize_row(dtype, src_row, tmp)?;
                quantize_q8_0_scaled_into(tmp, tensor_scale, dst_row);
                Ok(())
            },
        )?;
    Ok((out, tensor_scale))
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
        _ => {
            let mut tmp = vec![0.0f32; k];
            dequantize_row(dtype, row_bytes, &mut tmp)?;
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += tmp[i] * x[i];
            }
            Ok(sum)
        }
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

    #[test]
    fn test_two_level_nvfp4_tiny_weights_no_underflow() {
        // Flint 1.1 / DeepSeek-V3 / Qwen4 expert weights have RMS ~0.0015 (which would underflow
        // unscaled FP8 E4M3FN to 0.0 without two-level tensor_scale!).
        let rows = 8;
        let cols = 256;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.00008)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.3).collect();
        let raw_f32: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();

        let (nv_bytes, nv_scale) = transcode_matrix_to_nvfp4(DType::F32, &raw_f32, rows, cols).unwrap();
        let mut y_nv = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::NVFP4, &nv_bytes, rows, cols, &x, &mut y_nv).unwrap();
        for v in &mut y_nv {
            *v *= nv_scale;
        }

        let (q8_bytes, q8_scale) = transcode_matrix_to_q8_0(DType::F32, &raw_f32, rows, cols).unwrap();
        let mut y_q8 = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q8_0, &q8_bytes, rows, cols, &x, &mut y_q8).unwrap();
        for v in &mut y_q8 {
            *v *= q8_scale;
        }

        for r in 0..rows {
            let y_ref: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!((y_ref - y_q8[r]).abs() < 5e-4, "scaled Q8 mismatch at {r}: ref={y_ref} got={}", y_q8[r]);
            assert!((y_ref - y_nv[r]).abs() < 0.02, "scaled NVFP4 underflow/mismatch at {r}: ref={y_ref} got={}", y_nv[r]);
        }
    }

    #[test]
    fn test_fp8_e4m3_lut_exact_all_256_values() {
        for bits in 0u16..=255 {
            let b = bits as u8;
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0x0F) as i32;
            let mant = (b & 0x07) as u32;
            let expected = if exp == 0 {
                sign * (mant as f32) * (1.0 / 512.0)
            } else if exp == 15 && mant == 7 {
                f32::NAN
            } else {
                sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
            };
            let got = fp8_e4m3_to_f32(b);
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN for 0x{b:02X}, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "FP8_E4M3_LUT mismatch at 0x{b:02X}: got={got} expected={expected}"
                );
                // Round-trip finite non-zero values through f32_to_fp8_e4m3
                if got != 0.0 {
                    assert_eq!(
                        f32_to_fp8_e4m3(got),
                        b,
                        "f32_to_fp8_e4m3 roundtrip failed at 0x{b:02X} (val={got})"
                    );
                }
            }
        }
    }
}
