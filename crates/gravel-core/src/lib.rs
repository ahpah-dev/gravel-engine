pub mod error;
pub mod hardware;
pub mod iq_tables;
pub mod math;
pub mod planner;
pub mod quant;

pub use error::{GravelError, Result};
pub use hardware::{GpuProfile, HostHardware};
pub use math::{
    apply_rope, dot_f32, gated_deltanet_step, gelu_tanh, rmsnorm, route_topk, silu,
    softmax_inplace, RopeStyle,
};
pub use planner::{plan_placement, ModelMemoryProfile, PlacementPlan};
pub use quant::{
    dequantize_mxfp8, dequantize_nvfp4, dequantize_q4_0, dequantize_q4_k, dequantize_q6_k,
    dequantize_q8_0, dequantize_row, dot_quantized_row, e8m0_to_f32, f32_to_e8m0,
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, matvec_quantized_cpu, quantize_mxfp8, quantize_nvfp4,
    quantize_nvfp4_scaled, quantize_nvfp4_scaled_into, quantize_q4_0, quantize_q8_0,
    quantize_q8_0_scaled, quantize_q8_0_scaled_into, transcode_matrix_to_nvfp4,
    transcode_matrix_to_q8_0, DType, E2M1_LUT, FP8_E4M3_LUT,
};
