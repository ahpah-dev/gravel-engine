cmake_minimum_required(VERSION 3.24)
project(gravel_blackwell_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

# Default to NVIDIA Blackwell (RTX 50-series sm_120) with Hopper/Ada fallback.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "120;120a;90;89")
endif()

add_library(gravel_blackwell SHARED
  nvfp4_moe_gemv.cu
  attention_blackwell.cu
  gated_deltanet.cu
)

target_include_directories(gravel_blackwell PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(gravel_blackwell PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3 --expt-relaxed-constexpr>
)
