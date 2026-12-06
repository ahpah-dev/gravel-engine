# Gravel Engine Blackwell Benchmarks

## Test System
- **GPU:** NVIDIA GeForce RTX 5070 (`sm_120`, 48 SMs, 12 GiB GDDR7, 672 GB/s theoretical)
- **Driver:** NVIDIA 610.74 (CUDA 13.3 UMD, zero `nvcc` toolkit required)
- **Host RAM:** 16 GiB (15.92 GiB usable) — Gravel auto-enforced **2.00 GiB hard RAM cap**
- **OS:** Windows x86_64 (WDDM, `FILE_FLAG_NO_BUFFERING` Direct-NVMe enabled)

## Measured Live GPU Microbenchmarks (`gravel bench`, release build)

| Metric | Measured Result |
|---|---|
| GDDR7 VRAM Bandwidth (`float4` copy, 64 MiB × 20) | **581.5 GB/s** |
| Async PCIe H2D DMA (`PinnedHostBuffer`, 32 MiB × 12) | **9.82 GB/s** |
| NVFP4 MoE Expert GEMV (`2048 × 2048` × 60) | **23.7 µs** (**99.5 GB/s** effective) |
| Release Binary Footprint (`target/release/gravel.exe`) | **5.1 MB** |

## 3-Tier Blackwell Placement Projections (RTX 5070 12 GiB + 16 GiB RAM, `ctx=32768`, 2.0 GiB Hard RAM Cap)

| Model (NVFP4) | Tier 0 VRAM Experts | Tier 1 RAM Hard Cap | Tier 2 Direct-NVMe Cold | Projected Hit Rate |
|---|---|---|---|---|
| **Inkling 2 Mini** (26.4B Looped) | 9.14 GiB (**72.6%**, L6–17 pinned) | **2.00 GiB** | 1.95 GiB experts | **95.4%** |
| **Flint 1.1** (39.8B, 256E Top-6) | 8.86 GiB (**46.0%**) | **2.00 GiB** | 8.91 GiB experts | **72.2%** |
| **Qwen4-35B-A3B** (+20.5B Engram) | 9.07 GiB (**52.2%**) | **2.00 GiB** | 6.81 GiB experts + 11.0 GiB Engram | **76.1%** |
| **Gemma 4 26B A4B** (26B Hybrid) | 8.94 GiB (**77.5%**) | **2.00 GiB** | 1.09 GiB experts | **89.9%** |

## Verification Suite (`cargo test --workspace`)

All 11 workspace tests pass on the live RTX 5070:
- `gravel-core`: NVFP4 roundtrip, MXFP8 roundtrip, Q4_0 & Q8_0 GEMV consistency.
- `gravel-cache`: S3-FIFO scan-pollution resistance, Inkling 2 Mini looped-layer pinning, `BoundedRamPool` hard-cap enforcement, cross-layer `ExpertPrefetcher`.
- `gravel-formats`: Windows `FILE_FLAG_NO_BUFFERING` unaligned & EOF reads, GGUF v3 write/parse roundtrip.
- `gravel-cuda`: Live RTX 5070 (`sm_120`) PTX JIT verification of `gravel_nvfp4_gemv`, `gravel_q8_0_gemv`, `gravel_q4_0_gemv`, `gravel_rmsnorm` (offset=1.0), and `gravel_swiglu` against the FP32 CPU oracle (`< 1e-3`).
- `gravel-models`: End-to-end NVFP4 GGUF MoE token generation across all 4 architectures (`inkling2_loop`, `flint`, `qwen4moe`, `gemma4`) with uncensored variant metadata and Direct-NVMe I/O.
