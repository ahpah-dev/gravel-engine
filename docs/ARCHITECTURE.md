# Gravel Engine Architecture

Gravel Engine is a clean-room, Apache-2.0 **Blackwell (`sm_120`) Mixture-of-Experts (MoE) inference engine** engineered for desktop PCs with **12–32 GiB Blackwell GPUs and tight Host RAM (16–32 GiB)**.

## Why Gravel Exists (vs. Strata and General Engines)

Standard inference engines (`llama.cpp`, `vLLM`) either demand enough VRAM to hold the entire model or `mmap()` 15–30 GiB of weights into the OS page cache—causing severe swap/pagefile thrashing on 16 GiB RAM machines. Strata pioneered dynamic MoE offloading for 100B+ models across 32–128 GiB host RAM.

**Gravel Engine flips the bottleneck for moderately large 26B–40B MoE models on Blackwell GPUs:**

```
+-------------------------------------------------------------------------+
| Tier 0: NVIDIA Blackwell GDDR7 VRAM (sm_120 · 672–1792 GB/s)            |
|  • Always resident: Attention, Shared Experts, Routers, Norms, DeltaNet |
|  • FP8 E4M3FN KV-Cache (2x capacity; O(window) for sliding-window)      |
|  • Loop-Aware S3-FIFO Expert Cache (pins Inkling 2 Mini L6..17 3x core) |
|  • Native NVFP4 (E2M1 + block-16 FP8 E4M3) & MXFP8 / Q4_0 / Q8_0 PTX    |
+-----------------------------------▲-------------------------------------+
                                    │ Async PCIe Gen5 DMA (dma_stream)
+-----------------------------------┴-------------------------------------+
| Tier 1: Strictly Hard-Capped Host RAM (Default: 2.0 GiB on 16 GiB PC)   |
|  • Page-locked (pinned) DMA staging ring (cuMemHostAlloc)               |
|  • BoundedRamPool warm expert spillover (strictly enforces byte cap)    |
|  • ZERO OS page-cache bloat                                             |
+-----------------------------------▲-------------------------------------+
                                    │ Unbuffered Direct-NVMe
+-----------------------------------┴-------------------------------------+
| Tier 2: Direct-NVMe Storage (FILE_FLAG_NO_BUFFERING / O_DIRECT)         |
|  • Cold routed experts fetched with 4 KiB sector-aligned direct reads   |
|  • Qwen4-35B-A3B 20.5B Engram/PLE N-gram table streamed 1 row per token |
|  • Online Cross-Layer Markov Expert Prefetcher overlaps fetch + compute |
+-------------------------------------------------------------------------+
```

## Key Technical Pillars

### 1. Zero-NVCC Runtime Blackwell PTX + Native `.cu` Kernels
- `gravel-cuda` dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) via `libloading`.
- Hand-tuned PTX kernels (`gravel_nvfp4_gemv`, `gravel_q8_0_gemv`, `gravel_q4_0_gemv`, `gravel_rmsnorm`, `gravel_swiglu`, `gravel_axpy`) are JIT-compiled by the NVIDIA driver straight into native Blackwell `sm_120` SASS—so users need **zero CUDA Toolkit installation** to run at GPU speed.
- Standalone CUDA C++20 kernels in `kernels/` (`cvt.rn.f16x2.e2m1x2` Blackwell hardware FP4 intrinsics, FP8 Flash-Decode with Attention Sinks, and fused Gated DeltaNet) are included for `nvcc` native library builds.

### 2. Loop-Aware S3-FIFO VRAM Expert Cache (`gravel-cache`)
- Classic LRU caches suffer from scan pollution whenever an unusual token activates 6–8 cold experts.
- Gravel uses **S3-FIFO** (10% probationary small queue, 90% main frequency-clock queue, plus ghost admission history) combined with **architecture-aware pinning**:
  - On **Inkling 2 Mini**, physical layers `6..=17` execute **3 times per token** (24 physical → 48 logical layers). Pinning those 12 layers first delivers a **3× hit-rate multiplier** per GiB of VRAM.

### 3. Strictly Bounded Host RAM (`DirectFileReader` + `BoundedRamPool`)
- On Windows, `DirectFileReader` opens `.gguf` and `.safetensors` files with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS` (and `O_DIRECT` on Linux), handling arbitrary unaligned tensor offsets through 4096-byte aligned bounce buffers.
- Combined with `BoundedRamPool`'s hard byte ceiling, Gravel's host memory footprint stays flat even while streaming 40B-parameter MoEs or Qwen4's 20.5B Engram table.

### 4. Architecture-First Detection (Official & Uncensored Parity)
- Gravel detects model architectures strictly from GGUF / `config.json` metadata (`inkling2_loop`, `flint`, `qwen4moe`, `gemma4`, or generic sparse MoE) with **no provider allowlists and no built-in refusal/censor middleware**.
- Official releases, abliterated weights, Heretic/Obliterated/Dolphin/Josiefied fine-tunes, and custom LoRA merges run through the exact same fast Blackwell path.
