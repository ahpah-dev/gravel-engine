<p align="center">
  <img src="assets/gravel-banner.jpg" alt="Gravel Engine — Blackwell MoE Inference Engine" width="100%">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gravel-lockup-dark.svg">
    <img src="assets/gravel-lockup-light.svg" alt="Gravel Engine" width="380">
  </picture>
</p>

<h3 align="center">A Blackwell-optimized, strictly low-RAM alternative to Strata for 26B–40B Mixture-of-Experts models.</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-76B900.svg?style=flat-square" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Target-Blackwell_sm__120-76B900.svg?style=flat-square" alt="NVIDIA Blackwell sm_120">
  <img src="https://img.shields.io/badge/Host_RAM-2_GiB_Hard_Cap-F59E0B.svg?style=flat-square" alt="2 GiB RAM Cap">
  <img src="https://img.shields.io/badge/Runtime-Zero_NVCC_PTX_JIT-38BDF8.svg?style=flat-square" alt="Zero NVCC Required">
</p>

<p align="center">
  <a href="#gravel-desktop">Gravel Desktop &amp; HF Library</a> ·
  <a href="#why-gravel">Why Gravel</a> ·
  <a href="#supported-models">Supported Models (Official &amp; Uncensored)</a> ·
  <a href="#blackwell-benchmarks">RTX 5070 Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

---

## Gravel Desktop (Unsloth-Style Studio + Live Hugging Face Library)

Gravel ships with a **native `6.1 MB` WebView2 / WKWebView desktop app (`gravel-desktop`)** inspired by Unsloth Desktop—zero Electron bloat, instant startup, and direct integration with the **Hugging Face Hub**:

<p align="center">
  <img src="assets/gravel-desktop-hf.png" alt="Gravel Desktop — Hugging Face Model Library & Blackwell MoE Studio" width="100%">
</p>

- **Live Hugging Face Model Library:** Search any repo on Hugging Face, filter by **Featured Blackwell MoEs**, **Uncensored / Abliterated**, **Unsloth Dynamic GGUFs**, or **NVFP4 / MXFP8**, inspect every quantization file with automatic **Blackwell Fit badges** (`VRAM Native`, `S3-FIFO Fast ≤2 GiB RAM`, `Direct-NVMe Stream`), and pull directly with live progress & cancel controls.
- **Auto-Discovered Local Library (`My Models`):** Automatically scans Gravel Library (`~/.gravel/models`), **Hugging Face Hub Cache** (`~/.cache/huggingface/hub`), **LM Studio**, **Strata**, and custom folders—so models you already downloaded are 1-click loadable without duplicating gigabytes.
- **Chat Studio:** Persistent multi-thread chat history, live SSE token streaming, collapsible `<think>` / `<|thought|>` reasoning drawers, syntax-formatted code blocks with 1-click copy, and a collapsible right-hand Inference Controls panel (System Prompt, Temperature, Top-P, Min-P, Top-K, Repeat Penalty).
- **1-Click Plug & Play Agent Connectors:** Auto-detects and configures **Claude Code**, **Cline**, **Pi**, **OpenCode**, and **Qwen Code** in one click with automatic `.gravel-backup.json` snapshots and 1-click Restore.
- **Blackwell Lab:** Visual 3-tier VRAM / Hard-Capped RAM / Direct-NVMe placement bar plus a 1-click live RTX 50-series hardware benchmark.

<p align="center">
  <img src="assets/gravel-desktop-agents.png" alt="Gravel Desktop — 1-Click Plug & Play Agent Connectors" width="100%">
</p>

Connect any coding agent from Gravel Desktop (**Agent Connectors** tab) or via CLI:
```bash
# Inspect all 5 coding agents (auto-detects installed binaries & config paths)
./target/release/gravel agents

# 1-click connect a single agent or all installed agents
./target/release/gravel connect claude-code --model inkling-2-mini
./target/release/gravel connect cline --model flint-1.1
./target/release/gravel connect pi --model qwen4-35b-a3b
./target/release/gravel connect opencode --model qwen4-35b-a3b
./target/release/gravel connect qwen-code --model qwen4-35b-a3b
./target/release/gravel connect all --model inkling-2-mini

# 1-click disconnect & restore your exact pre-Gravel config backup
./target/release/gravel disconnect all
```

Launch Gravel Desktop:
```bash
# Windows 1-click launcher
.\Gravel-Desktop.bat

# Or from Cargo / CLI
cargo run --release --bin gravel-desktop
# or
./target/release/gravel desktop
```

---

## Why Gravel

**Gravel Engine** is an open-source (Apache 2.0) Rust + NVIDIA Blackwell (`sm_120`) local MoE inference engine built as a lean, low-RAM alternative to Strata for **moderately large sparse MoE models (26B–40B total, 2.5B–5.4B active)** on consumer RTX 50-series GPUs with **16 GiB – 32 GiB of system RAM**.

| Bottleneck | Traditional Engines (`mmap`) | Strata (100B+ Focus) | **Gravel Engine (26B–40B Blackwell)** |
|---|---|---|---|
| **16 GiB Host RAM** | OS page-cache bloat & Windows swap thrash | Targets 32–128 GiB host RAM for warm experts | **Hard-capped 2.0 GiB Host RAM** (`BoundedRamPool` + `FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) |
| **Blackwell `sm_120` Math** | General CUDA / multi-arch overhead | C++/CUDA build required | **Zero-NVCC runtime PTX JIT** (`nvcuda.dll` / `libcuda.so.1`) for NVFP4, Q4_0, Q8_0, RMSNorm, SwiGLU + standalone `sm_120a` `.cu` kernels |
| **VRAM Expert Eviction** | Static layer split or LRU thrash | Dynamic offloading | **Loop-Aware S3-FIFO VRAM Cache** (pins Inkling 2 Mini's 3× looped core layers `6..=17` first!) |
| **Qwen4 20.5B Engram PLE** | Huge RAM resident tables | Host RAM / SSD hybrid | **Direct-NVMe 4 KiB unbuffered row streaming** (zero RAM cache pollution) |
| **Uncensored / Abliterated** | Manual tweaks | Catalog-focused | **Architecture-sniffed automatically** — zero refusal layers, zero allowlist gating |

---

## Supported Models

Gravel natively implements the exact attention, looping, routing, and quantization quirks of four flagship 26B–40B MoE architectures—**including all official, uncensored, abliterated, Heretic, Obliterated, Dolphin, Josiefied, and custom community GGUF & SafeTensors fine-tunes**:

| Model Family | Parameters (Total / Active) | Architecture Highlights | Gravel Blackwell Optimization |
|---|---|---|---|
| **Inkling 2 Mini** *(+ uncensored / abliterated)* | 26.4B / 3.4B–5.4B | 24 physical → **48 logical** layers (L6–17 looped ×3), 128E Top-8, Attention Residuals, 1M ctx | **Loop-Aware S3-FIFO Pinning** keeps looped layers L6–17 in GDDR7 for a **3× hit-rate multiplier** + native NVFP4/MXFP8 |
| **Flint 1.1** *(+ uncensored / abliterated)* | 39.8B / **2.5B** | 49 layers (2 dense + 47 MoE), 256E Top-6 + 1 shared, 35 sliding-window (`w=513`) + 14 full attn w/ **learned sinks** | Only **2.3%** of experts fire per token; sliding-window ring KV + Direct-NVMe cold streaming keeps RAM ≤ 2 GiB |
| **Qwen4-35B-A3B** *(+ Qwen3.5/3.6 & uncensored)* | 35B (+20.5B Engram + 2B MTP) / **3.8B** | 40 layers: 10× `[3 Gated DeltaNet → 1 Qwen Sparse Attn]`, 256E Top-8 + shared, 1M ctx | **Constant-memory Gated DeltaNet** state for 30/40 layers + **Direct-NVMe Engram PLE streaming** |
| **Gemma 4 26B A4B** *(+ uncensored / abliterated)* | 26B / **~4B** | 30 layers, 128E Top-8 + shared, Local Sliding Window (`w=1024`) + Global **p-RoPE**, **GeGLU**, RMSNorm `+1.0` offset | High VRAM expert coverage on 12–16 GiB Blackwell cards + FP8 E4M3 KV-cache + thinking-tag parser |

See [docs/MODELS.md](docs/MODELS.md) for Hugging Face pull recipes (official and uncensored).

---

## Blackwell Benchmarks

Measured live on an **NVIDIA GeForce RTX 5070 (`sm_120`, 12 GiB GDDR7)** paired with **16 GiB Host RAM** on Windows (Driver 610.74 / CUDA 13.3, zero `nvcc` installed):

| Benchmark (`gravel bench`, release build) | Measured RTX 5070 (`sm_120`) | Notes |
|---|---|---|
| **GDDR7 VRAM Bandwidth** (`float4` copy, 64 MiB) | **581.5 GB/s** | 86.5% of 672 GB/s theoretical peak under live WDDM desktop |
| **Async PCIe H2D DMA** (pinned staging ring, 32 MiB) | **9.82 GB/s** | Non-blocking `dma_stream` overlapped with `compute_stream` |
| **NVFP4 MoE GEMV** (`2048 × 2048`, E2M1 + FP8 E4M3 scale) | **23.7 µs** (**99.5 GB/s** eff.) | JIT-compiled native PTX, verified `< 1e-3` against FP32 CPU oracle |
| **Release Binary Size** (`gravel.exe`) | **5.1 MB** | Single static binary with embedded Web UI & zero `nvcc` dependency |
| **GPU Kernel Oracle Suite** (`NVFP4`, `Q8_0`, `Q4_0`, `RMSNorm`, `SwiGLU`) | **100% PASS** | Live RTX 5070 verification in `cargo test --workspace` |
| **E2E NVFP4 MoE Generation** (`inkling2_loop`, `flint`, `qwen4moe`, `gemma4`) | **100% PASS** | Verified with Windows `FILE_FLAG_NO_BUFFERING` Direct-NVMe + 1 MiB RAM cap |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full placement projections across RTX 5070 / 5070 Ti / 5080 / 5090.

---

## Quickstart

### Build from Source (No CUDA Toolkit Required!)

Gravel loads `nvcuda.dll` / `libcuda.so.1` dynamically at runtime and JIT-compiles its Blackwell PTX kernels inside the NVIDIA driver—all you need is **Rust 1.80+** and an NVIDIA driver:

```bash
git clone https://github.com/ahpah-dev/gravel-engine.git
cd gravel-engine
cargo build --release --workspace
```

### Run Hardware Diagnostics, Benchmarks & Low-RAM Planner

```bash
# Probe your Blackwell GPU, system RAM, and automatic low-RAM ceiling
./target/release/gravel doctor

# Benchmark real GDDR7 bandwidth, pinned PCIe DMA, and NVFP4 MoE GEMV
./target/release/gravel bench

# View the 3-tier VRAM / RAM-Cap / Direct-NVMe placement plan for all 4 MoE families
./target/release/gravel plan all --ctx 32768 --ram-cap-gb 2.0
```

### Pull & Serve Any Official or Uncensored GGUF

```bash
# Pull any official or uncensored/abliterated GGUF from Hugging Face
./target/release/gravel pull unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf

# Launch the OpenAI + Anthropic compatible server & live Blackwell Web Dashboard
./target/release/gravel serve --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf --ram-cap-gb 2.0 --port 11435
```

Open **`http://127.0.0.1:11435`** for the embedded live telemetry dashboard, or point coding agents directly at Gravel:

```bash
# Claude Code / Anthropic-compatible clients
export ANTHROPIC_BASE_URL=http://127.0.0.1:11435
export ANTHROPIC_API_KEY=gravel-local

# OpenAI-compatible clients / OpenCode / Cline / Continue
export OPENAI_BASE_URL=http://127.0.0.1:11435/v1
export OPENAI_API_KEY=gravel-local
```

### Optional: Build Native `sm_120a` CUDA C++ Kernels (with CUDA Toolkit 12.8+/13.x)

```bash
cmake -S kernels -B kernels/build -DCMAKE_CUDA_ARCHITECTURES="120;120a"
cmake --build kernels/build --config Release
```

---

## Workspace Crates

- `crates/gravel-core` — NVFP4 (E2M1 + block-16 FP8 E4M3), MXFP8, Q4_K, Q6_K, Q4_0, Q8_0 quantization, math ops (RMSNorm, p-RoPE, Gated DeltaNet), Blackwell hardware profiles, and 3-tier memory budget planner.
- `crates/gravel-cuda` — Dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`), dual async streams (`compute_stream` + `dma_stream`), pinned host staging buffers, and embedded Blackwell PTX JIT kernels.
- `crates/gravel-formats` — Full GGUF v2/v3 parser & writer (with multi-part + Engram sidecar discovery), SafeTensors + `config.json` loader, BPE/SentencePiece tokenizer, and unbuffered Direct-NVMe `DirectFileReader`.
- `crates/gravel-cache` — Loop-aware S3-FIFO VRAM expert cache directory, hard-capped `BoundedRamPool`, and online cross-layer Markov `ExpertPrefetcher`.
- `crates/gravel-models` — Inkling 2 Mini, Flint 1.1, Qwen4-35B-A3B, and Gemma 4 26B A4B (official & uncensored) configs, FP8 E4M3 KV-cache + DeltaNet state, sampler, reasoning/tool-call parsers, and `GravelEngine` runtime.
- `crates/gravel-server` — Axum HTTP/SSE server exposing OpenAI (`/v1/chat/completions`, `/v1/models`), Anthropic (`/v1/messages`), live Hugging Face Hub search/quant-inspection/downloads (`/api/hf/*`, `/api/downloads`), multi-cache local model auto-scanner (`/api/local-models`), and the embedded Gravel Desktop Studio UI.
- `crates/gravel-desktop` — Native `tao` + `wry` (WebView2 / WKWebView / WebKitGTK) desktop application wrapping `gravel-server` in a single `6.1 MB` binary.
- `crates/gravel-cli` — Single `gravel` binary (`desktop`, `agents`, `connect`, `disconnect`, `doctor`, `bench`, `plan`, `models`, `inspect`, `run`, `serve`, `pull`).

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
