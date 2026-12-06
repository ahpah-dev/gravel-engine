# Supported MoE Models (Official & Uncensored / Abliterated Variants)

Gravel Engine is specifically tuned for **moderately large sparse MoE models (26B–40B total, 2.5B–5.4B active)** on NVIDIA Blackwell GPUs with 12–32 GiB VRAM and 16–32 GiB Host RAM.

> **Zero Gatekeeping Policy:** Gravel Engine applies **no content filters, no hardcoded model allowlists, and no refusal wrappers**. Any official, **uncensored**, **abliterated**, **Heretic**, **Obliterated**, **Dolphin**, **Josiefied**, or custom community GGUF/SafeTensors checkpoint matching a supported architecture runs natively at full Blackwell speed.

## Flagship MoE Matrix

| Model Family | Total / Active Params | Layers & Routing | Attention / Special Features | Recommended Format | Uncensored / Community Support |
|---|---|---|---|---|---|
| **Inkling 2 Mini** | 26.4B / 3.4B–5.4B | 24 physical → **48 logical** (L6–17 looped ×3), 128E Top-8 | Attention Residuals, 1M context, native NVFP4/MXFP8 | NVFP4 / UD-Q4_K_XL / IQ3_S | All official, abliterated, Heretic, and community GGUF/SafeTensors checkpoints |
| **Flint 1.1** | 39.8B / **2.5B** | 49 (2 dense + 47 MoE), 256E Top-6 + 1 shared | 35 Sliding-Window (w=513) + 14 Full Attn w/ **learned sinks**, 256K ctx | NVFP4 / Q4_K_M / IQ3_XS | All official and uncensored/abliterated Flint 1.1 checkpoints + coding tool-call parser |
| **Qwen4-35B-A3B** *(+ Qwen3.5/3.6)* | 35B (+20.5B Engram + 2B MTP) / **3.8B** | 40 layers, 256E Top-8 + 1 shared | 30 **Gated DeltaNet** linear attn + 10 Qwen Sparse Attn (QSA), 1M ctx | NVFP4 / Strata Compact / UD-Q4_K_XL | All official, abliterated, Heretic, Josiefied, and multi-part Engram GGUF splits |
| **Gemma 4 26B A4B** | 26B / **~4B** | 30 layers, 128E Top-8 + 1 shared | Interleaved Local Sliding Window (w=1024) + Global **p-RoPE**, GeGLU, 256K ctx | NVFP4 / Q4_K_M / IQ4_XS | All official and uncensored/abliterated/Obliterated GGUF & SafeTensors variants |

## Pulling Official or Uncensored Models

Use `gravel pull` with **any** Hugging Face repository and filename:

```bash
# Official / Unsloth / Strata GGUF examples
gravel pull unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf
gravel pull unsloth/flint-v1.1-GGUF flint-v1.1-UD-Q4_K_XL.gguf
gravel pull unsloth/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
gravel pull unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf

# Any uncensored / abliterated community fine-tune works identically:
gravel pull <hf-user>/<uncensored-or-abliterated-repo> <model-file.gguf>
gravel inspect models/<model-file.gguf>
gravel serve --model models/<model-file.gguf> --ram-cap-gb 2.0
```
