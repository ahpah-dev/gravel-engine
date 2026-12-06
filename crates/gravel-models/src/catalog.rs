use gravel_core::{DType, ModelMemoryProfile, RopeStyle};
use gravel_formats::GgufFile;
use serde::{Deserialize, Serialize};

/// First-class MoE architecture families supported natively by Gravel Engine.
/// All official, abliterated, Heretic, Obliterated, Dolphin, and community fine-tunes
/// sharing these architectures are auto-detected with zero allowlist restrictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    /// Thinking Machines Lab Inkling 2 Mini (24 physical -> 48 logical looped layers, 128E top-8)
    Inkling2Loop,
    /// Recursive Flint 1.1 (49 layers: 2 dense + 47 MoE, 256E top-6 + shared, sliding w=513 + sinks)
    Flint,
    /// Alibaba Qwen4-35B-A3B & Qwen3.5/3.6-35B-A3B (40 layers: 30 Gated DeltaNet + 10 QSA, 256E top-8 + Engram PLE)
    Qwen4Moe,
    /// Google DeepMind Gemma 4 26B A4B (30 layers, 128E top-8 + shared, local w=1024 + global p-RoPE, GeGLU)
    Gemma4Moe,
    /// Generic sparse MoE Transformer (Mixtral, DeepSeek, Qwen3-MoE, custom uncensored fine-tunes)
    GenericMoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionKind {
    FullGqa,
    SlidingWindow { window: usize, has_sinks: bool },
    GatedDeltaNet,
    QwenSparseAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnActivation {
    SwiGlu,
    GeGlu,
}

/// Complete resolved transformer hyperparameters for runtime execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub family: ModelFamily,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_physical_layers: usize,
    pub looped_range: Option<(usize, usize, usize)>, // (start, end_inclusive, repeat_count)
    pub dense_layers: Vec<usize>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    pub rms_norm_eps: f32,
    pub norm_weight_offset: f32, // 1.0 for Gemma 4, 0.0 for others
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub dense_intermediate_size: usize,
    pub activation: FfnActivation,
    pub max_context: usize,
    pub has_engram_ple: bool,
    pub has_mtp_head: bool,
    pub is_uncensored_variant: bool,
    pub use_sigmoid_router: bool,
    pub add_bos_token: bool,
    pub layer_attention: Vec<AttentionKind>,
    pub layer_use_rope: Vec<bool>,
}

impl ModelConfig {
    /// Logical execution schedule of physical layer indices (handles Inkling 2 Mini's 3x core loop).
    pub fn execution_schedule(&self) -> Vec<usize> {
        if let Some((start, end, loops)) = self.looped_range {
            let mut sched = Vec::new();
            for l in 0..start.min(self.num_physical_layers) {
                sched.push(l);
            }
            let loop_end = end.min(self.num_physical_layers.saturating_sub(1));
            for _ in 0..loops {
                for l in start..=loop_end {
                    sched.push(l);
                }
            }
            for l in (loop_end + 1)..self.num_physical_layers {
                sched.push(l);
            }
            sched
        } else {
            (0..self.num_physical_layers).collect()
        }
    }

    pub fn pinned_loop_layers(&self) -> Vec<u16> {
        if let Some((start, end, _)) = self.looped_range {
            (start..=end).map(|l| l as u16).collect()
        } else {
            Vec::new()
        }
    }

    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let arch = gguf.architecture().unwrap_or("generic_moe").to_lowercase();
        let name = gguf
            .model_name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                gguf.shards[0]
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown-moe")
                    .to_string()
            });
        let file_stem_lower = gguf.shards[0]
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        let imatrix_lower = gguf
            .meta_str("quantize.imatrix.file")
            .unwrap_or("")
            .to_lowercase();
        let combined_ident = format!("{} {} {}", name.to_lowercase(), file_stem_lower, imatrix_lower);
        let is_uncensored = combined_ident.contains("uncensored")
            || combined_ident.contains("abliterated")
            || combined_ident.contains("obliterated")
            || combined_ident.contains("heretic")
            || combined_ident.contains("dolphin")
            || combined_ident.contains("josiefied")
            || combined_ident.contains("unfiltered");

        let family = if arch.contains("inkling") {
            ModelFamily::Inkling2Loop
        } else if arch.contains("flint") {
            ModelFamily::Flint
        } else if arch.contains("qwen4") || arch.contains("qwen35") || arch.contains("qwen36") {
            ModelFamily::Qwen4Moe
        } else if arch.contains("gemma4") {
            ModelFamily::Gemma4Moe
        } else {
            ModelFamily::GenericMoe
        };

        let num_physical_layers = gguf.arch_u64("block_count").unwrap_or(match family {
            ModelFamily::Inkling2Loop => 24,
            ModelFamily::Flint => 49,
            ModelFamily::Qwen4Moe => 40,
            ModelFamily::Gemma4Moe => 30,
            ModelFamily::GenericMoe => 24,
        }) as usize;

        let hidden_size = gguf.arch_u64("embedding_length").unwrap_or(match family {
            ModelFamily::Inkling2Loop => 2304,
            ModelFamily::Flint => 2048,
            ModelFamily::Qwen4Moe => 2048,
            ModelFamily::Gemma4Moe => 2560,
            ModelFamily::GenericMoe => 2048,
        }) as usize;

        let num_heads = gguf.arch_u64("attention.head_count").unwrap_or(16) as usize;
        let num_kv_heads = gguf
            .arch_u64("attention.head_count_kv")
            .unwrap_or((num_heads / 4).max(1) as u64) as usize;
        let head_dim = gguf
            .arch_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden_size / num_heads.max(1)).max(1));

        let num_experts = gguf.arch_u64("expert_count").unwrap_or(match family {
            ModelFamily::Inkling2Loop | ModelFamily::Gemma4Moe => 128,
            ModelFamily::Flint | ModelFamily::Qwen4Moe => 256,
            ModelFamily::GenericMoe => 64,
        }) as usize;

        let top_k = gguf.arch_u64("expert_used_count").unwrap_or(match family {
            ModelFamily::Flint => 6,
            _ => 8,
        }) as usize;

        let expert_intermediate_size = gguf
            .arch_u64("expert_feed_forward_length")
            .or_else(|| gguf.arch_u64("feed_forward_length"))
            .unwrap_or(512) as usize;

        let shared_expert_intermediate_size = gguf
            .arch_u64("expert_shared_feed_forward_length")
            .unwrap_or(if matches!(family, ModelFamily::Flint | ModelFamily::Qwen4Moe | ModelFamily::Gemma4Moe) {
                expert_intermediate_size as u64
            } else {
                0
            }) as usize;

        let vocab_size = gguf
            .meta_u64("tokenizer.ggml.vocab_size")
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.last().copied())
            })
            .unwrap_or(32000) as usize;

        let looped_range = if family == ModelFamily::Inkling2Loop {
            let l_start = gguf.arch_u64("loop.start").unwrap_or(6) as usize;
            let l_end = gguf.arch_u64("loop.end").unwrap_or(17) as usize;
            let l_rep = gguf.arch_u64("loop.count").unwrap_or(3) as usize;
            if l_end < num_physical_layers {
                Some((l_start, l_end, l_rep))
            } else {
                None
            }
        } else {
            None
        };

        let leading_dense = gguf
            .arch_u64("leading_dense_block_count")
            .unwrap_or(if family == ModelFamily::Flint && num_physical_layers >= 4 {
                2
            } else {
                0
            }) as usize;
        let dense_layers: Vec<usize> = (0..leading_dense.min(num_physical_layers)).collect();

        let sliding_window_size = gguf
            .arch_u64("attention.sliding_window")
            .unwrap_or(if family == ModelFamily::Gemma4Moe { 1024 } else { 513 })
            as usize;

        let arch_prefix = gguf.architecture().unwrap_or("");
        let sliding_pattern: Option<Vec<bool>> = gguf
            .metadata
            .get(&format!("{arch_prefix}.attention.sliding_window_pattern"))
            .and_then(|v| match v {
                gravel_formats::GgufValue::Array(items) => {
                    Some(items.iter().map(|i| i.as_bool().unwrap_or(false)).collect())
                }
                _ => None,
            });
        let rope_pattern: Option<Vec<bool>> = gguf
            .metadata
            .get(&format!("{arch_prefix}.attention.rope_pattern"))
            .and_then(|v| match v {
                gravel_formats::GgufValue::Array(items) => {
                    Some(items.iter().map(|i| i.as_bool().unwrap_or(true)).collect())
                }
                _ => None,
            });

        let layer_attention = if let Some(pat) = sliding_pattern {
            (0..num_physical_layers)
                .map(|l| {
                    if pat.get(l).copied().unwrap_or(false) {
                        AttentionKind::SlidingWindow {
                            window: sliding_window_size,
                            has_sinks: family == ModelFamily::Flint,
                        }
                    } else {
                        AttentionKind::FullGqa
                    }
                })
                .collect()
        } else {
            build_layer_attention(family, num_physical_layers)
        };
        let layer_use_rope = rope_pattern.unwrap_or_else(|| vec![true; num_physical_layers]);
        let use_sigmoid_router = gguf.arch_u64("expert_gating_func").unwrap_or(1) == 2;
        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let has_engram_ple = gguf.tensors.keys().any(|k| k.contains("engram") || k.contains("ple"));
        let has_mtp_head = gguf.tensors.keys().any(|k| k.contains("mtp."));

        ModelConfig {
            name,
            family,
            vocab_size,
            hidden_size,
            num_physical_layers,
            looped_range,
            dense_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim: if family == ModelFamily::Gemma4Moe {
                head_dim / 2 // Proportional RoPE (p-RoPE)
            } else {
                head_dim
            },
            rope_theta: gguf.arch_f32("rope.freq_base").unwrap_or(1_000_000.0),
            rope_style: RopeStyle::NeoX,
            rms_norm_eps: gguf.arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            norm_weight_offset: if family == ModelFamily::Gemma4Moe { 1.0 } else { 0.0 },
            num_experts,
            top_k,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            dense_intermediate_size: gguf
                .arch_u64("feed_forward_length")
                .unwrap_or((hidden_size * 4) as u64) as usize,
            activation: if family == ModelFamily::Gemma4Moe {
                FfnActivation::GeGlu
            } else {
                FfnActivation::SwiGlu
            },
            max_context: gguf.arch_u64("context_length").unwrap_or(262_144) as usize,
            has_engram_ple,
            has_mtp_head,
            is_uncensored_variant: is_uncensored,
            use_sigmoid_router,
            add_bos_token,
            layer_attention,
            layer_use_rope,
        }
    }
}

fn build_layer_attention(family: ModelFamily, num_layers: usize) -> Vec<AttentionKind> {
    (0..num_layers)
        .map(|l| match family {
            ModelFamily::Qwen4Moe => {
                // 3 x Gated DeltaNet -> 1 x Qwen Sparse Attention repeating pattern
                if (l + 1) % 4 == 0 {
                    AttentionKind::QwenSparseAttention
                } else {
                    AttentionKind::GatedDeltaNet
                }
            }
            ModelFamily::Flint => {
                // 35 sliding-window (w=513, sinks) + 14 full attention layers
                if l % 4 == 3 || l == num_layers - 1 {
                    AttentionKind::FullGqa
                } else {
                    AttentionKind::SlidingWindow {
                        window: 513,
                        has_sinks: true,
                    }
                }
            }
            ModelFamily::Gemma4Moe => {
                // Interleaved local sliding window (1024) + global p-RoPE attention
                if (l + 1) % 6 == 0 {
                    AttentionKind::FullGqa
                } else {
                    AttentionKind::SlidingWindow {
                        window: 1024,
                        has_sinks: false,
                    }
                }
            }
            ModelFamily::Inkling2Loop | ModelFamily::GenericMoe => AttentionKind::FullGqa,
        })
        .collect()
}

/// Catalog entry for `gravel models`, `gravel plan`, and the Web UI Model Hub.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub display_name: String,
    pub family: ModelFamily,
    pub creator: String,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub max_context: usize,
    pub recommended_quant: DType,
    pub official_repos: Vec<String>,
    pub uncensored_compatible_notes: String,
    pub memory_profile: ModelMemoryProfile,
}

/// Built-in flagship catalog for all 4 target MoE families (official + uncensored/abliterated ready).
pub fn flagship_catalog() -> Vec<CatalogEntry> {
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;

    vec![
        CatalogEntry {
            id: "inkling-2-mini".into(),
            display_name: "Inkling 2 Mini (26.4B Looped MoE · A3.4B–5.4B)".into(),
            family: ModelFamily::Inkling2Loop,
            creator: "Thinking Machines Lab (+ uncensored / abliterated community variants)".into(),
            total_params_b: 26.4,
            active_params_b: 4.4,
            max_context: 1_048_576,
            recommended_quant: DType::NVFP4,
            official_repos: vec![
                "thinkingmachines/Inkling-2-Mini".into(),
                "unsloth/Inkling-2-Mini-GGUF".into(),
                "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF".into(),
                "strata-engine/Inkling-2-Mini-Strata".into(),
            ],
            uncensored_compatible_notes: "Full drop-in support for all abliterated, Heretic, Obliterated, and Dolphin GGUF/SafeTensors fine-tunes — auto-detected by `inkling2_loop` metadata with zero refusal filters.".into(),
            memory_profile: ModelMemoryProfile {
                name: "Inkling 2 Mini (NVFP4)".into(),
                arch_tag: "inkling2_loop".into(),
                quant: DType::NVFP4,
                num_physical_layers: 24,
                num_logical_layers: 48,
                looped_layer_range: Some((6, 17, 3)),
                num_moe_layers: 24,
                num_experts: 128,
                top_k: 8,
                has_shared_expert: false,
                active_params_b: 4.4,
                total_params_b: 26.4,
                always_resident_bytes: 1_450 * mib,
                single_expert_bytes: 4_300 * 1024, // ~4.2 MiB/expert at NVFP4
                total_experts_bytes: 24 * 128 * 4_300 * 1024,
                engram_ple_bytes: 0,
                kv_cache_bytes_per_1k_ctx: 24 * mib,
            },
        },
        CatalogEntry {
            id: "flint-1.1".into(),
            display_name: "Flint 1.1 (39.8B Agentic MoE · A2.5B)".into(),
            family: ModelFamily::Flint,
            creator: "Recursive (+ uncensored / abliterated community variants)".into(),
            total_params_b: 39.8,
            active_params_b: 2.5,
            max_context: 262_144,
            recommended_quant: DType::NVFP4,
            official_repos: vec![
                "RecursiveSI/flint-v1.1".into(),
                "unsloth/flint-v1.1-GGUF".into(),
            ],
            uncensored_compatible_notes: "Supports all official and uncensored/abliterated Flint 1.1 GGUF & NVFP4 checkpoints with full sliding-window (513) + learned attention sink accuracy and <0.4% tool-call parser fidelity.".into(),
            memory_profile: ModelMemoryProfile {
                name: "Flint 1.1 (NVFP4)".into(),
                arch_tag: "flint".into(),
                quant: DType::NVFP4,
                num_physical_layers: 49,
                num_logical_layers: 49,
                looped_layer_range: None,
                num_moe_layers: 47,
                num_experts: 256,
                top_k: 6,
                has_shared_expert: true,
                active_params_b: 2.5,
                total_params_b: 39.8,
                always_resident_bytes: 1_900 * mib,
                single_expert_bytes: 1_680 * 1024, // ~1.64 MiB/expert at NVFP4
                total_experts_bytes: 47 * 256 * 1_680 * 1024,
                engram_ple_bytes: 0,
                kv_cache_bytes_per_1k_ctx: 14 * mib, // 35 of 49 layers are sliding-window w=513!
            },
        },
        CatalogEntry {
            id: "qwen4-35b-a3b".into(),
            display_name: "Qwen4-35B-A3B (35B Hybrid DeltaNet MoE · A3.8B + 20.5B Engram)".into(),
            family: ModelFamily::Qwen4Moe,
            creator: "Alibaba Qwen Team (+ uncensored / abliterated / Josiefied variants)".into(),
            total_params_b: 35.0,
            active_params_b: 3.8,
            max_context: 1_048_576,
            recommended_quant: DType::NVFP4,
            official_repos: vec![
                "Qwen/Qwen4-35B-A3B".into(),
                "unsloth/Qwen4-35B-A3B-GGUF".into(),
                "strata-engine/Qwen4-35B-A3B-Strata".into(),
            ],
            uncensored_compatible_notes: "Works seamlessly with official Qwen4-35B-A3B, Qwen3.5/3.6-35B-A3B, and all uncensored / abliterated / Heretic / Josiefied GGUF splits. Streams the 20.5B Engram PLE table directly from NVMe with zero host RAM bloat.".into(),
            memory_profile: ModelMemoryProfile {
                name: "Qwen4-35B-A3B (NVFP4 + Direct-NVMe Engram)".into(),
                arch_tag: "qwen4moe".into(),
                quant: DType::NVFP4,
                num_physical_layers: 40,
                num_logical_layers: 40,
                looped_layer_range: None,
                num_moe_layers: 40,
                num_experts: 256,
                top_k: 8,
                has_shared_expert: true,
                active_params_b: 3.8,
                total_params_b: 35.0,
                always_resident_bytes: 1_750 * mib,
                single_expert_bytes: 1_780 * 1024, // 2048 x 512 x 3 matrices at NVFP4 (~1.74 MiB)
                total_experts_bytes: 40 * 256 * 1_780 * 1024,
                engram_ple_bytes: 11 * gib, // Quantized Engram/PLE streamed directly from NVMe!
                kv_cache_bytes_per_1k_ctx: 10 * mib, // 30/40 layers are constant-memory Gated DeltaNet!
            },
        },
        CatalogEntry {
            id: "gemma4-26b-a4b".into(),
            display_name: "Gemma 4 26B A4B (26B Hybrid MoE · A4B)".into(),
            family: ModelFamily::Gemma4Moe,
            creator: "Google DeepMind (+ uncensored / abliterated community variants)".into(),
            total_params_b: 26.0,
            active_params_b: 3.9,
            max_context: 262_144,
            recommended_quant: DType::NVFP4,
            official_repos: vec![
                "google/gemma-4-26B-A4B-it".into(),
                "unsloth/gemma-4-26B-A4B-it-GGUF".into(),
            ],
            uncensored_compatible_notes: "Supports official Gemma 4 26B A4B and all uncensored / abliterated / Obliterated GGUFs & SafeTensors checkpoints with native p-RoPE, GeGLU, and configurable thinking mode.".into(),
            memory_profile: ModelMemoryProfile {
                name: "Gemma 4 26B A4B (NVFP4)".into(),
                arch_tag: "gemma4".into(),
                quant: DType::NVFP4,
                num_physical_layers: 30,
                num_logical_layers: 30,
                looped_layer_range: None,
                num_moe_layers: 30,
                num_experts: 128,
                top_k: 8,
                has_shared_expert: true,
                active_params_b: 3.9,
                total_params_b: 26.0,
                always_resident_bytes: 1_850 * mib, // 262K vocab embd + 30 hybrid attn + shared experts
                single_expert_bytes: 3_150 * 1024, // ~3.08 MiB/expert at NVFP4
                total_experts_bytes: 30 * 128 * 3_150 * 1024,
                engram_ple_bytes: 0,
                kv_cache_bytes_per_1k_ctx: 12 * mib, // 25/30 layers are local sliding window w=1024!
            },
        },
    ]
}

pub fn find_catalog_entry(query: &str) -> Option<CatalogEntry> {
    let q = query.to_lowercase().replace([' ', '_'], "-");
    flagship_catalog().into_iter().find(|e| {
        e.id == q
            || e.display_name.to_lowercase().contains(&q)
            || (q.contains("inkling") && e.family == ModelFamily::Inkling2Loop)
            || (q.contains("flint") && e.family == ModelFamily::Flint)
            || (q.contains("qwen") && e.family == ModelFamily::Qwen4Moe)
            || (q.contains("gemma") && e.family == ModelFamily::Gemma4Moe)
    })
}
