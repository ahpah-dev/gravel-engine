use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use gravel_formats::GgufFile;
use gravel_models::ModelConfig;
use serde::{Deserialize, Serialize};

use crate::hf::{compute_blackwell_fit, extract_quant_tag};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelEntry {
    pub path: String,
    pub filename: String,
    pub display_name: String,
    pub source: String, // "Gravel Library" | "HF Hub Cache" | "LM Studio" | "Strata" | "Custom Folder"
    pub size_bytes: u64,
    pub format: String,
    pub quant_tag: String,
    pub family: String,
    pub is_uncensored: bool,
    pub num_layers: Option<usize>,
    pub num_experts: Option<usize>,
    pub top_k: Option<usize>,
    pub fit_tier: String,
    pub fit_label: String,
}

/// Automatically discover local GGUF models across Gravel's library, Hugging Face Hub cache,
/// LM Studio, Strata, and user-configured folders (just like Unsloth Desktop).
pub fn scan_local_models(
    models_dir: &Path,
    extra_dirs: &[PathBuf],
    vram_bytes: u64,
) -> Vec<LocalModelEntry> {
    let mut roots: Vec<(PathBuf, &'static str)> = vec![
        (models_dir.to_path_buf(), "Gravel Library"),
        (PathBuf::from("models"), "Gravel Library"),
    ];

    if let Some(home) = home_dir() {
        roots.push((home.join(".gravel").join("models"), "Gravel Library"));
        roots.push((home.join(".cache").join("huggingface").join("hub"), "HF Hub Cache"));
        roots.push((home.join(".cache").join("lm-studio").join("models"), "LM Studio"));
        roots.push((home.join(".lmstudio").join("models"), "LM Studio"));
        roots.push((home.join(".strata").join("models"), "Strata"));
        roots.push((home.join("Downloads").join("qwen38-rtx5070").join("models"), "Local Downloads"));
    }

    for extra in extra_dirs {
        roots.push((extra.clone(), "Custom Folder"));
    }

    let mut seen = HashSet::new();
    let mut results = Vec::new();

    for (root, source) in roots {
        if !root.exists() {
            continue;
        }
        walk_dir_models(&root, source, 0, 5, vram_bytes, &mut seen, &mut results);
    }

    results.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    results
}

fn walk_dir_models(
    dir: &Path,
    source: &str,
    depth: usize,
    max_depth: usize,
    vram_bytes: u64,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<LocalModelEntry>,
) {
    if depth > max_depth {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_dir_models(&path, source, depth + 1, max_depth, vram_bytes, seen, out);
            continue;
        }
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        if !ext.eq_ignore_ascii_case("gguf") {
            continue;
        }
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen.insert(canon) {
            continue;
        }
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        // Skip secondary split shards (-00002-of-00002) since Gravel auto-loads them from part 1
        if filename.contains("-of-") && !filename.contains("-00001-of-") {
            continue;
        }
        // Skip tiny vision projectors as standalone LLM entries
        if filename.to_lowercase().contains("mmproj") {
            continue;
        }

        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let quant_tag = extract_quant_tag(&filename);
        let (fit_tier, fit_label) = compute_blackwell_fit(size_bytes, vram_bytes);

        let (display_name, family, is_uncensored, num_layers, num_experts, top_k) =
            match GgufFile::open(&path) {
                Ok(gguf) => {
                    let cfg = ModelConfig::from_gguf(&gguf);
                    (
                        cfg.name,
                        format!("{:?}", cfg.family),
                        cfg.is_uncensored_variant,
                        Some(cfg.num_physical_layers),
                        Some(cfg.num_experts),
                        Some(cfg.top_k),
                    )
                }
                Err(_) => {
                    let lower = filename.to_lowercase();
                    let unc = lower.contains("abliterated")
                        || lower.contains("uncensored")
                        || lower.contains("heretic")
                        || lower.contains("obliterated")
                        || lower.contains("dolphin");
                    (
                        filename.trim_end_matches(".gguf").to_string(),
                        "GGUF".into(),
                        unc,
                        None,
                        None,
                        None,
                    )
                }
            };

        out.push(LocalModelEntry {
            path: path.to_string_lossy().into_owned(),
            filename,
            display_name,
            source: source.to_string(),
            size_bytes,
            format: "GGUF".into(),
            quant_tag,
            family,
            is_uncensored,
            num_layers,
            num_experts,
            top_k,
            fit_tier,
            fit_label,
        });
    }
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

pub fn default_models_dir() -> PathBuf {
    home_dir()
        .map(|h| h.join(".gravel").join("models"))
        .unwrap_or_else(|| PathBuf::from("models"))
}
