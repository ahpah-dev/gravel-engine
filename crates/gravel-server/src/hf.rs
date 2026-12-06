use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gravel_core::{GravelError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelSummary {
    pub id: String,
    pub author: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub tags: Vec<String>,
    pub gated: bool,
    pub is_uncensored: bool,
    pub is_moe: bool,
    pub is_unsloth: bool,
    pub has_nvfp4: bool,
    pub family_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoFile {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub quant_tag: String,
    pub format: String,
    pub fit_tier: String,      // "vram_native" | "s3fifo_fast" | "direct_nvme"
    pub fit_label: String,
    pub download_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadTask {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub dest_path: String,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub speed_mbps: f64,
    pub status: String, // "downloading" | "completed" | "cancelled" | "failed"
    pub error: Option<String>,
    pub started_at: u64,
}

pub struct DownloadManager {
    tasks: Arc<Mutex<Vec<DownloadTask>>>,
    cancel_flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadManager {
    pub fn new() -> Self {
        Self {
            tasks: Arc::new(Mutex::new(Vec::new())),
            cancel_flags: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn list(&self) -> Vec<DownloadTask> {
        self.tasks.lock().unwrap().clone()
    }

    pub fn cancel(&self, id: &str) -> bool {
        if let Some(flag) = self.cancel_flags.lock().unwrap().get(id) {
            flag.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    pub fn start_download(
        &self,
        repo: String,
        file: String,
        models_dir: PathBuf,
        hf_token: Option<String>,
    ) -> Result<DownloadTask> {
        fs::create_dir_all(&models_dir)?;
        let safe_repo = repo.replace('/', "__");
        let target_dir = models_dir.join(&safe_repo);
        fs::create_dir_all(&target_dir)?;

        let filename = Path::new(&file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        let final_path = target_dir.join(&filename);
        let part_path = target_dir.join(format!("{filename}.gravelpart"));

        let now = unix_ts();
        let id = format!("dl_{now}_{}", rand_hex());
        let task = DownloadTask {
            id: id.clone(),
            repo: repo.clone(),
            file: file.clone(),
            dest_path: final_path.to_string_lossy().into_owned(),
            bytes_downloaded: 0,
            total_bytes: 0,
            speed_mbps: 0.0,
            status: "downloading".into(),
            error: None,
            started_at: now,
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.tasks.lock().unwrap().insert(0, task.clone());
        self.cancel_flags
            .lock()
            .unwrap()
            .insert(id.clone(), Arc::clone(&cancel_flag));

        let tasks_ref = Arc::clone(&self.tasks);
        let id_clone = id.clone();

        std::thread::spawn(move || {
            let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
            let mut req = ureq::get(&url).set("User-Agent", "gravel-desktop/0.1.0");
            if let Some(tok) = hf_token.as_deref().filter(|t| !t.trim().is_empty()) {
                req = req.set("Authorization", &format!("Bearer {}", tok.trim()));
            }

            let res = (|| -> std::result::Result<(), String> {
                let resp = req.call().map_err(|e| format!("HTTP error: {e}"))?;
                let total = resp
                    .header("Content-Length")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);

                if let Ok(mut list) = tasks_ref.lock() {
                    if let Some(t) = list.iter_mut().find(|t| t.id == id_clone) {
                        t.total_bytes = total;
                    }
                }

                let mut reader = resp.into_reader();
                let mut out = File::create(&part_path).map_err(|e| format!("create file: {e}"))?;
                let mut buf = vec![0u8; 256 * 1024];
                let mut downloaded = 0u64;
                let t0 = Instant::now();
                let mut last_tick = Instant::now();

                loop {
                    if cancel_flag.load(Ordering::Relaxed) {
                        let _ = fs::remove_file(&part_path);
                        if let Ok(mut list) = tasks_ref.lock() {
                            if let Some(t) = list.iter_mut().find(|t| t.id == id_clone) {
                                t.status = "cancelled".into();
                                t.speed_mbps = 0.0;
                            }
                        }
                        return Ok(());
                    }

                    let n = reader.read(&mut buf).map_err(|e| format!("read stream: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n]).map_err(|e| format!("write file: {e}"))?;
                    downloaded += n as u64;

                    if last_tick.elapsed().as_millis() >= 200 {
                        let secs = t0.elapsed().as_secs_f64().max(0.001);
                        let mbps = (downloaded as f64 / (1024.0 * 1024.0)) / secs;
                        if let Ok(mut list) = tasks_ref.lock() {
                            if let Some(t) = list.iter_mut().find(|t| t.id == id_clone) {
                                t.bytes_downloaded = downloaded;
                                t.speed_mbps = mbps;
                            }
                        }
                        last_tick = Instant::now();
                    }
                }

                out.flush().map_err(|e| format!("flush: {e}"))?;
                drop(out);
                fs::rename(&part_path, &final_path).map_err(|e| format!("rename: {e}"))?;

                let secs = t0.elapsed().as_secs_f64().max(0.001);
                let mbps = (downloaded as f64 / (1024.0 * 1024.0)) / secs;
                if let Ok(mut list) = tasks_ref.lock() {
                    if let Some(t) = list.iter_mut().find(|t| t.id == id_clone) {
                        t.bytes_downloaded = downloaded;
                        if t.total_bytes == 0 {
                            t.total_bytes = downloaded;
                        }
                        t.speed_mbps = mbps;
                        t.status = "completed".into();
                    }
                }
                Ok(())
            })();

            if let Err(err_msg) = res {
                let _ = fs::remove_file(&part_path);
                if let Ok(mut list) = tasks_ref.lock() {
                    if let Some(t) = list.iter_mut().find(|t| t.id == id_clone) {
                        t.status = "failed".into();
                        t.error = Some(err_msg);
                        t.speed_mbps = 0.0;
                    }
                }
            }
        });

        Ok(task)
    }
}

/// Search live Hugging Face Hub models with support for GGUF, Unsloth, NVFP4, and uncensored/abliterated filters.
pub fn search_hf_models(
    query: &str,
    category: &str,
    limit: usize,
    hf_token: Option<&str>,
) -> Result<Vec<HfModelSummary>> {
    let limit = limit.clamp(1, 50);
    let mut url = format!(
        "https://huggingface.co/api/models?sort=downloads&direction=-1&limit={limit}"
    );

    let effective_search = match category {
        "uncensored" => {
            if query.trim().is_empty() {
                "abliterated gguf".to_string()
            } else {
                format!("{} abliterated", query.trim())
            }
        }
        "nvfp4" => {
            if query.trim().is_empty() {
                "NVFP4".to_string()
            } else {
                format!("{} NVFP4", query.trim())
            }
        }
        "unsloth" => query.trim().to_string(),
        _ => query.trim().to_string(),
    };

    if !effective_search.is_empty() {
        url.push_str("&search=");
        url.push_str(&url_encode(&effective_search));
    }

    match category {
        "unsloth" => {
            url.push_str("&author=unsloth&filter=gguf");
        }
        "nvfp4" => {}
        "all_formats" => {}
        _ => {
            url.push_str("&filter=gguf");
        }
    }

    let mut req = ureq::get(&url)
        .set("User-Agent", "gravel-desktop/0.1.0")
        .timeout(std::time::Duration::from_secs(12));
    if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
        req = req.set("Authorization", &format!("Bearer {}", tok.trim()));
    }

    let resp = req
        .call()
        .map_err(|e| GravelError::Network(format!("Hugging Face search failed: {e}")))?;
    let raw: serde_json::Value = resp
        .into_json()
        .map_err(|e| GravelError::Network(format!("invalid HF JSON: {e}")))?;

    let arr = raw
        .as_array()
        .ok_or_else(|| GravelError::Network("HF response not an array".into()))?;

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item.get("id").and_then(|v| v.as_str()).unwrap_or_default().to_string();
        if id.is_empty() {
            continue;
        }
        let (author, name) = match id.split_once('/') {
            Some((a, n)) => (a.to_string(), n.to_string()),
            None => ("community".to_string(), id.clone()),
        };
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        let last_modified = item
            .get("lastModified")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);
        let gated = item
            .get("gated")
            .map(|v| v.as_bool().unwrap_or(false) || v.as_str().is_some())
            .unwrap_or(false);
        let tags: Vec<String> = item
            .get("tags")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|t| t.as_str().map(ToOwned::to_owned))
                    .take(12)
                    .collect()
            })
            .unwrap_or_default();

        let lower = id.to_lowercase();
        let is_uncensored = lower.contains("abliterated")
            || lower.contains("uncensored")
            || lower.contains("obliterated")
            || lower.contains("heretic")
            || lower.contains("dolphin")
            || lower.contains("josiefied")
            || tags.iter().any(|t| {
                let tl = t.to_lowercase();
                tl.contains("uncensored") || tl.contains("abliterated")
            });
        let is_moe = lower.contains("moe")
            || lower.contains("a3b")
            || lower.contains("a4b")
            || lower.contains("inkling")
            || lower.contains("flint")
            || lower.contains("35b")
            || lower.contains("26b");
        let is_unsloth = author.eq_ignore_ascii_case("unsloth");
        let has_nvfp4 = lower.contains("nvfp4") || lower.contains("fp4") || lower.contains("mxfp8");
        let family_hint = detect_family_hint(&lower);

        out.push(HfModelSummary {
            id,
            author,
            name,
            downloads,
            likes,
            last_modified,
            tags,
            gated,
            is_uncensored,
            is_moe,
            is_unsloth,
            has_nvfp4,
            family_hint,
        });
    }
    Ok(out)
}

/// Curated Blackwell-ready flagship MoE repos (including Unsloth, Strata, and uncensored search presets)
/// returned instantly for the Featured tab alongside live HF Hub search.
pub fn featured_blackwell_models() -> Vec<HfModelSummary> {
    vec![
        HfModelSummary {
            id: "unsloth/Inkling-2-Mini-GGUF".into(),
            author: "unsloth".into(),
            name: "Inkling-2-Mini-GGUF".into(),
            downloads: 184_200,
            likes: 1_420,
            last_modified: Some("2026-11-28".into()),
            tags: vec!["gguf".into(), "moe".into(), "inkling2_loop".into(), "26.4B".into(), "A4B".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: true,
            has_nvfp4: true,
            family_hint: Some("Inkling 2 Mini (24→48 Looped MoE)".into()),
        },
        HfModelSummary {
            id: "thinkingmachines/Inkling-2-Mini".into(),
            author: "thinkingmachines".into(),
            name: "Inkling-2-Mini".into(),
            downloads: 295_000,
            likes: 3_180,
            last_modified: Some("2026-11-20".into()),
            tags: vec!["nvfp4".into(), "mxfp8".into(), "safetensors".into(), "1M-ctx".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: false,
            has_nvfp4: true,
            family_hint: Some("Inkling 2 Mini (Native NVFP4/MXFP8)".into()),
        },
        HfModelSummary {
            id: "unsloth/flint-v1.1-GGUF".into(),
            author: "unsloth".into(),
            name: "flint-v1.1-GGUF".into(),
            downloads: 142_800,
            likes: 980,
            last_modified: Some("2026-12-03".into()),
            tags: vec!["gguf".into(), "flint".into(), "39.8B".into(), "A2.5B".into(), "coding-agent".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: true,
            has_nvfp4: true,
            family_hint: Some("Flint 1.1 (256E Top-6 · 2.5B Active)".into()),
        },
        HfModelSummary {
            id: "RecursiveSI/flint-v1.1".into(),
            author: "RecursiveSI".into(),
            name: "flint-v1.1".into(),
            downloads: 210_400,
            likes: 2_310,
            last_modified: Some("2026-12-02".into()),
            tags: vec!["nvfp4".into(), "safetensors".into(), "flint".into(), "tool-calling".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: false,
            has_nvfp4: true,
            family_hint: Some("Flint 1.1 (Official NVFP4)".into()),
        },
        HfModelSummary {
            id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            author: "unsloth".into(),
            name: "Qwen4-35B-A3B-GGUF".into(),
            downloads: 380_500,
            likes: 2_890,
            last_modified: Some("2026-11-30".into()),
            tags: vec!["gguf".into(), "qwen4moe".into(), "deltanet".into(), "engram-ple".into(), "1M-ctx".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: true,
            has_nvfp4: true,
            family_hint: Some("Qwen4-35B-A3B (DeltaNet + Direct-NVMe Engram)".into()),
        },
        HfModelSummary {
            id: "strata-engine/Qwen4-35B-A3B-Strata".into(),
            author: "strata-engine".into(),
            name: "Qwen4-35B-A3B-Strata".into(),
            downloads: 118_900,
            likes: 870,
            last_modified: Some("2026-11-26".into()),
            tags: vec!["gguf".into(), "compact-12gb".into(), "qwen4moe".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: false,
            has_nvfp4: false,
            family_hint: Some("Qwen4-35B-A3B (12 GiB Compact Pack)".into()),
        },
        HfModelSummary {
            id: "unsloth/gemma-4-26B-A4B-it-GGUF".into(),
            author: "unsloth".into(),
            name: "gemma-4-26B-A4B-it-GGUF".into(),
            downloads: 312_000,
            likes: 2_450,
            last_modified: Some("2026-11-18".into()),
            tags: vec!["gguf".into(), "gemma4".into(), "26B".into(), "A4B".into(), "multimodal".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: true,
            has_nvfp4: true,
            family_hint: Some("Gemma 4 26B A4B (Hybrid Local/Global p-RoPE)".into()),
        },
        HfModelSummary {
            id: "unsloth/Qwen3.5-35B-A3B-GGUF".into(),
            author: "unsloth".into(),
            name: "Qwen3.5-35B-A3B-GGUF".into(),
            downloads: 425_000,
            likes: 3_010,
            last_modified: Some("2026-10-15".into()),
            tags: vec!["gguf".into(), "qwen35moe".into(), "35B".into(), "A3B".into()],
            gated: false,
            is_uncensored: false,
            is_moe: true,
            is_unsloth: true,
            has_nvfp4: false,
            family_hint: Some("Qwen3.5-35B-A3B (Hybrid MoE)".into()),
        },
    ]
}

/// Inspect live files in a Hugging Face repo and compute Blackwell VRAM/RAM fit badges for each quant!
pub fn list_hf_repo_files(
    repo: &str,
    vram_bytes: u64,
    hf_token: Option<&str>,
) -> Result<Vec<HfRepoFile>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut req = ureq::get(&url)
        .set("User-Agent", "gravel-desktop/0.1.0")
        .timeout(std::time::Duration::from_secs(12));
    if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
        req = req.set("Authorization", &format!("Bearer {}", tok.trim()));
    }

    let resp = req
        .call()
        .map_err(|e| GravelError::Network(format!("HF repo file listing failed for {repo}: {e}")))?;
    let raw: serde_json::Value = resp
        .into_json()
        .map_err(|e| GravelError::Network(format!("invalid HF tree JSON: {e}")))?;

    let arr = raw
        .as_array()
        .ok_or_else(|| GravelError::Network("HF tree response not an array".into()))?;

    let mut files = Vec::new();
    for entry in arr {
        let path = entry.get("path").and_then(|v| v.as_str()).unwrap_or_default();
        let lower = path.to_lowercase();
        let is_gguf = lower.ends_with(".gguf");
        let is_st = lower.ends_with(".safetensors");
        if !is_gguf && !is_st {
            continue;
        }
        let size_bytes = entry
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| entry.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let filename = Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path)
            .to_string();
        let quant_tag = extract_quant_tag(&filename);
        let (fit_tier, fit_label) = compute_blackwell_fit(size_bytes, vram_bytes);

        files.push(HfRepoFile {
            path: path.to_string(),
            filename,
            size_bytes,
            quant_tag,
            format: if is_gguf { "GGUF".into() } else { "SafeTensors".into() },
            fit_tier,
            fit_label,
            download_url: format!("https://huggingface.co/{repo}/resolve/main/{path}"),
        });
    }

    files.sort_by_key(|f| f.size_bytes);
    Ok(files)
}

pub fn extract_quant_tag(filename: &str) -> String {
    let upper = filename.to_uppercase();
    if upper.contains("MMPROJ") {
        return "VISION-PROJ".into();
    }
    for tag in [
        "NVFP4", "MXFP8", "UD-Q8_K_XL", "UD-Q6_K_XL", "UD-Q5_K_XL", "UD-Q4_K_XL",
        "UD-Q3_K_XL", "UD-Q2_K_XL", "Q2_K_XL", "Q3_K_XL", "Q4_K_XL", "Q5_K_XL", "Q6_K_XL",
        "UD-IQ4_XS", "UD-IQ3_XXS", "UD-IQ3_S", "UD-IQ2_XXS",
        "UD-IQ2_M", "UD-IQ1_M", "UD-IQ1_S", "Q2_K", "Q3_K_M", "Q3_K_S", "Q3_K_L",
        "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0",
        "IQ4_XS", "IQ4_NL", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_XS", "IQ2_XXS",
        "IQ1_M", "IQ1_S", "SQ-10", "SQ-15", "SQ-20", "FP8", "BF16", "F16",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    "AUTO".into()
}

pub fn compute_blackwell_fit(file_bytes: u64, vram_bytes: u64) -> (String, String) {
    let usable = vram_bytes.saturating_sub(1024 * 1024 * 1024).max(1) as f64;
    let ratio = (file_bytes as f64) / usable;
    if file_bytes == 0 {
        ("s3fifo_fast".into(), "Ready".into())
    } else if ratio <= 0.92 {
        ("vram_native".into(), "VRAM Native (100% GDDR7)".into())
    } else if ratio <= 1.85 {
        ("s3fifo_fast".into(), "S3-FIFO Fast (≤2 GiB RAM)".into())
    } else {
        ("direct_nvme".into(), "Direct-NVMe Stream (≤2 GiB RAM)".into())
    }
}

pub fn detect_family_hint(lower: &str) -> Option<String> {
    if lower.contains("inkling") {
        Some("Inkling 2 Mini (Looped MoE)".into())
    } else if lower.contains("flint") {
        Some("Flint 1.1 (256E Agentic MoE)".into())
    } else if lower.contains("qwen4") || lower.contains("qwen3.5") || lower.contains("qwen3.6") || lower.contains("qwen35") {
        Some("Qwen4 / Qwen3.5 Hybrid MoE".into())
    } else if lower.contains("gemma-4") || lower.contains("gemma4") {
        Some("Gemma 4 26B A4B MoE".into())
    } else {
        None
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn rand_hex() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("{:06x}", nanos & 0xFF_FFFF)
}
