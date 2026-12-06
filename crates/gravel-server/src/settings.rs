use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::scanner::{default_models_dir, home_dir};

fn default_thinking_mode() -> String {
    "balanced".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopSettings {
    pub models_dir: String,
    pub extra_scan_dirs: Vec<String>,
    pub hf_token: String,
    pub default_ram_cap_gb: f64,
    pub default_context_length: usize,
    pub use_direct_io: bool,
    pub prefer_gpu: bool,
    #[serde(default = "default_thinking_mode")]
    pub thinking_mode: String,
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir().to_string_lossy().into_owned(),
            extra_scan_dirs: Vec::new(),
            hf_token: std::env::var("HF_TOKEN").unwrap_or_default(),
            default_ram_cap_gb: 2.0,
            default_context_length: 32_768,
            use_direct_io: true,
            prefer_gpu: true,
            thinking_mode: default_thinking_mode(),
        }
    }
}

impl DesktopSettings {
    fn config_path() -> PathBuf {
        home_dir()
            .map(|h| h.join(".gravel").join("settings.json"))
            .unwrap_or_else(|| PathBuf::from(".gravel-settings.json"))
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<Self>(&text) {
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self).unwrap_or_default();
        fs::write(path, json)
    }
}
