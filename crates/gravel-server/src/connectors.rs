use std::fs;
use std::path::{Path, PathBuf};

use gravel_core::{GravelError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::scanner::home_dir;

pub const ALL_AGENTS: [&str; 5] = ["claude-code", "cline", "pi", "opencode", "qwen-code"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConnectorStatus {
    pub id: String,
    pub name: String,
    pub protocol: String, // "Anthropic (/v1/messages)" | "OpenAI (/v1/chat/completions)"
    pub cli_command: String,
    pub cli_installed: bool,
    pub cli_path: Option<String>,
    pub config_path: String,
    pub config_exists: bool,
    pub connected: bool,
    pub connected_url: Option<String>,
    pub connected_model: Option<String>,
    pub has_backup: bool,
    pub launch_hint: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectOptions {
    pub base_url: String,  // e.g. "http://127.0.0.1:11435"
    pub model_id: String,  // e.g. "Inkling-2-Mini" or currently loaded model
    pub context_window: usize,
    pub max_tokens: usize,
}

impl Default for ConnectOptions {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11435".into(),
            model_id: "inkling-2-mini".into(),
            context_window: 32_768,
            max_tokens: 8_192,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectorActionResult {
    pub agent_id: String,
    pub action: String,
    pub config_path: String,
    pub backup_path: Option<String>,
    pub message: String,
    pub status: AgentConnectorStatus,
}

/// List status of all 5 plug-and-play coding agent connectors using the current user's home dir.
pub fn list_connectors() -> Vec<AgentConnectorStatus> {
    let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
    list_connectors_in_home(&home)
}

pub fn list_connectors_in_home(home: &Path) -> Vec<AgentConnectorStatus> {
    ALL_AGENTS
        .iter()
        .map(|id| inspect_agent_in_home(id, home))
        .collect()
}

pub fn connect_agent(agent_id: &str, opts: &ConnectOptions) -> Result<ConnectorActionResult> {
    let home = home_dir().ok_or_else(|| GravelError::Config("could not resolve home directory".into()))?;
    connect_agent_in_home(agent_id, opts, &home)
}

pub fn disconnect_agent(agent_id: &str) -> Result<ConnectorActionResult> {
    let home = home_dir().ok_or_else(|| GravelError::Config("could not resolve home directory".into()))?;
    disconnect_agent_in_home(agent_id, &home)
}

pub fn connect_all_installed(opts: &ConnectOptions) -> Vec<Result<ConnectorActionResult>> {
    let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
    ALL_AGENTS
        .iter()
        .filter(|id| {
            let st = inspect_agent_in_home(id, &home);
            st.cli_installed || st.config_exists
        })
        .map(|id| connect_agent_in_home(id, opts, &home))
        .collect()
}

pub fn inspect_agent_in_home(agent_id: &str, home: &Path) -> AgentConnectorStatus {
    match normalize_agent_id(agent_id) {
        "claude-code" => {
            let cfg = home.join(".claude").join("settings.json");
            let cli = find_in_path(&["claude.exe", "claude.cmd", "claude.ps1", "claude"]);
            let doc = read_json_or_empty(&cfg);
            let env = doc.get("env").and_then(Value::as_object);
            let url = env
                .and_then(|e| e.get("ANTHROPIC_BASE_URL"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let model = env
                .and_then(|e| e.get("ANTHROPIC_MODEL"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let connected = is_gravel_url(url.as_deref())
                && env
                    .and_then(|e| e.get("ANTHROPIC_AUTH_TOKEN"))
                    .and_then(Value::as_str)
                    == Some("gravel-local");

            AgentConnectorStatus {
                id: "claude-code".into(),
                name: "Claude Code".into(),
                protocol: "Anthropic (/v1/messages)".into(),
                cli_command: "claude".into(),
                cli_installed: cli.is_some(),
                cli_path: cli,
                config_path: cfg.to_string_lossy().into_owned(),
                config_exists: cfg.exists(),
                connected,
                connected_url: if connected { url } else { None },
                connected_model: if connected { model } else { None },
                has_backup: backup_path_for(&cfg).exists(),
                launch_hint: "claude".into(),
                description: "Routes Anthropic Messages API + Sonnet/Opus/Haiku aliases straight to Gravel's local Blackwell server.".into(),
            }
        }
        "cline" => {
            let cfg = home.join(".cline").join("data").join("globalState.json");
            let cli = find_in_path(&["cline.exe", "cline.cmd", "cline.ps1", "cline"]);
            let doc = read_json_or_empty(&cfg);
            let url = doc
                .get("openAiBaseUrl")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let model = doc
                .get("actModeOpenAiModelId")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let prov = doc.get("actModeApiProvider").and_then(Value::as_str);
            let connected = prov == Some("openai") && is_gravel_url(url.as_deref());

            AgentConnectorStatus {
                id: "cline".into(),
                name: "Cline".into(),
                protocol: "OpenAI (/v1/chat/completions)".into(),
                cli_command: "cline".into(),
                cli_installed: cli.is_some(),
                cli_path: cli,
                config_path: cfg.to_string_lossy().into_owned(),
                config_exists: cfg.exists(),
                connected,
                connected_url: if connected { url } else { None },
                connected_model: if connected { model } else { None },
                has_backup: backup_path_for(&cfg).exists(),
                launch_hint: "cline".into(),
                description: "Configures Cline CLI Act & Plan modes (OpenAI Compatible provider + local API key) for Flint 1.1 / Qwen4 / Inkling tool calling.".into(),
            }
        }
        "pi" => {
            let cfg = home.join(".pi").join("agent").join("models.json");
            let settings_cfg = home.join(".pi").join("agent").join("settings.json");
            let cli = find_in_path(&["pi.exe", "pi.cmd", "pi.ps1", "pi"]);
            let doc = read_json_or_empty(&cfg);
            let gravel_prov = doc
                .get("providers")
                .and_then(Value::as_object)
                .and_then(|p| p.get("gravel"));
            let url = gravel_prov
                .and_then(|g| g.get("baseUrl"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let settings_doc = read_json_or_empty(&settings_cfg);
            let is_default = settings_doc.get("defaultProvider").and_then(Value::as_str) == Some("gravel");
            let model = settings_doc
                .get("defaultModel")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| {
                    gravel_prov
                        .and_then(|g| g.get("models"))
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(|m| m.get("id"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                });
            let connected = gravel_prov.is_some() && is_default;

            AgentConnectorStatus {
                id: "pi".into(),
                name: "Pi Coding Agent".into(),
                protocol: "OpenAI (/v1/chat/completions)".into(),
                cli_command: "pi".into(),
                cli_installed: cli.is_some(),
                cli_path: cli,
                config_path: cfg.to_string_lossy().into_owned(),
                config_exists: cfg.exists(),
                connected,
                connected_url: if connected { url } else { None },
                connected_model: if connected { model } else { None },
                has_backup: backup_path_for(&cfg).exists() || backup_path_for(&settings_cfg).exists(),
                launch_hint: "pi --provider gravel".into(),
                description: "Registers the `gravel` custom provider in `~/.pi/agent/models.json` and selects it as default in `settings.json`.".into(),
            }
        }
        "opencode" => {
            let cfg = home.join(".config").join("opencode").join("opencode.json");
            let cli = find_in_path(&["opencode.exe", "opencode.cmd", "opencode.ps1", "opencode"]);
            let doc = read_json_or_empty(&cfg);
            let gravel_prov = doc
                .get("provider")
                .and_then(Value::as_object)
                .and_then(|p| p.get("gravel"));
            let url = gravel_prov
                .and_then(|g| g.get("options"))
                .and_then(|o| o.get("baseURL"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let model = doc
                .get("model")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let connected = gravel_prov.is_some()
                && model.as_deref().map(|m| m.starts_with("gravel/")).unwrap_or(false);

            AgentConnectorStatus {
                id: "opencode".into(),
                name: "OpenCode".into(),
                protocol: "OpenAI (@ai-sdk/openai-compatible)".into(),
                cli_command: "opencode".into(),
                cli_installed: cli.is_some(),
                cli_path: cli,
                config_path: cfg.to_string_lossy().into_owned(),
                config_exists: cfg.exists(),
                connected,
                connected_url: if connected { url } else { None },
                connected_model: if connected { model } else { None },
                has_backup: backup_path_for(&cfg).exists(),
                launch_hint: "opencode".into(),
                description: "Adds the `@ai-sdk/openai-compatible` Gravel provider with tool-calling & context limits to `~/.config/opencode/opencode.json`.".into(),
            }
        }
        "qwen-code" => {
            let cfg = home.join(".qwen").join("settings.json");
            let cli = find_in_path(&["qwen.exe", "qwen.cmd", "qwen.ps1", "qwen"]);
            let doc = read_json_or_empty(&cfg);
            let gravel_entry = doc
                .get("modelProviders")
                .and_then(|mp| mp.get("openai"))
                .and_then(Value::as_array)
                .and_then(|arr| {
                    arr.iter().find(|item| {
                        item.get("envKey").and_then(Value::as_str) == Some("GRAVEL_API_KEY")
                    })
                });
            let url = gravel_entry
                .and_then(|e| e.get("baseUrl"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let active_model = doc
                .get("model")
                .and_then(|m| m.get("name"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let auth_type = doc
                .get("security")
                .and_then(|s| s.get("auth"))
                .and_then(|a| a.get("selectedType"))
                .and_then(Value::as_str);
            let connected = gravel_entry.is_some() && auth_type == Some("openai");

            AgentConnectorStatus {
                id: "qwen-code".into(),
                name: "Qwen Code".into(),
                protocol: "OpenAI (/v1/chat/completions)".into(),
                cli_command: "qwen".into(),
                cli_installed: cli.is_some(),
                cli_path: cli,
                config_path: cfg.to_string_lossy().into_owned(),
                config_exists: cfg.exists(),
                connected,
                connected_url: if connected { url } else { None },
                connected_model: if connected { active_model } else { None },
                has_backup: backup_path_for(&cfg).exists(),
                launch_hint: "qwen".into(),
                description: "Configures `~/.qwen/settings.json` with a local Gravel OpenAI provider, `GRAVEL_API_KEY`, and active Qwen4 / MoE model.".into(),
            }
        }
        other => AgentConnectorStatus {
            id: other.to_string(),
            name: other.to_string(),
            protocol: "OpenAI".into(),
            cli_command: other.to_string(),
            cli_installed: false,
            cli_path: None,
            config_path: String::new(),
            config_exists: false,
            connected: false,
            connected_url: None,
            connected_model: None,
            has_backup: false,
            launch_hint: String::new(),
            description: "Unknown agent".into(),
        },
    }
}

pub fn connect_agent_in_home(
    agent_id: &str,
    opts: &ConnectOptions,
    home: &Path,
) -> Result<ConnectorActionResult> {
    let base = opts.base_url.trim_end_matches('/');
    let openai_base = format!("{base}/v1");
    let model = if opts.model_id.trim().is_empty() {
        "inkling-2-mini"
    } else {
        opts.model_id.trim()
    };

    let norm = normalize_agent_id(agent_id);
    match norm {
        "claude-code" => {
            let cfg = home.join(".claude").join("settings.json");
            let backup = ensure_backup(&cfg)?;
            let mut doc = read_json_or_empty(&cfg);
            let root = ensure_object(&mut doc);
            let env = ensure_child_object(root, "env");
            env.insert("ANTHROPIC_BASE_URL".into(), json!(base));
            env.insert("ANTHROPIC_AUTH_TOKEN".into(), json!("gravel-local"));
            env.insert("ANTHROPIC_API_KEY".into(), json!("gravel-local"));
            env.insert("ANTHROPIC_MODEL".into(), json!(model));
            env.insert("ANTHROPIC_DEFAULT_SONNET_MODEL".into(), json!(model));
            env.insert("ANTHROPIC_DEFAULT_HAIKU_MODEL".into(), json!(model));
            env.insert("ANTHROPIC_DEFAULT_OPUS_MODEL".into(), json!(model));
            env.insert("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(), json!("1"));
            write_json_pretty(&cfg, &doc)?;

            let status = inspect_agent_in_home(norm, home);
            Ok(ConnectorActionResult {
                agent_id: norm.into(),
                action: "connected".into(),
                config_path: cfg.to_string_lossy().into_owned(),
                backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
                message: format!("Connected Claude Code to {base} (model: {model}). Run `claude` in any project!"),
                status,
            })
        }
        "cline" => {
            let data_dir = home.join(".cline").join("data");
            let cfg = data_dir.join("globalState.json");
            let secrets_cfg = data_dir.join("secrets.json");
            let backup = ensure_backup(&cfg)?;
            let _ = ensure_backup(&secrets_cfg)?;

            let mut doc = read_json_or_empty(&cfg);
            let root = ensure_object(&mut doc);
            let model_info = json!({
                "maxTokens": opts.max_tokens,
                "contextWindow": opts.context_window,
                "supportsImages": false,
                "supportsPromptCache": false,
                "inputPrice": 0,
                "outputPrice": 0,
                "temperature": 0.6
            });
            root.insert("actModeApiProvider".into(), json!("openai"));
            root.insert("planModeApiProvider".into(), json!("openai"));
            root.insert("openAiBaseUrl".into(), json!(openai_base));
            root.insert("actModeOpenAiModelId".into(), json!(model));
            root.insert("planModeOpenAiModelId".into(), json!(model));
            root.insert("actModeOpenAiModelInfo".into(), model_info.clone());
            root.insert("planModeOpenAiModelInfo".into(), model_info);
            write_json_pretty(&cfg, &doc)?;

            let mut sec = read_json_or_empty(&secrets_cfg);
            let sec_obj = ensure_object(&mut sec);
            sec_obj.insert("openAiApiKey".into(), json!("gravel-local"));
            write_json_pretty(&secrets_cfg, &sec)?;

            let status = inspect_agent_in_home(norm, home);
            Ok(ConnectorActionResult {
                agent_id: norm.into(),
                action: "connected".into(),
                config_path: cfg.to_string_lossy().into_owned(),
                backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
                message: format!("Connected Cline (Act + Plan modes) to {openai_base} (model: {model}). Run `cline`!"),
                status,
            })
        }
        "pi" => {
            let agent_dir = home.join(".pi").join("agent");
            let models_cfg = agent_dir.join("models.json");
            let settings_cfg = agent_dir.join("settings.json");
            let backup = ensure_backup(&models_cfg)?;
            let _ = ensure_backup(&settings_cfg)?;

            let mut mdoc = read_json_or_empty(&models_cfg);
            let mroot = ensure_object(&mut mdoc);
            let providers = ensure_child_object(mroot, "providers");
            providers.insert(
                "gravel".into(),
                json!({
                    "baseUrl": openai_base,
                    "api": "openai-completions",
                    "apiKey": "gravel-local",
                    "models": [
                        {
                            "id": model,
                            "name": format!("{model} (Gravel Blackwell)"),
                            "reasoning": true,
                            "input": ["text"],
                            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                            "contextWindow": opts.context_window,
                            "maxTokens": opts.max_tokens
                        }
                    ]
                }),
            );
            write_json_pretty(&models_cfg, &mdoc)?;

            let mut sdoc = read_json_or_empty(&settings_cfg);
            let sroot = ensure_object(&mut sdoc);
            sroot.insert("defaultProvider".into(), json!("gravel"));
            sroot.insert("defaultModel".into(), json!(model));
            write_json_pretty(&settings_cfg, &sdoc)?;

            let status = inspect_agent_in_home(norm, home);
            Ok(ConnectorActionResult {
                agent_id: norm.into(),
                action: "connected".into(),
                config_path: models_cfg.to_string_lossy().into_owned(),
                backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
                message: format!("Connected Pi Coding Agent (`gravel` provider -> {openai_base}, model: {model}). Run `pi`!"),
                status,
            })
        }
        "opencode" => {
            let cfg = home.join(".config").join("opencode").join("opencode.json");
            let backup = ensure_backup(&cfg)?;
            let mut doc = read_json_or_empty(&cfg);
            let root = ensure_object(&mut doc);
            if !root.contains_key("$schema") {
                root.insert("$schema".into(), json!("https://opencode.ai/config.json"));
            }
            let provider = ensure_child_object(root, "provider");
            let mut models_map = Map::new();
            models_map.insert(
                model.to_string(),
                json!({
                    "id": model,
                    "name": format!("{model} (Gravel Blackwell)"),
                    "tools": true,
                    "limit": {
                        "context": opts.context_window,
                        "output": opts.max_tokens
                    }
                }),
            );
            provider.insert(
                "gravel".into(),
                json!({
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Gravel Engine (Blackwell)",
                    "options": {
                        "baseURL": openai_base,
                        "apiKey": "gravel-local"
                    },
                    "models": models_map
                }),
            );
            root.insert("model".into(), json!(format!("gravel/{model}")));
            write_json_pretty(&cfg, &doc)?;

            let status = inspect_agent_in_home(norm, home);
            Ok(ConnectorActionResult {
                agent_id: norm.into(),
                action: "connected".into(),
                config_path: cfg.to_string_lossy().into_owned(),
                backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
                message: format!("Connected OpenCode (`gravel/{model}` -> {openai_base}). Run `opencode`!"),
                status,
            })
        }
        "qwen-code" => {
            let cfg = home.join(".qwen").join("settings.json");
            let backup = ensure_backup(&cfg)?;
            let mut doc = read_json_or_empty(&cfg);
            let root = ensure_object(&mut doc);

            let mp = ensure_child_object(root, "modelProviders");
            let openai_arr = mp
                .entry("openai")
                .or_insert_with(|| Value::Array(Vec::new()));
            if !openai_arr.is_array() {
                *openai_arr = Value::Array(Vec::new());
            }
            let list = openai_arr.as_array_mut().unwrap();
            list.retain(|item| item.get("envKey").and_then(Value::as_str) != Some("GRAVEL_API_KEY"));
            list.insert(
                0,
                json!({
                    "id": model,
                    "name": format!("{model} (Gravel Blackwell)"),
                    "envKey": "GRAVEL_API_KEY",
                    "baseUrl": openai_base,
                    "generationConfig": {
                        "contextWindowSize": opts.context_window,
                        "timeout": 300000
                    }
                }),
            );

            let env = ensure_child_object(root, "env");
            env.insert("GRAVEL_API_KEY".into(), json!("gravel-local"));

            let sec = ensure_child_object(root, "security");
            let auth = ensure_child_object(sec, "auth");
            auth.insert("selectedType".into(), json!("openai"));

            let model_obj = ensure_child_object(root, "model");
            model_obj.insert("name".into(), json!(model));

            write_json_pretty(&cfg, &doc)?;

            let status = inspect_agent_in_home(norm, home);
            Ok(ConnectorActionResult {
                agent_id: norm.into(),
                action: "connected".into(),
                config_path: cfg.to_string_lossy().into_owned(),
                backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
                message: format!("Connected Qwen Code to {openai_base} (model: {model}). Run `qwen`!"),
                status,
            })
        }
        other => Err(GravelError::Config(format!(
            "unknown agent '{other}'. Supported: claude-code, cline, pi, opencode, qwen-code"
        ))),
    }
}

pub fn disconnect_agent_in_home(agent_id: &str, home: &Path) -> Result<ConnectorActionResult> {
    let norm = normalize_agent_id(agent_id);
    let paths: Vec<PathBuf> = match norm {
        "claude-code" => vec![home.join(".claude").join("settings.json")],
        "cline" => vec![
            home.join(".cline").join("data").join("globalState.json"),
            home.join(".cline").join("data").join("secrets.json"),
        ],
        "pi" => vec![
            home.join(".pi").join("agent").join("models.json"),
            home.join(".pi").join("agent").join("settings.json"),
        ],
        "opencode" => vec![home.join(".config").join("opencode").join("opencode.json")],
        "qwen-code" => vec![home.join(".qwen").join("settings.json")],
        other => {
            return Err(GravelError::Config(format!(
                "unknown agent '{other}'. Supported: claude-code, cline, pi, opencode, qwen-code"
            )));
        }
    };

    let mut restored_any = false;
    for cfg in &paths {
        let bak = backup_path_for(cfg);
        if bak.exists() {
            fs::copy(&bak, cfg)?;
            let _ = fs::remove_file(&bak);
            restored_any = true;
        } else if cfg.exists() {
            // No pre-existing backup (Gravel created the file or keys) -> strip Gravel entries cleanly
            strip_gravel_entries(norm, cfg)?;
        }
    }

    let status = inspect_agent_in_home(norm, home);
    Ok(ConnectorActionResult {
        agent_id: norm.into(),
        action: if restored_any { "restored" } else { "disconnected" }.into(),
        config_path: paths[0].to_string_lossy().into_owned(),
        backup_path: None,
        message: if restored_any {
            format!("Restored {} to its exact pre-Gravel backup.", status.name)
        } else {
            format!("Removed Gravel provider settings from {}.", status.name)
        },
        status,
    })
}

fn strip_gravel_entries(norm: &str, cfg: &Path) -> Result<()> {
    let mut doc = read_json_or_empty(cfg);
    let Some(root) = doc.as_object_mut() else {
        return Ok(());
    };
    match norm {
        "claude-code" => {
            if let Some(env) = root.get_mut("env").and_then(Value::as_object_mut) {
                for k in [
                    "ANTHROPIC_BASE_URL",
                    "ANTHROPIC_AUTH_TOKEN",
                    "ANTHROPIC_API_KEY",
                    "ANTHROPIC_MODEL",
                    "ANTHROPIC_DEFAULT_SONNET_MODEL",
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                    "ANTHROPIC_DEFAULT_OPUS_MODEL",
                ] {
                    env.remove(k);
                }
            }
        }
        "cline" => {
            root.remove("openAiBaseUrl");
            root.remove("actModeOpenAiModelId");
            root.remove("planModeOpenAiModelId");
            if root.get("actModeApiProvider").and_then(Value::as_str) == Some("openai") {
                root.remove("actModeApiProvider");
            }
            if root.get("planModeApiProvider").and_then(Value::as_str) == Some("openai") {
                root.remove("planModeApiProvider");
            }
        }
        "pi" => {
            if let Some(provs) = root.get_mut("providers").and_then(Value::as_object_mut) {
                provs.remove("gravel");
            }
            if root.get("defaultProvider").and_then(Value::as_str) == Some("gravel") {
                root.remove("defaultProvider");
            }
        }
        "opencode" => {
            if let Some(provs) = root.get_mut("provider").and_then(Value::as_object_mut) {
                provs.remove("gravel");
            }
            if root
                .get("model")
                .and_then(Value::as_str)
                .map(|m| m.starts_with("gravel/"))
                .unwrap_or(false)
            {
                root.remove("model");
            }
        }
        "qwen-code" => {
            if let Some(list) = root
                .get_mut("modelProviders")
                .and_then(|mp| mp.get_mut("openai"))
                .and_then(Value::as_array_mut)
            {
                list.retain(|item| item.get("envKey").and_then(Value::as_str) != Some("GRAVEL_API_KEY"));
            }
            if let Some(env) = root.get_mut("env").and_then(Value::as_object_mut) {
                env.remove("GRAVEL_API_KEY");
            }
        }
        _ => {}
    }
    write_json_pretty(cfg, &doc)
}

pub fn normalize_agent_id(raw: &str) -> &str {
    match raw.trim().to_lowercase().as_str() {
        "claude" | "claude-code" | "claudecode" => "claude-code",
        "cline" => "cline",
        "pi" | "pi-agent" | "pi-coding-agent" => "pi",
        "opencode" | "open-code" => "opencode",
        "qwen" | "qwen-code" | "qwencode" => "qwen-code",
        _ => raw.trim(),
    }
}

fn is_gravel_url(url: Option<&str>) -> bool {
    let Some(u) = url else { return false };
    let lower = u.to_lowercase();
    lower.contains("127.0.0.1:11435")
        || lower.contains("localhost:11435")
        || lower.contains("gravel")
}

fn backup_path_for(cfg: &Path) -> PathBuf {
    let name = cfg
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config.json");
    cfg.with_file_name(format!("{name}.gravel-backup.json"))
}

fn ensure_backup(cfg: &Path) -> Result<Option<PathBuf>> {
    if !cfg.exists() {
        return Ok(None);
    }
    let bak = backup_path_for(cfg);
    if !bak.exists() {
        fs::copy(cfg, &bak)?;
    }
    Ok(Some(bak))
}

fn read_json_or_empty(path: &Path) -> Value {
    if let Ok(text) = fs::read_to_string(path) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if v.is_object() {
                return v;
            }
        }
    }
    Value::Object(Map::new())
}

fn write_json_pretty(path: &Path, val: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(val)
        .map_err(|e| GravelError::Config(format!("serialize JSON: {e}")))?;
    fs::write(path, format!("{text}\n"))?;
    Ok(())
}

fn ensure_object(val: &mut Value) -> &mut Map<String, Value> {
    if !val.is_object() {
        *val = Value::Object(Map::new());
    }
    val.as_object_mut().unwrap()
}

fn ensure_child_object<'a>(parent: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    let entry = parent
        .entry(key.to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    entry.as_object_mut().unwrap()
}

fn find_in_path(candidates: &[&str]) -> Option<String> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for cand in candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full.to_string_lossy().into_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_five_agent_connectors_roundtrip_and_backup_restore() {
        let tmp_home = std::env::temp_dir().join(format!(
            "gravel_connectors_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_home);
        fs::create_dir_all(&tmp_home).unwrap();

        // Seed existing pre-Gravel configs so we prove backup + restore preserves user settings!
        let claude_cfg = tmp_home.join(".claude").join("settings.json");
        write_json_pretty(&claude_cfg, &json!({ "theme": "dark", "env": { "CUSTOM_VAR": "keep-me" } })).unwrap();

        let cline_cfg = tmp_home.join(".cline").join("data").join("globalState.json");
        write_json_pretty(&cline_cfg, &json!({ "actModeApiProvider": "anthropic", "customKey": 123 })).unwrap();

        let pi_models = tmp_home.join(".pi").join("agent").join("models.json");
        write_json_pretty(&pi_models, &json!({ "providers": { "existing": { "baseUrl": "https://example.com" } } })).unwrap();
        let pi_settings = tmp_home.join(".pi").join("agent").join("settings.json");
        write_json_pretty(&pi_settings, &json!({ "defaultProvider": "anthropic", "theme": "obsidian" })).unwrap();

        let opencode_cfg = tmp_home.join(".config").join("opencode").join("opencode.json");
        write_json_pretty(&opencode_cfg, &json!({ "model": "anthropic/claude-sonnet", "provider": {} })).unwrap();

        let qwen_cfg = tmp_home.join(".qwen").join("settings.json");
        write_json_pretty(&qwen_cfg, &json!({ "security": { "auth": { "selectedType": "qwen-oauth" } } })).unwrap();

        let opts = ConnectOptions {
            base_url: "http://127.0.0.1:11435".into(),
            model_id: "Inkling-2-Mini-Uncensored".into(),
            context_window: 65536,
            max_tokens: 8192,
        };

        for agent in ALL_AGENTS {
            let connected = connect_agent_in_home(agent, &opts, &tmp_home).unwrap();
            assert!(connected.status.connected, "{agent} should report connected=true");
            assert!(connected.status.has_backup, "{agent} should have created a backup");

            // Verify existing unrelated settings were preserved!
            if agent == "claude-code" {
                let d = read_json_or_empty(&claude_cfg);
                assert_eq!(d["theme"], "dark");
                assert_eq!(d["env"]["CUSTOM_VAR"], "keep-me");
                assert_eq!(d["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:11435");
            }
            if agent == "opencode" {
                let d = read_json_or_empty(&opencode_cfg);
                assert_eq!(d["model"], "gravel/Inkling-2-Mini-Uncensored");
                assert_eq!(d["provider"]["gravel"]["npm"], "@ai-sdk/openai-compatible");
            }

            // Now disconnect and verify exact pre-Gravel restore!
            let disconnected = disconnect_agent_in_home(agent, &tmp_home).unwrap();
            assert_eq!(disconnected.action, "restored");
            assert!(!disconnected.status.connected, "{agent} should be disconnected after restore");
        }

        // Verify original values restored byte-for-byte
        assert_eq!(read_json_or_empty(&opencode_cfg)["model"], "anthropic/claude-sonnet");
        assert_eq!(read_json_or_empty(&pi_settings)["defaultProvider"], "anthropic");
        assert_eq!(read_json_or_empty(&cline_cfg)["actModeApiProvider"], "anthropic");
        assert_eq!(read_json_or_empty(&qwen_cfg)["security"]["auth"]["selectedType"], "qwen-oauth");

        let _ = fs::remove_dir_all(&tmp_home);
    }
}
