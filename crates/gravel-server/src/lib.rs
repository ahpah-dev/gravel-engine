pub mod connectors;
pub mod hf;
pub mod scanner;
pub mod settings;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gravel_cache::CacheStats;
use gravel_core::{plan_placement, GpuProfile, HostHardware, Result};
use gravel_cuda::{BlackwellRuntime, CudaDriver};
use gravel_models::{
    find_catalog_entry, flagship_catalog, parse_assistant_output, EngineConfig, GravelEngine,
    SamplingParams, ThinkingMode,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tower_http::cors::CorsLayer;

use crate::connectors::{
    connect_agent, connect_all_installed, disconnect_agent, list_connectors, ConnectOptions,
    ALL_AGENTS,
};
use crate::hf::{featured_blackwell_models, list_hf_repo_files, search_hf_models, DownloadManager};
use crate::scanner::scan_local_models;
use crate::settings::DesktopSettings;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const LOGO_SVG: &str = include_str!("../../../assets/gravel-logo-mark.svg");
const LOGO_JPG: &[u8] = include_bytes!("../../../assets/gravel-logo.jpg");

#[derive(Debug, Clone, Default)]
struct ModelStatusSnapshot {
    loaded_model: Option<String>,
    loaded_family: Option<String>,
    loaded_uncensored: bool,
    direct_io: bool,
    cache: CacheStats,
}

impl ModelStatusSnapshot {
    fn from_engine(eng: &GravelEngine) -> Self {
        Self {
            loaded_model: Some(eng.config.name.clone()),
            loaded_family: Some(format!("{:?}", eng.config.family)),
            loaded_uncensored: eng.config.is_uncensored_variant,
            direct_io: eng.is_direct_io_active(),
            cache: eng.cache_stats(),
        }
    }

    fn empty(direct_io: bool, ram_cap_bytes: u64) -> Self {
        Self {
            loaded_model: None,
            loaded_family: None,
            loaded_uncensored: false,
            direct_io,
            cache: CacheStats {
                ram_cap_bytes,
                ..Default::default()
            },
        }
    }
}

struct GeneratingGuard(Arc<AtomicBool>);

impl Drop for GeneratingGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<Option<GravelEngine>>>,
    pub loaded_path: Arc<Mutex<Option<String>>>,
    pub settings: Arc<Mutex<DesktopSettings>>,
    pub downloads: Arc<DownloadManager>,
    pub active_cancel: Arc<AtomicBool>,
    pub active_generating: Arc<AtomicBool>,
    status_snapshot: Arc<RwLock<ModelStatusSnapshot>>,
    pub gpu: Option<GpuProfile>,
    pub host: HostHardware,
    pub ram_cap_bytes: u64,
}

#[derive(Debug, Serialize)]
struct StatusResponse {
    engine: &'static str,
    version: &'static str,
    gpu: Option<GpuProfileDto>,
    host: HostHardware,
    ram_cap_bytes: u64,
    loaded_model: Option<String>,
    loaded_path: Option<String>,
    loaded_family: Option<String>,
    loaded_uncensored: bool,
    direct_io: bool,
    generating: bool,
    cache: CacheStats,
}

#[derive(Debug, Serialize)]
struct GpuProfileDto {
    name: String,
    sm_arch: String,
    vram_bytes: u64,
    free_vram_bytes: u64,
    sm_count: i32,
    mem_bandwidth_gbps: f64,
    native_nvfp4: bool,
    native_fp8: bool,
    is_blackwell: bool,
}

impl From<&GpuProfile> for GpuProfileDto {
    fn from(g: &GpuProfile) -> Self {
        Self {
            name: g.name.clone(),
            sm_arch: g.sm_arch(),
            vram_bytes: g.vram_bytes,
            free_vram_bytes: g.free_vram_bytes,
            sm_count: g.sm_count,
            mem_bandwidth_gbps: g.mem_bandwidth_gbps,
            native_nvfp4: g.native_nvfp4,
            native_fp8: g.native_fp8,
            is_blackwell: g.is_blackwell,
        }
    }
}

#[derive(Debug, Deserialize)]
struct PlanQuery {
    model: Option<String>,
    ctx: Option<usize>,
    ram_cap_gb: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct HfSearchQuery {
    q: Option<String>,
    category: Option<String>,
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct HfFilesQuery {
    repo: String,
}

#[derive(Debug, Deserialize)]
struct HfDownloadReq {
    repo: String,
    file: String,
}

#[derive(Debug, Deserialize)]
struct ConnectorReq {
    base_url: Option<String>,
    model_id: Option<String>,
    context_window: Option<usize>,
    max_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct LoadModelReq {
    path: String,
    context_length: Option<usize>,
    ram_cap_gb: Option<f64>,
    use_direct_io: Option<bool>,
    prefer_gpu: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
    thinking_mode: Option<String>,
    thinking_budget: Option<usize>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageReq {
    model: Option<String>,
    system: Option<String>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

pub fn build_router(
    engine: Option<GravelEngine>,
    loaded_path: Option<String>,
    ram_cap_bytes: u64,
) -> Router {
    let gpu = CudaDriver::load().ok().and_then(|d| d.probe_device(0).ok());
    let host = HostHardware::detect();
    let mut settings = DesktopSettings::load();
    if ram_cap_bytes > 0 {
        settings.default_ram_cap_gb = ram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    }

    let active_ram_cap = (settings.default_ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let initial_snapshot = match engine.as_ref() {
        Some(eng) => ModelStatusSnapshot::from_engine(eng),
        None => ModelStatusSnapshot::empty(settings.use_direct_io, active_ram_cap),
    };

    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
        loaded_path: Arc::new(Mutex::new(loaded_path)),
        settings: Arc::new(Mutex::new(settings)),
        downloads: Arc::new(DownloadManager::new()),
        active_cancel: Arc::new(AtomicBool::new(false)),
        active_generating: Arc::new(AtomicBool::new(false)),
        status_snapshot: Arc::new(RwLock::new(initial_snapshot)),
        gpu,
        host,
        ram_cap_bytes,
    };

    Router::new()
        // Gravel Desktop Studio UI + Brand Assets
        .route("/", get(index_handler))
        .route("/assets/logo.svg", get(logo_svg_handler))
        .route("/assets/logo.jpg", get(logo_jpg_handler))
        .route(
            "/health",
            get(|| async { Json(serde_json::json!({ "status": "ok", "engine": "gravel" })) }),
        )
        // Telemetry, Planner, Hardware Benchmark, Instant Chat Stop
        .route("/api/status", get(status_handler))
        .route("/api/chat/stop", post(chat_stop_handler))
        .route("/api/catalog", get(|| async { Json(flagship_catalog()) }))
        .route("/api/plan", get(plan_handler))
        .route("/api/bench", post(bench_handler))
        // Hugging Face Hub Library & Download Manager
        .route("/api/hf/search", get(hf_search_handler))
        .route("/api/hf/files", get(hf_files_handler))
        .route("/api/hf/download", post(hf_download_handler))
        .route("/api/downloads", get(downloads_list_handler))
        .route("/api/downloads/:id/cancel", post(downloads_cancel_handler))
        // Local Multi-Cache Model Library & Hot Loader
        .route("/api/local-models", get(local_models_handler))
        .route("/api/models/load", post(load_model_handler))
        .route("/api/models/unload", post(unload_model_handler))
        // 1-Click Plug & Play Agent Connectors (Claude Code, Cline, Pi, OpenCode, Qwen Code)
        .route("/api/connectors", get(connectors_list_handler))
        .route("/api/connectors/connect-all", post(connectors_connect_all_handler))
        .route("/api/connectors/disconnect-all", post(connectors_disconnect_all_handler))
        .route("/api/connectors/:id/connect", post(connector_connect_handler))
        .route("/api/connectors/:id/disconnect", post(connector_disconnect_handler))
        // Desktop Settings
        .route("/api/settings", get(get_settings_handler).post(save_settings_handler))
        // OpenAI-compatible API
        .route("/v1/models", get(openai_models_handler))
        .route("/v1/chat/completions", post(openai_chat_handler))
        // Anthropic-compatible API (Claude Code / Cline / OpenCode)
        .route("/v1/messages", post(anthropic_messages_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn serve(
    addr: SocketAddr,
    engine: Option<GravelEngine>,
    ram_cap_bytes: u64,
) -> Result<()> {
    let app = build_router(engine, None, ram_cap_bytes);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Gravel Engine listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn index_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn logo_svg_handler() -> Response {
    ([(header::CONTENT_TYPE, "image/svg+xml")], LOGO_SVG).into_response()
}

async fn logo_jpg_handler() -> Response {
    ([(header::CONTENT_TYPE, "image/jpeg")], LOGO_JPG).into_response()
}

async fn chat_stop_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.active_cancel.store(true, Ordering::SeqCst);
    Json(serde_json::json!({
        "status": "stopping",
        "cancelled": true
    }))
}

async fn status_handler(State(state): State<AppState>) -> Json<StatusResponse> {
    let path_guard = state.loaded_path.lock().await;
    let settings = state.settings.lock().await;
    let active_ram_cap = (settings.default_ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;

    // Never block `/api/status` behind an in-flight inference lock.
    let snap = if let Ok(guard) = state.engine.try_lock() {
        let fresh = if let Some(eng) = guard.as_ref() {
            ModelStatusSnapshot::from_engine(eng)
        } else {
            ModelStatusSnapshot::empty(settings.use_direct_io, active_ram_cap)
        };
        if let Ok(mut cached) = state.status_snapshot.write() {
            *cached = fresh.clone();
        }
        fresh
    } else {
        state
            .status_snapshot
            .read()
            .map(|s| s.clone())
            .unwrap_or_else(|_| ModelStatusSnapshot::empty(settings.use_direct_io, active_ram_cap))
    };

    Json(StatusResponse {
        engine: "gravel-engine",
        version: env!("CARGO_PKG_VERSION"),
        gpu: state.gpu.as_ref().map(GpuProfileDto::from),
        host: state.host.clone(),
        ram_cap_bytes: active_ram_cap,
        loaded_model: snap.loaded_model,
        loaded_path: path_guard.clone(),
        loaded_family: snap.loaded_family,
        loaded_uncensored: snap.loaded_uncensored,
        direct_io: snap.direct_io,
        generating: state.active_generating.load(Ordering::Relaxed),
        cache: snap.cache,
    })
}

async fn plan_handler(State(state): State<AppState>, Query(q): Query<PlanQuery>) -> Response {
    let model_id = q.model.as_deref().unwrap_or("inkling-2-mini");
    let Some(entry) = find_catalog_entry(model_id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("unknown model {model_id}") })),
        )
            .into_response();
    };
    let gpu = state
        .gpu
        .clone()
        .unwrap_or_else(|| GpuProfile::preset("rtx5070").unwrap());
    let ctx = q.ctx.unwrap_or(32_768);
    let ram_cap = q
        .ram_cap_gb
        .map(|gb| (gb * 1024.0 * 1024.0 * 1024.0) as u64)
        .unwrap_or(state.ram_cap_bytes);
    let plan = plan_placement(
        &entry.memory_profile,
        &gpu,
        &state.host,
        ctx,
        Some(ram_cap),
        1024 * 1024 * 1024,
    );
    Json(plan).into_response()
}

async fn bench_handler() -> Response {
    let res = tokio::task::spawn_blocking(|| {
        let rt = BlackwellRuntime::new(0)?;
        rt.benchmark_hardware()
    })
    .await;

    match res {
        Ok(Ok(b)) => Json(serde_json::json!({
            "gpu_name": b.gpu_name,
            "sm_arch": b.sm_arch,
            "gddr_bandwidth_gbps": b.gddr_bandwidth_gbps,
            "pcie_h2d_dma_gbps": b.pcie_h2d_dma_gbps,
            "nvfp4_gemv_2048_us": b.nvfp4_gemv_2048_us,
            "nvfp4_effective_gbps": b.nvfp4_effective_gbps,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn hf_search_handler(
    State(state): State<AppState>,
    Query(q): Query<HfSearchQuery>,
) -> Response {
    let query_str = q.q.unwrap_or_default();
    let category = q.category.unwrap_or_else(|| "featured".into());
    let limit = q.limit.unwrap_or(24);

    if category == "featured" && query_str.trim().is_empty() {
        return Json(serde_json::json!({
            "source": "curated_blackwell",
            "models": featured_blackwell_models()
        }))
        .into_response();
    }

    let token = {
        let s = state.settings.lock().await;
        if s.hf_token.trim().is_empty() {
            None
        } else {
            Some(s.hf_token.clone())
        }
    };

    let cat_clone = category.clone();
    let res = tokio::task::spawn_blocking(move || {
        search_hf_models(&query_str, &cat_clone, limit, token.as_deref())
    })
    .await;

    match res {
        Ok(Ok(models)) => Json(serde_json::json!({
            "source": "huggingface_live",
            "models": models
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({
                "error": e.to_string(),
                "models": featured_blackwell_models()
            })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn hf_files_handler(
    State(state): State<AppState>,
    Query(q): Query<HfFilesQuery>,
) -> Response {
    let vram = state
        .gpu
        .as_ref()
        .map(|g| g.vram_bytes)
        .unwrap_or(12 * 1024 * 1024 * 1024);
    let token = {
        let s = state.settings.lock().await;
        if s.hf_token.trim().is_empty() {
            None
        } else {
            Some(s.hf_token.clone())
        }
    };

    let repo = q.repo.clone();
    let res = tokio::task::spawn_blocking(move || {
        list_hf_repo_files(&repo, vram, token.as_deref())
    })
    .await;

    match res {
        Ok(Ok(files)) => Json(serde_json::json!({
            "repo": q.repo,
            "files": files
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn hf_download_handler(
    State(state): State<AppState>,
    Json(req): Json<HfDownloadReq>,
) -> Response {
    let (models_dir, token) = {
        let s = state.settings.lock().await;
        let tok = if s.hf_token.trim().is_empty() {
            None
        } else {
            Some(s.hf_token.clone())
        };
        (PathBuf::from(&s.models_dir), tok)
    };

    match state
        .downloads
        .start_download(req.repo, req.file, models_dir, token)
    {
        Ok(task) => Json(task).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn downloads_list_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "downloads": state.downloads.list() }))
}

async fn downloads_cancel_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Json<serde_json::Value> {
    let cancelled = state.downloads.cancel(&id);
    Json(serde_json::json!({ "id": id, "cancelled": cancelled }))
}

async fn local_models_handler(State(state): State<AppState>) -> Response {
    let (models_dir, extra_dirs) = {
        let s = state.settings.lock().await;
        (
            PathBuf::from(&s.models_dir),
            s.extra_scan_dirs.iter().map(PathBuf::from).collect::<Vec<_>>(),
        )
    };
    let vram = state
        .gpu
        .as_ref()
        .map(|g| g.vram_bytes)
        .unwrap_or(12 * 1024 * 1024 * 1024);

    let res = tokio::task::spawn_blocking(move || scan_local_models(&models_dir, &extra_dirs, vram))
        .await
        .unwrap_or_default();

    Json(serde_json::json!({ "models": res })).into_response()
}

async fn load_model_handler(
    State(state): State<AppState>,
    Json(req): Json<LoadModelReq>,
) -> Response {
    let settings = state.settings.lock().await.clone();
    let ram_gb = req.ram_cap_gb.unwrap_or(settings.default_ram_cap_gb);
    let cfg = EngineConfig {
        context_length: req.context_length.unwrap_or(settings.default_context_length),
        ram_cap_bytes: (ram_gb * 1024.0 * 1024.0 * 1024.0) as usize,
        vram_expert_slots: 1024,
        use_direct_io: req.use_direct_io.unwrap_or(settings.use_direct_io),
        prefer_gpu: req.prefer_gpu.unwrap_or(settings.prefer_gpu),
        gpu_ordinal: 0,
    };

    let path = req.path.clone();
    let loaded = tokio::task::spawn_blocking(move || GravelEngine::load_gguf(&path, cfg)).await;

    match loaded {
        Ok(Ok(eng)) => {
            let name = eng.config.name.clone();
            let family = format!("{:?}", eng.config.family);
            let gpu_active = eng.is_gpu_active();
            let direct_io = eng.is_direct_io_active();
            let snap = ModelStatusSnapshot::from_engine(&eng);
            state.active_cancel.store(true, Ordering::SeqCst);
            *state.engine.lock().await = Some(eng);
            *state.loaded_path.lock().await = Some(req.path.clone());
            if let Ok(mut cached) = state.status_snapshot.write() {
                *cached = snap;
            }
            Json(serde_json::json!({
                "status": "loaded",
                "name": name,
                "family": family,
                "path": req.path,
                "gpu_active": gpu_active,
                "direct_io": direct_io
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn unload_model_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.active_cancel.store(true, Ordering::SeqCst);
    *state.engine.lock().await = None;
    *state.loaded_path.lock().await = None;
    let settings = state.settings.lock().await;
    let active_ram_cap = (settings.default_ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    if let Ok(mut cached) = state.status_snapshot.write() {
        *cached = ModelStatusSnapshot::empty(settings.use_direct_io, active_ram_cap);
    }
    Json(serde_json::json!({ "status": "unloaded" }))
}

async fn connectors_list_handler() -> Json<serde_json::Value> {
    let list = tokio::task::spawn_blocking(list_connectors)
        .await
        .unwrap_or_default();
    Json(serde_json::json!({ "connectors": list }))
}

async fn resolve_connect_options(state: &AppState, req: Option<ConnectorReq>) -> ConnectOptions {
    let loaded_model = state
        .engine
        .lock()
        .await
        .as_ref()
        .map(|e| e.config.name.clone());
    let settings = state.settings.lock().await.clone();

    let req = req.unwrap_or(ConnectorReq {
        base_url: None,
        model_id: None,
        context_window: None,
        max_tokens: None,
    });

    ConnectOptions {
        base_url: req
            .base_url
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11435".into()),
        model_id: req
            .model_id
            .filter(|s| !s.trim().is_empty())
            .or(loaded_model)
            .unwrap_or_else(|| "inkling-2-mini".into()),
        context_window: req.context_window.unwrap_or(settings.default_context_length),
        max_tokens: req.max_tokens.unwrap_or(8_192),
    }
}

async fn connector_connect_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<ConnectorReq>>,
) -> Response {
    let opts = resolve_connect_options(&state, body.map(|j| j.0)).await;
    let res = tokio::task::spawn_blocking(move || connect_agent(&id, &opts)).await;
    match res {
        Ok(Ok(action)) => Json(action).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn connector_disconnect_handler(AxumPath(id): AxumPath<String>) -> Response {
    let res = tokio::task::spawn_blocking(move || disconnect_agent(&id)).await;
    match res {
        Ok(Ok(action)) => Json(action).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn connectors_connect_all_handler(
    State(state): State<AppState>,
    body: Option<Json<ConnectorReq>>,
) -> Response {
    let opts = resolve_connect_options(&state, body.map(|j| j.0)).await;
    let results = tokio::task::spawn_blocking(move || connect_all_installed(&opts))
        .await
        .unwrap_or_default();
    let mut connected = Vec::new();
    let mut errors = Vec::new();
    for r in results {
        match r {
            Ok(a) => connected.push(a),
            Err(e) => errors.push(e.to_string()),
        }
    }
    Json(serde_json::json!({
        "connected": connected,
        "errors": errors,
        "connectors": list_connectors()
    }))
    .into_response()
}

async fn connectors_disconnect_all_handler() -> Response {
    let res = tokio::task::spawn_blocking(|| {
        let mut restored = Vec::new();
        for id in ALL_AGENTS {
            if let Ok(a) = disconnect_agent(id) {
                restored.push(a);
            }
        }
        restored
    })
    .await
    .unwrap_or_default();
    Json(serde_json::json!({
        "restored": res,
        "connectors": list_connectors()
    }))
    .into_response()
}

async fn get_settings_handler(State(state): State<AppState>) -> Json<DesktopSettings> {
    Json(state.settings.lock().await.clone())
}

async fn save_settings_handler(
    State(state): State<AppState>,
    Json(new_settings): Json<DesktopSettings>,
) -> Response {
    if let Err(e) = new_settings.save() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response();
    }
    *state.settings.lock().await = new_settings.clone();
    Json(new_settings).into_response()
}

async fn openai_models_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.engine.lock().await;
    let now = unix_ts();
    let mut data = Vec::new();
    if let Some(eng) = guard.as_ref() {
        data.push(serde_json::json!({
            "id": eng.config.name,
            "object": "model",
            "created": now,
            "owned_by": "gravel-local"
        }));
    } else {
        for entry in flagship_catalog() {
            data.push(serde_json::json!({
                "id": entry.id,
                "object": "model",
                "created": now,
                "owned_by": "gravel-catalog"
            }));
        }
    }
    Json(serde_json::json!({ "object": "list", "data": data }))
}

/// Strips `<think>...</think>`, `<|thought|>...</|thought|>`, and `<|thought|>...<|/thought|>`
/// blocks (including any trailing unclosed block from an aborted turn) from prior assistant
/// messages so multi-turn chats never re-feed old reasoning traces.
pub fn strip_thinking_blocks(text: &str) -> String {
    let mut out = text.to_string();
    for (open, closes) in [
        ("<think>", &["</think>"][..]),
        ("<|thought|>", &["</|thought|>", "<|/thought|>"][..]),
    ] {
        while let Some(start) = out.find(open) {
            let after_open = start + open.len();
            let close_match = closes
                .iter()
                .filter_map(|c| out[after_open..].find(c).map(|pos| (pos, c.len())))
                .min_by_key(|(pos, _)| *pos);
            if let Some((rel_end, close_len)) = close_match {
                out.replace_range(start..after_open + rel_end + close_len, "");
            } else {
                out.truncate(start);
                break;
            }
        }
    }
    out.trim().to_string()
}

fn is_currently_thinking(text: &str) -> bool {
    let last_open = text.rfind("<think>").max(text.rfind("<|thought|>"));
    let Some(open_pos) = last_open else {
        return false;
    };
    let last_close = text
        .rfind("</think>")
        .max(text.rfind("</|thought|>"))
        .max(text.rfind("<|/thought|>"));
    match last_close {
        Some(close_pos) => open_pos > close_pos,
        None => true,
    }
}

fn parse_thinking_mode(mode: &str) -> ThinkingMode {
    match mode.trim().to_ascii_lowercase().as_str() {
        "instant" => ThinkingMode::Instant,
        "deep" => ThinkingMode::Deep,
        _ => ThinkingMode::Balanced,
    }
}

fn resolve_thinking_budget(mode: ThinkingMode, requested: Option<usize>) -> usize {
    requested.unwrap_or_else(|| mode.default_budget())
}

fn format_chat_prompt(
    messages: &[ChatMessage],
    system: Option<&str>,
    family: gravel_models::ModelFamily,
    thinking_mode: Option<&str>,
) -> String {
    let instant_mode = thinking_mode
        .map(|m| m.eq_ignore_ascii_case("instant"))
        .unwrap_or(false);
    let mut prompt = String::new();
    match family {
        gravel_models::ModelFamily::Flint => {
            if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
                prompt.push_str(&format!("<|system|>{sys}"));
            }
            for m in messages {
                match m.role.as_str() {
                    "system" => prompt.push_str(&format!("<|system|>{}", m.content)),
                    "user" => prompt.push_str(&format!("<|user|>{}", m.content)),
                    "assistant" => {
                        let clean = strip_thinking_blocks(&m.content);
                        prompt.push_str(&format!("<|assistant|>{clean}"));
                    }
                    _ => prompt.push_str(&format!("<|observation|>{}", m.content)),
                }
            }
            prompt.push_str("<|assistant|>");
            if instant_mode {
                prompt.push_str("<think></think>\n");
            }
        }
        gravel_models::ModelFamily::Gemma4Moe => {
            if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
                prompt.push_str(&format!("<start_of_turn>system\n{sys}<end_of_turn>\n"));
            }
            for m in messages {
                if m.role == "assistant" {
                    let clean = strip_thinking_blocks(&m.content);
                    prompt.push_str(&format!("<start_of_turn>model\n{clean}<end_of_turn>\n"));
                } else {
                    prompt.push_str(&format!(
                        "<start_of_turn>{}\n{}<end_of_turn>\n",
                        m.role, m.content
                    ));
                }
            }
            prompt.push_str("<start_of_turn>model\n");
        }
        _ => {
            if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
                prompt.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
            }
            for m in messages {
                if m.role == "assistant" {
                    let clean = strip_thinking_blocks(&m.content);
                    prompt.push_str(&format!("<|im_start|>assistant\n{clean}<|im_end|>\n"));
                } else {
                    prompt.push_str(&format!(
                        "<|im_start|>{}\n{}<|im_end|>\n",
                        m.role, m.content
                    ));
                }
            }
            prompt.push_str("<|im_start|>assistant\n");
            if instant_mode && matches!(family, gravel_models::ModelFamily::GenericMoe) {
                prompt.push_str("<think></think>\n");
            }
        }
    }
    prompt
}

async fn openai_chat_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let default_mode = state.settings.lock().await.thinking_mode.clone();

    let family = {
        let guard = state.engine.lock().await;
        let Some(eng) = guard.as_ref() else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "error": {
                        "message": "No model is currently loaded. Open the HF Model Library or My Models tab to download or load any GGUF (Inkling 2 Mini, Flint 1.1, Qwen4-35B-A3B, Gemma 4 26B A4B, or any uncensored variant).",
                        "type": "model_not_loaded"
                    }
                })),
            )
                .into_response();
        };
        eng.config.family
    };

    let requested_mode = req
        .thinking_mode
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_mode);
    let effective_mode = if req.thinking_budget == Some(0) && req.thinking_mode.is_none() {
        "instant".to_string()
    } else {
        requested_mode
    };
    let parsed_mode = parse_thinking_mode(&effective_mode);
    let effective_budget = resolve_thinking_budget(parsed_mode, req.thinking_budget);

    let prompt = format_chat_prompt(&req.messages, None, family, Some(&effective_mode));
    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(40),
        min_p: req.min_p.unwrap_or(0.05),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.08),
        max_tokens: req.max_tokens.unwrap_or(512),
        seed: None,
        thinking_mode: parsed_mode,
        thinking_budget: effective_budget,
    };

    // Reset cancellation flag for the new generation request.
    state.active_cancel.store(false, Ordering::SeqCst);

    if req.stream.unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
        let engine_arc = Arc::clone(&state.engine);
        let cancel_arc = Arc::clone(&state.active_cancel);
        let gen_arc = Arc::clone(&state.active_generating);
        let snap_arc = Arc::clone(&state.status_snapshot);
        let req_model = req.model.clone();

        tokio::task::spawn_blocking(move || {
            gen_arc.store(true, Ordering::SeqCst);
            let _gen_guard = GeneratingGuard(Arc::clone(&gen_arc));

            let mut guard = engine_arc.blocking_lock();
            let Some(eng) = guard.as_mut() else {
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            };
            let model_name = req_model.unwrap_or_else(|| eng.config.name.clone());
            let now = unix_ts();
            let id = format!("chatcmpl-gravel-{now}");

            if cancel_arc.load(Ordering::Relaxed) {
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            }

            let start_time = Instant::now();
            let mut token_count: usize = 0;
            let mut acc_text = String::new();
            let mut client_disconnected = false;

            let res = eng.generate_cancellable(
                &prompt,
                &params,
                Some(Arc::clone(&cancel_arc)),
                |piece| {
                if cancel_arc.load(Ordering::Relaxed) {
                    return false;
                }
                token_count += 1;
                acc_text.push_str(piece);

                let mut chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": piece },
                        "finish_reason": serde_json::Value::Null
                    }]
                });

                if token_count == 1 || token_count % 2 == 0 {
                    let elapsed = start_time.elapsed().as_secs_f64();
                    let live_tps = if elapsed > 1e-4 {
                        token_count as f64 / elapsed
                    } else {
                        0.0
                    };
                    chunk["gravel_live"] = serde_json::json!({
                        "tokens": token_count,
                        "tok_s": live_tps,
                        "elapsed_s": elapsed,
                        "in_thinking": is_currently_thinking(&acc_text),
                        "thinking_budget": effective_budget
                    });
                }

                if tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                    client_disconnected = true;
                    cancel_arc.store(true, Ordering::Relaxed);
                    return false;
                }
                !cancel_arc.load(Ordering::Relaxed)
            });

            if let Ok(mut cached) = snap_arc.write() {
                *cached = ModelStatusSnapshot::from_engine(eng);
            }

            if !client_disconnected {
                let was_cancelled = cancel_arc.load(Ordering::Relaxed);
                match res {
                    Ok((_full, metrics)) => {
                        let final_chunk = serde_json::json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": now,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop"
                            }],
                            "gravel_metrics": {
                                "decode_tok_s": metrics.decode_tok_s,
                                "vram_hit_rate": metrics.cache_stats.vram_hit_rate(),
                                "ram_used_bytes": metrics.cache_stats.ram_used_bytes,
                                "prompt_tokens": metrics.prompt_tokens,
                                "completion_tokens": metrics.completion_tokens,
                                "cancelled": was_cancelled
                            }
                        });
                        let _ = tx.send(Ok(Event::default().data(final_chunk.to_string())));
                    }
                    Err(e) => {
                        let err_chunk = serde_json::json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": now,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": format!("\n⚠️ Inference error: {e}") },
                                "finish_reason": "error"
                            }]
                        });
                        let _ = tx.send(Ok(Event::default().data(err_chunk.to_string())));
                    }
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
            }
        });

        return Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let engine_arc = Arc::clone(&state.engine);
    let cancel_arc = Arc::clone(&state.active_cancel);
    let gen_arc = Arc::clone(&state.active_generating);
    let snap_arc = Arc::clone(&state.status_snapshot);
    let req_model = req.model.clone();

    let joined = tokio::task::spawn_blocking(move || {
        gen_arc.store(true, Ordering::SeqCst);
        let _gen_guard = GeneratingGuard(Arc::clone(&gen_arc));

        let mut guard = engine_arc.blocking_lock();
        let Some(eng) = guard.as_mut() else {
            return Err("No model is currently loaded.".to_string());
        };
        let model_name = req_model.unwrap_or_else(|| eng.config.name.clone());
        let res = eng
            .generate_cancellable(
                &prompt,
                &params,
                Some(Arc::clone(&cancel_arc)),
                |_| !cancel_arc.load(Ordering::Relaxed),
            )
            .map_err(|e| e.to_string());
        if let Ok(mut cached) = snap_arc.write() {
            *cached = ModelStatusSnapshot::from_engine(eng);
        }
        res.map(|(raw, metrics)| (model_name, raw, metrics, cancel_arc.load(Ordering::Relaxed)))
    })
    .await;

    match joined {
        Ok(Ok((model_name, raw, metrics, was_cancelled))) => {
            let parsed = parse_assistant_output(&raw);
            let now = unix_ts();
            Json(serde_json::json!({
                "id": format!("chatcmpl-gravel-{now}"),
                "object": "chat.completion",
                "created": now,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": parsed.content,
                        "reasoning_content": parsed.reasoning,
                        "tool_calls": if parsed.tool_calls.is_empty() { serde_json::Value::Null } else { serde_json::to_value(&parsed.tool_calls).unwrap() }
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": metrics.prompt_tokens,
                    "completion_tokens": metrics.completion_tokens,
                    "total_tokens": metrics.prompt_tokens + metrics.completion_tokens
                },
                "gravel_metrics": {
                    "decode_tok_s": metrics.decode_tok_s,
                    "vram_hit_rate": metrics.cache_stats.vram_hit_rate(),
                    "ram_used_bytes": metrics.cache_stats.ram_used_bytes,
                    "gpu_active": metrics.gpu_active,
                    "cancelled": was_cancelled
                }
            }))
            .into_response()
        }
        Ok(Err(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": { "message": msg } })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

async fn anthropic_messages_handler(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessageReq>,
) -> Response {
    let family = {
        let guard = state.engine.lock().await;
        let Some(eng) = guard.as_ref() else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "No GGUF model loaded. Load a model from Gravel Desktop or pass --model."
                    }
                })),
            )
                .into_response();
        };
        eng.config.family
    };

    let prompt = format_chat_prompt(&req.messages, req.system.as_deref(), family, None);
    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        max_tokens: req.max_tokens.unwrap_or(512),
        ..Default::default()
    };

    state.active_cancel.store(false, Ordering::SeqCst);

    let engine_arc = Arc::clone(&state.engine);
    let cancel_arc = Arc::clone(&state.active_cancel);
    let gen_arc = Arc::clone(&state.active_generating);
    let snap_arc = Arc::clone(&state.status_snapshot);
    let req_model = req.model.clone();

    let joined = tokio::task::spawn_blocking(move || {
        gen_arc.store(true, Ordering::SeqCst);
        let _gen_guard = GeneratingGuard(Arc::clone(&gen_arc));

        let mut guard = engine_arc.blocking_lock();
        let Some(eng) = guard.as_mut() else {
            return Err("No GGUF model loaded.".to_string());
        };
        let model_name = req_model.unwrap_or_else(|| eng.config.name.clone());
        let res = eng
            .generate_cancellable(
                &prompt,
                &params,
                Some(Arc::clone(&cancel_arc)),
                |_| !cancel_arc.load(Ordering::Relaxed),
            )
            .map_err(|e| e.to_string());
        if let Ok(mut cached) = snap_arc.write() {
            *cached = ModelStatusSnapshot::from_engine(eng);
        }
        res.map(|(raw, metrics)| (model_name, raw, metrics))
    })
    .await;

    match joined {
        Ok(Ok((model_name, raw, metrics))) => {
            let parsed = parse_assistant_output(&raw);
            let mut content_blocks = Vec::new();
            if let Some(thinking) = parsed.reasoning {
                content_blocks.push(serde_json::json!({ "type": "thinking", "thinking": thinking }));
            }
            content_blocks.push(serde_json::json!({ "type": "text", "text": parsed.content }));
            for tc in parsed.tool_calls {
                content_blocks.push(serde_json::json!({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments
                }));
            }
            Json(serde_json::json!({
                "id": format!("msg_gravel_{}", unix_ts()),
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": content_blocks,
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": metrics.prompt_tokens,
                    "output_tokens": metrics.completion_tokens
                }
            }))
            .into_response()
        }
        Ok(Err(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "type": "error",
                "error": { "type": "api_error", "message": msg }
            })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "type": "error",
                "error": { "type": "api_error", "message": e.to_string() }
            })),
        )
            .into_response(),
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gravel_models::ModelFamily;

    #[test]
    fn strip_thinking_blocks_removes_closed_and_unclosed_tags() {
        let s1 = "<think>long reasoning trace</think>\nParis is the capital of France.";
        assert_eq!(strip_thinking_blocks(s1), "Paris is the capital of France.");

        let s2 = "<|thought|>step 1\nstep 2</|thought|>Final answer.";
        assert_eq!(strip_thinking_blocks(s2), "Final answer.");

        let s3 = "<|thought|>step 1<|/thought|>Done.";
        assert_eq!(strip_thinking_blocks(s3), "Done.");

        let s4 = "Prefix <think>first</think> middle <think>aborted trace...";
        assert_eq!(strip_thinking_blocks(s4), "Prefix  middle");
    }

    #[test]
    fn format_chat_prompt_strips_prior_assistant_thinking_and_handles_instant_mode() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Explain <think> tags".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "<think>secret internal monologue</think>\nThey wrap reasoning.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "What is 2+2?".into(),
            },
        ];

        let flint_instant = format_chat_prompt(&msgs, None, ModelFamily::Flint, Some("instant"));
        assert!(flint_instant.contains("<|user|>Explain <think> tags"));
        assert!(!flint_instant.contains("secret internal monologue"));
        assert!(flint_instant.contains("<|assistant|>They wrap reasoning."));
        assert!(flint_instant.ends_with("<|assistant|><think></think>\n"));

        let flint_balanced = format_chat_prompt(&msgs, None, ModelFamily::Flint, Some("balanced"));
        assert!(flint_balanced.ends_with("<|assistant|>"));
        assert!(!flint_balanced.ends_with("<think></think>\n"));

        let generic_instant =
            format_chat_prompt(&msgs, None, ModelFamily::GenericMoe, Some("instant"));
        assert!(!generic_instant.contains("secret internal monologue"));
        assert!(generic_instant.ends_with("<|im_start|>assistant\n<think></think>\n"));
    }

    #[test]
    fn is_currently_thinking_tracks_streaming_boundaries() {
        assert!(!is_currently_thinking("Hello world"));
        assert!(is_currently_thinking("<think>working on it"));
        assert!(!is_currently_thinking("<think>done</think>\nParis"));
        assert!(is_currently_thinking("<|thought|>analyzing"));
        assert!(!is_currently_thinking("<|thought|>done</|thought|>Result"));
        assert!(!is_currently_thinking("<|thought|>done<|/thought|>Result"));
        assert!(is_currently_thinking("<think>a</think>ok<think>second"));
    }

    #[test]
    fn legacy_settings_json_deserializes_with_default_thinking_mode() {
        let legacy = r#"{
            "models_dir": "C:\\models",
            "extra_scan_dirs": [],
            "hf_token": "",
            "default_ram_cap_gb": 2.0,
            "default_context_length": 32768,
            "use_direct_io": true,
            "prefer_gpu": true
        }"#;
        let parsed: DesktopSettings = serde_json::from_str(legacy).expect("legacy settings parse");
        assert_eq!(parsed.thinking_mode, "balanced");
    }

    #[tokio::test]
    async fn stop_and_status_endpoints_respond_cleanly() {
        let app = build_router(None, None, 2 * 1024 * 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{addr}");
        let status_body: serde_json::Value = tokio::task::spawn_blocking({
            let url = format!("{base}/api/status");
            move || ureq::get(&url).call().unwrap().into_json().unwrap()
        })
        .await
        .unwrap();
        assert_eq!(status_body["engine"], "gravel-engine");
        assert_eq!(status_body["generating"], false);

        let stop_body: serde_json::Value = tokio::task::spawn_blocking({
            let url = format!("{base}/api/chat/stop");
            move || ureq::post(&url).call().unwrap().into_json().unwrap()
        })
        .await
        .unwrap();
        assert_eq!(stop_body["cancelled"], true);

        server_task.abort();
    }
}
