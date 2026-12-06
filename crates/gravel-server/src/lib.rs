use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gravel_cache::CacheStats;
use gravel_core::{plan_placement, GpuProfile, HostHardware, Result};
use gravel_cuda::CudaDriver;
use gravel_models::{
    find_catalog_entry, flagship_catalog, parse_assistant_output, GravelEngine, SamplingParams,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const LOGO_SVG: &str = include_str!("../../../assets/gravel-logo-mark.svg");

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<Option<GravelEngine>>>,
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
    loaded_family: Option<String>,
    direct_io: bool,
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
struct ChatCompletionReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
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

pub async fn serve(
    addr: SocketAddr,
    engine: Option<GravelEngine>,
    ram_cap_bytes: u64,
) -> Result<()> {
    let gpu = CudaDriver::load()
        .ok()
        .and_then(|d| d.probe_device(0).ok());
    let host = HostHardware::detect();

    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
        gpu,
        host,
        ram_cap_bytes,
    };

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/assets/logo.svg", get(logo_handler))
        .route("/health", get(|| async { Json(serde_json::json!({ "status": "ok", "engine": "gravel" })) }))
        .route("/api/status", get(status_handler))
        .route("/api/catalog", get(|| async { Json(flagship_catalog()) }))
        .route("/api/plan", get(plan_handler))
        // OpenAI-compatible API
        .route("/v1/models", get(openai_models_handler))
        .route("/v1/chat/completions", post(openai_chat_handler))
        // Anthropic-compatible API (Claude Code / Cline / OpenCode)
        .route("/v1/messages", post(anthropic_messages_handler))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Gravel Engine listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn index_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn logo_handler() -> Response {
    ([(header::CONTENT_TYPE, "image/svg+xml")], LOGO_SVG).into_response()
}

async fn status_handler(State(state): State<AppState>) -> Json<StatusResponse> {
    let guard = state.engine.lock().await;
    let (loaded_model, loaded_family, direct_io, cache) = if let Some(eng) = guard.as_ref() {
        (
            Some(eng.config.name.clone()),
            Some(format!("{:?}", eng.config.family)),
            eng.is_direct_io_active(),
            eng.cache_stats(),
        )
    } else {
        (
            None,
            None,
            true,
            CacheStats {
                ram_cap_bytes: state.ram_cap_bytes,
                ..Default::default()
            },
        )
    };

    Json(StatusResponse {
        engine: "gravel-engine",
        version: env!("CARGO_PKG_VERSION"),
        gpu: state.gpu.as_ref().map(GpuProfileDto::from),
        host: state.host.clone(),
        ram_cap_bytes: state.ram_cap_bytes,
        loaded_model,
        loaded_family,
        direct_io,
        cache,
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

fn format_chat_prompt(messages: &[ChatMessage], system: Option<&str>) -> String {
    let mut prompt = String::new();
    if let Some(sys) = system {
        prompt.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
    }
    for m in messages {
        prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

async fn openai_chat_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let mut guard = state.engine.lock().await;
    let Some(eng) = guard.as_mut() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "No GGUF model loaded. Launch with `gravel serve --model <path.gguf>` (supports Inkling 2 Mini, Flint 1.1, Qwen4-35B-A3B, Gemma 4 26B A4B, and all uncensored variants).",
                    "type": "model_not_loaded"
                }
            })),
        )
            .into_response();
    };

    let prompt = format_chat_prompt(&req.messages, None);
    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.95),
        max_tokens: req.max_tokens.unwrap_or(256),
        ..Default::default()
    };

    let model_name = req.model.unwrap_or_else(|| eng.config.name.clone());
    match eng.generate(&prompt, &params, |_| true) {
        Ok((raw, metrics)) => {
            let parsed = parse_assistant_output(&raw);
            let now = unix_ts();
            if req.stream.unwrap_or(false) {
                let chunk = serde_json::json!({
                    "id": format!("chatcmpl-gravel-{now}"),
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": parsed.content, "reasoning_content": parsed.reasoning },
                        "finish_reason": "stop"
                    }]
                });
                let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
            } else {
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
                        "gpu_active": metrics.gpu_active
                    }
                }))
                .into_response()
            }
        }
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
    let mut guard = state.engine.lock().await;
    let Some(eng) = guard.as_mut() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": "No GGUF model loaded. Start with `gravel serve --model <path.gguf>`."
                }
            })),
        )
            .into_response();
    };

    let prompt = format_chat_prompt(&req.messages, req.system.as_deref());
    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        max_tokens: req.max_tokens.unwrap_or(512),
        ..Default::default()
    };
    let model_name = req.model.unwrap_or_else(|| eng.config.name.clone());

    match eng.generate(&prompt, &params, |_| true) {
        Ok((raw, metrics)) => {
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
