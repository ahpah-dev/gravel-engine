#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::mpsc;

use gravel_models::{EngineConfig, GravelEngine};
use gravel_server::build_router;
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::{Theme, WindowBuilder};
use wry::WebViewBuilder;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "gravel=info,warn".into()),
        )
        .init();

    // Optional CLI args: gravel-desktop [--model <path.gguf>] [--port 11435] [--ram-cap-gb 2.0]
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut preferred_port: u16 = 11435;
    let mut ram_cap_gb: f64 = 2.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--port" | "-p" if i + 1 < args.len() => {
                if let Ok(p) = args[i + 1].parse() {
                    preferred_port = p;
                }
                i += 2;
            }
            "--ram-cap-gb" if i + 1 < args.len() => {
                if let Ok(g) = args[i + 1].parse() {
                    ram_cap_gb = g;
                }
                i += 2;
            }
            _ => i += 1,
        }
    }

    let ram_cap_bytes = (ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let (addr_tx, addr_rx) = mpsc::channel::<SocketAddr>();

    // Run Gravel HTTP/SSE + Hugging Face Library backend on a background Tokio runtime
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("build tokio runtime");

        rt.block_on(async move {
            let (engine, loaded_path) = if let Some(path) = model_path {
                let cfg = EngineConfig {
                    ram_cap_bytes: ram_cap_bytes as usize,
                    ..Default::default()
                };
                match GravelEngine::load_gguf(&path, cfg) {
                    Ok(eng) => (Some(eng), Some(path.to_string_lossy().into_owned())),
                    Err(e) => {
                        tracing::error!("Failed to preload model {}: {e}", path.display());
                        (None, None)
                    }
                }
            } else {
                (None, None)
            };

            let app = build_router(engine, loaded_path, ram_cap_bytes);

            let primary: SocketAddr = format!("127.0.0.1:{preferred_port}").parse().unwrap();
            let listener = match tokio::net::TcpListener::bind(primary).await {
                Ok(l) => l,
                Err(_) => tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind ephemeral localhost port"),
            };
            let actual = listener.local_addr().expect("local addr");
            let _ = addr_tx.send(actual);
            let _ = axum::serve(listener, app).await;
        });
    });

    let bound_addr = addr_rx
        .recv()
        .expect("Gravel backend failed to bind localhost port");
    let url = format!("http://{bound_addr}/");

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Gravel Desktop — Blackwell MoE Studio & HF Library")
        .with_inner_size(LogicalSize::new(1380.0, 860.0))
        .with_min_inner_size(LogicalSize::new(980.0, 640.0))
        .with_theme(Some(Theme::Dark))
        .build(&event_loop)
        .expect("create Gravel Desktop native window");

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .with_devtools(cfg!(debug_assertions))
        .build(&window)
        .expect("initialize native WebView");

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}
