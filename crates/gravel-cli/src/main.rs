use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use gravel_core::{plan_placement, GpuProfile, HostHardware, Result};
use gravel_cuda::{BlackwellRuntime, CudaDriver};
use gravel_formats::{GgufFile, SafeTensorsModel};
use gravel_models::{
    find_catalog_entry, flagship_catalog, EngineConfig, GravelEngine, ModelConfig, SamplingParams,
};

#[derive(Parser)]
#[command(
    name = "gravel",
    version,
    about = "Gravel Engine — Blackwell-optimized, low-RAM Mixture-of-Experts (MoE) inference engine (Apache 2.0)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect Blackwell GPU, CUDA driver, system RAM, and strict Low-RAM defaults
    Doctor,

    /// Run live GPU benchmarks (GDDR7 bandwidth, Async PCIe H2D DMA, NVFP4 MoE GEMV)
    Bench {
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        gpu: i32,
    },

    /// Compute Gravel's 3-tier Blackwell placement plan (VRAM / RAM-Cap / Direct-NVMe)
    Plan {
        /// Model ID (inkling-2-mini, flint-1.1, qwen4-35b-a3b, gemma4-26b-a4b, or 'all')
        #[arg(default_value = "all")]
        model: String,
        /// Optional GPU preset override (rtx5070, rtx5070ti, rtx5080, rtx5090, rtx5060ti)
        #[arg(long)]
        gpu: Option<String>,
        /// Target context window tokens
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        /// Hard Host RAM cap in GiB (omit for automatic low-RAM cap)
        #[arg(long)]
        ram_cap_gb: Option<f64>,
    },

    /// List first-class supported MoE models (official & uncensored / abliterated variants)
    Models,

    /// Inspect a local .gguf file or SafeTensors model directory
    Inspect {
        path: PathBuf,
    },

    /// Run streaming local inference on a GGUF MoE model
    Run {
        model: PathBuf,
        #[arg(short, long, default_value = "Explain why Blackwell NVFP4 + S3-FIFO makes MoE models fast on 16 GB RAM.")]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        #[arg(long, default_value_t = 2.0)]
        ram_cap_gb: f64,
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        #[arg(long)]
        cpu_only: bool,
    },

    /// Launch the OpenAI + Anthropic compatible local server & live Blackwell Web Dashboard
    Serve {
        /// Optional local GGUF model to load immediately
        #[arg(short, long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 11435)]
        port: u16,
        #[arg(long, default_value_t = 2.0)]
        ram_cap_gb: f64,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
    },

    /// Launch the native Gravel Desktop Studio window (Unsloth-style UI + live HF Library)
    Desktop {
        /// Optional local GGUF model to load immediately
        #[arg(short, long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 11435)]
        port: u16,
        #[arg(long, default_value_t = 2.0)]
        ram_cap_gb: f64,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
    },

    /// Pull any official or uncensored/abliterated GGUF straight from Hugging Face
    Pull {
        /// Hugging Face repo ID (e.g. unsloth/Inkling-2-Mini-GGUF or any community uncensored repo)
        repo: String,
        /// File path inside the repo (e.g. Inkling-2-Mini-UD-Q4_K_XL.gguf)
        file: String,
        /// Output directory
        #[arg(short, long, default_value = "models")]
        out: PathBuf,
    },

    /// List status of coding agent connectors (Claude Code, Cline, Pi, OpenCode, Qwen Code)
    Agents,

    /// One-click plug-and-play connect a coding agent (or 'all') to Gravel Engine
    Connect {
        /// Agent ID: claude-code, cline, pi, opencode, qwen-code, or 'all'
        agent: String,
        /// Model ID to configure (e.g. inkling-2-mini, flint-1.1, qwen4-35b-a3b, gemma4-26b-a4b)
        #[arg(short, long, default_value = "inkling-2-mini")]
        model: String,
        /// Gravel server port
        #[arg(long, default_value_t = 11435)]
        port: u16,
        /// Context window size
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
    },

    /// Disconnect a coding agent (or 'all') and restore its pre-Gravel config backup
    Disconnect {
        /// Agent ID: claude-code, cline, pi, opencode, qwen-code, or 'all'
        agent: String,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "gravel=info,warn".into()),
        )
        .init();

    let cli = Cli::parse();
    if let Err(e) = run_cli(cli).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

async fn run_cli(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Doctor => cmd_doctor(),
        Commands::Bench { gpu } => cmd_bench(gpu),
        Commands::Plan {
            model,
            gpu,
            ctx,
            ram_cap_gb,
        } => cmd_plan(&model, gpu.as_deref(), ctx, ram_cap_gb),
        Commands::Models => cmd_models(),
        Commands::Inspect { path } => cmd_inspect(&path),
        Commands::Run {
            model,
            prompt,
            max_tokens,
            temp,
            ram_cap_gb,
            ctx,
            cpu_only,
        } => cmd_run(&model, &prompt, max_tokens, temp, ram_cap_gb, ctx, cpu_only),
        Commands::Serve {
            model,
            host,
            port,
            ram_cap_gb,
            ctx,
        } => cmd_serve(model, &host, port, ram_cap_gb, ctx).await,
        Commands::Desktop {
            model,
            port,
            ram_cap_gb,
            ctx,
        } => cmd_desktop(model, port, ram_cap_gb, ctx).await,
        Commands::Pull { repo, file, out } => cmd_pull(&repo, &file, &out),
        Commands::Agents => cmd_agents(),
        Commands::Connect {
            agent,
            model,
            port,
            ctx,
        } => cmd_connect(&agent, &model, port, ctx),
        Commands::Disconnect { agent } => cmd_disconnect(&agent),
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn cmd_doctor() -> Result<()> {
    let host = HostHardware::detect();
    println!("=== Gravel Engine Doctor (v{}) ===", env!("CARGO_PKG_VERSION"));
    println!(
        "Host RAM     : {:.2} GiB total ({:.2} GiB available)",
        gib(host.total_ram_bytes),
        gib(host.available_ram_bytes)
    );
    println!("Logical CPUs : {}", host.logical_cpus);
    println!(
        "RAM Hard Cap : {:.2} GiB (Gravel auto-selected low-RAM cap; OS page-cache bypassed)",
        gib(host.recommended_ram_cap_bytes())
    );

    match CudaDriver::load() {
        Ok(drv) => {
            let (maj, min) = drv.driver_version().unwrap_or((0, 0));
            let count = drv.device_count().unwrap_or(0);
            println!("CUDA Driver  : {}.{} ({} device(s))", maj, min, count);
            for i in 0..count {
                if let Ok(p) = drv.probe_device(i) {
                    println!(
                        "  GPU [{}]    : {} | {} | {:.2} GiB VRAM | {} SMs | ~{:.0} GB/s GDDR",
                        i,
                        p.name,
                        p.sm_arch(),
                        gib(p.vram_bytes),
                        p.sm_count,
                        p.mem_bandwidth_gbps
                    );
                    println!(
                        "               Blackwell={} | Native NVFP4={} | Native FP8={}",
                        p.is_blackwell, p.native_nvfp4, p.native_fp8
                    );
                }
            }
        }
        Err(e) => {
            println!("CUDA Driver  : Unavailable ({e}) — CPU quantized fallback available");
        }
    }
    Ok(())
}

fn cmd_bench(ordinal: i32) -> Result<()> {
    println!("=== Gravel Engine Blackwell Hardware Benchmark ===");
    let rt = BlackwellRuntime::new(ordinal)?;
    let (free, total) = rt.mem_info()?;
    println!(
        "Device       : {} ({}) — {:.2}/{:.2} GiB VRAM free",
        rt.profile.name,
        rt.profile.sm_arch(),
        gib(free),
        gib(total)
    );
    println!("PTX JIT      : Loaded native Gravel NVFP4 / Q8_0 / Q4_0 / RMSNorm / SwiGLU kernels");
    let res = rt.benchmark_hardware()?;
    println!("--------------------------------------------------");
    println!("GDDR VRAM Bandwidth (float4 copy) : {:7.1} GB/s", res.gddr_bandwidth_gbps);
    println!("Async PCIe H2D DMA (pinned ring)  : {:7.2} GB/s", res.pcie_h2d_dma_gbps);
    println!(
        "NVFP4 MoE GEMV (2048x2048)        : {:7.1} us ({:.1} GB/s eff.)",
        res.nvfp4_gemv_2048_us, res.nvfp4_effective_gbps
    );
    println!("--------------------------------------------------");
    Ok(())
}

fn cmd_plan(model: &str, gpu_preset: Option<&str>, ctx: usize, ram_cap_gb: Option<f64>) -> Result<()> {
    let host = HostHardware::detect();
    let gpu = if let Some(preset) = gpu_preset {
        GpuProfile::preset(preset).unwrap_or_else(|| GpuProfile::preset("rtx5070").unwrap())
    } else {
        CudaDriver::load()
            .ok()
            .and_then(|d| d.probe_device(0).ok())
            .unwrap_or_else(|| GpuProfile::preset("rtx5070").unwrap())
    };
    let ram_override = ram_cap_gb.map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);

    let entries = if model.eq_ignore_ascii_case("all") {
        flagship_catalog()
    } else {
        vec![find_catalog_entry(model).ok_or_else(|| {
            gravel_core::GravelError::ModelNotFound(format!("unknown catalog model '{model}'"))
        })?]
    };

    println!(
        "=== Gravel Blackwell 3-Tier Plan | {} ({}) | {:.1} GiB Host RAM | ctx={} ===",
        gpu.name,
        gpu.sm_arch(),
        gib(host.total_ram_bytes),
        ctx
    );
    for entry in entries {
        let p = plan_placement(
            &entry.memory_profile,
            &gpu,
            &host,
            ctx,
            ram_override,
            1024 * 1024 * 1024,
        );
        println!("\n[{}] {}", entry.id, entry.display_name);
        println!(
            "  Tier 0 VRAM ({:.2} GiB budget): {:.2} GiB fixed + {:.2} GiB {} KV + {:.2} GiB S3-FIFO experts ({:.1}%)",
            gib(p.vram_budget_bytes),
            gib(p.vram_always_resident_bytes),
            gib(p.vram_kv_cache_bytes),
            format!("{:?}", p.kv_dtype),
            gib(p.vram_expert_cache_bytes),
            p.vram_expert_coverage_pct
        );
        println!(
            "  Tier 1 RAM  ({:.2} GiB HARD CAP): {:.2} GiB pinned DMA ring + {:.2} GiB warm spillover (OS page-cache bypassed)",
            gib(p.ram_cap_bytes),
            gib(p.ram_pinned_ring_bytes),
            gib(p.ram_warm_expert_bytes)
        );
        println!(
            "  Tier 2 NVMe (Direct-I/O)       : {:.2} GiB cold experts + {:.2} GiB Engram PLE",
            gib(p.nvme_cold_expert_bytes),
            gib(p.nvme_engram_streamed_bytes)
        );
        println!(
            "  Projected Performance          : {:.1}% VRAM hit rate | ~{:.1} tok/s decode | ~{:.0} tok/s prefill",
            p.expected_vram_hit_rate * 100.0,
            p.estimated_decode_tok_s,
            p.estimated_prefill_tok_s
        );
    }
    Ok(())
}

fn cmd_models() -> Result<()> {
    println!("=== Gravel Engine Flagship MoE Models (Official + All Uncensored/Abliterated Variants) ===");
    for e in flagship_catalog() {
        println!("\n• {}  [id: {}]", e.display_name, e.id);
        println!("  Creator       : {}", e.creator);
        println!("  Params / Ctx  : {:.1}B total ({:.1}B active) | {} max ctx | Recommended: {:?}",
            e.total_params_b, e.active_params_b, e.max_context, e.recommended_quant);
        println!("  Repos         : {}", e.official_repos.join(", "));
        println!("  Uncensored    : {}", e.uncensored_compatible_notes);
    }
    Ok(())
}

fn cmd_inspect(path: &PathBuf) -> Result<()> {
    if path.is_dir() || path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let st = SafeTensorsModel::open(path)?;
        println!("Format       : SafeTensors ({} shard(s))", st.shards.len());
        println!("model_type   : {}", st.model_type().unwrap_or("unknown"));
        println!("Tensors      : {}", st.tensors.len());
        println!("Total Weight : {:.2} GiB", gib(st.total_weight_bytes));
    } else {
        let gguf = GgufFile::open(path)?;
        let cfg = ModelConfig::from_gguf(&gguf);
        println!("Format       : GGUF v{} ({} shard(s))", gguf.version, gguf.shards.len());
        println!("Name         : {}", cfg.name);
        println!("Family       : {:?} (uncensored_tag={})", cfg.family, cfg.is_uncensored_variant);
        println!(
            "Layers       : {} physical -> {} logical | hidden={} | heads={}/{}",
            cfg.num_physical_layers,
            cfg.execution_schedule().len(),
            cfg.hidden_size,
            cfg.num_heads,
            cfg.num_kv_heads
        );
        println!(
            "MoE          : {} experts (top-{}) | shared_inter={} | Engram PLE={} | MTP={}",
            cfg.num_experts,
            cfg.top_k,
            cfg.shared_expert_intermediate_size,
            cfg.has_engram_ple,
            cfg.has_mtp_head
        );
        println!("Tensors      : {} ({:.2} GiB)", gguf.tensors.len(), gib(gguf.total_weight_bytes));
    }
    Ok(())
}

fn cmd_run(
    model: &PathBuf,
    prompt: &str,
    max_tokens: usize,
    temp: f32,
    ram_cap_gb: f64,
    ctx: usize,
    cpu_only: bool,
) -> Result<()> {
    let cfg = EngineConfig {
        context_length: ctx,
        ram_cap_bytes: (ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as usize,
        vram_expert_slots: 1024,
        use_direct_io: true,
        prefer_gpu: !cpu_only,
        gpu_ordinal: 0,
    };
    let mut engine = GravelEngine::load_gguf(model, cfg)?;
    println!(
        "Loaded {} ({:?}) | GPU={} | Direct-NVMe={} | RAM cap={:.2} GiB",
        engine.config.name,
        engine.config.family,
        engine.is_gpu_active(),
        engine.is_direct_io_active(),
        ram_cap_gb
    );
    let params = SamplingParams {
        temperature: temp,
        max_tokens,
        ..Default::default()
    };
    let (_full, metrics) = engine.generate(prompt, &params, |tok| {
        print!("{tok}");
        let _ = io::stdout().flush();
        true
    })?;
    println!(
        "\n\n[Gravel] {} prompt + {} gen tokens | {:.1} tok/s | VRAM hit {:.1}% | RAM {:.1} MiB",
        metrics.prompt_tokens,
        metrics.completion_tokens,
        metrics.decode_tok_s,
        metrics.cache_stats.vram_hit_rate() * 100.0,
        metrics.cache_stats.ram_used_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

async fn cmd_serve(
    model: Option<PathBuf>,
    host: &str,
    port: u16,
    ram_cap_gb: f64,
    ctx: usize,
) -> Result<()> {
    let ram_cap_bytes = (ram_cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let engine = if let Some(path) = model {
        let cfg = EngineConfig {
            context_length: ctx,
            ram_cap_bytes: ram_cap_bytes as usize,
            ..Default::default()
        };
        Some(GravelEngine::load_gguf(path, cfg)?)
    } else {
        None
    };

    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|e| gravel_core::GravelError::Config(format!("invalid bind address: {e}")))?;
    println!("Gravel Engine dashboard : http://{addr}/");
    println!("OpenAI API endpoint     : http://{addr}/v1/chat/completions");
    println!("Anthropic API endpoint  : http://{addr}/v1/messages");
    gravel_server::serve(addr, engine, ram_cap_bytes).await
}

async fn cmd_desktop(
    model: Option<PathBuf>,
    port: u16,
    ram_cap_gb: f64,
    ctx: usize,
) -> Result<()> {
    // Prefer sibling native `gravel-desktop` binary if built alongside `gravel`
    if let Ok(exe) = std::env::current_exe() {
        let sibling_name = if cfg!(windows) { "gravel-desktop.exe" } else { "gravel-desktop" };
        let sibling = exe.with_file_name(sibling_name);
        if sibling.exists() {
            let mut cmd = std::process::Command::new(&sibling);
            cmd.arg("--port").arg(port.to_string());
            cmd.arg("--ram-cap-gb").arg(ram_cap_gb.to_string());
            if let Some(m) = &model {
                cmd.arg("--model").arg(m);
            }
            let _ = cmd.spawn()?;
            println!("Launched native Gravel Desktop ({})", sibling.display());
            return Ok(());
        }
    }

    // Fallback: start server and open an app-mode Edge/Chrome window (or default browser)
    let url = format!("http://127.0.0.1:{port}/");
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(600));
        #[cfg(windows)]
        {
            let edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
            if std::path::Path::new(edge).exists() {
                let _ = std::process::Command::new(edge)
                    .arg(format!("--app={url}"))
                    .arg("--window-size=1380,860")
                    .spawn();
            } else {
                let _ = std::process::Command::new("cmd")
                    .args(["/C", "start", "", &url])
                    .spawn();
            }
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(&url).spawn();
        }
        #[cfg(target_os = "linux")]
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    });

    cmd_serve(model, "127.0.0.1", port, ram_cap_gb, ctx).await
}

fn cmd_pull(repo: &str, file: &str, out_dir: &PathBuf) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    let dest_name = PathBuf::from(file)
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| file.into());
    let dest = out_dir.join(dest_name);
    println!("Pulling {url}\n     -> {}", dest.display());

    let resp = ureq::get(&url)
        .set("User-Agent", "gravel-engine/0.1.0")
        .call()
        .map_err(|e| gravel_core::GravelError::Network(e.to_string()))?;

    let mut reader = resp.into_reader();
    let mut out = std::fs::File::create(&dest)?;
    let copied = std::io::copy(&mut reader, &mut out)?;
    println!("Downloaded {:.2} MiB -> {}", copied as f64 / (1024.0 * 1024.0), dest.display());
    Ok(())
}

fn cmd_agents() -> Result<()> {
    println!("=== Gravel Plug-and-Play Coding Agent Connectors ===");
    for st in gravel_server::connectors::list_connectors() {
        let state = if st.connected {
            format!(
                "CONNECTED ({} | {})",
                st.connected_model.as_deref().unwrap_or("?"),
                st.connected_url.as_deref().unwrap_or("?")
            )
        } else if st.cli_installed || st.config_exists {
            "READY (installed)".into()
        } else {
            "NOT INSTALLED".into()
        };
        println!("• {:<16} [{}] -> {}", st.name, st.id, state);
        println!("  Protocol : {} | Config: {}", st.protocol, st.config_path);
        if let Some(cli) = &st.cli_path {
            println!("  Binary   : {cli}");
        }
    }
    println!("\nConnect any agent in one command: gravel connect <claude-code|cline|pi|opencode|qwen-code|all>");
    Ok(())
}

fn cmd_connect(agent: &str, model: &str, port: u16, ctx: usize) -> Result<()> {
    let opts = gravel_server::connectors::ConnectOptions {
        base_url: format!("http://127.0.0.1:{port}"),
        model_id: model.to_string(),
        context_window: ctx,
        max_tokens: 8192,
    };
    if agent.eq_ignore_ascii_case("all") {
        let results = gravel_server::connectors::connect_all_installed(&opts);
        if results.is_empty() {
            println!("No installed coding agents detected. Pass an explicit ID (e.g. `gravel connect claude-code`) to pre-configure.");
            return Ok(());
        }
        for r in results {
            match r {
                Ok(a) => println!("✓ {}", a.message),
                Err(e) => eprintln!("✗ {e}"),
            }
        }
    } else {
        let res = gravel_server::connectors::connect_agent(agent, &opts)?;
        println!("✓ {}", res.message);
        if let Some(bak) = res.backup_path {
            println!("  Backup saved -> {bak} (run `gravel disconnect {}` to restore)", res.agent_id);
        }
    }
    Ok(())
}

fn cmd_disconnect(agent: &str) -> Result<()> {
    if agent.eq_ignore_ascii_case("all") {
        for id in gravel_server::connectors::ALL_AGENTS {
            if let Ok(a) = gravel_server::connectors::disconnect_agent(id) {
                println!("↺ {}", a.message);
            }
        }
    } else {
        let res = gravel_server::connectors::disconnect_agent(agent)?;
        println!("↺ {}", res.message);
    }
    Ok(())
}
