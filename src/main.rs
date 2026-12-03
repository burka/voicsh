use anyhow::Result;
use clap::{CommandFactory, Parser};
use owo_colors::OwoColorize;
#[cfg(all(feature = "cpal-audio", feature = "model-download"))]
use std::io::IsTerminal;
#[cfg(all(feature = "cpal-audio", feature = "model-download"))]
use voicsh::app::{RecordConfig, run_record_command};
#[cfg(feature = "cpal-audio")]
use voicsh::audio::capture::list_devices;
#[cfg(feature = "model-download")]
use voicsh::cli::ModelsAction;
use voicsh::cli::{Cli, ConfigAction, DebugAction};
use voicsh::config::Config;
#[cfg(all(feature = "cpal-audio", feature = "model-download"))]
use voicsh::daemon::run_daemon;
use voicsh::diagnostics::check_dependencies;
use voicsh::ipc::client::send_command;
use voicsh::ipc::protocol::{Command, Response};
use voicsh::ipc::server::IpcServer;
#[cfg(feature = "model-download")]
use voicsh::models::catalog::{get_model, list_models, resolve_name};
#[cfg(feature = "model-download")]
use voicsh::models::download::{download_model, format_model_info, is_model_installed};

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        #[cfg(all(feature = "cpal-audio", feature = "model-download"))]
        None => {
            let config = load_config(cli.config.as_deref())?;
            if std::io::stdin().is_terminal() {
                // Mic mode
                run_record_command(RecordConfig {
                    config,
                    device: cli.device,
                    model: cli.model,
                    language: cli.language,
                    injection_backend: cli.injection_backend,
                    quiet: cli.quiet,
                    verbosity: cli.verbose,
                    no_download: cli.no_download,
                    once: cli.once,
                    fan_out: cli.fan_out,
                    buffer_secs: cli.buffer,
                    chunk_secs: cli.chunk_size,
                    pre_speech_ms: cli.pre_speech,
                    post_speech_ms: cli.post_speech,
                })
                .await?;
            } else {
                // Pipe mode: stdin has WAV data
                voicsh::app::run_pipe_command(
                    config,
                    cli.model,
                    cli.language,
                    cli.quiet,
                    cli.verbose,
                    cli.no_download,
                    cli.buffer,
                )
                .await?;
            }
        }
        #[cfg(not(all(feature = "cpal-audio", feature = "model-download")))]
        None => {
            eprintln!("Error: mic/pipe mode requires features 'cpal-audio' and 'model-download'");
            eprintln!("Rebuild with: cargo build --features full");
            std::process::exit(1);
        }
        #[cfg(feature = "cpal-audio")]
        Some(voicsh::cli::Commands::Devices) => {
            list_audio_devices()?;
        }
        #[cfg(feature = "model-download")]
        Some(voicsh::cli::Commands::Models { action }) => {
            handle_models_command(action, cli.config.as_deref()).await?;
        }
        Some(voicsh::cli::Commands::Check) => {
            check_dependencies();
        }
        #[cfg(all(feature = "cpal-audio", feature = "model-download"))]
        Some(voicsh::cli::Commands::Daemon { socket }) => {
            let mut config = load_config(cli.config.as_deref())?;
            config.resolve_system_language();
            let config_path = config_file_path(cli.config.as_deref());
            run_daemon(
                config,
                config_path,
                socket,
                cli.quiet,
                cli.verbose,
                cli.no_download,
            )
            .await?;
        }
        Some(voicsh::cli::Commands::Start { socket }) => {
            handle_ipc_command(socket, Command::Start).await?;
        }
        Some(voicsh::cli::Commands::Stop { socket }) => {
            handle_ipc_command(socket, Command::Stop).await?;
        }
        Some(voicsh::cli::Commands::Toggle { socket }) => {
            handle_ipc_command(socket, Command::Toggle).await?;
        }
        Some(voicsh::cli::Commands::Status { socket }) => {
            handle_ipc_command(socket, Command::Status).await?;
        }
        Some(voicsh::cli::Commands::Follow { socket }) => {
            handle_follow(socket).await?;
        }
        Some(voicsh::cli::Commands::TranscribeFile { path, socket }) => {
            handle_transcribe_file(&path, socket).await;
        }
        Some(voicsh::cli::Commands::InstallService) => {
            voicsh::systemd::install_and_activate()?;
        }
        Some(voicsh::cli::Commands::InstallGnomeExtension) => {
            voicsh::gnome_extension::install_gnome_extension()?;
        }
        Some(voicsh::cli::Commands::UninstallGnomeExtension) => {
            voicsh::gnome_extension::uninstall_gnome_extension()?;
        }
        Some(voicsh::cli::Commands::Debug { action }) => {
            handle_debug_command(action);
        }
        Some(voicsh::cli::Commands::Config { action }) => {
            handle_config_command(action, cli.config.as_deref())?;
        }
        Some(voicsh::cli::Commands::Completions { shell }) => {
            clap_complete::generate(
                shell,
                &mut voicsh::cli::Cli::command(),
                "voicsh",
                &mut std::io::stdout(),
            );
        }
        #[cfg(feature = "benchmark")]
        Some(voicsh::cli::Commands::Benchmark {
            model,
            models,
            lang,
            limit,
            audio,
            iterations,
            output,
            threads,
        }) => {
            let models = model_list(model.or(models));
            match audio {
                Some(audio) => {
                    handle_benchmark_command(
                        &audio,
                        models,
                        iterations,
                        &output,
                        cli.no_download,
                        cli.verbose,
                        threads,
                    )
                    .await?;
                }
                None => {
                    voicsh::benchmark::accuracy::run(
                        &voicsh::benchmark::accuracy::AccuracyOptions {
                            models,
                            language: lang,
                            limit,
                            threads,
                            no_download: cli.no_download,
                        },
                    )
                    .await?;
                }
            }
        }
        #[cfg(feature = "benchmark")]
        Some(voicsh::cli::Commands::AutoTune {
            language,
            allow_quantized,
        }) => {
            voicsh::init::run_init(&language, cli.verbose, allow_quantized).await?;
        }
        #[cfg(feature = "benchmark")]
        Some(voicsh::cli::Commands::Init {
            language,
            allow_quantized,
        }) => {
            voicsh::init::run_full_init(&language, cli.verbose, allow_quantized).await?;
        }
    }

    Ok(())
}

/// Config file in use: `--config` if given, else the default path.
fn config_file_path(custom_path: Option<&std::path::Path>) -> std::path::PathBuf {
    custom_path
        .map(std::path::PathBuf::from)
        .unwrap_or_else(Config::default_path)
}

/// Load configuration from file or use defaults.
///
/// Priority order:
/// 1. Custom config path from CLI (--config)
/// 2. Default config path (~/.config/voicsh/config.toml)
/// 3. Built-in defaults with environment variable overrides
#[cfg(all(feature = "cpal-audio", feature = "model-download"))]
fn load_config(custom_path: Option<&std::path::Path>) -> Result<Config> {
    let config = if let Some(path) = custom_path {
        // Load from custom path
        Config::load(path)?
    } else {
        // Try default path, fall back to defaults
        let default_path = Config::default_path();
        Config::load_or_default(&default_path)?
    };

    // Apply environment variable overrides
    Ok(config.with_env_overrides())
}

/// List available audio input devices.
#[cfg(feature = "cpal-audio")]
fn list_audio_devices() -> Result<()> {
    let devices = list_devices()?;

    if devices.is_empty() {
        eprintln!("No audio input devices found");
        std::process::exit(1);
    }

    println!("Available audio input devices:");
    for (idx, device) in devices.iter().enumerate() {
        println!("  [{}] {}", idx, device);
    }

    Ok(())
}

/// Handle model management commands.
#[cfg(feature = "model-download")]
async fn handle_models_command(
    action: ModelsAction,
    custom_path: Option<&std::path::Path>,
) -> Result<()> {
    match action {
        ModelsAction::List => {
            println!("Available models:");
            for model in list_models() {
                println!("  {}", format_model_info(model));
            }

            // Show remote models (deduplicated against static catalog)
            #[cfg(feature = "model-download")]
            {
                use std::collections::HashSet;
                use voicsh::models::download::format_remote_model;
                use voicsh::models::remote::fetch_remote_models;

                let catalog_names: HashSet<&str> = list_models().iter().map(|m| m.name).collect();

                match fetch_remote_models().await {
                    Ok(remote) => {
                        let extras: Vec<_> = remote
                            .iter()
                            .filter(|m| !catalog_names.contains(m.name.as_str()))
                            .collect();
                        if !extras.is_empty() {
                            println!();
                            println!("Remote models (from HuggingFace):");
                            for m in extras {
                                println!("  {}", format_remote_model(&m.name, m.size_mb));
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("  (Could not fetch remote models: {e})");
                    }
                }
            }
        }
        ModelsAction::Install { name } => {
            let path = download_model(&name, true).await?;
            println!("Model '{}' installed successfully", name);
            println!("Location: {}", path.display());
        }
        ModelsAction::Use { name } => {
            let resolved = resolve_name(&name);
            if resolved != name {
                println!("Resolved '{name}' to '{resolved}'");
            }
            if get_model(resolved).is_none() {
                eprintln!("Unknown model: '{name}'");
                eprintln!("Run `voicsh models list` to see available models.");
                std::process::exit(1);
            }

            let config_path = config_file_path(custom_path);
            Config::update_model(&config_path, resolved)?;
            println!("Default model set to '{resolved}'");

            if !is_model_installed(resolved) {
                println!(
                    "Note: model not yet downloaded. Run `voicsh models install {resolved}` or it will download on first use."
                );
            }
        }
    }
    Ok(())
}

/// Config as the daemon would run it: file (or defaults), environment
/// overrides, then `stt.language = "system"` resolved.
fn load_effective_config(path: &std::path::Path) -> Result<Config> {
    let mut config = Config::load_or_default(path)?.with_env_overrides();
    config.resolve_system_language();
    Ok(config)
}

/// Handle configuration commands.
fn handle_config_command(
    action: ConfigAction,
    custom_path: Option<&std::path::Path>,
) -> Result<()> {
    let config_path = config_file_path(custom_path);

    match action {
        ConfigAction::Get { key } => {
            let config = load_effective_config(&config_path)?;
            match config.get_value_by_path(&key) {
                Ok(value) => println!("{}", value),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        ConfigAction::Set { key, value } => {
            Config::set_value_by_path(&config_path, &key, &value)?;
            println!(
                "Set {} = {} (saved to {})",
                key,
                value,
                config_path.display()
            );
        }
        ConfigAction::List { key, language } => {
            let config = load_effective_config(&config_path)?;

            // Parse languages if provided
            let lang_codes: Option<Vec<&str>> = language
                .as_deref()
                .map(|s| s.split(',').map(|l| l.trim()).collect());

            // Validate languages
            if let Some(ref codes) = lang_codes
                && let Err(e) = Config::validate_languages(codes)
            {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }

            match (key.as_deref(), &lang_codes) {
                // Show voice commands for specific languages
                (Some("voice_commands"), Some(codes)) | (None, Some(codes)) => {
                    print!(
                        "{}",
                        Config::display_voice_commands(codes, &config.voice_commands.commands)
                    );
                }
                // Show voice commands section (all configured languages)
                (Some("voice_commands"), None) => {
                    let lang = config.stt.language.as_str();
                    let langs = if lang == "auto" {
                        vec!["en"]
                    } else {
                        vec![lang]
                    };
                    print!(
                        "{}",
                        Config::display_voice_commands(&langs, &config.voice_commands.commands)
                    );
                }
                // Show a specific config section
                (Some(section), None) => match config.display_section(section) {
                    Ok(toml) => println!("{}", toml),
                    Err(e) => {
                        eprintln!("Error: {}", e);
                        std::process::exit(1);
                    }
                },
                // Show full config (original behavior)
                (None, None) => match config.to_display_toml() {
                    Ok(toml) => print!("{}", toml),
                    Err(e) => {
                        eprintln!("Error: {}", e);
                        std::process::exit(1);
                    }
                },
                // --language with a non-voice_commands key doesn't make sense
                (Some(section), Some(_)) => {
                    eprintln!(
                        "Error: --language filter only applies to voice_commands, not '{}'",
                        section
                    );
                    std::process::exit(1);
                }
            }
        }
        ConfigAction::Dump => {
            print!("{}", Config::dump_template());
        }
    }
    Ok(())
}

/// Handle debug diagnostic commands.
fn handle_debug_command(action: DebugAction) {
    match action {
        DebugAction::FocusedWindow { follow } => {
            if follow {
                follow_focused_window();
            } else {
                print_focused_window_info();
            }
        }
    }
}

/// Print focused window info once (one-shot mode).
fn print_focused_window_info() {
    let info = voicsh::inject::focused_window::detect_focused_window_info();
    println!("Focused window:");
    println!(
        "  {:<14} {}",
        "App ID:",
        if info.app_id.is_empty() {
            "(none)"
        } else {
            &info.app_id
        }
    );
    println!(
        "  {:<14} {}",
        "PID:",
        info.pid
            .map(|p| p.to_string())
            .as_deref()
            .unwrap_or("(unknown)")
    );
    println!("  {:<14} {}", "Toolkit:", info.toolkit);
    println!("  {:<14} {}", "Window kind:", info.window_kind);
    println!("  {:<14} {}", "Detected via:", info.detection_method);
}

/// Poll focused window and print on change (Ctrl+C to stop).
fn follow_focused_window() {
    use voicsh::inject::focused_window::{detect_focused_window_info, reset_broken_flags};

    println!("Following focused window changes... (Ctrl+C to stop)");

    let mut prev: Option<(String, Option<u32>)> = None;

    loop {
        // Reset broken-backend flags so every poll retries all backends.
        // The toolkit cache is preserved across iterations to avoid redundant
        // /proc reads for windows whose PID has not changed.
        reset_broken_flags();
        let info = detect_focused_window_info();

        let changed = match &prev {
            None => true,
            Some((app_id, pid)) => info.app_id != *app_id || info.pid != *pid,
        };

        if changed {
            let pid_str = info
                .pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".to_string());
            let app = if info.app_id.is_empty() {
                "(none)"
            } else {
                &info.app_id
            };
            println!(
                "{} | pid={} | {} | {} | {}",
                app, pid_str, info.toolkit, info.window_kind, info.detection_method,
            );

            prev = Some((info.app_id, info.pid));
        }

        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

/// Send IPC command to daemon and handle response.
async fn handle_ipc_command(socket: Option<std::path::PathBuf>, command: Command) -> Result<()> {
    let socket_path = socket.unwrap_or_else(IpcServer::default_socket_path);

    match send_command(&socket_path, command).await {
        Ok(response) => match response {
            Response::Ok { message } => {
                println!("{}", message.green());
            }
            Response::Transcription { text } => {
                println!("{}", text);
            }
            Response::JobSubmitted { job_id, status } => {
                println!("{} {:?}", job_id, status);
            }
            Response::JobStatus { job } | Response::JobUpdate { job } => {
                println!("{} {:?}", job.job_id, job.state);
                if let Some(text) = job.text
                    && !text.is_empty()
                {
                    println!("{}", text);
                }
                if let Some(error) = job.error {
                    eprintln!("{}", error);
                }
            }
            Response::JobResult {
                job_id,
                status,
                text,
                error,
            } => {
                println!("{} {:?}", job_id, status);
                if let Some(text) = text
                    && !text.is_empty()
                {
                    println!("{}", text);
                }
                if let Some(error) = error {
                    eprintln!("{}", error);
                }
            }
            Response::JobList { jobs } => {
                for job in jobs {
                    println!("{} {:?}", job.job_id, job.state);
                }
            }
            Response::Status {
                recording,
                model_loaded,
                model_name,
                language,
                daemon_version,
                backend,
                device,
                error_correction_enabled,
                error_correction_model,
                error_correction_backend,
                dictionary_language,
            } => {
                let client_version = voicsh::version_string();

                println!("Status:");
                // Version info
                println!("  {:<12} {}", "Client:".dimmed(), client_version);
                print!("  {:<12} {}", "Daemon:".dimmed(), daemon_version);
                if client_version != daemon_version {
                    print!(" {}", "(version mismatch!)".yellow());
                }
                println!();
                // Backend + device
                match device {
                    Some(dev) => {
                        println!("  {:<12} {} — {}", "Backend:".dimmed(), backend, dev);
                    }
                    None => println!("  {:<12} {}", "Backend:".dimmed(), backend),
                }
                // Recording
                println!(
                    "  {:<12} {}",
                    "Recording:".dimmed(),
                    if recording { "yes" } else { "no" }
                );
                // Model
                if model_loaded && let Some(name) = model_name {
                    println!("  {:<12} {}", "Model:".dimmed(), name);
                }
                // Language
                if let Some(lang) = language {
                    println!("  {:<12} {}", "Language:".dimmed(), lang);
                }
                // Error correction
                if error_correction_enabled {
                    let backend_name = error_correction_backend.as_deref().unwrap_or("unknown");
                    let dict_lang = dictionary_language.as_deref().unwrap_or("auto");
                    if backend_name == "symspell" {
                        println!(
                            "  {:<12} enabled (symspell, {})",
                            "Correction:".dimmed(),
                            dict_lang,
                        );
                    } else {
                        let model_name =
                            error_correction_model.as_deref().unwrap_or("flan-t5-base");
                        println!(
                            "  {:<12} enabled ({}, {}, {})",
                            "Correction:".dimmed(),
                            backend_name,
                            model_name,
                            dict_lang,
                        );
                    }
                }
            }
            Response::Languages { languages, current } => {
                println!("Languages (current: {}):", current.green());
                for lang in &languages {
                    if lang == &current {
                        println!("  {} {}", "●".green(), lang);
                    } else {
                        println!("  ○ {}", lang);
                    }
                }
            }
            Response::Models { models, current } => {
                println!("Models (current: {}):", current.green());
                for m in &models {
                    let installed = if m.installed {
                        "installed".green().to_string()
                    } else {
                        "not installed".dimmed().to_string()
                    };
                    let lang = if m.english_only { "en-only" } else { "multi" };
                    if m.name == current {
                        println!(
                            "  {} {} ({}MB, {}, {})",
                            "●".green(),
                            m.name,
                            m.size_mb,
                            lang,
                            installed
                        );
                    } else {
                        println!("  ○ {} ({}MB, {}, {})", m.name, m.size_mb, lang, installed);
                    }
                }
            }
            Response::CorrectionModels {
                models,
                current,
                enabled,
                backend,
                ..
            } => {
                let status = if enabled { "enabled" } else { "disabled" };
                let backend_name = backend.as_deref().unwrap_or("unknown");
                println!(
                    "Error correction models (backend: {}, current: {}, {}):",
                    backend_name,
                    current.green(),
                    status
                );
                for m in &models {
                    if m.name == current {
                        println!(
                            "  {} {} ({}MB) — {}",
                            "●".green(),
                            m.name,
                            m.size_mb,
                            m.description
                        );
                    } else {
                        println!("  ○ {} ({}MB) — {}", m.name, m.size_mb, m.description);
                    }
                }
            }
            Response::Error { message } => {
                eprintln!("{}", format!("Error: {}", message).red());
                std::process::exit(1);
            }
        },
        Err(e) => {
            eprintln!(
                "{}",
                format!("Failed to communicate with daemon: {}", e).red()
            );
            eprintln!("Is the daemon running? Start it with: voicsh daemon");
            std::process::exit(1);
        }
    }

    Ok(())
}

/// Transcribe a WAV file through the daemon: length on stderr up front, text on stdout.
///
/// Exits with status 1 and a next step when the file or the daemon is unusable.
async fn handle_transcribe_file(path: &std::path::Path, socket: Option<std::path::PathBuf>) {
    let socket_path = socket.unwrap_or_else(IpcServer::default_socket_path);
    let outcome: voicsh::error::Result<String> = async {
        // Rejects non-WAV input locally, before the daemon is involved.
        let duration = voicsh::audio::wav::probe_wav_duration(path)?;
        // The daemon resolves relative paths against its own working directory.
        let absolute_path = std::path::absolute(path)?;
        let whole_seconds = std::time::Duration::from_secs(duration.as_secs_f64().round() as u64);
        eprintln!(
            "Transcribing {} ({})...",
            path.display(),
            humantime::format_duration(whole_seconds)
        );
        voicsh::ipc::client::transcribe_file(&socket_path, &absolute_path.to_string_lossy()).await
    }
    .await;

    match outcome {
        Ok(text) if text.trim().is_empty() => eprintln!("No speech detected"),
        Ok(text) => println!("{text}"),
        Err(e) => {
            eprintln!("{}", format!("Error: {e}").red());
            std::process::exit(1);
        }
    }
}

/// Follow daemon events and render live output.
async fn handle_follow(socket: Option<std::path::PathBuf>) -> Result<()> {
    let socket_path = socket.unwrap_or_else(IpcServer::default_socket_path);

    println!("Following daemon events... (Ctrl+C to stop)");

    match voicsh::ipc::client::follow(&socket_path, |event| {
        voicsh::output::render_event(&event);
    })
    .await
    {
        Ok(()) => {
            voicsh::output::clear_line();
            println!("Daemon connection closed. To reconnect: voicsh follow");
        }
        Err(e) => {
            eprintln!("Failed to follow daemon: {}", e);
            eprintln!("Is the daemon running? Start it with: voicsh daemon");
            std::process::exit(1);
        }
    }

    Ok(())
}

/// Models named on the command line (comma-separated); empty = all installed.
#[cfg(feature = "benchmark")]
fn model_list(models: Option<String>) -> Vec<String> {
    models
        .iter()
        .flat_map(|list| list.split(','))
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect()
}

/// Handle `benchmark --audio`: speed of each model on one WAV file.
#[cfg(feature = "benchmark")]
async fn handle_benchmark_command(
    audio: &std::path::Path,
    models: Vec<String>,
    iterations: usize,
    output: &str,
    no_download: bool,
    verbose: u8,
    threads_override: Option<usize>,
) -> Result<()> {
    use voicsh::benchmark::{
        BenchmarkReport, ResourceMonitor, SystemInfo, benchmark_model, load_wav_file,
        print_guidance, print_json_report, print_results,
    };
    use voicsh::models::download::list_installed_models;
    use voicsh::stt::whisper::compute_default_threads;

    let wav_file = audio.to_string_lossy().to_string();

    // Use all installed models (catalog + any extras like quantized variants)
    let model_list = if models.is_empty() {
        list_installed_models()
    } else {
        models
    };

    if model_list.is_empty() {
        eprintln!("Error: No models available for benchmarking");
        eprintln!();
        eprintln!("Install models with:");
        eprintln!("  voicsh models install <model-name>");
        eprintln!();
        eprintln!("Run 'voicsh models list' to see available models.");
        std::process::exit(1);
    }

    // Load audio file
    let (audio_samples, audio_duration_ms) = match load_wav_file(&wav_file) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("Failed to load WAV file: {}", e);
            eprintln!("File: {}", wav_file);
            std::process::exit(1);
        }
    };

    // Print compact benchmark header
    println!(
        "Benchmarking: {} ({:.1}s, {} samples)",
        wav_file,
        audio_duration_ms as f64 / 1000.0,
        audio_samples.len()
    );

    // Print system information
    let mut system_info = SystemInfo::detect();
    let threads =
        threads_override.unwrap_or_else(|| compute_default_threads(system_info.cpu_threads));
    system_info.whisper_threads = threads;
    system_info.print_report(verbose);
    println!();

    // Run benchmarks
    let monitor = ResourceMonitor::new();
    let mut results = Vec::new();

    for model_name in &model_list {
        if !is_model_installed(model_name) {
            if no_download {
                eprintln!(
                    "Skipping {}: model not installed (--no-download)",
                    model_name
                );
                eprintln!("  Install with: voicsh models install {}", model_name);
                println!();
                continue;
            }

            // Auto-download missing model
            println!("Downloading model {}...", model_name);
            match download_model(model_name, true).await {
                Ok(_) => println!("Model {} downloaded successfully\n", model_name),
                Err(e) => {
                    eprintln!("Failed to download {}: {}", model_name, e);
                    eprintln!("  Try manually: voicsh models install {}", model_name);
                    println!();
                    continue;
                }
            }
        }

        // Print "Running {model}..." without newline
        print!("Running {}... ", model_name);
        std::io::Write::flush(&mut std::io::stdout()).unwrap_or(());

        let bench_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            benchmark_model(
                model_name,
                "auto", // Use auto language detection
                &audio_samples,
                audio_duration_ms,
                &monitor,
                iterations,
                verbose,
                threads,
            )
        }));

        match bench_result {
            Ok(Ok(result)) => {
                let rtf_ok = result.realtime_factor < 1.0;
                let indicator = if rtf_ok { "ok" } else { "SLOW" };
                println!(
                    "{}ms for {:.1}s audio -> RTF {:.2} ({})",
                    result.elapsed_ms,
                    audio_duration_ms as f64 / 1000.0,
                    result.realtime_factor,
                    indicator,
                );

                if verbose >= 1 {
                    println!(
                        "  \"{}\" [confidence: {:.2}]",
                        result.transcription.trim(),
                        result.confidence
                    );
                }

                results.push(result);
            }
            Ok(Err(e)) => {
                println!("FAILED");
                eprintln!("  Error: {}", e);
            }
            Err(_) => {
                println!("CRASHED");
                eprintln!("  Model panicked during benchmark, skipping.");
            }
        }
    }

    if results.is_empty() {
        eprintln!("No models were benchmarked successfully.");
        std::process::exit(1);
    }

    // Output results in requested format
    if output == "json" {
        let report = BenchmarkReport {
            system_info,
            audio_file: wav_file,
            audio_samples: audio_samples.len(),
            audio_duration_ms,
            iterations,
            results,
        };
        print_json_report(&report);
    } else {
        print_results(&results, verbose);
        print_guidance(&results, &system_info);
    }

    Ok(())
}
