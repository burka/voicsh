//! Voice typing application entry point.
//!
//! Orchestrates the complete voice-to-text flow:
//! record → transcribe → inject

use crate::audio::capture::CpalAudioSource;
use crate::audio::recorder::AudioSource;
use crate::audio::vad::VadConfig;
use crate::audio::wav::WavAudioSource;
use crate::config::{Config, InjectionMethod, resolve_hallucination_filters};
use crate::defaults;
use crate::error::{Result, VoicshError};
use crate::inject::injector::SystemCommandExecutor;
use crate::models::catalog::{english_variant, get_model, resolve_model_for_language};
use crate::models::download::{
    download_model, find_any_installed_model, is_model_installed, model_path,
};
use crate::pipeline::adaptive_chunker::AdaptiveChunkerConfig;
use crate::pipeline::orchestrator::{Pipeline, PipelineConfig};
use crate::pipeline::post_processor::build_post_processors;
use crate::pipeline::sink::{CollectorSink, InjectorSink, StdoutSink, TextSink};
use crate::stt::fan_out::FanOutTranscriber;
use crate::stt::loader::{TranscriberSettings, open_transcriber};
use crate::stt::transcriber::Transcriber;
use crate::sys::suppress_audio_warnings;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "portal")]
use crate::inject::portal::PortalSession;

/// Convert a buffer duration (seconds) to a chunk channel capacity.
///
/// Divides the buffer by the target chunk duration to estimate how many
/// chunks can be in-flight. Minimum capacity is 2.
fn chunk_buffer_capacity(buffer_secs: u64, chunk_secs: u32) -> usize {
    let divisor = (chunk_secs as usize).max(1);
    (buffer_secs as usize).div_ceil(divisor).max(2)
}

/// Build an `AdaptiveChunkerConfig` from a target chunk duration in seconds.
///
/// Scales `max_chunk_ms` proportionally (≈2.4× the target) so the chunker
/// has headroom to find silence gaps before forcing emission.
fn chunker_config_from_secs(
    chunk_secs: u32,
    pre_speech_ms: Option<u32>,
    post_speech_ms: Option<u32>,
) -> AdaptiveChunkerConfig {
    let target_ms = chunk_secs.max(1) * 1000;
    let max_ms = target_ms * 12 / 5; // ≈2.4× target
    let mut config = AdaptiveChunkerConfig {
        target_chunk_ms: target_ms,
        max_chunk_ms: max_ms,
        ..AdaptiveChunkerConfig::default()
    };
    if let Some(ms) = pre_speech_ms {
        config.pre_speech_ms = ms;
    }
    if let Some(ms) = post_speech_ms {
        config.post_speech_ms = ms;
    }
    config
}

/// Configuration for pipeline execution, bundling CLI parameters.
struct PipelineRunConfig {
    quiet: bool,
    verbosity: u8,
    buffer_secs: u64,
    chunk_secs: u32,
    pre_speech_ms: Option<u32>,
    post_speech_ms: Option<u32>,
}

/// Run pipe mode: read WAV from stdin → transcribe → write to stdout.
///
/// # Arguments
/// * `config` - Base configuration (can be overridden by CLI args)
/// * `model` - Optional model override from CLI
/// * `language` - Optional language override from CLI
/// * `quiet` - Suppress status messages
/// * `verbosity` - Verbosity level (0=default, 1=clean output, 2=full diagnostics)
/// * `no_download` - Prevent automatic model download
///
/// # Returns
/// Ok(()) on success, or an error if any step fails
pub async fn run_pipe_command(
    mut config: Config,
    model: Option<String>,
    language: Option<String>,
    quiet: bool,
    verbosity: u8,
    no_download: bool,
    buffer_secs: u64,
) -> Result<()> {
    // Apply CLI overrides
    if let Some(m) = model {
        config.stt.model = m;
    }
    if let Some(l) = language {
        config.stt.language = l;
    }
    config.resolve_system_language();

    // Load model
    if verbosity >= 1 {
        eprintln!(
            "Loading model '{}'... ({})",
            config.stt.model,
            defaults::gpu_backend()
        );
    }
    let transcriber: Arc<dyn Transcriber> =
        create_transcriber(&config, quiet, verbosity, no_download).await?;

    // Read WAV from stdin
    let audio_source: Box<dyn AudioSource> = Box::new(WavAudioSource::from_stdin()?);

    let hallucination_filters =
        resolve_hallucination_filters(&config.transcription.hallucination_filters);
    let pipeline_config = PipelineConfig {
        vad: VadConfig {
            speech_threshold: config.audio.vad_threshold,
            silence_duration_ms: config.audio.silence_duration_ms,
            ..Default::default()
        },
        chunker: AdaptiveChunkerConfig::default(),
        verbosity,
        auto_level: false, // No auto-level for file input
        quiet: true,       // No meter display for pipe mode
        sample_rate: defaults::SAMPLE_RATE,
        chunk_buffer: chunk_buffer_capacity(buffer_secs, 3),
        hallucination_filters,
        ..Default::default()
    };

    tokio::task::spawn_blocking(move || {
        transcribe_to_completion(
            pipeline_config,
            audio_source,
            transcriber,
            Box::new(StdoutSink),
        )
    })
    .await
    .map_err(|e| VoicshError::Transcription {
        message: format!(
            "Pipe transcription stopped unexpectedly: {e}. Re-run with -v for details."
        ),
    })??;
    Ok(())
}

/// Runs a pipeline over a finite source until every chunk reached the sink.
///
/// Returns the sink's accumulated result. There is no deadline: a slow model
/// may take longer than the audio itself, and the pipeline ends on its own
/// once the source is drained.
fn transcribe_to_completion(
    pipeline_config: PipelineConfig,
    audio_source: Box<dyn AudioSource>,
    transcriber: Arc<dyn Transcriber>,
    sink: Box<dyn TextSink>,
) -> Result<Option<String>> {
    let mut handle = Pipeline::new(pipeline_config).start(audio_source, transcriber, sink)?;
    let result = handle.wait_for_result(Duration::MAX);
    // The result was already taken, so stop() only joins the finished threads.
    handle.stop();
    Ok(result)
}

/// CLI overrides for the record command.
pub struct RecordConfig {
    pub config: Config,
    pub device: Option<String>,
    pub model: Option<String>,
    pub language: Option<String>,
    pub injection_backend: Option<String>,
    pub quiet: bool,
    pub verbosity: u8,
    pub no_download: bool,
    pub once: bool,
    pub fan_out: bool,
    pub buffer_secs: u64,
    /// Target chunk duration in seconds for the adaptive chunker.
    pub chunk_secs: u32,
    /// Optional override for pre-speech buffer duration (ms).
    pub pre_speech_ms: Option<u32>,
    /// Optional override for post-speech padding duration (ms).
    pub post_speech_ms: Option<u32>,
}

/// Run the record command: capture audio → transcribe → inject text.
///
/// # Arguments
/// * `record` - Configuration and CLI overrides for the record command
///
/// # Returns
/// Ok(()) on success, or an error if any step fails
pub async fn run_record_command(record: RecordConfig) -> Result<()> {
    let RecordConfig {
        mut config,
        device,
        model,
        language,
        injection_backend,
        quiet,
        verbosity,
        no_download,
        once,
        fan_out,
        buffer_secs,
        chunk_secs,
        pre_speech_ms,
        post_speech_ms,
    } = record;

    // Suppress noisy JACK/ALSA warnings before audio init
    suppress_audio_warnings();

    // Check prerequisites first (before any heavy work)
    check_prerequisites(&config.injection.method)?;

    // Apply CLI overrides
    if let Some(d) = device {
        config.audio.device = Some(d);
    }
    if let Some(m) = model {
        config.stt.model = m;
    }
    if let Some(l) = language {
        config.stt.language = l;
    }
    if let Some(b) = injection_backend {
        config.injection.backend =
            b.parse()
                .map_err(|msg: String| VoicshError::ConfigInvalidValue {
                    key: "injection-backend".to_string(),
                    message: msg,
                })?;
    }
    if fan_out {
        config.stt.fan_out = true;
    }
    config.resolve_system_language();

    #[cfg(feature = "portal")]
    let portal = connect_portal(&config.injection.backend, quiet, verbosity).await?;

    // Load model ONCE before the loop (this is the slow part)
    if !quiet {
        eprintln!(
            "Loading model '{}'... ({})",
            config.stt.model,
            defaults::gpu_backend()
        );
    }
    let transcriber: Arc<dyn Transcriber> =
        create_transcriber(&config, quiet, verbosity, no_download).await?;
    if !quiet {
        eprintln!("Ready. Listening...");
    }

    #[cfg(feature = "portal")]
    let make_sink = |config: &Config| {
        InjectorSink::with_portal(
            config.injection.method.clone(),
            config.injection.paste_key.clone(),
            verbosity,
            portal.clone(),
            config.injection.backend.clone(),
        )
    };
    #[cfg(not(feature = "portal"))]
    let make_sink = |config: &Config| {
        InjectorSink::system(
            config.injection.method.clone(),
            config.injection.paste_key.clone(),
            verbosity,
            config.injection.backend.clone(),
        )
    };

    if once {
        run_single_session(
            &config,
            transcriber,
            PipelineRunConfig {
                quiet,
                verbosity,
                buffer_secs,
                chunk_secs,
                pre_speech_ms,
                post_speech_ms,
            },
            make_sink,
        )
        .await
    } else {
        run_continuous(
            &config,
            transcriber,
            PipelineRunConfig {
                quiet,
                verbosity,
                buffer_secs,
                chunk_secs,
                pre_speech_ms,
                post_speech_ms,
            },
            make_sink,
        )
        .await
    }
}

/// Connect to the xdg-desktop-portal RemoteDesktop session if needed.
///
/// Returns `Some(session)` when the portal is available, `None` otherwise.
/// Errors only when backend is explicitly Portal but connection fails.
#[cfg(feature = "portal")]
async fn connect_portal(
    backend: &crate::config::InjectionBackend,
    quiet: bool,
    verbosity: u8,
) -> Result<Option<Arc<PortalSession>>> {
    use crate::config::InjectionBackend;
    match backend {
        InjectionBackend::Portal => {
            if !quiet {
                eprintln!("Connecting to desktop portal for keyboard injection...");
                eprintln!("  You may see a \"Remote Desktop\" dialog — this is normal.");
                eprintln!("  voicsh only simulates keyboard input, not screen sharing.");
            }
            match PortalSession::try_new().await {
                Ok(session) => Ok(Some(Arc::new(session))),
                Err(e) => Err(VoicshError::InjectionFailed {
                    message: format!(
                        "Portal backend selected but connection failed: {}.\n\
                         Run 'voicsh init' to detect the best backend for your environment.",
                        e
                    ),
                }),
            }
        }
        InjectionBackend::Auto => {
            if !quiet {
                eprintln!("Trying desktop portal for keyboard injection...");
                eprintln!("  Tip: run 'voicsh init' to auto-detect the best backend.");
            }
            match tokio::time::timeout(std::time::Duration::from_secs(5), PortalSession::try_new())
                .await
            {
                Ok(Ok(session)) => {
                    if verbosity >= 1 {
                        eprintln!("Portal keyboard access granted.");
                    }
                    Ok(Some(Arc::new(session)))
                }
                Ok(Err(e)) => {
                    if verbosity >= 2 {
                        eprintln!("Portal unavailable ({}), using wtype/ydotool fallback.", e);
                    }
                    Ok(None)
                }
                Err(_) => {
                    if verbosity >= 2 {
                        eprintln!("Portal timed out, using wtype/ydotool fallback.");
                    }
                    Ok(None)
                }
            }
        }
        InjectionBackend::Wtype | InjectionBackend::Ydotool => Ok(None),
    }
}

/// Build a `PipelineConfig` for the interactive recording path.
///
/// Both `run_continuous` and `run_single_session` share identical config
/// construction; this helper eliminates the duplication.
fn build_pipeline_config(config: &Config, run_config: &PipelineRunConfig) -> PipelineConfig {
    let hallucination_filters =
        resolve_hallucination_filters(&config.transcription.hallucination_filters);
    PipelineConfig {
        vad: VadConfig {
            speech_threshold: config.audio.vad_threshold,
            silence_duration_ms: config.audio.silence_duration_ms,
            ..Default::default()
        },
        chunker: chunker_config_from_secs(
            run_config.chunk_secs,
            run_config.pre_speech_ms,
            run_config.post_speech_ms,
        ),
        verbosity: run_config.verbosity,
        auto_level: true,
        quiet: run_config.quiet,
        sample_rate: defaults::SAMPLE_RATE,
        chunk_buffer: chunk_buffer_capacity(run_config.buffer_secs, run_config.chunk_secs),
        hallucination_filters,
        ..Default::default()
    }
}

/// Run the continuous pipeline until interrupted.
async fn run_continuous(
    config: &Config,
    transcriber: Arc<dyn Transcriber>,
    run_config: PipelineRunConfig,
    make_sink: impl FnOnce(&Config) -> InjectorSink<SystemCommandExecutor>,
) -> Result<()> {
    let quiet = run_config.quiet;
    let device_name = config.audio.device.as_deref();
    let audio_source: Box<dyn AudioSource> = Box::new(CpalAudioSource::new(device_name)?);
    let pipeline_config = build_pipeline_config(config, &run_config);

    let sink = make_sink(config);
    let post_processors = build_post_processors(config);

    let pipeline = Pipeline::new(pipeline_config);
    let handle = pipeline.start_with_post_processors(
        audio_source,
        transcriber,
        Box::new(sink),
        post_processors,
    )?;

    // Wait for Ctrl+C
    tokio::signal::ctrl_c()
        .await
        .map_err(|e| VoicshError::SignalHandler {
            message: format!("Failed to wait for Ctrl+C: {e}"),
        })?;

    if !quiet {
        eprintln!("\nShutting down...");
    }

    handle.stop();
    Ok(())
}

/// Run a single recording session using CollectorSink.
///
/// Records until Ctrl+C, collects all transcriptions, then injects the result.
async fn run_single_session(
    config: &Config,
    transcriber: Arc<dyn Transcriber>,
    run_config: PipelineRunConfig,
    make_sink: impl FnOnce(&Config) -> InjectorSink<SystemCommandExecutor>,
) -> Result<()> {
    let quiet = run_config.quiet;
    let verbosity = run_config.verbosity;
    let device_name = config.audio.device.as_deref();
    let audio_source: Box<dyn AudioSource> = Box::new(CpalAudioSource::new(device_name)?);
    let pipeline_config = build_pipeline_config(config, &run_config);

    let sink = CollectorSink::new();
    let post_processors = build_post_processors(config);
    let pipeline = Pipeline::new(pipeline_config);
    let handle = pipeline.start_with_post_processors(
        audio_source,
        transcriber,
        Box::new(sink),
        post_processors,
    )?;

    // Wait for Ctrl+C
    tokio::signal::ctrl_c()
        .await
        .map_err(|e| VoicshError::SignalHandler {
            message: format!("Failed to wait for Ctrl+C: {e}"),
        })?;

    if !quiet {
        eprintln!("\nProcessing...");
    }

    // Stop pipeline and get collected text
    let transcription = handle.stop();

    if let Some(text) = transcription
        && !text.is_empty()
    {
        if !quiet {
            eprintln!("\"{}\"", text);
        }
        // Use the same sink factory to get portal-aware injection
        let mut injector_sink = make_sink(config);
        injector_sink.handle(&text)?;
        if !quiet && verbosity >= 2 {
            eprintln!("  [injected]");
        }
    }

    Ok(())
}

/// Create the transcriber, handling model download and fan-out if needed.
async fn create_transcriber(
    config: &Config,
    quiet: bool,
    verbosity: u8,
    no_download: bool,
) -> Result<Arc<dyn Transcriber>> {
    let resolved_model = resolve_model_for_language(&config.stt.model, &config.stt.language, quiet);

    // Fan-out: run multilingual + English models in parallel
    if config.stt.fan_out
        && config.stt.language == defaults::AUTO_LANGUAGE
        && let Some(en) = english_variant(&resolved_model)
        && en != resolved_model
    {
        let ml =
            load_single_model(&resolved_model, &config.stt.language, quiet, no_download).await?;
        let en = load_single_model(en, defaults::ENGLISH_LANGUAGE, quiet, no_download).await?;
        if verbosity >= 1 {
            eprintln!("Fan-out: {} + {}", ml.model_name(), en.model_name());
        }
        return Ok(Arc::new(FanOutTranscriber::new(vec![ml, en])));
    }

    // Warn if fan-out was requested but won't be used
    if config.stt.fan_out && config.stt.language != defaults::AUTO_LANGUAGE && !quiet {
        eprintln!(
            "Note: --fan-out is only used with language='auto' (current: '{}'). Using single model.",
            config.stt.language
        );
    }

    load_single_model(&resolved_model, &config.stt.language, quiet, no_download).await
}

/// Load a single model with its catalog backend, downloading if needed.
async fn load_single_model(
    model_name: &str,
    language: &str,
    quiet: bool,
    no_download: bool,
) -> Result<Arc<dyn Transcriber>> {
    let model_to_use = if is_model_installed(model_name) {
        model_name.to_string()
    } else if no_download {
        if let Some(fallback) = find_any_installed_model() {
            if !quiet {
                eprintln!(
                    "Model '{}' not installed (--no-download). Using '{}'.",
                    model_name, fallback
                );
            }
            fallback
        } else {
            return Err(VoicshError::Transcription {
                message: format!(
                    "Model '{}' not installed and --no-download specified.\n\
                     Run: voicsh models install {}",
                    model_name, model_name
                ),
            });
        }
    } else {
        if !quiet {
            eprintln!("Downloading model '{}'...", model_name);
        }
        download_model(model_name, !quiet).await?;
        if !quiet {
            eprintln!("Download complete.");
        }
        model_name.to_string()
    };

    let model_path = build_model_path(&model_to_use)?;
    open_transcriber(
        &model_to_use,
        model_path,
        &TranscriberSettings {
            language: language.to_string(),
            threads: None,
            idle_unload_after: Some(std::time::Duration::from_secs(300)),
        },
    )
}

/// Build the full path to a model file (whisper) or snapshot directory.
fn build_model_path(model: &str) -> Result<PathBuf> {
    let path = PathBuf::from(model);

    // Reject path traversal before checking existence (../../etc/passwd could exist)
    if !path.is_absolute() && (model.contains("..") || model.contains('/') || model.contains('\\'))
    {
        return Err(VoicshError::Transcription {
            message: format!(
                "Invalid model name '{}'. Use a catalog model name (e.g., 'base', 'tiny.en') \
                 or an absolute path to a model file.",
                model
            ),
        });
    }

    if path.is_absolute() || path.exists() {
        return Ok(path);
    }

    if get_model(model).is_some() {
        if is_model_installed(model) {
            return Ok(model_path(model));
        }

        return Err(VoicshError::Transcription {
            message: format!(
                "Model '{}' is not installed. Run 'voicsh models install {}' to download it.",
                model, model
            ),
        });
    }

    // Non-catalog model: check the standard cache directory
    let cache_path = model_path(model);
    if cache_path.exists() {
        return Ok(cache_path);
    }

    Err(VoicshError::TranscriptionModelNotFound {
        path: cache_path.display().to_string(),
    })
}

/// Check that required system tools are available.
///
/// The `wl-copy` prerequisite is only required when `method` is
/// `InjectionMethod::Clipboard`. Portal-only setups (`InjectionMethod::Direct`)
/// do not use the clipboard path and must not fail on a missing `wl-copy`.
fn check_prerequisites(method: &InjectionMethod) -> Result<()> {
    if *method == InjectionMethod::Clipboard
        && Command::new("wl-copy").arg("--version").output().is_err()
    {
        return Err(VoicshError::InjectionToolNotFound {
            tool: "wl-copy".to_string(),
        });
    }

    let wtype_works = match Command::new("wtype").arg("").output() {
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            !stderr.contains("does not support")
        }
        Err(_) => false,
    };

    let ydotool_works = match Command::new("ydotool").args(["type", "--help"]).output() {
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            !stderr.contains("backend unavailable")
        }
        Err(_) => false,
    };

    if !wtype_works && !ydotool_works {
        // With the portal feature, wtype/ydotool absence is not fatal -
        // the portal may provide key injection at runtime.
        #[cfg(feature = "portal")]
        {
            eprintln!(
                "Warning: Neither wtype nor ydotool available.\n\
                 Will attempt xdg-desktop-portal RemoteDesktop for key injection."
            );
            return Ok(());
        }

        #[cfg(not(feature = "portal"))]
        {
            let ydotool_installed = Command::new("ydotool").arg("--version").output().is_ok()
                || Command::new("ydotool")
                    .arg("type")
                    .arg("--help")
                    .output()
                    .is_ok();

            let wtype_installed = Command::new("wtype").arg("--help").output().is_ok();

            let mut msg = String::from("Text injection not available:\n");

            if wtype_installed {
                msg.push_str(
                    "  - wtype: installed but compositor doesn't support virtual keyboard\n",
                );
            } else {
                msg.push_str("  - wtype: not installed\n");
            }

            if ydotool_installed {
                msg.push_str("  - ydotool: installed but ydotoold daemon not running\n\n");
                msg.push_str("Fix: Start ydotoold daemon: sudo ydotoold &\n");
                msg.push_str("  Or: systemctl --user enable --now ydotool (if available)");
            } else {
                msg.push_str("  - ydotool: not installed\n\n");
                msg.push_str("Install one of:\n");
                msg.push_str("  sudo apt install wtype  (for Sway/wlroots compositors)\n");
                msg.push_str("  sudo apt install ydotool  (then start ydotoold daemon)");
            }

            return Err(VoicshError::InjectionFailed { message: msg });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Path security tests ──────────────────────────────────────────────

    #[test]
    fn test_build_model_path_with_absolute_path() {
        let path = build_model_path("/absolute/path/to/model.bin").unwrap();
        assert_eq!(path, PathBuf::from("/absolute/path/to/model.bin"));
    }

    #[test]
    fn test_build_model_path_with_relative_path() {
        let result = build_model_path("./custom/model.bin");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid model name")
        );
    }

    #[test]
    fn test_build_model_path_with_model_name_not_installed() {
        let result = build_model_path("base.en");
        if result.is_err() {
            let err_msg = result.unwrap_err().to_string();
            assert!(err_msg.contains("not installed") || err_msg.contains("voicsh models install"));
        }
    }

    #[test]
    fn test_build_model_path_with_model_name_and_bin_extension() {
        // Non-catalog model with .bin extension: resolves to cache dir or errors
        let result = build_model_path("ggml-tiny.bin");
        if let Ok(path) = result {
            // If model is installed, path should be in the cache directory
            assert!(
                path.to_string_lossy().contains("voicsh"),
                "Path should be in cache dir: {:?}",
                path
            );
        } else {
            let err_msg = result.unwrap_err().to_string();
            assert!(
                err_msg.contains("not found"),
                "Error should mention 'not found': {}",
                err_msg
            );
        }
    }

    #[test]
    fn test_build_model_path_with_windows_path() {
        let result = build_model_path("custom\\models\\model.bin");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid model name")
        );
    }

    #[test]
    fn test_build_model_path_with_unknown_model_name() {
        // Unknown model not installed: should error with cache path
        let result = build_model_path("custom-model");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("not found") && err_msg.contains("ggml-custom-model.bin"),
            "Error should reference the model file: {}",
            err_msg
        );
    }

    #[test]
    fn test_build_model_path_catalog_model_error_contains_install_command() {
        let result = build_model_path("tiny.en");
        if result.is_err() {
            let err_msg = result.unwrap_err().to_string();
            assert!(
                err_msg.contains("voicsh models install"),
                "Error message should suggest install command: {}",
                err_msg
            );
        }
    }

    #[test]
    fn test_build_model_path_rejects_traversal() {
        let result = build_model_path("../../etc/passwd");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid model name")
        );
    }

    #[test]
    fn test_build_model_path_rejects_traversal_with_extension() {
        let result = build_model_path("../../../tmp/evil.bin");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid model name")
        );
    }

    #[test]
    fn test_build_model_path_allows_absolute() {
        let result = build_model_path("/absolute/path/model.bin");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), PathBuf::from("/absolute/path/model.bin"));
    }

    #[test]
    fn test_build_model_path_rejects_double_dot_anywhere() {
        // Even if not at the start, .. is dangerous
        let result = build_model_path("safe/../unsafe/model.bin");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid model name"));
    }

    #[test]
    fn test_build_model_path_rejects_hidden_traversal() {
        // Sneaky path with hidden directory traversal
        let result = build_model_path("models/../../etc/shadow");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid model name"));
    }

    #[test]
    fn test_build_model_path_rejects_forward_slash_in_name() {
        // Even single forward slash is rejected for non-absolute paths
        let result = build_model_path("models/subdir/model.bin");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid model name"));
    }

    #[test]
    fn test_build_model_path_rejects_mixed_slashes() {
        // Mixed forward and backward slashes
        let result = build_model_path("models/subdir\\model.bin");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid model name"));
    }

    #[test]
    fn test_build_model_path_error_message_quality_catalog() {
        // Catalog model error should be actionable
        let result = build_model_path("tiny");
        if result.is_err() {
            let err_msg = result.unwrap_err().to_string();
            // Should contain both what's wrong AND how to fix it
            assert!(
                err_msg.contains("not installed") && err_msg.contains("voicsh models install"),
                "Error should explain problem and solution: {}",
                err_msg
            );
        }
    }

    #[test]
    fn test_build_model_path_error_message_quality_invalid() {
        // Invalid path error should guide user to valid options
        let result = build_model_path("../bad/path.bin");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        // Should mention both catalog names AND absolute paths as valid options
        assert!(
            err_msg.contains("catalog model name") || err_msg.contains("absolute path"),
            "Error should guide to valid options: {}",
            err_msg
        );
    }

    // ── Buffer capacity tests ────────────────────────────────────────────

    #[test]
    fn test_chunk_buffer_capacity_default() {
        // 10s buffer / 3s chunks = 4 (ceiling division)
        assert_eq!(chunk_buffer_capacity(10, 3), 4);
    }

    #[test]
    fn test_chunk_buffer_capacity_large() {
        // 5 minutes = 300s / 3 = 100
        assert_eq!(chunk_buffer_capacity(300, 3), 100);
    }

    #[test]
    fn test_chunk_buffer_capacity_minimum() {
        // Very small values clamp to minimum of 2
        assert_eq!(chunk_buffer_capacity(0, 3), 2);
        assert_eq!(chunk_buffer_capacity(1, 3), 2);
    }

    #[test]
    fn test_chunk_buffer_capacity_exact_multiple() {
        // 9s / 3 = 3
        assert_eq!(chunk_buffer_capacity(9, 3), 3);
        // 6s / 3 = 2
        assert_eq!(chunk_buffer_capacity(6, 3), 2);
    }

    #[test]
    fn test_chunk_buffer_capacity_non_multiple() {
        // 7s / 3 = 3 (ceiling)
        assert_eq!(chunk_buffer_capacity(7, 3), 3);
        // 20s / 3 = 7 (ceiling)
        assert_eq!(chunk_buffer_capacity(20, 3), 7);
    }

    #[test]
    fn test_chunk_buffer_capacity_boundary_at_minimum() {
        // Test edge case: 2s should give exactly 2 (not fall below)
        assert_eq!(chunk_buffer_capacity(2, 3), 2);
        assert_eq!(chunk_buffer_capacity(3, 3), 2);
    }

    #[test]
    fn test_chunk_buffer_capacity_boundary_at_transition() {
        // Test transition from minimum (2) to calculated value (3)
        assert_eq!(chunk_buffer_capacity(4, 3), 2);
        assert_eq!(chunk_buffer_capacity(5, 3), 2);
        assert_eq!(chunk_buffer_capacity(6, 3), 2);
        assert_eq!(chunk_buffer_capacity(7, 3), 3); // First value > 2
    }

    #[test]
    fn test_chunk_buffer_capacity_very_large() {
        // 1 hour = 3600s / 3 = 1200
        assert_eq!(chunk_buffer_capacity(3600, 3), 1200);
    }

    #[test]
    fn test_chunk_buffer_capacity_realistic_values() {
        // Common use cases
        assert_eq!(chunk_buffer_capacity(15, 3), 5); // 15s buffer / 3s chunks
        assert_eq!(chunk_buffer_capacity(30, 3), 10); // 30s buffer / 3s chunks
        assert_eq!(chunk_buffer_capacity(60, 3), 20); // 1min buffer / 3s chunks
    }

    #[test]
    fn test_chunk_buffer_capacity_with_larger_chunks() {
        // 10s buffer / 5s chunks = 2
        assert_eq!(chunk_buffer_capacity(10, 5), 2);
        // 30s buffer / 5s chunks = 6
        assert_eq!(chunk_buffer_capacity(30, 5), 6);
        // 60s buffer / 10s chunks = 6
        assert_eq!(chunk_buffer_capacity(60, 10), 6);
    }

    #[test]
    fn test_chunk_buffer_capacity_zero_chunk_secs_clamped() {
        // chunk_secs=0 should not panic (clamped to 1)
        assert_eq!(chunk_buffer_capacity(10, 0), 10);
    }

    // ── Chunker config tests ──────────────────────────────────────────

    #[test]
    fn test_chunker_config_default_3s() {
        let cfg = chunker_config_from_secs(3, None, None);
        assert_eq!(cfg.target_chunk_ms, 3000);
        assert_eq!(cfg.max_chunk_ms, 7200); // 3000 * 12/5
    }

    #[test]
    fn test_chunker_config_5s() {
        let cfg = chunker_config_from_secs(5, None, None);
        assert_eq!(cfg.target_chunk_ms, 5000);
        assert_eq!(cfg.max_chunk_ms, 12000);
    }

    #[test]
    fn test_chunker_config_1s() {
        let cfg = chunker_config_from_secs(1, None, None);
        assert_eq!(cfg.target_chunk_ms, 1000);
        assert_eq!(cfg.max_chunk_ms, 2400);
    }

    #[test]
    fn test_chunker_config_zero_clamped() {
        // 0 is clamped to 1s
        let cfg = chunker_config_from_secs(0, None, None);
        assert_eq!(cfg.target_chunk_ms, 1000);
        assert_eq!(cfg.max_chunk_ms, 2400);
    }

    #[test]
    fn test_chunker_config_preserves_gap_defaults() {
        let cfg = chunker_config_from_secs(3, None, None);
        let defaults = AdaptiveChunkerConfig::default();
        assert_eq!(cfg.initial_gap_ms, defaults.initial_gap_ms);
        assert_eq!(cfg.min_gap_ms, defaults.min_gap_ms);
        assert_eq!(cfg.sample_rate, defaults.sample_rate);
    }

    // ── Pipe mode ────────────────────────────────────────────────────────

    #[test]
    fn transcribe_to_completion_delivers_the_whole_file_to_the_sink() {
        // Regression: pipe mode stopped the pipeline right after starting it,
        // so the sink never saw a transcription and nothing was printed.
        let fixture = std::fs::File::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/quick_brown_fox.wav"
        ))
        .unwrap();
        let audio_source = Box::new(WavAudioSource::from_reader(Box::new(fixture)).unwrap());
        let transcriber = Arc::new(crate::stt::transcriber::MockTranscriber::new("mock"));
        let pipeline_config = PipelineConfig {
            quiet: true,
            ..Default::default()
        };

        let result = transcribe_to_completion(
            pipeline_config,
            audio_source,
            transcriber,
            Box::new(CollectorSink::new()),
        )
        .unwrap();

        assert_eq!(result.as_deref(), Some("mock transcription"));
    }
}
