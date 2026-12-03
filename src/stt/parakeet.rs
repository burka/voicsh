//! NVIDIA Parakeet TDT and Nemotron speech-to-text via ONNX Runtime.
//!
//! Both models run through [`parakeet_rs`], on the CPU unless the
//! `parakeet-cuda` feature puts full-precision models on an NVIDIA GPU. Each
//! pipeline chunk is transcribed offline (independently); Nemotron's streaming
//! mode is not used.
//!
//! # Feature Gate
//!
//! Requires the `parakeet` feature. The build downloads a prebuilt ONNX Runtime
//! (see DEVELOPMENT.md, "Parakeet backend").

use crate::audio::vad::{Clock, SystemClock};
use crate::defaults;
use crate::error::{Result, VoicshError};
use crate::stt::idle_tracker::IdleTracker;
use crate::stt::transcriber::{TokenProbability, Transcriber, TranscriptionResult, pcm_to_f32};
use parakeet_rs::ort::environment::Environment;
use parakeet_rs::{ExecutionConfig, Nemotron, ParakeetTDT, Transcriber as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// Which model architecture a model directory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParakeetArchitecture {
    /// Parakeet TDT: detects the language itself, no language prompt.
    Tdt,
    /// Nemotron ASR: prompted with a target language (or `auto`).
    Nemotron,
}

/// Configuration for [`ParakeetTranscriber`].
#[derive(Debug, Clone)]
pub struct ParakeetConfig {
    pub architecture: ParakeetArchitecture,
    /// Directory holding the model's ONNX graphs and tokenizer.
    pub model_dir: PathBuf,
    /// Language code (e.g. "de", "en") or "auto".
    pub language: String,
    /// ONNX Runtime intra-op threads (None = parakeet-rs default).
    pub threads: Option<usize>,
    /// int8 weights: always run on the CPU, even with `parakeet-cuda`.
    pub quantized: bool,
    /// How long the model can sit idle in memory before unloading. `None` = never unload.
    pub idle_unload_after: Option<Duration>,
}

/// A loaded model. Boxed: the engines are large and moved in and out of the slot.
enum Engine {
    Tdt(Box<ParakeetTDT>),
    Nemotron(Box<Nemotron>),
}

/// Parakeet TDT / Nemotron transcriber.
///
/// The engine needs `&mut` access, so it sits behind a mutex; it is unloaded
/// after the configured idle time and reloaded lazily on the next chunk.
pub struct ParakeetTranscriber {
    engine: Mutex<Option<Engine>>,
    config: ParakeetConfig,
    model_name: String,
    idle: IdleTracker,
}

impl std::fmt::Debug for ParakeetTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParakeetTranscriber")
            .field("config", &self.config)
            .field("model_name", &self.model_name)
            .finish_non_exhaustive()
    }
}

impl ParakeetTranscriber {
    /// Load the model using the system clock for idle tracking.
    ///
    /// # Errors
    /// `TranscriptionModelNotFound` if the model directory doesn't exist,
    /// `TranscriptionInferenceFailed` if ONNX Runtime can't load the model or
    /// Nemotron doesn't support the configured language.
    pub fn new(config: ParakeetConfig) -> Result<Self> {
        Self::new_with_clock(config, Arc::new(SystemClock))
    }

    /// Like [`new`](Self::new), with an injected clock for idle tracking.
    pub(crate) fn new_with_clock(config: ParakeetConfig, clock: Arc<dyn Clock>) -> Result<Self> {
        if !config.model_dir.is_dir() {
            return Err(VoicshError::TranscriptionModelNotFound {
                path: config.model_dir.display().to_string(),
            });
        }
        if config.architecture == ParakeetArchitecture::Tdt
            && config.language != defaults::AUTO_LANGUAGE
        {
            eprintln!(
                "voicsh: Parakeet TDT detects the spoken language itself; language '{}' is not applied.",
                config.language
            );
        }
        let model_name = config.model_dir.file_name().map_or_else(
            || "unknown".to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let engine = load_engine(&config)?;
        let idle = IdleTracker::new(config.idle_unload_after, clock);
        Ok(Self {
            engine: Mutex::new(Some(engine)),
            config,
            model_name,
            idle,
        })
    }

    /// Returns `true` if the model is currently loaded in memory.
    #[cfg(test)]
    #[allow(clippy::unwrap_used)] // Mutex poisoning means the owning thread already panicked; propagate.
    pub(crate) fn is_loaded(&self) -> bool {
        self.engine.lock().unwrap().is_some()
    }
}

impl Transcriber for ParakeetTranscriber {
    fn transcribe(&self, audio: &[i16]) -> Result<TranscriptionResult> {
        let samples = pcm_to_f32(audio);
        let mut guard =
            self.engine
                .lock()
                .map_err(|e| VoicshError::TranscriptionInferenceFailed {
                    message: format!("Failed to acquire model lock: {e}"),
                })?;
        let mut engine = match guard.take() {
            Some(engine) => engine,
            None => {
                eprintln!("voicsh: reloading model '{}'", self.model_name);
                load_engine(&self.config)?
            }
        };
        let result = engine.transcribe(samples, &self.config.language);
        *guard = Some(engine);
        drop(guard);
        self.idle.mark_used();
        result
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn try_unload_if_idle(&self) -> bool {
        let unloaded = self.idle.unload_if_idle(&self.engine);
        if unloaded {
            eprintln!(
                "voicsh: unloaded model '{}' after {:?} idle",
                self.model_name,
                self.idle.threshold().unwrap_or_default()
            );
        }
        unloaded
    }
}

impl Engine {
    fn transcribe(
        &mut self,
        samples: Vec<f32>,
        configured_language: &str,
    ) -> Result<TranscriptionResult> {
        match self {
            Engine::Tdt(model) => {
                let result = model
                    .transcribe_samples(samples, defaults::SAMPLE_RATE, 1, None)
                    .map_err(inference_error)?;
                Ok(TranscriptionResult::from_text(strip_unknown_token(
                    &result.text,
                )))
            }
            Engine::Nemotron(model) => {
                let tokens = model
                    .transcribe_audio_with_tokens(&samples)
                    .map_err(inference_error)?;
                Ok(nemotron_result(
                    tokens.iter().map(|t| (t.text.as_str(), t.logprob)),
                    configured_language,
                ))
            }
        }
    }
}

fn inference_error(error: parakeet_rs::Error) -> VoicshError {
    VoicshError::TranscriptionInferenceFailed {
        message: format!("ONNX inference failed: {error}"),
    }
}

fn load_engine(config: &ParakeetConfig) -> Result<Engine> {
    let (mut engine, placement) =
        load_preferring_gpu(gpu_provider(config.quantized, cuda_provider), |provider| {
            load_model(config, provider)
        })?;
    report_placement(&placement);
    if let Engine::Nemotron(model) = &mut engine {
        model.set_target_lang(&config.language).map_err(|e| {
            VoicshError::TranscriptionInferenceFailed {
                message: format!(
                    "Nemotron cannot transcribe language '{}': {e}\n\
                     Set a supported language, e.g.: voicsh config set stt.language auto",
                    config.language
                ),
            }
        })?;
    }
    Ok(engine)
}

fn load_model(
    config: &ParakeetConfig,
    provider: Option<parakeet_rs::ExecutionProvider>,
) -> Result<Engine> {
    let execution = execution_config(config, provider)?;
    let load_error = |error: parakeet_rs::Error| VoicshError::TranscriptionInferenceFailed {
        message: format!(
            "Failed to load model from {}: {error}",
            config.model_dir.display()
        ),
    };
    match config.architecture {
        ParakeetArchitecture::Tdt => {
            ParakeetTDT::from_pretrained(&config.model_dir, Some(execution))
                .map(|model| Engine::Tdt(Box::new(model)))
        }
        ParakeetArchitecture::Nemotron => {
            Nemotron::from_pretrained(&config.model_dir, Some(execution))
                .map(|model| Engine::Nemotron(Box::new(model)))
        }
    }
    .map_err(load_error)
}

/// Where a model load ended up running.
#[derive(Debug, PartialEq)]
enum Placement {
    Gpu,
    Cpu,
    /// The GPU load failed with this cause and the CPU load succeeded.
    CpuAfterGpuFailure(String),
}

/// Load with the GPU provider if there is one, falling back to the CPU.
///
/// The CUDA provider registers even when cuDNN is missing; ONNX Runtime only
/// loads cuDNN while building the session, so that failure shows up here. If
/// the CPU load fails too, the model itself is unusable and its CPU error is
/// returned.
fn load_preferring_gpu<P, T>(
    gpu: Option<P>,
    load: impl Fn(Option<P>) -> Result<T>,
) -> Result<(T, Placement)> {
    let Some(provider) = gpu else {
        return load(None).map(|loaded| (loaded, Placement::Cpu));
    };
    match load(Some(provider)) {
        Ok(loaded) => Ok((loaded, Placement::Gpu)),
        Err(gpu_error) => {
            load(None).map(|loaded| (loaded, Placement::CpuAfterGpuFailure(gpu_error.to_string())))
        }
    }
}

/// Set once a GPU load failed: later loads (reloads after idle unloading) go
/// straight to the CPU instead of failing on the GPU again.
static GPU_LOAD_FAILED: AtomicBool = AtomicBool::new(false);

/// Report on stderr, once per process, that Parakeet runs on the GPU, or why it
/// fell back to the CPU.
fn report_placement(placement: &Placement) {
    static GPU_REPORTED: AtomicBool = AtomicBool::new(false);
    match placement {
        Placement::Gpu => {
            if !GPU_REPORTED.swap(true, Ordering::Relaxed) {
                eprintln!("{}", cuda_report(&Ok(())));
            }
        }
        Placement::Cpu => {}
        Placement::CpuAfterGpuFailure(cause) => {
            GPU_LOAD_FAILED.store(true, Ordering::Relaxed);
            eprintln!("{}", cuda_report(&Err(cause.clone())));
        }
    }
}

fn execution_config(
    config: &ParakeetConfig,
    provider: Option<parakeet_rs::ExecutionProvider>,
) -> Result<ExecutionConfig> {
    let execution = ExecutionConfig::new().with_environment(ort_environment()?);
    let execution = match provider {
        Some(provider) => execution.with_execution_provider(provider),
        None => execution,
    };
    Ok(match config.threads {
        Some(threads) => execution.with_intra_threads(threads),
        None => execution,
    })
}

/// The GPU execution provider for a model load, or `None` for ONNX Runtime's
/// default CPU provider.
///
/// Quantized (int8) models stay on the CPU: the CUDA provider does not speed
/// them up. `cuda` is only consulted for full-precision models, so an int8
/// model never loads the CUDA libraries.
fn gpu_provider<P>(quantized: bool, cuda: impl FnOnce() -> Option<P>) -> Option<P> {
    if quantized { None } else { cuda() }
}

/// The CUDA execution provider, unless it fails to register in this process or
/// a GPU load already failed.
///
/// Probed once per process (model reloads after idle unloading reuse the
/// verdict); a failed probe is reported once on stderr.
#[cfg(feature = "parakeet-cuda")]
fn cuda_provider() -> Option<parakeet_rs::ExecutionProvider> {
    static REGISTERS: OnceLock<bool> = OnceLock::new();
    let registers = *REGISTERS.get_or_init(|| {
        let probe = ort_environment()
            .map_err(|e| e.to_string())
            .and_then(|environment| probe_cuda_provider(&environment));
        if probe.is_err() {
            eprintln!("{}", cuda_report(&probe));
        }
        probe.is_ok()
    });
    (registers && !GPU_LOAD_FAILED.load(Ordering::Relaxed))
        .then_some(parakeet_rs::ExecutionProvider::Cuda)
}

/// Without `parakeet-cuda` Parakeet always runs on the CPU.
#[cfg(not(feature = "parakeet-cuda"))]
fn cuda_provider() -> Option<parakeet_rs::ExecutionProvider> {
    None
}

/// Register the CUDA execution provider on a throwaway session builder.
///
/// parakeet-rs registers CUDA without `error_on_failure`, so ONNX Runtime
/// silently runs on the CPU when the provider libraries cannot be loaded. This
/// probe surfaces that failure instead. cuDNN loads only later, when a session
/// is built; [`load_preferring_gpu`] handles that failure.
#[cfg(feature = "parakeet-cuda")]
fn probe_cuda_provider(environment: &Environment) -> std::result::Result<(), String> {
    use parakeet_rs::ort::ep::ExecutionProvider as _;
    let mut builder =
        parakeet_rs::ort::session::Session::builder(environment).map_err(|e| e.to_string())?;
    parakeet_rs::ort::ep::CUDA::default()
        .register(&mut builder)
        .map_err(|e| e.to_string())
}

/// The stderr report of whether Parakeet runs on the GPU, and if not, why and
/// what to install.
fn cuda_report(outcome: &std::result::Result<(), String>) -> String {
    match outcome {
        Ok(()) => "voicsh: Parakeet runs on the GPU (ONNX Runtime CUDA provider)".to_string(),
        Err(cause) => format!(
            "voicsh: Parakeet runs on the CPU: the ONNX Runtime CUDA provider is unavailable: {cause}\n\
             To use the GPU, install cuDNN 9 for CUDA 13 (libcudnn.so.9 on the loader path) and put \
             libonnxruntime_providers_shared.so and libonnxruntime_providers_cuda.so next to the voicsh binary \
             (see DEVELOPMENT.md, \"GPU Backend Dependencies\")."
        ),
    }
}

/// The process-wide ONNX Runtime environment.
///
/// ONNX Runtime allows one environment per process, so it is created once and
/// shared by every model load (including reloads after idle unloading).
fn ort_environment() -> Result<Environment> {
    static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            parakeet_rs::ort::init()
                .with_name("voicsh")
                .with_telemetry(false)
                .build()
                .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(|message| VoicshError::TranscriptionInferenceFailed {
            message: format!("Failed to initialise ONNX Runtime: {message}"),
        })
}

/// Build a result from Nemotron's `(piece, log-probability)` tokens.
///
/// The multilingual model emits inline language tags (`<de-DE>`); the first
/// one becomes the result language (primary subtag, e.g. "de"). Without a
/// tag, a non-auto configured language is reported. Confidence is the mean
/// token probability, as for whisper.
fn nemotron_result<'a>(
    tokens: impl IntoIterator<Item = (&'a str, f32)>,
    configured_language: &str,
) -> TranscriptionResult {
    let mut text = String::new();
    let mut detected_language = None;
    let mut token_probabilities = Vec::new();
    for (piece, logprob) in tokens {
        if let Some(tag) = language_tag(piece) {
            detected_language.get_or_insert(tag);
            continue;
        }
        text.push_str(piece);
        token_probabilities.push(TokenProbability {
            token: piece.to_string(),
            probability: logprob.exp(),
        });
    }
    let confidence = if token_probabilities.is_empty() {
        0.0
    } else {
        token_probabilities
            .iter()
            .map(|t| t.probability)
            .sum::<f32>()
            / token_probabilities.len() as f32
    };
    let language = match detected_language {
        Some(tag) => tag.to_string(),
        None if configured_language == defaults::AUTO_LANGUAGE => String::new(),
        None => configured_language.to_string(),
    };
    TranscriptionResult {
        text: strip_unknown_token(&text),
        language,
        confidence,
        token_probabilities,
    }
}

/// SentencePiece out-of-vocabulary marker; Parakeet Ultra emits it where its
/// training text had parentheses.
const UNKNOWN_TOKEN: &str = "<unk>";

/// Remove every `<unk>` marker (also when glued to words), collapse the
/// whitespace runs this leaves behind, and trim.
fn strip_unknown_token(text: &str) -> String {
    text.replace(UNKNOWN_TOKEN, " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Primary language subtag of a Nemotron language-tag piece: `<de-DE>` / `<de>` → "de".
fn language_tag(piece: &str) -> Option<&str> {
    let inner = piece.trim().strip_prefix('<')?.strip_suffix('>')?;
    let (primary, region) = match inner.split_once('-') {
        Some((primary, region)) => (primary, Some(region)),
        None => (inner, None),
    };
    let is_primary = primary.len() == 2 && primary.bytes().all(|b| b.is_ascii_lowercase());
    let is_region = region
        .is_none_or(|region| region.len() == 2 && region.bytes().all(|b| b.is_ascii_uppercase()));
    (is_primary && is_region).then_some(primary)
}

#[cfg(test)]
fn config(architecture: ParakeetArchitecture, model_dir: PathBuf) -> ParakeetConfig {
    ParakeetConfig {
        architecture,
        model_dir,
        language: defaults::AUTO_LANGUAGE.to_string(),
        threads: Some(4),
        quantized: false,
        idle_unload_after: Some(Duration::from_secs(5)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_unknown_token_removes_glued_markers() {
        assert_eq!(
            strip_unknown_token("hello <unk>world<unk> x"),
            "hello world x"
        );
    }

    #[test]
    fn test_strip_unknown_token_leaves_clean_text_unchanged() {
        assert_eq!(strip_unknown_token("hello world"), "hello world");
    }

    #[test]
    fn test_strip_unknown_token_only_marker_yields_empty() {
        assert_eq!(strip_unknown_token(" <unk> "), "");
    }

    #[test]
    fn test_strip_unknown_token_collapses_double_spaces() {
        assert_eq!(strip_unknown_token("a <unk> b"), "a b");
    }

    #[test]
    fn test_new_fails_with_model_not_found_for_missing_directory() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("parakeet-tdt-0.6b-v3");

        let error = ParakeetTranscriber::new(config(ParakeetArchitecture::Tdt, missing.clone()))
            .unwrap_err();

        match error {
            VoicshError::TranscriptionModelNotFound { path } => {
                assert_eq!(path, missing.display().to_string());
            }
            other => panic!("expected TranscriptionModelNotFound, got {other:?}"),
        }
    }

    #[test]
    fn test_new_fails_with_load_error_naming_directory_for_empty_tdt_dir() {
        let dir = tempfile::tempdir().unwrap();

        let error =
            ParakeetTranscriber::new(config(ParakeetArchitecture::Tdt, dir.path().to_path_buf()))
                .unwrap_err();

        match error {
            VoicshError::TranscriptionInferenceFailed { message } => {
                let expected = format!("Failed to load model from {}", dir.path().display());
                assert!(message.starts_with(&expected), "message: {message}");
            }
            other => panic!("expected TranscriptionInferenceFailed, got {other:?}"),
        }
    }

    #[test]
    fn test_new_fails_with_load_error_naming_directory_for_empty_nemotron_dir() {
        let dir = tempfile::tempdir().unwrap();

        let error = ParakeetTranscriber::new(config(
            ParakeetArchitecture::Nemotron,
            dir.path().to_path_buf(),
        ))
        .unwrap_err();

        match error {
            VoicshError::TranscriptionInferenceFailed { message } => {
                let expected = format!("Failed to load model from {}", dir.path().display());
                assert!(message.starts_with(&expected), "message: {message}");
            }
            other => panic!("expected TranscriptionInferenceFailed, got {other:?}"),
        }
    }

    #[test]
    fn test_ort_environment_is_shared_across_calls() {
        use parakeet_rs::ort::AsPointer;
        // ONNX Runtime refuses a second environment per process; both calls
        // must succeed by returning the same shared environment.
        let first = ort_environment().unwrap();
        let second = ort_environment().unwrap();
        assert_eq!(first.ptr(), second.ptr());
    }

    #[test]
    fn test_language_tag_extracts_primary_subtag() {
        assert_eq!(language_tag("<de-DE>"), Some("de"));
        assert_eq!(language_tag("<en>"), Some("en"));
        assert_eq!(language_tag(" <fr-CA>"), Some("fr"));
    }

    #[test]
    fn test_language_tag_rejects_non_tags() {
        assert_eq!(language_tag(" Hallo"), None);
        assert_eq!(language_tag("<unk>"), None);
        assert_eq!(language_tag("<de-de>"), None);
        assert_eq!(language_tag("<de->"), None);
        assert_eq!(language_tag("<>"), None);
        assert_eq!(language_tag("<"), None);
    }

    #[test]
    fn test_nemotron_result_strips_tags_and_reports_detected_language() {
        let tokens = [
            ("<de-DE>", 0.0),
            ("Hallo", (0.5f32).ln()),
            (" Welt", (1.0f32).ln()),
        ];

        let result = nemotron_result(tokens, defaults::AUTO_LANGUAGE);

        assert_eq!(result.text, "Hallo Welt");
        assert_eq!(result.language, "de");
        assert!(
            (result.confidence - 0.75).abs() < 1e-6,
            "{}",
            result.confidence
        );
        assert_eq!(
            result.token_probabilities,
            vec![
                TokenProbability {
                    token: "Hallo".to_string(),
                    probability: 0.5,
                },
                TokenProbability {
                    token: " Welt".to_string(),
                    probability: 1.0,
                },
            ]
        );
    }

    #[test]
    fn test_nemotron_result_keeps_first_tag_for_mixed_language() {
        let tokens = [
            ("<de-DE>", 0.0),
            ("Ich", 0.0),
            ("<en-US>", 0.0),
            (" deploy", 0.0),
        ];

        let result = nemotron_result(tokens, defaults::AUTO_LANGUAGE);

        assert_eq!(result.text, "Ich deploy");
        assert_eq!(result.language, "de");
    }

    #[test]
    fn test_nemotron_result_without_tag_reports_configured_language() {
        let result = nemotron_result([(" Guten", 0.0), (" Tag", 0.0)], "de");

        assert_eq!(result.text, "Guten Tag");
        assert_eq!(result.language, "de");
        assert_eq!(result.confidence, 1.0);
    }

    #[test]
    fn test_nemotron_result_without_tag_in_auto_mode_reports_unknown_language() {
        let result = nemotron_result([("Hi", 0.0)], defaults::AUTO_LANGUAGE);
        assert_eq!(result.language, "");
    }

    #[test]
    fn test_nemotron_result_without_tokens_is_empty_with_zero_confidence() {
        let result = nemotron_result([], defaults::AUTO_LANGUAGE);

        assert_eq!(result.text, "");
        assert_eq!(result.confidence, 0.0);
        assert_eq!(result.token_probabilities, Vec::new());
    }

    #[test]
    fn test_gpu_provider_keeps_quantized_models_on_cpu_without_probing() {
        let provider = gpu_provider(true, || -> Option<&str> {
            panic!("int8 models must not probe CUDA")
        });
        assert_eq!(provider, None);
    }

    #[test]
    fn test_gpu_provider_uses_cuda_for_full_precision_models() {
        assert_eq!(gpu_provider(false, || Some("cuda")), Some("cuda"));
    }

    #[test]
    fn test_gpu_provider_falls_back_to_cpu_when_cuda_is_unusable() {
        assert_eq!(gpu_provider(false, || None::<&str>), None);
    }

    fn load_failure(message: &str) -> VoicshError {
        VoicshError::TranscriptionInferenceFailed {
            message: message.to_string(),
        }
    }

    #[test]
    fn test_load_preferring_gpu_without_provider_loads_on_cpu() {
        let (loaded, placement) = load_preferring_gpu(None::<&str>, |provider| {
            Ok(format!("loaded with {provider:?}"))
        })
        .unwrap();

        assert_eq!(loaded, "loaded with None");
        assert_eq!(placement, Placement::Cpu);
    }

    #[test]
    fn test_load_preferring_gpu_uses_gpu_when_it_loads() {
        let (loaded, placement) = load_preferring_gpu(Some("cuda"), |provider| {
            Ok(format!("loaded with {provider:?}"))
        })
        .unwrap();

        assert_eq!(loaded, "loaded with Some(\"cuda\")");
        assert_eq!(placement, Placement::Gpu);
    }

    #[test]
    fn test_load_preferring_gpu_falls_back_to_cpu_and_keeps_gpu_cause() {
        let (loaded, placement) = load_preferring_gpu(Some("cuda"), |provider| match provider {
            Some(_) => Err(load_failure("dlopen failed for libcudnn.so")),
            None => Ok("cpu engine"),
        })
        .unwrap();

        assert_eq!(loaded, "cpu engine");
        assert_eq!(
            placement,
            Placement::CpuAfterGpuFailure(
                "Transcription inference failed: dlopen failed for libcudnn.so".to_string()
            )
        );
    }

    #[test]
    fn test_load_preferring_gpu_returns_cpu_error_when_both_fail() {
        let result = load_preferring_gpu(Some("cuda"), |provider| -> Result<()> {
            match provider {
                Some(_) => Err(load_failure("gpu failure")),
                None => Err(load_failure("encoder-model.onnx is corrupt")),
            }
        });

        match result {
            Err(VoicshError::TranscriptionInferenceFailed { message }) => {
                assert_eq!(message, "encoder-model.onnx is corrupt");
            }
            other => panic!("expected the CPU load error, got {other:?}"),
        }
    }

    #[test]
    fn test_cuda_report_names_gpu_on_success() {
        assert_eq!(
            cuda_report(&Ok(())),
            "voicsh: Parakeet runs on the GPU (ONNX Runtime CUDA provider)"
        );
    }

    #[test]
    fn test_cuda_report_names_cause_and_next_step_on_failure() {
        let report = cuda_report(&Err("libcudnn.so.9: cannot open shared object".to_string()));

        assert_eq!(
            report,
            "voicsh: Parakeet runs on the CPU: the ONNX Runtime CUDA provider is unavailable: \
             libcudnn.so.9: cannot open shared object\n\
             To use the GPU, install cuDNN 9 for CUDA 13 (libcudnn.so.9 on the loader path) and put \
             libonnxruntime_providers_shared.so and libonnxruntime_providers_cuda.so next to the voicsh binary \
             (see DEVELOPMENT.md, \"GPU Backend Dependencies\")."
        );
    }

    #[test]
    fn test_parakeet_transcriber_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ParakeetTranscriber>();
    }
}

/// Real-model tests. Ignored by default: they need the model installed
/// (`voicsh models install parakeet-tdt-0.6b-v3`) and take seconds each.
/// Run with: `cargo test --lib stt::parakeet -- --ignored`
#[cfg(all(test, feature = "model-download"))]
mod real_model_tests {
    use super::*;
    use crate::audio::vad::MockClock;

    fn installed_model_dir(name: &str) -> PathBuf {
        let dir = crate::models::download::model_path(name);
        assert!(
            dir.is_dir(),
            "model '{name}' not installed at {}; run: voicsh models install {name}",
            dir.display()
        );
        dir
    }

    fn quick_brown_fox() -> Vec<i16> {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quick_brown_fox.wav");
        let data = std::fs::read(&path).unwrap();
        crate::audio::wav::WavAudioSource::from_reader(Box::new(std::io::Cursor::new(data)))
            .unwrap()
            .into_samples()
    }

    fn assert_quick_brown_fox(text: &str) {
        let text = text.to_lowercase();
        for word in ["quick", "brown", "fox", "lazy", "dog"] {
            assert!(text.contains(word), "expected '{word}' in '{text}'");
        }
    }

    /// Transcribes the English fixture with the installed Parakeet TDT model.
    #[test]
    #[ignore = "needs installed parakeet-tdt-0.6b-v3 model"]
    fn test_tdt_transcribes_known_speech() {
        let dir = installed_model_dir("parakeet-tdt-0.6b-v3");
        let transcriber = ParakeetTranscriber::new(config(ParakeetArchitecture::Tdt, dir)).unwrap();

        let result = transcriber.transcribe(&quick_brown_fox()).unwrap();

        assert_quick_brown_fox(&result.text);
        assert_eq!(transcriber.model_name(), "parakeet-tdt-0.6b-v3");
    }

    /// Unloads after the idle threshold and reloads lazily on the next chunk.
    #[test]
    #[ignore = "needs installed parakeet-tdt-0.6b-v3 model"]
    fn test_tdt_unloads_when_idle_and_reloads_on_transcribe() {
        let clock = Arc::new(MockClock::new());
        let dir = installed_model_dir("parakeet-tdt-0.6b-v3");
        let transcriber = ParakeetTranscriber::new_with_clock(
            config(ParakeetArchitecture::Tdt, dir),
            clock.clone(),
        )
        .unwrap();

        clock.advance(Duration::from_secs(6));
        assert_eq!(transcriber.try_unload_if_idle(), true);
        assert_eq!(transcriber.is_loaded(), false);

        let result = transcriber.transcribe(&quick_brown_fox()).unwrap();

        assert_quick_brown_fox(&result.text);
        assert_eq!(transcriber.is_loaded(), true);
    }
}
