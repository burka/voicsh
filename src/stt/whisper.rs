//! Whisper-based speech-to-text transcription.
//!
//! This module provides a Whisper implementation of the Transcriber trait using whisper-rs.
//!
//! # Feature Gate
//!
//! This module requires the `whisper` feature to be enabled and cmake to be installed.
//! To build with Whisper support:
//!
//! ```bash
//! cargo build --features whisper
//! ```

use crate::defaults;
use crate::error::{Result, VoicshError};
use crate::stt::transcriber::{TokenProbability, Transcriber, TranscriptionResult, pcm_to_f32};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(feature = "whisper")]
use crate::audio::vad::{Clock, SystemClock};
#[cfg(feature = "whisper")]
use crate::stt::idle_tracker::IdleTracker;
#[cfg(feature = "whisper")]
use std::sync::{Arc, Mutex, Once};
#[cfg(feature = "whisper")]
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, install_logging_hooks,
};

#[cfg(feature = "whisper")]
static LOGGING_HOOKS_INSTALLED: Once = Once::new();

/// Configuration for Whisper transcriber.
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    /// Path to the Whisper model file
    pub model_path: PathBuf,
    /// Language code (e.g., "en", "es", "fr")
    pub language: String,
    /// Number of threads for inference (None = auto: `compute_default_threads`)
    pub threads: Option<usize>,
    /// Whether to use GPU acceleration (default: true)
    pub use_gpu: bool,
    /// How long the model can sit idle in VRAM before unloading. `None` = never unload.
    pub idle_unload_after: Option<Duration>,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/ggml-base.bin"),
            language: defaults::DEFAULT_LANGUAGE.to_string(),
            threads: None,
            use_gpu: true,
            idle_unload_after: Some(Duration::from_secs(300)),
        }
    }
}

/// Whisper-based transcriber implementation.
///
/// Uses whisper-rs for real-time speech-to-text transcription.
/// The WhisperContext is wrapped in a Mutex to ensure thread safety.
///
/// # Feature Gate
///
/// This type is only available when the `whisper` feature is enabled.
#[cfg(feature = "whisper")]
pub struct WhisperTranscriber {
    context: Mutex<Option<WhisperContext>>,
    config: WhisperConfig,
    model_name: String,
    idle: IdleTracker,
}

#[cfg(feature = "whisper")]
impl std::fmt::Debug for WhisperTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperTranscriber")
            .field("config", &self.config)
            .field("model_name", &self.model_name)
            .field("context", &"<WhisperContext>")
            .finish()
    }
}

/// Whisper-based transcriber placeholder (without whisper feature).
///
/// This is a stub implementation that returns errors when used.
/// Enable the `whisper` feature to use real transcription.
#[cfg(not(feature = "whisper"))]
#[derive(Debug)]
pub struct WhisperTranscriber {
    config: WhisperConfig,
    model_name: String,
}

#[cfg(feature = "whisper")]
impl WhisperTranscriber {
    /// Check if a model path points to an English-only model.
    fn is_english_only_model(path: &Path) -> bool {
        path.file_stem()
            .and_then(|s: &std::ffi::OsStr| s.to_str())
            .map(|stem: &str| stem.ends_with(".en"))
            .unwrap_or(false)
    }

    /// Load (or reload) a `WhisperContext` from the given config.
    ///
    /// Contains the raw model-loading logic so that both `new()` and future
    /// lazy-reload paths share a single implementation.
    fn load_context(config: &WhisperConfig) -> Result<WhisperContext> {
        let mut context_params = WhisperContextParameters::default();
        // Enable flash attention: uses fused attention kernels that avoid the standalone
        // softmax CUDA kernel, which crashes on Blackwell GPUs (sm_120) with ggml <= 1.7.6
        context_params.flash_attn(true);
        context_params.use_gpu(config.use_gpu);
        WhisperContext::new_with_params(
            config.model_path.to_str().ok_or_else(|| {
                VoicshError::TranscriptionInferenceFailed {
                    message: "Invalid UTF-8 in model path".to_string(),
                }
            })?,
            context_params,
        )
        .map_err(|e| VoicshError::TranscriptionInferenceFailed {
            message: format!("Failed to load Whisper model: {}", e),
        })
    }

    /// Create a new Whisper transcriber using the system clock.
    ///
    /// # Errors
    /// Returns `VoicshError::TranscriptionModelNotFound` if the model file doesn't exist.
    /// Returns `VoicshError::TranscriptionInferenceFailed` if model loading fails.
    pub fn new(config: WhisperConfig) -> Result<Self> {
        Self::new_with_clock(config, Arc::new(SystemClock))
    }

    /// Create a new Whisper transcriber with an injected clock.
    ///
    /// Identical to [`new`] but uses the supplied `clock` for idle tracking instead
    /// of the real system clock. Intended for use in tests.
    ///
    /// # Errors
    /// Returns `VoicshError::TranscriptionModelNotFound` if the model file doesn't exist.
    /// Returns `VoicshError::TranscriptionInferenceFailed` if model loading fails.
    pub(crate) fn new_with_clock(config: WhisperConfig, clock: Arc<dyn Clock>) -> Result<Self> {
        // Install logging hooks to suppress whisper.cpp output (only once)
        LOGGING_HOOKS_INSTALLED.call_once(|| {
            install_logging_hooks();
        });

        // Validate that the model file exists
        if !config.model_path.exists() {
            return Err(VoicshError::TranscriptionModelNotFound {
                path: config.model_path.to_string_lossy().to_string(),
            });
        }

        // Warn about English-only model with auto-detect (won't detect other languages)
        if Self::is_english_only_model(&config.model_path)
            && config.language == defaults::AUTO_LANGUAGE
        {
            eprintln!(
                "voicsh: WARNING - Using English-only model '{}' with auto language detection.",
                config
                    .model_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            );
            eprintln!(
                "voicsh: English-only models cannot detect non-English languages like Japanese, German, etc."
            );
            eprintln!("voicsh: Install a multilingual model for auto-detection:");
            eprintln!("voicsh:   cargo run -- models install base");
        }

        // Extract model name from the file path
        let model_name = config
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let context = Self::load_context(&config)?;
        let idle = IdleTracker::new(config.idle_unload_after, clock);

        Ok(Self {
            context: Mutex::new(Some(context)),
            config,
            model_name,
            idle,
        })
    }

    /// Returns `true` if the Whisper model is currently loaded in memory.
    #[cfg(test)]
    #[allow(clippy::unwrap_used)] // Mutex poisoning means the owning thread already panicked; propagate.
    pub(crate) fn is_loaded(&self) -> bool {
        self.context.lock().unwrap().is_some()
    }

    /// Get the configuration
    pub fn config(&self) -> &WhisperConfig {
        &self.config
    }
}

#[cfg(not(feature = "whisper"))]
impl WhisperTranscriber {
    /// Create a new Whisper transcriber (stub implementation).
    ///
    /// This returns an error indicating that the whisper feature is not enabled.
    pub fn new(config: WhisperConfig) -> Result<Self> {
        if !config.model_path.exists() {
            return Err(VoicshError::TranscriptionModelNotFound {
                path: config.model_path.to_string_lossy().to_string(),
            });
        }

        let model_name = config
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        Ok(Self { config, model_name })
    }

    /// Get the configuration
    pub fn config(&self) -> &WhisperConfig {
        &self.config
    }
}

#[cfg(feature = "whisper")]
impl Transcriber for WhisperTranscriber {
    fn transcribe(&self, audio: &[i16]) -> Result<TranscriptionResult> {
        // Convert audio format from i16 to f32
        let audio_f32 = pcm_to_f32(audio);

        // Lock the context for thread-safe access
        let mut guard =
            self.context
                .lock()
                .map_err(|e| VoicshError::TranscriptionInferenceFailed {
                    message: format!("Failed to acquire context lock: {}", e),
                })?;

        // Lazy reload: if the model was unloaded by try_unload_if_idle, reload it now.
        if guard.is_none() {
            eprintln!("voicsh: reloading whisper model '{}'", self.model_name);
            *guard = Some(Self::load_context(&self.config)?);
        }

        // guard is Some at this point: either it was already Some, or we just inserted it above.
        let context = guard
            .as_ref()
            .unwrap_or_else(|| unreachable!("just inserted"));

        // Create a new state for this transcription
        let mut state =
            context
                .create_state()
                .map_err(|e| VoicshError::TranscriptionInferenceFailed {
                    message: format!("Failed to create Whisper state: {}", e),
                })?;

        // Configure transcription parameters
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        // Set language
        if self.config.language == crate::defaults::AUTO_LANGUAGE {
            params.set_language(None);
        } else {
            params.set_language(Some(&self.config.language));
        }

        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        params.set_n_threads(resolve_threads(self.config.threads, available) as i32);

        // Disable printing to stdout/stderr
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        // Run inference
        state
            .full(params, &audio_f32)
            .map_err(|e| VoicshError::TranscriptionInferenceFailed {
                message: format!("Whisper inference failed: {}", e),
            })?;

        // Extract detected language
        let lang_id = state.full_lang_id_from_state();
        let language = whisper_rs::get_lang_str(lang_id).unwrap_or("").to_string();

        // Extract transcribed text and compute confidence from average token probabilities.
        // We use per-token probabilities (WhisperToken::token_probability) rather than
        // no_speech_probability, because no_speech_prob only measures "is there speech at all?"
        // and is always ~0 for actual speech, making 1-no_speech_prob always ~1.0 (useless).
        let mut transcription = String::new();
        let mut prob_sum = 0.0_f64;
        let mut token_count = 0u32;
        let mut token_probs: Vec<TokenProbability> = Vec::new();

        for segment in state.as_iter() {
            if let Ok(text) = segment.to_str_lossy() {
                transcription.push_str(&text);
            }
            for i in 0..segment.n_tokens() {
                if let Some(token) = segment.get_token(i) {
                    let prob = token.token_probability();
                    prob_sum += prob as f64;
                    token_count += 1;

                    // Build per-token probability data
                    let token_text = match token.to_str_lossy() {
                        Ok(t) => t.into_owned(),
                        Err(_) => continue,
                    };
                    // Skip special tokens
                    if token_text.is_empty()
                        || token_text.starts_with("<|")
                        || token_text.starts_with("[_")
                    {
                        continue;
                    }
                    token_probs.push(TokenProbability {
                        token: token_text,
                        probability: prob,
                    });
                }
            }
        }

        let confidence = if token_count > 0 {
            (prob_sum / token_count as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        let token_probabilities = token_probs;

        let result = TranscriptionResult {
            text: transcription.trim().to_string(),
            language,
            confidence,
            token_probabilities,
        };

        // Release the context lock before updating idle state.
        drop(guard);
        self.idle.mark_used();

        Ok(result)
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_ready(&self) -> bool {
        // The transcriber is ready if we successfully created it
        true
    }

    fn try_unload_if_idle(&self) -> bool {
        let unloaded = self.idle.unload_if_idle(&self.context);
        if unloaded {
            eprintln!(
                "voicsh: unloaded whisper model '{}' after {:?} idle",
                self.model_name,
                self.idle.threshold().unwrap_or_default()
            );
        }
        unloaded
    }
}

#[cfg(not(feature = "whisper"))]
impl Transcriber for WhisperTranscriber {
    fn transcribe(&self, _audio: &[i16]) -> Result<TranscriptionResult> {
        Err(VoicshError::TranscriptionInferenceFailed {
            message: concat!(
                "Whisper feature not enabled. This binary was built without speech recognition.\n",
                "To fix: cargo build --release (whisper is enabled by default)\n",
                "If build fails with cmake errors, install: sudo apt install cmake"
            )
            .to_string(),
        })
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_ready(&self) -> bool {
        false
    }
}

/// Compute default thread count for whisper inference.
///
/// Uses most available threads while leaving headroom for the OS:
/// `min(cpu_threads, max(4, floor((cpu_threads - 1) * 0.9)))`
///
/// This is the default for Whisper when `WhisperConfig::threads` is `None`, and avoids whisper.cpp's conservative default of `min(4, n_processors)`.
pub fn compute_default_threads(cpu_threads: usize) -> usize {
    let headroom = ((cpu_threads.saturating_sub(1) as f64) * 0.9).floor() as usize;
    cpu_threads.min(headroom.max(4))
}

/// Resolve the inference thread count: an explicit setting wins, otherwise
/// [`compute_default_threads`] over the available parallelism.
pub fn resolve_threads(configured: Option<usize>, available: usize) -> usize {
    configured.unwrap_or_else(|| compute_default_threads(available))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_default_threads_single_core() {
        // min(1, max(4, 0*0.9)) = min(1, 4) = 1
        assert_eq!(compute_default_threads(1), 1);
    }

    #[test]
    fn compute_default_threads_two_cores() {
        // min(2, max(4, 1*0.9)) = min(2, 4) = 2
        assert_eq!(compute_default_threads(2), 2);
    }

    #[test]
    fn compute_default_threads_four_cores() {
        // min(4, max(4, 3*0.9=2)) = min(4, 4) = 4
        assert_eq!(compute_default_threads(4), 4);
    }

    #[test]
    fn compute_default_threads_eight_cores() {
        // min(8, max(4, 7*0.9=6)) = min(8, 6) = 6
        assert_eq!(compute_default_threads(8), 6);
    }

    #[test]
    fn compute_default_threads_twenty_cores() {
        // min(20, max(4, 19*0.9=17)) = min(20, 17) = 17
        assert_eq!(compute_default_threads(20), 17);
    }

    #[test]
    fn compute_default_threads_zero() {
        // Edge case: 0 threads (shouldn't happen, but be safe)
        // min(0, max(4, 0*0.9=0)) = min(0, 4) = 0
        assert_eq!(compute_default_threads(0), 0);
    }

    #[test]
    fn resolve_threads_explicit_wins() {
        assert_eq!(resolve_threads(Some(3), 32), 3);
    }

    #[test]
    fn resolve_threads_auto_many_cores() {
        assert_eq!(resolve_threads(None, 32), 27);
    }

    #[test]
    fn resolve_threads_auto_two_cores() {
        assert_eq!(resolve_threads(None, 2), 2);
    }
    use crate::stt::test_models::{fast_whisper_model, language_for_model};
    use std::sync::OnceLock;
    use tempfile::NamedTempFile;

    #[test]
    fn test_whisper_config_default() {
        let config = WhisperConfig::default();
        assert_eq!(config.model_path, PathBuf::from("models/ggml-base.bin"));
        assert_eq!(config.language, crate::defaults::AUTO_LANGUAGE);
        assert_eq!(config.threads, None);
        assert_eq!(config.use_gpu, true);
        assert_eq!(config.idle_unload_after, Some(Duration::from_secs(300)));
    }

    #[test]
    fn test_whisper_config_custom() {
        let config = WhisperConfig {
            model_path: PathBuf::from("/custom/model.bin"),
            language: "es".to_string(),
            threads: Some(4),
            use_gpu: true,
            idle_unload_after: Some(Duration::from_secs(300)),
        };
        assert_eq!(config.model_path, PathBuf::from("/custom/model.bin"));
        assert_eq!(config.language, "es");
        assert_eq!(config.threads, Some(4));
        assert_eq!(config.use_gpu, true);
    }

    #[test]
    fn test_whisper_transcriber_new_fails_for_missing_model() {
        let config = WhisperConfig {
            model_path: PathBuf::from("/nonexistent/model.bin"),
            language: "en".to_string(),
            threads: None,
            use_gpu: true,
            idle_unload_after: Some(Duration::from_secs(300)),
        };

        let result = WhisperTranscriber::new(config);
        assert!(result.is_err());

        match result {
            Err(VoicshError::TranscriptionModelNotFound { path }) => {
                assert_eq!(path, "/nonexistent/model.bin");
            }
            _ => panic!("Expected TranscriptionModelNotFound error"),
        }
    }

    #[test]
    fn test_whisper_transcriber_model_name_extraction() {
        let temp_file = NamedTempFile::new().unwrap();
        let temp_path = temp_file.path();

        // Create a path with a meaningful model name
        let model_dir = temp_path.parent().unwrap();
        let model_path = model_dir.join("ggml-base.bin");
        std::fs::write(&model_path, b"fake model data").unwrap();

        let config = WhisperConfig {
            model_path: model_path.clone(),
            language: "en".to_string(),
            threads: None,
            use_gpu: true,
            idle_unload_after: Some(Duration::from_secs(300)),
        };

        let result = WhisperTranscriber::new(config);

        // With whisper feature: fails because it's not a valid model file
        // Without whisper feature: succeeds (stub only checks file exists)
        #[cfg(feature = "whisper")]
        assert!(result.is_err(), "Should fail with invalid model file");

        #[cfg(not(feature = "whisper"))]
        {
            assert!(result.is_ok(), "Stub should succeed if file exists");
            let transcriber = result.unwrap();
            assert_eq!(transcriber.model_name(), "ggml-base");
        }

        // Cleanup
        std::fs::remove_file(&model_path).unwrap();
    }

    #[test]
    fn test_whisper_config_clone() {
        let config = WhisperConfig::default();
        let cloned = config.clone();
        assert_eq!(config.model_path, cloned.model_path);
        assert_eq!(config.language, cloned.language);
        assert_eq!(config.threads, cloned.threads);
    }

    #[test]
    fn test_whisper_config_debug() {
        let config = WhisperConfig::default();
        let debug_str = format!("{:?}", config);
        assert!(debug_str.contains("WhisperConfig"));
        assert!(debug_str.contains("model_path"));
        assert!(debug_str.contains("language"));
    }

    #[test]
    fn test_whisper_config_default_idle_unload_after() {
        let config = WhisperConfig::default();
        assert_eq!(config.idle_unload_after, Some(Duration::from_secs(300)));
    }

    #[test]
    fn test_whisper_config_custom_idle_unload_after_none() {
        let config = WhisperConfig {
            model_path: PathBuf::from("models/ggml-base.bin"),
            language: "en".to_string(),
            threads: None,
            use_gpu: true,
            idle_unload_after: None,
        };
        let cloned = config.clone();
        assert_eq!(config.idle_unload_after, None);
        assert_eq!(cloned.idle_unload_after, None);
    }

    // Real-model tests — run when a fast model (see `test_models`) is
    // installed, print a visible warning and skip when not.
    //
    // Inference dominates their cost (model load is ~0.1 s), so tests that do
    // not change the model's load state share one transcriber and one result
    // per input, computed once per test process.

    /// One second of silence at 16 kHz.
    static SILENCE: [i16; 16_000] = [0; 16_000];

    /// Words of the `quick_brown_fox.wav` fixture:
    /// "The quick brown fox jumps over the lazy dog."
    const FIXTURE_WORDS: &[&str] = &["quick", "brown", "fox", "lazy", "dog"];

    fn test_config(model_path: PathBuf, idle_unload_after: Option<Duration>) -> WhisperConfig {
        let language = language_for_model(&model_path).to_string();
        WhisperConfig {
            model_path,
            language,
            threads: Some(4),
            use_gpu: true,
            idle_unload_after,
        }
    }

    fn fixture_samples() -> Vec<i16> {
        let wav_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quick_brown_fox.wav");
        let wav_data = std::fs::read(&wav_path)
            .unwrap_or_else(|e| panic!("WAV fixture not readable at {wav_path:?}: {e}"));
        crate::audio::wav::WavAudioSource::from_reader(Box::new(std::io::Cursor::new(wav_data)))
            .unwrap()
            .into_samples()
    }

    /// Assert `result` is the fixture sentence, transcribed with confidence.
    fn assert_fixture_transcription(result: &TranscriptionResult) {
        let text = result.text.to_lowercase();
        for word in FIXTURE_WORDS {
            assert!(
                text.contains(word),
                "Expected '{}' in transcription: '{}'",
                word,
                text
            );
        }
        assert!(
            result.confidence > 0.5,
            "Confidence too low: {}",
            result.confidence
        );
    }

    /// Transcriber shared by tests that never unload it (no idle unload).
    fn shared_transcriber() -> Option<&'static WhisperTranscriber> {
        static SHARED: OnceLock<Option<WhisperTranscriber>> = OnceLock::new();
        SHARED
            .get_or_init(|| {
                let model_path = fast_whisper_model()?;
                Some(WhisperTranscriber::new(test_config(model_path, None)).unwrap())
            })
            .as_ref()
    }

    /// [`SILENCE`] transcribed once by [`shared_transcriber`].
    fn shared_silence_result() -> Option<&'static TranscriptionResult> {
        static RESULT: OnceLock<Option<TranscriptionResult>> = OnceLock::new();
        RESULT
            .get_or_init(|| Some(shared_transcriber()?.transcribe(&SILENCE).unwrap()))
            .as_ref()
    }

    /// The speech fixture transcribed once by [`shared_transcriber`].
    fn shared_speech_result() -> Option<&'static TranscriptionResult> {
        static RESULT: OnceLock<Option<TranscriptionResult>> = OnceLock::new();
        RESULT
            .get_or_init(|| {
                Some(
                    shared_transcriber()?
                        .transcribe(&fixture_samples())
                        .unwrap(),
                )
            })
            .as_ref()
    }

    #[test]
    fn test_whisper_transcriber_with_real_model() {
        let Some(transcriber) = shared_transcriber() else {
            return;
        };
        let model_path = fast_whisper_model().unwrap();
        assert!(transcriber.is_ready());
        assert_eq!(
            Some(transcriber.model_name()),
            model_path.file_stem().and_then(|s| s.to_str())
        );
    }

    #[test]
    fn test_whisper_transcribe_silence() {
        let Some(output) = shared_silence_result() else {
            return;
        };
        println!(
            "Transcription result: '{}' (lang={}, conf={})",
            output.text, output.language, output.confidence
        );
        // Silence must not produce a sentence; at most a short hallucination.
        assert!(
            output.text.len() < 50,
            "Expected short/empty text for silence, got {} chars: '{}'",
            output.text.len(),
            output.text
        );
    }

    #[test]
    fn test_transcribe_known_speech() {
        let Some(result) = shared_speech_result() else {
            return;
        };
        println!(
            "Transcription: '{}' (lang={}, conf={:.2})",
            result.text, result.language, result.confidence
        );
        assert_fixture_transcription(result);
    }

    #[test]
    fn test_whisper_transcriber_send_sync() {
        // Test that WhisperTranscriber implements Send + Sync
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<WhisperTranscriber>();
        assert_sync::<WhisperTranscriber>();
    }

    #[test]
    fn test_whisper_transcriber_implements_transcriber_trait() {
        // Test that we can use the trait object without a real model
        // This test just verifies the trait is implemented correctly
        // Actual usage requires a real model file

        // Verify trait bounds compile
        fn _assert_transcriber_trait_bounds<T: Transcriber>() {}
        _assert_transcriber_trait_bounds::<WhisperTranscriber>();
    }

    /// A fresh transcriber that unloads after `idle_unload_after` on a
    /// [`MockClock`](crate::audio::vad::MockClock) the test advances.
    fn transcriber_with_mock_clock(
        idle_unload_after: Option<Duration>,
    ) -> Option<(WhisperTranscriber, Arc<crate::audio::vad::MockClock>)> {
        let model_path = fast_whisper_model()?;
        let clock = Arc::new(crate::audio::vad::MockClock::new());
        let transcriber = WhisperTranscriber::new_with_clock(
            test_config(model_path, idle_unload_after),
            clock.clone(),
        )
        .unwrap();
        Some((transcriber, clock))
    }

    #[test]
    fn whisper_transcriber_is_loaded_after_new() {
        let Some((transcriber, _clock)) = transcriber_with_mock_clock(None) else {
            return;
        };
        assert_eq!(transcriber.is_loaded(), true);
    }

    #[test]
    fn whisper_transcriber_is_loaded_after_transcribe() {
        let Some(silence) = shared_silence_result() else {
            return;
        };
        assert!(
            silence.text.len() < 50,
            "unexpected transcription of silence: '{}'",
            silence.text
        );
        assert_eq!(shared_transcriber().unwrap().is_loaded(), true);
    }

    #[test]
    fn whisper_try_unload_before_threshold_keeps_context() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(Some(Duration::from_secs(5)))
        else {
            return;
        };

        clock.advance(Duration::from_secs(4));

        assert_eq!(transcriber.try_unload_if_idle(), false);
        assert_eq!(transcriber.is_loaded(), true);
    }

    #[test]
    fn whisper_try_unload_after_threshold_drops_context() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(Some(Duration::from_secs(5)))
        else {
            return;
        };

        clock.advance(Duration::from_secs(6));

        assert_eq!(transcriber.try_unload_if_idle(), true);
        assert_eq!(transcriber.is_loaded(), false);
    }

    #[test]
    fn whisper_try_unload_is_idempotent() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(Some(Duration::from_secs(5)))
        else {
            return;
        };

        clock.advance(Duration::from_secs(6));

        // First call unloads and returns true
        assert_eq!(transcriber.try_unload_if_idle(), true);
        assert_eq!(transcriber.is_loaded(), false);

        // Second call: context is already None, returns false (idempotent)
        assert_eq!(transcriber.try_unload_if_idle(), false);
        assert_eq!(transcriber.is_loaded(), false);
    }

    #[test]
    fn whisper_try_unload_with_none_threshold_never_unloads() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(None) else {
            return;
        };

        clock.advance(Duration::from_secs(3600));

        assert_eq!(transcriber.try_unload_if_idle(), false);
        assert_eq!(transcriber.is_loaded(), true);
    }

    #[test]
    fn whisper_transcribe_after_unload_reloads_lazily() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(Some(Duration::from_secs(5)))
        else {
            return;
        };

        // Advance past the idle threshold and unload
        clock.advance(Duration::from_secs(6));
        assert_eq!(transcriber.try_unload_if_idle(), true);
        assert_eq!(transcriber.is_loaded(), false);

        // transcribe() on the unloaded model must reload it
        let output = transcriber
            .transcribe(&SILENCE)
            .unwrap_or_else(|e| panic!("expected ok after lazy reload, got {e:?}"));
        assert!(
            output.text.len() < 50,
            "unexpected non-empty transcription of silence: '{}'",
            output.text
        );

        // Model must be loaded again after transcription
        assert_eq!(transcriber.is_loaded(), true);
    }

    #[test]
    fn whisper_transcribe_after_unload_known_speech() {
        let Some((transcriber, clock)) = transcriber_with_mock_clock(Some(Duration::from_secs(5)))
        else {
            return;
        };

        // Advance past the idle threshold and unload
        clock.advance(Duration::from_secs(6));
        assert_eq!(transcriber.try_unload_if_idle(), true);
        assert_eq!(transcriber.is_loaded(), false);

        // transcribe() must reload the model and produce correct output
        let output = transcriber
            .transcribe(&fixture_samples())
            .unwrap_or_else(|e| panic!("expected ok after lazy reload, got {e:?}"));
        println!(
            "Post-unload transcription: '{}' (lang={}, conf={:.2})",
            output.text, output.language, output.confidence
        );
        assert_fixture_transcription(&output);

        // Model must be loaded again after transcription
        assert_eq!(transcriber.is_loaded(), true);
    }
}
