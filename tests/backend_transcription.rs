#![cfg(feature = "whisper")]

//! Real-model transcription on the CPU and on the compiled GPU backend.
//!
//! Runs when a fast model is installed (see `src/stt/test_models.rs`), skips
//! with a banner otherwise.

#[path = "../src/stt/test_models.rs"]
mod test_models;

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::OnceLock;
use test_models::{fast_whisper_model, language_for_model};
use voicsh::audio::wav::WavAudioSource;
use voicsh::stt::transcriber::{Transcriber, TranscriptionResult};
use voicsh::stt::whisper::{WhisperConfig, WhisperTranscriber};

/// One second of silence at 16 kHz.
static SILENCE: [i16; 16_000] = [0; 16_000];

fn compiled_backend() -> &'static str {
    if cfg!(feature = "cuda") {
        "CUDA"
    } else if cfg!(feature = "vulkan") {
        "Vulkan"
    } else if cfg!(feature = "hipblas") {
        "HIP/ROCm"
    } else if cfg!(feature = "openblas") {
        "OpenBLAS"
    } else {
        "CPU"
    }
}

fn label(use_gpu: bool) -> String {
    if use_gpu {
        format!("{} GPU", compiled_backend())
    } else {
        "CPU".to_string()
    }
}

fn load_fixture() -> Vec<i16> {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quick_brown_fox.wav");
    let file = File::open(fixture_path).expect("Failed to open fixture");
    let reader = BufReader::new(file);
    let wav_source =
        WavAudioSource::from_reader(Box::new(reader)).expect("Failed to parse WAV fixture");
    wav_source.into_samples()
}

/// The transcriber for `use_gpu`, loaded once per test process and shared by
/// the speech and silence tests. `None` when no fast model is installed or the
/// backend is unavailable.
fn transcriber(use_gpu: bool) -> Option<&'static WhisperTranscriber> {
    static CPU: OnceLock<Option<WhisperTranscriber>> = OnceLock::new();
    static GPU: OnceLock<Option<WhisperTranscriber>> = OnceLock::new();
    let cell = if use_gpu { &GPU } else { &CPU };
    cell.get_or_init(|| {
        let model_path = fast_whisper_model()?;
        let config = WhisperConfig {
            language: language_for_model(&model_path).to_string(),
            model_path: model_path.clone(),
            threads: Some(4),
            use_gpu,
            idle_unload_after: None,
        };
        match WhisperTranscriber::new(config) {
            Ok(t) => {
                eprintln!("[{}] Model: {}", label(use_gpu), t.model_name());
                Some(t)
            }
            // Only a GPU backend may be legitimately missing on this machine.
            Err(e) if use_gpu => {
                eprintln!("[{}] Backend unavailable: {e} — skipping", label(use_gpu));
                None
            }
            Err(e) => panic!("[CPU] Failed to load {model_path:?}: {e}"),
        }
    })
    .as_ref()
}

fn transcribe(use_gpu: bool, audio: &[i16]) -> Option<TranscriptionResult> {
    let result = transcriber(use_gpu)?
        .transcribe(audio)
        .unwrap_or_else(|e| panic!("[{}] transcription failed: {e}", label(use_gpu)));
    eprintln!(
        "[{}] Transcription: \"{}\" (confidence {:.2})",
        label(use_gpu),
        result.text,
        result.confidence
    );
    Some(result)
}

fn assert_known_speech(use_gpu: bool) {
    let Some(result) = transcribe(use_gpu, &load_fixture()) else {
        return;
    };
    let text_lower = result.text.to_lowercase();
    for word in ["quick", "brown", "fox", "lazy", "dog"] {
        assert!(
            text_lower.contains(word),
            "Expected '{word}' in transcription, got: {}",
            result.text
        );
    }
    assert!(
        result.confidence > 0.5,
        "Expected confidence > 0.5, got: {}",
        result.confidence
    );
}

fn assert_silence(use_gpu: bool) {
    let Some(result) = transcribe(use_gpu, &SILENCE) else {
        return;
    };
    // Silence should produce empty or very short output
    assert!(
        result.text.len() < 50,
        "Expected short/empty text for silence, got {} chars: {}",
        result.text.len(),
        result.text
    );
}

#[test]
fn test_cpu_transcribes_known_speech() {
    assert_known_speech(false);
}

#[test]
fn test_gpu_transcribes_known_speech() {
    assert_known_speech(true);
}

#[test]
fn test_cpu_transcribes_silence() {
    assert_silence(false);
}

#[test]
fn test_gpu_transcribes_silence() {
    assert_silence(true);
}
