//! Whisper model lookup for real-model tests.
//!
//! Shared by the unit tests in this crate and by `tests/backend_transcription.rs`
//! (included there via `#[path]`), so it uses `std` only.

use std::path::PathBuf;

/// Models the real-model tests may load, fastest first.
///
/// Larger models are never picked: on CPU one of their inferences takes tens of
/// seconds, which turns a seconds-long test run into minutes. With none of these
/// installed, real-model tests skip with a banner instead.
pub const FAST_WHISPER_MODELS: &[&str] = &["tiny.en", "tiny", "base.en", "base"];

/// Path to the fastest installed model from [`FAST_WHISPER_MODELS`].
///
/// Looks in `~/.cache/voicsh/models/` (where `voicsh models install` puts it)
/// and the local `models/` directory. Prints a banner and returns `None` if
/// none is installed.
pub fn fast_whisper_model() -> Option<PathBuf> {
    let mut dirs = vec![PathBuf::from("models")];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.insert(0, PathBuf::from(home).join(".cache/voicsh/models"));
    }

    let found = FAST_WHISPER_MODELS.iter().find_map(|name| {
        dirs.iter()
            .map(|dir| dir.join(format!("ggml-{name}.bin")))
            .find(|path| path.is_file())
    });
    if found.is_none() {
        eprintln!();
        eprintln!("  ╔══════════════════════════════════════════════════════════════╗");
        eprintln!("  ║  WARNING: NO FAST WHISPER MODEL FOUND — SKIPPING TEST       ║");
        eprintln!("  ║                                                              ║");
        eprintln!("  ║  Real-model tests use tiny/base only (larger ones are too    ║");
        eprintln!("  ║  slow on CPU). Install the 75 MB tiny.en model to run them:  ║");
        eprintln!("  ║                                                              ║");
        eprintln!("  ║    cargo run -- models install tiny.en                       ║");
        eprintln!("  ║                                                              ║");
        eprintln!("  ╚══════════════════════════════════════════════════════════════╝");
        eprintln!();
    }
    found
}

/// Whisper language setting for a model: `"en"` for English-only (`*.en`)
/// models, `"auto"` (`defaults::AUTO_LANGUAGE`) for multilingual ones.
pub fn language_for_model(path: &std::path::Path) -> &'static str {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if stem.ends_with(".en") { "en" } else { "auto" }
}
