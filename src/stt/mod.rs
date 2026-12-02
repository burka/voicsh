//! Speech-to-text transcription.

pub mod fan_out;
pub mod idle_tracker;
#[cfg(all(feature = "whisper", feature = "model-download"))]
pub mod loader;
#[cfg(feature = "parakeet")]
pub mod parakeet;
#[cfg(all(test, feature = "whisper"))]
pub(crate) mod test_models;
pub mod transcriber;
#[cfg(feature = "whisper")]
pub mod whisper;
