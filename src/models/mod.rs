//! Whisper model management.

pub mod catalog;
pub(crate) mod checksum;
pub mod correction_catalog;
pub mod download;
#[cfg(feature = "model-download")]
pub mod remote;
