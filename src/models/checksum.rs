//! Integrity checks for downloaded files: digest encoding, SHA-256 of a file,
//! and comparison against a pinned digest that removes the file on mismatch.

use crate::error::{Result, VoicshError};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::Path;

/// Lowercase hex encoding of a digest.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of the file at `path`, read in chunks.
fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

/// Remove a corrupt file. For a hub cache pointer, the blob it links to goes
/// too, so the next download fetches fresh bytes instead of relinking them.
fn remove_corrupt_file(path: &Path) {
    let is_symlink = fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink());
    if is_symlink {
        match fs::canonicalize(path) {
            Ok(blob) => {
                if let Err(e) = fs::remove_file(&blob) {
                    eprintln!("voicsh: failed to remove corrupt {}: {e}", blob.display());
                }
            }
            Err(e) => eprintln!("voicsh: failed to resolve {}: {e}", path.display()),
        }
    }
    if let Err(e) = fs::remove_file(path) {
        eprintln!("voicsh: failed to remove corrupt {}: {e}", path.display());
    }
}

/// Compare the `actual` digest of `path` with the `expected` hex digest
/// (skipped when empty, case-insensitive); on mismatch remove the file and
/// report it.
pub(crate) fn check_digest(path: &Path, expected: &str, actual: String) -> Result<()> {
    if expected.is_empty() || actual.eq_ignore_ascii_case(expected) {
        return Ok(());
    }
    remove_corrupt_file(path);
    Err(VoicshError::ChecksumMismatch {
        file: path.display().to_string(),
        expected: expected.to_string(),
        actual,
    })
}

/// Verify the file at `path` against `expected_sha256` (skipped when empty).
///
/// On mismatch the file — and the blob behind a hub cache pointer — is removed.
pub(crate) fn verify_file_sha256(path: &Path, expected_sha256: &str) -> Result<()> {
    if expected_sha256.is_empty() {
        return Ok(());
    }
    let actual = file_sha256(path).map_err(|e| {
        VoicshError::Other(format!(
            "Failed to read {} for its checksum: {e}",
            path.display()
        ))
    })?;
    check_digest(path, expected_sha256, actual)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;
    use sha1::Sha1;

    pub(crate) const SHA256_ABC: &str =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    pub(crate) const SHA256_HELLO: &str =
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    #[test]
    fn test_sha1_digest_matches_known_test_vector() {
        let mut hasher = Sha1::new();
        hasher.update(b"abc");
        assert_eq!(
            hex(&hasher.finalize()),
            "a9993e364706816aba3e25717850c26c9cd0d89d",
            "SHA-1(\"abc\") should match the published test vector"
        );
    }

    #[test]
    fn test_sha256_digest_matches_known_test_vector() {
        let mut hasher = Sha256::new();
        hasher.update(b"abc");
        assert_eq!(
            hex(&hasher.finalize()),
            SHA256_ABC,
            "SHA-256(\"abc\") should match the published test vector"
        );
    }

    #[test]
    fn test_sha1_digest_updates_incrementally_matches_single_update() {
        let mut incremental = Sha1::new();
        incremental.update(b"ab");
        incremental.update(b"c");
        let incremental_result = hex(&incremental.finalize());

        let mut single = Sha1::new();
        single.update(b"abc");
        let single_result = hex(&single.finalize());

        assert_eq!(
            incremental_result, single_result,
            "Chunked updates (matching the streaming download pattern) should \
             produce the same digest as a single update"
        );
        assert_eq!(
            incremental_result, "a9993e364706816aba3e25717850c26c9cd0d89d",
            "Incremental digest should still match the known test vector"
        );
    }

    #[test]
    fn test_file_sha256_matches_known_test_vector() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("abc.txt");
        fs::write(&path, b"abc").unwrap();

        assert_eq!(file_sha256(&path).unwrap(), SHA256_ABC);
    }

    #[test]
    fn test_verify_file_sha256_accepts_matching_plain_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        fs::write(&path, b"abc").unwrap();

        verify_file_sha256(&path, SHA256_ABC).unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"abc");
    }

    /// Hubs may report digests in uppercase; the hex value is what counts.
    #[test]
    fn test_verify_file_sha256_accepts_uppercase_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        fs::write(&path, b"abc").unwrap();

        verify_file_sha256(&path, &SHA256_ABC.to_uppercase()).unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"abc");
    }

    #[test]
    fn test_verify_file_sha256_skips_unpinned_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        fs::write(&path, b"anything").unwrap();

        verify_file_sha256(&path, "").unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"anything");
    }

    #[test]
    fn test_verify_file_sha256_removes_mismatching_plain_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        fs::write(&path, b"hello").unwrap();

        match verify_file_sha256(&path, SHA256_ABC).unwrap_err() {
            VoicshError::ChecksumMismatch {
                file,
                expected,
                actual,
            } => {
                assert_eq!(file, path.display().to_string());
                assert_eq!(expected, SHA256_ABC);
                assert_eq!(actual, SHA256_HELLO);
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
        assert_eq!(path.exists(), false);
    }

    #[test]
    fn test_verify_file_sha256_reports_unreadable_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.bin");

        match verify_file_sha256(&path, SHA256_ABC).unwrap_err() {
            VoicshError::Other(message) => assert!(
                message.starts_with(&format!(
                    "Failed to read {} for its checksum: ",
                    path.display()
                )),
                "{message}"
            ),
            other => panic!("expected VoicshError::Other, got {other:?}"),
        }
    }
}
