//! Model download and installation management.
//!
//! Whisper models are single `ggml-{name}.bin` files in [`models_dir`].
//! Snapshot models (Parakeet TDT) live in the standard Hugging Face hub cache
//! ([`hub_cache_dir`]), so the `hf` tool and other Hugging Face clients share
//! them with voicsh. Every file is checked against the SHA-256 pinned in the
//! catalog.

use crate::error::{Result, VoicshError};
use crate::models::catalog::{HfSnapshot, ModelFile, ModelInfo, get_model, resolve_name};
use futures_util::StreamExt;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use indicatif::{ProgressBar, ProgressStyle};
use sha1::{Digest, Sha1};
use sha2::Sha256;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::UNIX_EPOCH;

/// Bytes received so far of one model download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl DownloadProgress {
    /// Whole percent done, 0 while the total is unknown, never above 100.
    pub fn percent(&self) -> u8 {
        if self.total_bytes == 0 {
            return 0;
        }
        let percent = self.downloaded_bytes.min(self.total_bytes) * 100 / self.total_bytes;
        u8::try_from(percent).unwrap_or(100)
    }
}

/// Receives [`DownloadProgress`] for every received chunk; called from the
/// download task and from hf-hub's worker threads, so it must be cheap.
pub type ProgressCallback = Arc<dyn Fn(DownloadProgress) + Send + Sync>;

/// Shared HTTP client — reuses TLS sessions across all requests.
/// Configured with timeouts and HTTPS-only enforcement.
#[allow(clippy::expect_used)]
pub(crate) static HTTP_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .connect_timeout(std::time::Duration::from_secs(30))
        .https_only(true)
        .build()
        .expect("HTTP client configuration is valid")
});

/// voicsh's own cache directory: `~/.cache/voicsh/` on Linux/Unix.
fn voicsh_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("voicsh")
}

/// Get the directory where Whisper models are stored.
///
/// Uses `~/.cache/voicsh/models/` on Linux/Unix.
pub fn models_dir() -> PathBuf {
    voicsh_cache_dir().join("models")
}

/// Get the directory where dictionaries are stored.
///
/// Uses `~/.cache/voicsh/dictionaries/` on Linux/Unix.
pub fn dictionaries_dir() -> PathBuf {
    voicsh_cache_dir().join("dictionaries")
}

/// Where [`verify_snapshot`] records which snapshot installs it has hashed.
fn verified_stamps_dir() -> PathBuf {
    voicsh_cache_dir().join("verified")
}

/// The Hugging Face hub cache that holds snapshot models.
///
/// Resolved like the `hf` tool resolves it: `HF_HUB_CACHE`, then
/// `HUGGINGFACE_HUB_CACHE`, then `$HF_HOME/hub` (default `~/.cache/huggingface/hub`).
pub fn hub_cache_dir() -> PathBuf {
    hf_hub::resolve_cache_dir()
}

/// Directory of `snapshot` inside `hub_cache`, in the hub cache layout:
/// `models--{owner}--{name}/snapshots/{revision}`.
pub fn snapshot_dir_in(hub_cache: &Path, snapshot: &HfSnapshot) -> PathBuf {
    hub_cache
        .join(format!("models--{}", snapshot.repo.replace('/', "--")))
        .join("snapshots")
        .join(snapshot.revision)
}

/// Get the full path for a dictionary file.
///
/// Always returns a path regardless of whether the dictionary is in the catalog.
/// The file may or may not exist on disk.
pub fn dictionary_path(lang: &str) -> PathBuf {
    let info = crate::dictionary::get_dictionary(lang);
    let filename = info.map(|i| i.filename).unwrap_or("unknown.txt");
    dictionaries_dir().join(filename)
}

/// Check if a dictionary is installed.
pub fn is_dictionary_installed(lang: &str) -> bool {
    dictionary_path(lang).exists()
}

/// Get the full path for a model: `ggml-{name}.bin` in [`models_dir`] for
/// Whisper and non-catalog names, the snapshot directory in [`hub_cache_dir`]
/// for snapshot models (Parakeet TDT).
///
/// Always returns a path regardless of whether the model is in the catalog.
/// The path may or may not exist on disk.
pub fn model_path(name: &str) -> PathBuf {
    let resolved = resolve_name(name);
    match get_model(resolved).and_then(ModelInfo::snapshot) {
        Some(snapshot) => snapshot_dir_in(&hub_cache_dir(), snapshot),
        None => models_dir().join(format!("ggml-{resolved}.bin")),
    }
}

/// Check if a model is installed: its ggml file exists, or every pinned file
/// of its snapshot is in the hub cache.
pub fn is_model_installed(name: &str) -> bool {
    let path = model_path(name);
    match get_model(name).and_then(ModelInfo::snapshot) {
        Some(snapshot) => missing_files(&path, snapshot).is_empty(),
        None => path.exists(),
    }
}

/// Files of `snapshot` that are not in `dir`.
fn missing_files(dir: &Path, snapshot: &HfSnapshot) -> Vec<&'static ModelFile> {
    snapshot
        .files
        .iter()
        .filter(|file| !dir.join(file.name).is_file())
        .collect()
}

/// Lowercase hex encoding of a digest.
fn hex(bytes: &[u8]) -> String {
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

/// Compare the `actual` digest of `path` with the `expected` one (skipped when
/// empty); on mismatch remove the file and report it.
fn check_digest(path: &Path, expected: &str, actual: String) -> Result<()> {
    if expected.is_empty() || actual == expected {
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

/// Progress bar style shared by every download.
fn download_bar(label: &str, total_bytes: u64) -> ProgressBar {
    let bar = ProgressBar::new(total_bytes);
    bar.set_style(
        // SAFETY: hardcoded template string — always valid
        #[allow(clippy::expect_used)]
        ProgressStyle::default_bar()
            .template("{spinner:.green} {msg} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
            .expect("hardcoded progress bar template")
            .progress_chars("#>-"),
    );
    bar.set_message(label.to_string());
    bar
}

/// Catalog size in bytes; catalog sizes are rounded up, so never below the real size.
fn catalog_bytes(size_mb: u32) -> u64 {
    u64::from(size_mb) * 1_000_000
}

/// Reports the bytes of the file being downloaded to the terminal bar and the
/// progress callback, counting `done_before` bytes of earlier files of the
/// same model against `total_bytes` for the whole model.
struct DownloadReporter {
    bar: Option<ProgressBar>,
    on_progress: Option<ProgressCallback>,
    done_before: u64,
    total_bytes: u64,
}

impl DownloadReporter {
    /// `file_bytes` received so far of the current file.
    fn report(&self, file_bytes: u64) {
        if let Some(bar) = &self.bar {
            bar.set_position(file_bytes);
        }
        if let Some(on_progress) = &self.on_progress {
            on_progress(DownloadProgress {
                downloaded_bytes: self.done_before + file_bytes,
                total_bytes: self.total_bytes,
            });
        }
    }
}

impl ProgressHandler for DownloadReporter {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        match event {
            DownloadEvent::Start { total_bytes, .. } if *total_bytes > 0 => {
                if let Some(bar) = &self.bar {
                    bar.set_length(*total_bytes);
                }
            }
            // One file per download: the largest count is this file's.
            DownloadEvent::Progress { files } => {
                if let Some(bytes) = files.iter().map(|file| file.bytes_completed).max() {
                    self.report(bytes);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed, ..
            } => self.report(*bytes_completed),
            _ => {}
        }
    }
}

/// Core download: fetch url, save to path, verify sha1 and/or sha256 if non-empty.
#[allow(clippy::too_many_arguments)] // private; every argument is a distinct download property
async fn download_to_path(
    name: &str,
    url: &str,
    sha1: &str,
    sha256: &str,
    size_mb: u32,
    output_path: &Path,
    progress: bool,
    on_progress: Option<ProgressCallback>,
) -> Result<()> {
    // Create models directory if it doesn't exist
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).map_err(|e| VoicshError::ModelDownload {
            message: format!("Failed to create models directory: {e}"),
        })?;
    }

    if progress {
        eprintln!("Downloading {name} ({size_mb} MB)...");
    }

    let response = HTTP_CLIENT
        .get(url)
        .send()
        .await
        .map_err(|e| VoicshError::ModelDownload {
            message: format!("Failed to start download: {e}"),
        })?;

    if !response.status().is_success() {
        return Err(VoicshError::ModelDownload {
            message: format!("Download failed with status: {}", response.status()),
        });
    }

    let total_size = response
        .content_length()
        .unwrap_or_else(|| catalog_bytes(size_mb));
    let reporter = DownloadReporter {
        bar: progress.then(|| download_bar(name, total_size)),
        on_progress,
        done_before: 0,
        total_bytes: total_size,
    };
    let mut received: u64 = 0;

    // Download with streaming and hash calculation
    let mut sha1_hasher = Sha1::new();
    let mut sha256_hasher = Sha256::new();
    let mut stream = response.bytes_stream();
    let mut file = fs::File::create(output_path).map_err(|e| VoicshError::ModelDownload {
        message: format!("Failed to create output file: {e}"),
    })?;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| VoicshError::ModelDownload {
            message: format!("Failed to read download chunk: {e}"),
        })?;

        file.write_all(&chunk)
            .map_err(|e| VoicshError::ModelDownload {
                message: format!("Failed to write to file: {e}"),
            })?;

        sha1_hasher.update(&chunk);
        sha256_hasher.update(&chunk);

        received += chunk.len() as u64;
        reporter.report(received);
    }

    if let Some(bar) = reporter.bar {
        bar.finish_with_message("Downloaded");
    }

    check_digest(output_path, sha1, hex(&sha1_hasher.finalize()))?;
    check_digest(output_path, sha256, hex(&sha256_hasher.finalize()))?;
    if progress && !(sha1.is_empty() && sha256.is_empty()) {
        eprintln!("Checksum verified");
    }
    Ok(())
}

/// Download `files` of `snapshot` into the hub cache at `hub_cache`.
///
/// Progress counts against the catalog size of all `files`; it reaches the
/// total after the last file.
async fn fetch_snapshot_files(
    name: &str,
    snapshot: &HfSnapshot,
    files: &[&ModelFile],
    hub_cache: &Path,
    progress: bool,
    on_progress: Option<ProgressCallback>,
) -> Result<()> {
    let download_error = |e: hf_hub::HFError| VoicshError::ModelDownload {
        message: format!(
            "{name} from {}: {e}\nCheck your network connection and run the command again.",
            snapshot.repo
        ),
    };
    let client = hf_hub::HFClient::builder()
        .cache_dir(hub_cache)
        .build()
        .map_err(download_error)?;
    let (owner, repo_name) = hf_hub::split_id(snapshot.repo);
    let repo = client.model(owner, repo_name);

    if progress {
        let size_mb: u32 = files.iter().map(|file| file.size_mb).sum();
        eprintln!(
            "Downloading {name} ({size_mb} MB) into {}...",
            hub_cache.display()
        );
    }
    let total_bytes: u64 = files.iter().map(|file| catalog_bytes(file.size_mb)).sum();
    let mut done_before = 0;
    for file in files {
        let reporter = DownloadReporter {
            bar: progress.then(|| download_bar(file.name, catalog_bytes(file.size_mb))),
            on_progress: on_progress.clone(),
            done_before,
            total_bytes,
        };
        let bar = reporter.bar.clone();
        repo.download_file()
            .filename(file.name)
            .revision(snapshot.revision)
            .progress(reporter)
            .send()
            .await
            .map_err(download_error)?;
        if let Some(bar) = bar {
            bar.finish();
        }
        done_before += catalog_bytes(file.size_mb);
        if let Some(on_progress) = &on_progress {
            on_progress(DownloadProgress {
                downloaded_bytes: done_before,
                total_bytes,
            });
        }
    }
    Ok(())
}

/// Install snapshot model `name` into the hub cache at `hub_cache` and verify it.
///
/// Files already in the cache — from an earlier install or another Hugging
/// Face client — are adopted without downloading.
async fn install_snapshot(
    name: &str,
    snapshot: &HfSnapshot,
    hub_cache: &Path,
    stamps: &Path,
    progress: bool,
    on_progress: Option<ProgressCallback>,
) -> Result<PathBuf> {
    let dir = snapshot_dir_in(hub_cache, snapshot);
    let missing = missing_files(&dir, snapshot);
    if missing.is_empty() {
        if progress {
            eprintln!("Found {name} in the Hugging Face cache: {}", dir.display());
        }
    } else {
        fetch_snapshot_files(name, snapshot, &missing, hub_cache, progress, on_progress).await?;
    }
    verify_snapshot_with_stamps(name, snapshot, &dir, stamps)?;
    Ok(dir)
}

/// Check that `dir` holds every file of snapshot model `name` with its pinned SHA-256.
///
/// Hashing runs once per installed state; see [`verify_snapshot_with_stamps`].
///
/// # Errors
/// Fails if a file is missing, unreadable, or doesn't match its checksum (the
/// corrupt file is then removed).
pub fn verify_snapshot(name: &str, snapshot: &HfSnapshot, dir: &Path) -> Result<()> {
    verify_snapshot_with_stamps(name, snapshot, dir, &verified_stamps_dir())
}

/// Pinned checksum, size, modification time and resolved location of every
/// file of `snapshot` in `dir`: changes whenever a file is replaced or relinked.
fn snapshot_fingerprint(dir: &Path, snapshot: &HfSnapshot) -> std::io::Result<String> {
    let lines = snapshot
        .files
        .iter()
        .map(|file| {
            let path = fs::canonicalize(dir.join(file.name))?;
            let metadata = fs::metadata(&path)?;
            let modified = metadata
                .modified()?
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            Ok(format!(
                "{} {} {modified} {}",
                file.sha256,
                metadata.len(),
                path.display()
            ))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    Ok(lines.join("\n"))
}

/// [`verify_snapshot`] with the stamp directory as a parameter.
///
/// After hashing every file, the snapshot's fingerprint is stored as
/// `{stamps}/{name}`. While the fingerprint still matches, later calls skip
/// hashing, so loading a multi-GB model doesn't re-read it each time.
fn verify_snapshot_with_stamps(
    name: &str,
    snapshot: &HfSnapshot,
    dir: &Path,
    stamps: &Path,
) -> Result<()> {
    if let Some(missing) = missing_files(dir, snapshot).first() {
        return Err(VoicshError::Other(format!(
            "Model '{name}' is incomplete: {} is missing.\n\
             Install it: voicsh models install {name}",
            dir.join(missing.name).display()
        )));
    }
    let fingerprint = snapshot_fingerprint(dir, snapshot).map_err(|e| {
        VoicshError::Other(format!(
            "Failed to read model '{name}' in {}: {e}\n\
             Reinstall it: voicsh models install {name}",
            dir.display()
        ))
    })?;
    let stamp = stamps.join(name);
    if fs::read_to_string(&stamp).is_ok_and(|stored| stored == fingerprint) {
        return Ok(());
    }

    let size_mb: u32 = snapshot.files.iter().map(|file| file.size_mb).sum();
    eprintln!("Verifying {name} ({size_mb} MB, SHA-256, once per install)...");
    for file in snapshot.files {
        verify_file_sha256(&dir.join(file.name), file.sha256)?;
    }
    if let Err(e) = fs::create_dir_all(stamps).and_then(|()| fs::write(&stamp, &fingerprint)) {
        eprintln!(
            "voicsh: could not record the verification in {}: {e}; \
             {name} will be verified again on next load",
            stamp.display()
        );
    }
    Ok(())
}

/// Download a catalog model: a Whisper file into [`models_dir`], or a
/// snapshot into [`hub_cache_dir`].
///
/// Only downloads models that are in the static catalog. Models not in the
/// catalog are rejected to prevent unverified downloads. A snapshot already in
/// the hub cache is adopted and verified instead of downloaded again.
///
/// # Errors
///
/// Returns an error if:
/// - The model is not found in the static catalog
/// - The download fails
/// - The SHA-1 or SHA-256 checksum doesn't match (if provided in catalog)
/// - The file cannot be written
pub async fn download_model(name: &str, progress: bool) -> Result<PathBuf> {
    download_model_with_callback(name, progress, None).await
}

/// [`download_model`] that also reports byte progress to `on_progress`
/// (nothing is reported when the model is already installed).
///
/// # Errors
/// See [`download_model`].
pub async fn download_model_with_callback(
    name: &str,
    progress: bool,
    on_progress: Option<ProgressCallback>,
) -> Result<PathBuf> {
    if let Some(info) = get_model(name)
        && let Some(snapshot) = info.snapshot()
    {
        return install_snapshot(
            info.name,
            snapshot,
            &hub_cache_dir(),
            &verified_stamps_dir(),
            progress,
            on_progress,
        )
        .await;
    }

    let path = model_path(name);

    if path.exists() {
        if !progress {
            eprintln!(
                "Model '{}' is already installed at {}",
                name,
                path.display()
            );
        }
        return Ok(path);
    }

    let info = get_model(name).ok_or_else(|| {
        let available = crate::models::catalog::list_models()
            .iter()
            .map(|m| m.name)
            .collect::<Vec<_>>()
            .join(", ");
        VoicshError::ModelDownload {
            message: format!(
                "Model '{name}' is not in the catalog. Downloads are restricted to \
                 known models to ensure integrity.\n\
                 Available models: {available}\n\
                 Run 'voicsh models list' for details."
            ),
        }
    })?;

    download_to_path(
        name,
        &info.url(),
        info.sha1,
        info.sha256,
        info.size_mb,
        &path,
        progress,
        on_progress,
    )
    .await?;
    if progress {
        eprintln!("Model installed to: {}", path.display());
    }
    Ok(path)
}

/// Download a SymSpell frequency dictionary.
///
/// Returns the path to the installed dictionary.
/// If the dictionary is already installed, returns immediately without re-downloading.
///
/// # Errors
///
/// Returns an error if:
/// - The language is not in the catalog
/// - The download fails
/// - The SHA-256 checksum doesn't match
/// - The file cannot be written
#[cfg(feature = "model-download")]
pub async fn download_dictionary(lang: &str, progress: bool) -> Result<PathBuf> {
    let info =
        crate::dictionary::get_dictionary(lang).ok_or_else(|| VoicshError::ModelDownload {
            message: format!(
                "No dictionary available for language '{}'. Available: {}",
                lang,
                crate::dictionary::list_dictionaries()
                    .iter()
                    .map(|d| d.language)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        })?;

    let path = dictionary_path(lang);
    if path.exists() {
        return Ok(path);
    }

    download_to_path(
        &format!("{} dictionary", info.display_name),
        info.url,
        "", // no SHA-1 for dictionaries; SHA-256 is used instead
        info.sha256,
        info.size_kb.div_ceil(1024), // convert KB to MB (round up) for display
        &path,
        progress,
        None,
    )
    .await?;
    if progress {
        eprintln!("Dictionary installed to: {}", path.display());
    }

    Ok(path)
}

/// Download a SymSpell frequency dictionary (stub when model-download feature is disabled).
#[cfg(not(feature = "model-download"))]
pub async fn download_dictionary(lang: &str, _progress: bool) -> Result<PathBuf> {
    Err(VoicshError::ModelDownload {
        message: format!(
            "Dictionary download requires the 'model-download' feature. \
             Manually place the {} dictionary at: {}",
            lang,
            dictionary_path(lang).display()
        ),
    })
}

/// Find any installed model from the catalog.
///
/// Scans through all catalog models and returns the first one that is installed.
/// Useful for fallback scenarios when the configured model is not available.
pub fn find_any_installed_model() -> Option<String> {
    crate::models::catalog::list_models()
        .iter()
        .find(|m| is_model_installed(m.name))
        .map(|m| m.name.to_string())
}

/// List all installed model names.
///
/// See [`installed_models_in`].
pub fn list_installed_models() -> Vec<String> {
    installed_models_in(&models_dir(), &hub_cache_dir())
}

/// List installed model names, sorted.
///
/// Discovers every `ggml-*.bin` file in `models_dir`, not just catalog models
/// (names are returned with the `ggml-` prefix and `.bin` suffix stripped),
/// plus every catalog snapshot model whose files are all in `hub_cache`.
fn installed_models_in(models_dir: &Path, hub_cache: &Path) -> Vec<String> {
    // A missing models directory just means no Whisper model is installed.
    let mut names: Vec<String> = fs::read_dir(models_dir)
        .map(|entries| {
            entries
                .filter_map(|entry| {
                    let entry = entry.ok()?;
                    let name = entry.file_name();
                    let model = name.to_str()?.strip_prefix("ggml-")?.strip_suffix(".bin")?;
                    entry.path().is_file().then(|| model.to_string())
                })
                .collect()
        })
        .unwrap_or_default();

    names.extend(
        crate::models::catalog::list_models()
            .iter()
            .filter(|m| {
                m.snapshot().is_some_and(|snapshot| {
                    missing_files(&snapshot_dir_in(hub_cache, snapshot), snapshot).is_empty()
                })
            })
            .map(|m| m.name.to_string()),
    );

    names.sort();
    names
}

/// Format model information for display.
pub fn format_model_info(model: &ModelInfo) -> String {
    let status = if is_model_installed(model.name) {
        "[installed]"
    } else {
        "[not installed]"
    };
    format!("{:12} {:5} MB   {}", model.name, model.size_mb, status)
}

/// Format a remote model for display.
#[cfg(feature = "model-download")]
pub fn format_remote_model(name: &str, size_mb: u32) -> String {
    let status = if is_model_installed(name) {
        "[installed]"
    } else {
        "[not installed]"
    };
    format!("{:12} {:5} MB   {}", name, size_mb, status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "model-download")]
    #[tokio::test]
    async fn test_download_model_rejects_unknown_model() {
        let result = download_model("not-a-real-model-xyz", false).await;
        assert!(result.is_err(), "Expected error for unknown model");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("not-a-real-model-xyz"),
            "Error should name the unknown model, got: {msg}"
        );
        assert!(
            msg.contains("not in the catalog"),
            "Error should explain it's a catalog restriction, got: {msg}"
        );
        assert!(
            msg.contains("voicsh models list"),
            "Error should direct user to 'voicsh models list', got: {msg}"
        );
    }

    #[test]
    fn test_models_dir_is_valid_path() {
        let dir = models_dir();
        assert!(dir.to_string_lossy().contains("voicsh"));
        assert!(dir.to_string_lossy().contains("models"));
    }

    #[test]
    fn test_model_path_for_valid_model() {
        let path = model_path("tiny.en");
        assert!(path.to_string_lossy().contains("ggml-tiny.en.bin"));
    }

    #[test]
    fn test_model_path_for_unknown_model() {
        let path = model_path("nonexistent");
        assert!(path.to_string_lossy().contains("ggml-nonexistent.bin"));
    }

    #[test]
    fn test_model_path_resolves_alias() {
        let path = model_path("large");
        let path_str = path.to_string_lossy();
        assert!(
            path_str.contains("large-v3-turbo"),
            "model_path(\"large\") should resolve to large-v3-turbo, got: {}",
            path_str
        );
    }

    #[test]
    fn test_is_model_installed_returns_false_for_invalid_model() {
        let installed = is_model_installed("nonexistent_model_xyz");
        assert!(!installed);
    }

    #[test]
    fn test_format_model_info_shows_name_and_size() {
        let model = get_model("tiny.en").unwrap();
        let formatted = format_model_info(model);
        assert!(formatted.contains("tiny.en"));
        assert!(formatted.contains("75"));
        assert!(formatted.contains("MB"));
    }

    #[test]
    fn test_format_model_info_shows_installation_status() {
        let model = get_model("tiny.en").unwrap();
        let formatted = format_model_info(model);
        assert!(formatted.contains("installed"));
    }

    fn whisper_models() -> impl Iterator<Item = &'static ModelInfo> {
        crate::models::catalog::list_models()
            .iter()
            .filter(|m| m.snapshot().is_none())
    }

    // ── Hugging Face hub cache ────────────────────────────────────────────

    const SHA256_ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const SHA256_HELLO: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    /// Two-file snapshot of a repository that doesn't exist: any network
    /// access would fail, so passing tests prove the cache was used.
    const TEST_SNAPSHOT: HfSnapshot = HfSnapshot {
        repo: "voicsh-test/no-such-repo",
        revision: "0123456789abcdef0123456789abcdef01234567",
        files: &[
            ModelFile {
                name: "model.onnx",
                size_mb: 1,
                sha256: SHA256_ABC,
            },
            ModelFile {
                name: "vocab.txt",
                size_mb: 1,
                sha256: SHA256_HELLO,
            },
        ],
    };

    /// Lay out `contents` (one per file of `snapshot`) the way the `hf` tool
    /// does: content-addressed blobs, a ref, and relative snapshot symlinks.
    fn seed_hub_cache(hub_cache: &Path, snapshot: &HfSnapshot, contents: &[&[u8]]) -> PathBuf {
        let repo_dir = hub_cache.join(format!("models--{}", snapshot.repo.replace('/', "--")));
        let snapshot_dir = repo_dir.join("snapshots").join(snapshot.revision);
        fs::create_dir_all(repo_dir.join("blobs")).unwrap();
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        fs::create_dir_all(&snapshot_dir).unwrap();
        fs::write(repo_dir.join("refs").join("main"), snapshot.revision).unwrap();
        for (file, content) in snapshot.files.iter().zip(contents) {
            let etag = format!("etag-{}", file.name);
            fs::write(repo_dir.join("blobs").join(&etag), content).unwrap();
            std::os::unix::fs::symlink(
                Path::new("../../blobs").join(&etag),
                snapshot_dir.join(file.name),
            )
            .unwrap();
        }
        snapshot_dir
    }

    fn blob_path(snapshot_dir: &Path, file: &str) -> PathBuf {
        fs::canonicalize(snapshot_dir.join(file)).unwrap()
    }

    #[test]
    fn test_snapshot_dir_in_uses_hub_cache_layout() {
        let snapshot = get_model("parakeet-ultra-0.6b-int8")
            .and_then(ModelInfo::snapshot)
            .unwrap();

        assert_eq!(
            snapshot_dir_in(Path::new("/hf/hub"), snapshot),
            Path::new(
                "/hf/hub/models--wothers--parakeet-tdt-0.6b-ultra-onnx-int8/snapshots/\
                 94623be6449a7beb0ea62b85104d3be45b93ed9e"
            )
        );
    }

    #[test]
    fn test_model_path_for_snapshot_model_is_hub_cache_snapshot_dir() {
        for name in ["parakeet-tdt-0.6b-v3", "parakeet-ultra-0.6b-int8"] {
            let snapshot = get_model(name).and_then(ModelInfo::snapshot).unwrap();
            assert_eq!(
                model_path(name),
                snapshot_dir_in(&hub_cache_dir(), snapshot)
            );
        }
    }

    /// hf-hub resolves a cached file to the same path `snapshot_dir_in` names,
    /// so voicsh and other Hugging Face clients see the same files.
    #[tokio::test]
    async fn test_snapshot_dir_in_matches_hf_hub_cache_lookup() {
        let hub = tempfile::tempdir().unwrap();
        let snapshot_dir = seed_hub_cache(hub.path(), &TEST_SNAPSHOT, &[b"abc", b"hello"]);
        let client = hf_hub::HFClient::builder()
            .cache_dir(hub.path())
            .build()
            .unwrap();
        let (owner, name) = hf_hub::split_id(TEST_SNAPSHOT.repo);

        let path = client
            .model(owner, name)
            .download_file()
            .filename("vocab.txt")
            .revision(TEST_SNAPSHOT.revision)
            .local_files_only(true)
            .send()
            .await
            .unwrap();

        assert_eq!(path, snapshot_dir.join("vocab.txt"));
        assert_eq!(snapshot_dir, snapshot_dir_in(hub.path(), &TEST_SNAPSHOT));
    }

    #[tokio::test]
    async fn test_install_snapshot_adopts_pre_seeded_hub_cache() {
        let hub = tempfile::tempdir().unwrap();
        let stamps = tempfile::tempdir().unwrap();
        let snapshot_dir = seed_hub_cache(hub.path(), &TEST_SNAPSHOT, &[b"abc", b"hello"]);
        let (on_progress, reported) = recording_callback();

        let dir = install_snapshot(
            "test-model",
            &TEST_SNAPSHOT,
            hub.path(),
            stamps.path(),
            false,
            Some(on_progress),
        )
        .await
        .unwrap();

        assert_eq!(dir, snapshot_dir);
        assert_eq!(
            fs::read_to_string(stamps.path().join("test-model")).unwrap(),
            snapshot_fingerprint(&dir, &TEST_SNAPSHOT).unwrap()
        );
        assert_eq!(*reported.lock().unwrap(), Vec::new(), "nothing downloaded");
    }

    // ── Download progress ─────────────────────────────────────────────────

    /// A progress callback and the list it records every report into.
    fn recording_callback() -> (
        ProgressCallback,
        Arc<std::sync::Mutex<Vec<DownloadProgress>>>,
    ) {
        let reported = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&reported);
        let callback: ProgressCallback =
            Arc::new(move |progress| sink.lock().unwrap().push(progress));
        (callback, reported)
    }

    fn progress(downloaded_bytes: u64, total_bytes: u64) -> DownloadProgress {
        DownloadProgress {
            downloaded_bytes,
            total_bytes,
        }
    }

    #[test]
    fn test_download_progress_percent() {
        let cases = [
            ("unknown total", progress(500, 0), 0),
            ("nothing yet", progress(0, 893_000_000), 0),
            ("rounds down", progress(384_000_000, 893_000_000), 43),
            ("just below done", progress(999, 1000), 99),
            ("done", progress(1000, 1000), 100),
            ("overshoot clamps", progress(1500, 1000), 100),
            ("huge totals", progress(u64::MAX / 2, u64::MAX / 100), 100),
        ];
        for (case, progress, expected) in cases {
            assert_eq!(progress.percent(), expected, "{case}");
        }
    }

    fn file_progress(bytes_completed: u64) -> hf_hub::progress::FileProgress {
        hf_hub::progress::FileProgress {
            filename: "model.onnx".to_string(),
            bytes_completed,
            total_bytes: 1_000_000,
            status: hf_hub::progress::FileStatus::InProgress,
        }
    }

    #[test]
    fn test_download_reporter_adds_earlier_files_to_hf_hub_events() {
        let (on_progress, reported) = recording_callback();
        let reporter = DownloadReporter {
            bar: None,
            on_progress: Some(on_progress),
            done_before: 1_000_000,
            total_bytes: 3_000_000,
        };
        let events = [
            DownloadEvent::Start {
                total_files: 1,
                total_bytes: 1_000_000,
            },
            DownloadEvent::Progress {
                files: vec![file_progress(250_000)],
            },
            DownloadEvent::Progress { files: vec![] },
            DownloadEvent::AggregateProgress {
                bytes_completed: 500_000,
                total_bytes: 1_000_000,
                bytes_per_sec: None,
            },
            DownloadEvent::Complete,
        ];

        for event in events {
            reporter.on_progress(&ProgressEvent::Download(event));
        }

        assert_eq!(
            *reported.lock().unwrap(),
            [
                progress(1_250_000, 3_000_000),
                progress(1_500_000, 3_000_000)
            ]
        );
    }

    #[test]
    fn test_download_reporter_drives_bar_and_callback_from_streamed_bytes() {
        let (on_progress, reported) = recording_callback();
        let bar = ProgressBar::hidden();
        let reporter = DownloadReporter {
            bar: Some(bar.clone()),
            on_progress: Some(on_progress),
            done_before: 0,
            total_bytes: 200,
        };

        reporter.report(80);
        reporter.report(200);

        assert_eq!(bar.position(), 200);
        assert_eq!(
            *reported.lock().unwrap(),
            [progress(80, 200), progress(200, 200)]
        );
    }

    #[tokio::test]
    async fn test_install_snapshot_removes_pointer_and_blob_on_checksum_mismatch() {
        let hub = tempfile::tempdir().unwrap();
        let stamps = tempfile::tempdir().unwrap();
        let snapshot_dir = seed_hub_cache(hub.path(), &TEST_SNAPSHOT, &[b"abd", b"hello"]);
        let pointer = snapshot_dir.join("model.onnx");
        let blob = blob_path(&snapshot_dir, "model.onnx");

        let error = install_snapshot(
            "test-model",
            &TEST_SNAPSHOT,
            hub.path(),
            stamps.path(),
            false,
            None,
        )
        .await
        .unwrap_err();

        match error {
            VoicshError::ChecksumMismatch {
                file,
                expected,
                actual,
            } => {
                assert_eq!(file, pointer.display().to_string());
                assert_eq!(expected, SHA256_ABC);
                assert_eq!(
                    actual,
                    "a52d159f262b2c6ddb724a61840befc36eb30c88877a4030b65cbe86298449c9"
                );
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
        assert_eq!(fs::symlink_metadata(&pointer).map(|_| ()).ok(), None);
        assert_eq!(blob.exists(), false);
        assert_eq!(stamps.path().join("test-model").exists(), false);
    }

    #[test]
    fn test_verify_snapshot_reports_first_missing_file() {
        let hub = tempfile::tempdir().unwrap();
        let stamps = tempfile::tempdir().unwrap();
        let snapshot_dir = seed_hub_cache(hub.path(), &TEST_SNAPSHOT, &[b"abc"]);

        let error =
            verify_snapshot_with_stamps("test-model", &TEST_SNAPSHOT, &snapshot_dir, stamps.path())
                .unwrap_err();

        match error {
            VoicshError::Other(message) => assert_eq!(
                message,
                format!(
                    "Model 'test-model' is incomplete: {} is missing.\n\
                     Install it: voicsh models install test-model",
                    snapshot_dir.join("vocab.txt").display()
                )
            ),
            other => panic!("expected VoicshError::Other, got {other:?}"),
        }
    }

    /// The stamp skips hashing while size, mtime and location are unchanged
    /// (the trade-off that keeps model loads fast), and any change re-hashes.
    #[test]
    fn test_verify_snapshot_hashes_again_only_when_fingerprint_changes() {
        let hub = tempfile::tempdir().unwrap();
        let stamps = tempfile::tempdir().unwrap();
        let snapshot_dir = seed_hub_cache(hub.path(), &TEST_SNAPSHOT, &[b"abc", b"hello"]);
        let verify = || {
            verify_snapshot_with_stamps("test-model", &TEST_SNAPSHOT, &snapshot_dir, stamps.path())
        };
        verify().unwrap();
        let blob = blob_path(&snapshot_dir, "model.onnx");
        let verified_mtime = fs::metadata(&blob).unwrap().modified().unwrap();

        // Same size, same mtime: the stamp matches, so the content isn't read.
        fs::write(&blob, b"abd").unwrap();
        fs::File::options()
            .write(true)
            .open(&blob)
            .unwrap()
            .set_modified(verified_mtime)
            .unwrap();
        verify().unwrap();

        // A new mtime changes the fingerprint and exposes the corruption.
        fs::File::options()
            .write(true)
            .open(&blob)
            .unwrap()
            .set_modified(verified_mtime + std::time::Duration::from_secs(1))
            .unwrap();
        match verify().unwrap_err() {
            VoicshError::ChecksumMismatch { expected, .. } => assert_eq!(expected, SHA256_ABC),
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
    }

    #[test]
    fn test_verify_file_sha256_accepts_matching_plain_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        fs::write(&path, b"abc").unwrap();

        verify_file_sha256(&path, SHA256_ABC).unwrap();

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
            VoicshError::ChecksumMismatch { actual, .. } => assert_eq!(actual, SHA256_HELLO),
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
        assert_eq!(path.exists(), false);
    }

    #[test]
    fn test_installed_models_in_lists_complete_hub_cache_snapshots() {
        let models = tempfile::tempdir().unwrap();
        let hub = tempfile::tempdir().unwrap();
        fs::write(models.path().join("ggml-base.bin"), b"mock").unwrap();
        let ultra = get_model("parakeet-ultra-0.6b-int8")
            .and_then(ModelInfo::snapshot)
            .unwrap();
        let contents: Vec<&[u8]> = ultra.files.iter().map(|_| b"stub".as_slice()).collect();
        seed_hub_cache(hub.path(), ultra, &contents);
        // An interrupted download leaves some files out; that model isn't listed.
        let tdt = get_model("parakeet-tdt-0.6b-v3")
            .and_then(ModelInfo::snapshot)
            .unwrap();
        seed_hub_cache(hub.path(), tdt, &[b"stub"]);

        assert_eq!(
            installed_models_in(models.path(), hub.path()),
            ["base", "parakeet-ultra-0.6b-int8"]
        );
    }

    #[test]
    fn test_installed_models_in_ignores_snapshot_dirs_in_models_dir() {
        let models = tempfile::tempdir().unwrap();
        let hub = tempfile::tempdir().unwrap();
        fs::create_dir(models.path().join("parakeet-tdt-0.6b-v3")).unwrap();

        assert_eq!(
            installed_models_in(models.path(), hub.path()),
            Vec::<String>::new()
        );
    }

    #[test]
    fn test_model_path_filename_format() {
        for model in whisper_models() {
            let path = model_path(model.name);
            let filename = path.file_name().unwrap().to_string_lossy();
            assert!(
                filename.starts_with("ggml-"),
                "Model {} filename should start with 'ggml-': {}",
                model.name,
                filename
            );
            assert!(
                filename.ends_with(".bin"),
                "Model {} filename should end with '.bin': {}",
                model.name,
                filename
            );
        }
    }

    #[test]
    fn test_find_any_installed_model_returns_option() {
        // This test verifies the function runs without panic.
        // It may return Some or None depending on local installation.
        let result = find_any_installed_model();
        if let Some(name) = result {
            assert!(
                crate::models::catalog::get_model(&name).is_some(),
                "Returned model {} should be in catalog",
                name
            );
        }
    }

    #[cfg(feature = "model-download")]
    #[test]
    fn test_format_remote_model_shows_name_and_size() {
        let formatted = format_remote_model("large-v3-q5_0", 1080);
        assert!(formatted.contains("large-v3-q5_0"));
        assert!(formatted.contains("1080"));
        assert!(formatted.contains("MB"));
        assert!(formatted.contains("installed"));
    }

    #[test]
    fn test_list_installed_models_returns_sorted_names() {
        let installed = list_installed_models();
        // Verify sorted order
        let mut sorted = installed.clone();
        sorted.sort();
        assert_eq!(
            installed, sorted,
            "list_installed_models should return sorted names"
        );
        // Every returned name should correspond to an existing file or complete snapshot.
        // Note: we check the literal filename here, not model_path() which may resolve aliases.
        let dir = models_dir();
        for name in &installed {
            let present = match get_model(name).and_then(ModelInfo::snapshot) {
                Some(snapshot) => {
                    missing_files(&snapshot_dir_in(&hub_cache_dir(), snapshot), snapshot).is_empty()
                }
                None => dir.join(format!("ggml-{}.bin", name)).exists(),
            };
            assert!(present, "Listed model '{name}' should exist on disk");
        }
    }

    #[test]
    fn test_list_installed_models_with_mock_directory() {
        let temp_dir = tempfile::tempdir().unwrap();
        let hub = tempfile::tempdir().unwrap();
        let models = ["tiny.en", "base", "small.en"];

        for model in &models {
            let filename = format!("ggml-{}.bin", model);
            let path = temp_dir.path().join(&filename);
            std::fs::write(&path, b"mock model data").unwrap();
        }

        let non_model = temp_dir.path().join("readme.txt");
        std::fs::write(non_model, b"not a model").unwrap();

        let subdir = temp_dir.path().join("ggml-subdir.bin");
        std::fs::create_dir(&subdir).unwrap();

        let found_names = installed_models_in(temp_dir.path(), hub.path());
        let mut expected = models.to_vec();
        expected.sort();

        assert_eq!(
            found_names, expected,
            "Should find all model files and ignore non-models"
        );
    }

    #[test]
    fn test_list_installed_models_with_empty_directory() {
        let temp_dir = tempfile::tempdir().unwrap();
        let hub = tempfile::tempdir().unwrap();

        let found = installed_models_in(temp_dir.path(), hub.path());

        assert_eq!(found.len(), 0, "Empty directory should yield no models");
    }

    #[test]
    fn test_list_installed_models_ignores_malformed_filenames() {
        let temp_dir = tempfile::tempdir().unwrap();
        let hub = tempfile::tempdir().unwrap();

        let bad_names = ["ggml-model", "model.bin", "ggml-model.txt", ".bin"];

        for name in &bad_names {
            let path = temp_dir.path().join(name);
            std::fs::write(&path, b"data").unwrap();
        }

        let empty_name = temp_dir.path().join("ggml-.bin");
        std::fs::write(&empty_name, b"empty").unwrap();

        let valid = temp_dir.path().join("ggml-tiny.bin");
        std::fs::write(&valid, b"valid").unwrap();

        let found = installed_models_in(temp_dir.path(), hub.path());

        assert_eq!(
            found.len(),
            2,
            "Should find the valid model and empty-name model"
        );
        assert_eq!(found[0], "", "Should extract empty string as model name");
        assert_eq!(found[1], "tiny", "Should extract correct model name");
    }

    #[test]
    fn test_find_any_installed_model_verifies_catalog() {
        let result = find_any_installed_model();

        if let Some(name) = result {
            let model = crate::models::catalog::get_model(&name);
            assert!(
                model.is_some(),
                "find_any_installed_model returned '{}' but it's not in catalog",
                name
            );
            assert!(
                is_model_installed(&name),
                "find_any_installed_model returned '{}' but is_model_installed returns false",
                name
            );
        }
    }

    #[test]
    fn test_model_path_with_empty_string() {
        let path = model_path("");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            filename, "ggml-.bin",
            "Empty string should produce ggml-.bin"
        );
    }

    #[test]
    fn test_model_path_with_special_characters() {
        let path = model_path("model-with-dashes");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            filename, "ggml-model-with-dashes.bin",
            "Dashes should be preserved"
        );

        let path = model_path("model_with_underscores");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            filename, "ggml-model_with_underscores.bin",
            "Underscores should be preserved"
        );

        let path = model_path("model.with.dots");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            filename, "ggml-model.with.dots.bin",
            "Dots should be preserved"
        );
    }

    #[test]
    fn test_model_path_consistency() {
        let path1 = model_path("base");
        let path2 = model_path("base");
        assert_eq!(path1, path2, "model_path should return consistent results");
    }

    #[test]
    fn test_model_path_parent_is_models_dir() {
        let path = model_path("test-model");
        let parent = path.parent().unwrap();
        let expected = models_dir();
        assert_eq!(parent, expected, "model_path parent should be models_dir");
    }

    // ── Dictionary tests ──────────────────────────────────────────────────

    #[test]
    fn test_dictionaries_dir_is_valid_path() {
        let dir = dictionaries_dir();
        let dir_str = dir.to_string_lossy();
        assert!(
            dir_str.contains("voicsh"),
            "dictionaries_dir should contain 'voicsh', got: {}",
            dir_str
        );
        assert!(
            dir_str.contains("dictionaries"),
            "dictionaries_dir should contain 'dictionaries', got: {}",
            dir_str
        );
    }

    #[test]
    fn test_dictionaries_dir_structure() {
        let dir = dictionaries_dir();
        assert_eq!(
            dir.file_name().unwrap(),
            "dictionaries",
            "Last component should be 'dictionaries'"
        );
    }

    #[test]
    fn test_dictionary_path_for_valid_language() {
        let path = dictionary_path("en");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(filename, "en-80k.txt");
    }

    #[test]
    fn test_dictionary_path_for_unknown_language() {
        let path = dictionary_path("nonexistent");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(filename, "unknown.txt");
    }

    #[test]
    fn test_dictionary_path_for_all_catalog_languages() {
        for dict in crate::dictionary::list_dictionaries() {
            let path = dictionary_path(dict.language);
            let filename = path.file_name().unwrap().to_string_lossy();
            assert_eq!(
                filename, dict.filename,
                "dictionary_path({}) should return {}",
                dict.language, dict.filename
            );
        }
    }

    #[test]
    fn test_dictionary_path_parent_is_dictionaries_dir() {
        let path = dictionary_path("en");
        let parent = path.parent().unwrap();
        let expected = dictionaries_dir();
        assert_eq!(
            parent, expected,
            "dictionary_path parent should be dictionaries_dir"
        );
    }

    #[test]
    fn test_is_dictionary_installed_returns_false_for_invalid() {
        let installed = is_dictionary_installed("nonexistent_lang_xyz");
        assert!(!installed);
    }

    #[test]
    fn test_dictionary_path_consistency() {
        let path1 = dictionary_path("en");
        let path2 = dictionary_path("en");
        assert_eq!(
            path1, path2,
            "dictionary_path should return consistent results"
        );
    }

    #[test]
    fn test_dictionary_path_with_empty_string() {
        let path = dictionary_path("");
        let filename = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            filename, "unknown.txt",
            "Empty string should produce unknown.txt"
        );
    }

    #[test]
    fn test_is_model_installed_with_empty_string() {
        let installed = is_model_installed("");
        assert!(
            !installed,
            "Empty string model name should not be installed"
        );
    }

    #[test]
    fn test_format_model_info_contains_all_fields() {
        let model = get_model("base").unwrap();
        let formatted = format_model_info(model);

        assert!(
            formatted.contains("base"),
            "Should contain model name 'base', got: {}",
            formatted
        );
        assert!(
            formatted.contains("142"),
            "Should contain size '142', got: {}",
            formatted
        );
        assert!(
            formatted.contains("MB"),
            "Should contain 'MB' unit, got: {}",
            formatted
        );
        assert!(
            formatted.contains("[") && formatted.contains("]"),
            "Should contain bracketed status, got: {}",
            formatted
        );
    }

    #[test]
    fn test_format_model_info_status_is_valid() {
        let model = get_model("tiny.en").unwrap();
        let formatted = format_model_info(model);

        let has_installed = formatted.contains("[installed]");
        let has_not_installed = formatted.contains("[not installed]");

        assert!(
            has_installed || has_not_installed,
            "Status should be either [installed] or [not installed], got: {}",
            formatted
        );
        assert!(
            !(has_installed && has_not_installed),
            "Should not contain both statuses, got: {}",
            formatted
        );
    }

    #[cfg(feature = "model-download")]
    #[test]
    fn test_format_remote_model_structure() {
        let formatted = format_remote_model("custom-model", 500);

        assert!(
            formatted.contains("custom-model"),
            "Should contain model name, got: {}",
            formatted
        );
        assert!(
            formatted.contains("500"),
            "Should contain size, got: {}",
            formatted
        );
        assert!(
            formatted.contains("MB"),
            "Should contain MB unit, got: {}",
            formatted
        );
        assert!(
            formatted.contains("installed"),
            "Should contain installation status, got: {}",
            formatted
        );
    }

    #[test]
    fn test_models_dir_structure() {
        let dir = models_dir();
        let dir_str = dir.to_string_lossy();

        assert!(
            dir_str.contains("voicsh"),
            "models_dir should contain 'voicsh', got: {}",
            dir_str
        );
        assert!(
            dir_str.contains("models"),
            "models_dir should contain 'models', got: {}",
            dir_str
        );

        assert!(
            dir.file_name().unwrap() == "models",
            "Last component should be 'models', got: {:?}",
            dir.file_name()
        );
    }

    #[test]
    fn test_model_path_works_for_all_whisper_models() {
        for model in whisper_models() {
            let path = model_path(model.name);
            let filename = path.file_name().unwrap().to_string_lossy();

            assert!(
                filename.starts_with("ggml-"),
                "Model {} path should start with ggml-, got: {}",
                model.name,
                filename
            );
            assert!(
                filename.ends_with(".bin"),
                "Model {} path should end with .bin, got: {}",
                model.name,
                filename
            );
            assert!(
                filename.contains(model.name),
                "Model {} filename should contain model name, got: {}",
                model.name,
                filename
            );
        }
    }

    #[test]
    fn test_list_installed_models_always_sorted() {
        let result = list_installed_models();
        let mut sorted = result.clone();
        sorted.sort();
        assert_eq!(
            result, sorted,
            "list_installed_models should always return sorted results"
        );
    }

    // ── Digest tests ──────────────────────────────────────────────────────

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

    // ── dirs tests ────────────────────────────────────────────────────────

    #[test]
    fn test_dirs_cache_dir_has_expected_structure_when_present() {
        let Some(cache_dir) = dirs::cache_dir() else {
            // No cache dir in this environment (e.g. $HOME/$XDG_CACHE_HOME unset).
            // models_dir()/dictionaries_dir() fall back to ".cache" in that case,
            // which is covered by the other tests; nothing to assert here.
            return;
        };

        assert!(
            cache_dir.is_absolute(),
            "dirs::cache_dir() should be an absolute path, got: {}",
            cache_dir.display()
        );

        let voicsh_models = cache_dir.join("voicsh").join("models");
        assert_eq!(
            voicsh_models,
            models_dir(),
            "models_dir() should join 'voicsh/models' onto dirs::cache_dir()"
        );

        let voicsh_dictionaries = cache_dir.join("voicsh").join("dictionaries");
        assert_eq!(
            voicsh_dictionaries,
            dictionaries_dir(),
            "dictionaries_dir() should join 'voicsh/dictionaries' onto dirs::cache_dir()"
        );
    }
}
