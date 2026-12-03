//! Command handler implementation for the daemon.

use crate::audio::capture::CpalAudioSource;
use crate::audio::recorder::AudioSource;
use crate::audio::vad::VadConfig;
use crate::audio::wav::WavAudioSource;
use crate::config::{Config, resolve_hallucination_filters, resolve_suspect_phrases};
use crate::daemon::DaemonState;
use crate::daemon::jobs::JobEntry;
use crate::inject::focused_window::reset_detection_cache;
use crate::ipc::protocol::{
    Command, DaemonEvent, JOB_HEARTBEAT_INTERVAL, JobState, Response, TextOrigin,
};
use crate::ipc::server::{CommandHandler, write_response};
use crate::pipeline::adaptive_chunker::AdaptiveChunkerConfig;
use crate::pipeline::orchestrator::{Pipeline, PipelineConfig};
use crate::pipeline::post_processor::build_post_processors;
use crate::pipeline::sink::{CollectorSink, InjectorSink};
use std::fs::File;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

const MAX_TRANSCRIBE_FILE_BYTES: u64 = 128 * 1024 * 1024;

struct OperationGuard {
    busy: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for OperationGuard {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::Release);
    }
}

/// Whether `backend` is compiled into this build. Hybrid falls back to
/// whichever of its two halves is available.
fn correction_backend_compiled(backend: &crate::config::CorrectionBackend) -> bool {
    use crate::config::CorrectionBackend;
    match backend {
        CorrectionBackend::Symspell => cfg!(feature = "symspell"),
        CorrectionBackend::T5 => cfg!(feature = "error-correction"),
        CorrectionBackend::Hybrid => {
            cfg!(feature = "symspell") || cfg!(feature = "error-correction")
        }
    }
}

/// Error shown when switching to `model` fails because its download failed.
#[cfg(feature = "whisper")]
fn download_failed_message(model: &str, error: &crate::error::VoicshError) -> String {
    format!(
        "Download of {model} failed: {error}\n\
         Pick the model again to retry, or run: voicsh models install {model}"
    )
}

/// Command handler for daemon IPC commands.
#[derive(Clone)]
pub struct DaemonCommandHandler {
    state: Arc<DaemonState>,
    quiet: bool,
    verbosity: u8,
}

impl DaemonCommandHandler {
    /// Creates a new command handler.
    pub fn new(state: DaemonState, quiet: bool, verbosity: u8) -> Self {
        Self {
            state: Arc::new(state),
            quiet,
            verbosity,
        }
    }

    /// Subscribe to daemon events.
    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<DaemonEvent> {
        self.state.subscribe()
    }

    fn try_begin_operation(&self) -> Option<OperationGuard> {
        match self.state.operation_busy.compare_exchange(
            false,
            true,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Some(OperationGuard {
                busy: self.state.operation_busy.clone(),
            }),
            Err(_) => None,
        }
    }

    /// Apply a config change and emit a ConfigChanged event with `key` and
    /// `value`; see [`Self::change_config`].
    async fn update_config<F>(&self, key: &str, value: String, mutate: F)
    where
        F: Fn(&mut Config),
    {
        self.change_config(mutate).await;

        self.state.emit(DaemonEvent::ConfigChanged {
            key: key.to_string(),
            value,
        });
    }

    /// Apply `mutate` to the live config and to the config file.
    ///
    /// The file gets only this change (see [`Config::update`]). The config
    /// lock is held while saving so concurrent changes cannot overwrite each
    /// other on disk. A failed save is reported and the live change kept.
    async fn change_config<F>(&self, mutate: F)
    where
        F: Fn(&mut Config),
    {
        let mut config = self.state.config.lock().await;
        mutate(&mut config);
        if let Some(path) = &self.state.config_path
            && let Err(e) = Config::update(path, &mutate)
        {
            eprintln!(
                "voicsh: could not save setting to {}: {e}\n  \
                 The change applies until the daemon restarts. Fix the file, \
                 or set it with: voicsh config set <key> <value>",
                path.display()
            );
        }
    }

    /// Start recording.
    async fn start_recording(&self) -> Response {
        let _operation = match self.try_begin_operation() {
            Some(guard) => guard,
            None => {
                return Response::Error {
                    message: "Daemon is busy".to_string(),
                };
            }
        };

        // Lock pipeline for entire operation to prevent race conditions
        let mut pipeline_guard = self.state.pipeline.lock().await;

        // Check if already recording
        if pipeline_guard.is_some() {
            return Response::Error {
                message: "Already recording".to_string(),
            };
        }

        // Get config
        let config = self.state.config.lock().await.clone();

        // Create audio source
        let audio_source = match self.create_audio_source(&config) {
            Ok(source) => source,
            Err(e) => return *e,
        };

        // Build pipeline configuration
        let pipeline_config = self.build_pipeline_config(&config);

        // Create sink
        #[cfg(feature = "portal")]
        let sink = self.create_sink(&config, self.state.portal.clone());

        #[cfg(not(feature = "portal"))]
        let sink = self.create_sink(&config);

        // Build post-processors
        let post_processors = build_post_processors(&config);

        // Reset window detection cache so a fresh session re-probes compositors
        reset_detection_cache();

        // Start pipeline
        let transcriber = self.state.transcriber.read().await.clone();
        let mut pipeline = Pipeline::new(pipeline_config);

        // Wire error correction when enabled
        if config.transcription.error_correction.enabled {
            let correction_station = self
                .build_correction_station(&config.transcription.error_correction)
                .await;
            if let Some(station) = correction_station {
                pipeline = pipeline.with_correction(station);
            }
        }

        match pipeline.start_with_post_processors(audio_source, transcriber, sink, post_processors)
        {
            Ok(handle) => {
                *pipeline_guard = Some(handle);
                self.state
                    .emit(DaemonEvent::RecordingStateChanged { recording: true });
                Response::Ok {
                    message: "Recording started".to_string(),
                }
            }
            Err(e) => Response::Error {
                message: format!("Failed to start pipeline: {}", e),
            },
        }
    }

    /// Create audio source from config.
    fn create_audio_source(&self, config: &Config) -> Result<Box<dyn AudioSource>, Box<Response>> {
        let device_name = config.audio.device.as_deref();
        match CpalAudioSource::new(device_name) {
            Ok(source) => Ok(Box::new(source)),
            Err(e) => {
                let device_info = device_name.unwrap_or("default");
                Err(Box::new(Response::Error {
                    message: format!(
                        "Failed to create audio source for device '{}': {}",
                        device_info, e
                    ),
                }))
            }
        }
    }

    /// Build pipeline configuration from config.
    fn build_pipeline_config(&self, config: &Config) -> PipelineConfig {
        // Whisper models require 16kHz sample rate
        const WHISPER_SAMPLE_RATE: u32 = 16000;

        let hallucination_filters =
            resolve_hallucination_filters(&config.transcription.hallucination_filters);
        let suspect_phrases = resolve_suspect_phrases(&config.transcription.hallucination_filters);
        PipelineConfig {
            vad: VadConfig {
                speech_threshold: config.audio.vad_threshold,
                silence_duration_ms: config.audio.silence_duration_ms,
                ..Default::default()
            },
            chunker: AdaptiveChunkerConfig::default(),
            verbosity: self.verbosity,
            auto_level: true,
            quiet: self.quiet,
            sample_rate: WHISPER_SAMPLE_RATE,
            hallucination_filters,
            suspect_phrases,
            event_tx: Some(self.state.pipeline_event_tx.clone()),
            allowed_languages: self.state.allowed_languages.clone(),
            min_confidence: self.state.min_confidence.clone(),
            ..Default::default()
        }
    }

    /// Build pipeline configuration for finite WAV file transcription.
    fn build_file_pipeline_config(&self, config: &Config) -> PipelineConfig {
        let hallucination_filters =
            resolve_hallucination_filters(&config.transcription.hallucination_filters);
        let suspect_phrases = resolve_suspect_phrases(&config.transcription.hallucination_filters);

        PipelineConfig {
            vad: VadConfig {
                speech_threshold: config.audio.vad_threshold,
                silence_duration_ms: config.audio.silence_duration_ms,
                ..Default::default()
            },
            chunker: AdaptiveChunkerConfig::default(),
            verbosity: self.verbosity,
            auto_level: false,
            quiet: true,
            sample_rate: crate::defaults::SAMPLE_RATE,
            hallucination_filters,
            suspect_phrases,
            event_tx: Some(self.state.pipeline_event_tx.clone()),
            allowed_languages: self.state.allowed_languages.clone(),
            min_confidence: self.state.min_confidence.clone(),
            ..Default::default()
        }
    }

    /// Create sink with portal support based on config.
    #[cfg(feature = "portal")]
    fn create_sink(
        &self,
        config: &Config,
        portal: Option<Arc<crate::inject::portal::PortalSession>>,
    ) -> Box<dyn crate::pipeline::sink::TextSink> {
        Box::new(InjectorSink::with_portal(
            config.injection.method.clone(),
            config.injection.paste_key.clone(),
            self.verbosity,
            portal,
            config.injection.backend.clone(),
        ))
    }

    /// Create sink without portal support.
    #[cfg(not(feature = "portal"))]
    fn create_sink(&self, config: &Config) -> Box<dyn crate::pipeline::sink::TextSink> {
        Box::new(InjectorSink::system(
            config.injection.method.clone(),
            config.injection.paste_key.clone(),
            self.verbosity,
            config.injection.backend.clone(),
        ))
    }

    /// Stop recording and return transcription.
    async fn stop_recording(&self) -> Response {
        // Check if recording
        let mut pipeline_guard = self.state.pipeline.lock().await;

        if let Some(handle) = pipeline_guard.take() {
            // Stop pipeline and get result
            let result = handle.stop();

            self.state
                .emit(DaemonEvent::RecordingStateChanged { recording: false });
            if let Some(text) = result {
                self.state.emit(DaemonEvent::Transcription {
                    text: text.clone(),
                    language: String::new(),
                    confidence: 1.0,
                    wait_ms: None,
                    token_probabilities: vec![],
                    raw_text: None,
                    text_origin: TextOrigin::default(),
                    corrector_name: None,
                });
                Response::Transcription { text }
            } else {
                Response::Ok {
                    message: "Recording stopped (no speech detected)".to_string(),
                }
            }
        } else {
            Response::Error {
                message: "Not recording".to_string(),
            }
        }
    }

    /// Cancel recording without transcription.
    async fn cancel_recording(&self) -> Response {
        // Check if recording
        let mut pipeline_guard = self.state.pipeline.lock().await;

        if let Some(handle) = pipeline_guard.take() {
            // Signal shutdown and wait for threads to finish before emitting the state change.
            handle.stop();
            self.state
                .emit(DaemonEvent::RecordingStateChanged { recording: false });
            Response::Ok {
                message: "Recording cancelled".to_string(),
            }
        } else {
            Response::Error {
                message: "Not recording".to_string(),
            }
        }
    }

    /// Toggle recording on/off.
    async fn toggle_recording(&self) -> Response {
        if self.state.is_recording().await {
            self.stop_recording().await
        } else {
            self.start_recording().await
        }
    }

    /// Get daemon status.
    async fn get_status(&self) -> Response {
        let recording = self.state.is_recording().await;
        let model_name = Some(self.state.model_name().await);
        let language = Some(self.state.language().await);
        let config = self.state.config.lock().await;
        let error_correction_enabled = config.transcription.error_correction.enabled;
        let error_correction_model = Some(config.transcription.error_correction.model.clone());
        let error_correction_backend =
            Some(format!("{:?}", config.transcription.error_correction.backend).to_lowercase());
        let dictionary_language = Some(
            config
                .transcription
                .error_correction
                .dictionary_language
                .clone(),
        );
        drop(config);

        Response::Status {
            recording,
            model_loaded: true, // Model is always loaded in daemon
            model_name,
            language,
            daemon_version: crate::version_string(),
            backend: self.state.backend.clone(),
            device: self.state.device.clone(),
            error_correction_enabled,
            error_correction_model,
            error_correction_backend,
            dictionary_language,
        }
    }

    /// Transcribe a finite WAV file using the daemon's already-loaded model.
    async fn handle_transcribe_file(&self, path: String) -> Response {
        let _operation = match self.try_begin_operation() {
            Some(guard) => guard,
            None => {
                return Response::Error {
                    message: "Daemon is busy".to_string(),
                };
            }
        };

        self.transcribe_file_once(path).await
    }

    async fn transcribe_file_once(&self, path: String) -> Response {
        if self.state.is_recording().await {
            return Response::Error {
                message: "Cannot transcribe file while recording".to_string(),
            };
        }

        let path = match Self::validate_transcribe_file_path(path) {
            Ok(path) => path,
            Err(response) => return *response,
        };

        let file = match File::open(&path) {
            Ok(file) => file,
            Err(e) => {
                return Response::Error {
                    message: format!("Failed to open '{}': {}", path, e),
                };
            }
        };

        if let Err(response) = Self::validate_opened_transcribe_file(&path, &file) {
            return *response;
        }

        let audio_source: Box<dyn AudioSource> = match WavAudioSource::from_reader(Box::new(file)) {
            Ok(source) => Box::new(source),
            Err(e) => {
                return Response::Error {
                    message: format!("Failed to read WAV '{}': {}", path, e),
                };
            }
        };

        let config = self.state.config.lock().await.clone();
        let pipeline_config = self.build_file_pipeline_config(&config);
        let post_processors = build_post_processors(&config);
        let transcriber = self.state.transcriber.read().await.clone();
        let mut pipeline = Pipeline::new(pipeline_config);

        if config.transcription.error_correction.enabled {
            let correction_station = self
                .build_correction_station(&config.transcription.error_correction)
                .await;
            if let Some(station) = correction_station {
                pipeline = pipeline.with_correction(station);
            }
        }

        let mut handle = match pipeline.start_with_post_processors(
            audio_source,
            transcriber,
            Box::new(CollectorSink::new()),
            post_processors,
        ) {
            Ok(handle) => handle,
            Err(e) => {
                return Response::Error {
                    message: format!("Failed to start file transcription: {}", e),
                };
            }
        };

        // A file pipeline ends on its own once the source is drained, so wait
        // without a deadline (long files take long) and off the async runtime.
        let finished = tokio::task::spawn_blocking(move || {
            let result = handle.wait_for_result(Duration::MAX);
            // The result was already taken, so stop() only joins the finished threads.
            handle.stop();
            result
        })
        .await;

        match finished {
            Ok(Some(text)) if !text.trim().is_empty() => Response::Transcription { text },
            Ok(_) => Response::Ok {
                message: "No speech detected".to_string(),
            },
            Err(e) => Response::Error {
                message: format!(
                    "File transcription of '{path}' stopped unexpectedly: {e}. \
                     Check the daemon log: journalctl --user -u voicsh.service"
                ),
            },
        }
    }

    fn validate_transcribe_file_path(path: String) -> Result<String, Box<Response>> {
        if path.trim().is_empty() {
            return Err(Box::new(Response::Error {
                message: "File path is empty".to_string(),
            }));
        }

        let metadata = std::fs::metadata(&path).map_err(|e| {
            Box::new(Response::Error {
                message: format!("Failed to inspect '{}': {}", path, e),
            })
        })?;

        if !metadata.is_file() {
            return Err(Box::new(Response::Error {
                message: format!("Not a regular file: '{}'", path),
            }));
        }

        if metadata.len() > MAX_TRANSCRIBE_FILE_BYTES {
            return Err(Box::new(Response::Error {
                message: format!(
                    "File '{}' is too large ({} bytes, max {} bytes)",
                    path,
                    metadata.len(),
                    MAX_TRANSCRIBE_FILE_BYTES
                ),
            }));
        }

        Ok(std::fs::canonicalize(&path)
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or(path))
    }

    fn validate_opened_transcribe_file(path: &str, file: &File) -> Result<(), Box<Response>> {
        let metadata = file.metadata().map_err(|e| {
            Box::new(Response::Error {
                message: format!("Failed to inspect opened '{}': {}", path, e),
            })
        })?;

        if !metadata.is_file() {
            return Err(Box::new(Response::Error {
                message: format!("Not a regular file: '{}'", path),
            }));
        }

        if metadata.len() > MAX_TRANSCRIBE_FILE_BYTES {
            return Err(Box::new(Response::Error {
                message: format!(
                    "File '{}' is too large ({} bytes, max {} bytes)",
                    path,
                    metadata.len(),
                    MAX_TRANSCRIBE_FILE_BYTES
                ),
            }));
        }

        Ok(())
    }

    async fn submit_transcribe_file_job(
        &self,
        path: String,
    ) -> Result<Arc<JobEntry>, Box<Response>> {
        if self.state.is_recording().await {
            return Err(Box::new(Response::Error {
                message: "Cannot transcribe file while recording".to_string(),
            }));
        }

        let path = Self::validate_transcribe_file_path(path)?;
        let entry = self
            .state
            .jobs
            .submit(path)
            .await
            .map_err(|message| Box::new(Response::Error { message }))?;

        self.spawn_transcription_worker(Arc::clone(&entry));
        Ok(entry)
    }

    fn spawn_transcription_worker(&self, entry: Arc<JobEntry>) {
        let handler = self.clone();
        let jobs = Arc::clone(&self.state.jobs);
        tokio::spawn(async move {
            let semaphore = jobs.semaphore();
            let _permit = match semaphore.acquire_owned().await {
                Ok(permit) => permit,
                Err(_) => {
                    entry
                        .set_state(
                            JobState::Failed,
                            None,
                            Some("Transcription worker stopped".to_string()),
                        )
                        .await;
                    jobs.release_active_slot(&entry);
                    jobs.prune_terminal_jobs().await;
                    return;
                }
            };

            if entry.is_cancel_requested() {
                entry
                    .set_state(JobState::Canceled, None, Some("Job canceled".to_string()))
                    .await;
                jobs.release_active_slot(&entry);
                jobs.prune_terminal_jobs().await;
                return;
            }

            entry.set_state(JobState::Running, None, None).await;

            let _operation = match handler.try_begin_operation() {
                Some(guard) => guard,
                None => {
                    entry
                        .set_state(JobState::Failed, None, Some("Daemon is busy".to_string()))
                        .await;
                    jobs.release_active_slot(&entry);
                    jobs.prune_terminal_jobs().await;
                    return;
                }
            };

            if entry.is_cancel_requested() {
                entry
                    .set_state(JobState::Canceled, None, Some("Job canceled".to_string()))
                    .await;
                jobs.release_active_slot(&entry);
                jobs.prune_terminal_jobs().await;
                return;
            }

            let path = entry.snapshot().await.path;
            match handler.transcribe_file_once(path).await {
                Response::Transcription { text } => {
                    if entry.is_cancel_requested() {
                        entry
                            .set_state(JobState::Canceled, None, Some("Job canceled".to_string()))
                            .await;
                    } else {
                        entry.set_state(JobState::Done, Some(text), None).await;
                    }
                }
                Response::Ok { message } => {
                    if entry.is_cancel_requested() {
                        entry
                            .set_state(JobState::Canceled, None, Some("Job canceled".to_string()))
                            .await;
                    } else {
                        entry
                            .set_state(JobState::Done, Some(String::new()), Some(message))
                            .await;
                    }
                }
                Response::Error { message } => {
                    entry.set_state(JobState::Failed, None, Some(message)).await;
                }
                other => {
                    entry
                        .set_state(
                            JobState::Failed,
                            None,
                            Some(format!("Unexpected transcription response: {other:?}")),
                        )
                        .await;
                }
            }

            jobs.release_active_slot(&entry);
            jobs.prune_terminal_jobs().await;
        });
    }

    async fn handle_submit_transcribe_file(&self, path: String) -> Response {
        match self.submit_transcribe_file_job(path).await {
            Ok(entry) => {
                let job = entry.snapshot().await;
                Response::JobSubmitted {
                    job_id: job.job_id,
                    status: job.state,
                }
            }
            Err(response) => *response,
        }
    }

    async fn handle_job_status(&self, job_id: String) -> Response {
        match self.state.jobs.get(&job_id).await {
            Some(entry) => Response::JobStatus {
                job: entry.snapshot().await,
            },
            None => Response::Error {
                message: format!("Unknown job id: {job_id}"),
            },
        }
    }

    async fn handle_job_result(&self, job_id: String) -> Response {
        match self.state.jobs.get(&job_id).await {
            Some(entry) => {
                let job = entry.snapshot().await;
                Response::JobResult {
                    job_id: job.job_id,
                    status: job.state,
                    text: job.text,
                    error: job.error,
                }
            }
            None => Response::Error {
                message: format!("Unknown job id: {job_id}"),
            },
        }
    }

    async fn handle_cancel_job(&self, job_id: String) -> Response {
        match self.state.jobs.cancel(&job_id).await {
            Some(job) => Response::JobStatus { job },
            None => Response::Error {
                message: format!("Unknown job id: {job_id}"),
            },
        }
    }

    async fn handle_list_jobs(&self, state: Option<JobState>) -> Response {
        Response::JobList {
            jobs: self.state.jobs.list(state).await,
        }
    }

    async fn stream_job_updates(
        &self,
        writer: &mut tokio::net::unix::OwnedWriteHalf,
        entry: Arc<JobEntry>,
        replay_current: bool,
    ) -> crate::error::Result<()> {
        let mut rx = entry.subscribe();
        if replay_current {
            let job = rx.borrow().clone();
            write_response(writer, &Response::JobUpdate { job: job.clone() }).await?;
            if job.state.is_terminal() {
                return Ok(());
            }
        } else if rx.borrow().state.is_terminal() {
            return Ok(());
        }

        // A subscriber that went away is detected by the failing heartbeat write.
        let mut heartbeat = tokio::time::interval_at(
            tokio::time::Instant::now() + JOB_HEARTBEAT_INTERVAL,
            JOB_HEARTBEAT_INTERVAL,
        );
        loop {
            tokio::select! {
                changed = rx.changed() => {
                    if changed.is_err() {
                        return Ok(());
                    }
                    let job = rx.borrow().clone();
                    write_response(writer, &Response::JobUpdate { job: job.clone() }).await?;
                    if job.state.is_terminal() {
                        return Ok(());
                    }
                    heartbeat.reset();
                }
                _ = heartbeat.tick() => {
                    let job = rx.borrow().clone();
                    write_response(writer, &Response::JobUpdate { job }).await?;
                }
            }
        }
    }

    /// Handle set language command.
    async fn handle_set_language(&self, language: String) -> Response {
        // Validate language
        use crate::pipeline::post_processor::SUPPORTED_LANGUAGES;
        if language != "auto" && !SUPPORTED_LANGUAGES.contains(&language.as_str()) {
            return Response::Error {
                message: format!(
                    "Unsupported language '{}'. Supported: auto, {}",
                    language,
                    SUPPORTED_LANGUAGES.join(", ")
                ),
            };
        }

        // Compute new allowed_languages list
        let new_langs = if language == "auto" {
            Vec::new()
        } else {
            vec![language.clone()]
        };

        // Update config (live for the next recording, and saved to the file)
        let lang = language.clone();
        let allowed = new_langs.clone();
        self.update_config("language", language, move |cfg| {
            cfg.stt.language = lang.clone();
            cfg.stt.allowed_languages = allowed.clone();
        })
        .await;

        // Update shared Arc (for live pipeline if recording).
        // This is the write side: if we panic here while holding the lock, the read side
        // in TranscriberStation recovers via `unwrap_or_else(|e| e.into_inner())`. We
        // still propagate loudly on the write side so operator errors surface immediately.
        #[allow(clippy::expect_used)]
        {
            *self
                .state
                .allowed_languages
                .write()
                .expect("allowed_languages RwLock poisoned") = new_langs;
        }

        Response::Ok {
            message: "Language updated".to_string(),
        }
    }

    /// Handle list languages command.
    async fn handle_list_languages(&self) -> Response {
        use crate::pipeline::post_processor::SUPPORTED_LANGUAGES;

        let current = self.state.language().await;
        let mut languages = vec!["auto".to_string()];
        languages.extend(SUPPORTED_LANGUAGES.iter().map(|s| s.to_string()));

        Response::Languages { languages, current }
    }

    /// Handle set model command.
    #[cfg(feature = "whisper")]
    async fn handle_set_model(&self, model: String) -> Response {
        use crate::models::catalog::get_model;
        use crate::models::download::{download_model_with_callback, is_model_installed};

        // Validate model exists in catalog
        if get_model(&model).is_none() {
            return Response::Error {
                message: format!("Unknown model '{}'", model),
            };
        }

        // Emit checking event
        self.state.emit(DaemonEvent::ModelLoading {
            model: model.clone(),
            progress: "checking".to_string(),
        });

        // Check if installed, download if needed
        if !is_model_installed(&model) {
            self.state.emit(DaemonEvent::ModelLoading {
                model: model.clone(),
                progress: "downloading".to_string(),
            });

            let on_progress = self.download_progress_emitter(&model);
            if let Err(e) = download_model_with_callback(&model, true, Some(on_progress)).await {
                let error_msg = download_failed_message(&model, &e);
                self.state.emit(DaemonEvent::ModelLoadFailed {
                    model: model.clone(),
                    error: error_msg.clone(),
                });
                return Response::Error { message: error_msg };
            }
        }

        // Emit loading event
        self.state.emit(DaemonEvent::ModelLoading {
            model: model.clone(),
            progress: "loading".to_string(),
        });

        // Create new transcriber with modified config
        let mut new_config = self.state.config.lock().await.clone();
        new_config.stt.model = model.clone();

        match crate::daemon::create_transcriber(&new_config, true, self.verbosity, false).await {
            Ok(new_transcriber) => {
                // Swap transcriber — safe during recording because the pipeline
                // holds its own Arc clone (taken at start_recording). The old model
                // stays alive via refcount until the pipeline finishes.
                *self.state.transcriber.write().await = new_transcriber;

                self.change_config(|cfg| cfg.stt.model = model.clone())
                    .await;

                // Emit success events
                self.state.emit(DaemonEvent::ModelLoaded {
                    model: model.clone(),
                });
                self.state.emit(DaemonEvent::ConfigChanged {
                    key: "model".to_string(),
                    value: model,
                });

                Response::Ok {
                    message: "Model loaded".to_string(),
                }
            }
            Err(e) => {
                let error_msg = format!(
                    "Failed to load model {model}: {e}\n\
                     Pick another model, or reinstall it: voicsh models install {model}"
                );
                self.state.emit(DaemonEvent::ModelLoadFailed {
                    model: model.clone(),
                    error: error_msg.clone(),
                });
                Response::Error { message: error_msg }
            }
        }
    }

    /// Progress callback for downloading `model` that emits
    /// [`DaemonEvent::ModelDownloadProgress`] only when the whole percent
    /// changes, so a multi-GB download yields about a hundred events instead
    /// of one per received chunk.
    #[cfg(feature = "whisper")]
    fn download_progress_emitter(&self, model: &str) -> crate::models::download::ProgressCallback {
        use std::sync::atomic::AtomicU8;

        /// No percent emitted yet; real percents never exceed 100.
        const NONE_EMITTED: u8 = u8::MAX;
        let last_percent = AtomicU8::new(NONE_EMITTED);
        let state = Arc::clone(&self.state);
        let model = model.to_string();
        Arc::new(move |progress| {
            let percent = progress.percent();
            if last_percent.swap(percent, Ordering::Relaxed) == percent {
                return;
            }
            state.emit(DaemonEvent::ModelDownloadProgress {
                model: model.clone(),
                downloaded_bytes: progress.downloaded_bytes,
                total_bytes: progress.total_bytes,
                percent,
            });
        })
    }

    /// Handle set model command (when whisper feature is disabled).
    #[cfg(not(feature = "whisper"))]
    async fn handle_set_model(&self, _model: String) -> Response {
        Response::Error {
            message: "Model switching requires the whisper feature".to_string(),
        }
    }

    /// Handle set error correction command.
    async fn handle_set_error_correction(&self, enabled: bool) -> Response {
        self.update_config("error_correction", enabled.to_string(), |cfg| {
            cfg.transcription.error_correction.enabled = enabled;
        })
        .await;

        Response::Ok {
            message: if enabled {
                "Error correction enabled".to_string()
            } else {
                "Error correction disabled".to_string()
            },
        }
    }

    /// Handle set correction model command.
    async fn handle_set_correction_model(&self, model: String) -> Response {
        use crate::config::CorrectionBackend;
        use crate::models::correction_catalog::get_correction_model;

        let config = self.state.config.lock().await;
        if config.transcription.error_correction.backend == CorrectionBackend::Symspell {
            drop(config);
            return Response::Error {
                message: "Cannot set correction model: current backend is symspell (only T5 backend supports model selection)".to_string(),
            };
        }
        drop(config);

        if get_correction_model(&model).is_none() {
            return Response::Error {
                message: format!(
                    "Unknown correction model '{}'. Use list-correction-models to see available models.",
                    model
                ),
            };
        }

        let m = model.clone();
        self.update_config("correction_model", model, move |cfg| {
            cfg.transcription.error_correction.model = m.clone();
        })
        .await;

        Response::Ok {
            message: "Correction model updated".to_string(),
        }
    }

    /// Handle list correction models command.
    async fn handle_list_correction_models(&self) -> Response {
        use crate::ipc::protocol::CorrectionModelInfoResponse;
        use crate::models::correction_catalog::list_correction_models;

        let config = self.state.config.lock().await;
        let current = config.transcription.error_correction.model.clone();
        let enabled = config.transcription.error_correction.enabled;
        let backend = &config.transcription.error_correction.backend;
        let supported = correction_backend_compiled(backend);
        let backend = format!("{backend:?}").to_lowercase();
        drop(config);

        let models: Vec<CorrectionModelInfoResponse> =
            list_correction_models().iter().map(Into::into).collect();

        Response::CorrectionModels {
            models,
            current,
            enabled,
            backend: Some(backend),
            supported,
        }
    }

    /// Build correction station, dispatching to the configured backend.
    async fn build_correction_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        use crate::config::CorrectionBackend;
        match ec_config.backend {
            CorrectionBackend::Symspell => self.build_symspell_station(ec_config).await,
            CorrectionBackend::T5 => self.build_t5_station(ec_config),
            CorrectionBackend::Hybrid => self.build_hybrid_station(ec_config).await,
        }
    }

    #[cfg(feature = "symspell")]
    async fn build_symspell_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        use crate::correction::symspell::SymSpellCorrector;
        use crate::dictionary::{get_dictionary, has_dictionary};
        use crate::models::download::{
            dictionary_path, download_dictionary, is_dictionary_installed,
        };

        // Resolve language: "auto" → check STT language, fall back to "en"
        let stt_lang = self.state.language().await;
        let lang = if ec_config.dictionary_language == "auto" {
            if has_dictionary(&stt_lang) {
                stt_lang.clone()
            } else {
                "en".to_string()
            }
        } else {
            ec_config.dictionary_language.clone()
        };

        // Validate dictionary exists in catalog
        if get_dictionary(&lang).is_none() {
            eprintln!(
                "voicsh: no SymSpell dictionary for language '{}', skipping correction",
                lang
            );
            return None;
        }

        // Auto-download if needed
        if !is_dictionary_installed(&lang) {
            eprintln!("Downloading SymSpell dictionary for '{}'...", lang);
            if let Err(e) = download_dictionary(&lang, true).await {
                eprintln!("voicsh: failed to download dictionary for '{}': {e}", lang);
                return None;
            }
        }

        let path = dictionary_path(&lang);
        match SymSpellCorrector::from_file(&path, &lang) {
            Ok(corrector) => {
                eprintln!(
                    "SymSpell correction active (language: {}, threshold {:.0}%)",
                    lang,
                    ec_config.confidence_threshold * 100.0
                );
                Some(crate::correction::station::CorrectionStation::new(
                    Box::new(corrector),
                    ec_config.clone(),
                ))
            }
            Err(e) => {
                eprintln!("voicsh: failed to load SymSpell dictionary: {e}");
                None
            }
        }
    }

    #[cfg(not(feature = "symspell"))]
    async fn build_symspell_station(
        &self,
        _ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        eprintln!("voicsh: symspell correction requested but 'symspell' feature not compiled in");
        None
    }

    #[cfg(feature = "error-correction")]
    fn build_t5_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        use crate::correction::candle_t5::CandleT5Corrector;
        use crate::models::correction_catalog::get_correction_model;

        let model_info = match get_correction_model(&ec_config.model) {
            Some(info) => info,
            None => {
                eprintln!(
                    "voicsh: unknown correction model '{}', skipping",
                    ec_config.model
                );
                return None;
            }
        };
        eprintln!(
            "Loading correction model '{}'... (downloads ~{} MB on first use)",
            ec_config.model, model_info.size_mb
        );
        match CandleT5Corrector::load(model_info) {
            Ok(corrector) => {
                eprintln!(
                    "Error correction active: {} (threshold {:.0}%)",
                    ec_config.model,
                    ec_config.confidence_threshold * 100.0
                );
                Some(crate::correction::station::CorrectionStation::new(
                    Box::new(corrector),
                    ec_config.clone(),
                ))
            }
            Err(e) => {
                eprintln!("voicsh: failed to load correction model: {e}");
                None
            }
        }
    }

    #[cfg(not(feature = "error-correction"))]
    fn build_t5_station(
        &self,
        _ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        eprintln!("voicsh: T5 correction requested but 'error-correction' feature not compiled in");
        None
    }

    #[cfg(all(feature = "error-correction", feature = "symspell"))]
    async fn build_hybrid_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        use crate::correction::candle_t5::CandleT5Corrector;
        use crate::correction::corrector::Corrector;
        use crate::correction::hybrid::HybridCorrector;
        use crate::correction::symspell::SymSpellCorrector;
        use crate::dictionary::list_dictionaries;
        use crate::models::correction_catalog::get_correction_model;
        use crate::models::download::{
            dictionary_path, download_dictionary, is_dictionary_installed,
        };

        let mut t5_corrector: Option<Box<dyn Corrector>> = None;

        if let Some(model_info) = get_correction_model(&ec_config.model) {
            eprintln!(
                "Loading T5 correction model '{}'... (downloads ~{} MB on first use)",
                ec_config.model, model_info.size_mb
            );
            match CandleT5Corrector::load(model_info) {
                Ok(c) => t5_corrector = Some(Box::new(c)),
                Err(e) => eprintln!("voicsh: failed to load T5 model: {e}"),
            }
        } else {
            eprintln!(
                "voicsh: unknown T5 model '{}', skipping neural correction",
                ec_config.model
            );
        }

        let mut symspell_correctors: std::collections::HashMap<String, Box<dyn Corrector>> =
            std::collections::HashMap::new();

        for dict in list_dictionaries() {
            let lang = dict.language;

            let whitelisted = ec_config.symspell_languages.iter().any(|l| l == lang);
            if !whitelisted && !ec_config.symspell_languages.is_empty() {
                continue;
            }

            if !is_dictionary_installed(lang) {
                eprintln!("Downloading SymSpell dictionary for '{}'...", lang);
                if download_dictionary(lang, true).await.is_err() {
                    eprintln!("voicsh: failed to download dictionary: {}", lang);
                    continue;
                }
            }

            let path = dictionary_path(lang);
            match SymSpellCorrector::from_file(&path, lang) {
                Ok(c) => {
                    symspell_correctors.insert(lang.to_string(), Box::new(c) as Box<dyn Corrector>);
                    eprintln!("SymSpell loaded: {} ({})", lang, dict.display_name);
                }
                Err(e) => eprintln!("voicsh: failed to load SymSpell for {}: {}", lang, e),
            }
        }

        if t5_corrector.is_none() && symspell_correctors.is_empty() {
            eprintln!("voicsh: no correction backends available, skipping error correction");
            return None;
        }

        let mut backend_list = Vec::new();
        if t5_corrector.is_some() {
            backend_list.push("T5".to_string());
        }
        if !symspell_correctors.is_empty() {
            backend_list.push(format!("SymSpell ({} langs)", symspell_correctors.len()));
        }

        eprintln!(
            "Hybrid correction active: {} (threshold {:.0}%)",
            backend_list.join(", "),
            ec_config.confidence_threshold * 100.0
        );

        let hybrid = HybridCorrector::new(
            t5_corrector,
            symspell_correctors,
            ec_config.symspell_languages.clone(),
        );
        Some(crate::correction::station::CorrectionStation::new(
            Box::new(hybrid),
            ec_config.clone(),
        ))
    }

    #[cfg(all(feature = "error-correction", not(feature = "symspell")))]
    async fn build_hybrid_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        eprintln!(
            "voicsh: hybrid mode requested but 'symspell' feature not compiled in, falling back to T5"
        );
        self.build_t5_station(ec_config)
    }

    #[cfg(all(not(feature = "error-correction"), feature = "symspell"))]
    async fn build_hybrid_station(
        &self,
        ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        eprintln!(
            "voicsh: hybrid mode requested but 'error-correction' feature not compiled in, loading SymSpell dictionaries"
        );
        use crate::correction::corrector::Corrector;
        use crate::correction::hybrid::HybridCorrector;
        use crate::correction::symspell::SymSpellCorrector;
        use crate::dictionary::list_dictionaries;
        use crate::models::download::{
            dictionary_path, download_dictionary, is_dictionary_installed,
        };

        let mut symspell_correctors: std::collections::HashMap<String, Box<dyn Corrector>> =
            std::collections::HashMap::new();

        for dict in list_dictionaries() {
            let lang = dict.language;

            let whitelisted = ec_config.symspell_languages.iter().any(|l| l == lang);
            if !whitelisted && !ec_config.symspell_languages.is_empty() {
                continue;
            }

            if !is_dictionary_installed(lang) {
                eprintln!("Downloading SymSpell dictionary for '{}'...", lang);
                if download_dictionary(lang, true).await.is_err() {
                    eprintln!("voicsh: failed to download dictionary: {}", lang);
                    continue;
                }
            }

            let path = dictionary_path(lang);
            match SymSpellCorrector::from_file(&path, lang) {
                Ok(c) => {
                    symspell_correctors.insert(lang.to_string(), Box::new(c) as Box<dyn Corrector>);
                    eprintln!("SymSpell loaded: {} ({})", lang, dict.display_name);
                }
                Err(e) => eprintln!("voicsh: failed to load SymSpell for {}: {}", lang, e),
            }
        }

        if symspell_correctors.is_empty() {
            eprintln!("voicsh: no SymSpell dictionaries available, skipping error correction");
            return None;
        }

        eprintln!(
            "Hybrid correction active: SymSpell ({} langs) (threshold {:.0}%)",
            symspell_correctors.len(),
            ec_config.confidence_threshold * 100.0
        );

        let hybrid =
            HybridCorrector::new(symspell_correctors, ec_config.symspell_languages.clone());
        Some(crate::correction::station::CorrectionStation::new(
            Box::new(hybrid),
            ec_config.clone(),
        ))
    }

    #[cfg(not(any(feature = "error-correction", feature = "symspell")))]
    async fn build_hybrid_station(
        &self,
        _ec_config: &crate::config::ErrorCorrectionConfig,
    ) -> Option<crate::correction::station::CorrectionStation> {
        eprintln!(
            "voicsh: hybrid correction requested but neither 'error-correction' nor 'symspell' features compiled in"
        );
        None
    }

    /// Handle list models command.
    async fn handle_list_models(&self) -> Response {
        use crate::ipc::protocol::ModelInfoResponse;
        use crate::models::catalog::list_models;
        use crate::models::download::is_model_installed;

        let current = self.state.model_name().await;
        let catalog = list_models();

        let models: Vec<ModelInfoResponse> = catalog
            .iter()
            .map(|model_info| ModelInfoResponse {
                name: model_info.name.to_string(),
                size_mb: model_info.size_mb,
                english_only: model_info.english_only,
                installed: is_model_installed(model_info.name),
                quantized: model_info.quantized,
            })
            .collect();

        Response::Models { models, current }
    }
}

#[async_trait::async_trait]
impl CommandHandler for DaemonCommandHandler {
    async fn handle(&self, command: Command) -> Response {
        match command {
            Command::Start => self.start_recording().await,
            Command::Stop => self.stop_recording().await,
            Command::Cancel => self.cancel_recording().await,
            Command::Toggle => self.toggle_recording().await,
            Command::Status => self.get_status().await,
            Command::Shutdown => {
                // Shutdown is handled by stopping the IPC server
                // Just return Ok here
                Response::Ok {
                    message: "Daemon shutdown initiated".to_string(),
                }
            }
            Command::Follow => {
                // Follow is handled separately via streaming, not request-response
                Response::Error {
                    message: "Follow command not supported via request-response handler"
                        .to_string(),
                }
            }
            Command::TranscribeFile { path } => self.handle_transcribe_file(path).await,
            Command::SubmitTranscribeFile {
                path,
                subscribe: false,
            } => self.handle_submit_transcribe_file(path).await,
            Command::SubmitTranscribeFile {
                subscribe: true, ..
            } => Response::Error {
                message: "SubmitTranscribeFile with subscribe=true requires streaming".to_string(),
            },
            Command::JobStatus { job_id } => self.handle_job_status(job_id).await,
            Command::JobResult { job_id } => self.handle_job_result(job_id).await,
            Command::JobSubscribe { .. } => Response::Error {
                message: "JobSubscribe requires streaming".to_string(),
            },
            Command::CancelJob { job_id } => self.handle_cancel_job(job_id).await,
            Command::ListJobs { state } => self.handle_list_jobs(state).await,
            Command::SetLanguage { language } => self.handle_set_language(language).await,
            Command::ListLanguages => self.handle_list_languages().await,
            Command::SetModel { model } => self.handle_set_model(model).await,
            Command::ListModels => self.handle_list_models().await,
            Command::SetErrorCorrection { enabled } => {
                self.handle_set_error_correction(enabled).await
            }
            Command::SetCorrectionModel { model } => self.handle_set_correction_model(model).await,
            Command::ListCorrectionModels => self.handle_list_correction_models().await,
        }
    }

    fn subscribe(&self) -> Option<tokio::sync::broadcast::Receiver<DaemonEvent>> {
        Some(self.state.subscribe())
    }

    async fn handle_stream(
        &self,
        command: Command,
        writer: &mut tokio::net::unix::OwnedWriteHalf,
    ) -> Option<crate::error::Result<()>> {
        match command {
            Command::SubmitTranscribeFile {
                path,
                subscribe: true,
            } => Some(
                async {
                    match self.submit_transcribe_file_job(path).await {
                        Ok(entry) => self.stream_job_updates(writer, entry, true).await,
                        Err(response) => write_response(writer, &response).await,
                    }
                }
                .await,
            ),
            Command::JobSubscribe {
                job_id,
                replay_current,
            } => Some(
                async {
                    match self.state.jobs.get(&job_id).await {
                        Some(entry) => self.stream_job_updates(writer, entry, replay_current).await,
                        None => {
                            write_response(
                                writer,
                                &Response::Error {
                                    message: format!("Unknown job id: {job_id}"),
                                },
                            )
                            .await
                        }
                    }
                }
                .await,
            ),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::stt::transcriber::MockTranscriber;

    fn create_test_handler() -> DaemonCommandHandler {
        let config = Config::default();
        create_test_handler_with_config(config)
    }

    fn create_test_handler_with_config(config: Config) -> DaemonCommandHandler {
        let transcriber: Arc<dyn crate::stt::transcriber::Transcriber> =
            Arc::new(MockTranscriber::new("mock-test-model"));
        create_test_handler_with_config_and_transcriber(config, transcriber)
    }

    fn create_test_handler_with_config_and_transcriber(
        config: Config,
        transcriber: Arc<dyn crate::stt::transcriber::Transcriber>,
    ) -> DaemonCommandHandler {
        let state = DaemonState::new(
            config,
            transcriber,
            #[cfg(feature = "portal")]
            None,
        );
        DaemonCommandHandler::new(state, true, 0)
    }

    fn create_file_test_handler() -> DaemonCommandHandler {
        let mut config = Config::default();
        config.transcription.error_correction.enabled = false;
        create_test_handler_with_config(config)
    }

    fn create_file_test_handler_with_transcriber(
        transcriber: MockTranscriber,
    ) -> DaemonCommandHandler {
        let mut config = Config::default();
        config.transcription.error_correction.enabled = false;
        create_test_handler_with_config_and_transcriber(config, Arc::new(transcriber))
    }

    fn fixture_wav_path() -> String {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/quick_brown_fox.wav")
            .to_string_lossy()
            .into_owned()
    }

    fn write_silence_wav(path: &std::path::Path) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: crate::defaults::SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).expect("create silence WAV");
        for _ in 0..crate::defaults::SAMPLE_RATE {
            writer.write_sample(0i16).expect("write silence sample");
        }
        writer.finalize().expect("finalize silence WAV");
    }

    fn submitted_job_id(response: Response) -> String {
        match response {
            Response::JobSubmitted { job_id, .. } => job_id,
            _ => panic!("Expected submitted job response, got: {:?}", response),
        }
    }

    async fn wait_for_terminal_job(
        handler: &DaemonCommandHandler,
        job_id: &str,
    ) -> crate::ipc::protocol::JobInfo {
        for _ in 0..100 {
            match handler
                .handle(Command::JobStatus {
                    job_id: job_id.to_string(),
                })
                .await
            {
                Response::JobStatus { job } if job.state.is_terminal() => return job,
                Response::JobStatus { .. } => {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                response => panic!("Expected job status, got: {:?}", response),
            }
        }
        panic!("job {job_id} did not reach terminal state");
    }

    #[tokio::test]
    async fn test_handler_status() {
        let handler = create_test_handler();
        let response = handler.handle(Command::Status).await;

        match response {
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
                assert!(!recording, "Should not be recording initially");
                assert!(model_loaded, "Model should be loaded");
                assert_eq!(
                    model_name,
                    Some("base".to_string()),
                    "Model name should be 'base' from default config"
                );
                assert_eq!(
                    language,
                    Some("system".to_string()),
                    "Language should be the unresolved 'system' default"
                );
                assert!(!daemon_version.is_empty(), "Version should not be empty");
                assert!(!backend.is_empty(), "Backend should not be empty");
                // device may be None in test environment
                let _ = device;
                assert_eq!(
                    error_correction_enabled,
                    cfg!(any(feature = "symspell", feature = "error-correction")),
                    "Error correction defaults to on only when a backend is compiled in"
                );
                assert_eq!(
                    error_correction_model,
                    Some("flan-t5-base".to_string()),
                    "Default correction model should be flan-t5-base"
                );
                assert_eq!(
                    error_correction_backend,
                    Some("hybrid".to_string()),
                    "Default correction backend should be hybrid"
                );
                assert_eq!(
                    dictionary_language,
                    Some("auto".to_string()),
                    "Default dictionary language should be auto"
                );
            }
            _ => panic!("Expected Status response"),
        }
    }

    #[tokio::test]
    async fn test_handler_stop_when_not_recording() {
        let handler = create_test_handler();
        let response = handler.handle(Command::Stop).await;

        match response {
            Response::Error { message } => {
                assert_eq!(message, "Not recording");
            }
            _ => panic!("Expected Error response when not recording"),
        }
    }

    #[tokio::test]
    async fn test_handler_transcribe_file_missing_file_returns_error() {
        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::TranscribeFile {
                path: "/definitely/missing/voice.wav".to_string(),
            })
            .await;

        match response {
            Response::Error { message } => {
                assert!(message.contains("Failed to inspect"));
                assert!(message.contains("/definitely/missing/voice.wav"));
            }
            _ => panic!(
                "Expected Error response for missing file, got: {:?}",
                response
            ),
        }
    }

    #[tokio::test]
    async fn test_handler_transcribe_file_wav_returns_transcription() {
        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::TranscribeFile {
                path: fixture_wav_path(),
            })
            .await;

        match response {
            Response::Transcription { text } => {
                assert!(
                    text.contains("mock transcription"),
                    "expected mock transcription, got: '{}'",
                    text
                );
            }
            _ => panic!("Expected Transcription response, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_handler_transcribe_file_no_speech_returns_ok() {
        let temp_dir = tempfile::TempDir::new().expect("temp dir");
        let wav_path = temp_dir.path().join("silence.wav");
        write_silence_wav(&wav_path);

        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::TranscribeFile {
                path: wav_path.to_string_lossy().into_owned(),
            })
            .await;

        assert_eq!(
            response,
            Response::Ok {
                message: "No speech detected".to_string()
            }
        );
    }

    #[tokio::test]
    async fn test_handler_transcribe_file_rejects_oversized_file_before_parsing() {
        let temp_dir = tempfile::TempDir::new().expect("temp dir");
        let wav_path = temp_dir.path().join("too-large.wav");
        let file = File::create(&wav_path).expect("create sparse file");
        file.set_len(MAX_TRANSCRIBE_FILE_BYTES + 1)
            .expect("size sparse file");

        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::TranscribeFile {
                path: wav_path.to_string_lossy().into_owned(),
            })
            .await;

        match response {
            Response::Error { message } => {
                assert!(message.contains("too large"));
                assert!(message.contains(&MAX_TRANSCRIBE_FILE_BYTES.to_string()));
            }
            _ => panic!("Expected oversized-file error, got: {:?}", response),
        }

        let response = handler
            .handle(Command::TranscribeFile {
                path: fixture_wav_path(),
            })
            .await;
        assert!(
            matches!(response, Response::Transcription { .. }),
            "operation guard should be released after oversized-file error, got: {:?}",
            response
        );
    }

    #[test]
    fn test_validate_opened_transcribe_file_rejects_oversized_file() {
        let temp_dir = tempfile::TempDir::new().expect("temp dir");
        let wav_path = temp_dir.path().join("too-large-open.wav");
        let file = File::create(&wav_path).expect("create sparse file");
        file.set_len(MAX_TRANSCRIBE_FILE_BYTES + 1)
            .expect("size sparse file");

        let response = DaemonCommandHandler::validate_opened_transcribe_file(
            &wav_path.to_string_lossy(),
            &file,
        )
        .expect_err("opened oversized file should be rejected");

        match *response {
            Response::Error { message } => assert!(message.contains("too large")),
            _ => panic!("Expected oversized-file error, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_handler_transcribe_file_rejects_when_daemon_is_busy() {
        let handler = create_file_test_handler();
        handler
            .state
            .operation_busy
            .store(true, std::sync::atomic::Ordering::Release);

        let response = handler
            .handle(Command::TranscribeFile {
                path: fixture_wav_path(),
            })
            .await;

        handler
            .state
            .operation_busy
            .store(false, std::sync::atomic::Ordering::Release);

        match response {
            Response::Error { message } => assert_eq!(message, "Daemon is busy"),
            _ => panic!("Expected busy error, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_handler_submit_transcribe_file_returns_job_and_status() {
        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::SubmitTranscribeFile {
                path: fixture_wav_path(),
                subscribe: false,
            })
            .await;

        let job_id = match response {
            Response::JobSubmitted {
                job_id,
                status: JobState::Queued,
            } => job_id,
            _ => panic!("Expected queued job submission, got: {:?}", response),
        };

        let final_job = wait_for_terminal_job(&handler, &job_id).await;
        assert_eq!(final_job.state, JobState::Done);
        assert_eq!(final_job.text.as_deref(), Some("mock transcription"));

        let response = handler
            .handle(Command::JobResult {
                job_id: job_id.clone(),
            })
            .await;
        match response {
            Response::JobResult { status, text, .. } => {
                assert_eq!(status, JobState::Done);
                assert_eq!(text.as_deref(), Some("mock transcription"));
            }
            _ => panic!("Expected job result, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_handler_submit_transcribe_file_rejects_missing_file_before_queueing() {
        let handler = create_file_test_handler();
        let response = handler
            .handle(Command::SubmitTranscribeFile {
                path: "/definitely/missing/voice.wav".to_string(),
                subscribe: false,
            })
            .await;

        match response {
            Response::Error { message } => assert!(message.contains("Failed to inspect")),
            _ => panic!("Expected missing-file error, got: {:?}", response),
        }

        let response = handler.handle(Command::ListJobs { state: None }).await;
        match response {
            Response::JobList { jobs } => assert!(jobs.is_empty()),
            _ => panic!("Expected empty job list, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_handler_cancel_queued_job_is_observable() {
        let handler = create_file_test_handler_with_transcriber(
            crate::stt::transcriber::MockTranscriber::new("mock")
                .with_delay(Duration::from_millis(50))
                .with_response("slow"),
        );

        let first = submitted_job_id(
            handler
                .handle(Command::SubmitTranscribeFile {
                    path: fixture_wav_path(),
                    subscribe: false,
                })
                .await,
        );
        let second = submitted_job_id(
            handler
                .handle(Command::SubmitTranscribeFile {
                    path: fixture_wav_path(),
                    subscribe: false,
                })
                .await,
        );

        let response = handler
            .handle(Command::CancelJob {
                job_id: second.clone(),
            })
            .await;
        match response {
            Response::JobStatus { job } => assert_eq!(job.state, JobState::Canceled),
            _ => panic!("Expected canceled job status, got: {:?}", response),
        }

        assert_eq!(
            wait_for_terminal_job(&handler, &second).await.state,
            JobState::Canceled
        );
        assert_eq!(
            wait_for_terminal_job(&handler, &first).await.state,
            JobState::Done
        );
    }

    #[tokio::test]
    async fn test_handler_job_subscribe_without_replay_closes_for_terminal_job() {
        let handler = create_file_test_handler();
        let job_id = submitted_job_id(
            handler
                .handle(Command::SubmitTranscribeFile {
                    path: fixture_wav_path(),
                    subscribe: false,
                })
                .await,
        );
        let final_job = wait_for_terminal_job(&handler, &job_id).await;
        assert_eq!(final_job.state, JobState::Done);

        let (_client, server) = tokio::net::UnixStream::pair().expect("unix stream pair");
        let (_reader, mut writer) = server.into_split();
        let result = tokio::time::timeout(
            Duration::from_millis(100),
            CommandHandler::handle_stream(
                &handler,
                Command::JobSubscribe {
                    job_id,
                    replay_current: false,
                },
                &mut writer,
            ),
        )
        .await
        .expect("terminal subscription should close immediately");

        assert!(matches!(result, Some(Ok(()))));
    }

    #[tokio::test(start_paused = true)]
    async fn test_job_stream_repeats_current_state_every_heartbeat_until_terminal() {
        use tokio::io::AsyncBufReadExt;

        let handler = create_file_test_handler();
        // Submitted without a worker, so the job stays queued until the test finishes it.
        let entry = handler
            .state
            .jobs
            .submit(fixture_wav_path())
            .await
            .expect("submit job");
        let (client, server) = tokio::net::UnixStream::pair().expect("unix stream pair");
        let (_server_reader, mut writer) = server.into_split();
        let stream_handler = handler.clone();
        let stream_entry = Arc::clone(&entry);
        let stream = tokio::spawn(async move {
            stream_handler
                .stream_job_updates(&mut writer, stream_entry, true)
                .await
        });

        let mut lines = tokio::io::BufReader::new(client).lines();
        let started = tokio::time::Instant::now();
        let mut next_update = async || {
            let line = lines.next_line().await.expect("read").expect("line");
            match Response::from_json(&line).expect("json") {
                Response::JobUpdate { job } => (started.elapsed(), job.state, job.text),
                other => panic!("expected job_update, got {other:?}"),
            }
        };

        assert_eq!(
            next_update().await,
            (Duration::ZERO, JobState::Queued, None)
        );
        assert_eq!(
            next_update().await,
            (JOB_HEARTBEAT_INTERVAL, JobState::Queued, None)
        );
        assert_eq!(
            next_update().await,
            (2 * JOB_HEARTBEAT_INTERVAL, JobState::Queued, None)
        );

        entry
            .set_state(JobState::Done, Some("finished".to_string()), None)
            .await;

        assert_eq!(
            next_update().await,
            (
                2 * JOB_HEARTBEAT_INTERVAL,
                JobState::Done,
                Some("finished".to_string())
            )
        );
        stream
            .await
            .expect("stream task")
            .expect("stream ends cleanly after the terminal update");
        assert_eq!(lines.next_line().await.expect("read"), None);
    }

    #[tokio::test]
    async fn test_file_pipeline_config_matches_pipe_mode_contract() {
        let handler = create_file_test_handler();
        let config = Config::default();
        let pipeline_config = handler.build_file_pipeline_config(&config);

        assert!(
            !pipeline_config.auto_level,
            "file input should not use microphone auto-leveling"
        );
        assert!(
            pipeline_config.quiet,
            "file input should not render a meter"
        );
        assert_eq!(pipeline_config.sample_rate, crate::defaults::SAMPLE_RATE);
        assert!(pipeline_config.event_tx.is_some());
    }

    #[tokio::test]
    async fn test_handler_cancel_when_not_recording() {
        let handler = create_test_handler();
        let response = handler.handle(Command::Cancel).await;

        match response {
            Response::Error { message } => {
                assert_eq!(message, "Not recording");
            }
            _ => panic!("Expected Error response when not recording"),
        }
    }

    #[tokio::test]
    async fn test_handler_shutdown() {
        let handler = create_test_handler();
        let response = handler.handle(Command::Shutdown).await;

        assert_eq!(
            response,
            Response::Ok {
                message: "Daemon shutdown initiated".to_string()
            }
        );
    }

    #[tokio::test]
    async fn test_get_status() {
        let handler = create_test_handler();
        let response = handler.get_status().await;

        match response {
            Response::Status {
                recording,
                model_loaded,
                model_name,
                language,
                daemon_version,
                backend,
                error_correction_enabled,
                error_correction_model,
                error_correction_backend,
                dictionary_language,
                ..
            } => {
                assert!(!recording);
                assert!(model_loaded);
                assert_eq!(
                    model_name,
                    Some("base".to_string()),
                    "Model name should be 'base' from default config"
                );
                assert_eq!(
                    language,
                    Some("system".to_string()),
                    "Language should be the unresolved 'system' default"
                );
                assert!(!daemon_version.is_empty(), "Version should not be empty");
                assert!(!backend.is_empty(), "Backend should not be empty");
                assert_eq!(
                    error_correction_enabled,
                    cfg!(any(feature = "symspell", feature = "error-correction"))
                );
                assert_eq!(error_correction_model, Some("flan-t5-base".to_string()));
                assert_eq!(error_correction_backend, Some("hybrid".to_string()));
                assert_eq!(dictionary_language, Some("auto".to_string()));
            }
            _ => panic!("Expected Status response"),
        }
    }

    #[tokio::test]
    async fn test_cancel_recording() {
        let handler = create_test_handler();
        // Try to cancel when not recording
        let response = handler.cancel_recording().await;

        match response {
            Response::Error { message } => {
                assert_eq!(message, "Not recording");
            }
            _ => panic!("Expected Error response"),
        }
    }

    #[tokio::test]
    async fn test_state_not_recording_initially() {
        let handler = create_test_handler();
        assert!(!handler.state.is_recording().await);
    }

    #[tokio::test]
    async fn test_handler_implements_command_handler_trait() {
        let handler = create_test_handler();

        // Test Status command
        let response = handler.handle(Command::Status).await;
        match response {
            Response::Status {
                recording,
                model_loaded,
                model_name,
                language,
                daemon_version,
                backend,
                ..
            } => {
                assert!(!recording, "Should not be recording initially");
                assert!(model_loaded, "Model should be loaded");
                assert_eq!(
                    model_name,
                    Some("base".to_string()),
                    "Model name should be 'base' from default config"
                );
                assert_eq!(
                    language,
                    Some("system".to_string()),
                    "Language should be the unresolved 'system' default"
                );
                assert!(!daemon_version.is_empty(), "Version should not be empty");
                assert!(!backend.is_empty(), "Backend should not be empty");
            }
            _ => panic!("Expected Status response, got: {:?}", response),
        }

        // Test Start command (may fail in test env due to no audio device)
        let start_response = handler.handle(Command::Start).await;
        let start_succeeded = matches!(start_response, Response::Ok { .. });
        match start_response {
            Response::Ok { .. } => {}    // start_recording succeeded
            Response::Error { .. } => {} // audio device unavailable
            _ => panic!("Expected Ok or Error from Start"),
        }

        // Test Stop command — outcome depends on whether Start succeeded.
        // If Start succeeded, Stop correctly returns Ok or Transcription.
        // If Start failed (no audio device), Stop returns Error "Not recording".
        let response = handler.handle(Command::Stop).await;
        if start_succeeded {
            assert!(
                matches!(
                    response,
                    Response::Ok { .. } | Response::Transcription { .. }
                ),
                "Stop should return Ok or Transcription after a successful Start, got: {:?}",
                response
            );
        } else {
            match response {
                Response::Error { message } => {
                    assert_eq!(
                        message, "Not recording",
                        "Stop should return 'Not recording' error when Start failed"
                    );
                }
                _ => panic!(
                    "Expected Error response for Stop when Start failed, got: {:?}",
                    response
                ),
            }
        }

        // Test Cancel command (should return Error since we are no longer recording after Stop)
        let response = handler.handle(Command::Cancel).await;
        match response {
            Response::Error { message } => {
                assert_eq!(
                    message, "Not recording",
                    "Cancel should return error when not recording"
                );
            }
            _ => panic!(
                "Expected Error response for Cancel when not recording, got: {:?}",
                response
            ),
        }

        // Test Toggle command (should try to stop since might be recording)
        let response = handler.handle(Command::Toggle).await;
        assert!(
            matches!(
                response,
                Response::Ok { .. } | Response::Error { .. } | Response::Transcription { .. }
            ),
            "Toggle should return Ok, Error, or Transcription"
        );

        // Test Shutdown command
        let response = handler.handle(Command::Shutdown).await;
        assert_eq!(
            response,
            Response::Ok {
                message: "Daemon shutdown initiated".to_string()
            },
            "Shutdown should return Ok"
        );
    }

    #[tokio::test]
    async fn test_handler_follow_command_returns_error() {
        let handler = create_test_handler();
        let response = handler.handle(Command::Follow).await;

        match response {
            Response::Error { message } => {
                assert_eq!(
                    message, "Follow command not supported via request-response handler",
                    "Follow should return specific error message"
                );
            }
            _ => panic!("Expected Error response for Follow command"),
        }
    }

    #[tokio::test]
    async fn test_handler_subscribe() {
        let handler = create_test_handler();

        // Subscribe to events
        let mut rx = handler.subscribe();

        // Emit a test event
        handler.state.emit(DaemonEvent::Transcription {
            text: "test".to_string(),
            language: "en".to_string(),
            confidence: 0.95,
            wait_ms: None,
            token_probabilities: vec![],
            raw_text: None,
            text_origin: TextOrigin::default(),
            corrector_name: None,
        });

        // Should receive the event
        let event = rx.recv().await.expect("Should receive event");
        match event {
            DaemonEvent::Transcription {
                text,
                language,
                confidence,
                ..
            } => {
                assert_eq!(text, "test");
                assert_eq!(language, "en");
                assert_eq!(confidence, 0.95);
            }
            _ => panic!("Expected Transcription event"),
        }
    }

    #[tokio::test]
    async fn test_toggle_recording_when_not_recording() {
        let handler = create_test_handler();

        // Ensure not recording
        assert!(!handler.state.is_recording().await);

        // Toggle should try to start
        let response = handler.toggle_recording().await;

        // Will either succeed or fail (audio device unavailable in test)
        match response {
            Response::Ok { message } => {
                assert_eq!(message, "Recording started");
            }
            Response::Error { .. } => {
                // Audio device might not be available in test env
            }
            _ => panic!("Expected Ok or Error"),
        }
    }

    #[tokio::test]
    async fn test_stop_recording_when_not_recording() {
        let handler = create_test_handler();

        let response = handler.stop_recording().await;

        match response {
            Response::Error { message } => {
                assert_eq!(
                    message, "Not recording",
                    "Stop should return 'Not recording' error"
                );
            }
            _ => panic!("Expected Error response"),
        }
    }

    #[tokio::test]
    async fn test_build_pipeline_config() {
        let handler = create_test_handler();
        let config = handler.state.config.lock().await.clone();

        let pipeline_config = handler.build_pipeline_config(&config);

        // Verify configuration fields
        assert_eq!(
            pipeline_config.sample_rate, 16000,
            "Sample rate should be 16kHz for Whisper"
        );
        assert_eq!(
            pipeline_config.vad.speech_threshold, config.audio.vad_threshold,
            "VAD threshold should match config"
        );
        assert_eq!(
            pipeline_config.vad.silence_duration_ms, config.audio.silence_duration_ms,
            "Silence duration should match config"
        );
        assert_eq!(
            pipeline_config.verbosity, 0,
            "Verbosity should match handler verbosity"
        );
        assert!(pipeline_config.auto_level, "Auto level should be enabled");
        assert!(
            pipeline_config.quiet,
            "Quiet should be true in test handler"
        );
        let event_tx = pipeline_config
            .event_tx
            .as_ref()
            .expect("Event TX should be set");
        // Verify the channel is functional by checking receiver capacity
        assert!(
            event_tx.len() == 0,
            "Event channel should be empty initially"
        );
        assert_eq!(
            *pipeline_config.allowed_languages.read().unwrap(),
            config.stt.allowed_languages,
            "Allowed languages should match config"
        );
        assert_eq!(
            *pipeline_config.min_confidence.read().unwrap(),
            config.stt.min_confidence,
            "Min confidence should match config"
        );
    }

    #[tokio::test]
    async fn test_handler_new_with_different_verbosity() {
        let config = Config::default();
        let transcriber: Arc<dyn crate::stt::transcriber::Transcriber> =
            Arc::new(MockTranscriber::new("mock-test-model"));
        let state = DaemonState::new(
            config,
            transcriber,
            #[cfg(feature = "portal")]
            None,
        );
        let handler = DaemonCommandHandler::new(state, false, 2);

        assert_eq!(handler.verbosity, 2, "Verbosity should be set correctly");
        assert!(!handler.quiet, "Quiet should be false");
    }

    #[tokio::test]
    async fn test_handler_emits_events_on_state_changes() {
        let handler = create_test_handler();
        let mut rx = handler.subscribe();

        // Try to start recording (will fail in test env, but should still emit events if successful)
        let response = handler.start_recording().await;

        // Check if we got a recording state changed event
        match response {
            Response::Ok { .. } => {
                // If recording started successfully, we should get an event
                let event = rx
                    .recv()
                    .await
                    .expect("Should receive recording state event");
                assert_eq!(
                    event,
                    DaemonEvent::RecordingStateChanged { recording: true },
                    "Should emit recording started event"
                );
            }
            Response::Error { .. } => {
                // Audio device not available, no event emitted
            }
            _ => panic!("Unexpected response type"),
        }
    }

    #[tokio::test]
    async fn test_handler_status_shows_correct_backend() {
        let handler = create_test_handler();

        let response = handler.get_status().await;

        match &response {
            Response::Status { backend, .. } => {
                assert!(
                    !backend.is_empty(),
                    "Backend should be initialized to a non-empty value"
                );
            }
            _ => panic!("Expected Status response"),
        }
    }

    #[tokio::test]
    async fn test_create_audio_source_with_invalid_device() {
        let handler = create_test_handler();
        let mut config = handler.state.config.lock().await.clone();

        // Set an invalid device name
        config.audio.device = Some("nonexistent-audio-device-12345".to_string());

        let result = handler.create_audio_source(&config);

        // Should return an error
        match result {
            Err(boxed) => match *boxed {
                Response::Error { message } => {
                    assert!(
                        message.contains("Failed to create audio source"),
                        "Error message should mention audio source failure"
                    );
                    assert!(
                        message.contains("nonexistent-audio-device-12345"),
                        "Error message should include device name"
                    );
                }
                _ => panic!("Expected Response::Error"),
            },
            Ok(_) => {
                // Might succeed if the audio backend is very permissive
            }
        }
    }

    #[tokio::test]
    async fn test_create_sink() {
        let handler = create_test_handler();
        let config = handler.state.config.lock().await.clone();

        // create_sink should not panic
        #[cfg(feature = "portal")]
        let _sink = handler.create_sink(&config, None);

        #[cfg(not(feature = "portal"))]
        let _sink = handler.create_sink(&config);

        // Test passes if we didn't panic
    }

    // New command handler tests

    #[tokio::test]
    async fn test_handle_set_language_valid() {
        let handler = create_test_handler();
        let response = handler.handle_set_language("de".to_string()).await;

        match response {
            Response::Ok { message } => {
                assert_eq!(message, "Language updated");
            }
            _ => panic!("Expected Ok response"),
        }

        // Verify config was updated
        let language = handler.state.language().await;
        assert_eq!(language, "de");

        // Verify allowed_languages enforces the selected language
        let config = handler.state.config.lock().await;
        assert_eq!(config.stt.allowed_languages, vec!["de"]);
    }

    #[tokio::test]
    async fn test_handle_set_language_auto() {
        let handler = create_test_handler();
        // First set a specific language
        handler.handle_set_language("de".to_string()).await;
        // Then switch to auto
        let response = handler.handle_set_language("auto".to_string()).await;

        assert!(
            matches!(response, Response::Ok { .. }),
            "auto should be valid"
        );

        // Verify allowed_languages is cleared (accept all)
        let config = handler.state.config.lock().await;
        assert!(
            config.stt.allowed_languages.is_empty(),
            "auto should clear allowed_languages"
        );
    }

    #[tokio::test]
    async fn test_handle_set_language_invalid() {
        let handler = create_test_handler();
        let response = handler.handle_set_language("invalid".to_string()).await;

        match response {
            Response::Error { message } => {
                assert!(message.contains("Unsupported language"));
            }
            _ => panic!("Expected Error response"),
        }
    }

    #[tokio::test]
    async fn test_handle_set_language_emits_config_changed() {
        let handler = create_test_handler();
        let mut rx = handler.state.subscribe();

        let response = handler.handle_set_language("de".to_string()).await;
        assert!(matches!(response, Response::Ok { .. }));

        let event = rx.recv().await.expect("Should receive event");
        assert_eq!(
            event,
            DaemonEvent::ConfigChanged {
                key: "language".to_string(),
                value: "de".to_string(),
            }
        );
    }

    #[tokio::test]
    async fn test_handle_list_languages() {
        let handler = create_test_handler();
        let response = handler.handle_list_languages().await;

        match response {
            Response::Languages { languages, current } => {
                assert!(languages.contains(&"auto".to_string()));
                assert!(languages.contains(&"en".to_string()));
                assert!(languages.contains(&"de".to_string()));
                // Config::default() unresolved: no with_env_overrides in tests
                assert_eq!(current, crate::defaults::SYSTEM_LANGUAGE);
            }
            _ => panic!("Expected Languages response"),
        }
    }

    #[tokio::test]
    async fn test_handle_list_models() {
        let handler = create_test_handler();
        let response = handler.handle_list_models().await;

        match response {
            Response::Models { models, current } => {
                assert!(!models.is_empty(), "Should have at least one model");
                assert_eq!(current, "base");
                // Verify structure
                for model in models {
                    assert!(!model.name.is_empty());
                    assert!(model.size_mb > 0);
                }
            }
            _ => panic!("Expected Models response"),
        }
    }

    #[tokio::test]
    async fn test_handle_set_model_without_whisper_feature() {
        let handler = create_test_handler();

        // Without whisper feature, model switching returns a clear error
        #[cfg(not(feature = "whisper"))]
        {
            let response = handler.handle_set_model("base".to_string()).await;
            match response {
                Response::Error { message } => {
                    assert!(message.contains("whisper feature"));
                }
                _ => panic!("Expected error when whisper feature disabled"),
            }
        }

        // With whisper feature, we can't test actual loading without model files
        #[cfg(feature = "whisper")]
        {
            let _ = handler;
        }
    }

    #[tokio::test]
    async fn test_subscribe_returns_some() {
        let handler = create_test_handler();

        // The trait method subscribe() should return Some
        let mut receiver =
            CommandHandler::subscribe(&handler).expect("subscribe() should return Some");

        // Verify the channel is functional by emitting an event and receiving it
        handler
            .state
            .emit(DaemonEvent::RecordingStateChanged { recording: false });

        let event = receiver
            .try_recv()
            .expect("Should receive the RecordingStateChanged event immediately");
        assert!(
            matches!(
                event,
                DaemonEvent::RecordingStateChanged { recording: false }
            ),
            "Received unexpected event: {:?}",
            event
        );
    }

    #[tokio::test]
    async fn test_subscribe_receives_events() {
        let handler = create_test_handler();

        let mut rx = CommandHandler::subscribe(&handler).expect("Should return Some");

        // Emit event
        handler.state.emit(DaemonEvent::Transcription {
            text: "test".to_string(),
            language: "en".to_string(),
            confidence: 0.95,
            wait_ms: None,
            token_probabilities: vec![],
            raw_text: None,
            text_origin: TextOrigin::default(),
            corrector_name: None,
        });

        // Should receive
        let event = rx.recv().await.expect("Should receive event");
        match event {
            DaemonEvent::Transcription {
                text,
                language,
                confidence,
                ..
            } => {
                assert_eq!(text, "test");
                assert_eq!(language, "en");
                assert_eq!(confidence, 0.95);
            }
            _ => panic!("Expected Transcription event"),
        }
    }

    #[tokio::test]
    async fn test_new_commands_in_trait_impl() {
        let handler = create_test_handler();

        // Test SetLanguage command
        let response = handler
            .handle(Command::SetLanguage {
                language: "en".to_string(),
            })
            .await;
        assert!(
            matches!(response, Response::Ok { .. }),
            "SetLanguage should return Ok"
        );

        // Test ListLanguages command
        let response = handler.handle(Command::ListLanguages).await;
        assert!(
            matches!(response, Response::Languages { .. }),
            "ListLanguages should return Languages"
        );

        // Test ListModels command
        let response = handler.handle(Command::ListModels).await;
        assert!(
            matches!(response, Response::Models { .. }),
            "ListModels should return Models"
        );
    }

    // Error correction handler tests

    #[tokio::test]
    async fn test_handle_set_error_correction_enable() {
        let handler = create_test_handler();
        let response = handler.handle_set_error_correction(true).await;

        match response {
            Response::Ok { message } => {
                assert_eq!(message, "Error correction enabled");
            }
            _ => panic!("Expected Ok response, got: {:?}", response),
        }

        let config = handler.state.config.lock().await;
        assert!(
            config.transcription.error_correction.enabled,
            "Config should reflect enabled correction"
        );
    }

    #[tokio::test]
    async fn test_handle_set_error_correction_disable() {
        let handler = create_test_handler();
        // First enable, then disable
        handler.handle_set_error_correction(true).await;
        let response = handler.handle_set_error_correction(false).await;

        match response {
            Response::Ok { message } => {
                assert_eq!(message, "Error correction disabled");
            }
            _ => panic!("Expected Ok response, got: {:?}", response),
        }

        let config = handler.state.config.lock().await;
        assert!(
            !config.transcription.error_correction.enabled,
            "Config should reflect disabled correction"
        );
    }

    #[tokio::test]
    async fn test_handle_set_error_correction_emits_event() {
        let handler = create_test_handler();
        let mut rx = handler.state.subscribe();

        handler.handle_set_error_correction(true).await;

        let event = rx.recv().await.expect("Should receive event");
        assert_eq!(
            event,
            DaemonEvent::ConfigChanged {
                key: "error_correction".to_string(),
                value: "true".to_string(),
            }
        );
    }

    #[tokio::test]
    async fn test_handle_set_correction_model_valid() {
        let handler = create_test_handler();
        // Switch to T5 backend so model selection is allowed
        handler
            .state
            .config
            .lock()
            .await
            .transcription
            .error_correction
            .backend = crate::config::CorrectionBackend::T5;
        let response = handler
            .handle_set_correction_model("flan-t5-base".to_string())
            .await;

        match response {
            Response::Ok { message } => {
                assert_eq!(message, "Correction model updated");
            }
            _ => panic!("Expected Ok response, got: {:?}", response),
        }

        let config = handler.state.config.lock().await;
        assert_eq!(
            config.transcription.error_correction.model, "flan-t5-base",
            "Config should reflect new correction model"
        );
    }

    #[tokio::test]
    async fn test_handle_set_correction_model_invalid() {
        let handler = create_test_handler();
        // Switch to T5 backend so we test model name validation (not backend rejection)
        handler
            .state
            .config
            .lock()
            .await
            .transcription
            .error_correction
            .backend = crate::config::CorrectionBackend::T5;
        let response = handler
            .handle_set_correction_model("nonexistent".to_string())
            .await;

        match response {
            Response::Error { message } => {
                assert!(
                    message.contains("Unknown correction model"),
                    "Error should mention unknown model: {}",
                    message
                );
                assert!(
                    message.contains("nonexistent"),
                    "Error should mention the model name: {}",
                    message
                );
            }
            _ => panic!("Expected Error response, got: {:?}", response),
        }

        // Config should not have changed
        let config = handler.state.config.lock().await;
        assert_eq!(
            config.transcription.error_correction.model, "flan-t5-base",
            "Config should still have default model"
        );
    }

    // Persistence of runtime settings to the daemon's config file

    fn create_persisting_test_handler(
        config: Config,
        config_path: std::path::PathBuf,
    ) -> DaemonCommandHandler {
        let state = DaemonState::new(
            config,
            Arc::new(MockTranscriber::new("mock-test-model")),
            #[cfg(feature = "portal")]
            None,
        )
        .with_config_path(config_path);
        DaemonCommandHandler::new(state, true, 0)
    }

    #[tokio::test]
    async fn test_set_language_persists_to_config_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let handler = create_persisting_test_handler(Config::default(), path.clone());

        let response = handler.handle_set_language("de".to_string()).await;

        assert_eq!(
            response,
            Response::Ok {
                message: "Language updated".to_string()
            }
        );
        let saved = Config::load(&path).expect("config file written");
        assert_eq!(saved.stt.language, "de");
        assert_eq!(saved.stt.allowed_languages, vec!["de".to_string()]);
    }

    #[tokio::test]
    async fn test_set_language_persists_only_the_changed_keys() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let mut on_disk = Config::default();
        on_disk.stt.model = "small".to_string();
        on_disk.save(&path).expect("seed config file");
        // The live config differs from the file, as after an environment override.
        let mut live = on_disk.clone();
        live.stt.model = "base.en".to_string();
        let handler = create_persisting_test_handler(live, path.clone());

        handler.handle_set_language("fr".to_string()).await;

        let saved = Config::load(&path).expect("config file readable");
        assert_eq!(saved.stt.language, "fr");
        assert_eq!(saved.stt.model, "small", "live-only override must not leak");
    }

    #[tokio::test]
    async fn test_set_error_correction_persists_to_config_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let handler = create_persisting_test_handler(Config::default(), path.clone());

        handler.handle_set_error_correction(false).await;
        let saved = Config::load(&path).expect("config file written");
        assert!(!saved.transcription.error_correction.enabled);

        handler.handle_set_error_correction(true).await;
        let saved = Config::load(&path).expect("config file written");
        assert!(saved.transcription.error_correction.enabled);
    }

    #[tokio::test]
    async fn test_set_language_save_failure_keeps_live_change() {
        let dir = tempfile::tempdir().expect("temp dir");
        let blocker = dir.path().join("not-a-dir");
        std::fs::write(&blocker, "").expect("create blocker file");
        let handler =
            create_persisting_test_handler(Config::default(), blocker.join("config.toml"));

        let response = handler.handle_set_language("de".to_string()).await;

        assert_eq!(
            response,
            Response::Ok {
                message: "Language updated".to_string()
            }
        );
        let config = handler.state.config.lock().await;
        assert_eq!(config.stt.language, "de");
        assert_eq!(config.stt.allowed_languages, vec!["de".to_string()]);
        drop(config);
        assert_eq!(
            *handler.state.allowed_languages.read().expect("lock"),
            vec!["de".to_string()]
        );
    }

    #[test]
    fn test_correction_backend_compiled_follows_build_features() {
        use crate::config::CorrectionBackend;

        // [symspell, t5, hybrid] for each feature combination.
        #[cfg(not(any(feature = "symspell", feature = "error-correction")))]
        let expected = [false, false, false];
        #[cfg(all(feature = "symspell", not(feature = "error-correction")))]
        let expected = [true, false, true];
        #[cfg(all(not(feature = "symspell"), feature = "error-correction"))]
        let expected = [false, true, true];
        #[cfg(all(feature = "symspell", feature = "error-correction"))]
        let expected = [true, true, true];

        let actual = [
            CorrectionBackend::Symspell,
            CorrectionBackend::T5,
            CorrectionBackend::Hybrid,
        ]
        .map(|backend| correction_backend_compiled(&backend));

        assert_eq!(actual, expected);
    }

    #[cfg(feature = "whisper")]
    #[tokio::test]
    async fn test_download_progress_emitter_emits_once_per_whole_percent() {
        use crate::models::download::DownloadProgress;

        let handler = create_test_handler();
        let mut events = handler.subscribe();
        let on_progress = handler.download_progress_emitter("parakeet-ultra-0.6b-int8");

        for downloaded_bytes in [0, 1, 430, 431, 439, 440, 1000, 1000] {
            on_progress(DownloadProgress {
                downloaded_bytes,
                total_bytes: 1000,
            });
        }

        let mut emitted = Vec::new();
        while let Ok(event) = events.try_recv() {
            emitted.push(event);
        }
        let expected: Vec<DaemonEvent> = [(0, 0), (430, 43), (440, 44), (1000, 100)]
            .into_iter()
            .map(
                |(downloaded_bytes, percent)| DaemonEvent::ModelDownloadProgress {
                    model: "parakeet-ultra-0.6b-int8".to_string(),
                    downloaded_bytes,
                    total_bytes: 1000,
                    percent,
                },
            )
            .collect();
        assert_eq!(emitted, expected);
    }

    #[cfg(feature = "whisper")]
    #[test]
    fn test_download_failed_message_names_model_and_next_step() {
        let error = crate::error::VoicshError::ModelDownload {
            message: "connection reset".to_string(),
        };

        let message = download_failed_message("parakeet-ultra-0.6b-int8", &error);

        assert_eq!(
            message,
            format!(
                "Download of parakeet-ultra-0.6b-int8 failed: {error}\n\
                 Pick the model again to retry, or run: voicsh models install parakeet-ultra-0.6b-int8"
            )
        );
    }

    #[tokio::test]
    async fn test_handle_list_correction_models() {
        let handler = create_test_handler();
        let response = handler.handle_list_correction_models().await;

        match response {
            Response::CorrectionModels {
                models,
                current,
                enabled,
                backend,
                supported,
            } => {
                assert_eq!(models.len(), 3, "Should have 3 correction models");
                assert_eq!(current, "flan-t5-base", "Default should be flan-t5-base");
                assert_eq!(
                    enabled,
                    cfg!(any(feature = "symspell", feature = "error-correction")),
                    "Enabled by default only when a backend is compiled in"
                );
                assert_eq!(backend.as_deref(), Some("hybrid"));
                assert_eq!(
                    supported,
                    cfg!(any(feature = "symspell", feature = "error-correction")),
                    "the default hybrid backend needs symspell or error-correction"
                );

                // Verify model structure
                let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
                assert!(names.contains(&"flan-t5-small"));
                assert!(names.contains(&"flan-t5-base"));
                assert!(names.contains(&"flan-t5-large"));

                // Verify sizes are ordered
                for window in models.windows(2) {
                    assert!(
                        window[0].size_mb < window[1].size_mb,
                        "Models should be ordered by size"
                    );
                }
            }
            _ => panic!("Expected CorrectionModels response, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_status_includes_error_correction_fields() {
        let handler = create_test_handler();

        let response = handler.get_status().await;

        match response {
            Response::Status {
                error_correction_enabled,
                error_correction_model,
                error_correction_backend,
                dictionary_language,
                ..
            } => {
                assert_eq!(
                    error_correction_enabled,
                    cfg!(any(feature = "symspell", feature = "error-correction")),
                    "Status shows correction on by default only when a backend is compiled in"
                );
                assert_eq!(
                    error_correction_model,
                    Some("flan-t5-base".to_string()),
                    "Status should show current correction model"
                );
                assert_eq!(
                    error_correction_backend,
                    Some("hybrid".to_string()),
                    "Status should show current correction backend"
                );
                assert_eq!(
                    dictionary_language,
                    Some("auto".to_string()),
                    "Status should show current dictionary language"
                );
            }
            _ => panic!("Expected Status response, got: {:?}", response),
        }
    }

    #[tokio::test]
    async fn test_correction_commands_in_trait_impl() {
        let handler = create_test_handler();

        // Test SetErrorCorrection via trait
        let response = handler
            .handle(Command::SetErrorCorrection { enabled: true })
            .await;
        assert!(
            matches!(response, Response::Ok { .. }),
            "SetErrorCorrection should return Ok"
        );

        // Switch to T5 backend so model selection is allowed
        handler
            .state
            .config
            .lock()
            .await
            .transcription
            .error_correction
            .backend = crate::config::CorrectionBackend::T5;

        // Test SetCorrectionModel via trait
        let response = handler
            .handle(Command::SetCorrectionModel {
                model: "flan-t5-base".to_string(),
            })
            .await;
        assert!(
            matches!(response, Response::Ok { .. }),
            "SetCorrectionModel should return Ok"
        );

        // Test ListCorrectionModels via trait
        let response = handler.handle(Command::ListCorrectionModels).await;
        assert!(
            matches!(response, Response::CorrectionModels { .. }),
            "ListCorrectionModels should return CorrectionModels"
        );
    }
}
