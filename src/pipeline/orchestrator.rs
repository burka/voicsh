//! Audio pipeline that runs from startup until shutdown.

use crate::audio::recorder::AudioSource;
use crate::audio::vad::{Clock, SystemClock, VadConfig};
use crate::correction::station::CorrectionStation;
use crate::defaults;
use crate::error::Result;
use crate::ipc::protocol::DaemonEvent;
use crate::pipeline::adaptive_chunker::AdaptiveChunkerConfig;
use crate::pipeline::error::{ErrorReporter, LogReporter};
use crate::pipeline::latency::SessionContext;
use crate::pipeline::post_processor::{PostProcessor, PostProcessorStation};
use crate::pipeline::sink::{SinkStation, TextSink};
use crate::pipeline::station::{Station, StationRunner};
use crate::pipeline::types::AudioFrame;
use crate::pipeline::{ChunkerStation, TranscriberStation, VadStation};
use crate::stt::transcriber::Transcriber;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Configuration for the pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// VAD configuration
    pub vad: VadConfig,
    /// Chunker configuration
    pub chunker: AdaptiveChunkerConfig,
    /// Verbosity level (0=quiet results, 1=meter+results, 2=full diagnostics)
    pub verbosity: u8,
    /// Enable auto-leveling for VAD
    pub auto_level: bool,
    /// Suppress output messages
    pub quiet: bool,
    /// Sample rate
    pub sample_rate: u32,
    /// Pre-resolved hallucination filter phrases (lowercased, O(1) lookup)
    pub hallucination_filters: HashSet<String>,
    /// Pre-resolved suspect phrases for confidence-gated soft filtering (lowercased, O(1) lookup)
    pub suspect_phrases: HashSet<String>,
    /// Channel buffer sizes
    pub audio_buffer: usize,
    pub vad_buffer: usize,
    pub chunk_buffer: usize,
    pub transcribe_buffer: usize,
    pub post_process_buffer: usize,
    /// Optional event sender for daemon event streaming (crossbeam, non-blocking)
    pub event_tx: Option<crossbeam_channel::Sender<DaemonEvent>>,
    /// Allowed languages for filtering (live-updatable during recording)
    pub allowed_languages: Arc<std::sync::RwLock<Vec<String>>>,
    /// Minimum confidence threshold (live-updatable during recording)
    pub min_confidence: Arc<std::sync::RwLock<f32>>,
    /// How long `PipelineHandle::stop()` waits for threads to end before detaching them
    pub shutdown_deadline: Duration,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            vad: VadConfig::default(),
            chunker: AdaptiveChunkerConfig::default(),
            verbosity: 0,
            auto_level: true,
            quiet: false,
            sample_rate: defaults::SAMPLE_RATE,
            hallucination_filters: HashSet::new(),
            suspect_phrases: HashSet::new(),
            audio_buffer: 1024,
            vad_buffer: 1024,
            chunk_buffer: 16,
            transcribe_buffer: 16,
            post_process_buffer: 16,
            event_tx: None,
            allowed_languages: Arc::new(std::sync::RwLock::new(Vec::new())),
            min_confidence: Arc::new(std::sync::RwLock::new(0.0)),
            shutdown_deadline: Duration::from_secs(1),
        }
    }
}

/// How long `PipelineHandle::stop()` waits for in-flight transcription to reach the sink.
const RESULT_WAIT: Duration = Duration::from_secs(5);

/// The pipeline's threads, whose joint end is one observable event.
///
/// Each thread owns a clone of `alive_tx`, dropped when the thread's body returns
/// or unwinds, so `all_ended_rx` disconnects exactly when the last one has ended.
struct PipelineThreads {
    handles: Vec<JoinHandle<()>>,
    alive_tx: Sender<Infallible>,
    all_ended_rx: Receiver<Infallible>,
}

impl PipelineThreads {
    fn new() -> Self {
        let (alive_tx, all_ended_rx) = bounded(0);
        Self {
            handles: Vec::new(),
            alive_tx,
            all_ended_rx,
        }
    }

    fn spawn(&mut self, body: impl FnOnce() + Send + 'static) {
        let alive = self.alive_tx.clone();
        self.handles.push(thread::spawn(move || {
            let _alive = alive;
            body();
        }));
    }

    /// Tracks a station's thread by joining it from a thread of this group.
    fn join_station<S: Station>(&mut self, runner: StationRunner<S>) {
        self.spawn(move || {
            if let Err(msg) = runner.join() {
                eprintln!("voicsh: {msg}");
            }
        });
    }

    /// Joins the threads, waiting at most `deadline` for all of them to end.
    ///
    /// Reports panics (CLAUDE.md: "Cleanup/shutdown errors → eprintln! with context").
    /// Returns how many threads were still running at the deadline; dropping their
    /// handles detaches them — they die with the process.
    fn join(self, deadline: Duration) -> usize {
        let Self {
            handles,
            alive_tx,
            all_ended_rx,
        } = self;
        drop(alive_tx);
        // Nothing is ever sent: the wait ends on disconnection (all ended) or the deadline.
        let all_ended = matches!(
            all_ended_rx.recv_timeout(deadline),
            Err(RecvTimeoutError::Disconnected)
        );

        let mut detached = 0;
        for handle in handles {
            if all_ended || handle.is_finished() {
                if let Err(panic_info) = handle.join() {
                    let msg = panic_message(&*panic_info);
                    eprintln!("voicsh: pipeline thread panicked: {msg}");
                }
            } else {
                detached += 1;
            }
        }
        detached
    }
}

fn panic_message(panic_info: &(dyn std::any::Any + Send)) -> &str {
    panic_info
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic_info.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
}

/// Handle to a running pipeline.
pub struct PipelineHandle {
    /// Flag to signal shutdown
    running: Arc<AtomicBool>,
    /// The pipeline's threads
    threads: PipelineThreads,
    /// How long `stop()` waits for the threads to end
    shutdown_deadline: Duration,
    /// Receiver for sink's finish() result
    result_rx: Option<Receiver<Option<String>>>,
}

impl PipelineHandle {
    /// Stops the pipeline gracefully and returns the sink's accumulated result.
    ///
    /// Waits up to `RESULT_WAIT` for the result, then up to the configured
    /// `shutdown_deadline` for threads to finish. Threads still running after
    /// the deadline are detached — they die with the process.
    pub fn stop(self) -> Option<String> {
        // Signal shutdown
        self.running.store(false, Ordering::SeqCst);

        // The result may arrive before all threads finish
        // (e.g. sink sends result then its wrapper thread takes time to join).
        let result = self
            .result_rx
            .as_ref()
            .and_then(|rx| rx.recv_timeout(RESULT_WAIT).ok().flatten());

        let detached = self.threads.join(self.shutdown_deadline);
        if detached > 0 {
            eprintln!("voicsh: shutdown timeout — {detached} thread(s) still running, detaching");
        }

        result
    }

    /// Waits for the sink's accumulated result without signaling shutdown.
    ///
    /// Finite sources such as WAV files close the audio channel on their own. This
    /// lets callers wait for that natural channel cascade before using `stop()` for
    /// cleanup.
    pub fn wait_for_result(&mut self, timeout: Duration) -> Option<String> {
        self.result_rx
            .take()
            .and_then(|rx| rx.recv_timeout(timeout).ok().flatten())
    }

    /// Returns true if the pipeline is running.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

/// Audio pipeline: AudioSource → VAD → Chunker → Transcriber → [Correction] → TextSink.
pub struct Pipeline {
    config: PipelineConfig,
    error_reporter: Arc<dyn ErrorReporter>,
    clock: Arc<dyn Clock>,
    correction_station: Option<CorrectionStation>,
}

impl Pipeline {
    /// Creates a new pipeline with default error reporter.
    pub fn new(config: PipelineConfig) -> Self {
        Self {
            config,
            error_reporter: Arc::new(LogReporter),
            clock: Arc::new(SystemClock),
            correction_station: None,
        }
    }

    /// Sets a custom error reporter.
    pub fn with_error_reporter(mut self, reporter: Arc<dyn ErrorReporter>) -> Self {
        self.error_reporter = reporter;
        self
    }

    /// Sets the clock the stations read time from and the audio thread paces
    /// live-source polling with (a virtual clock makes tests deterministic).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Sets an optional correction station for post-ASR error correction.
    pub fn with_correction(mut self, station: CorrectionStation) -> Self {
        self.correction_station = Some(station);
        self
    }

    /// Starts the pipeline.
    ///
    /// # Arguments
    /// * `audio_source` - Audio capture source
    /// * `transcriber` - Transcriber for speech-to-text
    /// * `sink` - Text output handler (injector, collector, etc.)
    ///
    /// # Returns
    /// Handle to control and stop the pipeline
    pub fn start(
        self,
        audio_source: Box<dyn AudioSource>,
        transcriber: Arc<dyn Transcriber>,
        sink: Box<dyn TextSink>,
    ) -> Result<PipelineHandle> {
        self.start_with_post_processors(audio_source, transcriber, sink, vec![])
    }

    /// Starts the pipeline with optional post-processors between transcriber and sink.
    pub fn start_with_post_processors(
        self,
        mut audio_source: Box<dyn AudioSource>,
        transcriber: Arc<dyn Transcriber>,
        sink: Box<dyn TextSink>,
        post_processors: Vec<Box<dyn PostProcessor>>,
    ) -> Result<PipelineHandle> {
        let running = Arc::new(AtomicBool::new(true));
        let sequence = Arc::new(AtomicU64::new(0));

        // Create channels between stations
        let (audio_tx, audio_rx) = bounded(self.config.audio_buffer);
        let (vad_tx, vad_rx) = bounded(self.config.vad_buffer);
        let (chunk_tx, chunk_rx) = bounded(self.config.chunk_buffer);
        let (transcribe_tx, transcribe_rx) = bounded(self.config.transcribe_buffer);

        // Create stations
        let chunk_tx_gauge = chunk_tx.clone();
        let mut vad_station = VadStation::with_clock(self.config.vad, self.clock.clone())
            .with_show_levels(self.config.verbosity >= 1)
            .with_auto_level(self.config.auto_level)
            .with_sample_rate(self.config.sample_rate);

        if self.config.verbosity >= 1 || self.config.event_tx.is_some() {
            vad_station = vad_station.with_buffer_gauge(Box::new(move || {
                (chunk_tx_gauge.len(), chunk_tx_gauge.capacity().unwrap_or(0))
            }));
        }

        if let Some(ref event_tx) = self.config.event_tx {
            vad_station = vad_station.with_event_sender(event_tx.clone());
        }

        let chunker_station = ChunkerStation::with_clock(self.config.chunker, self.clock.clone())
            .with_sample_rate(self.config.sample_rate)
            .with_verbosity(self.config.verbosity)
            .with_flush_tx(chunk_tx.clone());

        let mut transcriber_station = TranscriberStation::new(transcriber.clone())
            .with_clock(self.clock.clone())
            .with_verbose(self.config.verbosity >= 2)
            .with_hallucination_filters(self.config.hallucination_filters.clone())
            .with_suspect_phrases(self.config.suspect_phrases.clone())
            .with_allowed_languages(self.config.allowed_languages.clone())
            .with_min_confidence(self.config.min_confidence.clone());

        if let Some(ref event_tx) = self.config.event_tx {
            transcriber_station = transcriber_station.with_event_sender(event_tx.clone());
        }

        // Create sink station with result channel and session context
        let (result_tx, result_rx) = bounded(1);
        let mut sink_station =
            SinkStation::new(sink, self.config.quiet, self.config.verbosity, result_tx);
        if self.config.verbosity >= 1 {
            let context =
                SessionContext::detect(transcriber.model_name(), crate::defaults::gpu_backend());
            sink_station = sink_station.with_session_context(context);
        }
        if let Some(ref event_tx) = self.config.event_tx {
            sink_station = sink_station.with_event_sender(event_tx.clone());
        }

        // Spawn station runners
        let vad_runner =
            StationRunner::spawn(vad_station, audio_rx, vad_tx, self.error_reporter.clone());

        let chunker_runner = StationRunner::spawn(
            chunker_station,
            vad_rx,
            chunk_tx,
            self.error_reporter.clone(),
        );

        let transcriber_runner = StationRunner::spawn(
            transcriber_station,
            chunk_rx,
            transcribe_tx,
            self.error_reporter.clone(),
        );

        let mut threads = PipelineThreads::new();
        threads.join_station(vad_runner);
        threads.join_station(chunker_runner);
        threads.join_station(transcriber_runner);

        // Wire correction station between transcriber and post-processors (if present)
        let corrected_rx = if let Some(correction_station) = self.correction_station {
            let (correction_tx, correction_rx) = bounded(self.config.transcribe_buffer);
            threads.join_station(StationRunner::spawn(
                correction_station,
                transcribe_rx,
                correction_tx,
                self.error_reporter.clone(),
            ));
            correction_rx
        } else {
            transcribe_rx
        };

        // Wire post-processor between correction and sink (if any processors provided)
        let sink_input_rx = if post_processors.is_empty() {
            corrected_rx
        } else {
            let (post_tx, post_rx) = bounded(self.config.post_process_buffer);
            let post_station = PostProcessorStation::new(post_processors);
            threads.join_station(StationRunner::spawn(
                post_station,
                corrected_rx,
                post_tx,
                self.error_reporter.clone(),
            ));
            post_rx
        };

        // For the terminal station, create a dummy output channel
        let (sink_out_tx, sink_out_rx) = bounded::<()>(self.config.transcribe_buffer);

        threads.join_station(StationRunner::spawn(
            sink_station,
            sink_input_rx,
            sink_out_tx,
            self.error_reporter.clone(),
        ));

        // Drain the sink output until the sink station ends and disconnects it.
        threads.spawn(move || for () in sink_out_rx {});

        // Start audio capture
        audio_source.start()?;

        // Capture source type before moving into thread
        let source_is_finite = audio_source.is_finite();

        // Spawn audio polling thread
        let audio_running = running.clone();
        let audio_sequence = sequence.clone();
        let audio_clock = self.clock.clone();
        threads.spawn(move || {
            let pause = read_pause(source_is_finite);
            let pace = || {
                if let Some(pause) = pause {
                    audio_clock.sleep(pause);
                }
            };

            let mut consecutive_errors: u32 = 0;
            const MAX_CONSECUTIVE_ERRORS: u32 = 10;
            let mut frames_sent: u64 = 0;

            while audio_running.load(Ordering::SeqCst) {
                // Read samples from audio source
                let samples = match audio_source.read_samples() {
                    Ok(s) => {
                        consecutive_errors = 0;
                        s
                    }
                    Err(e) => {
                        consecutive_errors += 1;
                        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                            eprintln!(
                                "voicsh: audio capture failed {consecutive_errors} times in a row: {e}"
                            );
                            eprintln!("voicsh: check your microphone connection and try again");
                            break;
                        }
                        pace();
                        continue;
                    }
                };

                if samples.is_empty() {
                    if source_is_finite {
                        // File/pipe source exhausted — exit polling loop.
                        break;
                    }
                    // Live source (microphone): empty read is normal at startup
                    // while the audio device initializes. Keep polling.
                    pace();
                    continue;
                }

                // Create audio frame
                let frame = AudioFrame::new(
                    samples,
                    Instant::now(),
                    audio_sequence.fetch_add(1, Ordering::Relaxed),
                );

                if deliver_frame(&audio_tx, frame, source_is_finite) {
                    frames_sent += 1;
                } else if !audio_running.load(Ordering::SeqCst) {
                    break;
                }

                pace();
            }

            if frames_sent == 0 && !source_is_finite {
                eprintln!("voicsh: no audio frames captured from microphone");
                eprintln!("  - Check that your microphone is connected and selected");
                eprintln!("  - Run: voicsh devices");
            }

            // Stop audio capture
            if let Err(e) = audio_source.stop() {
                eprintln!("voicsh: failed to stop audio capture: {e}");
            }
        });

        Ok(PipelineHandle {
            running,
            threads,
            shutdown_deadline: self.config.shutdown_deadline,
            result_rx: Some(result_rx),
        })
    }
}

/// How long the audio thread pauses between reads, if at all.
///
/// A live microphone is polled at about 60 Hz (every 16 ms). A finite source
/// (file, pipe) is read as fast as the pipeline accepts: `deliver_frame` blocks
/// while the pipeline is full, so a pause would only slow the run down.
fn read_pause(source_is_finite: bool) -> Option<Duration> {
    (!source_is_finite).then_some(Duration::from_millis(16))
}

/// Hands `frame` to the VAD station; returns whether it was delivered.
///
/// A finite source (file, pipe) waits for room: it is read faster than it is
/// transcribed, and dropping a frame would silently cut speech out of the result.
/// A live microphone never waits: falling behind real time is worse than losing
/// a frame while the pipeline is backed up.
fn deliver_frame(audio_tx: &Sender<AudioFrame>, frame: AudioFrame, source_is_finite: bool) -> bool {
    if source_is_finite {
        audio_tx.send(frame).is_ok()
    } else {
        audio_tx.try_send(frame).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::recorder::{FramePhase, MockAudioSource};
    use crate::audio::vad::MockClock;
    use crate::error::{Result, VoicshError};
    use crate::pipeline::sink::CollectorSink;
    use crate::stt::transcriber::MockTranscriber;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    // Test audio source that produces samples and can be stopped
    struct TestAudioSource {
        samples: Vec<i16>,
        started: Arc<Mutex<bool>>,
        stopped: Arc<Mutex<bool>>,
        read_count: Arc<AtomicU32>,
        max_reads: u32,
    }

    impl TestAudioSource {
        fn new(samples: Vec<i16>, max_reads: u32) -> Self {
            Self {
                samples,
                started: Arc::new(Mutex::new(false)),
                stopped: Arc::new(Mutex::new(false)),
                read_count: Arc::new(AtomicU32::new(0)),
                max_reads,
            }
        }
    }

    impl crate::audio::recorder::AudioSource for TestAudioSource {
        fn start(&mut self) -> Result<()> {
            *self.started.lock().unwrap() = true;
            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            *self.stopped.lock().unwrap() = true;
            Ok(())
        }

        fn is_finite(&self) -> bool {
            true
        }

        fn read_samples(&mut self) -> Result<Vec<i16>> {
            let count = self.read_count.fetch_add(1, Ordering::Relaxed);
            if count >= self.max_reads {
                // Return empty to signal we're done
                Ok(Vec::new())
            } else {
                Ok(self.samples.clone())
            }
        }
    }

    // Failing audio source for error testing
    struct FailingAudioSource {
        error_message: String,
    }

    impl FailingAudioSource {
        fn new(message: &str) -> Self {
            Self {
                error_message: message.to_string(),
            }
        }
    }

    impl crate::audio::recorder::AudioSource for FailingAudioSource {
        fn start(&mut self) -> Result<()> {
            Err(VoicshError::AudioCapture {
                message: self.error_message.clone(),
            })
        }

        fn stop(&mut self) -> Result<()> {
            Ok(())
        }

        fn is_finite(&self) -> bool {
            true
        }

        fn read_samples(&mut self) -> Result<Vec<i16>> {
            Ok(Vec::new())
        }
    }

    /// Upper bound that only turns a hung pipeline into a test failure. Passing
    /// tests return as soon as the result event arrives, far below it.
    const RESULT_WATCHDOG: Duration = Duration::from_secs(60);

    /// Waits for the sink's result, then stops the pipeline to join its threads.
    ///
    /// A finite source ends on its own: once it is exhausted the channels
    /// cascade-close and the sink sends its result. Panics if that never happens.
    fn await_result(mut handle: PipelineHandle) -> Option<String> {
        let result_rx = handle
            .result_rx
            .take()
            .expect("pipeline has a result channel");
        let result = result_rx
            .recv_timeout(RESULT_WATCHDOG)
            .unwrap_or_else(|e| panic!("pipeline hung: no sink result ({e})"));
        assert_eq!(handle.stop(), None, "the result was already taken");
        result
    }

    /// Live source that signals once every frame of its sequence is delivered.
    ///
    /// A live source never ends on its own, so the test needs this event to know
    /// when to stop the pipeline.
    struct SignalWhenDrained {
        inner: MockAudioSource,
        reads_left: u32,
        drained_tx: Option<Sender<()>>,
    }

    impl SignalWhenDrained {
        /// `reads` is the number of reads in `inner`'s frame sequence.
        fn new(inner: MockAudioSource, reads: u32) -> (Self, crossbeam_channel::Receiver<()>) {
            let (drained_tx, drained_rx) = bounded(1);
            let source = Self {
                inner,
                reads_left: reads,
                drained_tx: Some(drained_tx),
            };
            (source, drained_rx)
        }
    }

    impl crate::audio::recorder::AudioSource for SignalWhenDrained {
        fn start(&mut self) -> Result<()> {
            self.inner.start()
        }

        fn stop(&mut self) -> Result<()> {
            self.inner.stop()
        }

        fn is_finite(&self) -> bool {
            self.inner.is_finite()
        }

        fn read_samples(&mut self) -> Result<Vec<i16>> {
            // The audio thread delivers each frame before its next read, so the
            // first read past the sequence means every frame was delivered.
            if self.reads_left == 0
                && let Some(tx) = self.drained_tx.take()
            {
                tx.send(()).expect("test waits for the drained signal");
            }
            self.reads_left = self.reads_left.saturating_sub(1);
            self.inner.read_samples()
        }
    }

    /// A handle over `threads` with the production shutdown deadline.
    fn handle_over(
        running: Arc<AtomicBool>,
        threads: PipelineThreads,
        result_rx: Option<crossbeam_channel::Receiver<Option<String>>>,
    ) -> PipelineHandle {
        PipelineHandle {
            running,
            threads,
            shutdown_deadline: PipelineConfig::default().shutdown_deadline,
            result_rx,
        }
    }

    /// Spawns a thread that ignores shutdown and never ends; it dies with the process.
    fn spawn_stuck_thread(threads: &mut PipelineThreads) {
        threads.spawn(|| {
            loop {
                thread::park();
            }
        });
    }

    fn frame(sequence: u64) -> AudioFrame {
        AudioFrame::new(vec![0; 4], Instant::now(), sequence)
    }

    /// A one-slot channel that already holds frame 0, i.e. the VAD station is behind.
    fn full_audio_channel() -> (Sender<AudioFrame>, crossbeam_channel::Receiver<AudioFrame>) {
        let (audio_tx, audio_rx) = bounded(1);
        assert!(deliver_frame(&audio_tx, frame(0), false), "empty slot");
        (audio_tx, audio_rx)
    }

    #[test]
    fn finite_source_waits_for_room_instead_of_dropping_audio() {
        // A burst through a one-slot channel: the feeder outpaces the drain, as a file
        // read outpaces transcription. Waiting sends deliver every frame in any thread
        // interleaving; a dropping send loses frames whenever it finds the slot taken.
        const BURST: u64 = 100;
        let (audio_tx, audio_rx) = full_audio_channel();
        let (feeder_started_tx, feeder_started_rx) = bounded(1);
        let feeder = thread::spawn(move || {
            feeder_started_tx
                .send(())
                .expect("test thread waits for the feeder");
            (1..=BURST).all(|sequence| deliver_frame(&audio_tx, frame(sequence), true))
        });

        // The feeder drops its sender on return, so lost frames end the iteration
        // early instead of hanging the test.
        feeder_started_rx.recv().expect("feeder thread started");
        let received: Vec<u64> = audio_rx.iter().map(|f| f.sequence).collect();

        assert_eq!(received, (0..=BURST).collect::<Vec<_>>());
        assert!(feeder.join().expect("feeder thread panicked"));
    }

    #[test]
    fn live_source_drops_the_frame_when_the_vad_station_is_behind() {
        let (audio_tx, audio_rx) = full_audio_channel();

        assert!(!deliver_frame(&audio_tx, frame(1), false));
        drop(audio_tx);

        let received: Vec<u64> = audio_rx.iter().map(|f| f.sequence).collect();
        assert_eq!(received, vec![0]);
    }

    #[test]
    fn delivery_reports_a_closed_pipeline_instead_of_blocking() {
        for source_is_finite in [true, false] {
            let (audio_tx, audio_rx) = bounded(1);
            drop(audio_rx);
            assert!(
                !deliver_frame(&audio_tx, frame(0), source_is_finite),
                "finite={source_is_finite}"
            );
        }
    }

    /// Virtual clock that records every pause the pipeline asks for.
    ///
    /// Sleeps return at once, so pacing is asserted on, never waited for.
    #[derive(Default)]
    struct RecordingClock {
        time: MockClock,
        pauses: Mutex<Vec<Duration>>,
    }

    impl RecordingClock {
        fn pauses(&self) -> Vec<Duration> {
            self.pauses.lock().expect("pause log lock").clone()
        }
    }

    impl Clock for RecordingClock {
        fn now(&self) -> Instant {
            self.time.now()
        }

        fn sleep(&self, duration: Duration) {
            self.pauses.lock().expect("pause log lock").push(duration);
            self.time.sleep(duration);
        }
    }

    /// Live source that plays `reads` once, then fails every read.
    ///
    /// The failures make the audio thread give up on its own, so the number of
    /// reads — and thus pauses — is exact.
    struct ScriptedLiveSource {
        reads: std::collections::VecDeque<Vec<i16>>,
    }

    impl crate::audio::recorder::AudioSource for ScriptedLiveSource {
        fn start(&mut self) -> Result<()> {
            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            Ok(())
        }

        fn read_samples(&mut self) -> Result<Vec<i16>> {
            self.reads
                .pop_front()
                .ok_or_else(|| VoicshError::AudioCapture {
                    message: "script exhausted".to_string(),
                })
        }
    }

    const LIVE_POLL_PAUSE: Duration = Duration::from_millis(16);

    #[test]
    fn live_source_pauses_sixteen_ms_after_every_read() {
        // One empty read (device warming up), two frames, then the error
        // threshold: the tenth consecutive error ends the loop without a pause.
        let script = vec![vec![], vec![0i16; 160], vec![0i16; 160]];
        let expected_pauses = script.len() + 9;
        let audio_source = Box::new(ScriptedLiveSource {
            reads: script.into(),
        });
        let clock = Arc::new(RecordingClock::default());
        let config = PipelineConfig {
            quiet: true,
            ..Default::default()
        };

        let handle = Pipeline::new(config)
            .with_clock(clock.clone())
            .start(
                audio_source,
                Arc::new(MockTranscriber::new("test-model")),
                Box::new(CollectorSink::new()),
            )
            .unwrap();
        assert_eq!(await_result(handle), None, "silence is not transcribed");

        assert_eq!(clock.pauses(), vec![LIVE_POLL_PAUSE; expected_pauses]);
    }

    #[test]
    fn finite_source_is_read_without_pausing() {
        // Pacing is the blocking send in `deliver_frame`, not a sleep.
        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };
        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));
        let clock = Arc::new(RecordingClock::default());
        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
            },
            quiet: true,
            ..Default::default()
        };

        let handle = Pipeline::new(config)
            .with_clock(clock.clone())
            .start(
                audio_source,
                Arc::new(MockTranscriber::new("test-model").with_response("hello")),
                Box::new(CollectorSink::new()),
            )
            .unwrap();
        assert_eq!(await_result(handle), Some("hello".to_string()));

        assert_eq!(clock.pauses(), Vec::<Duration>::new());
    }

    #[test]
    fn finite_pipeline_winds_down_without_stop() {
        // Once a finite source is exhausted, every thread must end on its own:
        // one that waits for the running flag would outlive the run.
        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            ..Default::default()
        };
        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };
        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));
        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("hello"));

        let PipelineHandle {
            running,
            threads,
            result_rx,
            ..
        } = Pipeline::new(config)
            .start(audio_source, transcriber, Box::new(CollectorSink::new()))
            .unwrap();

        let result = result_rx
            .expect("pipeline has a result channel")
            .recv_timeout(RESULT_WATCHDOG)
            .unwrap_or_else(|e| panic!("pipeline hung: no sink result ({e})"));
        assert_eq!(result, Some("hello".to_string()));
        assert_eq!(
            threads.join(RESULT_WATCHDOG),
            0,
            "a pipeline thread outlived its exhausted source"
        );
        assert!(running.load(Ordering::SeqCst), "nothing called stop()");
    }

    #[test]
    fn test_config_default() {
        let config = PipelineConfig::default();
        assert_eq!(config.audio_buffer, 1024);
        assert_eq!(config.sample_rate, 16000);
        assert_eq!(config.vad_buffer, 1024);
        assert_eq!(config.chunk_buffer, 16);
        assert_eq!(config.transcribe_buffer, 16);
        assert_eq!(config.shutdown_deadline, Duration::from_secs(1));
        assert_eq!(config.verbosity, 0);
        assert!(config.auto_level);
        assert!(!config.quiet);
        #[allow(clippy::expect_used)]
        {
            assert_eq!(
                *config.allowed_languages.read().expect("lock"),
                Vec::<String>::new()
            );
            assert_eq!(*config.min_confidence.read().expect("lock"), 0.0);
        }
    }

    #[test]
    fn test_pipeline_creation() {
        let config = PipelineConfig::default();
        let pipeline = Pipeline::new(config);
        // Verify it compiles and doesn't panic
        drop(pipeline);
    }

    #[test]
    fn test_pipeline_with_custom_error_reporter() {
        let config = PipelineConfig::default();
        let reporter = Arc::new(LogReporter);
        let pipeline = Pipeline::new(config).with_error_reporter(reporter);
        drop(pipeline);
    }

    #[test]
    fn test_config_builder_pattern() {
        let config = PipelineConfig {
            verbosity: 2,
            auto_level: false,
            quiet: true,
            sample_rate: 48000,
            audio_buffer: 64,
            ..Default::default()
        };

        assert_eq!(config.verbosity, 2);
        assert!(!config.auto_level);
        assert!(config.quiet);
        assert_eq!(config.sample_rate, 48000);
        assert_eq!(config.audio_buffer, 64);
    }

    #[test]
    fn test_handle_is_running() {
        let running = Arc::new(AtomicBool::new(true));
        let handle = handle_over(running.clone(), PipelineThreads::new(), None);

        assert!(handle.is_running());

        running.store(false, Ordering::SeqCst);
        assert!(!handle.is_running());
    }

    #[test]
    fn test_handle_stop_returns_none_without_result() {
        let running = Arc::new(AtomicBool::new(true));
        let handle = handle_over(running, PipelineThreads::new(), None);

        let result = handle.stop();
        assert!(result.is_none());
    }

    #[test]
    fn test_handle_stop_sets_running_false() {
        let running = Arc::new(AtomicBool::new(true));
        let (result_tx, result_rx) = bounded(1);
        result_tx.send(Some("test".to_string())).unwrap();
        drop(result_tx);

        let handle = handle_over(running.clone(), PipelineThreads::new(), Some(result_rx));

        assert!(running.load(Ordering::SeqCst));
        let _result = handle.stop();
        assert!(!running.load(Ordering::SeqCst));
    }

    #[test]
    fn test_handle_stop_returns_result_from_channel() {
        let running = Arc::new(AtomicBool::new(true));
        let (result_tx, result_rx) = bounded(1);
        result_tx.send(Some("collected text".to_string())).unwrap();
        drop(result_tx);

        let handle = handle_over(running, PipelineThreads::new(), Some(result_rx));

        let result = handle.stop();
        assert_eq!(result, Some("collected text".to_string()));
    }

    #[test]
    fn test_handle_stop_returns_none_when_channel_disconnected() {
        let running = Arc::new(AtomicBool::new(true));
        let (result_tx, result_rx) = bounded::<Option<String>>(1);
        // Drop sender immediately so recv returns Err(disconnected)
        drop(result_tx);

        let handle = handle_over(running, PipelineThreads::new(), Some(result_rx));

        let result = handle.stop();
        assert!(result.is_none());
    }

    #[test]
    fn test_pipeline_start_audio_source_fails() {
        let config = PipelineConfig::default();
        let pipeline = Pipeline::new(config);

        let audio_source = Box::new(FailingAudioSource::new("audio init failed"));
        let transcriber = Arc::new(MockTranscriber::new("test-model"));
        let sink = Box::new(CollectorSink::new());

        let result = pipeline.start(audio_source, transcriber, sink);
        assert!(result.is_err());

        match result {
            Err(VoicshError::AudioCapture { message }) => {
                assert_eq!(message, "audio init failed");
            }
            _ => panic!("Expected AudioCapture error"),
        }
    }

    #[test]
    fn test_pipeline_start_and_stop_integration() {
        let config = PipelineConfig {
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };
        let pipeline = Pipeline::new(config);

        // Create audio source with minimal samples
        let samples = vec![1000i16; 160];
        let audio_source = Box::new(TestAudioSource::new(samples, 2));

        // Create transcriber that returns "hello"
        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("hello"));

        // Create collector sink
        let sink = Box::new(CollectorSink::new());

        // Start pipeline
        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();

        // Verify pipeline is running
        assert!(handle.is_running());

        // Stop pipeline immediately (minimal runtime)
        let _result = handle.stop();
    }

    #[test]
    fn test_pipeline_start_creates_running_handle() {
        // This test verifies handle creation without actually waiting for threads
        let running = Arc::new(AtomicBool::new(true));
        let (_, result_rx) = bounded::<Option<String>>(1);

        let handle = handle_over(running.clone(), PipelineThreads::new(), Some(result_rx));

        // Handle should report running
        assert!(handle.is_running());

        // Stop should set running to false
        drop(handle);
    }

    #[test]
    fn test_pipeline_full_cycle() {
        // Full integration test with mock clock and frame sequence.
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        // Each frame = 160 samples at 16kHz = 10ms audio.
        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));

        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("hello"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();
        assert!(handle.is_running());

        // VAD and chunker run on stream time, so the injected clock needs no
        // advancing; the finite source ends the run on its own.
        let result = await_result(handle);
        assert_eq!(result, Some("hello".to_string()));
    }

    #[test]
    fn test_pipeline_with_mock_audio_source() {
        // Integration test: verifies pipeline processes frames and returns transcription.
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));

        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("hello"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();
        assert!(handle.is_running());

        let result = await_result(handle);
        assert_eq!(result, Some("hello".to_string()));
    }

    #[test]
    fn test_pipeline_audio_read_error_exits_after_threshold() {
        // Audio source always fails → after 10 consecutive errors the audio
        // loop exits on its own. Pipeline should stop cleanly with no output.
        let config = PipelineConfig {
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let clock = Arc::new(RecordingClock::default());
        let pipeline = Pipeline::new(config).with_clock(clock.clone());

        let audio_source = Box::new(MockAudioSource::new().with_read_failure());

        let transcriber = Arc::new(MockTranscriber::new("test-model"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();
        assert!(handle.is_running());

        // The audio loop exiting closes the channels, so the result arrives
        // without stop(); a loop that never gave up would trip the watchdog.
        let result = await_result(handle);
        assert_eq!(
            result, None,
            "Persistent read errors should produce no transcription"
        );
        // Nine paced retries; the tenth error gives up at once.
        assert_eq!(clock.pauses(), vec![LIVE_POLL_PAUSE; 9]);
    }

    #[test]
    fn test_pipeline_thread_panic_is_reported() {
        // A panicking station thread should not hang the pipeline.
        // PipelineHandle::stop() joins all threads; if any panicked the
        // wrapper now logs via eprintln instead of silently swallowing.
        // We verify the pipeline completes stop() without hanging.
        let running = Arc::new(AtomicBool::new(true));
        let mut threads = PipelineThreads::new();
        threads.spawn(|| {
            panic!("intentional test panic");
        });

        let handle = handle_over(running.clone(), threads, None);

        // stop() must return without hanging — the panic is logged to stderr
        let result = handle.stop();
        assert!(
            result.is_none(),
            "Panicking thread pipeline should return None"
        );
        assert!(
            !running.load(Ordering::SeqCst),
            "Running flag should be false after stop"
        );
    }

    #[test]
    fn test_pipeline_stop_timeout_on_stuck_thread() {
        // A thread that blocks indefinitely must not hang stop(): once the
        // shutdown deadline passes, stop() detaches it and returns.
        let running = Arc::new(AtomicBool::new(true));
        let mut threads = PipelineThreads::new();
        spawn_stuck_thread(&mut threads);

        let mut handle = handle_over(running.clone(), threads, None);
        handle.shutdown_deadline = Duration::ZERO;

        // stop() runs on its own thread so a hang fails the test instead of the suite.
        let (stopped_tx, stopped_rx) = bounded(1);
        thread::spawn(move || {
            stopped_tx
                .send(handle.stop())
                .expect("test waits for stop()");
        });
        let result = stopped_rx
            .recv_timeout(RESULT_WATCHDOG)
            .expect("stop() hung on a stuck thread instead of detaching it");

        assert!(result.is_none(), "Stuck pipeline should return None");
        assert!(
            !running.load(Ordering::SeqCst),
            "Running flag should be false after stop"
        );
    }

    #[test]
    fn joining_threads_detaches_one_still_running_at_the_deadline() {
        let mut threads = PipelineThreads::new();
        spawn_stuck_thread(&mut threads);

        assert_eq!(threads.join(Duration::ZERO), 1);
    }

    #[test]
    fn joining_threads_returns_as_soon_as_all_have_ended() {
        let mut threads = PipelineThreads::new();
        let (release_tx, release_rx) = bounded::<()>(0);
        for _ in 0..3 {
            let release_rx = release_rx.clone();
            threads.spawn(move || for () in release_rx {});
        }
        drop(release_tx);

        // The deadline is only a watchdog: a join that waited for it fails here.
        let started = Instant::now();
        assert_eq!(threads.join(RESULT_WATCHDOG), 0);
        assert!(
            started.elapsed() < RESULT_WATCHDOG,
            "join waited for the deadline"
        );
    }

    #[test]
    fn test_pipeline_stop_without_transcription() {
        // Tests quick stop with no speech detected
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        // Create audio source with only quiet frames
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 10,
        };

        let audio_source = Box::new(MockAudioSource::new().with_frame_sequence(vec![quiet_phase]));

        let transcriber = Arc::new(MockTranscriber::new("test-model"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();
        assert!(handle.is_running());

        let result = handle.stop();
        assert!(result.is_none());
    }

    #[test]
    fn test_pipeline_quiet_only_no_transcription() {
        // Only quiet frames → VAD never detects speech → no chunks → no transcription
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let audio_source = Box::new(MockAudioSource::new().with_frame_sequence(vec![quiet_phase]));
        let transcriber =
            Arc::new(MockTranscriber::new("test-model").with_response("should not appear"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline.start(audio_source, transcriber, sink).unwrap();

        let result = await_result(handle);
        assert_eq!(
            result, None,
            "Quiet-only audio should produce no transcription"
        );
    }

    #[test]
    fn test_pipeline_verbose_modes() {
        // Verify pipeline starts and stops cleanly with verbosity 1 and 2
        for verbosity in [1u8, 2] {
            let mock_clock = Arc::new(MockClock::new());

            let config = PipelineConfig {
                vad: VadConfig {
                    speech_threshold: 0.02,
                    silence_duration_ms: 200,
                    min_speech_ms: 50,
                    ..Default::default()
                },
                quiet: false,
                verbosity,
                ..Default::default()
            };

            let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

            let loud_phase = FramePhase {
                samples: vec![10000i16; 160],
                count: 15,
            };
            let quiet_phase = FramePhase {
                samples: vec![0i16; 160],
                count: 15,
            };

            let audio_source =
                Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));
            let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("verbose"));
            let sink = Box::new(CollectorSink::new());

            let handle = pipeline.start(audio_source, transcriber, sink).unwrap();
            assert!(handle.is_running());

            let result = await_result(handle);
            assert_eq!(
                result,
                Some("verbose".to_string()),
                "Verbosity {verbosity} should produce transcription"
            );
        }
    }

    // ── Post-processor pipeline integration tests ─────────────────────────

    #[test]
    fn test_pipeline_with_post_processor() {
        // Verify the post-processor station is wired correctly in the pipeline.
        // Transcriber outputs "period", post-processor should transform it to "."
        use crate::pipeline::post_processor::VoiceCommandProcessor;
        use std::collections::HashMap;

        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));

        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("period"));
        let sink = Box::new(CollectorSink::new());

        let post_processors: Vec<Box<dyn crate::pipeline::post_processor::PostProcessor>> =
            vec![Box::new(VoiceCommandProcessor::new(
                "en",
                false,
                &HashMap::new(),
            ))];

        let handle = pipeline
            .start_with_post_processors(audio_source, transcriber, sink, post_processors)
            .unwrap();
        assert!(handle.is_running());

        let result = await_result(handle);
        assert_eq!(
            result,
            Some(".".to_string()),
            "Post-processor should transform voice commands in pipeline output"
        );
    }

    #[test]
    fn test_pipeline_with_empty_post_processors() {
        // Verify that an empty post-processor list works the same as start().
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let audio_source =
            Box::new(MockAudioSource::new().with_frame_sequence(vec![loud_phase, quiet_phase]));

        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("hello world"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline
            .start_with_post_processors(audio_source, transcriber, sink, vec![])
            .unwrap();
        assert!(handle.is_running());

        let result = await_result(handle);
        assert_eq!(
            result,
            Some("hello world".to_string()),
            "Empty post-processor list should pass text through unchanged"
        );
    }

    #[test]
    fn test_pipeline_handles_intermittent_empty_reads() {
        // Simulates a live microphone that returns empty at startup before
        // real audio arrives. The pipeline must not exit on the empty read.
        let mock_clock = Arc::new(MockClock::new());

        let config = PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 200,
                min_speech_ms: 50,
                ..Default::default()
            },
            quiet: true,
            verbosity: 0,
            ..Default::default()
        };

        let pipeline = Pipeline::new(config).with_clock(mock_clock.clone());

        // Phase 1: empty reads (simulates startup before first CPAL callback)
        let empty_phase = FramePhase {
            samples: vec![],
            count: 5,
        };
        // Phase 2: loud speech
        let loud_phase = FramePhase {
            samples: vec![10000i16; 160],
            count: 15,
        };
        // Phase 3: silence to trigger VAD end-of-speech
        let quiet_phase = FramePhase {
            samples: vec![0i16; 160],
            count: 15,
        };

        let reads = empty_phase.count + loud_phase.count + quiet_phase.count;
        let (audio_source, drained_rx) = SignalWhenDrained::new(
            MockAudioSource::new()
                .as_live_source()
                .with_frame_sequence(vec![empty_phase, loud_phase, quiet_phase]),
            reads,
        );

        let transcriber = Arc::new(MockTranscriber::new("test-model").with_response("live audio"));
        let sink = Box::new(CollectorSink::new());

        let handle = pipeline
            .start(Box::new(audio_source), transcriber, sink)
            .unwrap();
        assert!(handle.is_running());

        // A live source never ends on its own: stop once every frame is in.
        drained_rx
            .recv_timeout(RESULT_WATCHDOG)
            .expect("pipeline hung: live source was never drained");
        let result = handle.stop();
        assert_eq!(
            result,
            Some("live audio".to_string()),
            "Pipeline should survive empty reads from live source and produce output"
        );
    }

    #[test]
    fn test_pipeline_config_default_includes_post_process_buffer() {
        let config = PipelineConfig::default();
        assert_eq!(
            config.post_process_buffer, 16,
            "Default post_process_buffer should be 16"
        );
    }

    // ── End-to-end pipeline tests with WAV fixture ───────────────────────

    fn pipe_config() -> PipelineConfig {
        PipelineConfig {
            vad: VadConfig {
                speech_threshold: 0.02,
                silence_duration_ms: 300,
                min_speech_ms: 50,
                ..Default::default()
            },
            chunker: AdaptiveChunkerConfig::default(),
            quiet: true,
            verbosity: 0,
            auto_level: false,
            sample_rate: 16000,
            ..Default::default()
        }
    }

    fn wav_audio_source() -> Box<dyn AudioSource> {
        use std::io::Cursor;
        let wav_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/quick_brown_fox.wav");
        let wav_data = std::fs::read(&wav_path)
            .unwrap_or_else(|e| panic!("WAV fixture not found at {}: {}", wav_path.display(), e));
        Box::new(
            crate::audio::wav::WavAudioSource::from_reader(Box::new(Cursor::new(wav_data)))
                .expect("Failed to parse WAV fixture"),
        )
    }

    /// Run a WAV fixture through the full pipeline and return the collected text.
    fn run_pipeline_with_wav(transcriber: Arc<dyn Transcriber>) -> Option<String> {
        let pipeline = Pipeline::new(pipe_config());
        let handle = pipeline
            .start(
                wav_audio_source(),
                transcriber,
                Box::new(CollectorSink::new()),
            )
            .expect("Pipeline start failed");

        await_result(handle)
    }

    /// Pipeline end-to-end with mock transcriber.
    /// Verifies the full wiring: WAV → VAD → chunker → transcriber → collector.
    /// Always runs (no model needed). Use this pattern for refinement tests.
    #[test]
    fn test_pipeline_wav_mock_transcriber() {
        let transcriber = Arc::new(
            MockTranscriber::new("mock")
                .with_response("mock transcription output")
                .with_confidence(0.95)
                .with_language("en"),
        );

        let result = run_pipeline_with_wav(transcriber);

        assert!(
            result.is_some(),
            "Pipeline produced no output — VAD/chunker may not have triggered"
        );
        let text = result.unwrap();
        assert!(
            text.contains("mock transcription output"),
            "Expected mock response in pipeline output, got: '{}'",
            text
        );
    }

    /// Pipeline end-to-end with real Whisper model.
    /// Validates actual transcription works — catches CUDA/GPU runtime failures.
    /// Skips with a banner when no fast model is installed
    /// (see `crate::stt::test_models`).
    #[cfg(feature = "whisper")]
    #[test]
    fn test_pipeline_wav_real_transcriber() {
        use crate::stt::test_models::{fast_whisper_model, language_for_model};
        use crate::stt::whisper::{WhisperConfig, WhisperTranscriber};

        let Some(model_path) = fast_whisper_model() else {
            return;
        };
        let config = WhisperConfig {
            language: language_for_model(&model_path).to_string(),
            model_path,
            threads: Some(4),
            use_gpu: true,
            idle_unload_after: None,
        };

        let transcriber: Arc<dyn Transcriber> =
            Arc::new(WhisperTranscriber::new(config).expect("Failed to load Whisper model"));

        let result = run_pipeline_with_wav(transcriber);

        assert!(
            result.is_some(),
            "Pipeline produced no output — transcription may have failed"
        );
        let text = result.unwrap().to_lowercase();
        println!("Pipeline transcription: '{}'", text);

        for word in &["quick", "brown", "fox", "lazy", "dog"] {
            assert!(
                text.contains(word),
                "Expected '{}' in transcription: '{}'",
                word,
                text
            );
        }
    }
}
