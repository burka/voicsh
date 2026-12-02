//! Chunker station that segments speech into transcribable chunks.

use crate::audio::vad::{Clock, SystemClock, samples_to_ms};
use crate::output::clear_line;
use crate::pipeline::adaptive_chunker::{AdaptiveChunker, AdaptiveChunkerConfig};
use crate::pipeline::error::StationError;
use crate::pipeline::station::Station;
use crate::pipeline::types::{AudioChunk, VadFrame};
use std::sync::Arc;
use std::time::Instant;

/// Station that segments VAD frames into speech chunks using adaptive gap detection.
///
/// This station:
/// - Tracks silence duration from VAD frames
/// - Feeds frames to AdaptiveChunker
/// - Emits AudioChunks when natural break points are found
/// - Assigns monotonically increasing sequence numbers
///
/// Every duration that drives chunking is stream time (samples / `sample_rate`),
/// so feed speed (live mic, file, pipe) never changes the chunk boundaries.
pub struct ChunkerStation {
    chunker: AdaptiveChunker,
    sequence: u64,
    sample_rate: u32,
    /// Samples of trailing silence since the last speech frame.
    silence_samples: u64,
    verbosity: u8,
    /// Wall clock for the `chunk_created` latency metric only; never drives chunking.
    clock: Arc<dyn Clock>,
    /// Output channel for flushing remaining audio on shutdown.
    flush_tx: Option<crossbeam_channel::Sender<AudioChunk>>,
    /// Timestamp of the first frame in the current chunk (for latency tracking).
    first_frame_capture: Option<Instant>,
    /// VAD start time of the first frame in the current chunk.
    first_frame_vad: Option<Instant>,
}

impl ChunkerStation {
    /// Creates a new chunker station with the given configuration.
    pub fn new(config: AdaptiveChunkerConfig) -> Self {
        Self::with_clock(config, Arc::new(SystemClock))
    }

    /// Creates a new chunker station with an injectable clock for latency metrics.
    pub fn with_clock(config: AdaptiveChunkerConfig, clock: Arc<dyn Clock>) -> Self {
        let sample_rate = config.sample_rate;
        Self {
            chunker: AdaptiveChunker::new(config),
            sequence: 0,
            sample_rate,
            silence_samples: 0,
            verbosity: 0,
            clock,
            flush_tx: None,
            first_frame_capture: None,
            first_frame_vad: None,
        }
    }

    /// Set the output channel used to flush remaining audio on shutdown.
    pub fn with_flush_tx(mut self, tx: crossbeam_channel::Sender<AudioChunk>) -> Self {
        self.flush_tx = Some(tx);
        self
    }

    /// Sets a custom sample rate (overrides config value) for all stream-time durations.
    pub fn with_sample_rate(mut self, rate: u32) -> Self {
        self.sample_rate = rate;
        self.chunker = self.chunker.with_sample_rate(rate);
        self
    }

    /// Set verbosity level for diagnostic output.
    ///
    /// When verbosity >= 1, timing information is tracked.
    /// When verbosity >= 2, diagnostic info is logged when chunks are emitted.
    pub fn with_verbosity(mut self, verbosity: u8) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Enable diagnostic output to stderr (deprecated - use with_verbosity).
    ///
    /// When verbose is true, diagnostic info is logged when chunks are emitted.
    #[deprecated(note = "Use with_verbosity instead")]
    pub fn with_verbose(self, verbose: bool) -> Self {
        self.with_verbosity(if verbose { 2 } else { 0 })
    }

    /// Flushes any remaining audio during shutdown.
    ///
    /// Call this to retrieve accumulated audio that hasn't been emitted yet.
    pub fn flush(&mut self) -> Option<AudioChunk> {
        self.chunker
            .flush()
            .map(|samples| self.create_chunk(samples))
    }

    /// Creates an AudioChunk from samples and increments sequence.
    fn create_chunk(&mut self, samples: Vec<i16>) -> AudioChunk {
        let duration_ms = self.calculate_duration_ms(samples.len());
        let seq = self.sequence;
        self.sequence += 1;

        let chunk = if self.verbosity >= 1 {
            // Populate timing when verbosity >= 1
            let now = self.clock.now();
            let capture_start = self.first_frame_capture.unwrap_or(now);
            let vad_start = self.first_frame_vad.unwrap_or(now);
            AudioChunk::with_timing(samples, duration_ms, seq, capture_start, vad_start, now)
        } else {
            // No timing when verbosity < 1
            AudioChunk::new(samples, duration_ms, seq)
        };

        // Log chunk emission if verbosity >= 2
        if self.verbosity >= 2 {
            clear_line();
            eprintln!("  [chunk: {}ms, seq {}]", chunk.duration_ms, chunk.sequence);
        }

        // Reset timing for next chunk
        self.first_frame_capture = None;
        self.first_frame_vad = None;

        chunk
    }

    /// Calculates duration in milliseconds from sample count.
    fn calculate_duration_ms(&self, sample_count: usize) -> u32 {
        samples_to_ms(sample_count as u64, self.sample_rate)
    }

    /// Tracks trailing silence in samples, including the current frame.
    fn update_silence_tracking(&mut self, is_speech: bool, frame_len: usize) {
        if is_speech {
            self.silence_samples = 0;
        } else {
            self.silence_samples += frame_len as u64;
        }
    }

    /// Gets current silence duration in milliseconds of stream time.
    fn current_silence_ms(&self) -> u32 {
        samples_to_ms(self.silence_samples, self.sample_rate)
    }
}

impl Station for ChunkerStation {
    type Input = VadFrame;
    type Output = AudioChunk;

    fn name(&self) -> &'static str {
        "chunker"
    }

    fn process(&mut self, frame: VadFrame) -> Result<Option<AudioChunk>, StationError> {
        // Track timing of first frame in chunk (only if verbosity >= 1)
        if self.verbosity >= 1 && self.first_frame_capture.is_none() && frame.is_speech {
            self.first_frame_capture = Some(frame.timestamp);
            self.first_frame_vad = frame.vad_start;
        }

        // Update silence tracking
        self.update_silence_tracking(frame.is_speech, frame.samples.len());

        // Get current silence duration
        let silence_ms = self.current_silence_ms();

        // Feed frame to chunker
        let maybe_samples = self
            .chunker
            .feed(frame.is_speech, &frame.samples, silence_ms);

        // If chunker emitted samples, wrap in AudioChunk
        Ok(maybe_samples.map(|samples| self.create_chunk(samples)))
    }

    fn shutdown(&mut self) {
        if let Some(chunk) = self.flush()
            && let Some(tx) = self.flush_tx.take()
            && tx.send(chunk).is_err()
        {
            eprintln!("voicsh: chunker shutdown — output receiver already dropped");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::vad::MockClock;
    use std::time::Duration;

    fn make_test_config() -> AdaptiveChunkerConfig {
        AdaptiveChunkerConfig {
            target_chunk_ms: 2500,
            max_chunk_ms: 6000,
            initial_gap_ms: 400,
            min_gap_ms: 80,
            sample_rate: 16000,
            pre_speech_ms: 0,
            post_speech_ms: 0,
        }
    }

    fn make_speech_frame(samples: Vec<i16>) -> VadFrame {
        VadFrame::new(samples, Instant::now(), true, 0.8)
    }

    fn make_silence_frame(samples: Vec<i16>) -> VadFrame {
        VadFrame::new(samples, Instant::now(), false, 0.1)
    }

    #[test]
    fn test_chunker_station_name() {
        let config = make_test_config();
        let station = ChunkerStation::new(config);
        assert_eq!(station.name(), "chunker");
    }

    #[test]
    fn test_accumulates_speech_frames() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let samples = vec![1; 16000]; // 1 second of audio
        let frame = make_speech_frame(samples.clone());

        // First frame should not emit (below target duration)
        assert_eq!(station.process(frame).unwrap().map(|c| c.sequence), None);
        assert_eq!(station.chunker.accumulated_duration_ms(), 1000);
    }

    #[test]
    fn test_emits_chunk_on_gap_threshold() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let second: Vec<i16> = (0..16000).map(|i| i as i16).collect();
        let tenth = vec![0i16; 1600]; // 100 ms at 16 kHz

        // 3 s of speech
        for _ in 0..3 {
            let result = station.process(make_speech_frame(second.clone())).unwrap();
            assert_eq!(result.map(|c| c.sequence), None);
        }

        // 100 ms silence at 3100 ms (gap 230), 200 ms at 3200 ms (gap 210): no emit
        for _ in 0..2 {
            let result = station.process(make_silence_frame(tenth.clone())).unwrap();
            assert_eq!(result.map(|c| c.sequence), None);
        }

        // 300 ms silence at 3300 ms (gap 190): emit
        let chunk = station
            .process(make_silence_frame(tenth.clone()))
            .unwrap()
            .expect("silence >= required gap should emit");
        assert_eq!(chunk.sequence, 0);
        assert_eq!(chunk.samples.len(), 3 * 16000 + 3 * 1600);
        assert_eq!(chunk.duration_ms, 3300);
    }

    #[test]
    fn test_sequence_numbers_increment() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let second: Vec<i16> = (0..16000).map(|i| i as i16).collect();
        let tenth = vec![0i16; 1600]; // 100 ms

        // Each utterance: 3 s speech + 300 ms silence (see test_emits_chunk_on_gap_threshold)
        let mut emitted = Vec::new();
        for _ in 0..2 {
            for _ in 0..3 {
                emitted.extend(station.process(make_speech_frame(second.clone())).unwrap());
            }
            for _ in 0..3 {
                emitted.extend(station.process(make_silence_frame(tenth.clone())).unwrap());
            }
        }

        let sequences: Vec<u64> = emitted.iter().map(|c| c.sequence).collect();
        assert_eq!(sequences, vec![0, 1]);
    }

    #[test]
    fn test_flush_returns_remaining_audio() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let samples = vec![1, 2, 3, 4, 5];
        let frame = make_speech_frame(samples.clone());

        // Accumulate some audio
        station.process(frame.clone()).unwrap();
        station.process(frame.clone()).unwrap();

        // Flush should return accumulated audio
        let chunk = station.flush().expect("accumulated speech should flush");
        assert_eq!(chunk.samples, vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5]);
        assert_eq!(chunk.sequence, 0);
    }

    #[test]
    fn test_flush_returns_none_when_empty() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        // Flush without accumulating should return None
        let chunk = station.flush();
        assert!(chunk.is_none());
    }

    #[test]
    fn test_silence_tracking() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let tenth = vec![1i16; 1600]; // 100 ms at 16 kHz

        // Speech frame - no silence
        station.process(make_speech_frame(tenth.clone())).unwrap();
        assert_eq!(station.silence_samples, 0);
        assert_eq!(station.current_silence_ms(), 0);

        // Each silence frame adds its own stream duration, including the first
        station.process(make_silence_frame(tenth.clone())).unwrap();
        assert_eq!(station.silence_samples, 1600);
        assert_eq!(station.current_silence_ms(), 100);
        station.process(make_silence_frame(tenth.clone())).unwrap();
        assert_eq!(station.silence_samples, 3200);
        assert_eq!(station.current_silence_ms(), 200);

        // Another speech frame - silence tracking resets
        station.process(make_speech_frame(tenth.clone())).unwrap();
        assert_eq!(station.silence_samples, 0);
        assert_eq!(station.current_silence_ms(), 0);
    }

    #[test]
    fn test_ignores_silence_before_speech() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        let samples = vec![0, 0, 0, 0, 0];
        let silence_frame = make_silence_frame(samples);

        // Silence before speech should not emit or accumulate
        let result = station.process(silence_frame).unwrap();
        assert!(result.is_none());
        assert_eq!(station.chunker.accumulated_duration_ms(), 0);
    }

    #[test]
    fn test_duration_calculation() {
        let config = make_test_config();
        let station = ChunkerStation::new(config);

        // 16000 samples at 16kHz = 1000ms
        assert_eq!(station.calculate_duration_ms(16000), 1000);

        // 8000 samples at 16kHz = 500ms
        assert_eq!(station.calculate_duration_ms(8000), 500);

        // 32000 samples at 16kHz = 2000ms
        assert_eq!(station.calculate_duration_ms(32000), 2000);
    }

    #[test]
    fn test_with_sample_rate() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config).with_sample_rate(48000);

        assert_eq!(station.sample_rate, 48000);

        // 48000 samples at 48kHz = 1000ms
        assert_eq!(station.calculate_duration_ms(48000), 1000);

        // The chunker's decisions use the same rate: 1 s of 48 kHz speech is 1000 ms,
        // and 4800 silent samples are 100 ms.
        station.process(make_speech_frame(vec![1; 48000])).unwrap();
        assert_eq!(station.chunker.accumulated_duration_ms(), 1000);
        station.process(make_silence_frame(vec![0; 4800])).unwrap();
        assert_eq!(station.current_silence_ms(), 100);
    }

    #[test]
    fn test_chunk_duration_matches_samples() {
        let config = make_test_config();
        let mut station = ChunkerStation::new(config);

        // Create a chunk with known sample count
        let samples = vec![1; 16000]; // 1 second at 16kHz
        let chunk = station.create_chunk(samples);

        assert_eq!(chunk.duration_ms, 1000);
        assert_eq!(chunk.samples.len(), 16000);
        assert_eq!(chunk.sequence, 0);
    }

    /// Runs a fixed audio stream through VadStation -> ChunkerStation, advancing
    /// the injected clock by `pacing(frame_index)` before each frame, then ends
    /// the stream via `shutdown()`. Returns (sequence, samples, duration_ms) per chunk.
    fn chunk_stream_with_pacing(pacing: impl Fn(usize) -> Duration) -> Vec<(u64, usize, u32)> {
        use crate::audio::vad::VadConfig;
        use crate::pipeline::types::AudioFrame;
        use crate::pipeline::vad_station::VadStation;

        const FRAME: usize = 1600; // 100 ms at 16 kHz, the WAV source read size
        let speech = vec![3000i16; FRAME];
        let silence = vec![0i16; FRAME];
        let mut stream: Vec<&[i16]> = Vec::new();
        stream.extend(std::iter::repeat_n(silence.as_slice(), 5));
        stream.extend(std::iter::repeat_n(speech.as_slice(), 30));
        stream.extend(std::iter::repeat_n(silence.as_slice(), 5));
        stream.extend(std::iter::repeat_n(speech.as_slice(), 70));
        stream.extend(std::iter::repeat_n(silence.as_slice(), 2));

        let clock = MockClock::new();
        let shared: Arc<dyn Clock> = Arc::new(clock.clone());
        let vad_config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 300,
            min_speech_ms: 100,
        };
        let chunker_config = AdaptiveChunkerConfig {
            pre_speech_ms: 200,
            post_speech_ms: 100,
            ..make_test_config()
        };
        let mut vad = VadStation::with_clock(vad_config, shared.clone());
        let (flush_tx, flush_rx) = crossbeam_channel::bounded(1);
        let mut chunker = ChunkerStation::with_clock(chunker_config, shared)
            .with_verbosity(1)
            .with_flush_tx(flush_tx);

        let mut chunks = Vec::new();
        for (i, samples) in stream.into_iter().enumerate() {
            clock.advance(pacing(i));
            let frame = AudioFrame::new(samples.to_vec(), clock.now(), i as u64);
            let vad_frame = vad
                .process(frame)
                .unwrap()
                .expect("VadStation never filters non-empty frames");
            if let Some(chunk) = chunker.process(vad_frame).unwrap() {
                chunks.push(chunk);
            }
        }
        chunker.shutdown();
        chunks.extend(flush_rx.try_iter());

        chunks
            .into_iter()
            .map(|c| (c.sequence, c.samples.len(), c.duration_ms))
            .collect()
    }

    #[test]
    fn test_chunk_boundaries_depend_on_stream_time_not_feed_speed() {
        // Utterance 1: 200 ms pre-speech + 3000 ms speech + 300 ms trailing silence
        // (gap at 3300 ms of speech is 190 ms, so the third silent frame emits).
        // Utterance 2: 70 frames of speech; forced emit at max_chunk_ms (6000 ms of
        // speech + 200 ms pre-speech), then the remaining 1000 ms speech + 200 ms
        // silence is flushed when the stream ends.
        let expected = vec![(0, 56_000, 3500), (1, 99_200, 6200), (2, 19_200, 1200)];

        let fast_file = chunk_stream_with_pacing(|_| Duration::ZERO);
        let real_time = chunk_stream_with_pacing(|_| Duration::from_millis(100));
        let slow_and_bursty =
            chunk_stream_with_pacing(|i| Duration::from_millis((i as u64 % 7) * 137));

        assert_eq!(fast_file, expected, "fast (file/pipe) feed");
        assert_eq!(real_time, expected, "real-time (live mic) feed");
        assert_eq!(slow_and_bursty, expected, "irregular feed");
    }

    #[test]
    fn test_chunker_shutdown_logs_on_send_failure() {
        // Drop the receiver before shutdown so tx.send() fails.
        // Verifies no panic — the error path logs via eprintln.
        let config = make_test_config();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let mut station = ChunkerStation::new(config).with_flush_tx(tx);

        // Accumulate some audio so flush() has something to send
        let frame = make_speech_frame(vec![1; 160]);
        station.process(frame).unwrap();

        // Drop receiver so shutdown's send() will fail
        drop(rx);

        // shutdown() should log the failure but not panic
        station.shutdown();

        // The accumulated audio was taken by the shutdown flush attempt
        assert_eq!(station.flush().map(|c| c.samples.len()), None);
    }
}
