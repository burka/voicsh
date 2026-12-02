//! Voice Activity Detection (VAD) module.
//!
//! Detects speech activity in audio streams using RMS-based thresholding
//! and state machine logic to handle silence intervals.

use crate::defaults;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Trait for time operations, allowing mock time in tests.
pub trait Clock: Send + Sync {
    /// Returns the current instant.
    fn now(&self) -> Instant;

    /// Blocks the calling thread for `duration`.
    fn sleep(&self, duration: Duration);
}

/// Real system clock using `std::time::Instant::now()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

/// Blanket impl enabling `Arc<dyn Clock>` as a Clock.
impl<C: Clock + ?Sized> Clock for Arc<C> {
    fn now(&self) -> Instant {
        (**self).now()
    }

    fn sleep(&self, duration: Duration) {
        (**self).sleep(duration);
    }
}

/// Mock clock for testing that allows manual time advancement.
#[derive(Debug, Clone)]
pub struct MockClock {
    current: Arc<Mutex<Instant>>,
}

#[allow(clippy::unwrap_used)] // Mutex poisoning in test mock = test already panicked
impl MockClock {
    /// Creates a new mock clock starting at the current instant.
    pub fn new() -> Self {
        Self {
            current: Arc::new(Mutex::new(Instant::now())),
        }
    }

    /// Advances the mock clock by the given duration.
    pub fn advance(&self, duration: Duration) {
        let mut current = self.current.lock().unwrap();
        *current += duration;
    }
}

impl Default for MockClock {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(clippy::unwrap_used)] // Mutex poisoning in test mock = test already panicked
impl Clock for MockClock {
    fn now(&self) -> Instant {
        *self.current.lock().unwrap()
    }

    /// Returns at once, advancing virtual time as if `duration` had passed.
    fn sleep(&self, duration: Duration) {
        self.advance(duration);
    }
}

/// Configuration for Voice Activity Detection.
#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    /// RMS threshold for detecting speech (0.0 to 1.0).
    pub speech_threshold: f32,
    /// Duration of silence before speech is considered ended (milliseconds).
    pub silence_duration_ms: u32,
    /// Minimum duration of speech before it's considered valid (milliseconds).
    pub min_speech_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: defaults::VAD_THRESHOLD,
            silence_duration_ms: defaults::SILENCE_DURATION_MS,
            min_speech_ms: 300,
        }
    }
}

/// Current state of voice activity detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    /// No speech detected.
    Idle,
    /// Speech is being detected.
    Speaking,
    /// Silence detected, waiting to confirm speech end.
    MaybeSilence,
    /// Speech has ended.
    Stopped,
}

/// Events emitted by the VAD processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    /// Speech has started.
    SpeechStart,
    /// Ongoing speech detected.
    Speech,
    /// Silence detected during speech.
    Silence,
    /// Speech has ended.
    SpeechEnd,
}

/// Detailed VAD processing result with level information.
#[derive(Debug, Clone, Copy)]
pub struct VadResult {
    /// The VAD event
    pub event: VadEvent,
    /// Current RMS level (0.0 to 1.0)
    pub level: f32,
    /// Speech detection threshold
    pub threshold: f32,
    /// Milliseconds of silence (when in MaybeSilence state)
    pub silence_ms: u32,
    /// Silence duration needed to end speech
    pub silence_duration_ms: u32,
}

/// Voice Activity Detector state machine.
///
/// All durations are stream time: they are derived from the number of samples
/// processed and the sample rate passed to [`Vad::process_with_info`], never
/// from the wall clock. The same audio therefore yields the same events whether
/// it is fed faster than real time (files, pipes) or at real time (live mic).
pub struct Vad {
    config: VadConfig,
    state: VadState,
    /// Stream position (samples processed so far).
    position: u64,
    /// Stream position where the current run of silence began.
    silence_start: Option<u64>,
    /// Stream position where the current speech segment began.
    speech_start: Option<u64>,
}

impl Vad {
    /// Creates a new VAD instance with the given configuration.
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            state: VadState::Idle,
            position: 0,
            silence_start: None,
            speech_start: None,
        }
    }

    /// Processes audio samples and returns the corresponding VAD event.
    ///
    /// # Arguments
    /// * `samples` - Audio samples as 16-bit PCM
    /// * `sample_rate` - Sample rate in Hz (converts sample counts to durations)
    pub fn process(&mut self, samples: &[i16], sample_rate: u32) -> VadEvent {
        self.process_with_info(samples, sample_rate).event
    }

    /// Processes audio samples and returns detailed VAD result with level info.
    ///
    /// # Arguments
    /// * `samples` - Audio samples as 16-bit PCM
    /// * `sample_rate` - Sample rate in Hz (converts sample counts to durations)
    pub fn process_with_info(&mut self, samples: &[i16], sample_rate: u32) -> VadResult {
        let rms = calculate_rms(samples);
        let is_speech = rms > self.config.speech_threshold;
        let frame_start = self.position;
        self.position += samples.len() as u64;
        let ms = |from: u64, to: u64| samples_to_ms(to - from, sample_rate);

        let (event, silence_ms) = match self.state {
            VadState::Idle | VadState::Stopped => {
                if is_speech {
                    self.state = VadState::Speaking;
                    self.speech_start = Some(frame_start);
                    self.silence_start = None;
                    (VadEvent::SpeechStart, 0)
                } else {
                    // Stopped: remain idle, ready for the next utterance.
                    self.state = VadState::Idle;
                    (VadEvent::Silence, 0)
                }
            }
            VadState::Speaking | VadState::MaybeSilence if is_speech => {
                self.state = VadState::Speaking;
                self.silence_start = None;
                (VadEvent::Speech, 0)
            }
            VadState::Speaking | VadState::MaybeSilence => {
                self.state = VadState::MaybeSilence;
                let silence_start = *self.silence_start.get_or_insert(frame_start);
                let silence_elapsed = ms(silence_start, self.position);

                if silence_elapsed >= self.config.silence_duration_ms {
                    // Discard speech that was too short to be intentional (noise gate).
                    let speaking_ms = self
                        .speech_start
                        .map(|speech_start| ms(speech_start, silence_start))
                        .unwrap_or(0);
                    self.silence_start = None;
                    self.speech_start = None;
                    if speaking_ms < self.config.min_speech_ms {
                        self.state = VadState::Idle;
                        (VadEvent::Silence, 0)
                    } else {
                        self.state = VadState::Stopped;
                        (VadEvent::SpeechEnd, silence_elapsed)
                    }
                } else {
                    (VadEvent::Silence, silence_elapsed)
                }
            }
        };

        VadResult {
            event,
            level: rms,
            threshold: self.config.speech_threshold,
            silence_ms,
            silence_duration_ms: self.config.silence_duration_ms,
        }
    }

    /// Returns the current VAD state.
    pub fn state(&self) -> VadState {
        self.state
    }

    /// Resets the VAD to idle state.
    pub fn reset(&mut self) {
        self.state = VadState::Idle;
        self.silence_start = None;
        self.speech_start = None;
    }

    /// Updates the speech threshold without resetting state.
    pub fn set_threshold(&mut self, threshold: f32) {
        self.config.speech_threshold = threshold;
    }
}

/// Converts a sample count to whole milliseconds of stream time.
///
/// Saturates at `u32::MAX` ms (~49 days). `sample_rate` must be non-zero.
pub fn samples_to_ms(samples: u64, sample_rate: u32) -> u32 {
    u32::try_from(samples * 1000 / u64::from(sample_rate)).unwrap_or(u32::MAX)
}

/// Calculates the Root Mean Square (RMS) of audio samples.
///
/// # Arguments
/// * `samples` - Audio samples as 16-bit PCM
///
/// # Returns
/// Normalized RMS value (0.0 to 1.0), where:
/// - 0.0 represents silence
/// - ~0.707 represents a full-scale sine wave
/// - 1.0 represents maximum amplitude
pub fn calculate_rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }

    let sum_squares: f64 = samples
        .iter()
        .map(|&sample| {
            let normalized = sample as f64 / i16::MAX as f64;
            normalized * normalized
        })
        .sum();

    let mean_square = sum_squares / samples.len() as f64;
    mean_square.sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_silence(count: usize) -> Vec<i16> {
        vec![0i16; count]
    }

    fn make_speech(count: usize, amplitude: i16) -> Vec<i16> {
        vec![amplitude; count]
    }

    #[test]
    fn mock_clock_sleep_advances_virtual_time_by_the_requested_duration() {
        let clock = MockClock::new();
        let start = clock.now();

        clock.sleep(Duration::from_millis(16));
        clock.sleep(Duration::from_millis(16));

        assert_eq!(clock.now() - start, Duration::from_millis(32));
    }

    #[test]
    fn shared_clock_sleeps_on_the_clock_it_wraps() {
        let clock = Arc::new(MockClock::new());
        let start = clock.now();
        let shared: Arc<dyn Clock> = clock.clone();

        shared.sleep(Duration::from_millis(16));

        assert_eq!(clock.now() - start, Duration::from_millis(16));
    }

    #[test]
    fn test_rms_silence_is_zero() {
        let silence = make_silence(1000);
        let rms = calculate_rms(&silence);
        assert_eq!(rms, 0.0);
    }

    #[test]
    fn test_rms_max_amplitude() {
        let max_signal = make_speech(1000, i16::MAX);
        let rms = calculate_rms(&max_signal);
        assert!((rms - 1.0).abs() < 0.001, "RMS should be ~1.0, got {}", rms);
    }

    #[test]
    fn test_rms_negative_samples() {
        let negative_signal = make_speech(1000, i16::MIN);
        let rms = calculate_rms(&negative_signal);
        // Negative samples should produce the same RMS as positive (squared)
        assert!(rms > 0.99, "RMS should be ~1.0 for i16::MIN, got {}", rms);
    }

    #[test]
    fn test_rms_mixed_positive_negative() {
        let mut mixed = make_speech(500, 1000);
        mixed.extend(make_speech(500, -1000));
        let rms = calculate_rms(&mixed);
        // RMS of ±1000 should be around 1000/32767 ≈ 0.0305
        assert!(
            rms > 0.025 && rms < 0.035,
            "RMS should be ~0.0305, got {}",
            rms
        );
    }

    #[test]
    fn test_vad_starts_idle() {
        let config = VadConfig::default();
        let vad = Vad::new(config);
        assert_eq!(vad.state(), VadState::Idle);
    }

    #[test]
    fn test_vad_detects_speech_start() {
        let config = VadConfig::default();
        let mut vad = Vad::new(config);

        // Process silence first
        let silence = make_silence(1000);
        let event = vad.process(&silence, 16000);
        assert_eq!(event, VadEvent::Silence);
        assert_eq!(vad.state(), VadState::Idle);

        // Process speech - should trigger SpeechStart
        let speech = make_speech(1000, 3000); // RMS ~0.09, above 0.02 threshold
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::SpeechStart);
        assert_eq!(vad.state(), VadState::Speaking);
    }

    #[test]
    fn test_vad_stays_speaking_during_speech() {
        let config = VadConfig::default();
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);

        // First speech triggers start
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::SpeechStart);

        // Subsequent speech keeps speaking state
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::Speech);
        assert_eq!(vad.state(), VadState::Speaking);

        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::Speech);
        assert_eq!(vad.state(), VadState::Speaking);
    }

    #[test]
    fn test_vad_detects_silence_after_speech() {
        let config = VadConfig::default();
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // Start speaking
        vad.process(&speech, 16000);
        assert_eq!(vad.state(), VadState::Speaking);

        // Process silence - should enter MaybeSilence
        let event = vad.process(&silence, 16000);
        assert_eq!(event, VadEvent::Silence);
        assert_eq!(vad.state(), VadState::MaybeSilence);
    }

    #[test]
    fn test_vad_returns_to_speaking_if_speech_resumes() {
        let config = VadConfig::default();
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // Start speaking
        vad.process(&speech, 16000);

        // Brief silence
        vad.process(&silence, 16000);
        assert_eq!(vad.state(), VadState::MaybeSilence);

        // Resume speaking - should go back to Speaking
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::Speech);
        assert_eq!(vad.state(), VadState::Speaking);
    }

    #[test]
    fn test_vad_ends_speech_after_silence_duration() {
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100, // Short duration for testing
            min_speech_ms: 50,
        };
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // 1000 samples at 16 kHz = 62.5 ms of stream time per frame.
        // One speech frame (62 ms) exceeds min_speech_ms (50 ms).
        vad.process(&speech, 16000);
        assert_eq!(vad.state(), VadState::Speaking);

        // First silent frame: 62 ms of silence < 100 ms
        let result = vad.process_with_info(&silence, 16000);
        assert_eq!(result.event, VadEvent::Silence);
        assert_eq!(result.silence_ms, 62);
        assert_eq!(vad.state(), VadState::MaybeSilence);

        // Second silent frame: 125 ms of silence >= 100 ms -> SpeechEnd
        let result = vad.process_with_info(&silence, 16000);
        assert_eq!(result.event, VadEvent::SpeechEnd);
        assert_eq!(result.silence_ms, 125);
        assert_eq!(vad.state(), VadState::Stopped);
    }

    #[test]
    fn test_vad_reset_returns_to_idle() {
        let config = VadConfig::default();
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);

        // Start speaking
        vad.process(&speech, 16000);
        assert_eq!(vad.state(), VadState::Speaking);

        // Reset
        vad.reset();
        assert_eq!(vad.state(), VadState::Idle);

        // Process speech again - should trigger SpeechStart
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::SpeechStart);
    }

    #[test]
    fn test_vad_stopped_transitions_to_idle_on_silence() {
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100,
            min_speech_ms: 50,
        };
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // Get to Stopped state (62 ms speech, then 125 ms silence)
        vad.process(&speech, 16000);
        vad.process(&silence, 16000);
        vad.process(&silence, 16000);
        assert_eq!(vad.state(), VadState::Stopped);

        // Next silence frame should transition to Idle (ready for next utterance)
        let event = vad.process(&silence, 16000);
        assert_eq!(event, VadEvent::Silence);
        assert_eq!(vad.state(), VadState::Idle);
    }

    #[test]
    fn test_vad_detects_new_speech_after_stopped() {
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100,
            min_speech_ms: 50,
        };
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // First utterance: speak → stop (62 ms speech, then 125 ms silence)
        vad.process(&speech, 16000);
        assert_eq!(vad.state(), VadState::Speaking);
        vad.process(&silence, 16000);
        let event = vad.process(&silence, 16000);
        assert_eq!(event, VadEvent::SpeechEnd);
        assert_eq!(vad.state(), VadState::Stopped);

        // Second utterance: should detect new speech
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::SpeechStart);
        assert_eq!(vad.state(), VadState::Speaking);

        // Continue speaking
        let event = vad.process(&speech, 16000);
        assert_eq!(event, VadEvent::Speech);
        assert_eq!(vad.state(), VadState::Speaking);
    }

    #[test]
    fn test_vad_multiple_utterances() {
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100,
            min_speech_ms: 50,
        };
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // Three complete utterances
        for i in 0..3 {
            // Start speech
            let event = vad.process(&speech, 16000);
            assert_eq!(event, VadEvent::SpeechStart, "Utterance {} should start", i);

            // Continue speech (125 ms total > min_speech_ms)
            let event = vad.process(&speech, 16000);
            assert_eq!(event, VadEvent::Speech, "Utterance {} should continue", i);

            // Silence
            vad.process(&silence, 16000);
            let event = vad.process(&silence, 16000);
            assert_eq!(event, VadEvent::SpeechEnd, "Utterance {} should end", i);

            // One more silence frame to transition Stopped → Idle
            vad.process(&silence, 16000);
        }
    }

    #[test]
    fn test_vad_discards_speech_shorter_than_min_speech_ms() {
        // Speech that does not meet min_speech_ms should be discarded (treated as noise).
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100,
            min_speech_ms: 200, // Require 200ms of speech
        };
        let mut vad = Vad::new(config);

        let speech = make_speech(1000, 3000);
        let silence = make_silence(1000);

        // Speak for only 62 ms (below 200 ms min)
        vad.process(&speech, 16000);
        assert_eq!(vad.state(), VadState::Speaking);

        // Silence starts
        vad.process(&silence, 16000);
        assert_eq!(vad.state(), VadState::MaybeSilence);

        // 125 ms of silence passes silence_duration_ms.
        // Should be discarded as too-short speech → returns to Idle, not Stopped
        let event = vad.process(&silence, 16000);
        assert_eq!(
            event,
            VadEvent::Silence,
            "Speech shorter than min_speech_ms should be discarded"
        );
        assert_eq!(
            vad.state(),
            VadState::Idle,
            "After discarding short speech, VAD should return to Idle"
        );
    }

    #[test]
    fn test_vad_durations_follow_sample_rate() {
        // The same 1000-sample frames last 125 ms at 8 kHz, so one silent frame
        // already satisfies silence_duration_ms = 100 and ends speech.
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 100,
            min_speech_ms: 100,
        };
        let mut vad = Vad::new(config);

        assert_eq!(
            vad.process(&make_speech(1000, 3000), 8000),
            VadEvent::SpeechStart
        );
        let result = vad.process_with_info(&make_silence(1000), 8000);
        assert_eq!(result.event, VadEvent::SpeechEnd);
        assert_eq!(result.silence_ms, 125);
        assert_eq!(vad.state(), VadState::Stopped);
    }

    #[test]
    fn test_vad_frame_size_does_not_change_stream_durations() {
        // 300 ms of speech then 300 ms of silence, delivered as 10 ms frames
        // (live mic callback size) or as one 300 ms block per phase: speech
        // ends on the silent sample that reaches silence_duration_ms either way.
        let config = VadConfig {
            speech_threshold: 0.02,
            silence_duration_ms: 300,
            min_speech_ms: 300,
        };
        let mut small = Vad::new(config);
        let mut events = Vec::new();
        for _ in 0..30 {
            events.push(small.process(&make_speech(160, 3000), 16000));
        }
        for _ in 0..30 {
            events.push(small.process(&make_silence(160), 16000));
        }
        assert_eq!(events.first(), Some(&VadEvent::SpeechStart));
        assert_eq!(events.last(), Some(&VadEvent::SpeechEnd));
        assert_eq!(
            events.iter().filter(|e| **e == VadEvent::SpeechEnd).count(),
            1
        );

        let mut block = Vad::new(config);
        assert_eq!(
            block.process(&make_speech(4800, 3000), 16000),
            VadEvent::SpeechStart
        );
        let result = block.process_with_info(&make_silence(4800), 16000);
        assert_eq!(result.event, VadEvent::SpeechEnd);
        assert_eq!(result.silence_ms, 300);
    }

    #[test]
    fn test_samples_to_ms() {
        assert_eq!(samples_to_ms(16000, 16000), 1000);
        assert_eq!(samples_to_ms(1600, 16000), 100);
        assert_eq!(samples_to_ms(1000, 16000), 62);
        assert_eq!(samples_to_ms(48000, 48000), 1000);
        assert_eq!(samples_to_ms(0, 16000), 0);
        assert_eq!(samples_to_ms(u64::MAX / 1000, 1), u32::MAX);
    }

    #[test]
    fn test_calculate_rms_empty_samples() {
        let empty: Vec<i16> = vec![];
        let rms = calculate_rms(&empty);
        assert_eq!(rms, 0.0);
    }
}
