//! Adaptive chunker with gap-shrinking algorithm for natural speech segmentation.
//!
//! Uses research-based thresholds to find natural break points in speech,
//! becoming more aggressive about finding gaps as speech duration increases.
//!
//! All durations are stream time (samples / `sample_rate`), never wall-clock time,
//! so the same audio yields the same chunks whether it is fed in real time (mic)
//! or faster (file, pipe).

use crate::audio::vad::samples_to_ms;
use crate::defaults;
use std::collections::VecDeque;

/// Configuration for the adaptive chunker.
#[derive(Debug, Clone)]
pub struct AdaptiveChunkerConfig {
    /// Target duration before actively looking for gaps (ms)
    pub target_chunk_ms: u32,
    /// Maximum duration before forcing a chunk emit (ms)
    pub max_chunk_ms: u32,
    /// Gap required at target_chunk_ms (ms)
    pub initial_gap_ms: u32,
    /// Minimum gap threshold floor (ms) - never go below this
    pub min_gap_ms: u32,
    /// Audio sample rate for duration calculations
    pub sample_rate: u32,
    /// Pre-speech ring buffer duration (ms). Silence kept while idle, prepended on speech start.
    pub pre_speech_ms: u32,
    /// Minimum trailing silence (ms) included before emitting a chunk.
    pub post_speech_ms: u32,
}

impl Default for AdaptiveChunkerConfig {
    fn default() -> Self {
        Self {
            target_chunk_ms: 2500,
            max_chunk_ms: 6000,
            initial_gap_ms: 400,
            min_gap_ms: 80,
            sample_rate: 16000,
            pre_speech_ms: defaults::PRE_SPEECH_MS,
            post_speech_ms: defaults::POST_SPEECH_MS,
        }
    }
}

/// State of the chunker
enum ChunkerState {
    /// Waiting for speech to start
    Idle,
    /// Accumulating speech audio
    Accumulating {
        /// Pre-speech samples followed by everything fed since speech started.
        samples: Vec<i16>,
        /// Number of leading pre-speech samples; excluded from the speech duration.
        pre_speech_len: usize,
    },
}

/// Adaptive chunker that emits audio chunks at natural break points.
pub struct AdaptiveChunker {
    config: AdaptiveChunkerConfig,
    state: ChunkerState,
    /// Ring buffer holding recent silence samples while idle.
    pre_buffer: VecDeque<i16>,
    /// Pre-buffer capacity in samples (calculated once at construction).
    pre_buffer_capacity: usize,
}

impl AdaptiveChunker {
    pub fn new(config: AdaptiveChunkerConfig) -> Self {
        let pre_buffer_capacity =
            (config.pre_speech_ms as usize * config.sample_rate as usize) / 1000;
        Self {
            config,
            state: ChunkerState::Idle,
            pre_buffer: VecDeque::with_capacity(pre_buffer_capacity),
            pre_buffer_capacity,
        }
    }

    /// Returns a fresh chunker whose durations are measured at `sample_rate`.
    pub fn with_sample_rate(self, sample_rate: u32) -> Self {
        Self::new(AdaptiveChunkerConfig {
            sample_rate,
            ..self.config
        })
    }

    /// Feed a frame with VAD annotation. Returns Some(chunk) when ready to emit.
    ///
    /// # Arguments
    /// * `is_speech` - VAD says this frame contains speech
    /// * `samples` - Audio samples
    /// * `current_silence_ms` - Stream time of trailing silence, including this frame
    pub fn feed(
        &mut self,
        is_speech: bool,
        samples: &[i16],
        current_silence_ms: u32,
    ) -> Option<Vec<i16>> {
        match &mut self.state {
            ChunkerState::Idle => {
                if is_speech {
                    let pre_speech_len = self.pre_buffer.len();
                    let mut initial = Vec::with_capacity(pre_speech_len + samples.len());
                    initial.extend(self.pre_buffer.drain(..));
                    initial.extend_from_slice(samples);
                    self.state = ChunkerState::Accumulating {
                        samples: initial,
                        pre_speech_len,
                    };
                } else if self.pre_buffer_capacity > 0 {
                    self.pre_buffer.extend(samples.iter().copied());
                    let overflow = self
                        .pre_buffer
                        .len()
                        .saturating_sub(self.pre_buffer_capacity);
                    if overflow > 0 {
                        self.pre_buffer.drain(..overflow);
                    }
                }
                None
            }
            ChunkerState::Accumulating {
                samples: buffer,
                pre_speech_len,
            } => {
                // Always add samples to buffer
                buffer.extend_from_slice(samples);

                // Stream time since speech started, including this frame
                let duration_ms = samples_to_ms(
                    (buffer.len() - *pre_speech_len) as u64,
                    self.config.sample_rate,
                );

                // Calculate required gap inline (to avoid borrow conflict with self.state)
                let required_gap = Self::calculate_required_gap_static(
                    duration_ms,
                    self.config.target_chunk_ms,
                    self.config.initial_gap_ms,
                    self.config.min_gap_ms,
                );

                // Check if should emit
                let should_emit = if duration_ms >= self.config.max_chunk_ms {
                    // Force emit at max duration
                    true
                } else {
                    // Check gap threshold
                    current_silence_ms >= required_gap.max(self.config.post_speech_ms)
                };

                if should_emit {
                    // Emit chunk and reset to idle
                    let chunk = std::mem::take(buffer);
                    self.state = ChunkerState::Idle;
                    Some(chunk)
                } else {
                    None
                }
            }
        }
    }

    /// Force emit any accumulated audio (for shutdown).
    pub fn flush(&mut self) -> Option<Vec<i16>> {
        match &mut self.state {
            ChunkerState::Idle => None,
            ChunkerState::Accumulating { samples, .. } => {
                let chunk = std::mem::take(samples);
                self.state = ChunkerState::Idle;
                Some(chunk)
            }
        }
    }

    /// Calculate the required silence gap for a given speech duration.
    /// This is the core algorithm - linear interpolation between defined points.
    ///
    /// Gap threshold formula (based on speech research):
    /// - At 2500ms of speech: require 400ms silence gap (sentence boundaries)
    /// - At 3000ms: require 250ms gap (clause boundaries)
    /// - At 3500ms: require 150ms gap (inter-word gaps)
    /// - At 4000ms: require 100ms gap (safe minimum)
    /// - At 4500ms+: require 80ms gap (floor - never lower, to avoid mid-word cuts)
    pub fn required_gap_ms(&self, speech_duration_ms: u32) -> u32 {
        Self::calculate_required_gap_static(
            speech_duration_ms,
            self.config.target_chunk_ms,
            self.config.initial_gap_ms,
            self.config.min_gap_ms,
        )
    }

    /// Static version of required_gap calculation to avoid borrow conflicts.
    fn calculate_required_gap_static(
        speech_duration_ms: u32,
        target_chunk_ms: u32,
        initial_gap_ms: u32,
        min_gap_ms: u32,
    ) -> u32 {
        // Define interpolation points (duration_ms, gap_ms)
        const POINTS: [(u32, u32); 5] = [
            (2500, 400),
            (3000, 250),
            (3500, 150),
            (4000, 100),
            (4500, 80),
        ];

        // Below target: not actively looking for gaps yet
        if speech_duration_ms < target_chunk_ms {
            return initial_gap_ms;
        }

        // Find the two points to interpolate between
        for i in 0..POINTS.len() - 1 {
            let (d1, g1) = POINTS[i];
            let (d2, g2) = POINTS[i + 1];

            if speech_duration_ms <= d2 {
                // Linear interpolation between points
                if speech_duration_ms <= d1 {
                    return g1;
                }

                let duration_range = d2 - d1;
                let gap_range = g1 as i32 - g2 as i32; // Can be negative
                let progress = speech_duration_ms - d1;

                let interpolated_gap =
                    g1 as i32 - (gap_range * progress as i32) / duration_range as i32;
                return interpolated_gap.max(min_gap_ms as i32) as u32;
            }
        }

        // Beyond last point: use minimum gap (floor)
        min_gap_ms
    }

    /// Reset to idle state.
    pub fn reset(&mut self) {
        self.state = ChunkerState::Idle;
        self.pre_buffer.clear();
    }

    /// Get current accumulated duration in ms (for testing/debugging).
    pub fn accumulated_duration_ms(&self) -> u32 {
        match &self.state {
            ChunkerState::Idle => 0,
            ChunkerState::Accumulating { samples, .. } => {
                samples_to_ms(samples.len() as u64, self.config.sample_rate)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn test_required_gap_at_target() {
        let config = make_test_config();
        let chunker = AdaptiveChunker::new(config);

        // At exactly 2500ms, gap should be 400ms
        assert_eq!(chunker.required_gap_ms(2500), 400);
    }

    #[test]
    fn test_required_gap_interpolation() {
        let config = make_test_config();
        let chunker = AdaptiveChunker::new(config);

        // At 3250ms (halfway between 3000 and 3500), gap should be ~200ms
        // 3000ms -> 250ms, 3500ms -> 150ms
        // Midpoint: (250 + 150) / 2 = 200ms
        let gap = chunker.required_gap_ms(3250);
        assert!((195..=205).contains(&gap), "Expected ~200ms, got {}", gap);
    }

    #[test]
    fn test_required_gap_at_floor() {
        let config = make_test_config();
        let chunker = AdaptiveChunker::new(config);

        // At 5000ms (well past 4500ms), gap should be at floor (80ms)
        assert_eq!(chunker.required_gap_ms(5000), 80);
    }

    #[test]
    fn test_accumulates_during_speech() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let samples = vec![1, 2, 3, 4, 5];

        // First speech frame
        let result = chunker.feed(true, &samples, 0);
        assert!(result.is_none());

        // Second speech frame
        let result = chunker.feed(true, &samples, 0);
        assert!(result.is_none());

        // Should have accumulated 10 samples (5 + 5)
        // Duration calculation: 10 samples * 1000ms / 16000 samples/sec = 0.625ms
        // But since it's less than 1ms, expect 0
        assert_eq!(chunker.accumulated_duration_ms(), 0);
    }

    #[test]
    fn test_emits_on_gap_threshold() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let second: Vec<i16> = (0..16000).map(|i| i as i16).collect();
        let tenth = vec![0i16; 1600]; // 100 ms at 16 kHz

        // 3 s of speech: still below max, no silence yet
        for _ in 0..3 {
            assert_eq!(chunker.feed(true, &second, 0), None);
        }

        // Speech duration 3100 ms -> required gap 230 ms; 229 ms is not enough
        assert_eq!(chunker.feed(false, &tenth, 229), None);

        // Speech duration 3200 ms -> required gap 210 ms; 210 ms emits
        let chunk = chunker
            .feed(false, &tenth, 210)
            .expect("should emit when silence >= required gap");
        // Samples are always appended before the emit check
        assert_eq!(chunk.len(), 3 * 16000 + 2 * 1600);
        assert_eq!(chunk[..16000], second[..]);
    }

    #[test]
    fn test_emits_on_max_duration() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let samples: Vec<i16> = (0..16000).map(|i| i as i16).collect(); // 1 s

        // 1 s .. 5 s of speech: below max_chunk_ms (6000)
        for second in 1..=5 {
            assert_eq!(
                chunker.feed(true, &samples, 0),
                None,
                "should not emit at {second} s"
            );
        }

        // 6 s of speech reaches max_chunk_ms and forces an emit
        let chunk = chunker
            .feed(true, &samples, 0)
            .expect("should force emit at max duration");
        assert_eq!(chunk.len(), 6 * 16000);
        assert_eq!(chunker.accumulated_duration_ms(), 0, "idle after emit");
    }

    #[test]
    fn test_speech_duration_excludes_pre_speech_buffer() {
        let config = AdaptiveChunkerConfig {
            max_chunk_ms: 5050,
            pre_speech_ms: 100,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let pre_speech = vec![7i16; 1600]; // 100 ms
        let second = vec![42i16; 16000];
        assert_eq!(chunker.feed(false, &pre_speech, 0), None);

        // 5000 ms of speech + 100 ms pre-speech: only speech counts toward max_chunk_ms
        for _ in 0..5 {
            assert_eq!(chunker.feed(true, &second, 0), None);
        }
        assert_eq!(chunker.accumulated_duration_ms(), 5100);

        // 6000 ms of speech >= 5050 ms forces the emit
        let chunk = chunker
            .feed(true, &second, 0)
            .expect("should force emit past max_chunk_ms");
        assert_eq!(chunk.len(), 1600 + 6 * 16000);
        assert_eq!(chunk[0], 7, "chunk starts with the pre-speech buffer");
    }

    #[test]
    fn test_with_sample_rate_measures_durations_at_that_rate() {
        // 48000 samples are 1 s at 48 kHz but 3 s at the 16 kHz default.
        let mut chunker = AdaptiveChunker::new(make_test_config()).with_sample_rate(48000);
        let second_48k = vec![42i16; 48000];

        for _ in 0..5 {
            assert_eq!(chunker.feed(true, &second_48k, 0), None);
        }
        assert_eq!(chunker.accumulated_duration_ms(), 5000);
        let chunk = chunker
            .feed(true, &second_48k, 0)
            .expect("6 s at 48 kHz reaches max_chunk_ms");
        assert_eq!(chunk.len(), 6 * 48000);
    }

    #[test]
    fn test_ignores_silence_before_speech() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let samples = vec![0, 0, 0, 0, 0];

        // Feed silence - should not accumulate
        let result = chunker.feed(false, &samples, 100);
        assert!(result.is_none());
        assert_eq!(chunker.accumulated_duration_ms(), 0);
    }

    #[test]
    fn test_flush_returns_accumulated() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let samples = vec![1, 2, 3, 4, 5];

        // Feed some speech
        chunker.feed(true, &samples, 0);
        chunker.feed(true, &samples, 0);

        // Flush should return accumulated samples
        let result = chunker.flush();
        assert!(result.is_some());
        let chunk = result.unwrap();
        assert_eq!(chunk.len(), 10); // 2 feeds of 5 samples each

        // After flush, should be idle
        assert_eq!(chunker.accumulated_duration_ms(), 0);
    }

    #[test]
    fn test_reset_clears_state() {
        let config = make_test_config();
        let mut chunker = AdaptiveChunker::new(config);

        let samples = vec![1, 2, 3, 4, 5];

        // Feed some speech
        chunker.feed(true, &samples, 0);

        // Reset
        chunker.reset();

        // Should be idle, no accumulated samples
        assert_eq!(chunker.accumulated_duration_ms(), 0);

        // Flush should return nothing
        let result = chunker.flush();
        assert!(result.is_none());
    }

    #[test]
    fn test_pre_speech_buffer_prepends_silence() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 100,
            post_speech_ms: 0,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let silence: Vec<i16> = vec![99; 800];
        let result = chunker.feed(false, &silence, 50);
        assert!(result.is_none());

        let speech: Vec<i16> = vec![42; 160];
        let result = chunker.feed(true, &speech, 0);
        assert!(result.is_none());

        let chunk = chunker.flush().expect("should have accumulated samples");

        assert_eq!(chunk.len(), 800 + 160);
        assert_eq!(chunk[0], 99, "first sample should be from pre-buffer");
        assert_eq!(chunk[799], 99, "last pre-buffer sample should be 99");
        assert_eq!(chunk[800], 42, "first speech sample should be 42");
    }

    #[test]
    fn test_pre_speech_buffer_capacity_limit() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 100,
            post_speech_ms: 0,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let silence: Vec<i16> = vec![11; 3200];
        chunker.feed(false, &silence, 200);

        let speech: Vec<i16> = vec![42; 160];
        chunker.feed(true, &speech, 0);

        let chunk = chunker.flush().expect("should have accumulated samples");

        assert_eq!(chunk.len(), 1600 + 160);
    }

    #[test]
    fn test_post_speech_gap_floor() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 0,
            post_speech_ms: 150,
            min_gap_ms: 80,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let samples: Vec<i16> = (0..16000).map(|i| i as i16).collect();
        let tenth = vec![0i16; 1600]; // 100 ms

        // Feed 3 seconds of speech
        for _ in 0..3 {
            assert_eq!(chunker.feed(true, &samples, 0), None);
        }

        // At 3100 ms required_gap=230 ms, above post_speech_ms=150 ms: 200 ms is not enough
        assert_eq!(chunker.feed(false, &tenth, 200), None);

        // At 3200 ms required_gap=210 ms: 300 ms emits
        let chunk = chunker
            .feed(false, &tenth, 300)
            .expect("should emit when silence >= max(required_gap, post_speech_ms)");
        assert_eq!(chunk.len(), 3 * 16000 + 2 * 1600);
    }

    #[test]
    fn test_post_speech_gap_floor_blocks_early_emit() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 0,
            post_speech_ms: 150,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let samples: Vec<i16> = (0..16000).map(|i| i as i16).collect();
        let tenth = vec![0i16; 1600]; // 100 ms

        // Feed 5 seconds of speech (well past target, gap shrinks toward floor of 80ms)
        for _ in 0..5 {
            assert_eq!(chunker.feed(true, &samples, 0), None);
        }

        // At 5100 ms required_gap=80 ms (floor), but post_speech_ms=150 ms.
        // 100 ms silence should NOT emit (100 < 150)
        assert_eq!(
            chunker.feed(false, &tenth, 100),
            None,
            "should not emit when silence < post_speech_ms"
        );

        // 150 ms silence SHOULD emit
        let chunk = chunker
            .feed(false, &tenth, 150)
            .expect("should emit when silence >= post_speech_ms");
        assert_eq!(chunk.len(), 5 * 16000 + 2 * 1600);
    }

    #[test]
    fn test_first_frame_speech_empty_pre_buffer() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 250,
            post_speech_ms: 0,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let speech: Vec<i16> = vec![42; 160];
        let result = chunker.feed(true, &speech, 0);
        assert!(result.is_none());

        let chunk = chunker.flush().expect("should have the speech frame");
        assert_eq!(chunk.len(), 160);
        assert_eq!(chunk[0], 42);
    }

    #[test]
    fn test_flush_idle_with_pre_buffer_returns_none() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 250,
            post_speech_ms: 0,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let silence: Vec<i16> = vec![0; 1600];
        chunker.feed(false, &silence, 100);

        assert!(chunker.flush().is_none());
    }

    #[test]
    fn test_pre_buffer_empty_during_accumulation() {
        let config = AdaptiveChunkerConfig {
            pre_speech_ms: 100,
            post_speech_ms: 0,
            ..make_test_config()
        };
        let mut chunker = AdaptiveChunker::new(config);

        let silence: Vec<i16> = vec![99; 800];
        chunker.feed(false, &silence, 50);

        let speech: Vec<i16> = vec![42; 160];
        chunker.feed(true, &speech, 0);

        let silence2: Vec<i16> = vec![77; 160];
        chunker.feed(false, &silence2, 10);

        let speech2: Vec<i16> = vec![55; 160];
        chunker.feed(true, &speech2, 0);

        let chunk = chunker.flush().expect("should have accumulated samples");

        assert_eq!(chunk.len(), 1280);
        assert_eq!(chunk[0], 99);
        assert_eq!(chunk[800], 42);
        assert_eq!(chunk[960], 77);
        assert_eq!(chunk[1120], 55);
    }
}
