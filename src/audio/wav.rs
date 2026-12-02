//! WAV file audio source for pipe mode and `transcribe-file`.

use crate::audio::recorder::AudioSource;
use crate::defaults::SAMPLE_RATE;
use crate::error::{Result, VoicshError};
use std::io::{Cursor, Read};
use std::path::Path;
use std::time::Duration;

/// The audio input voicsh accepts (pipe mode and `transcribe-file`).
pub const SUPPORTED_INPUT: &str = "voicsh reads WAV only: 8/16/24/32-bit integer or 32-bit float PCM, any sample rate and channel count.";

/// How to turn any other audio or video file into a WAV voicsh reads.
pub const CONVERT_TO_WAV_HINT: &str =
    "Convert other formats with: ffmpeg -i INPUT -vn -ac 1 -ar 16000 OUTPUT.wav";

/// Bytes needed to recognise every signature in [`NON_WAV_SIGNATURES`].
const SNIFF_LEN: usize = 12;

/// Magic bytes of common non-WAV containers: (offset, signature, format name).
const NON_WAV_SIGNATURES: &[(usize, &[u8], &str)] = &[
    (0, b"ID3", "MP3"),
    (0, b"fLaC", "FLAC"),
    (0, b"OggS", "Ogg (Vorbis/Opus)"),
    (4, b"ftyp", "MP4/M4A"),
    (0, &[0x1A, 0x45, 0xDF, 0xA3], "Matroska/WebM"),
    (
        0,
        &[0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11],
        "ASF (WMA/WMV)",
    ),
    (0, b"#!AMR", "AMR"),
    (0, b"RF64", "RF64"),
    (8, b"AVI ", "AVI"),
    (8, b"AIFF", "AIFF"),
    (8, b"AIFC", "AIFF"),
];

/// Names the container format of `header` when it is recognisably not WAV.
///
/// Returns `None` for RIFF/WAVE and for anything unrecognised; the WAV parser
/// reports those.
fn detect_non_wav_format(header: &[u8]) -> Option<&'static str> {
    if header.starts_with(b"RIFF") && header.get(8..12) == Some(b"WAVE".as_slice()) {
        return None;
    }
    let signature = NON_WAV_SIGNATURES
        .iter()
        .find(|(offset, magic, _)| header.get(*offset..offset + magic.len()) == Some(*magic));
    if let Some((_, _, name)) = signature {
        return Some(name);
    }
    match header {
        // MPEG audio frame sync (11 set bits); layer bits 00 mark AAC in ADTS.
        [0xFF, second, ..] if second & 0xE0 == 0xE0 => Some(if second & 0x06 == 0 {
            "AAC (ADTS)"
        } else {
            "MP3"
        }),
        _ => None,
    }
}

/// Error for input voicsh cannot decode, naming what it reads and the fix.
fn unsupported_input(problem: &str) -> VoicshError {
    // hound's own messages sometimes end in a period; avoid "..".
    let problem = problem.trim_end_matches('.');
    VoicshError::AudioCapture {
        message: format!("{problem}. {SUPPORTED_INPUT} {CONVERT_TO_WAV_HINT}"),
    }
}

type SniffedWavReader<R> = hound::WavReader<std::io::Chain<Cursor<Vec<u8>>, R>>;

/// Opens a WAV stream, rejecting other formats by their magic bytes first.
fn open_wav<R: Read>(mut reader: R) -> Result<SniffedWavReader<R>> {
    let mut header = Vec::with_capacity(SNIFF_LEN);
    (&mut reader)
        .take(SNIFF_LEN as u64)
        .read_to_end(&mut header)
        .map_err(|e| VoicshError::AudioCapture {
            message: format!("Failed to read audio input: {e}"),
        })?;
    if let Some(format) = detect_non_wav_format(&header) {
        return Err(unsupported_input(&format!("Input is {format}, not WAV")));
    }
    let wav_reader = hound::WavReader::new(Cursor::new(header).chain(reader))
        .map_err(|e| unsupported_input(&format!("Failed to parse WAV file: {e}")))?;
    if wav_reader.spec().sample_rate == 0 {
        return Err(unsupported_input(
            "Failed to parse WAV file: sample rate is 0",
        ));
    }
    Ok(wav_reader)
}

/// Reads all samples as 16-bit, whatever the stored width or format.
fn decode_to_i16<R: Read>(wav_reader: hound::WavReader<R>) -> Result<Vec<i16>> {
    let spec = wav_reader.spec();
    let decoded: hound::Result<Vec<i16>> = match spec.sample_format {
        hound::SampleFormat::Int => wav_reader
            .into_samples::<i32>()
            .map(|sample| sample.map(|value| int_to_i16(value, spec.bits_per_sample)))
            .collect(),
        hound::SampleFormat::Float => wav_reader
            .into_samples::<f32>()
            .map(|sample| sample.map(float_to_i16))
            .collect(),
    };
    decoded.map_err(|e| {
        unsupported_input(&format!(
            "Failed to read WAV samples (the file may be truncated): {e}"
        ))
    })
}

/// Rescales a signed integer sample `bits` wide (8 to 32) to 16 bits.
fn int_to_i16(value: i32, bits: u16) -> i16 {
    if bits <= 16 {
        (value << (16 - bits)) as i16
    } else {
        (value >> (bits - 16)) as i16
    }
}

/// Scales a float sample in [-1.0, 1.0] to 16 bits; `as` saturates and maps NaN to 0.
fn float_to_i16(value: f32) -> i16 {
    (value * 32768.0).round() as i16
}

/// Averages each interleaved frame of `channels` samples into one mono sample.
fn downmix_to_mono(interleaved: Vec<i16>, channels: u16) -> Vec<i16> {
    if channels <= 1 {
        return interleaved;
    }
    let divisor = i32::from(channels);
    interleaved
        .chunks_exact(usize::from(channels))
        .map(|frame| {
            let sum: i32 = frame.iter().map(|&sample| i32::from(sample)).sum();
            (sum / divisor) as i16
        })
        .collect()
}

/// Reads only the header of the WAV file at `path` and returns its duration.
///
/// Fails with the same friendly error as decoding when the file is not a WAV
/// voicsh reads, so callers can reject it before doing any work.
pub fn probe_wav_duration(path: &Path) -> Result<Duration> {
    let file = std::fs::File::open(path).map_err(|e| VoicshError::AudioCapture {
        message: format!(
            "Cannot open {}: {e}. Check the path and its permissions.",
            path.display()
        ),
    })?;
    let wav_reader = open_wav(std::io::BufReader::new(file))?;
    let frames = f64::from(wav_reader.duration());
    Ok(Duration::from_secs_f64(
        frames / f64::from(wav_reader.spec().sample_rate),
    ))
}

/// Audio source that reads from WAV file data.
/// Decodes every [`SUPPORTED_INPUT`] format to 16 kHz mono.
pub struct WavAudioSource {
    samples: Vec<i16>,
    position: usize,
    chunk_size: usize,
}

impl WavAudioSource {
    /// Create from any reader (for testing/flexibility).
    pub fn from_reader(reader: Box<dyn Read + Send>) -> Result<Self> {
        let wav_reader = open_wav(reader)?;
        let spec = wav_reader.spec();
        let mono_samples = downmix_to_mono(decode_to_i16(wav_reader)?, spec.channels);
        let samples = if spec.sample_rate == SAMPLE_RATE {
            mono_samples
        } else {
            resample(&mono_samples, spec.sample_rate, SAMPLE_RATE)
        };

        Ok(Self {
            samples,
            position: 0,
            // 100ms chunks at 16kHz
            chunk_size: 1600,
        })
    }

    /// Consume the source and return all samples as a single buffer.
    pub fn into_samples(self) -> Vec<i16> {
        self.samples
    }

    /// Create from stdin.
    pub fn from_stdin() -> Result<Self> {
        // Read all data from stdin into memory first (StdinLock is not Send)
        let mut buffer = Vec::new();
        std::io::stdin()
            .lock()
            .read_to_end(&mut buffer)
            .map_err(|e| VoicshError::AudioCapture {
                message: format!("Failed to read from stdin: {}", e),
            })?;

        Self::from_reader(Box::new(Cursor::new(buffer)))
    }
}

impl AudioSource for WavAudioSource {
    fn start(&mut self) -> Result<()> {
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        Ok(())
    }

    fn is_finite(&self) -> bool {
        true
    }

    fn read_samples(&mut self) -> Result<Vec<i16>> {
        if self.position >= self.samples.len() {
            return Ok(Vec::new());
        }

        let end = std::cmp::min(self.position + self.chunk_size, self.samples.len());
        let chunk = self.samples[self.position..end].to_vec();
        self.position = end;

        Ok(chunk)
    }
}

/// Simple linear interpolation resampling.
pub(crate) fn resample(samples: &[i16], from_rate: u32, to_rate: u32) -> Vec<i16> {
    if from_rate == to_rate {
        return samples.to_vec();
    }

    let ratio = from_rate as f64 / to_rate as f64;
    let output_len = (samples.len() as f64 / ratio).ceil() as usize;

    (0..output_len)
        .map(|i| {
            let source_pos = i as f64 * ratio;
            let source_idx = source_pos.floor() as usize;
            let fraction = source_pos - source_idx as f64;

            if source_idx + 1 >= samples.len() {
                samples[source_idx]
            } else {
                let left = samples[source_idx] as f64;
                let right = samples[source_idx + 1] as f64;
                (left + (right - left) * fraction) as i16
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_wav_data(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for &s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        cursor.into_inner()
    }

    #[test]
    fn from_reader_16khz_mono_matches_exactly() {
        let input_samples = vec![100i16, 200, 300, 400, 500];
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        assert_eq!(source.samples, input_samples);
        assert_eq!(source.position, 0);
        assert_eq!(source.chunk_size, 1600);
    }

    #[test]
    fn from_reader_16khz_stereo_downmixes_to_mono() {
        // Stereo pairs: (100, 200), (300, 400), (500, 600)
        let stereo_samples = vec![100i16, 200, 300, 400, 500, 600];
        let wav_data = make_wav_data(16000, 2, &stereo_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // Expected mono: (100+200)/2=150, (300+400)/2=350, (500+600)/2=550
        assert_eq!(source.samples, vec![150i16, 350, 550]);
    }

    #[test]
    fn from_reader_48khz_mono_resamples_to_16khz() {
        // 48kHz input: 3 samples for each 16kHz sample
        let input_samples = vec![0i16; 48000]; // 1 second at 48kHz
        let wav_data = make_wav_data(48000, 1, &input_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // Should be resampled to ~16000 samples
        assert!(source.samples.len() >= 15900 && source.samples.len() <= 16100);
    }

    #[test]
    fn from_reader_44100hz_mono_resamples_correctly() {
        let input_samples = vec![1000i16; 44100]; // 1 second at 44.1kHz
        let wav_data = make_wav_data(44100, 1, &input_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // Should be resampled to ~16000 samples
        assert!(source.samples.len() >= 15900 && source.samples.len() <= 16100);
        // Values should be close to original
        assert!(source.samples.iter().all(|&s| (900..=1100).contains(&s)));
    }

    #[test]
    fn read_samples_returns_chunks_of_correct_size() {
        let input_samples = vec![1i16; 5000]; // More than one chunk
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let mut source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // First read should return 1600 samples
        let chunk1 = source.read_samples().unwrap();
        assert_eq!(chunk1.len(), 1600);

        // Second read should return another 1600 samples
        let chunk2 = source.read_samples().unwrap();
        assert_eq!(chunk2.len(), 1600);

        // Third read should return another 1600 samples
        let chunk3 = source.read_samples().unwrap();
        assert_eq!(chunk3.len(), 1600);

        // Fourth read should return remaining 200 samples (5000 - 3*1600 = 200)
        let chunk4 = source.read_samples().unwrap();
        assert_eq!(chunk4.len(), 200);
    }

    #[test]
    fn read_samples_returns_empty_vec_at_eof() {
        let input_samples = vec![1i16; 100]; // Small amount
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let mut source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // First read returns all samples
        let chunk1 = source.read_samples().unwrap();
        assert_eq!(chunk1.len(), 100);

        // Subsequent reads return empty
        let chunk2 = source.read_samples().unwrap();
        assert_eq!(chunk2.len(), 0);

        let chunk3 = source.read_samples().unwrap();
        assert_eq!(chunk3.len(), 0);
    }

    #[test]
    fn start_stop_are_noops() {
        let input_samples = vec![1i16; 100];
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let mut source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // WAV is a pre-loaded buffer — start/stop have no OS resource to acquire/release,
        // so they are noops by design. Verify they succeed without error.
        source.start().unwrap();
        source.stop().unwrap();
        source.start().unwrap();
        source.stop().unwrap();
    }

    #[test]
    fn resample_identity_same_rate() {
        let samples = vec![100i16, 200, 300, 400, 500];
        let resampled = resample(&samples, 16000, 16000);

        assert_eq!(resampled, samples);
    }

    #[test]
    fn resample_upsample_verification() {
        let samples = vec![0i16, 1000, 2000];
        let resampled = resample(&samples, 8000, 16000);

        // Upsampling from 8kHz to 16kHz should double the sample count
        assert_eq!(resampled.len(), 6);

        // Values should be interpolated
        assert_eq!(resampled[0], 0);
        assert!(resampled[1] > 0 && resampled[1] < 1000);
        assert_eq!(resampled[2], 1000);
    }

    #[test]
    fn resample_downsample_verification() {
        let samples = vec![0i16; 3200]; // 200ms at 16kHz
        let resampled = resample(&samples, 16000, 8000);

        // Downsampling from 16kHz to 8kHz should halve the sample count
        assert_eq!(resampled.len(), 1600);
    }

    #[test]
    fn resample_handles_edge_cases() {
        // Empty input
        let empty = resample(&[], 16000, 8000);
        assert_eq!(empty.len(), 0);

        // Single sample
        let single = resample(&[100i16], 16000, 8000);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], 100);
    }

    #[test]
    fn read_samples_after_start_stop() {
        let input_samples = vec![1i16, 2, 3, 4, 5];
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let mut source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        source.start().unwrap();
        let chunk = source.read_samples().unwrap();
        assert_eq!(chunk, input_samples);

        source.stop().unwrap();
        let empty = source.read_samples().unwrap();
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn stereo_downmix_handles_negative_values() {
        // Stereo pairs with negative values: (-100, 100), (300, -300)
        let stereo_samples = vec![-100i16, 100, 300, -300];
        let wav_data = make_wav_data(16000, 2, &stereo_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // Expected: (-100+100)/2=0, (300-300)/2=0
        assert_eq!(source.samples, vec![0i16, 0]);
    }

    #[test]
    fn resample_preserves_signal_amplitude() {
        let samples = vec![1000i16; 100];
        let resampled = resample(&samples, 16000, 8000);

        // All resampled values should be close to 1000
        assert!(resampled.iter().all(|&s| (999..=1001).contains(&s)));
    }

    #[test]
    fn chunk_size_is_100ms_at_16khz() {
        let input_samples = vec![0i16; 100];
        let wav_data = make_wav_data(16000, 1, &input_samples);

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        // 100ms at 16kHz = 1600 samples
        assert_eq!(source.chunk_size, 1600);
    }

    /// PCM payload for [`make_pcm_wav`]: integer samples with their bit width, or 32-bit float.
    enum Pcm {
        Int(u16, Vec<i32>),
        Float(Vec<f32>),
    }

    fn make_pcm_wav(sample_rate: u32, channels: u16, pcm: &Pcm) -> Vec<u8> {
        let (bits_per_sample, sample_format) = match pcm {
            Pcm::Int(bits, _) => (*bits, hound::SampleFormat::Int),
            Pcm::Float(_) => (32, hound::SampleFormat::Float),
        };
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample,
            sample_format,
        };
        let mut cursor = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        match pcm {
            Pcm::Int(_, samples) => samples
                .iter()
                .for_each(|&s| writer.write_sample(s).unwrap()),
            Pcm::Float(samples) => samples
                .iter()
                .for_each(|&s| writer.write_sample(s).unwrap()),
        }
        writer.finalize().unwrap();
        cursor.into_inner()
    }

    fn capture_error_message(result: Result<WavAudioSource>) -> String {
        match result {
            Err(VoicshError::AudioCapture { message }) => message,
            Err(other) => panic!("expected AudioCapture error, got {other:?}"),
            Ok(source) => panic!("expected an error, decoded {:?}", source.samples),
        }
    }

    #[test]
    fn from_reader_decodes_every_supported_format_to_16bit_mono() {
        // (case, channels, stored samples, expected 16 kHz mono i16)
        let cases: Vec<(&str, u16, Pcm, Vec<i16>)> = vec![
            (
                "int8 shifts up by 8 bits",
                1,
                Pcm::Int(8, vec![-128, 0, 127, 64]),
                vec![-32768, 0, 32512, 16384],
            ),
            (
                "int16 passes through",
                1,
                Pcm::Int(16, vec![-32768, 0, 32767, 1234]),
                vec![-32768, 0, 32767, 1234],
            ),
            (
                "int24 drops the low byte",
                1,
                Pcm::Int(24, vec![-8_388_608, 0, 8_388_607, 1234 * 256 + 255]),
                vec![-32768, 0, 32767, 1234],
            ),
            (
                "int32 drops the low 16 bits",
                1,
                Pcm::Int(32, vec![i32::MIN, 0, i32::MAX, (1234 << 16) + 65535]),
                vec![-32768, 0, 32767, 1234],
            ),
            (
                "float32 scales, rounds, saturates and maps NaN to 0",
                1,
                Pcm::Float(vec![-1.0, 0.0, 0.5, -0.25, 1.0, 2.0, -2.0, f32::NAN]),
                vec![-32768, 0, 16384, -8192, 32767, 32767, -32768, 0],
            ),
            (
                "int16 stereo averages each frame",
                2,
                Pcm::Int(16, vec![100, 200, -100, 100, -32768, -32768]),
                vec![150, 0, -32768],
            ),
            (
                "int16 three channels truncates toward zero",
                3,
                Pcm::Int(16, vec![1, 2, 3, 1, 1, 0, -1, -1, 0]),
                vec![2, 0, 0],
            ),
            (
                "int8 six channels averages after scaling",
                6,
                Pcm::Int(8, vec![1, 2, 3, 4, 5, 9]),
                vec![1024],
            ),
            (
                "int24 six channels",
                6,
                Pcm::Int(24, vec![600 * 256; 6]),
                vec![600],
            ),
            (
                "float32 stereo",
                2,
                Pcm::Float(vec![0.5, -0.5, 0.25, 0.25]),
                vec![0, 8192],
            ),
        ];

        for (case, channels, pcm, expected) in cases {
            let wav_data = make_pcm_wav(16000, channels, &pcm);
            let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data)))
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!(source.samples, expected, "{case}");
        }
    }

    #[test]
    fn from_reader_downmixes_before_resampling() {
        // 32 kHz stereo frames (1000, 3000) average to 2000 and halve in count.
        let interleaved: Vec<i32> = [1000, 3000].repeat(8);
        let wav_data = make_pcm_wav(32000, 2, &Pcm::Int(16, interleaved));

        let source = WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))).unwrap();

        assert_eq!(source.samples, vec![2000i16; 4]);
    }

    #[test]
    fn detect_non_wav_format_names_common_containers() {
        let cases: &[(&str, &[u8], Option<&str>)] = &[
            ("wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", None),
            (
                "mp3 with ID3 tag",
                b"ID3\x04\x00\x00\x00\x00\x00\x00",
                Some("MP3"),
            ),
            ("mp3 frame sync", &[0xFF, 0xFB, 0x90, 0x64], Some("MP3")),
            ("aac adts", &[0xFF, 0xF1, 0x50, 0x80], Some("AAC (ADTS)")),
            ("flac", b"fLaC\x00\x00\x00\x22", Some("FLAC")),
            ("ogg", b"OggS\x00\x02\x00\x00", Some("Ogg (Vorbis/Opus)")),
            ("m4a", b"\x00\x00\x00\x20ftypM4A ", Some("MP4/M4A")),
            (
                "mkv/webm",
                &[0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42],
                Some("Matroska/WebM"),
            ),
            (
                "wma",
                &[0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9],
                Some("ASF (WMA/WMV)"),
            ),
            ("amr", b"#!AMR\n", Some("AMR")),
            ("rf64", b"RF64\xFF\xFF\xFF\xFFWAVE", Some("RF64")),
            ("avi", b"RIFF\x00\x10\x00\x00AVI LIST", Some("AVI")),
            ("aiff", b"FORM\x00\x10\x00\x00AIFF", Some("AIFF")),
            ("aifc", b"FORM\x00\x10\x00\x00AIFC", Some("AIFF")),
            ("empty", b"", None),
            ("shorter than any signature", b"RI", None),
            ("lone 0xFF", &[0xFF], None),
            ("0xFF without frame sync", &[0xFF, 0x00, 0x00], None),
            ("unknown bytes", &[0u8; 12], None),
        ];

        for (case, header, expected) in cases {
            assert_eq!(detect_non_wav_format(header), *expected, "{case}");
        }
    }

    #[test]
    fn from_reader_names_detected_format_and_conversion() {
        let mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00rest of the file".to_vec();

        let message =
            capture_error_message(WavAudioSource::from_reader(Box::new(Cursor::new(mp3))));

        assert_eq!(
            message,
            format!("Input is MP3, not WAV. {SUPPORTED_INPUT} {CONVERT_TO_WAV_HINT}")
        );
    }

    #[test]
    fn from_reader_rejects_malformed_wav_with_conversion_hint() {
        let mut zero_channels = make_wav_data(16000, 1, &[0i16; 10]);
        // fmt chunk: RIFF(4) size(4) WAVE(4) "fmt "(4) len(4) tag(2) -> channels at 22
        zero_channels[22..24].copy_from_slice(&[0, 0]);

        let mut zero_rate = make_wav_data(16000, 1, &[0i16; 10]);
        // sample rate at 24, byte rate at 28 (kept consistent so only the rate is wrong)
        zero_rate[24..32].copy_from_slice(&[0; 8]);

        let mut oversized_data = make_wav_data(16000, 1, &[100i16; 100]);
        let data_at = oversized_data
            .windows(4)
            .position(|window| window == b"data")
            .unwrap();
        oversized_data[data_at + 4..data_at + 8].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0x7F]);

        let garbage: Vec<u8> = (0..500).map(|i| ((i * 17 + 42) % 256) as u8).collect();

        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            ("empty", Vec::new(), "Failed to read enough bytes"),
            (
                "truncated RIFF header",
                b"RIFF\x00\x00".to_vec(),
                "Failed to read enough bytes",
            ),
            (
                "short garbage",
                vec![0, 1, 2, 3, 4, 5],
                "Ill-formed WAVE file: no RIFF tag found",
            ),
            (
                "all zeros",
                vec![0; 1000],
                "Ill-formed WAVE file: no RIFF tag found",
            ),
            (
                "pseudo-random garbage",
                garbage,
                "Ill-formed WAVE file: no RIFF tag found",
            ),
            (
                "missing RIFF tag",
                b"XXXX\x00\x00\x00\x00WAVEfmt ".to_vec(),
                "Ill-formed WAVE file: no RIFF tag found",
            ),
            (
                "RIFF but not WAVE",
                b"RIFF\x24\x00\x00\x00XXXX\x00\x00\x00\x00".to_vec(),
                "Ill-formed WAVE file: no WAVE tag found",
            ),
            (
                "data before fmt",
                b"RIFF\x24\x00\x00\x00WAVEdata\x10\x00\x00\x00\x00\x00\x00\x00".to_vec(),
                "Ill-formed WAVE file: missing fmt chunk",
            ),
            (
                "zero channels",
                zero_channels,
                "Ill-formed WAVE file: file contains zero channels",
            ),
            ("zero sample rate", zero_rate, "sample rate is 0"),
            (
                "data length not a multiple of the sample size",
                oversized_data,
                "Ill-formed WAVE file: data chunk length is not a multiple of sample size",
            ),
        ];

        for (case, data, detail) in cases {
            let message =
                capture_error_message(WavAudioSource::from_reader(Box::new(Cursor::new(data))));
            assert_eq!(
                message,
                format!(
                    "Failed to parse WAV file: {detail}. {SUPPORTED_INPUT} {CONVERT_TO_WAV_HINT}"
                ),
                "{case}"
            );
        }
    }

    #[test]
    fn from_reader_reports_truncated_sample_data() {
        let mut wav_data = make_wav_data(16000, 1, &[100i16; 10]);
        wav_data.truncate(wav_data.len() - 1);

        let message =
            capture_error_message(WavAudioSource::from_reader(Box::new(Cursor::new(wav_data))));

        assert_eq!(
            message,
            format!(
                "Failed to read WAV samples (the file may be truncated): Failed to read enough bytes. \
                 {SUPPORTED_INPUT} {CONVERT_TO_WAV_HINT}"
            )
        );
    }

    #[test]
    fn probe_wav_duration_reads_header_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half_second.wav");
        // 24000 stereo frames at 48 kHz = 0.5 s
        std::fs::write(&path, make_pcm_wav(48000, 2, &Pcm::Int(24, vec![0; 48000]))).unwrap();

        assert_eq!(
            probe_wav_duration(&path).unwrap(),
            Duration::from_millis(500)
        );
    }

    #[test]
    fn probe_wav_duration_rejects_non_wav_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("speech.flac");
        std::fs::write(&flac, b"fLaC\x00\x00\x00\x22rest").unwrap();
        let missing = dir.path().join("missing.wav");

        let flac_error = probe_wav_duration(&flac).unwrap_err();
        let missing_error = probe_wav_duration(&missing).unwrap_err();

        assert_eq!(
            flac_error.to_string(),
            format!(
                "Audio capture failed: Input is FLAC, not WAV. {SUPPORTED_INPUT} {CONVERT_TO_WAV_HINT}"
            )
        );
        assert_eq!(
            missing_error.to_string(),
            format!(
                "Audio capture failed: Cannot open {}: No such file or directory (os error 2). \
                 Check the path and its permissions.",
                missing.display()
            )
        );
    }
}
