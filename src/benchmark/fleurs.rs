//! FLEURS test splits (google/fleurs, CC-BY-4.0): download, verify, convert, load.
//!
//! A prepared split lives in `<cache root>/fleurs/<config>/`: `test.tsv` (the
//! references) and `audio/<clip>.wav` (16 kHz mono PCM16, what the microphone
//! path delivers). FLEURS ships float32 WAVs; they are converted once on
//! download. A `.complete` marker holding the dataset revision makes the
//! preparation atomic: anything else in the directory is rebuilt.

use anyhow::{Context, bail};
use flate2::read::GzDecoder;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use crate::audio::wav::WavAudioSource;
use crate::defaults::SAMPLE_RATE;

/// Dataset repository on the Hugging Face hub.
pub const DATASET: &str = "google/fleurs";
/// Pinned dataset revision: results stay comparable across runs.
pub const REVISION: &str = "70bb2e84b976b7e960aa89f1c648e09c59f894dd";
/// Marks a fully prepared split; holds [`REVISION`].
const MARKER: &str = ".complete";

/// FLEURS language configs (`data/<config>/` in the dataset repository).
const CONFIGS: &[&str] = &[
    "af_za",
    "am_et",
    "ar_eg",
    "as_in",
    "ast_es",
    "az_az",
    "be_by",
    "bg_bg",
    "bn_in",
    "bs_ba",
    "ca_es",
    "ceb_ph",
    "ckb_iq",
    "cmn_hans_cn",
    "cs_cz",
    "cy_gb",
    "da_dk",
    "de_de",
    "el_gr",
    "en_us",
    "es_419",
    "et_ee",
    "fa_ir",
    "ff_sn",
    "fi_fi",
    "fil_ph",
    "fr_fr",
    "ga_ie",
    "gl_es",
    "gu_in",
    "ha_ng",
    "he_il",
    "hi_in",
    "hr_hr",
    "hu_hu",
    "hy_am",
    "id_id",
    "ig_ng",
    "is_is",
    "it_it",
    "ja_jp",
    "jv_id",
    "ka_ge",
    "kam_ke",
    "kea_cv",
    "kk_kz",
    "km_kh",
    "kn_in",
    "ko_kr",
    "ky_kg",
    "lb_lu",
    "lg_ug",
    "ln_cd",
    "lo_la",
    "lt_lt",
    "luo_ke",
    "lv_lv",
    "mi_nz",
    "mk_mk",
    "ml_in",
    "mn_mn",
    "mr_in",
    "ms_my",
    "mt_mt",
    "my_mm",
    "nb_no",
    "ne_np",
    "nl_nl",
    "nso_za",
    "ny_mw",
    "oc_fr",
    "om_et",
    "or_in",
    "pa_in",
    "pl_pl",
    "ps_af",
    "pt_br",
    "ro_ro",
    "ru_ru",
    "sd_in",
    "sk_sk",
    "sl_si",
    "sn_zw",
    "so_so",
    "sr_rs",
    "sv_se",
    "sw_ke",
    "ta_in",
    "te_in",
    "tg_tj",
    "th_th",
    "tr_tr",
    "uk_ua",
    "umb_ao",
    "ur_pk",
    "uz_uz",
    "vi_vn",
    "wo_sn",
    "xh_za",
    "yo_ng",
    "yue_hant_hk",
    "zu_za",
];

/// Transcriber language codes whose FLEURS config has a different prefix.
const LANGUAGE_ALIASES: &[(&str, &str)] = &[("zh", "cmn_hans_cn"), ("no", "nb_no")];

/// The FLEURS config for a transcriber language code (`de` → `de_de`).
pub fn config_for(language: &str) -> anyhow::Result<&'static str> {
    LANGUAGE_ALIASES
        .iter()
        .find(|(code, _)| *code == language)
        .map(|(_, config)| *config)
        .or_else(|| {
            CONFIGS
                .iter()
                .find(|config| config.split('_').next() == Some(language))
                .copied()
        })
        .with_context(|| {
            let codes: Vec<&str> = CONFIGS
                .iter()
                .filter_map(|config| config.split('_').next())
                .chain(LANGUAGE_ALIASES.iter().map(|(code, _)| *code))
                .collect();
            format!(
                "FLEURS has no test split for language '{language}'.\nUse one of: {}",
                codes.join(", ")
            )
        })
}

/// One recording and its reference transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clip {
    /// File stem of the recording, e.g. `10004088536354799741`.
    pub id: String,
    /// FLEURS raw transcription (case and punctuation as read).
    pub reference: String,
}

/// Loads a clip's audio as 16 kHz mono PCM16.
pub trait ClipLoader {
    fn load(&self, clip: &Clip) -> anyhow::Result<Vec<i16>>;
}

/// Parse a FLEURS split TSV (no header): `id, file name, raw transcription, ...`.
///
/// Every row is one recording; FLEURS has several recordings per sentence.
pub fn parse_tsv(text: &str) -> anyhow::Result<Vec<Clip>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            parse_row(line).with_context(|| format!("FLEURS test.tsv line {}", index + 1))
        })
        .collect()
}

fn parse_row(line: &str) -> anyhow::Result<Clip> {
    let mut columns = line.split('\t');
    let (Some(_sentence_id), Some(file_name), Some(reference)) =
        (columns.next(), columns.next(), columns.next())
    else {
        bail!("expected at least 3 tab-separated columns");
    };
    let Some(id) = file_name.strip_suffix(".wav") else {
        bail!("audio file '{file_name}' is not a .wav file");
    };
    // The id becomes a file name in the cache: no separators, no traversal.
    if id.is_empty()
        || !id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
    {
        bail!("audio file name '{file_name}' is not a plain file name");
    }
    Ok(Clip {
        id: id.to_string(),
        reference: reference.to_string(),
    })
}

/// `limit` clips evenly spread over `clips` (all of them without a limit).
///
/// FLEURS lists the recordings of one sentence next to each other, so a prefix
/// would cover fewer sentences than an even spread.
pub fn select_evenly(clips: &[Clip], limit: Option<NonZeroUsize>) -> Vec<Clip> {
    match limit {
        Some(limit) if limit.get() < clips.len() => (0..limit.get())
            .map(|index| clips[index * clips.len() / limit.get()].clone())
            .collect(),
        _ => clips.to_vec(),
    }
}

/// A prepared FLEURS test split on disk.
#[derive(Debug)]
pub struct FleursSplit {
    dir: PathBuf,
    clips: Vec<Clip>,
}

impl FleursSplit {
    /// Open the prepared split in `dir`.
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let tsv = dir.join("test.tsv");
        let text = fs::read_to_string(&tsv)
            .with_context(|| format!("Failed to read {}", tsv.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            clips: parse_tsv(&text)?,
        })
    }

    /// All clips in file order.
    pub fn clips(&self) -> &[Clip] {
        &self.clips
    }
}

impl ClipLoader for FleursSplit {
    fn load(&self, clip: &Clip) -> anyhow::Result<Vec<i16>> {
        let path = audio_path(&self.dir.join("audio"), &clip.id);
        let file = File::open(&path).with_context(|| {
            format!(
                "Failed to open {}. Delete {} to download the split again.",
                path.display(),
                self.dir.display()
            )
        })?;
        let source = WavAudioSource::from_reader(Box::new(BufReader::new(file)))
            .with_context(|| format!("Failed to read {}", path.display()))?;
        Ok(source.into_samples())
    }
}

fn audio_path(audio_dir: &Path, id: &str) -> PathBuf {
    audio_dir.join(format!("{id}.wav"))
}

/// The prepared split for `config` in `dir`, downloading it on first use.
pub async fn prepare(dir: &Path, config: &str) -> anyhow::Result<FleursSplit> {
    if fs::read_to_string(dir.join(MARKER)).is_ok_and(|revision| revision == REVISION) {
        return FleursSplit::open(dir);
    }
    let staging = dir.join("download");
    let audio_dir = dir.join("audio");
    for stale in [&staging, &audio_dir] {
        remove_dir_if_present(stale)?;
    }
    let (tsv, archive) = download(&staging, config, dir).await?;

    let clips = parse_tsv(&fs::read_to_string(&tsv)?)?;
    fs::create_dir_all(&audio_dir)?;
    let extracted = extract_with_progress(&archive, &clips, &audio_dir)?;
    let missing: Vec<&str> = clips
        .iter()
        .filter(|clip| !audio_path(&audio_dir, &clip.id).is_file())
        .map(|clip| clip.id.as_str())
        .collect();
    if !missing.is_empty() {
        bail!(
            "The FLEURS {config} archive lacks {} of {} clips listed in test.tsv (e.g. {}).",
            missing.len(),
            clips.len(),
            missing[0]
        );
    }
    fs::rename(&tsv, dir.join("test.tsv"))?;
    fs::remove_dir_all(&staging)?;
    fs::write(dir.join(MARKER), REVISION)?;
    eprintln!(
        "Prepared {extracted} FLEURS {config} clips in {}",
        dir.display()
    );
    FleursSplit::open(dir)
}

fn remove_dir_if_present(dir: &Path) -> anyhow::Result<()> {
    match fs::remove_dir_all(dir) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(error).with_context(|| format!("Failed to remove {}", dir.display()))
        }
        _ => Ok(()),
    }
}

/// Download the split's TSV and audio archive into `staging` and verify them.
async fn download(staging: &Path, config: &str, dir: &Path) -> anyhow::Result<(PathBuf, PathBuf)> {
    let client = hf_hub::HFClient::new().context(NETWORK_HINT)?;
    let files = [
        format!("data/{config}/test.tsv"),
        format!("data/{config}/audio/test.tar.gz"),
    ];
    let remote = paths_info(client.endpoint(), &files).await?;
    let total_mb = remote.iter().map(|file| file.size).sum::<u64>() / 1_000_000;
    eprintln!(
        "Downloading FLEURS {config} test split (~{total_mb} MB) into {}...",
        dir.display()
    );
    let (owner, name) = hf_hub::split_id(DATASET);
    let repo = client.dataset(owner, name);
    let mut paths = Vec::new();
    for file in &remote {
        let bar = byte_bar(&file.path, file.size);
        let path = repo
            .download_file()
            .filename(&file.path)
            .revision(REVISION)
            .local_dir(staging.to_path_buf())
            .progress(DownloadBar(bar.clone()))
            .send()
            .await
            .with_context(|| {
                format!("Failed to download {DATASET}/{}. {NETWORK_HINT}", file.path)
            })?;
        bar.finish_and_clear();
        verify(&path, file)?;
        paths.push(path);
    }
    let [tsv, archive]: [PathBuf; 2] = paths
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected exactly two downloaded files"))?;
    Ok((tsv, archive))
}

const NETWORK_HINT: &str = "Check your network connection and run the command again.";

/// A file in the dataset repository, as the hub describes it.
#[derive(Debug, PartialEq, Eq)]
struct RemoteFile {
    path: String,
    size: u64,
    /// SHA-256 of the content; the hub only knows it for LFS files.
    sha256: Option<String>,
}

/// Size and SHA-256 of `files` at [`REVISION`] from the hub's paths-info API.
///
/// Called directly: hf-hub 1.0's `get_file_metadata` follows the redirect of
/// LFS files to the CDN and loses the hub's headers, and its `get_paths_info`
/// drops the LFS `oid` (the SHA-256).
async fn paths_info(endpoint: &str, files: &[String]) -> anyhow::Result<Vec<RemoteFile>> {
    let url = format!("{endpoint}/api/datasets/{DATASET}/paths-info/{REVISION}");
    let body = serde_json::json!({ "paths": files }).to_string();
    let response = reqwest::Client::new()
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .with_context(|| format!("Failed to look up {DATASET} files at {url}. {NETWORK_HINT}"))?;
    let text = response
        .text()
        .await
        .with_context(|| format!("Failed to read the file list from {url}. {NETWORK_HINT}"))?;
    let mut remote =
        parse_paths_info(&text).with_context(|| format!("Unexpected answer from {url}"))?;
    order_like(&mut remote, files)?;
    Ok(remote)
}

/// Parse a paths-info answer: `[{"path", "size", "lfs": {"oid"}}]`.
fn parse_paths_info(json: &str) -> anyhow::Result<Vec<RemoteFile>> {
    #[derive(serde::Deserialize)]
    struct Entry {
        path: String,
        size: u64,
        lfs: Option<Lfs>,
    }
    #[derive(serde::Deserialize)]
    struct Lfs {
        oid: String,
    }
    let entries: Vec<Entry> = serde_json::from_str(json)?;
    Ok(entries
        .into_iter()
        .map(|entry| RemoteFile {
            path: entry.path,
            size: entry.size,
            sha256: entry.lfs.map(|lfs| lfs.oid),
        })
        .collect())
}

/// Sort `remote` into the order of `files`; every file must be present once.
fn order_like(remote: &mut Vec<RemoteFile>, files: &[String]) -> anyhow::Result<()> {
    let mut ordered = Vec::with_capacity(files.len());
    for file in files {
        let index = remote
            .iter()
            .position(|entry| &entry.path == file)
            .with_context(|| format!("{DATASET} has no {file} at revision {REVISION}"))?;
        ordered.push(remote.swap_remove(index));
    }
    *remote = ordered;
    Ok(())
}

/// Check the downloaded file's size, and its SHA-256 when the hub knows it.
fn verify(path: &Path, expected: &RemoteFile) -> anyhow::Result<()> {
    let size = fs::metadata(path)?.len();
    if size != expected.size {
        bail!(
            "{} is {size} bytes, expected {}. Run the command again to re-download.",
            path.display(),
            expected.size
        );
    }
    if let Some(sha256) = &expected.sha256 {
        let actual = file_sha256(path)?;
        if !actual.eq_ignore_ascii_case(sha256) {
            bail!(
                "{} has SHA-256 {actual}, expected {sha256}. Run the command again to re-download.",
                path.display()
            );
        }
    }
    Ok(())
}

fn file_sha256(path: &Path) -> anyhow::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn extract_with_progress(
    archive: &Path,
    clips: &[Clip],
    audio_dir: &Path,
) -> anyhow::Result<usize> {
    let file = File::open(archive)?;
    eprintln!("Converting {} clips to 16-bit PCM...", clips.len());
    let bar = byte_bar("test.tar.gz", file.metadata()?.len());
    let extracted = extract_clips(bar.wrap_read(BufReader::new(file)), clips, audio_dir)?;
    bar.finish_and_clear();
    Ok(extracted)
}

/// Convert the WAVs of `clips` found in the gzipped tar `archive` into
/// PCM16 files in `audio_dir`; returns how many were written.
///
/// Archive entries are untrusted: only regular files whose bare name matches a
/// listed clip are read, and nothing is unpacked by its archive path.
pub fn extract_clips(
    archive: impl Read,
    clips: &[Clip],
    audio_dir: &Path,
) -> anyhow::Result<usize> {
    let wanted: HashSet<String> = clips
        .iter()
        .map(|clip| format!("{}.wav", clip.id))
        .collect();
    let mut archive = tar::Archive::new(GzDecoder::new(archive));
    let mut written = 0;
    for entry in archive
        .entries()
        .context("Failed to read the FLEURS archive")?
    {
        let mut entry = entry.context("Failed to read the FLEURS archive")?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?;
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !wanted.contains(name) {
            continue;
        }
        let name = name.to_string();
        let samples =
            read_pcm16(&mut entry).with_context(|| format!("{name} in the FLEURS archive"))?;
        write_pcm16(&audio_dir.join(&name), &samples)?;
        written += 1;
    }
    Ok(written)
}

/// Read a 16 kHz mono WAV as PCM16. Float samples are scaled by 32767 and
/// rounded half to even, like libsndfile's float → PCM_16 conversion.
fn read_pcm16(reader: impl Read) -> anyhow::Result<Vec<i16>> {
    let mut wav = hound::WavReader::new(reader)?;
    let spec = wav.spec();
    if spec.sample_rate != SAMPLE_RATE || spec.channels != 1 {
        bail!(
            "expected {SAMPLE_RATE} Hz mono, got {} Hz with {} channels",
            spec.sample_rate,
            spec.channels
        );
    }
    let samples = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => wav
            .samples::<f32>()
            .map(|sample| sample.map(float_to_pcm16))
            .collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, 16) => wav.samples::<i16>().collect::<Result<_, _>>()?,
        (format, bits) => bail!("unsupported sample format {format:?} with {bits} bits"),
    };
    Ok(samples)
}

fn float_to_pcm16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16
}

fn write_pcm16(path: &Path, samples: &[i16]) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn byte_bar(label: &str, total_bytes: u64) -> ProgressBar {
    let bar = ProgressBar::new(total_bytes);
    if let Ok(style) = ProgressStyle::default_bar()
        .template("{msg} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
    {
        bar.set_style(style.progress_chars("=> "));
    }
    bar.set_message(label.to_string());
    bar
}

/// Drives an indicatif bar from hf-hub download events.
struct DownloadBar(ProgressBar);

impl ProgressHandler for DownloadBar {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        match event {
            DownloadEvent::Progress { files } => {
                for file in files {
                    self.0.set_position(file.bytes_completed);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed, ..
            } => self.0.set_position(*bytes_completed),
            _ => {}
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Cursor;

    fn clip(id: &str, reference: &str) -> Clip {
        Clip {
            id: id.to_string(),
            reference: reference.to_string(),
        }
    }

    #[test]
    fn config_for_cases() {
        let cases = [
            ("de", "de_de"),
            ("en", "en_us"),
            ("fil", "fil_ph"),
            ("yue", "yue_hant_hk"),
            ("zh", "cmn_hans_cn"),
            ("no", "nb_no"),
        ];
        for (language, expected) in cases {
            assert_eq!(
                config_for(language).unwrap(),
                expected,
                "language {language}"
            );
        }
    }

    #[test]
    fn config_for_unknown_language_lists_codes() {
        let message = config_for("xx").unwrap_err().to_string();
        assert!(
            message.contains("no test split for language 'xx'"),
            "{message}"
        );
        assert!(message.contains("de, el, en"), "{message}");
    }

    #[test]
    fn configs_have_unique_language_codes() {
        let codes: HashSet<&str> = CONFIGS.iter().filter_map(|c| c.split('_').next()).collect();
        assert_eq!(codes.len(), CONFIGS.len());
    }

    #[test]
    fn parse_tsv_reads_raw_transcription() {
        let text = "1906\t123.wav\tEr (der Hund) bellt.\ter der hund bellt\tphon\t1000\tMALE\n\
                    1906\t124.wav\tEr bellt.\ter bellt\tphon\t900\tFEMALE\n\n";
        assert_eq!(
            parse_tsv(text).unwrap(),
            vec![
                clip("123", "Er (der Hund) bellt."),
                clip("124", "Er bellt.")
            ]
        );
    }

    #[test]
    fn parse_tsv_rejects_bad_rows() {
        let cases = [
            ("1\t2.wav", "expected at least 3 tab-separated columns"),
            ("1\t2.mp3\ttext", "audio file '2.mp3' is not a .wav file"),
            (
                "1\t../x.wav\ttext",
                "audio file name '../x.wav' is not a plain file name",
            ),
            (
                "1\t.wav\ttext",
                "audio file name '.wav' is not a plain file name",
            ),
        ];
        for (line, expected) in cases {
            let error = parse_tsv(line).unwrap_err();
            assert_eq!(
                format!("{error:#}"),
                format!("FLEURS test.tsv line 1: {expected}")
            );
        }
    }

    #[test]
    fn select_evenly_cases() {
        let clips: Vec<Clip> = (0..10).map(|i| clip(&i.to_string(), "")).collect();
        let ids = |limit: Option<usize>| -> Vec<String> {
            select_evenly(&clips, limit.and_then(NonZeroUsize::new))
                .into_iter()
                .map(|clip| clip.id)
                .collect()
        };
        assert_eq!(ids(Some(3)), ["0", "3", "6"]);
        assert_eq!(ids(Some(5)), ["0", "2", "4", "6", "8"]);
        assert_eq!(ids(Some(1)), ["0"]);
        assert_eq!(ids(Some(10)).len(), 10);
        assert_eq!(ids(Some(50)).len(), 10);
        assert_eq!(ids(None).len(), 10);
    }

    #[test]
    fn float_to_pcm16_cases() {
        let cases = [
            (0.0, 0),
            (1.0, 32767),
            (-1.0, -32767),
            (1.5, 32767),
            (-1.5, -32767),
            (0.5, 16384), // 16383.5 rounds to even
            (-0.5, -16384),
        ];
        for (sample, expected) in cases {
            assert_eq!(float_to_pcm16(sample), expected, "sample {sample}");
        }
    }

    fn wav_bytes(
        spec: hound::WavSpec,
        write: impl FnOnce(&mut hound::WavWriter<&mut Cursor<Vec<u8>>>),
    ) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        write(&mut writer);
        writer.finalize().unwrap();
        cursor.into_inner()
    }

    fn float_wav(samples: &[f32]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        wav_bytes(spec, |writer| {
            samples
                .iter()
                .for_each(|&s| writer.write_sample(s).unwrap())
        })
    }

    fn tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
        for (path, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(&mut header, path, *data).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    #[test]
    fn extract_clips_converts_listed_wavs_only() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tar_gz(&[
            ("test/1.wav", &float_wav(&[0.0, 0.5, -1.0])),
            ("test/2.wav", &float_wav(&[1.0])),
            ("test/unlisted.wav", &float_wav(&[0.25])),
            ("test/notes.txt", b"not audio"),
        ]);
        let clips = [clip("1", "a"), clip("2", "b")];

        let written = extract_clips(Cursor::new(archive), &clips, tmp.path()).unwrap();

        assert_eq!(written, 2);
        let mut names: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["1.wav", "2.wav"]);
        let read = |name: &str| {
            let file = File::open(tmp.path().join(name)).unwrap();
            WavAudioSource::from_reader(Box::new(file))
                .unwrap()
                .into_samples()
        };
        assert_eq!(read("1.wav"), vec![0, 16384, -32767]);
        assert_eq!(read("2.wav"), vec![32767]);
    }

    #[test]
    fn extract_clips_rejects_wrong_sample_rate() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let archive = tar_gz(&[(
            "test/1.wav",
            &wav_bytes(spec, |w| w.write_sample(1i16).unwrap()),
        )]);

        let error = extract_clips(Cursor::new(archive), &[clip("1", "a")], tmp.path()).unwrap_err();

        assert_eq!(
            format!("{error:#}"),
            "1.wav in the FLEURS archive: expected 16000 Hz mono, got 8000 Hz with 1 channels"
        );
    }

    #[test]
    fn split_loads_prepared_clips() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("test.tsv"),
            "7\t42.wav\tHallo Welt.\thallo welt\n",
        )
        .unwrap();
        fs::create_dir(tmp.path().join("audio")).unwrap();
        write_pcm16(&tmp.path().join("audio").join("42.wav"), &[1, -2, 3]).unwrap();

        let split = FleursSplit::open(tmp.path()).unwrap();

        assert_eq!(split.clips(), [clip("42", "Hallo Welt.")]);
        assert_eq!(split.load(&split.clips()[0]).unwrap(), vec![1, -2, 3]);
    }

    #[test]
    fn split_load_of_missing_audio_says_how_to_recover() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("test.tsv"), "7\t42.wav\tHallo.\thallo\n").unwrap();
        let split = FleursSplit::open(tmp.path()).unwrap();

        let message = split.load(&split.clips()[0]).unwrap_err().to_string();

        assert!(message.contains("42.wav"), "{message}");
        assert!(message.contains("to download the split again"), "{message}");
    }

    #[test]
    fn verify_checks_size_and_sha256() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("file");
        fs::write(&path, b"abc").unwrap();
        let sha256_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let remote = |size, sha256: Option<&str>| RemoteFile {
            path: "file".to_string(),
            size,
            sha256: sha256.map(str::to_string),
        };

        // Success is the outcome: verify returns ().
        verify(&path, &remote(3, Some(sha256_abc))).unwrap();
        verify(&path, &remote(3, Some(&sha256_abc.to_uppercase()))).unwrap();
        verify(&path, &remote(3, None)).unwrap();

        let size_error = verify(&path, &remote(4, Some(sha256_abc)))
            .unwrap_err()
            .to_string();
        assert!(
            size_error.contains("is 3 bytes, expected 4"),
            "{size_error}"
        );
        let digest_error = verify(&path, &remote(3, Some(&"0".repeat(64))))
            .unwrap_err()
            .to_string();
        assert!(
            digest_error.contains(&format!("has SHA-256 {sha256_abc}")),
            "{digest_error}"
        );
    }

    /// The hub's answer for de_de at [`REVISION`], verbatim.
    const PATHS_INFO_DE: &str = r#"[
        {"type":"file","oid":"1c5d91cea5e6b2ed1bf92e5af598ea4eec15f97b","size":568734559,
         "lfs":{"oid":"e86b42dfcdef749926cd92135045f87c25966c09e50d01c401adb04ee7d8628f","size":568734559,"pointerSize":134},
         "xetHash":"3407cde521fea150a03a7005ac0dadf957668530a4cdf428960924449ec78c63",
         "path":"data/de_de/audio/test.tar.gz"},
        {"type":"file","oid":"ad1fdcd1f72dc83a4210e6bb9374162978c57ff2","size":559542,"path":"data/de_de/test.tsv"}
    ]"#;

    #[test]
    fn paths_info_gives_lfs_sha256_in_requested_order() {
        let mut remote = parse_paths_info(PATHS_INFO_DE).unwrap();
        order_like(
            &mut remote,
            &[
                "data/de_de/test.tsv".to_string(),
                "data/de_de/audio/test.tar.gz".to_string(),
            ],
        )
        .unwrap();

        assert_eq!(
            remote,
            [
                RemoteFile {
                    path: "data/de_de/test.tsv".to_string(),
                    size: 559_542,
                    sha256: None,
                },
                RemoteFile {
                    path: "data/de_de/audio/test.tar.gz".to_string(),
                    size: 568_734_559,
                    sha256: Some(
                        "e86b42dfcdef749926cd92135045f87c25966c09e50d01c401adb04ee7d8628f"
                            .to_string()
                    ),
                },
            ]
        );
    }

    #[test]
    fn paths_info_missing_file_is_an_error() {
        let mut remote = parse_paths_info(PATHS_INFO_DE).unwrap();
        let error = order_like(&mut remote, &["data/xx_xx/test.tsv".to_string()]).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("google/fleurs has no data/xx_xx/test.tsv at revision {REVISION}")
        );
    }

    #[test]
    fn paths_info_rejects_malformed_answers() {
        let error = parse_paths_info(r#"{"error":"Repository not found"}"#).unwrap_err();
        assert!(
            error.to_string().starts_with("invalid type: map"),
            "{error}"
        );
    }
}
