//! Accuracy benchmark: WER, CER and RTF of models on a FLEURS test split.
//!
//! Models load through the production path ([`open_transcriber`]), so every
//! backend in the catalog is measured the way voicsh runs it. The last result
//! per model and language is kept in [`paths::results_dir`] as
//! `<model>.<language>.json` ([`ModelResult`]).

use anyhow::{Context, bail};
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::fs;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::fleurs::{self, Clip, ClipLoader};
use super::paths;
use super::score::ErrorCounts;
use crate::audio::vad::{Clock, SystemClock};
use crate::defaults::SAMPLE_RATE;
use crate::models::catalog::resolve_name;
use crate::models::download::{
    download_model, is_model_installed, list_installed_models, model_path,
};
use crate::stt::loader::{TranscriberSettings, open_transcriber};
use crate::stt::transcriber::Transcriber;

/// What `voicsh benchmark` scores.
#[derive(Debug, Clone)]
pub struct AccuracyOptions {
    /// Models to score; empty = every installed model.
    pub models: Vec<String>,
    /// Transcriber language code; selects the FLEURS split.
    pub language: String,
    /// Score only this many clips, evenly spread over the split.
    pub limit: Option<NonZeroUsize>,
    /// Inference threads (None = the backend default, as in production).
    pub threads: Option<usize>,
    /// Report models that aren't installed as not benchmarked instead of installing them.
    pub no_download: bool,
}

/// Totals of one model over a set of clips.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    pub errors: ErrorCounts,
    pub clips: usize,
    /// Audio scored, in seconds.
    pub audio_seconds: f64,
    /// Time spent in `transcribe`, in seconds, warm-up excluded.
    pub inference_seconds: f64,
}

impl Evaluation {
    /// Real-time factor: inference time over audio time (lower is faster).
    pub fn rtf(&self) -> f64 {
        if self.audio_seconds > 0.0 {
            self.inference_seconds / self.audio_seconds
        } else {
            0.0
        }
    }
}

/// Transcribe and score `clips`. The first clip is transcribed once more,
/// untimed, beforehand so one-off initialisation doesn't count as inference.
///
/// `on_clip` sees the clips scored so far and the running totals.
pub fn evaluate(
    transcriber: &dyn Transcriber,
    clips: &[Clip],
    loader: &dyn ClipLoader,
    clock: &dyn Clock,
    on_clip: &mut dyn FnMut(usize, &ErrorCounts),
) -> anyhow::Result<Evaluation> {
    if let Some(first) = clips.first() {
        transcribe(transcriber, first, &loader.load(first)?)?;
    }
    let mut errors = ErrorCounts::default();
    let mut samples = 0;
    let mut inference = Duration::ZERO;
    for (index, clip) in clips.iter().enumerate() {
        let audio = loader.load(clip)?;
        let started = clock.now();
        let hypothesis = transcribe(transcriber, clip, &audio)?;
        inference += clock.now().saturating_duration_since(started);
        samples += audio.len();
        errors += ErrorCounts::of(&clip.reference, &hypothesis);
        on_clip(index + 1, &errors);
    }
    Ok(Evaluation {
        errors,
        clips: clips.len(),
        audio_seconds: samples as f64 / f64::from(SAMPLE_RATE),
        inference_seconds: inference.as_secs_f64(),
    })
}

fn transcribe(transcriber: &dyn Transcriber, clip: &Clip, audio: &[i16]) -> anyhow::Result<String> {
    let result = transcriber
        .transcribe(audio)
        .with_context(|| format!("Failed to transcribe clip {}", clip.id))?;
    Ok(result.text)
}

/// Stored result of one model on one language; the last run wins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelResult {
    pub model: String,
    pub language: String,
    /// `google/fleurs`
    pub dataset: String,
    /// FLEURS config, e.g. `de_de`.
    pub dataset_config: String,
    pub dataset_revision: String,
    /// Clips scored; less than `total_clips` with `--limit`.
    pub clips: usize,
    pub total_clips: usize,
    pub wer_percent: f64,
    pub cer_percent: f64,
    pub rtf: f64,
    pub audio_seconds: f64,
    pub inference_seconds: f64,
    pub load_seconds: f64,
    /// Inference threads; null = backend default.
    pub threads: Option<usize>,
    pub voicsh_version: String,
    /// When the run finished, seconds since the Unix epoch.
    pub finished_at_unix: u64,
}

/// Write `result` to `<results_dir>/<model>.<language>.json`, replacing the
/// previous run atomically.
pub fn write_result(results_dir: &Path, result: &ModelResult) -> anyhow::Result<PathBuf> {
    fs::create_dir_all(results_dir)
        .with_context(|| format!("Failed to create {}", results_dir.display()))?;
    let path = paths::result_file(results_dir, &result.model, &result.language);
    let staging = path.with_extension("json.tmp");
    fs::write(&staging, serde_json::to_string_pretty(result)? + "\n")
        .with_context(|| format!("Failed to write {}", staging.display()))?;
    fs::rename(&staging, &path).with_context(|| format!("Failed to write {}", path.display()))?;
    Ok(path)
}

/// The comparison table printed after a run.
pub fn format_table(results: &[ModelResult]) -> String {
    let width = results
        .iter()
        .map(|result| result.model.len())
        .chain([5])
        .max()
        .unwrap_or(5);
    let mut table = format!(
        "{:width$}  {:>9}  {:>6}  {:>6}  {:>5}  {:>6}\n",
        "Model", "Clips", "WER%", "CER%", "RTF", "Load"
    );
    for result in results {
        table += &format!(
            "{:width$}  {:>9}  {:>6.2}  {:>6.2}  {:>5.2}  {:>5.1}s\n",
            result.model,
            format!("{}/{}", result.clips, result.total_clips),
            result.wer_percent,
            result.cer_percent,
            result.rtf,
            result.load_seconds,
        );
    }
    table
}

/// Run `voicsh benchmark`: prepare the split, score each model, print and store results.
pub async fn run(options: &AccuracyOptions) -> anyhow::Result<()> {
    let config = fleurs::config_for(&options.language)?;
    let cache_root = paths::default_cache_root().with_context(|| {
        format!(
            "No cache directory found for the FLEURS dataset. Set {} to a writable directory.",
            paths::BENCH_DIR_ENV
        )
    })?;
    let results_dir = paths::results_dir(&dirs::data_dir().context(
        "No user data directory found for benchmark results. Set XDG_DATA_HOME or HOME.",
    )?);
    let models = models_to_score(&options.models)?;

    let split = fleurs::prepare(&cache_root.join("fleurs").join(config), config).await?;
    let clips = fleurs::select_evenly(split.clips(), options.limit);
    eprintln!(
        "Scoring {} on {} of {} FLEURS {config} clips (language '{}')",
        models.join(", "),
        clips.len(),
        split.clips().len(),
        options.language
    );

    let mut results = Vec::new();
    let mut failures = Vec::new();
    for model in &models {
        match score_model(model, options, config, &split, &clips).await {
            Ok(result) => {
                let path = write_result(&results_dir, &result)?;
                eprintln!(
                    "{model}: WER {:.2}%  CER {:.2}%  RTF {:.2} -> {}",
                    result.wer_percent,
                    result.cer_percent,
                    result.rtf,
                    path.display()
                );
                results.push(result);
            }
            Err(error) => {
                eprintln!("{model}: FAILED: {error:#}");
                failures.push((model.clone(), error));
            }
        }
    }

    println!();
    print!("{}", format_table(&results));
    report_failures(&failures);
    if results.is_empty() {
        bail!("No model was benchmarked successfully.");
    }
    Ok(())
}

/// Resolved catalog names to score: the requested ones, else all installed.
fn models_to_score(requested: &[String]) -> anyhow::Result<Vec<String>> {
    let models: Vec<String> = if requested.is_empty() {
        list_installed_models()
    } else {
        requested
            .iter()
            .map(|name| resolve_name(name).to_string())
            .collect()
    };
    if models.is_empty() {
        bail!(
            "No models installed to benchmark.\n\
             Name models to install and compare: voicsh benchmark --models base,parakeet-ultra-0.6b-int8\n\
             See all models: voicsh models list"
        );
    }
    Ok(models)
}

async fn score_model(
    model: &str,
    options: &AccuracyOptions,
    config: &str,
    split: &fleurs::FleursSplit,
    clips: &[Clip],
) -> anyhow::Result<ModelResult> {
    ensure_installed(model, options.no_download).await?;
    let clock = SystemClock;
    let loading = clock.now();
    let transcriber = open_transcriber(
        model,
        model_path(model),
        &TranscriberSettings {
            language: options.language.clone(),
            threads: options.threads,
            idle_unload_after: None,
        },
    )
    .with_context(|| format!("Failed to load {model}"))?;
    let load_seconds = clock.now().duration_since(loading).as_secs_f64();

    let bar = clip_bar(model, clips.len());
    let evaluation = catch_unwind(AssertUnwindSafe(|| {
        evaluate(
            transcriber.as_ref(),
            clips,
            split,
            &clock,
            &mut |done, errors| {
                bar.set_position(done as u64);
                bar.set_message(format!("WER {:.2}%", errors.wer_percent()));
            },
        )
    }))
    .map_err(|_| anyhow::anyhow!("{model} panicked during transcription"))??;
    bar.finish_and_clear();

    Ok(ModelResult {
        model: model.to_string(),
        language: options.language.clone(),
        dataset: fleurs::DATASET.to_string(),
        dataset_config: config.to_string(),
        dataset_revision: fleurs::REVISION.to_string(),
        clips: evaluation.clips,
        total_clips: split.clips().len(),
        wer_percent: evaluation.errors.wer_percent(),
        cer_percent: evaluation.errors.cer_percent(),
        rtf: evaluation.rtf(),
        audio_seconds: evaluation.audio_seconds,
        inference_seconds: evaluation.inference_seconds,
        load_seconds,
        threads: options.threads,
        voicsh_version: env!("CARGO_PKG_VERSION").to_string(),
        finished_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs()),
    })
}

/// Install `model` through the normal install path unless it is present.
async fn ensure_installed(model: &str, no_download: bool) -> anyhow::Result<()> {
    if is_model_installed(model) {
        return Ok(());
    }
    if no_download {
        bail!(
            "not installed and --no-download is set. Install it with: voicsh models install {model}"
        );
    }
    eprintln!("{model} is not installed; installing it now.");
    download_model(model, true).await.with_context(|| {
        format!("Failed to install {model}. Try: voicsh models install {model}")
    })?;
    Ok(())
}

fn clip_bar(model: &str, clips: usize) -> ProgressBar {
    let bar = ProgressBar::new(clips as u64);
    if let Ok(style) = ProgressStyle::default_bar()
        .template("{prefix} [{bar:30.cyan/blue}] {pos}/{len} clips  {msg}  ({eta})")
    {
        bar.set_style(style.progress_chars("=> "));
    }
    bar.set_prefix(model.to_string());
    bar
}

fn report_failures(failures: &[(String, anyhow::Error)]) {
    if failures.is_empty() {
        return;
    }
    eprintln!();
    eprintln!("Not benchmarked:");
    for (model, error) in failures {
        eprintln!("  {model}: {error:#}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::audio::vad::MockClock;
    use crate::error::{Result as VoicshResult, VoicshError};
    use crate::stt::transcriber::TranscriptionResult;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Clip audio held in memory, keyed by clip id.
    struct MemoryClips(HashMap<String, Vec<i16>>);

    impl ClipLoader for MemoryClips {
        fn load(&self, clip: &Clip) -> anyhow::Result<Vec<i16>> {
            self.0
                .get(&clip.id)
                .cloned()
                .with_context(|| format!("no audio for {}", clip.id))
        }
    }

    /// Answers by the first sample value and takes `cost` of mock-clock time per call.
    struct ScriptedTranscriber {
        answers: HashMap<i16, Option<&'static str>>,
        clock: MockClock,
        cost: Duration,
        calls: Mutex<Vec<i16>>,
    }

    impl Transcriber for ScriptedTranscriber {
        fn transcribe(&self, audio: &[i16]) -> VoicshResult<TranscriptionResult> {
            self.clock.advance(self.cost);
            let key = audio[0];
            self.calls.lock().unwrap().push(key);
            match self.answers[&key] {
                Some(text) => Ok(TranscriptionResult::from_text(text.to_string())),
                None => Err(VoicshError::Transcription {
                    message: "backend failed".to_string(),
                }),
            }
        }
        fn model_name(&self) -> &str {
            "scripted"
        }
        fn is_ready(&self) -> bool {
            true
        }
    }

    fn fixture(
        rows: &[(i16, &str, usize, Option<&'static str>)],
    ) -> (Vec<Clip>, MemoryClips, ScriptedTranscriber) {
        let clips = rows
            .iter()
            .map(|(key, reference, _, _)| Clip {
                id: key.to_string(),
                reference: reference.to_string(),
            })
            .collect();
        let audio = rows
            .iter()
            .map(|(key, _, seconds, _)| (key.to_string(), vec![*key; seconds * 16_000]))
            .collect();
        let transcriber = ScriptedTranscriber {
            answers: rows
                .iter()
                .map(|(key, _, _, answer)| (*key, *answer))
                .collect(),
            clock: MockClock::new(),
            cost: Duration::from_millis(500),
            calls: Mutex::new(Vec::new()),
        };
        (clips, MemoryClips(audio), transcriber)
    }

    #[test]
    fn evaluate_scores_times_and_warms_up() {
        let (clips, loader, transcriber) = fixture(&[
            (1, "Der Hund (er) bellt.", 2, Some("der hund er bellt")),
            (2, "Ein Haus.", 3, Some("ein maus")),
        ]);
        let mut progress = Vec::new();

        let evaluation = evaluate(
            &transcriber,
            &clips,
            &loader,
            &transcriber.clock,
            &mut |done, errors| progress.push((done, errors.word_edits)),
        )
        .unwrap();

        assert_eq!(
            evaluation,
            Evaluation {
                errors: ErrorCounts {
                    word_edits: 1,
                    reference_words: 6,
                    char_edits: 1,
                    reference_chars: 21,
                },
                clips: 2,
                audio_seconds: 5.0,
                // Two timed calls of 0.5 s each; the warm-up call is not counted.
                inference_seconds: 1.0,
            }
        );
        assert_eq!(evaluation.rtf(), 0.2);
        assert_eq!(*transcriber.calls.lock().unwrap(), [1, 1, 2]);
        assert_eq!(progress, [(1, 0), (2, 1)]);
    }

    #[test]
    fn evaluate_counts_empty_hypothesis_as_deletions() {
        let (clips, loader, transcriber) = fixture(&[(1, "eins zwei drei", 1, Some(""))]);

        let evaluation = evaluate(
            &transcriber,
            &clips,
            &loader,
            &transcriber.clock,
            &mut |_, _| {},
        )
        .unwrap();

        assert_eq!(evaluation.errors.wer_percent(), 100.0);
        assert_eq!(evaluation.errors.cer_percent(), 100.0);
    }

    #[test]
    fn evaluate_fails_with_the_clip_that_failed() {
        let (clips, loader, transcriber) =
            fixture(&[(1, "ja", 1, Some("ja")), (2, "nein", 1, None)]);

        let error = evaluate(
            &transcriber,
            &clips,
            &loader,
            &transcriber.clock,
            &mut |_, _| {},
        )
        .unwrap_err();

        assert_eq!(
            format!("{error:#}"),
            "Failed to transcribe clip 2: Transcription error: backend failed"
        );
    }

    #[test]
    fn evaluate_of_no_clips_is_empty() {
        let (_, loader, transcriber) = fixture(&[]);

        let evaluation = evaluate(
            &transcriber,
            &[],
            &loader,
            &transcriber.clock,
            &mut |_, _| {},
        )
        .unwrap();

        assert_eq!(evaluation.clips, 0);
        assert_eq!(evaluation.rtf(), 0.0);
        assert!(transcriber.calls.lock().unwrap().is_empty());
    }

    fn result(model: &str) -> ModelResult {
        ModelResult {
            model: model.to_string(),
            language: "de".to_string(),
            dataset: fleurs::DATASET.to_string(),
            dataset_config: "de_de".to_string(),
            dataset_revision: fleurs::REVISION.to_string(),
            clips: 50,
            total_clips: 862,
            wer_percent: 4.4912,
            cer_percent: 1.27,
            rtf: 0.081,
            audio_seconds: 600.0,
            inference_seconds: 48.6,
            load_seconds: 2.34,
            threads: None,
            voicsh_version: "0.0.0".to_string(),
            finished_at_unix: 1_800_000_000,
        }
    }

    #[test]
    fn write_result_replaces_the_previous_run() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("benchmarks");
        let mut first = result("parakeet-ultra-0.6b-int8");
        first.wer_percent = 9.0;
        write_result(&dir, &first).unwrap();

        let path = write_result(&dir, &result("parakeet-ultra-0.6b-int8")).unwrap();

        assert_eq!(path, dir.join("parakeet-ultra-0.6b-int8.de.json"));
        let stored: ModelResult =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(stored, result("parakeet-ultra-0.6b-int8"));
        let files: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(files, ["parakeet-ultra-0.6b-int8.de.json"]);
    }

    #[test]
    fn format_table_aligns_columns() {
        let table = format_table(&[result("parakeet-ultra-0.6b-int8"), result("base")]);
        assert_eq!(
            table,
            "Model                         Clips    WER%    CER%    RTF    Load\n\
             parakeet-ultra-0.6b-int8     50/862    4.49    1.27   0.08    2.3s\n\
             base                         50/862    4.49    1.27   0.08    2.3s\n"
        );
    }

    #[test]
    fn models_to_score_resolves_aliases() {
        let requested = ["large".to_string(), "base".to_string()];
        assert_eq!(
            models_to_score(&requested).unwrap(),
            ["large-v3-turbo", "base"]
        );
    }
}
