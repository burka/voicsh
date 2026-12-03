//! Benchmarking utilities for transcription performance testing.
//!
//! Provides system information collection, benchmark execution, and reporting.
//! Accuracy (WER/CER on FLEURS) lives in [`accuracy`].

pub mod accuracy;
pub mod fleurs;
pub mod paths;
pub mod score;

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use sysinfo::{
    CpuRefreshKind, MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, RefreshKind,
    System,
};

use crate::audio::wav::WavAudioSource;
use crate::defaults;
use crate::models::catalog::{ModelBackend, get_model};
use crate::models::download::{list_installed_models, model_path};
use crate::stt::loader::{TranscriberSettings, open_transcriber};
use crate::stt::transcriber::Transcriber;
use crate::stt::whisper::compute_default_threads;

/// GPU hardware information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mb: Option<u64>,
}

impl GpuInfo {
    /// Format as display string, e.g. "NVIDIA GeForce RTX 5060 Ti (16 GB)".
    pub fn display(&self) -> String {
        match self.vram_mb {
            Some(mb) => format!("{} ({} GB)", self.name, mb / 1024),
            None => self.name.clone(),
        }
    }
}

/// Detect available GPU hardware.
///
/// Returns GPU name and VRAM if detected (NVIDIA or AMD), or None if no GPU found.
pub fn detect_gpu() -> Option<GpuInfo> {
    // Try to detect NVIDIA GPU with VRAM
    let nvidia_result = std::process::Command::new("nvidia-smi")
        .arg("--query-gpu=name,memory.total")
        .arg("--format=csv,noheader")
        .output();

    if let Ok(output) = nvidia_result
        && output.status.success()
        && let Ok(gpu_line) = String::from_utf8(output.stdout)
    {
        let gpu_line = gpu_line.trim();
        if !gpu_line.is_empty() {
            return Some(parse_nvidia_gpu(gpu_line));
        }
    }

    // Try to detect AMD GPU via lspci
    let lspci_result = std::process::Command::new("lspci").output();
    if let Ok(output) = lspci_result
        && output.status.success()
        && let Ok(lspci_output) = String::from_utf8(output.stdout)
    {
        for line in lspci_output.lines() {
            let is_gpu = line.contains("VGA") || line.contains("3D");
            let is_amd = line.contains("AMD") || line.contains("Radeon");

            if is_gpu
                && is_amd
                && let Some(gpu_part) = line.split(':').nth(2)
            {
                return Some(GpuInfo {
                    name: format!("AMD {}", gpu_part.trim()),
                    vram_mb: None,
                });
            }
        }
    }

    None
}

/// Parse nvidia-smi CSV output like "GeForce RTX 5060 Ti, 16384 MiB".
fn parse_nvidia_gpu(line: &str) -> GpuInfo {
    let parts: Vec<&str> = line.splitn(2, ',').collect();
    let name = format!("NVIDIA {}", parts[0].trim());

    let vram_mb = parts.get(1).and_then(|mem_str| {
        let mem_str = mem_str.trim();
        // nvidia-smi reports "16384 MiB" — parse the number
        mem_str
            .split_whitespace()
            .next()
            .and_then(|n| n.parse::<u64>().ok())
    });

    GpuInfo { name, vram_mb }
}

/// Backend availability information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub name: String,
    pub available: bool,
    pub active: bool,
    pub compile_flags: String,
}

/// System information for benchmark reporting
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub cpu_model: String,
    pub cpu_cores: usize,
    pub cpu_threads: usize,
    pub cpu_frequency: Option<f32>,
    pub total_memory_mb: u64,
    pub available_memory_mb: u64,
    pub gpu_info: Option<GpuInfo>,
    pub whisper_backend: String,
    pub whisper_threads: usize,
    pub available_backends: Vec<BackendInfo>,
}

/// Load CPU and memory information only (never the process table, which costs
/// hundreds of milliseconds); without it neither detection nor benchmarking can proceed.
fn load_system() -> System {
    let refresh = RefreshKind::nothing()
        .with_cpu(CpuRefreshKind::everything())
        .with_memory(MemoryRefreshKind::everything());
    System::new_with_specifics(refresh).unwrap_or_else(|e| {
        eprintln!(
            "Failed to initialize system information: {e}. Run on a supported platform with /proc access."
        );
        std::process::exit(1);
    })
}

impl SystemInfo {
    pub fn detect() -> Self {
        let system = load_system();

        // CPU information
        let cpu_model = system
            .cpus()
            .first()
            .map(|cpu| cpu.brand().trim().to_string())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        let cpu_cores = System::physical_core_count().unwrap_or(1);
        let cpu_threads = system.cpus().len();

        let cpu_frequency = system
            .cpus()
            .first()
            .map(|cpu| cpu.frequency() as f32 / 1000.0); // Convert MHz to GHz

        let total_memory_mb = system.total_memory() / (1024 * 1024);
        let available_memory_mb = system.available_memory() / (1024 * 1024);

        // GPU detection - check for NVIDIA/AMD/Intel
        let gpu_info = detect_gpu();

        // Whisper backend - determined by compile-time features
        let whisper_backend = Self::detect_whisper_backend();

        // Thread count for whisper - None means auto-detect (use all cores)
        let whisper_threads = cpu_threads;

        // Detect available backends
        let available_backends = Self::detect_available_backends();

        Self {
            cpu_model,
            cpu_cores,
            cpu_threads,
            cpu_frequency,
            total_memory_mb,
            available_memory_mb,
            gpu_info,
            whisper_backend,
            whisper_threads,
            available_backends,
        }
    }

    fn detect_whisper_backend() -> String {
        if cfg!(feature = "cuda") {
            "whisper.cpp (CUDA)"
        } else if cfg!(feature = "vulkan") {
            "whisper.cpp (Vulkan)"
        } else if cfg!(feature = "hipblas") {
            "whisper.cpp (HIP/ROCm)"
        } else if cfg!(feature = "openblas") {
            "whisper.cpp (OpenBLAS)"
        } else {
            "whisper.cpp (CPU)"
        }
        .to_string()
    }

    fn detect_available_backends() -> Vec<BackendInfo> {
        vec![
            // CPU backend (always available)
            BackendInfo {
                name: "CPU".to_string(),
                available: true,
                active: cfg!(not(any(
                    feature = "cuda",
                    feature = "vulkan",
                    feature = "hipblas",
                    feature = "openblas"
                ))),
                compile_flags:
                    "--no-default-features --features whisper,benchmark,model-download,cli"
                        .to_string(),
            },
            // CUDA backend
            BackendInfo {
                name: "CUDA".to_string(),
                available: cfg!(feature = "cuda"),
                active: cfg!(feature = "cuda"),
                compile_flags: "--features cuda,benchmark,model-download,cli".to_string(),
            },
            // Vulkan backend
            BackendInfo {
                name: "Vulkan".to_string(),
                available: cfg!(feature = "vulkan"),
                active: cfg!(feature = "vulkan"),
                compile_flags: "--features vulkan,benchmark,model-download,cli".to_string(),
            },
            // HipBLAS backend
            BackendInfo {
                name: "HipBLAS".to_string(),
                available: cfg!(feature = "hipblas"),
                active: cfg!(feature = "hipblas"),
                compile_flags: "--features hipblas,benchmark,model-download,cli".to_string(),
            },
            // OpenBLAS backend
            BackendInfo {
                name: "OpenBLAS".to_string(),
                available: cfg!(feature = "openblas"),
                active: cfg!(feature = "openblas"),
                compile_flags: "--features openblas,benchmark,model-download,cli".to_string(),
            },
        ]
    }

    pub fn print_report(&self, _verbose: u8) {
        // Compact CPU info
        let cpu_info = format!(
            "{} ({}c/{}t)",
            self.cpu_model, self.cpu_cores, self.cpu_threads
        );

        // RAM info (approximate from total memory, but we don't have it directly)
        // For now, we'll skip RAM in the system line, or we could add it to SystemInfo

        // GPU info
        let gpu_info = if let Some(ref gpu) = self.gpu_info {
            if self.whisper_backend.contains("CPU") && !cfg!(feature = "parakeet-cuda") {
                format!("{} (not in use)", gpu.display())
            } else {
                gpu.display()
            }
        } else {
            "None".to_string()
        };

        // Backend info — show "17/20 threads" when not using all available
        let thread_info = if self.whisper_threads < self.cpu_threads {
            format!("{}/{} threads", self.whisper_threads, self.cpu_threads)
        } else {
            format!("{} threads", self.whisper_threads)
        };
        let backend_info = format!("{} ({})", self.whisper_backend, thread_info);

        // Print compact system info on one line
        println!(
            "System: {} | GPU: {} | Backend: {}",
            cpu_info, gpu_info, backend_info
        );
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub model_name: String,
    pub language: String,
    pub backend: String,
    pub transcription: String,
    pub detected_language: String,
    pub confidence: f32,
    pub elapsed_ms: u128,
    pub audio_duration_ms: u64,
    pub realtime_factor: f64,
    pub speed_multiplier: f64,
    pub cpu_usage_total: f32,
    pub cpu_usage_per_core: f32,
    pub memory_usage_mb: f64,
    pub model_size_mb: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub system_info: SystemInfo,
    pub audio_file: String,
    pub audio_samples: usize,
    pub audio_duration_ms: u64,
    pub iterations: usize,
    pub results: Vec<BenchmarkResult>,
}

/// Refresh the global CPU usage and this process's CPU and memory, nothing else.
fn refresh_own_usage(system: &mut System, pid: Pid) {
    system.refresh_cpu_specifics(CpuRefreshKind::nothing().with_usage());
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_cpu().with_memory(),
    );
}

pub struct ResourceMonitor {
    system: Arc<Mutex<System>>,
    pid: Pid,
    num_cpus: usize,
}

impl ResourceMonitor {
    pub fn new() -> Self {
        let mut system = load_system();
        // Safe: This is a benchmark tool; if we can't get PID, we can't benchmark
        let pid = sysinfo::get_current_pid().unwrap_or_else(|e| {
            eprintln!("Failed to get current process ID: {}", e);
            std::process::exit(1);
        });
        let num_cpus = system.cpus().len();
        refresh_own_usage(&mut system, pid);

        Self {
            system: Arc::new(Mutex::new(system)),
            pid,
            num_cpus,
        }
    }

    pub fn get_current_stats(&self) -> (f32, f32, f64) {
        // Safe: Mutex poisoning only happens if thread panics while holding lock
        // which doesn't happen in normal operation
        if let Ok(mut system) = self.system.lock() {
            refresh_own_usage(&mut system, self.pid);
        }

        let system = self.system.lock().unwrap_or_else(|e| e.into_inner());

        // Safe: Process must exist since we got its PID in new()
        let process = system.process(self.pid).unwrap_or_else(|| {
            eprintln!("Failed to get process info for PID {:?}", self.pid);
            std::process::exit(1);
        });

        let cpu_usage_total = process.cpu_usage();
        let cpu_usage_per_core = cpu_usage_total / self.num_cpus as f32;
        let memory_usage = process.memory() as f64 / (1024.0 * 1024.0);

        (cpu_usage_total, cpu_usage_per_core, memory_usage)
    }
}

impl Default for ResourceMonitor {
    fn default() -> Self {
        Self::new()
    }
}

pub fn load_wav_file(path: &str) -> anyhow::Result<(Vec<i16>, u64)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let source = WavAudioSource::from_reader(Box::new(reader))?;

    let samples = source.into_samples();
    let duration_ms = (samples.len() as u64 * 1000) / 16000;

    Ok((samples, duration_ms))
}

#[allow(clippy::too_many_arguments)]
pub fn benchmark_model(
    model_name: &str,
    language: &str,
    audio: &[i16],
    audio_duration_ms: u64,
    monitor: &ResourceMonitor,
    iterations: usize,
    verbose: u8,
    threads: usize,
) -> anyhow::Result<BenchmarkResult> {
    let transcriber = open_transcriber(
        model_name,
        model_path(model_name),
        &TranscriberSettings {
            language: language.to_string(),
            threads: Some(threads),
            idle_unload_after: None,
        },
    )?;

    let mut total_elapsed_ms = 0u128;
    let mut total_cpu_total = 0.0f32;
    let mut total_cpu_per_core = 0.0f32;
    let mut total_memory = 0.0f64;
    let mut last_result = None;

    for i in 0..iterations {
        if verbose >= 1 && iterations > 1 {
            print!("  Iteration {}/{}... ", i + 1, iterations);
        }

        let start = Instant::now();
        let result = transcriber.transcribe(audio)?;
        let elapsed = start.elapsed();

        let (cpu_total, cpu_per_core, memory) = monitor.get_current_stats();

        total_elapsed_ms += elapsed.as_millis();
        total_cpu_total += cpu_total;
        total_cpu_per_core += cpu_per_core;
        total_memory += memory;
        last_result = Some(result);

        if verbose >= 1 && iterations > 1 {
            println!("{}ms", elapsed.as_millis());
        }
    }

    let avg_elapsed_ms = total_elapsed_ms / iterations as u128;
    let avg_cpu_total = total_cpu_total / iterations as f32;
    let avg_cpu_per_core = total_cpu_per_core / iterations as f32;
    let avg_memory = total_memory / iterations as f64;

    let realtime_factor = if audio_duration_ms > 0 {
        avg_elapsed_ms as f64 / audio_duration_ms as f64
    } else {
        0.0
    };

    let speed_multiplier = if realtime_factor > 0.0 {
        1.0 / realtime_factor
    } else {
        0.0
    };

    // Get model size: try catalog first, fall back to file size on disk
    let model_size_mb = crate::models::catalog::get_model(model_name)
        .map(|m| m.size_mb as u64)
        .unwrap_or_else(|| {
            let path = model_path(model_name);
            path.metadata()
                .map(|m| m.len() / (1024 * 1024))
                .unwrap_or(0)
        });

    let result =
        last_result.ok_or_else(|| anyhow::anyhow!("No transcription result after iterations"))?;
    let backend = defaults::gpu_backend().to_string();

    Ok(BenchmarkResult {
        model_name: model_name.to_string(),
        language: language.to_string(),
        backend,
        transcription: result.text,
        detected_language: result.language,
        confidence: result.confidence,
        elapsed_ms: avg_elapsed_ms,
        audio_duration_ms,
        realtime_factor,
        speed_multiplier,
        cpu_usage_total: avg_cpu_total,
        cpu_usage_per_core: avg_cpu_per_core,
        memory_usage_mb: avg_memory,
        model_size_mb,
    })
}

pub fn print_results(results: &[BenchmarkResult], verbose: u8) {
    println!();

    // Standard output - simplified table
    println!(
        "{:<12} {:>11} {:>8} {:>10} {:>11} {:>10}",
        "Model", "Time (ms)", "RTF", "Speed", "CPU/Core %", "Mem (MB)"
    );
    println!("{}", "-".repeat(64));

    for result in results {
        println!(
            "{:<12} {:>11} {:>8.2} {:>9.2}x {:>11.1} {:>10.1}",
            result.model_name,
            result.elapsed_ms,
            result.realtime_factor,
            result.speed_multiplier,
            result.cpu_usage_per_core,
            result.memory_usage_mb
        );
    }

    // Show transcriptions only with verbose >= 1
    if verbose >= 1 {
        println!("\nTranscriptions:");
        for result in results {
            println!(
                "  {}: \"{}\" [detected: {}, confidence: {:.2}]",
                result.model_name,
                result.transcription.trim(),
                result.detected_language,
                result.confidence
            );
        }
    }
}

/// Print guidance based on benchmark results and system information.
///
/// Shows the fastest model, the best quality model that still runs at real-time,
/// and GPU acceleration suggestions if a GPU is detected but not in use.
pub fn print_guidance(results: &[BenchmarkResult], system_info: &SystemInfo) {
    if results.is_empty() {
        return;
    }

    println!("\nGuidance:");

    // Fastest model
    if let Some(fastest) = results.iter().min_by_key(|r| r.elapsed_ms) {
        println!(
            "  Fastest: {} ({:.1}x real-time)",
            fastest.model_name, fastest.speed_multiplier
        );
    }

    // Best quality model that still runs faster than real-time (RTF < 1.0)
    // Quality correlates with model size — larger models are more accurate.
    let realtime_capable: Vec<_> = results.iter().filter(|r| r.realtime_factor < 1.0).collect();

    if let Some(best_quality) = realtime_capable.iter().max_by_key(|r| r.model_size_mb) {
        let fastest = results.iter().min_by_key(|r| r.elapsed_ms);
        if fastest.is_none_or(|f| f.model_name != best_quality.model_name) {
            println!(
                "  Best quality at real-time: {} ({:.1}x real-time)",
                best_quality.model_name, best_quality.speed_multiplier
            );
        }
    } else {
        println!("  No model runs faster than real-time on this hardware.");
        println!("  Try --buffer 5m to tolerate slow transcription, or enable GPU acceleration.");
    }

    // Thread recommendation if not using all available threads
    let default_threads = compute_default_threads(system_info.cpu_threads);
    if system_info.whisper_threads < default_threads {
        println!(
            "  Tip: using {} of {} threads. Try --threads {} for better throughput.",
            system_info.whisper_threads, system_info.cpu_threads, default_threads,
        );
    }

    // GPU recommendation for benchmarked models this build keeps on the CPU
    if let Some(ref gpu) = system_info.gpu_info {
        let features = gpu_rebuild_features(
            &gpu.name,
            results.iter().map(|r| r.model_name.as_str()),
            !system_info.whisper_backend.contains("CPU"),
            cfg!(feature = "parakeet-cuda"),
        );
        if !features.is_empty() {
            println!(
                "\n  GPU detected ({}) but these models ran on the CPU. Rebuild to use it:",
                gpu.display()
            );
            println!(
                "    cargo build --release --features {}",
                features.join(",")
            );
            if features.contains(&"parakeet-cuda") {
                println!(
                    "  parakeet-cuda needs cuDNN 9 for CUDA 13; see DEVELOPMENT.md, \"GPU Backend Dependencies\"."
                );
            }
        }
    }

    // Suggest more models when few are installed
    if list_installed_models().len() <= 2 {
        println!("\n  Run 'voicsh models list' to discover more models to compare.");
    }
}

/// Cargo features that would move the benchmarked models onto the detected GPU.
///
/// Whisper uses the GPU through whisper.cpp (`cuda` on NVIDIA, `hipblas` on
/// AMD); full-precision Parakeet models through `parakeet-cuda` (NVIDIA only).
/// int8 Parakeet models stay on the CPU in every build.
fn gpu_rebuild_features<'a>(
    gpu_name: &str,
    model_names: impl IntoIterator<Item = &'a str>,
    whisper_on_gpu: bool,
    parakeet_on_gpu: bool,
) -> Vec<&'static str> {
    let nvidia = gpu_name.contains("NVIDIA");
    let whisper_feature = if nvidia {
        Some("cuda")
    } else if gpu_name.contains("AMD") {
        Some("hipblas")
    } else {
        None
    };
    let mut features = Vec::new();
    for name in model_names {
        let feature = match get_model(name).map(|model| (model.backend, model.quantized)) {
            None | Some((ModelBackend::Whisper, _)) if !whisper_on_gpu => whisper_feature,
            Some((ModelBackend::ParakeetTdt(_) | ModelBackend::Nemotron(_), false))
                if nvidia && !parakeet_on_gpu =>
            {
                Some("parakeet-cuda")
            }
            _ => None,
        };
        if let Some(feature) = feature
            && !features.contains(&feature)
        {
            features.push(feature);
        }
    }
    features
}

pub fn print_json_report(report: &BenchmarkReport) {
    match serde_json::to_string_pretty(report) {
        Ok(json) => println!("{}", json),
        Err(e) => eprintln!("Error serializing to JSON: {}", e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nvidia_gpu_with_vram() {
        let info = parse_nvidia_gpu("GeForce RTX 5060 Ti, 16384 MiB");
        assert_eq!(info.name, "NVIDIA GeForce RTX 5060 Ti");
        assert_eq!(info.vram_mb, Some(16384));
    }

    #[test]
    fn parse_nvidia_gpu_name_only() {
        let info = parse_nvidia_gpu("GeForce RTX 4090");
        assert_eq!(info.name, "NVIDIA GeForce RTX 4090");
        assert_eq!(info.vram_mb, None);
    }

    const NVIDIA: &str = "NVIDIA GeForce RTX 5060 Ti";

    #[test]
    fn gpu_rebuild_features_suggests_each_engine_once_on_cpu_build() {
        let models = [
            "base",
            "parakeet-tdt-0.6b-v3",
            "small",
            "parakeet-tdt-0.6b-v3",
        ];
        assert_eq!(
            gpu_rebuild_features(NVIDIA, models, false, false),
            vec!["cuda", "parakeet-cuda"]
        );
    }

    #[test]
    fn gpu_rebuild_features_suggests_nothing_once_parakeet_runs_on_gpu() {
        assert_eq!(
            gpu_rebuild_features(NVIDIA, ["parakeet-tdt-0.6b-v3"], false, true),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn gpu_rebuild_features_keeps_int8_parakeet_on_cpu() {
        assert_eq!(
            gpu_rebuild_features(NVIDIA, ["parakeet-ultra-0.6b-int8"], false, false),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn gpu_rebuild_features_suggests_parakeet_cuda_only_on_nvidia() {
        assert_eq!(
            gpu_rebuild_features(
                "AMD Radeon RX 7900 XTX",
                ["parakeet-tdt-0.6b-v3", "custom-model"],
                false,
                false
            ),
            vec!["hipblas"]
        );
    }

    #[test]
    fn gpu_rebuild_features_suggests_parakeet_cuda_when_whisper_already_on_gpu() {
        assert_eq!(
            gpu_rebuild_features(NVIDIA, ["base", "parakeet-tdt-0.6b-v3"], true, false),
            vec!["parakeet-cuda"]
        );
    }

    #[test]
    fn gpu_info_display_with_vram() {
        let info = GpuInfo {
            name: "NVIDIA GeForce RTX 5060 Ti".to_string(),
            vram_mb: Some(16384),
        };
        assert_eq!(info.display(), "NVIDIA GeForce RTX 5060 Ti (16 GB)");
    }

    #[test]
    fn gpu_info_display_without_vram() {
        let info = GpuInfo {
            name: "AMD Radeon RX 7900 XTX".to_string(),
            vram_mb: None,
        };
        assert_eq!(info.display(), "AMD Radeon RX 7900 XTX");
    }

    #[test]
    fn test_system_info_detect() {
        let system_info = SystemInfo::detect();

        // Verify defaults and reasonable values
        assert!(!system_info.cpu_model.is_empty());
        assert!(system_info.cpu_model != "Unknown CPU"); // Most systems have CPU info
        assert!(system_info.cpu_cores > 0);
        assert!(system_info.cpu_threads > 0);
        assert!(system_info.cpu_threads >= system_info.cpu_cores);
        assert!(system_info.total_memory_mb > 0);
        assert!(system_info.available_memory_mb <= system_info.total_memory_mb);
        assert!(!system_info.whisper_backend.is_empty());
        assert!(system_info.whisper_backend.contains("whisper.cpp"));
        assert!(system_info.whisper_threads > 0);
        assert!(!system_info.available_backends.is_empty());

        // Verify CPU backend is always available
        let cpu_backend = system_info
            .available_backends
            .iter()
            .find(|b| b.name == "CPU");
        let cpu = cpu_backend.unwrap();
        assert!(cpu.available);
    }

    #[test]
    fn test_resource_monitor_new() {
        let monitor = ResourceMonitor::new();

        // Verify monitor was created successfully
        // Get stats to verify the monitor is functional
        let (cpu_total, cpu_per_core, memory) = monitor.get_current_stats();

        // A running test process always has resident memory; per-core is total / cores
        assert!(memory > 0.0, "own RSS must be reported, got {memory}");
        assert!(cpu_total >= 0.0);
        let cores = SystemInfo::detect().cpu_threads as f32;
        assert!((cpu_per_core - cpu_total / cores).abs() < 1e-3);
    }

    #[test]
    fn test_resource_monitor_default() {
        let monitor = ResourceMonitor::default();

        let (cpu, _, mem) = monitor.get_current_stats();

        assert!(cpu >= 0.0);
        assert!(mem > 0.0, "own RSS must be reported, got {mem}");
    }

    #[test]
    fn parse_nvidia_gpu_malformed_empty_vram() {
        // Edge case: empty VRAM field
        let info = parse_nvidia_gpu("GeForce RTX 4090, ");
        assert_eq!(info.name, "NVIDIA GeForce RTX 4090");
        assert_eq!(info.vram_mb, None);
    }

    #[test]
    fn parse_nvidia_gpu_malformed_non_numeric_vram() {
        // Edge case: non-numeric VRAM
        let info = parse_nvidia_gpu("Tesla V100, NotANumber MiB");
        assert_eq!(info.name, "NVIDIA Tesla V100");
        assert_eq!(info.vram_mb, None);
    }

    #[test]
    fn test_backend_info_cpu_always_active() {
        // The backend list is compile-time only; no need for a full system scan.
        let available_backends = SystemInfo::detect_available_backends();
        let cpu_backends: Vec<_> = available_backends
            .iter()
            .filter(|b| b.name == "CPU")
            .collect();

        assert_eq!(cpu_backends.len(), 1);
        let cpu_backend = cpu_backends[0];
        assert!(
            cpu_backend.available,
            "CPU backend must always be available"
        );
        assert!(!cpu_backend.compile_flags.is_empty());
    }
}
