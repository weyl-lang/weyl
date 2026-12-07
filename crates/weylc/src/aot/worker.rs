//! Process supervision for native compilation and execution.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use weyl_mlir::aot::Toolchain;
use weyl_mlir::artifact::{ArtifactKind, CompileOptions, compile};
use weyl_tir::TirKernel;

use super::{NEXT, OptimizationReport, OptimizeParams, SearchDir, SearchResources, SearchUsage};

#[derive(Serialize, Deserialize)]
enum Mode {
    Search(OptimizeParams),
    Compile(CompileOptions),
}

#[derive(Serialize, Deserialize)]
struct Job {
    mlir_opt: PathBuf,
    mlir_translate: PathBuf,
    clang: PathBuf,
    kernels: Vec<(String, TirKernel)>,
    output: PathBuf,
    checkpoint: PathBuf,
    wall_ms: u64,
    mode: Mode,
}

#[derive(Deserialize)]
struct Completed {
    artifact: ArtifactPaths,
    report: OptimizationReport,
}

#[derive(Deserialize)]
struct ArtifactPaths {
    binary: PathBuf,
    header: PathBuf,
    manifest: PathBuf,
}

/// Search in a worker owned by this driver. Kernel execution and compiler tools
/// share its process group, so cancellation also stops a running native call.
pub fn isolated_search(
    executable: &Path,
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    params: &OptimizeParams,
) -> Result<OptimizationReport> {
    params.validate()?;
    let (report, _) = supervise(
        executable,
        tools,
        kernels,
        output,
        Mode::Search(params.clone()),
        params.resources,
        u64::from(params.wall_seconds) * 1000,
    )?;
    report.context("native worker returned no search result")
}

/// Apply a recorded plan with the same process limits, without measuring candidates.
pub fn isolated_compile(
    executable: &Path,
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    options: CompileOptions,
    resources: SearchResources,
    wall_ms: u64,
) -> Result<SearchUsage> {
    supervise(
        executable,
        tools,
        kernels,
        output,
        Mode::Compile(options),
        resources,
        wall_ms,
    )
    .map(|(_, usage)| usage)
}

/// Entrypoint of the hidden worker command. The supervisor installs OS limits
/// before exec; this process owns only its private staging directory.
pub fn run_worker(path: &Path) -> Result<()> {
    let job: Job = serde_json::from_reader(File::open(path)?)?;
    let tools = Toolchain {
        mlir_opt: job.mlir_opt,
        mlir_translate: job.mlir_translate,
        clang: job.clang,
        version: String::new(),
        deadline: Some(Instant::now() + Duration::from_millis(job.wall_ms.saturating_sub(50))),
        isolate_tools: false,
    };
    let kernels: Vec<_> = job
        .kernels
        .iter()
        .map(|(name, k)| (name.as_str(), k))
        .collect();
    let report = match job.mode {
        Mode::Search(params) => Some(super::optimize_with_checkpoint(
            &tools,
            &kernels,
            &job.output,
            &params,
            Some(&job.checkpoint),
        )?),
        Mode::Compile(options) => {
            compile(&tools, &kernels, &job.output, ArtifactKind::Shared, options)?;
            None
        }
    };
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    Ok(())
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: spawn assigned a new process group whose ID is this child's PID.
        unsafe {
            libc::kill(-(self.0.id() as i32), libc::SIGKILL);
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn disk_bytes(path: &Path) -> Result<u64> {
    fn walk(path: &Path, seen: &mut std::collections::HashSet<(u64, u64)>) -> Result<u64> {
        let mut bytes = 0u64;
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            if metadata.is_dir() {
                match walk(&entry.path(), seen) {
                    Ok(size) => bytes = bytes.saturating_add(size),
                    Err(e)
                        if e.downcast_ref::<std::io::Error>()
                            .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) => {}
                    Err(e) => return Err(e),
                }
            } else {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if !seen.insert((metadata.dev(), metadata.ino())) {
                        continue;
                    }
                }
                bytes = bytes.saturating_add(metadata.len());
            }
        }
        Ok(bytes)
    }
    let mut seen = std::collections::HashSet::new();
    walk(path, &mut seen)
}

#[cfg(target_os = "linux")]
fn group_usage(group: u32) -> Result<(u64, u64)> {
    // Includes both live process CPU time and waited-for descendants. Shared
    // resident pages are charged to each process that maps them.
    let mut ticks = 0u64;
    let mut pages = 0u64;
    for entry in std::fs::read_dir("/proc")? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_none_or(|s| s.parse::<u32>().is_err())
        {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((_, fields)) = stat.rsplit_once(')') else {
            continue;
        };
        let fields: Vec<_> = fields.split_whitespace().collect();
        let number = |i: usize| {
            fields
                .get(i)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
        };
        if number(2) != u64::from(group) {
            continue;
        }
        ticks = ticks
            .saturating_add(number(11))
            .saturating_add(number(12))
            .saturating_add(number(13))
            .saturating_add(number(14));
        pages = pages.saturating_add(number(21));
    }
    // SAFETY: sysconf reads constants and does not access Rust-managed memory.
    let (frequency, page_size) = unsafe {
        (
            libc::sysconf(libc::_SC_CLK_TCK),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    ensure!(
        frequency > 0 && page_size > 0,
        "cannot read OS resource accounting units"
    );
    Ok((
        ticks.saturating_mul(1000) / frequency as u64,
        pages.saturating_mul(page_size as u64),
    ))
}

#[cfg(target_os = "linux")]
fn constrain(command: &mut Command, resources: SearchResources) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
    // SAFETY: the post-fork closure only calls async-signal-safe setrlimit and
    // builds an OS error on failure. It captures plain integer limits.
    unsafe {
        command.pre_exec(move || {
            for (resource, value) in [
                (libc::RLIMIT_AS, resources.memory_bytes),
                (libc::RLIMIT_CPU, u64::from(resources.cpu_seconds)),
                (libc::RLIMIT_FSIZE, resources.disk_bytes),
                (libc::RLIMIT_CORE, 0),
            ] {
                let limit = libc::rlimit {
                    rlim_cur: value as libc::rlim_t,
                    rlim_max: value as libc::rlim_t,
                };
                if libc::setrlimit(resource, &limit) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

fn publish(paths: &ArtifactPaths, output: &Path) -> Result<()> {
    let dst_paths: Vec<PathBuf> = [".h", ".json", ""]
        .into_iter()
        .map(|suffix| {
            let mut destination = output.as_os_str().to_os_string();
            destination.push(suffix);
            PathBuf::from(destination)
        })
        .collect();
    weyl_mlir::artifact::publish_artifact_files(&[
        (paths.header.as_path(), dst_paths[0].as_path()),
        (paths.manifest.as_path(), dst_paths[1].as_path()),
        (paths.binary.as_path(), dst_paths[2].as_path()),
    ])?;
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn supervise(
    _executable: &Path,
    _tools: &Toolchain,
    _kernels: &[(&str, &TirKernel)],
    _output: &Path,
    _mode: Mode,
    _resources: SearchResources,
    _wall_ms: u64,
) -> Result<(Option<OptimizationReport>, SearchUsage)> {
    bail!("native search resource supervision requires Linux")
}

#[cfg(target_os = "linux")]
fn supervise(
    executable: &Path,
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    mode: Mode,
    resources: SearchResources,
    wall_ms: u64,
) -> Result<(Option<OptimizationReport>, SearchUsage)> {
    let started = Instant::now();
    let wall_ms = tools.deadline.map_or(wall_ms, |deadline| {
        wall_ms.min(
            deadline
                .saturating_duration_since(started)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64,
        )
    });
    ensure!(
        wall_ms > 0
            && resources.cpu_seconds > 0
            && resources.memory_bytes > 0
            && resources.disk_bytes > 0,
        "native resource budget is exhausted"
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = std::fs::canonicalize(parent)?;
    let staging = loop {
        let path = parent.join(format!(
            ".weyl-worker-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => break SearchDir(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let job_path = staging.0.join("job.json");
    let checkpoint = staging.0.join("completed.json");
    let job_output = staging.0.join("kernels.so");
    let paths = ArtifactPaths {
        header: staging.0.join("kernels.so.h"),
        manifest: staging.0.join("kernels.so.json"),
        binary: job_output.clone(),
    };
    let job = Job {
        mlir_opt: tools.mlir_opt.clone(),
        mlir_translate: tools.mlir_translate.clone(),
        clang: tools.clang.clone(),
        kernels: kernels
            .iter()
            .map(|(name, k)| ((*name).into(), (*k).clone()))
            .collect(),
        output: job_output,
        checkpoint: checkpoint.clone(),
        wall_ms,
        mode,
    };
    serde_json::to_writer(File::create(&job_path)?, &job)?;
    ensure!(
        disk_bytes(&staging.0)? < resources.disk_bytes,
        "native input exceeds the disk budget"
    );
    let result_path = staging.0.join("result.json");
    let errors_path = staging.0.join("errors.txt");
    let mut command = Command::new(executable);
    command
        .env("TMPDIR", &staging.0)
        .arg("__native-search")
        .arg(&job_path)
        .stdin(Stdio::null())
        .stdout(File::create(&result_path)?)
        .stderr(File::create(&errors_path)?);
    constrain(&mut command, resources);
    let mut process = Process(command.spawn().context("start native worker")?);
    let mut usage = SearchUsage {
        wall_ms: 0,
        cpu_ms: 0,
        peak_resident_bytes: 0,
        peak_disk_bytes: 0,
    };
    let mut reason = None;
    let status = loop {
        let (cpu_ms, resident) = group_usage(process.0.id())?;
        usage.cpu_ms = usage.cpu_ms.max(cpu_ms);
        usage.peak_resident_bytes = usage.peak_resident_bytes.max(resident);
        usage.peak_disk_bytes = usage.peak_disk_bytes.max(disk_bytes(&staging.0)?);
        usage.wall_ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        for (exceeded, resource) in [
            (usage.wall_ms >= wall_ms, "wall-time"),
            (
                usage.cpu_ms >= u64::from(resources.cpu_seconds) * 1000,
                "CPU",
            ),
            (usage.peak_resident_bytes > resources.memory_bytes, "memory"),
            (usage.peak_disk_bytes > resources.disk_bytes, "disk"),
        ] {
            if exceeded {
                reason = Some(format!("native {resource} budget exhausted"));
                break;
            }
        }
        if reason.is_some() {
            break None;
        }
        if let Some(status) = process.0.try_wait()? {
            break Some(status);
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(process); // Always terminate the whole group before reading or publishing files.
    if status.is_some_and(|s| s.success()) {
        let mut report: Option<OptimizationReport> =
            serde_json::from_reader(File::open(result_path)?)?;
        if let Some(report) = &mut report {
            report.usage = Some(usage);
        }
        publish(&paths, output)?;
        return Ok((report, usage));
    }
    let message = match reason {
        Some(reason) => reason,
        None => {
            let mut error = File::open(errors_path)?;
            let start = error.metadata()?.len().saturating_sub(4096);
            error.seek(SeekFrom::Start(start))?;
            let mut text = String::new();
            error.read_to_string(&mut text)?;
            format!("native worker failed ({status:?}): {}", text.trim())
        }
    };
    if checkpoint.is_file() {
        let mut completed: Completed = serde_json::from_reader(File::open(checkpoint)?)?;
        completed.report.budget_exhausted = true;
        completed.report.usage = Some(usage);
        completed.report.failures.push(message);
        publish(&completed.artifact, output)?;
        return Ok((Some(completed.report), usage));
    }
    bail!("{message}")
}
