//! Budgeted search over native compiler plans using caller-supplied workloads.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_ffi::native::NativeKernels;
use weyl_mlir::aot::Toolchain;
use weyl_mlir::artifact::{ArtifactKind, CompileOptions, compile};
use weyl_tir::TirKernel;

mod worker;
pub use worker::{isolated_compile, isolated_search, run_worker};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchResources {
    pub cpu_seconds: u32,
    pub memory_bytes: u64,
    pub disk_bytes: u64,
}

impl Default for SearchResources {
    fn default() -> Self {
        Self {
            cpu_seconds: 60,
            memory_bytes: 4 << 30,
            disk_bytes: 1 << 30,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SearchUsage {
    pub wall_ms: u64,
    pub cpu_ms: u64,
    pub peak_resident_bytes: u64,
    pub peak_disk_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    ExecutionTime,
    CompilationTime,
    ArtifactSize,
    KernelMemory,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    /// In a `NativeSchedule`, the TIR kernel index, one of those in its `kernels`. The
    /// search itself receives it as the position of that kernel in the exported list.
    pub kernel: usize,
    pub input: Vec<f64>,
}

/// An LLM may propose these choices; it cannot replace kernels or coefficients.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptimizeParams {
    pub candidates: Vec<CompileOptions>,
    pub workloads: Vec<Workload>,
    pub objective: Objective,
    pub repetitions: u32,
    pub wall_seconds: u32,
    #[serde(default)]
    pub resources: SearchResources,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NativeSchedule {
    /// Indices in the source program's TIR kernel list, in export order.
    pub kernels: Vec<usize>,
    pub search: OptimizeParams,
}

impl OptimizeParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.resources.cpu_seconds > 0
                && self.resources.memory_bytes > 0
                && self.resources.disk_bytes > 0,
            "native resource budgets must be positive"
        );
        ensure!(
            !self.candidates.is_empty() && self.candidates.len() <= 32,
            "provide between 1 and 32 compiler plans"
        );
        ensure!(!self.workloads.is_empty(), "provide numerical workloads");
        ensure!(
            self.workloads
                .iter()
                .all(|w| w.input.iter().all(|x| x.is_finite())),
            "workload inputs must be finite"
        );
        ensure!(
            (1..=1_000_000).contains(&self.repetitions),
            "repetitions must be between 1 and 1000000"
        );
        ensure!(
            (1..=3600).contains(&self.wall_seconds),
            "wall_seconds must be between 1 and 3600"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Measurement {
    pub plan: CompileOptions,
    pub compilation_ms: f64,
    /// Time per complete workload set; the median of three measured batches.
    pub execution_ns: f64,
    pub artifact_bytes: u64,
    pub resources: weyl_mlir::artifact::Resources,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct OptimizationReport {
    /// This plan can be applied directly without repeating the search.
    pub selected: CompileOptions,
    pub selected_candidate: usize,
    pub measurements: Vec<Measurement>,
    pub failures: Vec<String>,
    pub budget_exhausted: bool,
    pub usage: Option<SearchUsage>,
}

static NEXT: AtomicU64 = AtomicU64::new(0);
struct SearchDir(PathBuf);
impl Drop for SearchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Compile and measure candidates, retaining the best completed artifact.
/// The workload is fixed across candidates, and floating-point fast math is disabled.
#[cfg(test)]
fn optimize(
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    params: &OptimizeParams,
) -> Result<OptimizationReport> {
    optimize_with_checkpoint(tools, kernels, output, params, None)
}

fn optimize_with_checkpoint(
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    params: &OptimizeParams,
    checkpoint: Option<&Path>,
) -> Result<OptimizationReport> {
    params.validate()?;
    ensure!(!kernels.is_empty(), "no numerical kernels to optimize");
    ensure!(
        (0..kernels.len()).all(|i| params.workloads.iter().any(|w| w.kernel == i)),
        "provide at least one workload for each exported kernel"
    );
    let deadline = Instant::now() + Duration::from_secs(params.wall_seconds.into());
    let mut tools = tools.clone();
    tools.deadline = Some(tools.deadline.map_or(deadline, |d| d.min(deadline)));
    let deadline = tools.deadline.unwrap();
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir = loop {
        let path = parent.join(format!(
            ".weyl-search-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => break SearchDir(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let reference = weyl_ffi::Kernels::new(kernels.iter().map(|(_, k)| (*k).clone()).collect());
    let expected = params
        .workloads
        .iter()
        .map(|w| -> Result<Vec<f64>> {
            let kernel = reference.get(w.kernel)?;
            Ok(match kernel {
                TirKernel::MatVec { .. } | TirKernel::AffineMap(_) | TirKernel::Tensor(_) => {
                    reference.apply(w.kernel, &w.input)?
                }
                TirKernel::SeriesTable { .. }
                | TirKernel::MultiSeriesTable { .. }
                | TirKernel::OperatorSeries { .. } => {
                    vec![reference.eval_at(w.kernel, &w.input)?]
                }
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut measurements = Vec::new();
    let mut failures = Vec::new();
    let mut best: Option<(f64, usize, weyl_mlir::artifact::Artifact)> = None;
    for (candidate, options) in params.candidates.iter().enumerate() {
        if Instant::now() >= deadline {
            break;
        }
        let start = Instant::now();
        let path = dir.0.join(format!("candidate-{candidate}.so"));
        let artifact = match compile(
            &tools,
            kernels,
            &path,
            ArtifactKind::Shared,
            options.clone(),
        ) {
            Ok(artifact) => artifact,
            Err(e) => {
                failures.push(format!("candidate {candidate}: {e}"));
                continue;
            }
        };
        let compilation_ms = start.elapsed().as_secs_f64() * 1000.0;
        // SAFETY: both artifact and metadata were just produced by the compiler.
        let native = match unsafe { NativeKernels::load(&artifact.binary, &artifact.manifest) } {
            Ok(native) => native,
            Err(e) => {
                failures.push(format!("candidate {candidate}: {e}"));
                continue;
            }
        };
        let mut buffers = expected
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect::<Vec<_>>();
        let mut valid = true;
        for ((workload, expected), buffer) in
            params.workloads.iter().zip(&expected).zip(&mut buffers)
        {
            if let Err(e) = native.call_into(workload.kernel, &workload.input, buffer) {
                valid = false;
                failures.push(format!("candidate {candidate}: {e}"));
                break;
            }
            if !buffer
                .iter()
                .zip(expected)
                .all(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits())
            {
                valid = false;
                failures.push(format!(
                    "candidate {candidate}: numerical result differs from the TIR evaluator"
                ));
                break;
            }
        }
        if !valid {
            continue;
        }
        let mut samples = Vec::new();
        let mut failed = None;
        'batches: for _ in 0..3 {
            let started = Instant::now();
            for _ in 0..params.repetitions {
                if Instant::now() >= deadline {
                    break;
                }
                for (workload, buffer) in params.workloads.iter().zip(&mut buffers) {
                    if let Err(e) = native.call_into(
                        workload.kernel,
                        std::hint::black_box(&workload.input),
                        buffer,
                    ) {
                        failed = Some(e);
                        break 'batches;
                    }
                    std::hint::black_box(&*buffer);
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            samples.push(started.elapsed().as_secs_f64() * 1e9 / f64::from(params.repetitions));
        }
        drop(native);
        if let Some(e) = failed {
            failures.push(format!("candidate {candidate}: {e}"));
            continue;
        }
        if samples.len() != 3 {
            break;
        }
        samples.sort_by(f64::total_cmp);
        let measurement = Measurement {
            plan: options.clone(),
            compilation_ms,
            execution_ns: samples[1],
            artifact_bytes: std::fs::metadata(&artifact.binary)?.len(),
            resources: serde_json::from_slice::<weyl_mlir::artifact::Manifest>(&std::fs::read(
                &artifact.manifest,
            )?)?
            .resources,
        };
        let score = match params.objective {
            Objective::ExecutionTime => measurement.execution_ns,
            Objective::CompilationTime => measurement.compilation_ms,
            Objective::ArtifactSize => measurement.artifact_bytes as f64,
            Objective::KernelMemory => measurement.resources.kernel_storage_bytes() as f64,
        };
        if best.as_ref().is_none_or(|(cost, _, _)| score < *cost) {
            best = Some((score, candidate, artifact));
        }
        measurements.push(measurement);
        if let (Some(path), Some((_, selected, artifact))) = (checkpoint, &best) {
            // Keep the completed artifact alive independently of search cleanup
            // and final publication if the supervisor cancels this process.
            let saved = path.with_file_name(format!("completed-{selected}.so"));
            let mut saved_paths = Vec::new();
            for (source, suffix) in [
                (&artifact.binary, ""),
                (&artifact.header, ".h"),
                (&artifact.manifest, ".json"),
            ] {
                let mut destination = saved.as_os_str().to_os_string();
                destination.push(suffix);
                let destination = PathBuf::from(destination);
                if !destination.exists() {
                    std::fs::hard_link(source, &destination)?;
                }
                saved_paths.push(destination);
            }
            let completed = serde_json::json!({
                "artifact": { "binary": saved_paths[0], "header": saved_paths[1], "manifest": saved_paths[2] },
                "report": { "selected": params.candidates[*selected], "selected_candidate": selected,
                    "measurements": measurements, "failures": failures, "budget_exhausted": false, "usage": null }
            });
            let temporary = path.with_extension("pending");
            std::fs::write(&temporary, serde_json::to_vec(&completed)?)?;
            std::fs::rename(temporary, path)?;
        }
    }
    let Some((_, selected_candidate, artifact)) = best else {
        bail!(
            "no candidate completed within the budget: {}",
            failures.join("; ")
        );
    };
    for (source, suffix) in [
        (&artifact.header, ".h"),
        (&artifact.manifest, ".json"),
        (&artifact.binary, ""),
    ] {
        let mut destination = output.as_os_str().to_os_string();
        destination.push(suffix);
        std::fs::rename(source, PathBuf::from(destination))?;
    }
    Ok(OptimizationReport {
        selected: params.candidates[selected_candidate].clone(),
        selected_candidate,
        measurements,
        failures,
        budget_exhausted: Instant::now() >= deadline,
        usage: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_canonical::{PauliAxis, PauliWord, Phase};
    use weyl_mlir::aot::OptimizationPass;
    use weyl_mlir::artifact::{LoopOptions, Optimization};
    use weyl_mlir::lower::{LoweringOptions, MatVecOrder, PermutationStorage};
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, Precision, SectorBasis};

    #[test]
    fn search_selects_compact_sector_kernel_and_reuses_its_plan() {
        let tools = Toolchain::discover().expect("native search requires LLVM tools");
        let dir = SearchDir(
            std::env::temp_dir().join(format!("weyl-search-test-{}", std::process::id())),
        );
        std::fs::create_dir(&dir.0).unwrap();
        let term = |n, factors: &[(u32, PauliAxis)]| PauliTerm {
            coeff: Rational::new_i64(n, 7).unwrap(),
            phase: Phase::One,
            word: PauliWord::from_factors(factors.iter().copied()).1,
        };
        use PauliAxis::{X, Y, Z};
        let kernel = TirKernel::MatVec {
            basis: SectorBasis {
                n_qubits: 3,
                label: "even".into(),
                states: vec![6, 0, 5, 3],
            },
            terms: vec![
                term(2, &[(0, Z)]),
                term(-3, &[(0, X), (1, X)]),
                term(5, &[(1, Y), (2, Y)]),
                term(1, &[(0, X)]),
            ],
            precision: Precision::F64,
        };
        let kernels = [("hamiltonian", &kernel)];
        let input = vec![0.125, -0.25, 0.75, 0.5];
        let expected = kernel.apply_matvec_f64(&input).unwrap();
        let optimized = CompileOptions {
            optimization: Optimization::O2,
            lowering: LoweringOptions {
                matvec_order: MatVecOrder::RowsFirst,
                permutation: PermutationStorage::Compute,
            },
            loops: LoopOptions::Unroll,
            passes: vec![
                OptimizationPass::Canonicalize,
                OptimizationPass::Cse,
                OptimizationPass::LoopInvariantCodeMotion,
                OptimizationPass::Mem2reg,
            ],
        };
        let output = dir.0.join("selected.so");
        let report = optimize(
            &tools,
            &kernels,
            &output,
            &OptimizeParams {
                candidates: vec![CompileOptions::default(), optimized],
                workloads: vec![Workload {
                    kernel: 0,
                    input: input.clone(),
                }],
                objective: Objective::KernelMemory,
                repetitions: 100,
                wall_seconds: 60,
                resources: SearchResources::default(),
            },
        )
        .unwrap();
        assert_eq!(report.selected_candidate, 1);
        assert!(report.failures.is_empty());
        assert!(
            report.measurements[1].resources.kernel_storage_bytes()
                < report.measurements[0].resources.kernel_storage_bytes()
        );
        let replayed = compile(
            &tools,
            &kernels,
            &dir.0.join("reused.so"),
            ArtifactKind::Shared,
            report.selected,
        )
        .unwrap();
        // SAFETY: this test just generated the artifact and its metadata.
        let native = unsafe { NativeKernels::load(&replayed.binary, &replayed.manifest) }.unwrap();
        let result = native.call(0, &input).unwrap();
        assert_eq!(
            result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}
