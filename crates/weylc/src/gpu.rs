use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};
use weyl_ffi::gpu::{GpuContext, GpuExecutable};
use weyl_tilelang::{artifact, compiler, lowering, schedule};
use weyl_tir::gpu::{GpuArtifact, GpuPlan, GpuRequest, GpuSchedule};
use weyl_tir::tensor::TensorProgram;

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Search {
    pub request: GpuRequest,
    pub seed: u64,
    pub repetitions: u32,
    pub max_plans: usize,
    pub wall_seconds: u64,
    pub memory_bytes: usize,
    pub candidates: Vec<Vec<GpuSchedule>>,
    pub feedback: Vec<Report>,
    pub policy: Vec<Decision>,
}
impl Default for Search {
    fn default() -> Self {
        Self {
            request: Default::default(),
            seed: 42,
            repetitions: 3,
            max_plans: 6,
            wall_seconds: 300,
            memory_bytes: 2 << 30,
            candidates: vec![],
            feedback: vec![],
            policy: vec![],
        }
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Timing {
    pub upload_ms: f64,
    pub execution_ms: f64,
    pub download_ms: f64,
    pub end_to_end_ms: f64,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Measurement {
    pub samples: Vec<Timing>,
    pub schedules: Vec<GpuSchedule>,
    pub compile_ms: f64,
    pub upload_ms: f64,
    pub execution_ms: f64,
    pub download_ms: f64,
    pub end_to_end_ms: f64,
    pub device_bytes: usize,
    pub workspace_bytes_by_device: std::collections::BTreeMap<i32, usize>,
    pub transfer_bytes: usize,
    pub launch_devices: Vec<i32>,
    pub observed_max_abs_error: f64,
    pub absolute_bound: Option<f64>,
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Report {
    pub selected: GpuPlan,
    pub reference_ms: f64,
    pub cpu_compile_ms: Option<f64>,
    pub cpu_ms: f64,
    pub cpu_samples_ms: Vec<f64>,
    pub measurements: Vec<Measurement>,
    pub rejected: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Decision {
    pub plan: GpuPlan,
    pub samples: usize,
    pub cpu_backend: String,
    pub cpu_ms: f64,
    pub execution_ms: f64,
    pub end_to_end_ms: f64,
    pub resident_backend: String,
    pub transfer_backend: String,
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len() % 2 == 0 {
        (samples[mid - 1] + samples[mid]) / 2.
    } else {
        samples[mid]
    }
}

fn same_device_program(
    plan: &GpuPlan,
    profile: &weyl_tir::gpu::GpuProfile,
    program: &TensorProgram,
) -> bool {
    &plan.profile == profile && plan.source() == program
}

pub fn evolve(reports: &[Report]) -> Vec<Decision> {
    let mut groups: Vec<(GpuPlan, bool, Vec<(f64, &Timing)>)> = Vec::new();
    for report in reports {
        let plan = &report.selected;
        for m in &report.measurements {
            if m.samples.is_empty() {
                continue;
            }
            let pairs = m.samples.iter().enumerate().map(|(i, timing)| {
                (
                    report
                        .cpu_samples_ms
                        .get(i)
                        .copied()
                        .unwrap_or(report.cpu_ms),
                    timing,
                )
            });
            if let Some((_, _, samples)) = groups.iter_mut().find(|(p, compiled, _)| {
                *compiled == report.cpu_compile_ms.is_some()
                    && same_device_program(p, &plan.profile, plan.source())
                    && p.program == plan.program
                    && p.peers == plan.peers
                    && p.transfer_gb_s == plan.transfer_gb_s
                    && p.step_devices == plan.step_devices
                    && p.symmetry == plan.symmetry
                    && p.precision == plan.precision
                    && p.schedules == m.schedules
            }) {
                samples.extend(pairs);
            } else {
                groups.push((
                    GpuPlan {
                        schedules: m.schedules.clone(),
                        ..plan.clone()
                    },
                    report.cpu_compile_ms.is_some(),
                    pairs.collect(),
                ));
            }
        }
    }
    let mut policy: Vec<_> = groups
        .into_iter()
        .map(|(plan, compiled, samples)| {
            let cpu_ms = median(samples.iter().map(|(cpu, _)| *cpu).collect());
            let execution_ms = median(samples.iter().map(|(_, m)| m.execution_ms).collect());
            let end_to_end_ms = median(samples.iter().map(|(_, m)| m.end_to_end_ms).collect());
            let backend = |time| {
                if time < cpu_ms {
                    "tilelang".to_owned()
                } else {
                    "cpu".to_owned()
                }
            };
            Decision {
                plan,
                samples: samples.len(),
                cpu_backend: if compiled { "cranelift" } else { "tir" }.into(),
                cpu_ms,
                execution_ms,
                end_to_end_ms,
                resident_backend: backend(execution_ms),
                transfer_backend: backend(end_to_end_ms),
            }
        })
        .collect();
    policy.sort_by(|a, b| a.execution_ms.total_cmp(&b.execution_ms));
    policy
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn measure(
    ctx: &GpuContext,
    a: &GpuArtifact,
    input: &[f64],
    expected: &[f64],
    repetitions: u32,
    deadline: Instant,
) -> Result<(Measurement, Vec<u8>)> {
    let start = Instant::now();
    let image = compiler::compile(a, deadline)?;
    let exe = unsafe { GpuExecutable::load(ctx, a.clone(), &image) }.map_err(anyhow::Error::msg)?;
    let compile_ms = elapsed(start);
    let mut ws = exe.workspace().map_err(anyhow::Error::msg)?;
    let mut samples = Vec::new();
    let mut observed_max_abs_error = 0.0_f64;
    for _ in 0..repetitions {
        let start = Instant::now();
        ensure!(start < deadline, "GPU search wall budget exhausted");
        ws.upload(input).map_err(anyhow::Error::msg)?;
        let upload_ms = elapsed(start);
        let execution_ms = ws.time_execution_ms().map_err(anyhow::Error::msg)?;
        let before_download = elapsed(start);
        let (result, error, transfer) =
            ws.download_against(expected).map_err(anyhow::Error::msg)?;
        if ws.error_bound().is_none() {
            ensure!(
                crate::strict_agreement(&result, expected),
                "Strict FP64: GPU result differs bitwise from TensorProgram::evaluate"
            );
        }
        observed_max_abs_error = observed_max_abs_error.max(error);
        let download_ms = transfer.as_secs_f64() * 1e3;
        samples.push(Timing {
            upload_ms,
            execution_ms,
            download_ms,
            end_to_end_ms: before_download + download_ms,
        });
    }
    Ok((
        Measurement::summarize(
            a,
            samples,
            compile_ms,
            observed_max_abs_error,
            ws.error_bound(),
        ),
        image,
    ))
}

impl Measurement {
    fn summarize(
        a: &GpuArtifact,
        samples: Vec<Timing>,
        compile_ms: f64,
        observed_max_abs_error: f64,
        absolute_bound: Option<f64>,
    ) -> Self {
        Self {
            schedules: a.plan.schedules.clone(),
            compile_ms,
            upload_ms: median(samples.iter().map(|t| t.upload_ms).collect()),
            execution_ms: median(samples.iter().map(|t| t.execution_ms).collect()),
            download_ms: median(samples.iter().map(|t| t.download_ms).collect()),
            end_to_end_ms: median(samples.iter().map(|t| t.end_to_end_ms).collect()),
            samples,
            workspace_bytes_by_device: a
                .layout
                .arenas
                .iter()
                .map(|arena| (arena.device, arena.elements * 8))
                .collect(),
            device_bytes: a.layout.elements * 8,
            launch_devices: a
                .launches
                .iter()
                .map(|launch| a.layout.arenas[launch.worker].device)
                .collect(),
            transfer_bytes: a
                .launches
                .iter()
                .flat_map(|l| &l.transfers)
                .map(|t| t.elements * 8)
                .sum(),
            observed_max_abs_error,
            absolute_bound,
        }
    }
}

pub fn compile(
    target: Option<weyl_tir::gpu::GpuTarget>,
    source: Option<&TensorProgram>,
    output: &Path,
    search: Option<Search>,
    saved: Option<GpuArtifact>,
) -> Result<Report> {
    execute(target, source, Some(output), search, saved, None)
}

pub(crate) fn run_selected(
    artifact: GpuArtifact,
    deadline: Instant,
    memory: usize,
) -> Result<Report> {
    execute(
        None,
        None,
        None,
        None,
        Some(artifact),
        Some((deadline, memory)),
    )
}

fn execute(
    target: Option<weyl_tir::gpu::GpuTarget>,
    source: Option<&TensorProgram>,
    output: Option<&Path>,
    search: Option<Search>,
    saved: Option<GpuArtifact>,
    limits: Option<(Instant, usize)>,
) -> Result<Report> {
    let artifact = saved;
    let saved = artifact.as_ref().map(|a| &a.plan);
    let tune = search.is_some();
    let mut config = search.unwrap_or_default();
    ensure!(
        config.repetitions > 0 && config.max_plans > 0 && config.wall_seconds > 0,
        "positive GPU search budgets required"
    );
    let deadline = Instant::now()
        .checked_add(std::time::Duration::from_secs(config.wall_seconds))
        .context("invalid GPU search time budget")?;
    let deadline = if let Some((end, memory)) = limits {
        config.memory_bytes = memory;
        end.min(deadline)
    } else {
        deadline
    };
    let device = saved
        .as_ref()
        .map_or(config.request.device, |p| p.profile.device);
    let program = source
        .or_else(|| saved.as_ref().map(|s| s.source()))
        .context("missing tensor program")?;
    if let Some(plan) = saved {
        ensure!(
            !tune && plan.source() == program,
            "GPU replay needs the original tensor program"
        );
    }
    program.shapes().map_err(anyhow::Error::msg)?;
    let input_len = program.input_len().map_err(anyhow::Error::msg)?;
    let cpu_elements = input_len
        .saturating_mul(2)
        .saturating_add(program.scratch_len().map_err(anyhow::Error::msg)?)
        .saturating_add(program.output_len().map_err(anyhow::Error::msg)?);
    ensure!(
        cpu_elements <= config.memory_bytes / 8,
        "CPU reference exceeds memory budget"
    );
    let mut input: Vec<_> = crate::seeded(config.seed, input_len)
        .into_iter()
        .map(|v| v / 1.3)
        .collect();
    if let Some(symmetry) = saved.map_or(config.request.symmetry.as_ref(), |p| p.symmetry.as_ref())
    {
        symmetry
            .project_inputs(program, &mut input)
            .map_err(anyhow::Error::msg)?;
    }
    let precision = saved.map_or(config.request.precision, |p| p.precision);
    if precision.limit().is_some() {
        let mut data = input.as_slice();
        let mut maxima = Vec::new();
        for t in &program.inputs {
            let (values, remaining) =
                data.split_at(program.elements(&t.axes).map_err(anyhow::Error::msg)?);
            maxima.push(values.iter().map(|v| v.abs()).fold(0., f64::max));
            data = remaining;
        }
        precision
            .error_bound(program, &maxima)
            .map_err(anyhow::Error::msg)?;
    }
    let target =
        target.unwrap_or_else(|| saved.map_or(config.request.target, |p| p.profile.target));
    let ctx = GpuContext::open(target, device).map_err(anyhow::Error::msg)?;
    let peers =
        GpuContext::peer_profiles(target, &config.request.peers).map_err(anyhow::Error::msg)?;
    let plans = if let Some(plan) = &saved {
        ensure!(
            plan.profile.architecture == ctx.profile().architecture,
            "saved plan targets a different GPU architecture"
        );
        vec![plan.schedules.clone()]
    } else if !config.candidates.is_empty() {
        std::mem::take(&mut config.candidates)
    } else if !config.request.schedules.is_empty() || !tune {
        vec![config.request.schedules.clone()]
    } else {
        let mut history = config.policy;
        history.extend(evolve(&config.feedback));
        history.retain(|d| {
            d.plan.peers == peers
                && d.plan.transfer_gb_s == config.request.transfer_gb_s
                && d.plan.step_devices == config.request.step_devices
                && d.plan.symmetry == config.request.symmetry
                && d.plan.precision == config.request.precision
                && same_device_program(&d.plan, ctx.profile(), program)
                && d.plan.program.steps
                    == config
                        .request
                        .tensor_plan
                        .tensor_steps
                        .as_ref()
                        .unwrap_or(&program.steps)
                        .as_slice()
        });
        history.sort_by(|a, b| a.execution_ms.total_cmp(&b.execution_ms));
        let mut ordered = Vec::new();
        for schedules in history
            .into_iter()
            .map(|d| d.plan.schedules.clone())
            .chain(
                schedule::tensor_core(program, config.request.precision, ctx.profile())
                    .map(|s| vec![s]),
            )
            .chain(schedule::candidates(program))
        {
            if !ordered.contains(&schedules) {
                ordered.push(schedules);
            }
            if ordered.len() == config.max_plans {
                break;
            }
        }
        ordered
    };
    let cpu = Instant::now();
    let expected = program.evaluate(&input).map_err(anyhow::Error::msg)?;
    let reference_ms = elapsed(cpu);
    #[cfg(feature = "jit")]
    let (cpu_samples_ms, cpu_compile_ms) = {
        let start = Instant::now();
        let kernel = weyl_jit_clif::compile_tensor(&weyl_tir::TirKernel::Tensor(program.clone()))?;
        let compile_ms = elapsed(start);
        let mut scratch = vec![0.; kernel.scratch_len()];
        let mut result = vec![0.; kernel.output_len()];
        kernel.apply_into(&input, &mut result, &mut scratch)?;
        ensure!(
            crate::strict_agreement(&result, &expected),
            "CPU tensor kernel differs from TIR"
        );
        let mut samples = Vec::new();
        for _ in 0..config.repetitions {
            ensure!(
                Instant::now() < deadline,
                "CPU measurement exceeded the GPU search budget"
            );
            let start = Instant::now();
            kernel.apply_into(&input, &mut result, &mut scratch)?;
            samples.push(elapsed(start));
        }
        (samples, Some(compile_ms))
    };
    #[cfg(not(feature = "jit"))]
    let (cpu_samples_ms, cpu_compile_ms) = (vec![reference_ms], None);
    let cpu_ms = median(cpu_samples_ms.clone());
    let mut measurements = vec![];
    let mut rejected = vec![];
    let mut best = None;
    for schedules in plans.into_iter().take(config.max_plans) {
        if Instant::now() >= deadline {
            rejected.push("GPU search wall budget exhausted".into());
            break;
        }
        config.request.schedules = schedules;
        let attempt = (|| -> Result<_> {
            let a = if let Some(saved) = &artifact {
                lowering::replay(saved)?
            } else {
                lowering::lower(schedule::resolve(
                    program,
                    &config.request,
                    ctx.profile().clone(),
                    peers.clone(),
                )?)?
            };
            ensure!(
                a.layout.elements <= config.memory_bytes / 8,
                "GPU workspace exceeds memory budget"
            );
            let (m, image) = measure(&ctx, &a, &input, &expected, config.repetitions, deadline)?;
            Ok((a, m, image))
        })();
        match attempt {
            Ok((a, m, image)) => {
                if best.as_ref().is_none_or(|(ms, _, _)| m.execution_ms < *ms) {
                    best = Some((m.execution_ms, a, image));
                }
                measurements.push(m);
            }
            Err(e) => rejected.push(format!("{e:#}")),
        }
    }
    let Some((_, a, image)) = best else {
        anyhow::bail!("no valid GPU plan: {}", rejected.join("\n"))
    };
    if let Some(output) = output {
        artifact::publish(output, &a, &image)?;
    }
    Ok(Report {
        selected: a.plan,
        reference_ms,
        cpu_compile_ms,
        cpu_samples_ms,
        cpu_ms,
        measurements,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_tir::{gpu::GpuProfile, tensor::PepsPlaquette};

    #[test]
    fn dispatch_pools_individual_timings_per_device_and_accounts_for_transfers() -> Result<()> {
        let program = PepsPlaquette {
            horizontal: 16,
            vertical: 32,
            physical: 2,
        }
        .program()
        .map_err(anyhow::Error::msg)?;
        let report = |multiprocessors, times: &[f64]| -> Result<Report> {
            let profile = GpuProfile {
                target: Default::default(),
                device: 0,
                memory_bytes: 1 << 30,
                architecture: "sm_80".into(),
                warp_size: 32,
                max_threads: 1024,
                shared_bytes: 49152,
                registers: 65536,
                multiprocessors,
                bandwidth_gb_s: 100.,
            };
            let artifact = lowering::lower(schedule::resolve(
                &program,
                &GpuRequest::default(),
                profile,
                vec![],
            )?)?;
            let samples = times
                .iter()
                .map(|&execution_ms| Timing {
                    upload_ms: 2.,
                    execution_ms,
                    download_ms: 1.,
                    end_to_end_ms: execution_ms + 3.,
                })
                .collect();
            let measurement = Measurement::summarize(&artifact, samples, 10., 0., None);
            Ok(Report {
                selected: artifact.plan,
                reference_ms: 40.,
                cpu_compile_ms: Some(2.),
                cpu_ms: 5.,
                cpu_samples_ms: vec![5.; times.len()],
                measurements: vec![measurement],
                rejected: vec![],
            })
        };
        let reports = [
            report(64, &[3., 4., 4.])?,
            report(64, &[12.])?,
            report(32, &[9.])?,
        ];
        let bytes = serde_json::to_vec(&reports)?;
        let policy = evolve(&serde_json::from_slice::<Vec<Report>>(&bytes)?);
        assert_eq!(policy.len(), 2);
        let first = &policy[0];
        assert_eq!(
            (first.samples, first.execution_ms, first.end_to_end_ms),
            (4, 4., 7.)
        );
        assert_eq!(first.resident_backend, "tilelang");
        assert_eq!(first.transfer_backend, "cpu");
        Ok(())
    }
}
