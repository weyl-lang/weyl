use anyhow::{Result, ensure};
use weyl_tir::gpu::{
    Compute, GpuPlan, GpuProfile, GpuRequest, GpuSchedule, PrecisionPolicy, Reduction, SharedLayout,
};
use weyl_tir::tensor::TensorProgram;

pub fn tensor_core(
    p: &TensorProgram,
    precision: PrecisionPolicy,
    profile: &GpuProfile,
) -> Option<GpuSchedule> {
    if precision.input().is_none()
        || precision.compute() != Compute::FP32
        || profile.warp_size != 32
        || profile.max_threads < 128
        || profile.shared_bytes < 8192
    {
        return None;
    }
    let sm = profile
        .architecture
        .strip_prefix("sm_")?
        .parse::<u32>()
        .ok()?;
    if sm < 80 {
        return None;
    }
    let [step] = p.steps.as_slice() else {
        return None;
    };
    let [i, k] = p.inputs.get(step.left)?.axes.as_slice() else {
        return None;
    };
    let [l, j] = p.inputs.get(step.right)?.axes.as_slice() else {
        return None;
    };
    if k != l || step.output.axes != [*i, *j] {
        return None;
    }
    Some(GpuSchedule {
        block_m: 64,
        block_n: 64,
        block_k: 32,
        threads: 128,
        reduction: Reduction::TensorCore,
        shared_layout: SharedLayout::Swizzled,
        ..Default::default()
    })
}

pub fn resolve(
    source: &TensorProgram,
    req: &GpuRequest,
    profile: GpuProfile,
    peers: Vec<GpuProfile>,
) -> Result<GpuPlan> {
    let (program, _) = req
        .tensor_plan
        .resolve(source)
        .map_err(anyhow::Error::msg)?;
    let reference = (program.steps != source.steps).then(|| source.clone());
    let schedules = if req.schedules.is_empty() {
        vec![
            tensor_core(&program, req.precision, &profile).unwrap_or_default();
            program.steps.len()
        ]
    } else {
        req.schedules.clone()
    };
    let plan = GpuPlan {
        step_devices: req.step_devices.clone(),
        reference,
        peers,
        transfer_gb_s: req.transfer_gb_s,
        symmetry: req.symmetry.clone(),
        profile,
        program,
        precision: req.precision,
        schedules,
    };
    validate(&plan)?;
    Ok(plan)
}

fn single_consumer(p: &TensorProgram, i: usize) -> bool {
    let result = p.inputs.len() + i;
    let mut uses = p
        .steps
        .iter()
        .enumerate()
        .skip(i + 1)
        .flat_map(|(j, s)| [(j, s.left), (j, s.right)])
        .filter(|(_, id)| *id == result);
    uses.next() == Some((i + 1, result)) && uses.next().is_none()
}

pub fn validate(plan: &GpuPlan) -> Result<()> {
    if let Some(source) = &plan.reference {
        ensure!(
            plan.precision != PrecisionPolicy::Strict,
            "Strict requires the original contraction tree"
        );
        source
            .validate_equivalent(&plan.program)
            .map_err(anyhow::Error::msg)?;
    }
    ensure!(
        plan.schedules.len() == plan.program.steps.len(),
        "one GPU schedule required per contraction"
    );
    let mut devices = std::collections::BTreeSet::from([plan.profile.device]);
    for peer in &plan.peers {
        ensure!(devices.insert(peer.device), "duplicate execution device");
        ensure!(
            peer.target == plan.profile.target && peer.architecture == plan.profile.architecture,
            "shared device image requires the same target architecture"
        );
        ensure!(
            plan.transfer_gb_s.is_some_and(|v| v.is_finite() && v > 0.),
            "specify the measured inter-device transfer_gb_s"
        );
    }
    if !plan.step_devices.is_empty() {
        ensure!(
            plan.step_devices.len() == plan.schedules.len(),
            "step_devices must cover every contraction, use null for automatic placement"
        );
        for (i, &device) in plan.step_devices.iter().enumerate() {
            if let Some(device) = device {
                ensure!(
                    devices.contains(&device),
                    "contraction {i} targets an unavailable device"
                );
                if plan.schedules[i].fuse_next
                    && let Some(Some(next)) = plan.step_devices.get(i + 1)
                {
                    ensure!(
                        device == *next,
                        "fused contractions must run on the same device"
                    );
                }
            }
        }
    }
    plan.precision.validate().map_err(anyhow::Error::msg)?;
    for (i, s) in plan.schedules.iter().enumerate() {
        if s.reduction == Reduction::TensorCore {
            ensure!(
                Some(*s) == tensor_core(&plan.program, plan.precision, &plan.profile),
                "Tensor Core requires SM80+, canonical GEMM, Mixed FP32 accumulation and 64×64×32 swizzled tiles on 128 threads"
            );
            continue;
        }
        ensure!(
            s.shared_layout == SharedLayout::None,
            "serial reduction does not use shared tiles"
        );
        if s.fuse_next {
            ensure!(
                single_consumer(&plan.program, i) && !plan.schedules[i + 1].fuse_next,
                "fusion requires a single use in the immediate, unfused consumer"
            );
        }
        ensure!(
            s.block_m > 0
                && s.block_n > 0
                && s.block_k > 0
                && s.block_k <= 256
                && s.block_m.checked_mul(s.block_n) == Some(s.threads)
                && s.threads <= plan.profile.max_threads.min(1024),
            "block_m × block_n must equal threads within the device limit, with a reduction tile of 1..256"
        );
        ensure!(
            s.pipeline_stages == 1 && s.vector_width == 1,
            "scalar lowering supports one pipeline stage and one value per lane"
        );
    }
    Ok(())
}

pub fn candidates(program: &TensorProgram) -> impl Iterator<Item = Vec<GpuSchedule>> {
    let steps = program.steps.len();
    let fusion = (0..steps).find(|&i| single_consumer(program, i));
    let fused = fusion.map(|i| {
        let mut schedules = vec![GpuSchedule::default(); steps];
        schedules[i].fuse_next = true;
        schedules
    });
    std::iter::once(vec![GpuSchedule::default(); steps])
        .chain(fused)
        .chain(
            [
                (2, 64, 4),
                (8, 16, 16),
                (1, 128, 8),
                (4, 64, 16),
                (8, 32, 4),
            ]
            .into_iter()
            .map(move |(m, n, k)| {
                vec![
                    GpuSchedule {
                        block_m: m,
                        block_n: n,
                        block_k: k,
                        threads: m * n,
                        ..Default::default()
                    };
                    steps
                ]
            }),
        )
}

#[derive(Clone, Copy)]
pub struct DeviceTiming {
    first_ns: u128,
    samples_ns: [u128; 3],
}
impl DeviceTiming {
    pub fn measure<T>(setup_ns: u128, mut run: impl FnMut() -> T) -> (T, Self) {
        let mut sample = || {
            let start = std::time::Instant::now();
            let result = std::hint::black_box(run());
            (start.elapsed().as_nanos(), result)
        };
        let first_ns = setup_ns + sample().0;
        let mut runs: [_; 3] = std::array::from_fn(|_| sample());
        let samples_ns = runs.each_ref().map(|r| r.0);
        runs.sort_by_key(|r| r.0);
        let [_, (_, result), _] = runs;
        (
            result,
            Self {
                first_ns,
                samples_ns,
            },
        )
    }

    fn prepared_ns(self) -> u128 {
        let mut samples = self.samples_ns;
        samples.sort_unstable();
        samples[1]
    }
}

pub struct DeviceComparison {
    pub cpu: DeviceTiming,
    pub wgpu: DeviceTiming,
    pub tilelang: Option<(DeviceTiming, bool)>,
}
impl DeviceComparison {
    pub fn report(&self, record: &mut serde_json::Value) {
        use serde_json::json;
        let mut candidates = vec![("cpu", self.cpu), ("wgpu", self.wgpu)];
        record["cpu_ns"] = json!(self.cpu.prepared_ns());
        record["cpu_initial_ns"] = json!(self.cpu.first_ns);
        record["cpu_samples_ns"] = json!(self.cpu.samples_ns);
        record["wgpu_ns"] = json!(self.wgpu.prepared_ns());
        record["wgpu_initial_ns"] = json!(self.wgpu.first_ns);
        record["wgpu_samples_ns"] = json!(self.wgpu.samples_ns);
        if let Some((timing, eligible)) = self.tilelang {
            record["tilelang"]["initial_ns"] = json!(timing.first_ns);
            record["tilelang"]["end_to_end_ns"] = json!(timing.prepared_ns());
            record["tilelang"]["samples_ns"] = json!(timing.samples_ns);
            record["tilelang"]["eligible"] = json!(eligible);
            if eligible {
                candidates.push(("tilelang", timing));
            }
        }
        let &(first, cold) = candidates.iter().min_by_key(|(_, t)| t.first_ns).unwrap();
        let &(prepared, best) = candidates
            .iter()
            .min_by_key(|(_, t)| (t.prepared_ns(), t.first_ns))
            .unwrap();
        let extra_calls = candidates
            .iter()
            .filter_map(|(_, other)| {
                let saving = other.prepared_ns() - best.prepared_ns();
                (saving > 0).then(|| {
                    best.first_ns
                        .saturating_sub(other.first_ns)
                        .div_ceil(saving)
                })
            })
            .max()
            .unwrap_or(0);
        record["recommendation"] = json!({
            "first_call":{"backend":first,"time_ns":cold.first_ns,"speedup":self.cpu.first_ns as f64/cold.first_ns as f64},
            "prepared":{"backend":prepared,"time_ns":best.prepared_ns(),"speedup":self.cpu.prepared_ns() as f64/best.prepared_ns() as f64},
            "estimated_break_even_calls":1+extra_calls,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_accounts_for_startup_and_excludes_inaccurate_kernels() {
        let mut comparison = DeviceComparison {
            cpu: DeviceTiming {
                first_ns: 100,
                samples_ns: [100, 101, 99],
            },
            wgpu: DeviceTiming {
                first_ns: 180,
                samples_ns: [60, 500, 58],
            },
            tilelang: Some((
                DeviceTiming {
                    first_ns: 301,
                    samples_ns: [40, 41, 39],
                },
                true,
            )),
        };
        let mut record = serde_json::json!({});
        comparison.report(&mut record);
        assert_eq!(record["recommendation"]["first_call"]["backend"], "cpu");
        assert_eq!(record["recommendation"]["prepared"]["backend"], "tilelang");
        assert_eq!(record["recommendation"]["estimated_break_even_calls"], 8);
        comparison.tilelang.as_mut().unwrap().1 = false;
        comparison.report(&mut record);
        assert_eq!(record["recommendation"]["prepared"]["backend"], "wgpu");
        assert_eq!(record["recommendation"]["estimated_break_even_calls"], 3);
    }
}
