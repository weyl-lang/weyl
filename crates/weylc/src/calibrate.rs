use anyhow::{Result, ensure};
use std::path::Path;
use std::time::Instant;
use weyl_tir::{
    TirKernel,
    tensor::{CalibrationReport, CalibrationSample, MachineProfile, MpoApply},
};

pub fn calibrate(backend: &str, directory: &Path) -> Result<CalibrationReport> {
    let profile = MachineProfile {
        target: format!("{}-{backend}", std::env::consts::ARCH),
        ..Default::default()
    };
    let mut samples = Vec::new();
    #[cfg(feature = "mlir")]
    let tools = if backend == "mlir" {
        Some(weyl_mlir::aot::Toolchain::discover()?)
    } else {
        None
    };
    for d in [4, 16, 48] {
        let mut program = MpoApply {
            left_bond: d,
            right_bond: d,
            physical: 2,
            mpo_left: 3,
            mpo_right: 3,
        }
        .program()
        .map_err(anyhow::Error::msg)?;
        for strided in [false, true] {
            if strided {
                for input in &mut program.inputs {
                    input.axes.reverse()
                }
            }
            let input: Vec<_> = (0..program.input_len().map_err(anyhow::Error::msg)?)
                .map(|i| (i % 17) as f64 / 32. - 0.25)
                .collect();
            let expected = program.evaluate(&input).map_err(anyhow::Error::msg)?;
            let kernel = TirKernel::Tensor(program.clone());
            let ranked = program
                .explain_schedule(&profile, 2)
                .map_err(anyhow::Error::msg)?;
            let mut runners: Vec<Box<dyn FnMut() -> Result<Vec<f64>> + '_>> = Vec::new();
            let mut features = Vec::new();
            #[cfg(feature = "mlir")]
            let scratch = tempfile::Builder::new()
                .prefix("calibration")
                .tempdir_in(directory)?;
            #[cfg(not(feature = "mlir"))]
            let _ = directory;
            for rank in 0..2 {
                let schedules: Vec<_> = ranked
                    .iter()
                    .map(|list| list[rank].schedule.clone())
                    .collect();
                features.push(
                    program
                        .features(&schedules, &profile)
                        .map_err(anyhow::Error::msg)?,
                );
                let data = &input;
                match backend {
                    #[cfg(feature = "jit")]
                    "clif" => {
                        let code =
                            weyl_jit_clif::compile_tensor_with_schedules(&kernel, &schedules)?;
                        runners.push(Box::new(move || Ok(code.apply(data)?)));
                    }
                    #[cfg(feature = "mlir")]
                    "mlir" => {
                        use weyl_mlir::artifact::{ArtifactKind, CompileOptions, compile};
                        let mut options = CompileOptions::default();
                        options.lowering.tensor_plan = Some(weyl_tir::tensor::TensorPlan {
                            step_schedules: Some(schedules),
                            ..Default::default()
                        });
                        let artifact = compile(
                            tools.as_ref().unwrap(),
                            &[("calibration", &kernel)],
                            &scratch.path().join(format!("kernel{rank}.so")),
                            ArtifactKind::Shared,
                            options,
                        )?;
                        let native = unsafe {
                            weyl_ffi::native::NativeKernels::load(
                                &artifact.binary,
                                &artifact.manifest,
                            )
                        }?;
                        let len = expected.len();
                        runners.push(Box::new(move || {
                            let mut out = vec![0.; len];
                            native.call_into(0, data, &mut out)?;
                            Ok(out)
                        }));
                    }
                    _ => anyhow::bail!("enable the selected calibration backend"),
                }
                let result = runners[rank]()?;
                ensure!(
                    result
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().map(|x| x.to_bits())),
                    "calibration kernel differs from TIR"
                );
            }
            let mut timings = [Vec::new(), Vec::new()];
            for i in [0, 1, 1, 0, 0, 1, 1, 0] {
                let start = Instant::now();
                for _ in 0..8 {
                    std::hint::black_box(runners[i]()?);
                }
                timings[i].push(start.elapsed().as_secs_f64() * 1e9 / 8.);
            }
            for (features, mut times) in features.into_iter().zip(timings) {
                times.sort_by(f64::total_cmp);
                samples.push(CalibrationSample {
                    features,
                    execution_ns: (times[1] + times[2]) / 2.,
                });
            }
        }
    }
    profile.calibrate(&samples).map_err(anyhow::Error::msg)
}
