//! Resident momentum-block Krylov vectors, split into pages sized to the storage binding limit.
use super::*;
use weyl_num::device::{Compute, ReadbackBuffer};
use wgpu::{Buffer, ComputePipeline};

fn pair<R: Real>(x: R) -> [f64; 2] {
    let dd = x.to_dd();
    [dd.hi, dd.lo]
}
fn real<R: Real>(x: [f64; 2]) -> R {
    R::from_f64(x[0]) + R::from_f64(x[1])
}

pub(super) struct Matrix {
    layout: Buffer,
    weights: Buffer,
}
impl Matrix {
    fn new<R: Real>(h: &BlockHamiltonian<'_, R>, gpu: Compute) -> Option<Self> {
        let mut layout = vec![h.flip_groups.len() as u32];
        let mut weights: Vec<_> = h
            .diag
            .iter()
            .chain(&h.rel_root_lut)
            .chain(&h.rel_inv_root_lut)
            .copied()
            .map(pair)
            .collect();
        for (c, flips) in &h.flip_groups {
            weights.push(pair(*c));
            layout.push(u32::try_from(flips.len()).ok()?);
            for &f in flips {
                layout.push(u32::try_from(f).ok()?);
            }
        }
        Some(Self {
            layout: gpu.upload(&layout)?,
            weights: gpu.upload(&weights)?,
        })
    }
}
pub(super) struct Krylov {
    gpu: Compute,
    kernels: &'static [ComputePipeline; 7],
    index: Buffer,
    orbits: Buffer,
    layout: Buffer,
    weights: Buffer,
    v: Buffer,
    w: Buffer,
    partial: Buffer,
    coeff: Buffer,
    maxima: Buffer,
    scalars: Buffer,
    pages: Vec<Buffer>,
    args: Vec<Buffer>,
    columns: usize,
    rows: usize,
    read: ReadbackBuffer,
}
impl Krylov {
    pub(super) fn new<R: Real>(h: &BlockHamiltonian<'_, R>, v: &[R], limit: usize) -> Option<Self> {
        if v.len() < 4096 || TypeId::of::<R>() != TypeId::of::<Dd>() {
            return None;
        }
        let gpu = Compute::hardware(true)?;
        let rows = v.len();
        if !gpu.device.features().contains(wgpu::Features::SHADER_INT64) {
            return None;
        }
        let limits = gpu.device.limits();
        if rows.div_ceil(64) > limits.max_compute_workgroups_per_dimension as usize {
            return None;
        }
        let bytes = rows as u64 * 16;
        let columns = (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / bytes)
            .min(16) as usize;
        if columns == 0 {
            return None;
        }
        static K: OnceLock<Option<[ComputePipeline; 7]>> = OnceLock::new();
        let kernels = K
            .get_or_init(|| {
                gpu.pipelines(
                    include_str!("lanczos.wgsl"),
                    [
                        "matvec",
                        "dots",
                        "dots_finish",
                        "subtract",
                        "norm_parts",
                        "norm_finish",
                        "normalize_vec",
                    ],
                )
            })
            .as_ref()?;
        let (index, orbits) = h
            .basis
            .gpu_basis
            .get_or_init(|| {
                let mut orbits = h.basis.reps.clone();
                orbits.extend(h.basis.lengths.iter().map(|&l| u32::from(l)));
                Some((gpu.upload(&h.basis.index)?, gpu.upload(&orbits)?))
            })
            .as_ref()?
            .clone();
        let matrix = h
            .device_matrix
            .get_or_init(|| Matrix::new(h, gpu))
            .as_ref()?;
        let args = (0..=columns)
            .map(|i| gpu.upload(&[i as u32]))
            .collect::<Option<_>>()?;
        Some(Self {
            gpu,
            kernels,
            index,
            orbits,
            layout: matrix.layout.clone(),
            weights: matrix.weights.clone(),
            v: gpu.upload(&v.iter().copied().map(pair).collect::<Vec<_>>())?,
            w: gpu.storage(bytes)?,
            partial: gpu.storage(columns as u64 * 64 * 16)?,
            coeff: gpu.storage(columns.max(2) as u64 * 16)?,
            maxima: gpu.storage(64 * 8)?,
            scalars: gpu.storage(32)?,
            pages: Vec::with_capacity(limit.div_ceil(columns)),
            args,
            columns,
            rows,
            read: ReadbackBuffer::new(None),
        })
    }
    fn matvec(&self, e: &mut wgpu::CommandEncoder) {
        self.gpu.dispatch(
            e,
            &self.kernels[0],
            &[
                (10, &self.args[0]),
                (0, &self.index),
                (11, &self.orbits),
                (1, &self.layout),
                (2, &self.weights),
                (3, &self.v),
                (4, &self.w),
            ],
            [self.rows.div_ceil(64) as u32, 1, 1],
        );
    }
    pub(super) fn apply<R: Real>(&mut self, v: &[R]) -> Option<Vec<R>> {
        let data: Vec<_> = v.iter().copied().map(pair).collect();
        self.gpu
            .queue
            .write_buffer(&self.v, 0, bytemuck::cast_slice(&data));
        let mut e = self.gpu.encoder();
        self.matvec(&mut e);
        self.read.copy_and_read(
            self.gpu.device,
            self.gpu.queue,
            e,
            &self.w,
            self.rows as u64 * 16,
            |bytes| {
                let pairs: &[[f64; 2]] = bytemuck::try_cast_slice(bytes).ok()?;
                Some(pairs.iter().copied().map(real).collect())
            },
        )
    }
    pub(super) fn step<R: Real>(&mut self, m: usize, limit: usize) -> Option<(R, R)> {
        let col = (m - 1) % self.columns;
        let bytes = self.rows as u64 * 16;
        if col == 0 {
            self.pages.push(
                self.gpu
                    .storage(bytes * self.columns.min(limit - m + 1) as u64)?,
            );
        }
        let mut e = self.gpu.encoder();
        let grid = [self.rows.div_ceil(64) as u32, 1, 1];
        if m > 1 {
            self.gpu.dispatch(
                &mut e,
                &self.kernels[6],
                &[
                    (10, &self.args[0]),
                    (3, &self.v),
                    (4, &self.w),
                    (7, &self.coeff),
                ],
                grid,
            );
        }
        let last = self.pages.last()?;
        e.copy_buffer_to_buffer(&self.v, 0, last, bytes * col as u64, bytes);
        self.matvec(&mut e);
        let dots = |e: &mut wgpu::CommandEncoder, page: &Buffer, offset: usize, count: usize| {
            self.gpu.dispatch(
                e,
                &self.kernels[1],
                &[
                    (10, &self.args[0]),
                    (4, &self.w),
                    (5, page),
                    (6, &self.partial),
                    (8, &self.args[offset]),
                ],
                [64, count as u32, 1],
            );
            self.gpu.dispatch(
                e,
                &self.kernels[2],
                &[(10, &self.args[0]), (6, &self.partial), (7, &self.coeff)],
                [count as u32, 1, 1],
            );
        };
        dots(&mut e, last, col, 1);
        e.copy_buffer_to_buffer(&self.coeff, 0, &self.scalars, 0, 16);
        for _ in 0..2 {
            for (i, page) in self.pages.iter().enumerate() {
                let count = (m - i * self.columns).min(self.columns);
                dots(&mut e, page, 0, count);
                self.gpu.dispatch(
                    &mut e,
                    &self.kernels[3],
                    &[
                        (10, &self.args[0]),
                        (4, &self.w),
                        (5, page),
                        (7, &self.coeff),
                        (8, &self.args[count]),
                    ],
                    grid,
                );
            }
        }
        self.gpu.dispatch(
            &mut e,
            &self.kernels[4],
            &[
                (10, &self.args[0]),
                (4, &self.w),
                (6, &self.partial),
                (9, &self.maxima),
            ],
            [64, 1, 1],
        );
        self.gpu.dispatch(
            &mut e,
            &self.kernels[5],
            &[
                (10, &self.args[0]),
                (6, &self.partial),
                (7, &self.coeff),
                (9, &self.maxima),
            ],
            [1, 1, 1],
        );
        e.copy_buffer_to_buffer(&self.coeff, 0, &self.scalars, 16, 16);
        self.read.copy_and_read(
            self.gpu.device,
            self.gpu.queue,
            e,
            &self.scalars,
            32,
            |raw| {
                let a: &[[f64; 2]] = bytemuck::try_cast_slice(raw).ok()?;
                Some((real(a[0]), real(a[1])))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tilelang_krylov(
        h: &BlockHamiltonian<'_, Dd>,
        initial: &[Dd],
        reference: &[(Dd, Dd)],
        timings: &mut weyl_tilelang::schedule::DeviceComparison,
    ) -> serde_json::Value {
        use std::time::{Duration, Instant};
        use weyl_ffi::gpu::{GpuContext, GpuExecutable};
        let ctx = GpuContext::open(Default::default(), 0).unwrap();
        let start = Instant::now();
        let mask = h
            .flip_groups
            .iter()
            .flat_map(|(_, ms)| ms)
            .fold(0usize, |a, b| a | b);
        let width = 1usize << mask.count_ones();
        let n = initial.len();
        let program:weyl_tir::tensor::TensorProgram=serde_json::from_value(serde_json::json!({
            "name":"lanczos_blocks",
            "axes":[{"name":"sector","dimension":n/width},{"name":"row","dimension":width},{"name":"column","dimension":width}],
            "inputs":[{"name":"h","axes":[0,1,2]},{"name":"v","axes":[0,2]}],
            "steps":[{"left":0,"right":1,"output":{"name":"hv","axes":[0,1]}}]
        })).unwrap();
        let schedule = weyl_tir::gpu::GpuSchedule {
            block_m: 16,
            block_n: 8,
            block_k: 8,
            ..Default::default()
        };
        let (artifact, image) = weyl_tilelang::compiler::compile_program(
            &program,
            ctx.profile(),
            schedule,
            start + Duration::from_secs(300),
        )
        .unwrap();
        let exe = unsafe { GpuExecutable::load(&ctx, artifact, &image) }.unwrap();
        let compile_ns = start.elapsed().as_nanos();
        let (results, timing) = weyl_tilelang::schedule::DeviceTiming::measure(compile_ns, || {
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by_key(|&i| h.basis.reps[i] as usize & !mask);
            let mut position = vec![0; n];
            for (j, &i) in order.iter().enumerate() {
                position[i] = j;
            }
            let mut data = vec![0.; n * (width + 1)];
            for (j, &i) in order.iter().enumerate() {
                data[j * width + j % width] = h.diag[i].to_f64();
                for (weight, masks) in &h.flip_groups {
                    for &flip in masks {
                        let col = h.basis.index[h.basis.reps[i] as usize ^ flip] as usize;
                        data[j * width + position[col] % width] += weight.to_f64();
                    }
                }
            }
            let mut ws = exe.workspace().unwrap();
            ws.upload(&data).unwrap();
            let mut v = initial.to_vec();
            let mut basis = Vec::new();
            let mut results = Vec::new();
            let rhs = &mut data[n * width..];
            for _ in reference {
                for (slot, &i) in rhs.iter_mut().zip(&order) {
                    *slot = v[i].to_f64();
                }
                ws.update_input(1, rhs).unwrap();
                ws.execute().unwrap();
                let out = ws.download().unwrap();
                let mut w: Vec<_> = position.iter().map(|&p| Dd::from_f64(out[p])).collect();
                let alpha = dot(&w, &v);
                basis.push(v);
                reorthogonalize(&mut w, &basis);
                let beta = dot(&w, &w).sqrt();
                results.push((alpha, beta));
                scale(&mut w, Dd::ONE / beta);
                v = w;
            }
            results
        });
        let mut error = 0f64;
        for ((a, b), &(x, y)) in results.into_iter().zip(reference) {
            for delta in [a - x, b - y] {
                let e = delta.abs().to_f64();
                assert!(e.is_finite());
                error = error.max(e);
            }
        }
        timings.tilelang = Some((timing, error < 1e-24));
        serde_json::json!({"compile_ns":compile_ns,"max_abs_error":error,"matvec":"fp64","orthogonalization":"host_dd","meets_dd_tolerance":error<1e-24})
    }

    #[test]
    #[ignore = "requires a native shader-f64 GPU"]
    fn gpu_numeric_krylov() {
        if weyl_num::device::Compute::hardware(true).is_none() {
            eprintln!("skipped: no hardware adapter with native shader-f64");
            return;
        }
        let n = 4096;
        let perm: Vec<_> = (0..n as u32).collect();
        let basis = MomentumBasis::new(&perm, 1, Momentum::Zero).unwrap();
        let h = BlockHamiltonian {
            device_matrix: Default::default(),
            standalone: Default::default(),
            basis: &basis,
            diag: (0..n)
                .map(|i| Dd::from_f64((i % 19) as f64 / 19.))
                .collect(),
            flip_groups: vec![(Dd::from_f64(-0.37), vec![1, 4, 16])],
            max_len: 1,
            rel_root_lut: [Dd::ONE; 256],
            rel_inv_root_lut: [Dd::ONE; 256],
        };
        let mut v: Vec<_> = (0..n)
            .map(|i| Dd::from_f64((i % 47) as f64 - 21.))
            .collect();
        normalize(&mut v).unwrap();
        let (result, wgpu_timing) = weyl_tilelang::schedule::DeviceTiming::measure(0, || {
            let mut state = Krylov::new(&h, &v, 20).expect("resident Krylov setup");
            let result: Vec<_> = (1..=20).map(|m| state.step::<Dd>(m, 20).unwrap()).collect();
            result
        });
        let (reference, cpu_timing) = weyl_tilelang::schedule::DeviceTiming::measure(0, || {
            let mut v = v.clone();
            let mut reference = Vec::new();
            let mut basis = Vec::new();
            for _ in 1..=20 {
                let mut w = h.apply_cpu(&v);
                let alpha = dot(&w, &v);
                basis.push(v);
                reorthogonalize(&mut w, &basis);
                let beta = dot(&w, &w).sqrt();
                reference.push((alpha, beta));
                scale(&mut w, Dd::ONE / beta);
                v = w;
            }
            reference
        });
        let mut max_abs_error = 0f64;
        for (m, ((a, b), (alpha, beta))) in result
            .into_iter()
            .zip(reference.iter().copied())
            .enumerate()
        {
            for delta in [a - alpha, b - beta] {
                let error = delta.abs().to_f64();
                assert!(error < 1e-24, "Lanczos step {} error {error}", m + 1);
                max_abs_error = max_abs_error.max(error);
            }
        }
        let mut timings = weyl_tilelang::schedule::DeviceComparison {
            cpu: cpu_timing,
            wgpu: wgpu_timing,
            tilelang: None,
        };
        let mut record = serde_json::json!({"workload":"lanczos","rows":n,"iterations":20,"max_abs_error":max_abs_error});
        if std::env::var_os("WEYL_TILELANG_PYTHON").is_some_and(|s| !s.is_empty()) {
            record["tilelang"] = tilelang_krylov(&h, &v, &reference, &mut timings);
        }
        timings.report(&mut record);
        eprintln!("weyl.hardware {}", record);
    }
}
