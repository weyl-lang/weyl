use super::*;
use std::sync::OnceLock;
use weyl_num::device::{Compute, ReadbackBuffer};

type Derivative = (usize, usize, usize, [f32; 8]);

pub(super) struct DescriptorBatch {
    pub values: Vec<Vec<f64>>,
    derivatives: Vec<Vec<Derivative>>,
}
impl DescriptorBatch {
    pub fn new(
        d: &Descriptor,
        c: &Configuration,
        species: usize,
        derivatives: bool,
        deadline: crate::Deadline,
    ) -> Option<Self> {
        if c.atoms() < 32 {
            return None;
        }
        let gpu = Compute::hardware(false)?;
        static K: OnceLock<Option<[wgpu::ComputePipeline; 1]>> = OnceLock::new();
        let kernels = K
            .get_or_init(|| gpu.pipelines(include_str!("descriptor.wgsl"), ["descriptor"]))
            .as_ref()?;
        let rc = (d.cutoff as f32).to_bits();
        let mut functions: Vec<_> = d
            .radial
            .iter()
            .map(|&(eta, mu)| [(eta as f32).to_bits(), (mu as f32).to_bits(), 0, 0, 0, rc])
            .collect();
        functions.extend(d.angular.iter().map(|f| {
            [
                (f.eta as f32).to_bits(),
                0,
                (f.zeta as f32).to_bits(),
                (f.lambda as f32).to_bits(),
                u32::from(f.wide),
                rc,
            ]
        }));
        if functions.is_empty() {
            return None;
        }
        let funcs = gpu.upload(&functions)?;
        let mut batch = Self {
            values: vec![vec![0.; d.width(species)]; c.atoms()],
            derivatives: vec![Vec::new(); c.atoms()],
        };
        let mut geo = Vec::new();
        let mut jobs = Vec::new();
        let mut records = Vec::new();
        let mut read = ReadbackBuffer::new(None);
        let mut flush = |geo: &mut Vec<[f32; 8]>,
                         jobs: &mut Vec<[u32; 2]>,
                         records: &mut Vec<(usize, usize, usize, usize)>|
         -> Option<()> {
            if jobs.is_empty() {
                return Some(());
            }
            let vectors = gpu.upload(geo)?;
            let work = gpu.upload(jobs)?;
            let output = gpu.storage(jobs.len() as u64 * 32)?;
            let grid = jobs.len().div_ceil(64) as u32;
            if grid > gpu.device.limits().max_compute_workgroups_per_dimension {
                return None;
            }
            let mut enc = gpu.encoder();
            gpu.dispatch(
                &mut enc,
                &kernels[0],
                &[(0, &vectors), (1, &funcs), (2, &work), (3, &output)],
                [grid, 1, 1],
            );
            read.copy_and_read(gpu.device, gpu.queue, enc, &output, output.size(), |raw| {
                let data: &[[f32; 8]] = bytemuck::try_cast_slice(raw).ok()?;
                for (&(i, j, k, component), &v) in records.iter().zip(data) {
                    if !v.iter().all(|x| x.is_finite()) {
                        return None;
                    }
                    batch.values[i][component] += f64::from(v[3]);
                    if derivatives {
                        batch.derivatives[i].push((j, k, component, v));
                    }
                }
                Some(())
            })?;
            geo.clear();
            jobs.clear();
            records.clear();
            Some(())
        };
        for i in 0..c.atoms() {
            deadline.check().ok()?;
            let near = d.neighbours(c, i);
            let relative = |j: usize| {
                std::array::from_fn::<_, 3, _>(|a| (c.positions[j][a] - c.positions[i][a]) as f32)
            };
            for (n, &j) in near.iter().enumerate() {
                let a = relative(j);
                if !d.radial.is_empty() {
                    let e = geo.len() as u32;
                    geo.push([a[0], a[1], a[2], 0., 0., 0., 0., 0.]);
                    for f in 0..d.radial.len() {
                        jobs.push([e, f as u32]);
                        records.push((i, j, i, c.species[j] * d.radial.len() + f));
                    }
                }
                if !d.angular.is_empty() {
                    for &k in &near[n + 1..] {
                        let b = relative(k);
                        let e = geo.len() as u32;
                        geo.push([a[0], a[1], a[2], 0., b[0], b[1], b[2], 0.]);
                        for f in 0..d.angular.len() {
                            jobs.push([e, (d.radial.len() + f) as u32]);
                            records.push((
                                i,
                                j,
                                k,
                                d.angular_component(species, f, c.species[j], c.species[k]),
                            ));
                        }
                        if jobs.len() >= 65536 {
                            flush(&mut geo, &mut jobs, &mut records)?;
                        }
                    }
                }
                if jobs.len() >= 65536 {
                    flush(&mut geo, &mut jobs, &mut records)?;
                }
            }
        }
        flush(&mut geo, &mut jobs, &mut records)?;
        Some(batch)
    }
    pub fn backward(&self, i: usize, weights: &[f64], forces: &mut [[f64; 3]]) {
        for &(j, k, component, v) in &self.derivatives[i] {
            let w = weights[component];
            for a in 0..3 {
                let left = w * f64::from(v[a]);
                let right = w * f64::from(v[a + 4]);
                forces[i][a] += left + right;
                forces[j][a] -= left;
                forces[k][a] -= right;
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a hardware compute adapter"]
    fn gpu_numeric_angular_forces() {
        if weyl_num::device::Compute::hardware(false).is_none() {
            eprintln!("skipped: no hardware compute adapter");
            return;
        }
        let c = Configuration::new(
            vec![0; 32],
            (0..32)
                .map(|i| {
                    [
                        (i % 4) as f64 * 0.9,
                        (i / 4 % 4) as f64 * 0.8,
                        (i / 16) as f64 * 1.1,
                    ]
                })
                .collect(),
        )
        .unwrap();
        let d = Descriptor {
            cutoff: 2.7,
            radial: vec![(0.5, 0.8)],
            angular: vec![
                Angular {
                    eta: 0.3,
                    zeta: 2.,
                    lambda: 1.,
                    wide: false,
                },
                Angular {
                    eta: 0.7,
                    zeta: 3.,
                    lambda: -1.,
                    wide: true,
                },
            ],
        };
        let batch = DescriptorBatch::new(&d, &c, 1, true, crate::Deadline(None)).unwrap();
        let expected = d.cpu_values(&c, 1, crate::Deadline(None)).unwrap();
        let mut a = vec![[0.; 3]; 32];
        let mut b = a.clone();
        for i in 0..32 {
            for (x, y) in batch.values[i].iter().zip(&expected[i]) {
                assert!((x - y).abs() < 3e-5);
            }
            batch.backward(i, &a_weights(i), &mut a);
            d.backward(&c, 1, i, &a_weights(i), &mut b, crate::Deadline(None))
                .unwrap();
        }
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((x - y).abs() < 4e-5);
        }
    }
    fn a_weights(i: usize) -> [f64; 3] {
        [0.4, (i as f64).sin(), -0.7]
    }
}
