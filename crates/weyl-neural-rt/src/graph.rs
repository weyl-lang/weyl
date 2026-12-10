//! A fixed molecular batch is a layered graph of sparse tensor contractions.
//! Forward rows reduce products; transposed rows gather their derivatives.
use crate::model::{Activation, Network};
use std::sync::OnceLock;
use weyl_num::device::{Compute, ReadbackBuffer};
pub(crate) type Id = u32;
pub(crate) type Term = (Id, Id, f32);
pub(crate) struct Graph {
    values: Vec<f32>,
    levels: Vec<usize>,
    terms: Vec<[u32; 3]>,
    offsets: Vec<usize>,
    activation: Vec<u32>,
    params: usize,
    pub(crate) deadline: crate::Deadline,
}
impl Graph {
    pub(crate) fn new(params: &[f64]) -> Self {
        let mut g = Self {
            values: Vec::new(),
            levels: Vec::new(),
            terms: Vec::new(),
            offsets: vec![0],
            activation: Vec::new(),
            params: params.len(),
            deadline: crate::Deadline(None),
        };
        g.input(1.);
        for &p in params {
            g.input(p);
        }
        g
    }
    pub(crate) fn input(&mut self, x: f64) -> Id {
        let i = self.values.len() as Id;
        self.values.push(x as f32);
        self.levels.push(0);
        self.offsets.push(self.terms.len());
        self.activation.push(0);
        i
    }
    pub(crate) fn row(&mut self, terms: Vec<Term>, activation: u32) -> Id {
        let level = terms
            .iter()
            .map(|&(a, b, _)| self.levels[a as usize].max(self.levels[b as usize]))
            .max()
            .unwrap_or(0)
            + 1;
        let i = self.input(0.);
        self.terms
            .extend(terms.into_iter().map(|(a, b, w)| [a, b, w.to_bits()]));
        self.offsets[i as usize + 1] = self.terms.len();
        self.levels[i as usize] = level;
        self.activation[i as usize] = activation;
        i
    }
    pub(crate) fn mlp(&mut self, net: &Network, mut x: Vec<Id>, mut offset: Id) -> Id {
        for (l, w) in net.weights.iter().enumerate() {
            let width = x.len();
            let bias = offset + w.len() as u32 * width as u32;
            x = (0..w.len())
                .map(|j| {
                    let mut terms: Vec<_> = x
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| (v, offset + (j * width + k) as u32, 1.))
                        .collect();
                    terms.push((bias + j as u32, 0, 1.));
                    self.row(
                        terms,
                        if l + 1 == net.weights.len() {
                            0
                        } else {
                            act(net.activation)
                        },
                    )
                })
                .collect();
            offset = bias + w.len() as u32;
        }
        x[0]
    }
    pub(crate) fn loss(&mut self, energies: &[(Id, f64)]) -> Id {
        let mut terms = Vec::new();
        for &(e, target) in energies {
            let t = self.input(target);
            let r = self.row(vec![(e, 0, 1.), (t, 0, -1.)], 0);
            terms.push((r, r, 1. / energies.len() as f32));
        }
        self.row(terms, 0)
    }
    /// Queries pack output values and input adjoints; training returns final weights.
    pub(crate) fn run(
        &self,
        root: Id,
        epochs: usize,
        lr: f64,
        queries: &[(Id, bool)],
    ) -> Option<Vec<f64>> {
        self.deadline.check().ok()?;
        let gpu = Compute::hardware(false)?;
        if self.values.iter().any(|x| !x.is_finite()) {
            return None;
        }
        static K: OnceLock<Option<[wgpu::ComputePipeline; 3]>> = OnceLock::new();
        let k = K
            .get_or_init(|| {
                gpu.pipelines(include_str!("graph.wgsl"), ["forward", "backward", "adam"])
            })
            .as_ref()?;
        let mut counts = vec![0usize; self.values.len()];
        for &[a, b, _] in &self.terms {
            if a != 0 {
                counts[a as usize] += 1;
            }
            if b != 0 {
                counts[b as usize] += 1;
            }
        }
        let mut nodes = Vec::with_capacity(counts.len());
        let mut cursor = Vec::with_capacity(counts.len());
        let mut total = 0usize;
        let mut levels = vec![Vec::new(); self.levels.iter().max()? + 1];
        for (i, &degree) in counts.iter().enumerate() {
            let start = self.offsets[i];
            let len = self.offsets[i + 1] - start;
            nodes.push([
                u32::try_from(start).ok()?,
                u32::try_from(len).ok()?,
                u32::try_from(total).ok()?,
                u32::try_from(degree).ok()?,
                self.activation[i],
            ]);
            cursor.push(total);
            total += degree;
            if i != 0 {
                levels[self.levels[i]].push(i as u32);
            }
        }
        let mut back = vec![[0u32; 3]; total];
        for (i, range) in self.offsets.windows(2).enumerate() {
            for &[a, b, w] in &self.terms[range[0]..range[1]] {
                for (src, other) in [(a, b), (b, a)] {
                    if src != 0 {
                        let slot = &mut cursor[src as usize];
                        back[*slot] = [i as u32, other, w];
                        *slot += 1;
                    }
                }
            }
        }
        self.deadline.check().ok()?;
        let nodes = gpu.upload(&nodes)?;
        let f = gpu.upload(&self.terms)?;
        let b = gpu.upload(&back)?;
        let v = gpu.upload(&self.values)?;
        let d = gpu.upload(&vec![1f32; self.values.len()])?;
        let grad = gpu.storage(v.size())?;
        gpu.queue
            .write_buffer(&grad, u64::from(root) * 4, bytemuck::bytes_of(&1f32));
        let mut forward = Vec::new();
        let mut backward = Vec::new();
        let max = gpu.device.limits().max_compute_workgroups_per_dimension as usize * 64;
        for (depth, ids) in levels.iter().enumerate() {
            for block in ids.chunks(max) {
                if depth > 0 {
                    forward.push((gpu.upload(block)?, block.len().div_ceil(64) as u32));
                }
                let reverse: Vec<_> = block.iter().copied().filter(|&i| i != root).collect();
                if !reverse.is_empty() {
                    backward.push((gpu.upload(&reverse)?, reverse.len().div_ceil(64) as u32));
                }
            }
        }
        let moments = gpu.storage(self.params.max(1) as u64 * 8)?;
        let step = gpu.storage(12)?;
        let forward = forward
            .into_iter()
            .map(|(level, n)| {
                (
                    gpu.bind(
                        &k[0],
                        &[(0, &nodes), (1, &f), (3, &v), (4, &d), (6, &level)],
                    ),
                    n,
                )
            })
            .collect::<Vec<_>>();
        let backward = backward
            .into_iter()
            .rev()
            .map(|(level, n)| {
                (
                    gpu.bind(
                        &k[1],
                        &[
                            (0, &nodes),
                            (2, &b),
                            (3, &v),
                            (4, &d),
                            (5, &grad),
                            (6, &level),
                        ],
                    ),
                    n,
                )
            })
            .collect::<Vec<_>>();
        let optimizer = gpu.bind(&k[2], &[(3, &v), (5, &grad), (7, &moments), (8, &step)]);
        for epoch in 1..=epochs.max(1) {
            self.deadline.check().ok()?;
            let mut enc = gpu.encoder();
            for (group, n) in &forward {
                gpu.dispatch_bound(&mut enc, &k[0], group, [*n, 1, 1]);
            }
            for (group, n) in &backward {
                gpu.dispatch_bound(&mut enc, &k[1], group, [*n, 1, 1]);
            }
            if epochs > 0 {
                let settings = [
                    lr as f32,
                    (1. / (1. - 0.9f64.powf(epoch as f64))) as f32,
                    (1. / (1. - 0.999f64.powf(epoch as f64))) as f32,
                ];
                gpu.queue
                    .write_buffer(&step, 0, bytemuck::cast_slice(&settings));
                if self.params > max {
                    return None;
                }
                gpu.dispatch_bound(
                    &mut enc,
                    &k[2],
                    &optimizer,
                    [self.params.div_ceil(64) as u32, 1, 1],
                );
            }
            gpu.queue.submit([enc.finish()]);
        }
        let mut enc = gpu.encoder();
        let count = if epochs > 0 {
            self.params
        } else {
            queries.len()
        };
        let out = gpu.storage(count as u64 * 4)?;
        if epochs > 0 {
            enc.copy_buffer_to_buffer(&v, 4, &out, 0, count as u64 * 4);
        } else {
            for (j, &(i, is_grad)) in queries.iter().enumerate() {
                enc.copy_buffer_to_buffer(
                    if is_grad { &grad } else { &v },
                    u64::from(i) * 4,
                    &out,
                    j as u64 * 4,
                    4,
                );
            }
        }
        ReadbackBuffer::new(None).copy_and_read(
            gpu.device,
            gpu.queue,
            enc,
            &out,
            count as u64 * 4,
            |raw| {
                let values: &[f32] = bytemuck::try_cast_slice(raw).ok()?;
                values
                    .iter()
                    .all(|x| x.is_finite())
                    .then(|| values.iter().copied().map(f64::from).collect())
            },
        )
    }
}
pub(crate) fn act(a: Activation) -> u32 {
    match a {
        Activation::Tanh => 1,
        Activation::Silu => 2,
    }
}

pub(crate) fn dense_batch(
    net: &Network,
    inputs: &[&[f64]],
    deadline: crate::Deadline,
) -> Option<Vec<(f64, Vec<f64>)>> {
    if inputs.len() * net.weights.iter().flatten().map(Vec::len).sum::<usize>() < 16384
        || Compute::hardware(false).is_none()
    {
        return None;
    }
    let gpu = Compute::hardware(false)?;
    static K: OnceLock<Option<[wgpu::ComputePipeline; 3]>> = OnceLock::new();
    let k = K
        .get_or_init(|| {
            gpu.pipelines(
                include_str!("dense.wgsl"),
                ["forward", "backward", "collect_results"],
            )
        })
        .as_ref()?;
    deadline.check().ok()?;
    let width = inputs.first()?.len();
    if net.check(width).is_err() {
        return None;
    }
    let stride = width + net.weights.iter().map(Vec::len).sum::<usize>();
    let max = gpu.device.limits().max_compute_workgroups_per_dimension;
    let grid = |n: usize| {
        let groups = u32::try_from(n.div_ceil(64)).ok()?;
        (groups > 0 && groups <= max).then_some([groups, 1, 1])
    };
    let mut activations = vec![[0f32; 2]; inputs.len().checked_mul(stride)?];
    for (atom, &row) in inputs.iter().enumerate() {
        deadline.check().ok()?;
        if row.len() != width {
            return None;
        }
        for (i, &value) in row.iter().enumerate() {
            activations[atom * stride + i] = [value as f32, 1.];
        }
    }
    let state = gpu.upload(&activations)?;
    let adj = gpu.storage(activations.len() as u64 * 4)?;
    let weights = gpu.upload(
        &net.parameters()
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>(),
    )?;
    let mut layers = Vec::new();
    let (mut cols, mut at, mut src) = (width, 0, 0);
    let mut enc = gpu.encoder();
    for (i, w) in net.weights.iter().enumerate() {
        let rows = w.len();
        let bias = at + rows * cols;
        let dst = src + cols;
        let layout = gpu.upload(&[
            rows as u32,
            cols as u32,
            at as u32,
            bias as u32,
            src as u32,
            dst as u32,
            stride as u32,
            if i + 1 == net.weights.len() {
                0
            } else {
                act(net.activation)
            },
        ])?;
        gpu.dispatch(
            &mut enc,
            &k[0],
            &[(0, &weights), (1, &state), (3, &layout)],
            grid(rows * inputs.len())?,
        );
        layers.push((layout, cols));
        at = bias + rows;
        src = dst;
        cols = rows;
    }
    for (layout, cols) in layers.iter().rev() {
        gpu.dispatch(
            &mut enc,
            &k[1],
            &[(0, &weights), (1, &state), (2, &adj), (3, layout)],
            grid(cols * inputs.len())?,
        );
    }
    let n = inputs.len() * (width + 1);
    let out = gpu.storage(n as u64 * 4)?;
    gpu.dispatch(
        &mut enc,
        &k[2],
        &[(1, &state), (2, &adj), (3, &layers.first()?.0), (4, &out)],
        grid(n)?,
    );
    ReadbackBuffer::new(None).copy_and_read(gpu.device, gpu.queue, enc, &out, n as u64 * 4, |raw| {
        let y: &[f32] = bytemuck::try_cast_slice(raw).ok()?;
        y.iter().all(|x| x.is_finite()).then(|| {
            y.chunks_exact(width + 1)
                .map(|row| {
                    (
                        f64::from(row[0]),
                        row[1..].iter().copied().map(f64::from).collect(),
                    )
                })
                .collect()
        })
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a hardware compute adapter"]
    fn gpu_numeric_training() {
        if weyl_num::device::Compute::hardware(false).is_none() {
            eprintln!("skipped: no hardware compute adapter");
            return;
        }
        let mut g = Graph::new(&[0.5]);
        let x = g.input(2.);
        let y = g.row(vec![(1, x, 1.)], 0);
        let loss = g.loss(&[(y, 2.)]);
        let v = g
            .run(loss, 0, 0., &[(y, false), (1, true), (x, true)])
            .unwrap();
        assert_eq!(v, [1., -4., -1.]);
        let p = g.run(loss, 10, 0.02, &[]).unwrap();
        assert!(p[0] > 0.68 && p[0] < 0.70);
        let net = Network {
            activation: Activation::Silu,
            weights: vec![vec![vec![0.125; 32]; 16], vec![vec![0.25; 16]]],
            biases: vec![vec![0.01; 16], vec![0.5]],
        };
        let x = vec![0.02; 32];
        let inputs = vec![x.as_slice(); 64];
        let reference = net.gradients(&x, false);
        let batch = dense_batch(&net, &inputs, crate::Deadline(None)).unwrap();
        for (e, gradient) in batch {
            assert!((e - reference.0).abs() < 1e-5);
            assert!(
                gradient
                    .iter()
                    .zip(&reference.1)
                    .all(|(a, b)| (a - b).abs() < 1e-6)
            );
        }
    }
}
