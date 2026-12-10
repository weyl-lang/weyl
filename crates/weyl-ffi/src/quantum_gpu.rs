use super::*;
use std::sync::OnceLock;
use weyl_canonical::Phase;
use weyl_num::device::{Compute, ReadbackBuffer};

fn kernels(g: Compute) -> Option<&'static [wgpu::ComputePipeline; 4]> {
    static K: OnceLock<Option<[wgpu::ComputePipeline; 4]>> = OnceLock::new();
    K.get_or_init(|| {
        g.pipelines(
            include_str!("quantum_gpu.wgsl"),
            ["apply", "measure", "finish", "taylor"],
        )
    })
    .as_ref()
}
fn grid(n: usize) -> [u32; 3] {
    let groups = n.div_ceil(128) as u32;
    let x = groups.min(32768);
    [x, groups.div_ceil(x), 1]
}
fn masks(word: impl Iterator<Item = (u32, PauliAxis)>, mut phase: u32) -> [u32; 4] {
    let (mut flip, mut z) = (0, 0);
    for (q, axis) in word {
        let bit = 1 << q;
        if axis != PauliAxis::Z {
            flip |= bit;
        }
        if axis != PauliAxis::X {
            z |= bit;
        }
        if axis == PauliAxis::Y {
            phase += 1;
        }
    }
    [flip, z, phase % 4, 0]
}
fn command(g: Gate) -> [u64; 4] {
    let (q, ctrl, kind, angle) = match g {
        Gate::H(q) => (q, 0, 0, 0.0),
        Gate::S(q) => (q, 0, 1, 0.0),
        Gate::Sdg(q) => (q, 0, 2, 0.0),
        Gate::X(q) => (q, 0, 3, 0.0),
        Gate::Y(q) => (q, 0, 4, 0.0),
        Gate::Z(q) => (q, 0, 5, 0.0),
        Gate::Cx(c, q) => (q, 1u64 << c, 3, 0.0),
        Gate::Rz(q, phi) => (q, 0, 6, phi / 2.0),
        Gate::Gphase(phi) => (0, 0, 7, phi),
    };
    let (s, c) = angle.sin_cos();
    [
        (ctrl << 32) | (1 << q),
        kind,
        if kind == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            c
        }
        .to_bits(),
        s.to_bits(),
    ]
}
pub(super) fn batch_size(qubits: u32) -> usize {
    if !(12..=MAX_STATEVECTOR_QUBITS).contains(&qubits) {
        return 1;
    }
    let Some(gpu) = Compute::hardware(true) else {
        return 1;
    };
    let limits = gpu.device.limits();
    // Bound the in-flight trajectories to the size of one full 24-qubit state.
    let bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(1 << 28);
    ((bytes / (16u64 << qubits)) as usize).clamp(1, 32)
}
pub(super) fn trajectories(
    n: u32,
    bits: u64,
    gates: &[Vec<Gate>],
    h: &PauliHamiltonian,
) -> Option<Vec<Vec<f64>>> {
    if !(12..=MAX_STATEVECTOR_QUBITS).contains(&n) || bits >= 1 << n {
        return None;
    }
    let gpu = Compute::hardware(true)?;
    let k = kernels(gpu)?;
    let dim = 1usize << n;
    let batch = gates.len() as u32;
    let state = gpu.storage(dim as u64 * 16 * u64::from(batch))?;
    let commands: Vec<Vec<_>> = gates
        .iter()
        .map(|g| g.iter().copied().map(command).collect())
        .collect();
    for i in 0..u64::from(batch) {
        gpu.queue.write_buffer(
            &state,
            (i * dim as u64 + bits) * 16,
            bytemuck::bytes_of(&1f64),
        );
    }
    let mut groups: Vec<_> = commands
        .iter()
        .map(|g| g.chunk_by(|a, b| a[0] as u32 == b[0] as u32))
        .collect();
    let mut e = gpu.encoder();
    let mut grid = grid(dim / 2);
    grid[2] = batch;
    loop {
        let mut offsets = vec![0u32];
        let mut packed = Vec::new();
        for iter in &mut groups {
            if let Some(group) = iter.next() {
                packed.extend_from_slice(group);
            }
            offsets.push(u32::try_from(packed.len()).ok()?);
        }
        if packed.is_empty() {
            break;
        }
        let buf = gpu.upload(&packed)?;
        let offsets = gpu.upload(&offsets)?;
        gpu.dispatch(
            &mut e,
            &k[0],
            &[(0, &state), (1, &buf), (9, &offsets)],
            grid,
        );
    }
    let words: Vec<_> = h
        .terms
        .iter()
        .map(|(_, w)| masks(w.iter().copied(), 0))
        .collect();
    let mut values = vec![Vec::with_capacity(words.len()); gates.len()];
    let mut read = ReadbackBuffer::new(None);
    for block in words.chunks(1024) {
        let count = block.len() as u32;
        let ops = gpu.upload(block)?;
        let part = gpu.storage(u64::from(count) * u64::from(batch) * 512)?;
        let out = gpu.storage(u64::from(count) * u64::from(batch) * 8)?;
        gpu.dispatch(
            &mut e,
            &k[1],
            &[(0, &state), (2, &ops), (3, &part)],
            [64, count, batch],
        );
        gpu.dispatch(&mut e, &k[2], &[(3, &part), (4, &out)], [count, 1, batch]);
        read.copy_and_read(gpu.device, gpu.queue, e, &out, out.size(), |b| {
            let data: &[f64] = bytemuck::try_cast_slice(b).ok()?;
            for (row, part) in values.iter_mut().zip(data.chunks_exact(count as usize)) {
                row.extend_from_slice(part);
            }
            Some(())
        })?;
        e = gpu.encoder();
    }
    Some(values)
}
pub(super) fn evolution(
    dim: usize,
    bits: u64,
    terms: &[weyl_tir::PauliTerm],
    steps: usize,
    dt: f64,
) -> Option<State> {
    if dim < 4096 || terms.is_empty() {
        return None;
    }
    let gpu = Compute::hardware(true)?;
    let k = kernels(gpu)?;
    let bytes = dim as u64 * 16;
    let sum = gpu.storage(bytes)?;
    let a = gpu.storage(bytes)?;
    let b = gpu.storage(bytes)?;
    gpu.queue
        .write_buffer(&sum, bits * 16, bytemuck::bytes_of(&1f64));
    let words: Vec<_> = terms
        .iter()
        .map(|t| {
            masks(
                t.word.entries(),
                match t.phase {
                    Phase::One => 0,
                    Phase::I => 1,
                    Phase::MinusOne => 2,
                    Phase::MinusI => 3,
                },
            )
        })
        .collect();
    let ops = gpu.upload(&words)?;
    let coeff = gpu.upload(&terms.iter().map(|t| t.coeff.to_f64()).collect::<Vec<_>>())?;
    let scales = (1..=40)
        .map(|i| gpu.upload(&[dt / f64::from(i)]))
        .collect::<Option<Vec<_>>>()?;
    for _ in 0..steps {
        let mut e = gpu.encoder();
        e.copy_buffer_to_buffer(&sum, 0, &a, 0, bytes);
        for (i, s) in scales.iter().enumerate() {
            let (src, dst) = if i % 2 == 0 { (&a, &b) } else { (&b, &a) };
            gpu.dispatch(
                &mut e,
                &k[3],
                &[
                    (0, &sum),
                    (2, &ops),
                    (5, src),
                    (6, dst),
                    (7, &coeff),
                    (8, s),
                ],
                grid(dim),
            );
        }
        gpu.queue.submit([e.finish()]);
    }
    ReadbackBuffer::new(None).copy_and_read(
        gpu.device,
        gpu.queue,
        gpu.encoder(),
        &sum,
        bytes,
        |raw| {
            let data: &[[f64; 2]] = bytemuck::try_cast_slice(raw).ok()?;
            let (re, im) = data.iter().map(|v| (v[0], v[1])).unzip();
            Some(State { re, im })
        },
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a native shader-f64 GPU"]
    fn gpu_numeric_quantum() {
        if weyl_num::device::Compute::hardware(true).is_none() {
            eprintln!("skipped: no hardware adapter with native shader-f64");
            return;
        }
        let gates = [
            Gate::H(0),
            Gate::S(0),
            Gate::Cx(0, 11),
            Gate::Rz(11, 0.33),
            Gate::Y(2),
            Gate::Gphase(0.7),
        ];
        let h = PauliHamiltonian {
            sites: 12,
            shift: (0., 0.),
            terms: vec![
                ((1., 0.), vec![(0, PauliAxis::X), (11, PauliAxis::Y)]),
                ((1., 0.), vec![(2, PauliAxis::Z)]),
            ],
        };
        let batch = trajectories(12, 0, &[gates.to_vec(), vec![Gate::X(2)]], &h)
            .expect("resident trajectories");
        let v = &batch[0];
        assert_eq!(batch[1], vec![0., -1.]);
        let mut state = State::basis(12, 0).unwrap();
        for gate in gates {
            state.apply(gate);
        }
        for (x, (_, w)) in v.iter().zip(&h.terms) {
            assert!((x - state.pauli_expectation(w)).abs() < 1e-13);
        }
        let term = weyl_tir::PauliTerm {
            coeff: weyl_num::Rational::one(),
            phase: Phase::One,
            word: weyl_canonical::PauliWord::single(4, PauliAxis::Y),
        };
        let s = evolution(4096, 0, &[term], 3, 0.125).unwrap();
        assert!(
            (s.re[0] - 0.375f64.cos()).abs() < 1e-14 && (s.re[16] - 0.375f64.sin()).abs() < 1e-14
        );
    }
}
