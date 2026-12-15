//! Fitting a committee to reference energies: enough to build models for tests and
//! small studies, deterministic for a given seed.
//!
//! Every member starts from its own random weights and sees its own bootstrap sample
//! of the data, so that members agree where the data constrain them and drift apart
//! where they do not; that disagreement is what the gate reads. The loss is the mean
//! squared error of the total energy, minimized by Adam on the whole sample.

use weyl_num::DetRng;

use crate::equivariant::{
    EquivariantBasis, EquivariantCommittee, EquivariantNetwork, MessageLayer,
};
use crate::model::{Activation, Atomic, Committee, Descriptor, DescriptorCommittee, Network};
use crate::{Configuration, NeuralError};

#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub name: String,
    pub species: Vec<String>,
    pub descriptor: Descriptor,
    /// The widths of the hidden layers.
    pub hidden: Vec<usize>,
    pub activation: Activation,
    pub members: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

fn gaussian(rng: &mut DetRng) -> f64 {
    // Box–Muller.
    let (u, v) = (rng.next_f64().max(f64::MIN_POSITIVE), rng.next_f64());
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

fn random_network(
    inputs: usize,
    hidden: &[usize],
    activation: Activation,
    rng: &mut DetRng,
) -> Network {
    let mut widths = vec![inputs];
    widths.extend_from_slice(hidden);
    widths.push(1);
    let mut weights = Vec::new();
    let mut biases = Vec::new();
    for pair in widths.windows(2) {
        let scale = (1.0 / pair[0] as f64).sqrt();
        weights.push(
            (0..pair[1])
                .map(|_| (0..pair[0]).map(|_| gaussian(rng) * scale).collect())
                .collect(),
        );
        biases.push(vec![0.0; pair[1]]);
    }
    Network {
        activation,
        weights,
        biases,
    }
}

/// Fit a committee to `(configuration, energy)` pairs. Returns it with the root mean
/// squared error of every member on the whole data set.
pub fn fit(
    data: &[(Configuration, f64)],
    options: &TrainOptions,
) -> Result<(Committee, Vec<f64>), NeuralError> {
    if data.is_empty() || options.members == 0 {
        return Err(NeuralError::Shape(
            "training needs data and at least one member".to_string(),
        ));
    }
    if options.hidden.contains(&0) {
        return Err(NeuralError::Shape(
            "hidden layer widths must be positive".to_string(),
        ));
    }
    let species = options.species.len();
    for (configuration, target) in data {
        if !target.is_finite() {
            return Err(NeuralError::Shape(
                "training target energy is not finite".to_string(),
            ));
        }
        configuration.check_geometry()?;
        if let Some(s) = configuration.species.iter().find(|s| **s >= species) {
            return Err(NeuralError::Shape(format!(
                "species {s} is not one of the {species} declared"
            )));
        }
    }
    let width = options.descriptor.width(species);
    let descriptors: Vec<Vec<Vec<f64>>> = data
        .iter()
        .map(|(c, _)| options.descriptor.of(c, species))
        .collect();
    // The range of every component, per central species.
    let mut ranges = vec![vec![(f64::INFINITY, f64::NEG_INFINITY); width]; species];
    for ((configuration, _), per_atom) in data.iter().zip(&descriptors) {
        for (atom, descriptor) in per_atom.iter().enumerate() {
            for (range, x) in ranges[configuration.species[atom]]
                .iter_mut()
                .zip(descriptor)
            {
                *range = (range.0.min(*x), range.1.max(*x));
            }
        }
    }
    for range in ranges.iter_mut().flatten() {
        if range.0 > range.1 {
            *range = (0.0, 0.0);
        }
    }
    let mut committee = DescriptorCommittee {
        name: options.name.clone(),
        species: options.species.clone(),
        descriptor: options.descriptor.clone(),
        ranges,
        members: Vec::new(),
    };
    // Energies are fitted per atom around their mean, which the output bias absorbs.
    let atoms_total: usize = data.iter().map(|(c, _)| c.atoms()).sum();
    let mean_per_atom = if atoms_total == 0 {
        0.0
    } else {
        data.iter().map(|(_, e)| e).sum::<f64>() / atoms_total as f64
    };
    let root = DetRng::from_u64(options.seed);
    let mut errors = Vec::new();
    for m in 0..options.members {
        let mut rng = root.derive(&format!("member {m}"));
        let mut networks: Vec<Network> = (0..species)
            .map(|_| random_network(width, &options.hidden, options.activation, &mut rng))
            .collect();
        for network in &mut networks {
            *network
                .biases
                .last_mut()
                .expect("layers")
                .last_mut()
                .expect("one output") = mean_per_atom;
        }
        let sample: Vec<usize> = if options.members == 1 {
            (0..data.len()).collect()
        } else {
            (0..data.len())
                .map(|_| rng.gen_range(data.len() as u64) as usize)
                .collect()
        };
        let sizes: Vec<usize> = networks.iter().map(|n| n.parameters().len()).collect();
        let mut first = vec![vec![0.0; 0]; species];
        let mut second = first.clone();
        for (s, size) in sizes.iter().enumerate() {
            first[s] = vec![0.0; *size];
            second[s] = vec![0.0; *size];
        }
        let (beta1, beta2, epsilon) = (0.9, 0.999, 1e-8);
        let fitted = if options.epochs > 0
            && sample.len() * sizes.iter().sum::<usize>() * options.epochs >= 16384
            && weyl_num::device::Compute::hardware(false).is_some()
        {
            let params = networks
                .iter()
                .flat_map(Network::parameters)
                .collect::<Vec<_>>();
            let mut g = crate::graph::Graph::new(&params);
            let mut energies = Vec::new();
            let mut by_configuration = vec![None; data.len()];
            for &at in &sample {
                if let Some(e) = by_configuration[at] {
                    energies.push((e, data[at].1));
                    continue;
                }
                let mut terms = Vec::new();
                for (i, desc) in descriptors[at].iter().enumerate() {
                    let species = data[at].0.species[i];
                    let (x, _) = committee.scaled(species, desc);
                    let inputs = x.into_iter().map(|v| g.input(v)).collect();
                    terms.push((
                        g.mlp(
                            &networks[species],
                            inputs,
                            1 + sizes[..species].iter().sum::<usize>() as u32,
                        ),
                        0,
                        1.,
                    ));
                }
                let e = g.row(terms, 0);
                by_configuration[at] = Some(e);
                energies.push((e, data[at].1));
            }
            let loss = g.loss(&energies);
            g.run(loss, options.epochs, options.learning_rate, &[])
        } else {
            None
        };
        if let Some(values) = fitted {
            let mut offset = 0;
            for (net, n) in networks.iter_mut().zip(&sizes) {
                net.set_parameters(&values[offset..offset + n]);
                offset += n;
            }
        } else {
            for epoch in 1..=options.epochs {
                let mut gradient: Vec<Vec<f64>> =
                    sizes.iter().map(|size| vec![0.0; *size]).collect();
                for &at in &sample {
                    let (configuration, target) = &data[at];
                    let mut energy = 0.0;
                    let mut per_atom = Vec::with_capacity(configuration.atoms());
                    for (atom, descriptor) in descriptors[at].iter().enumerate() {
                        let s = configuration.species[atom];
                        let (input, _) = committee.scaled(s, descriptor);
                        let (value, _, params) = networks[s].gradients(&input, true);
                        energy += value;
                        per_atom.push((s, params));
                    }
                    let residual = 2.0 * (energy - target) / sample.len() as f64;
                    for (s, params) in per_atom {
                        for (g, p) in gradient[s].iter_mut().zip(&params) {
                            *g += residual * p;
                        }
                    }
                }
                for s in 0..species {
                    let mut values = networks[s].parameters();
                    for (i, g) in gradient[s].iter().enumerate() {
                        first[s][i] = beta1 * first[s][i] + (1.0 - beta1) * g;
                        second[s][i] = beta2 * second[s][i] + (1.0 - beta2) * g * g;
                        let m_hat = first[s][i] / (1.0 - beta1.powi(epoch as i32));
                        let v_hat = second[s][i] / (1.0 - beta2.powi(epoch as i32));
                        values[i] -= options.learning_rate * m_hat / (v_hat.sqrt() + epsilon);
                    }
                    networks[s].set_parameters(&values);
                }
            }
        }
        committee
            .members
            .push(networks.into_iter().map(Atomic::Dense).collect());
        let member = DescriptorCommittee {
            members: vec![committee.members[m].clone()],
            ..committee.clone()
        };
        let mut squared = 0.0;
        for (configuration, target) in data {
            let r = member.predict(configuration)?.energy - target;
            if !r.is_finite() {
                return Err(NeuralError::Shape(
                    "training produced a non-finite residual".to_string(),
                ));
            }
            squared += r * r;
        }
        errors.push((squared / data.len() as f64).sqrt());
    }
    committee.check()?;
    Ok((Committee::Descriptor(committee), errors))
}

/// Configuration for fitting a committee of $O(3)$-equivariant message-passing networks.
#[derive(Debug, Clone)]
pub struct EquivariantTrainOptions {
    pub name: String,
    pub species: Vec<String>,
    pub basis: EquivariantBasis,
    /// Channels per irrep in every message-passing layer.
    pub channels: usize,
    /// Number of message-passing layers (`>= 1`).
    pub layers: usize,
    /// Hidden layer widths of the per-species scalar readout MLP.
    pub readout_hidden: Vec<usize>,
    pub activation: Activation,
    pub members: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

fn random_equivariant_network(
    options: &EquivariantTrainOptions,
    species: usize,
    mean_per_atom: f64,
    rng: &mut DetRng,
) -> EquivariantNetwork {
    let EquivariantTrainOptions {
        basis,
        channels,
        layers: num_layers,
        readout_hidden,
        activation,
        ..
    } = options;
    let (channels, num_layers, activation) = (*channels, *num_layers, *activation);
    let emb_scale = (1.0 / channels as f64).sqrt();
    let species_embedding: Vec<Vec<f64>> = (0..species)
        .map(|_| (0..channels).map(|_| gaussian(rng) * emb_scale).collect())
        .collect();
    let n_rad = basis.radial.len();
    let mut layers = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        let plan = basis.layer_plan(idx);
        let rad_scale = (1.0 / (n_rad.max(1) as f64)).sqrt() * 0.5;
        let radial_weights = (0..plan.paths.len())
            .map(|_| {
                (0..channels)
                    .map(|_| (0..n_rad).map(|_| gaussian(rng) * rad_scale).collect())
                    .collect()
            })
            .collect();
        let mix_scale = (1.0 / channels as f64).sqrt() * 0.5;
        let mix_weights = (0..plan.out_irreps.len())
            .map(|_| {
                (0..channels)
                    .map(|_| (0..channels).map(|_| gaussian(rng) * mix_scale).collect())
                    .collect()
            })
            .collect();
        let self_weights = (0..species)
            .map(|_| {
                (0..plan.self_pairs.len())
                    .map(|_| {
                        (0..channels)
                            .map(|_| (0..channels).map(|_| gaussian(rng) * mix_scale).collect())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let scalar_bias = vec![vec![0.0; channels]; species];
        let gate_scale = (1.0 / channels as f64).sqrt() * 0.5;
        let gate_weights = (0..plan.gated_irreps.len())
            .map(|_| {
                (0..channels)
                    .map(|_| (0..channels).map(|_| gaussian(rng) * gate_scale).collect())
                    .collect()
            })
            .collect();
        let gate_bias = vec![vec![0.0; channels]; plan.gated_irreps.len()];
        layers.push(MessageLayer {
            radial_weights,
            mix_weights,
            self_weights,
            scalar_bias,
            gate_weights,
            gate_bias,
        });
    }
    let readout_in = basis.hidden_irreps().len() * channels;
    let mut readout: Vec<Network> = (0..species)
        .map(|_| random_network(readout_in, readout_hidden, activation, rng))
        .collect();
    for net in &mut readout {
        *net.biases
            .last_mut()
            .expect("layers")
            .last_mut()
            .expect("one output") = mean_per_atom;
    }
    EquivariantNetwork {
        activation,
        channels,
        species_embedding,
        layers,
        readout,
    }
}

/// Fit a committee of $O(3)$-equivariant message-passing potentials to `(configuration, energy)`
/// pairs. Deterministic for a given seed; returns the committee and every member's RMSE over
/// the whole data set.
pub fn fit_equivariant(
    data: &[(Configuration, f64)],
    options: &EquivariantTrainOptions,
) -> Result<(Committee, Vec<f64>), NeuralError> {
    if data.is_empty() || options.members == 0 {
        return Err(NeuralError::Shape(
            "training needs data and at least one member".to_string(),
        ));
    }
    if options.channels == 0 || options.layers == 0 || options.readout_hidden.contains(&0) {
        return Err(NeuralError::Shape(
            "channels, layers and readout widths must be positive".to_string(),
        ));
    }
    options.basis.check()?;
    let species = options.species.len();
    if species == 0 {
        return Err(NeuralError::Shape(
            "training needs at least one species".to_string(),
        ));
    }
    for (configuration, target) in data {
        if !target.is_finite() {
            return Err(NeuralError::Shape(
                "training target energy is not finite".to_string(),
            ));
        }
        configuration.check_geometry()?;
        if let Some(s) = configuration.species.iter().find(|s| **s >= species) {
            return Err(NeuralError::Shape(format!(
                "species {s} is not one of the {species} declared"
            )));
        }
    }

    // Parameter-independent O(3)-invariant domain ranges per central species.
    let width = options.basis.domain_width(species);
    let mut ranges = vec![vec![(f64::INFINITY, f64::NEG_INFINITY); width]; species];
    for (configuration, _) in data {
        let invs = options.basis.invariants(configuration, species);
        for (atom, inv) in invs.iter().enumerate() {
            for (range, x) in ranges[configuration.species[atom]].iter_mut().zip(inv) {
                *range = (range.0.min(*x), range.1.max(*x));
            }
        }
    }
    for range in ranges.iter_mut().flatten() {
        if range.0 > range.1 {
            *range = (0.0, 0.0);
        }
    }

    let atoms_total: usize = data.iter().map(|(c, _)| c.atoms()).sum();
    let mean_per_atom = if atoms_total == 0 {
        0.0
    } else {
        data.iter().map(|(_, e)| e).sum::<f64>() / atoms_total as f64
    };

    let root = DetRng::from_u64(options.seed);
    let mut members = Vec::with_capacity(options.members);
    let mut errors = Vec::with_capacity(options.members);
    let (beta1, beta2, epsilon) = (0.9, 0.999, 1e-8);

    let edges = data
        .iter()
        .map(|(c, _)| options.basis.edges(c, crate::Deadline(None)))
        .collect::<Result<Vec<_>, _>>()?;
    for m in 0..options.members {
        let mut rng = root.derive(&format!("equivariant member {m}"));
        let mut network = random_equivariant_network(options, species, mean_per_atom, &mut rng);
        let sample: Vec<usize> = if options.members == 1 {
            (0..data.len()).collect()
        } else {
            (0..data.len())
                .map(|_| rng.gen_range(data.len() as u64) as usize)
                .collect()
        };
        let n_params = network.parameter_count();
        let mut first = vec![0.0; n_params];
        let mut second = vec![0.0; n_params];

        let fitted = if options.epochs > 0
            && options.epochs * n_params * sample.len() >= 16384
            && weyl_num::device::Compute::hardware(false).is_some()
        {
            let mut g = crate::graph::Graph::new(&network.parameters());
            let mut energies = Vec::new();
            let mut by_configuration = vec![None; data.len()];
            for &at in &sample {
                if let Some(e) = by_configuration[at] {
                    energies.push((e, data[at].1));
                    continue;
                }
                let e =
                    network.energy_graph(&mut g, &options.basis, &data[at].0, &edges[at], &[])?;
                by_configuration[at] = Some(e);
                energies.push((e, data[at].1));
            }
            let loss = g.loss(&energies);
            g.run(loss, options.epochs, options.learning_rate, &[])
        } else {
            None
        };
        if let Some(weights) = fitted {
            network.set_parameters(&weights);
        } else {
            for epoch in 1..=options.epochs {
                let mut gradient = vec![0.0; n_params];
                for &at in &sample {
                    let (configuration, target) = &data[at];
                    let (energy, _, params) = network.evaluate_edges(
                        &options.basis,
                        configuration,
                        &edges[at],
                        true,
                        false,
                        crate::Deadline(None),
                    )?;
                    let residual = 2.0 * (energy - target) / sample.len() as f64;
                    for (g, p) in gradient.iter_mut().zip(&params) {
                        *g += residual * p;
                    }
                }
                let mut values = network.parameters();
                for i in 0..n_params {
                    let g = gradient[i];
                    first[i] = beta1 * first[i] + (1.0 - beta1) * g;
                    second[i] = beta2 * second[i] + (1.0 - beta2) * g * g;
                    let m_hat = first[i] / (1.0 - beta1.powi(epoch as i32));
                    let v_hat = second[i] / (1.0 - beta2.powi(epoch as i32));
                    values[i] -= options.learning_rate * m_hat / (v_hat.sqrt() + epsilon);
                }
                network.set_parameters(&values);
            }
        }
        let mut squared = 0.0;
        for (at, (configuration, target)) in data.iter().enumerate() {
            let (pred, _, _) = network.evaluate_edges(
                &options.basis,
                configuration,
                &edges[at],
                false,
                false,
                crate::Deadline(None),
            )?;
            let r = pred - target;
            if !r.is_finite() {
                return Err(NeuralError::Shape(
                    "training produced a non-finite residual".to_string(),
                ));
            }
            squared += r * r;
        }
        errors.push((squared / data.len() as f64).sqrt());
        members.push(network);
    }

    let committee = EquivariantCommittee {
        name: options.name.clone(),
        species: options.species.clone(),
        basis: options.basis.clone(),
        ranges,
        members,
    };
    committee.check()?;
    Ok((Committee::Equivariant(committee), errors))
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    #[test]
    #[ignore = "requires a hardware compute adapter"]
    fn gpu_numeric_equivariant_forces_and_weights() {
        if weyl_num::device::Compute::hardware(false).is_none() {
            eprintln!("skipped: no hardware compute adapter");
            return;
        }
        let basis = EquivariantBasis {
            cutoff: 4.,
            radial: vec![(1., 0.8), (0.8, 1.6)],
            l_max: 2,
            pseudotensors: true,
        };
        let opts = EquivariantTrainOptions {
            name: "MPNN".into(),
            species: vec!["A".into(), "B".into()],
            basis: basis.clone(),
            channels: 4,
            layers: 2,
            readout_hidden: vec![4],
            activation: Activation::Silu,
            members: 1,
            epochs: 1,
            learning_rate: 0.01,
            seed: 7,
        };
        let net = random_equivariant_network(&opts, 2, 0.3, &mut DetRng::from_u64(7));
        let c = Configuration::new(
            (0..8).map(|i| i % 2).collect(),
            (0..8)
                .map(|i| [(i & 1) as f64, (i / 2 % 2) as f64, (i / 4) as f64])
                .collect(),
        )
        .unwrap();
        let edges = basis.edges(&c, crate::Deadline(None)).unwrap();
        let (gpu, wgpu_timing) = weyl_tilelang::schedule::DeviceTiming::measure(0, || {
            let gpu = net
                .gpu_prediction(&basis, &c, &edges, true, crate::Deadline(None))
                .unwrap();
            gpu
        });
        let (cpu, cpu_timing) = weyl_tilelang::schedule::DeviceTiming::measure(0, || {
            let cpu = net
                .evaluate_edges(&basis, &c, &edges, true, true, crate::Deadline(None))
                .unwrap();
            cpu
        });
        let mut max_abs_error = 0f64;
        for (a, b) in std::iter::once(&gpu.0)
            .chain(gpu.1.iter().flatten())
            .chain(&gpu.2)
            .zip(
                std::iter::once(&cpu.0)
                    .chain(cpu.1.iter().flatten())
                    .chain(&cpu.2),
            )
        {
            assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "GPU {a}, CPU {b}");
            max_abs_error = max_abs_error.max((a - b).abs());
        }
        let mut timings = weyl_tilelang::schedule::DeviceComparison {
            cpu: cpu_timing,
            wgpu: wgpu_timing,
            tilelang: None,
        };
        let mut record = serde_json::json!({"workload":"equivariant_forces_weights","atoms":c.atoms(),"max_abs_error":max_abs_error});
        if std::env::var_os("WEYL_TILELANG_PYTHON").is_some_and(|s| !s.is_empty()) {
            use std::time::{Duration, Instant};
            use weyl_ffi::gpu::{GpuContext, GpuExecutable};
            let ctx = GpuContext::open(Default::default(), 0).unwrap();
            let start = Instant::now();
            let mut columns = 0;
            let mut offsets = Vec::new();
            for layer in &net.layers {
                offsets.push(columns);
                columns += layer.radial_weights.len() * net.channels;
            }
            let program:weyl_tir::tensor::TensorProgram=serde_json::from_value(serde_json::json!({
                "name":"equivariant_radial",
                "axes":[{"name":"edge_derivative","dimension":2*edges.len()},{"name":"path_channel","dimension":columns},{"name":"basis","dimension":basis.radial.len()}],
                "inputs":[{"name":"radials","axes":[0,2]},{"name":"weights","axes":[1,2]}],
                "steps":[{"left":0,"right":1,"output":{"name":"projected","axes":[0,1]}}]
            })).unwrap();
            let (artifact, image) = weyl_tilelang::compiler::compile_program(
                &program,
                ctx.profile(),
                Default::default(),
                start + Duration::from_secs(300),
            )
            .unwrap();
            let exe = unsafe { GpuExecutable::load(&ctx, artifact, &image) }.unwrap();
            let compile_ns = start.elapsed().as_nanos();
            let (pred, timing) = weyl_tilelang::schedule::DeviceTiming::measure(compile_ns, || {
                let mut data: Vec<_> = edges
                    .iter()
                    .flat_map(|e| e.radial.iter().chain(&e.d_radial))
                    .copied()
                    .collect();
                for layer in &net.layers {
                    data.extend(layer.radial_weights.iter().flatten().flatten().copied());
                }
                let mut ws = exe.workspace().unwrap();
                ws.upload(&data).unwrap();
                ws.execute().unwrap();
                let out = ws.download().unwrap();
                let pred = net
                    .evaluate_projected(
                        &basis,
                        &c,
                        &edges,
                        true,
                        true,
                        crate::Deadline(None),
                        |layer, edge, path, channel| {
                            let i =
                                2 * edge * columns + offsets[layer] + path * net.channels + channel;
                            Some((out[i], out[i + columns]))
                        },
                    )
                    .unwrap();
                pred
            });
            let mut delta = 0f64;
            for (x, y) in std::iter::once(&pred.0)
                .chain(pred.1.iter().flatten())
                .chain(&pred.2)
                .zip(
                    std::iter::once(&cpu.0)
                        .chain(cpu.1.iter().flatten())
                        .chain(&cpu.2),
                )
            {
                let d = (x - y).abs();
                assert!(d < 2e-5 * (1. + y.abs()));
                delta = delta.max(d);
            }
            timings.tilelang = Some((timing, true));
            record["tilelang"] = serde_json::json!({"compile_ns":compile_ns,"max_abs_error":delta,"device":"radial_values_and_derivatives","message_passing":"host"});
        }
        timings.report(&mut record);
        eprintln!("weyl.hardware {}", record);
    }
}
