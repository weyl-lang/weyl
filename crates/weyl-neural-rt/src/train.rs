//! Fitting a committee to reference energies: enough to build models for tests and
//! small studies, deterministic for a given seed.
//!
//! Every member starts from its own random weights and sees its own bootstrap sample
//! of the data, so that members agree where the data constrain them and drift apart
//! where they do not; that disagreement is what the gate reads. The loss is the mean
//! squared error of the total energy, minimized by Adam on the whole sample.

use weyl_num::DetRng;

use crate::model::{Activation, Atomic, Committee, Descriptor, Network};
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
        if configuration.species.len() != configuration.positions.len() {
            return Err(NeuralError::Shape(
                "configuration species and position counts differ".to_string(),
            ));
        }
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
    let mut committee = Committee {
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
        for epoch in 1..=options.epochs {
            let mut gradient: Vec<Vec<f64>> = sizes.iter().map(|size| vec![0.0; *size]).collect();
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
        committee
            .members
            .push(networks.into_iter().map(Atomic::Dense).collect());
        let member = Committee {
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
    Ok((committee, errors))
}
