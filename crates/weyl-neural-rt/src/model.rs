//! The model: radial symmetry functions, per-species networks, a committee of them.
//!
//! The energy of a configuration is a sum of atomic energies, each a network of the
//! central atom's species applied to its descriptor (Behler–Parrinello). The descriptor
//! here is two-body only: for every neighbour species `s` and every radial function `k`,
//! `G_i[s, k] = Σ_{j ∈ s} exp(−η_k (r_ij − μ_k)²) · f_c(r_ij)` with the cosine cutoff
//! `f_c`. It is invariant under translations, rotations and permutations of like atoms;
//! it does not resolve angles beyond what the pair distances determine.
//!
//! Forces are the exact gradient of the predicted energy, by the chain rule through the
//! networks and the descriptor.

use serde::{Deserialize, Serialize};

use crate::{Configuration, NeuralError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    Tanh,
    /// `x · sigmoid(x)`.
    Silu,
}

impl Activation {
    fn sigmoid(x: f64) -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    }

    fn value(self, x: f64) -> f64 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Silu => x * Self::sigmoid(x),
        }
    }

    fn derivative(self, x: f64) -> f64 {
        match self {
            Activation::Tanh => {
                let e = (-2.0 * x.abs()).exp();
                let d = 1.0 + e;
                4.0 * e / (d * d)
            }
            Activation::Silu => {
                let s = Self::sigmoid(x);
                let one_minus_s = Self::sigmoid(-x);
                s + x * s * one_minus_s
            }
        }
    }
}

/// A fully connected network with one output; the last layer is linear.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Network {
    pub activation: Activation,
    /// For every layer: one row of weights per output, then the biases.
    pub weights: Vec<Vec<Vec<f64>>>,
    pub biases: Vec<Vec<f64>>,
}

impl Network {
    /// Whether the layers fit together, take `inputs` numbers and return one.
    pub fn check(&self, inputs: usize) -> Result<(), NeuralError> {
        let bad = |why: &str| Err(NeuralError::Format(format!("a network {why}")));
        if self.weights.is_empty() || self.weights.len() != self.biases.len() {
            return bad("has no layers or mismatched biases");
        }
        let mut width = inputs;
        for (w, b) in self.weights.iter().zip(&self.biases) {
            if w.is_empty() || w.len() != b.len() || w.iter().any(|row| row.len() != width) {
                return bad("has a layer of the wrong shape");
            }
            if w.iter().flatten().chain(b).any(|x| !x.is_finite()) {
                return bad("has a parameter that is not finite");
            }
            width = w.len();
        }
        if width != 1 {
            bad("does not end in a single output")
        } else {
            Ok(())
        }
    }

    /// The pre-activations of every layer.
    fn forward(&self, input: &[f64]) -> Vec<Vec<f64>> {
        let mut pre = Vec::with_capacity(self.weights.len());
        let mut current = input.to_vec();
        for (l, (w, b)) in self.weights.iter().zip(&self.biases).enumerate() {
            let z: Vec<f64> = w
                .iter()
                .zip(b)
                .map(|(row, bias)| row.iter().zip(&current).map(|(x, y)| x * y).sum::<f64>() + bias)
                .collect();
            if l + 1 < self.weights.len() {
                current = z.iter().map(|x| self.activation.value(*x)).collect();
            }
            pre.push(z);
        }
        pre
    }

    pub fn value(&self, input: &[f64]) -> f64 {
        self.forward(input).last().expect("at least one layer")[0]
    }

    /// The value, its gradient in the input, and (if asked) in the parameters, in the
    /// order of [`Self::parameters`].
    pub fn gradients(&self, input: &[f64], parameters: bool) -> (f64, Vec<f64>, Vec<f64>) {
        let pre = self.forward(input);
        let layers = self.weights.len();
        // δ_l = ∂y/∂z_l, from the output back.
        let mut delta = vec![1.0];
        let mut by_layer: Vec<Vec<f64>> = vec![Vec::new(); layers];
        for l in (0..layers).rev() {
            by_layer[l] = delta.clone();
            let width = self.weights[l][0].len();
            let mut back = vec![0.0; width];
            for (row, d) in self.weights[l].iter().zip(&delta) {
                for (acc, w) in back.iter_mut().zip(row) {
                    *acc += w * d;
                }
            }
            delta = if l > 0 {
                back.iter()
                    .zip(&pre[l - 1])
                    .map(|(g, z)| g * self.activation.derivative(*z))
                    .collect()
            } else {
                back
            };
        }
        let mut params = Vec::new();
        if parameters {
            for l in 0..layers {
                let activations: Vec<f64> = if l == 0 {
                    input.to_vec()
                } else {
                    pre[l - 1]
                        .iter()
                        .map(|z| self.activation.value(*z))
                        .collect()
                };
                for d in &by_layer[l] {
                    params.extend(activations.iter().map(|a| a * d));
                }
                params.extend(by_layer[l].iter().copied());
            }
        }
        (pre[layers - 1][0], delta, params)
    }

    /// Every weight row by row, then the biases, layer after layer.
    pub fn parameters(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (w, b) in self.weights.iter().zip(&self.biases) {
            out.extend(w.iter().flatten().copied());
            out.extend(b.iter().copied());
        }
        out
    }

    pub fn set_parameters(&mut self, values: &[f64]) {
        let mut at = 0;
        for (w, b) in self.weights.iter_mut().zip(&mut self.biases) {
            for x in w.iter_mut().flatten().chain(b.iter_mut()) {
                *x = values[at];
                at += 1;
            }
        }
    }
}

/// The radial symmetry functions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Descriptor {
    pub cutoff: f64,
    /// `(η, μ)` of every radial function.
    pub radial: Vec<(f64, f64)>,
}

impl Descriptor {
    /// One radial function and its derivative in the distance.
    fn radial(&self, k: usize, r: f64) -> (f64, f64) {
        if r >= self.cutoff {
            return (0.0, 0.0);
        }
        let (eta, mu) = self.radial[k];
        let x = std::f64::consts::PI * (r / self.cutoff);
        let (cut, d_cut) = (
            0.5 * (x.cos() + 1.0),
            -0.5 * std::f64::consts::PI / self.cutoff * x.sin(),
        );
        let gauss = (-eta * (r - mu) * (r - mu)).exp();
        (gauss * cut, gauss * (-2.0 * eta * (r - mu) * cut + d_cut))
    }

    /// The number of components for `species` kinds of neighbour.
    pub fn width(&self, species: usize) -> usize {
        species * self.radial.len()
    }

    /// The descriptor of every atom.
    pub fn of(&self, configuration: &Configuration, species: usize) -> Vec<Vec<f64>> {
        let k = self.radial.len();
        let mut out = vec![vec![0.0; self.width(species)]; configuration.atoms()];
        for i in 0..configuration.atoms() {
            for j in 0..configuration.atoms() {
                if i == j {
                    continue;
                }
                let r = distance(&configuration.positions[i], &configuration.positions[j]);
                for c in 0..k {
                    out[i][configuration.species[j] * k + c] += self.radial(c, r).0;
                }
            }
        }
        out
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// A committee: several independently fitted models of the same shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Committee {
    pub name: String,
    /// The names of the species; a configuration refers to them by index.
    pub species: Vec<String>,
    pub descriptor: Descriptor,
    /// For every central species and descriptor component: the range seen in training.
    /// Inputs are mapped from it to `[−1, 1]`, and it is the domain the gate checks.
    pub ranges: Vec<Vec<(f64, f64)>>,
    /// For every member: one network per central species.
    pub members: Vec<Vec<Network>>,
}

/// What a committee says about a configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// The mean over the members.
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    /// The variance over the members (population variance; zero for one member).
    pub energy_variance: f64,
    pub force_variance: Vec<[f64; 3]>,
    /// Every member's energy.
    pub members: Vec<f64>,
}

impl Committee {
    pub fn check(&self) -> Result<(), NeuralError> {
        let width = self.descriptor.width(self.species.len());
        let bad = |why: String| Err(NeuralError::Format(why));
        if self.members.is_empty() {
            return bad("a committee needs at least one member".to_string());
        }
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.descriptor.cutoff)
            || self.descriptor.radial.is_empty()
            || self
                .descriptor
                .radial
                .iter()
                .any(|(eta, mu)| !(positive(*eta) && mu.is_finite()))
        {
            return bad(
                "the descriptor needs a positive cutoff and radial functions with η > 0"
                    .to_string(),
            );
        }
        if self.ranges.len() != self.species.len()
            || self.ranges.iter().any(|r| {
                r.len() != width
                    || r.iter()
                        .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
            })
        {
            return bad(format!(
                "expected {} ranges of {width} components",
                self.species.len()
            ));
        }
        for member in &self.members {
            if member.len() != self.species.len() {
                return bad("a member does not have one network per species".to_string());
            }
            for network in member {
                network.check(width)?;
            }
        }
        Ok(())
    }

    pub fn from_json(text: &str) -> Result<Self, NeuralError> {
        let committee: Self =
            serde_json::from_str(text).map_err(|e| NeuralError::Format(e.to_string()))?;
        committee.check()?;
        Ok(committee)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a committee serializes")
    }

    fn validate(&self, configuration: &Configuration) -> Result<(), NeuralError> {
        if configuration.species.len() != configuration.positions.len() {
            return Err(NeuralError::Shape(
                "species and positions differ in length".to_string(),
            ));
        }
        if let Some(s) = configuration
            .species
            .iter()
            .find(|s| **s >= self.species.len())
        {
            return Err(NeuralError::Shape(format!(
                "species {s} is unknown to `{}`, which has {}",
                self.name,
                self.species.len()
            )));
        }
        if configuration
            .positions
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        {
            return Err(NeuralError::Shape("a coordinate is not finite".to_string()));
        }
        for i in 0..configuration.atoms() {
            for j in 0..i {
                if distance(&configuration.positions[i], &configuration.positions[j]) == 0.0 {
                    return Err(NeuralError::Shape(format!("atoms {j} and {i} coincide")));
                }
            }
        }
        Ok(())
    }

    /// A descriptor mapped from the training range to `[−1, 1]`, with the factor by
    /// which each component was scaled.
    pub(crate) fn scaled(&self, species: usize, descriptor: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut scaled = Vec::with_capacity(descriptor.len());
        let mut factors = Vec::with_capacity(descriptor.len());
        for (x, (lo, hi)) in descriptor.iter().zip(&self.ranges[species]) {
            let width = hi - lo;
            if width > 0.0 {
                scaled.push(2.0 * ((x - lo) / width) - 1.0);
                factors.push(2.0 / width);
            } else {
                scaled.push(0.0);
                factors.push(0.0);
            }
        }
        (scaled, factors)
    }

    /// The first descriptor component that lies outside its training range by more
    /// than `margin` range widths: `(atom, component, value, low, high)`.
    pub fn out_of_domain(
        &self,
        configuration: &Configuration,
        margin: f64,
    ) -> Option<(usize, usize, f64, f64, f64)> {
        self.validate(configuration).ok()?;
        let descriptors = self.descriptor.of(configuration, self.species.len());
        for (atom, descriptor) in descriptors.iter().enumerate() {
            for (component, (x, (lo, hi))) in descriptor
                .iter()
                .zip(&self.ranges[configuration.species[atom]])
                .enumerate()
            {
                let slack = margin * (hi - lo);
                if *x < lo - slack || *x > hi + slack {
                    return Some((atom, component, *x, *lo, *hi));
                }
            }
        }
        None
    }

    /// One member's energy and forces.
    fn member(
        &self,
        member: &[Network],
        configuration: &Configuration,
        descriptors: &[Vec<f64>],
    ) -> (f64, Vec<[f64; 3]>) {
        let k = self.descriptor.radial.len();
        let atoms = configuration.atoms();
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; atoms];
        for i in 0..atoms {
            let species = configuration.species[i];
            let (input, factors) = self.scaled(species, &descriptors[i]);
            let (value, gradient, _) = member[species].gradients(&input, false);
            energy += value;
            for j in 0..atoms {
                if i == j {
                    continue;
                }
                let (a, b) = (configuration.positions[i], configuration.positions[j]);
                let r = distance(&a, &b);
                if r >= self.descriptor.cutoff {
                    continue;
                }
                // ∂E_i/∂r_ij through every radial function of j's species.
                let slope: f64 = (0..k)
                    .map(|c| {
                        let component = configuration.species[j] * k + c;
                        gradient[component] * factors[component] * self.descriptor.radial(c, r).1
                    })
                    .sum();
                if slope == 0.0 {
                    continue;
                }
                for axis in 0..3 {
                    let unit = (a[axis] - b[axis]) / r;
                    forces[i][axis] -= slope * unit;
                    forces[j][axis] += slope * unit;
                }
            }
        }
        (energy, forces)
    }

    /// The committee's mean energy and forces with the variance over its members.
    pub fn predict(&self, configuration: &Configuration) -> Result<Prediction, NeuralError> {
        self.validate(configuration)?;
        let descriptors = self.descriptor.of(configuration, self.species.len());
        let results: Vec<(f64, Vec<[f64; 3]>)> = self
            .members
            .iter()
            .map(|m| self.member(m, configuration, &descriptors))
            .collect();
        let count = results.len() as f64;
        let energy = results.iter().map(|r| r.0).sum::<f64>() / count;
        let energy_variance = results.iter().map(|r| (r.0 - energy).powi(2)).sum::<f64>() / count;
        let atoms = configuration.atoms();
        let mut forces = vec![[0.0; 3]; atoms];
        let mut force_variance = vec![[0.0; 3]; atoms];
        for atom in 0..atoms {
            for axis in 0..3 {
                let mean = results.iter().map(|r| r.1[atom][axis]).sum::<f64>() / count;
                forces[atom][axis] = mean;
                force_variance[atom][axis] = results
                    .iter()
                    .map(|r| (r.1[atom][axis] - mean).powi(2))
                    .sum::<f64>()
                    / count;
            }
        }
        Ok(Prediction {
            energy,
            forces,
            energy_variance,
            force_variance,
            members: results.into_iter().map(|r| r.0).collect(),
        })
    }
}
