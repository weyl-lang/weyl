//! The model: symmetry functions, per-species networks, a committee of them.
//!
//! The energy of a configuration is a sum of atomic energies, each a network of the
//! central atom's species applied to its descriptor (Behler–Parrinello). The descriptor
//! has two-body and three-body parts. Radial: for every neighbour species `s` and every
//! radial function `k`, `G_i[s, k] = Σ_{j ∈ s} exp(−η_k (r_ij − μ_k)²) · f_c(r_ij)` with
//! the cosine cutoff `f_c`. Angular ([`Angular`]): for every unordered pair of neighbour
//! species and every angular function, Behler's G4 or G5 sum over neighbour pairs, which
//! resolves bond angles. Both are invariant under translations, rotations and
//! permutations of like atoms. The network of a species is dense ([`Network`]) or an
//! ONNX model ([`crate::onnx`]).
//!
//! Forces are the exact gradient of the predicted energy, by the chain rule through the
//! networks and the descriptor.

use serde::{Deserialize, Serialize};

use crate::{Configuration, NeuralError};

/// One atom's network output: energy, gradient in the scaled descriptor, and the
/// descriptor scale factors.
type AtomOutput = (f64, Vec<f64>, Vec<f64>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    Tanh,
    /// `x · sigmoid(x)`.
    Silu,
}

impl Activation {
    pub(crate) fn sigmoid(x: f64) -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    }

    pub(crate) fn value(self, x: f64) -> f64 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Silu => x * Self::sigmoid(x),
        }
    }

    pub(crate) fn derivative(self, x: f64) -> f64 {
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
    fn forward(
        &self,
        input: &[f64],
        deadline: crate::Deadline,
    ) -> Result<Vec<Vec<f64>>, NeuralError> {
        let mut pre = Vec::with_capacity(self.weights.len());
        let mut current = input.to_vec();
        for (l, (w, b)) in self.weights.iter().zip(&self.biases).enumerate() {
            let z: Vec<f64> = w
                .iter()
                .zip(b)
                .map(|(row, bias)| {
                    deadline.check()?;
                    Ok(row.iter().zip(&current).map(|(x, y)| x * y).sum::<f64>() + bias)
                })
                .collect::<Result<_, NeuralError>>()?;
            if l + 1 < self.weights.len() {
                current = z.iter().map(|x| self.activation.value(*x)).collect();
            }
            pre.push(z);
        }
        Ok(pre)
    }

    pub fn value(&self, input: &[f64]) -> f64 {
        self.forward(input, crate::Deadline(None))
            .expect("unlimited computation")
            .last()
            .expect("at least one layer")[0]
    }

    /// The value, its gradient in the input, and (if asked) in the parameters, in the
    /// order of [`Self::parameters`].
    pub fn gradients(&self, input: &[f64], parameters: bool) -> (f64, Vec<f64>, Vec<f64>) {
        self.gradients_until(input, parameters, crate::Deadline(None))
            .expect("unlimited computation")
    }

    pub(super) fn gradients_until(
        &self,
        input: &[f64],
        parameters: bool,
        deadline: crate::Deadline,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), NeuralError> {
        let pre = self.forward(input, deadline)?;
        let layers = self.weights.len();
        // δ_l = ∂y/∂z_l, from the output back.
        let mut delta = vec![1.0];
        let mut by_layer: Vec<Vec<f64>> = vec![Vec::new(); layers];
        for l in (0..layers).rev() {
            by_layer[l] = delta.clone();
            let width = self.weights[l][0].len();
            let mut back = vec![0.0; width];
            for (row, d) in self.weights[l].iter().zip(&delta) {
                deadline.check()?;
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
        Ok((pre[layers - 1][0], delta, params))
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

/// The network of one species: dense and in Rust, or an ONNX model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Atomic {
    Dense(Network),
    Onnx(crate::onnx::OnnxNetwork),
}

impl Atomic {
    pub fn check(&self, inputs: usize) -> Result<(), NeuralError> {
        match self {
            Atomic::Dense(network) => network.check(inputs),
            Atomic::Onnx(network) => network.check(),
        }
    }

    /// Every atom's energy and its gradient in the (scaled) descriptor.
    pub fn evaluate(&self, inputs: &[&[f64]]) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
        self.evaluate_until(inputs, crate::Deadline(None))
    }
    fn evaluate_until(
        &self,
        inputs: &[&[f64]],
        deadline: crate::Deadline,
    ) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
        match self {
            Atomic::Dense(network)
                if let Some(values) = crate::graph::dense_batch(network, inputs, deadline) =>
            {
                deadline.check()?;
                Ok(values)
            }
            Atomic::Dense(network) => inputs
                .iter()
                .map(|x| {
                    deadline.check()?;
                    let (value, gradient, _) = network.gradients_until(x, false, deadline)?;
                    Ok((value, gradient))
                })
                .collect(),
            Atomic::Onnx(network) => network.evaluate_until(inputs, deadline),
        }
    }

    /// The number of trainable parameters, when they are visible here.
    pub fn parameter_count(&self) -> Option<usize> {
        match self {
            Atomic::Dense(network) => Some(
                network
                    .weights
                    .iter()
                    .flatten()
                    .map(Vec::len)
                    .sum::<usize>()
                    + network.biases.iter().map(Vec::len).sum::<usize>(),
            ),
            Atomic::Onnx(_) => None,
        }
    }
}

/// One angular (three-body) symmetry function,
/// `G_i = 2^{1−ζ} Σ_{j<k} (1 + λ cos θ_jik)^ζ · e^{−η (r_ij² + r_ik² [+ r_jk²])} · f_c(r_ij) f_c(r_ik) [f_c(r_jk)]`,
/// the bracketed factors present in the narrow form (Behler's G4) and absent in the
/// wide form (G5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Angular {
    pub eta: f64,
    /// `ζ ≥ 1`, so that the function is continuously differentiable at `cos θ = ∓1`.
    pub zeta: f64,
    /// `λ = ±1`: whether the function peaks at `θ = 0` or at `θ = π`.
    pub lambda: f64,
    /// G5: no factor of the `j–k` distance.
    #[serde(default)]
    pub wide: bool,
}

/// The symmetry functions: radial (two-body) and angular (three-body).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Descriptor {
    pub cutoff: f64,
    /// `(η, μ)` of every radial function.
    pub radial: Vec<(f64, f64)>,
    /// The angular functions; each has one component per unordered pair of neighbour
    /// species.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub angular: Vec<Angular>,
}

#[path = "descriptor_gpu.rs"]
mod descriptor_gpu;
use descriptor_gpu::DescriptorBatch;
impl Descriptor {
    /// The cosine cutoff and its derivative.
    fn cut(&self, r: f64) -> (f64, f64) {
        if r >= self.cutoff {
            return (0.0, 0.0);
        }
        let x = std::f64::consts::PI * (r / self.cutoff);
        (
            0.5 * (x.cos() + 1.0),
            -0.5 * std::f64::consts::PI / self.cutoff * x.sin(),
        )
    }

    /// One radial function and its derivative in the distance.
    fn radial(&self, k: usize, r: f64) -> (f64, f64) {
        if r >= self.cutoff {
            return (0.0, 0.0);
        }
        let (eta, mu) = self.radial[k];
        let (cut, d_cut) = self.cut(r);
        let gauss = (-eta * (r - mu) * (r - mu)).exp();
        (gauss * cut, gauss * (-2.0 * eta * (r - mu) * cut + d_cut))
    }

    /// `e^{−η r²} f_c(r)` and its derivative.
    fn damped(&self, eta: f64, r: f64) -> (f64, f64) {
        let (cut, d_cut) = self.cut(r);
        let gauss = (-eta * r * r).exp();
        (gauss * cut, gauss * (-2.0 * eta * r * cut + d_cut))
    }

    /// The number of unordered pairs of `species` neighbour kinds.
    fn pairs(species: usize) -> usize {
        species * (species + 1) / 2
    }

    /// The index of the unordered pair `{a, b}`.
    fn pair(species: usize, a: usize, b: usize) -> usize {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        a * species - a * (a + 1) / 2 + b
    }

    /// The component of angular function `f` for neighbours of species `a` and `b`.
    fn angular_component(&self, species: usize, f: usize, a: usize, b: usize) -> usize {
        species * self.radial.len() + f * Self::pairs(species) + Self::pair(species, a, b)
    }

    /// The number of components for `species` kinds of neighbour.
    pub fn width(&self, species: usize) -> usize {
        species * self.radial.len() + self.angular.len() * Self::pairs(species)
    }

    /// One angular term of a triple `i, j, k` (with `j`, `k` the neighbours) and its
    /// gradients in the positions of `i`, `j`, `k`; `None` outside the cutoff.
    fn triple(&self, f: &Angular, x: [&[f64; 3]; 3]) -> Option<(f64, [[f64; 3]; 3])> {
        let sub = |a: &[f64; 3], b: &[f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (rij, rik, rjk) = (sub(x[1], x[0]), sub(x[2], x[0]), sub(x[2], x[1]));
        let (a, b, c) = (
            dot(&rij, &rij).sqrt(),
            dot(&rik, &rik).sqrt(),
            dot(&rjk, &rjk).sqrt(),
        );
        if a >= self.cutoff || b >= self.cutoff || (!f.wide && c >= self.cutoff) {
            return None;
        }
        let cos = dot(&rij, &rik) / (a * b);
        let base = 1.0 + f.lambda * cos;
        let scale = 2f64.powf(1.0 - f.zeta);
        let (p, dp) = if base <= 0.0 {
            (0.0, 0.0)
        } else {
            let p = base.powf(f.zeta);
            (p, f.zeta * f.lambda * p / base)
        };
        let (fa, dfa) = self.damped(f.eta, a);
        let (fb, dfb) = self.damped(f.eta, b);
        let (fc, dfc) = if f.wide {
            (1.0, 0.0)
        } else {
            self.damped(f.eta, c)
        };
        let value = scale * p * fa * fb * fc;
        // ∂/∂cos, ∂/∂a, ∂/∂b, ∂/∂c of the term.
        let (t_cos, t_a, t_b, t_c) = (
            scale * dp * fa * fb * fc,
            scale * p * dfa * fb * fc,
            scale * p * fa * dfb * fc,
            scale * p * fa * fb * dfc,
        );
        let mut grad = [[0.0; 3]; 3];
        for axis in 0..3 {
            let d_cos_j = rik[axis] / (a * b) - cos * rij[axis] / (a * a);
            let d_cos_k = rij[axis] / (a * b) - cos * rik[axis] / (b * b);
            let (ua, ub, uc) = (rij[axis] / a, rik[axis] / b, rjk[axis] / c);
            grad[1][axis] = t_cos * d_cos_j + t_a * ua - t_c * uc;
            grad[2][axis] = t_cos * d_cos_k + t_b * ub + t_c * uc;
            grad[0][axis] = -(grad[1][axis] + grad[2][axis]);
        }
        Some((value, grad))
    }

    /// The neighbours of atom `i` within the cutoff.
    fn neighbours(&self, configuration: &Configuration, i: usize) -> Vec<usize> {
        (0..configuration.atoms())
            .filter(|&j| {
                j != i
                    && distance(&configuration.positions[i], &configuration.positions[j])
                        < self.cutoff
            })
            .collect()
    }

    /// The descriptor of every atom.
    pub fn of(&self, configuration: &Configuration, species: usize) -> Vec<Vec<f64>> {
        self.of_until(configuration, species, crate::Deadline(None))
            .expect("unlimited computation")
    }
    fn of_until(
        &self,
        configuration: &Configuration,
        species: usize,
        deadline: crate::Deadline,
    ) -> Result<Vec<Vec<f64>>, NeuralError> {
        if let Some(batch) = DescriptorBatch::new(self, configuration, species, false, deadline) {
            deadline.check()?;
            return Ok(batch.values);
        }
        self.cpu_values(configuration, species, deadline)
    }
    fn cpu_values(
        &self,
        configuration: &Configuration,
        species: usize,
        deadline: crate::Deadline,
    ) -> Result<Vec<Vec<f64>>, NeuralError> {
        let k = self.radial.len();
        let mut out = vec![vec![0.0; self.width(species)]; configuration.atoms()];
        for i in 0..configuration.atoms() {
            deadline.check()?;
            for j in 0..configuration.atoms() {
                if i == j {
                    continue;
                }
                let r = distance(&configuration.positions[i], &configuration.positions[j]);
                for c in 0..k {
                    out[i][configuration.species[j] * k + c] += self.radial(c, r).0;
                }
            }
            if self.angular.is_empty() {
                continue;
            }
            let near = self.neighbours(configuration, i);
            for (n, &j) in near.iter().enumerate() {
                deadline.check()?;
                for &l in &near[n + 1..] {
                    let x = [
                        &configuration.positions[i],
                        &configuration.positions[j],
                        &configuration.positions[l],
                    ];
                    for (f, angular) in self.angular.iter().enumerate() {
                        if let Some((value, _)) = self.triple(angular, x) {
                            let c = self.angular_component(
                                species,
                                f,
                                configuration.species[j],
                                configuration.species[l],
                            );
                            out[i][c] += value;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Add `−∂(Σ_c w_c G_i[c])/∂x` to `forces`: the force from atom `i`'s energy, given
    /// `w = ∂E_i/∂G_i`.
    fn backward(
        &self,
        configuration: &Configuration,
        species: usize,
        i: usize,
        weights: &[f64],
        forces: &mut [[f64; 3]],
        deadline: crate::Deadline,
    ) -> Result<(), NeuralError> {
        let k = self.radial.len();
        for j in 0..configuration.atoms() {
            if i == j {
                continue;
            }
            let (a, b) = (configuration.positions[i], configuration.positions[j]);
            let r = distance(&a, &b);
            if r >= self.cutoff {
                continue;
            }
            // ∂E_i/∂r_ij through every radial function of j's species.
            let slope: f64 = (0..k)
                .map(|c| weights[configuration.species[j] * k + c] * self.radial(c, r).1)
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
        if self.angular.is_empty() {
            return Ok(());
        }
        let near = self.neighbours(configuration, i);
        for (n, &j) in near.iter().enumerate() {
            deadline.check()?;
            for &l in &near[n + 1..] {
                let x = [
                    &configuration.positions[i],
                    &configuration.positions[j],
                    &configuration.positions[l],
                ];
                for (f, angular) in self.angular.iter().enumerate() {
                    let c = self.angular_component(
                        species,
                        f,
                        configuration.species[j],
                        configuration.species[l],
                    );
                    if weights[c] == 0.0 {
                        continue;
                    }
                    if let Some((_, grad)) = self.triple(angular, x) {
                        for (atom, g) in [i, j, l].into_iter().zip(grad) {
                            for axis in 0..3 {
                                forces[atom][axis] -= weights[c] * g[axis];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// A committee of descriptor-based atomic networks: several independently fitted models of
/// the same shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptorCommittee {
    pub name: String,
    /// The names of the species; a configuration refers to them by index.
    pub species: Vec<String>,
    pub descriptor: Descriptor,
    /// For every central species and descriptor component: the range seen in training.
    /// Inputs are mapped from it to `[−1, 1]`, and it is the domain the gate checks.
    pub ranges: Vec<Vec<(f64, f64)>>,
    /// For every member: one network per central species.
    pub members: Vec<Vec<Atomic>>,
}

/// A committee of neural potentials: either Behler–Parrinello symmetry-function networks
/// or $O(3)$-equivariant message-passing networks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Committee {
    Descriptor(DescriptorCommittee),
    Equivariant(crate::equivariant::EquivariantCommittee),
}

impl From<DescriptorCommittee> for Committee {
    fn from(c: DescriptorCommittee) -> Self {
        Self::Descriptor(c)
    }
}

impl From<crate::equivariant::EquivariantCommittee> for Committee {
    fn from(c: crate::equivariant::EquivariantCommittee) -> Self {
        Self::Equivariant(c)
    }
}

impl Committee {
    pub fn name(&self) -> &str {
        match self {
            Committee::Descriptor(c) => &c.name,
            Committee::Equivariant(c) => &c.name,
        }
    }

    pub fn species(&self) -> &[String] {
        match self {
            Committee::Descriptor(c) => &c.species,
            Committee::Equivariant(c) => &c.species,
        }
    }

    pub fn member_count(&self) -> usize {
        match self {
            Committee::Descriptor(c) => c.members.len(),
            Committee::Equivariant(c) => c.members.len(),
        }
    }

    pub fn parameter_count(&self) -> Option<usize> {
        match self {
            Committee::Descriptor(c) => c
                .members
                .iter()
                .flatten()
                .map(Atomic::parameter_count)
                .sum(),
            Committee::Equivariant(c) => Some(c.parameter_count()),
        }
    }

    pub fn check(&self) -> Result<(), NeuralError> {
        match self {
            Committee::Descriptor(c) => c.check(),
            Committee::Equivariant(c) => c.check(),
        }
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

    pub fn out_of_domain(
        &self,
        configuration: &Configuration,
        margin: f64,
    ) -> Option<(usize, usize, f64, f64, f64)> {
        self.out_of_domain_until(configuration, margin, crate::Deadline(None))
    }

    pub(super) fn out_of_domain_until(
        &self,
        configuration: &Configuration,
        margin: f64,
        deadline: crate::Deadline,
    ) -> Option<(usize, usize, f64, f64, f64)> {
        match self {
            Committee::Descriptor(c) => c.out_of_domain_until(configuration, margin, deadline),
            Committee::Equivariant(c) => c.out_of_domain_until(configuration, margin, deadline),
        }
    }

    pub fn predict(&self, configuration: &Configuration) -> Result<Prediction, NeuralError> {
        self.predict_until(configuration, crate::Deadline(None))
    }

    pub(super) fn predict_until(
        &self,
        configuration: &Configuration,
        deadline: crate::Deadline,
    ) -> Result<Prediction, NeuralError> {
        match self {
            Committee::Descriptor(c) => c.predict_until(configuration, deadline),
            Committee::Equivariant(c) => c.predict_until(configuration, deadline),
        }
    }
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

impl DescriptorCommittee {
    pub fn check(&self) -> Result<(), NeuralError> {
        let width = self.descriptor.width(self.species.len());
        let bad = |why: String| Err(NeuralError::Format(why));
        if self.members.is_empty() {
            return bad("a committee needs at least one member".to_string());
        }
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.descriptor.cutoff)
            || (self.descriptor.radial.is_empty() && self.descriptor.angular.is_empty())
            || self
                .descriptor
                .radial
                .iter()
                .any(|(eta, mu)| !(positive(*eta) && mu.is_finite()))
        {
            return bad(
                "the descriptor needs a positive cutoff and symmetry functions, radial ones with η > 0"
                    .to_string(),
            );
        }
        if self.descriptor.angular.iter().any(|a| {
            !(a.eta.is_finite() && a.eta >= 0.0)
                || !(a.zeta.is_finite() && a.zeta >= 1.0)
                || (a.lambda != 1.0 && a.lambda != -1.0)
        }) {
            return bad("angular functions need η ≥ 0, ζ ≥ 1 and λ = ±1".to_string());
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

    fn validate(
        &self,
        configuration: &Configuration,
        deadline: crate::Deadline,
    ) -> Result<(), NeuralError> {
        configuration.geometry_until(deadline)?;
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
        self.out_of_domain_until(configuration, margin, crate::Deadline(None))
    }

    pub(super) fn out_of_domain_until(
        &self,
        configuration: &Configuration,
        margin: f64,
        deadline: crate::Deadline,
    ) -> Option<(usize, usize, f64, f64, f64)> {
        self.validate(configuration, deadline).ok()?;
        let descriptors = self
            .descriptor
            .of_until(configuration, self.species.len(), deadline)
            .ok()?;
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
        member: &[Atomic],
        configuration: &Configuration,
        descriptors: &[Vec<f64>],
        batch: Option<&DescriptorBatch>,
        deadline: crate::Deadline,
    ) -> Result<(f64, Vec<[f64; 3]>), NeuralError> {
        let atoms = configuration.atoms();
        let species = self.species.len();
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; atoms];
        // Every species' atoms are evaluated as one batch.
        let mut outputs: Vec<Option<AtomOutput>> = vec![None; atoms];
        for (s, network) in member.iter().enumerate() {
            let at: Vec<usize> = (0..atoms)
                .filter(|&i| configuration.species[i] == s)
                .collect();
            if at.is_empty() {
                continue;
            }
            let scaled: Vec<(Vec<f64>, Vec<f64>)> = at
                .iter()
                .map(|&i| self.scaled(s, &descriptors[i]))
                .collect();
            let inputs: Vec<&[f64]> = scaled.iter().map(|(x, _)| x.as_slice()).collect();
            let values = network.evaluate_until(&inputs, deadline)?;
            for ((&i, (_, factors)), (value, gradient)) in at.iter().zip(scaled).zip(values) {
                outputs[i] = Some((value, gradient, factors));
            }
        }
        for (i, output) in outputs.into_iter().enumerate() {
            deadline.check()?;
            let (value, gradient, factors) = output.expect("every atom has a species");
            energy += value;
            let weights: Vec<f64> = gradient.iter().zip(&factors).map(|(g, f)| g * f).collect();
            if let Some(batch) = batch {
                batch.backward(i, &weights, &mut forces);
            } else {
                self.descriptor.backward(
                    configuration,
                    species,
                    i,
                    &weights,
                    &mut forces,
                    deadline,
                )?;
            }
        }
        Ok((energy, forces))
    }

    /// The committee's mean energy and forces with the variance over its members.
    pub fn predict(&self, configuration: &Configuration) -> Result<Prediction, NeuralError> {
        self.predict_until(configuration, crate::Deadline(None))
    }

    pub(super) fn predict_until(
        &self,
        configuration: &Configuration,
        deadline: crate::Deadline,
    ) -> Result<Prediction, NeuralError> {
        self.validate(configuration, deadline)?;
        let batch = DescriptorBatch::new(
            &self.descriptor,
            configuration,
            self.species.len(),
            true,
            deadline,
        );
        deadline.check()?;
        let cpu;
        let descriptors = if let Some(b) = &batch {
            &b.values
        } else {
            cpu = self
                .descriptor
                .cpu_values(configuration, self.species.len(), deadline)?;
            &cpu
        };
        let results: Vec<(f64, Vec<[f64; 3]>)> = self
            .members
            .iter()
            .map(|m| self.member(m, configuration, descriptors, batch.as_ref(), deadline))
            .collect::<Result<_, _>>()?;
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
