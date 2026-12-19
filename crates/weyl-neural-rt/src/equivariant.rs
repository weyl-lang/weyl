//! $O(3)$-equivariant message-passing neural potentials.
//!
//! Each atom carries irreducible tensor features labeled by `(ℓ, p)` where `ℓ ∈ 0..=l_max`
//! is the $SO(3)$ angular momentum and `p ∈ {Even, Odd}` is parity under spatial inversion.
//! On every directed edge `(j → i)` within the cutoff, real spherical harmonics
//! $S_\ell^m(\hat{\mathbf{r}}_{ij})$ (computed via singularity-free Cartesian solid-harmonic
//! recurrences) are coupled with neighbor features via exact real Clebsch–Gordan tensors
//! derived from [`weyl_rep::su2::clebsch_gordan`]. Nonlinearities act directly on true
//! scalars (`0e`) and via smooth `0e` scalar gates on all non-invariant irreps, preserving
//! exact $E(3) = \mathbb{R}^3 \rtimes O(3)$ equivariance and $C^1$ smoothness everywhere.
//!
//! Forces $\mathbf{F}_i = -\partial E / \partial \mathbf{r}_i$ and parameter gradients are
//! computed by exact reverse-mode differentiation through every layer.

use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use serde::{Deserialize, Serialize};
use weyl_rep::su2::clebsch_gordan;

use crate::model::{Activation, Network, Prediction};
use crate::{Configuration, NeuralError};

type GradientResult = Result<(f64, Vec<[f64; 3]>, Vec<f64>), NeuralError>;

/// Parity under spatial inversion $\mathbf{r} \mapsto -\mathbf{r}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Parity {
    Even,
    Odd,
}

impl Parity {
    /// Natural (polar) parity $(-1)^\ell$ of spherical harmonics of degree `l`.
    pub fn natural(l: usize) -> Self {
        if l.is_multiple_of(2) {
            Parity::Even
        } else {
            Parity::Odd
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Parity::Even => Parity::Odd,
            Parity::Odd => Parity::Even,
        }
    }
}

impl std::ops::Mul for Parity {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        if self == other {
            Parity::Even
        } else {
            Parity::Odd
        }
    }
}

/// An irreducible representation of $O(3)$: angular momentum `l` and inversion `parity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Irrep {
    pub l: usize,
    pub parity: Parity,
}

impl Irrep {
    /// True scalar (`0e`).
    pub const SCALAR: Self = Self {
        l: 0,
        parity: Parity::Even,
    };

    pub fn dim(self) -> usize {
        2 * self.l + 1
    }

    pub fn is_scalar(self) -> bool {
        self == Self::SCALAR
    }
}

/// Dual number carrying a value and its partial derivatives in `(x, y, z)`.
#[derive(Clone, Copy)]
struct Dual3 {
    val: f64,
    grad: [f64; 3],
}

impl Dual3 {
    fn constant(val: f64) -> Self {
        Self {
            val,
            grad: [0.0; 3],
        }
    }

    fn scale(self, c: f64) -> Self {
        Self {
            val: self.val * c,
            grad: [self.grad[0] * c, self.grad[1] * c, self.grad[2] * c],
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            val: self.val + other.val,
            grad: [
                self.grad[0] + other.grad[0],
                self.grad[1] + other.grad[1],
                self.grad[2] + other.grad[2],
            ],
        }
    }

    fn sub(self, other: Self) -> Self {
        Self {
            val: self.val - other.val,
            grad: [
                self.grad[0] - other.grad[0],
                self.grad[1] - other.grad[1],
                self.grad[2] - other.grad[2],
            ],
        }
    }

    fn mul(self, other: Self) -> Self {
        Self {
            val: self.val * other.val,
            grad: [
                self.grad[0] * other.val + self.val * other.grad[0],
                self.grad[1] * other.val + self.val * other.grad[1],
                self.grad[2] * other.val + self.val * other.grad[2],
            ],
        }
    }
}

/// Orthonormal real spherical harmonics $S_\ell^m(\hat{\mathbf{r}})$ for `0 <= l <= l_max`
/// (indexed by `k = m + l` in `0..2*l+1`) and their exact gradients
/// $\nabla_{\mathbf{r}} S_\ell^m(\hat{\mathbf{r}})$ with respect to the raw Cartesian
/// displacement `r_vec`.
///
/// Uses Cartesian solid-harmonic recurrences on $\mathbf{u} = \mathbf{r}/r$, so there is
/// no polar singularity at $x = y = 0$.
pub fn real_spherical_harmonics(
    l_max: usize,
    r_vec: [f64; 3],
) -> (Vec<Vec<f64>>, Vec<Vec<[f64; 3]>>) {
    let r2 = r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2];
    let r = r2.sqrt();
    let inv_r = 1.0 / r;
    let u = [r_vec[0] * inv_r, r_vec[1] * inv_r, r_vec[2] * inv_r];

    let x = Dual3 {
        val: u[0],
        grad: [1.0, 0.0, 0.0],
    };
    let y = Dual3 {
        val: u[1],
        grad: [0.0, 1.0, 0.0],
    };
    let z = Dual3 {
        val: u[2],
        grad: [0.0, 0.0, 1.0],
    };
    let u2 = x.mul(x).add(y.mul(y)).add(z.mul(z));

    let mut solid: Vec<Vec<Dual3>> = (0..=l_max)
        .map(|l| vec![Dual3::constant(0.0); 2 * l + 1])
        .collect();

    let y00 = (1.0 / (4.0 * PI)).sqrt();
    solid[0][0] = Dual3::constant(y00);

    if l_max >= 1 {
        let c1 = (3.0 / (4.0 * PI)).sqrt();
        // m = -1 -> y, m = 0 -> z, m = +1 -> x (matching U^(1) * Y_1).
        solid[1][0] = y.scale(c1);
        solid[1][1] = z.scale(c1);
        solid[1][2] = x.scale(c1);
    }

    for l in 2..=l_max {
        let lf = l as f64;
        // Sectoral: |m| = l.
        let c_sec = ((2.0 * lf + 1.0) / (2.0 * lf)).sqrt();
        let prev_pos = solid[l - 1][2 * (l - 1)];
        let prev_neg = solid[l - 1][0];
        let pos = x.mul(prev_pos).sub(y.mul(prev_neg)).scale(c_sec);
        let neg = y.mul(prev_pos).add(x.mul(prev_neg)).scale(c_sec);
        solid[l][2 * l] = pos;
        solid[l][0] = neg;

        // Sub-sectoral: |m| = l - 1.
        let c_sub = (2.0 * lf + 1.0).sqrt();
        solid[l][2 * l - 1] = z.mul(prev_pos).scale(c_sub);
        solid[l][1] = z.mul(prev_neg).scale(c_sub);

        // Vertical recurrence: 0 <= |m| <= l - 2.
        for mu in 0..=(l - 2) {
            let muf = mu as f64;
            let denom = (lf - muf) * (lf + muf);
            let a = ((2.0 * lf - 1.0) * (2.0 * lf + 1.0) / denom).sqrt();
            let b = ((2.0 * lf + 1.0) * (lf - 1.0 - muf) * (lf - 1.0 + muf)
                / ((2.0 * lf - 3.0) * denom))
                .sqrt();
            let step = |m: isize| {
                let k_prev1 = (m + (l - 1) as isize) as usize;
                let k_prev2 = (m + (l - 2) as isize) as usize;
                z.mul(solid[l - 1][k_prev1])
                    .scale(a)
                    .sub(u2.mul(solid[l - 2][k_prev2]).scale(b))
            };
            if mu == 0 {
                solid[l][l] = step(0);
            } else {
                let m = mu as isize;
                let pos_val = step(m);
                let neg_val = step(-m);
                solid[l][(m + l as isize) as usize] = pos_val;
                solid[l][(-m + l as isize) as usize] = neg_val;
            }
        }
    }

    let mut values = Vec::with_capacity(l_max + 1);
    let mut grads = Vec::with_capacity(l_max + 1);
    for row in &solid {
        let mut vals_l = Vec::with_capacity(row.len());
        let mut grads_l = Vec::with_capacity(row.len());
        for d in row {
            vals_l.push(d.val);
            // Chain rule through u = r / |r|: dS/dr_b = (g_b - (g · u) u_b) / r.
            let dot = d.grad[0] * u[0] + d.grad[1] * u[1] + d.grad[2] * u[2];
            grads_l.push([
                (d.grad[0] - dot * u[0]) * inv_r,
                (d.grad[1] - dot * u[1]) * inv_r,
                (d.grad[2] - dot * u[2]) * inv_r,
            ]);
        }
        values.push(vals_l);
        grads.push(grads_l);
    }
    (values, grads)
}

/// Complex number helper for the exact unitary transform $U^{(\ell)}$.
#[derive(Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    fn scale(self, c: f64) -> Self {
        Self {
            re: self.re * c,
            im: self.im * c,
        }
    }
}

/// Entry `U^(l)_{m_real, m_complex}` of the unitary transform mapping complex Condon–Shortley
/// spherical harmonics to our real spherical harmonics.
fn real_basis_u(m_real: i32, m_complex: i32) -> C64 {
    if m_real == 0 {
        if m_complex == 0 {
            C64::new(1.0, 0.0)
        } else {
            C64::ZERO
        }
    } else if m_real > 0 {
        let sign = if m_real % 2 == 0 { 1.0 } else { -1.0 };
        if m_complex == -m_real {
            C64::new(FRAC_1_SQRT_2, 0.0)
        } else if m_complex == m_real {
            C64::new(sign * FRAC_1_SQRT_2, 0.0)
        } else {
            C64::ZERO
        }
    } else {
        let mu = -m_real;
        let sign = if mu % 2 == 0 { 1.0 } else { -1.0 };
        if m_complex == -mu {
            C64::new(0.0, FRAC_1_SQRT_2)
        } else if m_complex == mu {
            C64::new(0.0, -sign * FRAC_1_SQRT_2)
        } else {
            C64::ZERO
        }
    }
}

/// Sparse real Clebsch–Gordan triples `(k1, k2, k3, coeff)` coupling `l1 ⊗ l2 → l3` in the
/// real spherical-harmonic basis (`k = m + l`).
///
/// Computed from [`weyl_rep::su2::clebsch_gordan`] via the unitary transformation $U^{(\ell)}$.
/// When `l1 + l2 + l3` is odd, the transformed tensor is purely imaginary and is multiplied
/// by `-i`, producing an exact real $SO(3)$ intertwiner (e.g. `1 ⊗ 1 → 1` is the cross product).
pub fn real_clebsch_gordan(l1: usize, l2: usize, l3: usize) -> Vec<(usize, usize, usize, f64)> {
    if l3 < l1.abs_diff(l2) || l3 > l1 + l2 {
        return Vec::new();
    }
    let l1_i = l1 as i32;
    let l2_i = l2 as i32;
    let l3_i = l3 as i32;
    let odd_sum = !(l1 + l2 + l3).is_multiple_of(2);

    // Precompute complex CG table for (m1', m2') -> m3' = m1' + m2'.
    let mut cg_complex = vec![vec![0.0f64; 2 * l2 + 1]; 2 * l1 + 1];
    for m1p in -l1_i..=l1_i {
        for m2p in -l2_i..=l2_i {
            let m3p = m1p + m2p;
            if m3p.abs() <= l3_i {
                let val = clebsch_gordan(
                    (2 * l1) as u32,
                    2 * m1p,
                    (2 * l2) as u32,
                    2 * m2p,
                    (2 * l3) as u32,
                    2 * m3p,
                )
                .to_f64();
                cg_complex[(m1p + l1_i) as usize][(m2p + l2_i) as usize] = val;
            }
        }
    }

    let mut triples = Vec::new();
    for m1 in -l1_i..=l1_i {
        let m1_support: Vec<(i32, C64)> = (-l1_i..=l1_i)
            .filter_map(|mp| {
                let u = real_basis_u(m1, mp).conj();
                (u.re != 0.0 || u.im != 0.0).then_some((mp, u))
            })
            .collect();
        for m2 in -l2_i..=l2_i {
            let m2_support: Vec<(i32, C64)> = (-l2_i..=l2_i)
                .filter_map(|mp| {
                    let u = real_basis_u(m2, mp).conj();
                    (u.re != 0.0 || u.im != 0.0).then_some((mp, u))
                })
                .collect();
            for m3 in -l3_i..=l3_i {
                let mut acc = C64::ZERO;
                for &(m1p, u1) in &m1_support {
                    for &(m2p, u2) in &m2_support {
                        let m3p = m1p + m2p;
                        if m3p.abs() > l3_i {
                            continue;
                        }
                        let cg = cg_complex[(m1p + l1_i) as usize][(m2p + l2_i) as usize];
                        if cg == 0.0 {
                            continue;
                        }
                        let u3 = real_basis_u(m3, m3p);
                        if u3.re == 0.0 && u3.im == 0.0 {
                            continue;
                        }
                        acc = acc.add(u3.mul(u1).mul(u2).scale(cg));
                    }
                }
                let coeff = if odd_sum {
                    debug_assert!(
                        acc.re.abs() < 1e-13,
                        "expected purely imaginary CG: {}",
                        acc.re
                    );
                    acc.im
                } else {
                    debug_assert!(acc.im.abs() < 1e-13, "expected purely real CG: {}", acc.im);
                    acc.re
                };
                if coeff.abs() > 1e-13 {
                    triples.push((
                        (m1 + l1_i) as usize,
                        (m2 + l2_i) as usize,
                        (m3 + l3_i) as usize,
                        coeff,
                    ));
                }
            }
        }
    }
    triples
}

/// Radial and angular basis defining an equivariant message-passing potential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquivariantBasis {
    pub cutoff: f64,
    /// `(η, μ)` of every Gaussian radial basis function multiplied by the cosine cutoff.
    pub radial: Vec<(f64, f64)>,
    /// Maximum angular momentum `L_max` of edge harmonics and hidden node irreps.
    pub l_max: usize,
    /// When `true`, hidden layers include both parities (`±1`) at every `ℓ ≤ l_max`
    /// (allowing pseudovectors like `1e` from `1o ⊗ 1o → 1e` and pseudoscalars `0o`).
    #[serde(default)]
    pub pseudotensors: bool,
}

/// One allowed tensor-product coupling path `(in_irrep, l_edge → out_irrep)`.
#[derive(Debug, Clone)]
pub(crate) struct CouplingPath {
    pub in_irrep: usize,
    pub l_edge: usize,
    pub out_irrep: usize,
    pub cg: Vec<(usize, usize, usize, f64)>,
}

/// Precomputed irrep layout and CG paths for a single message-passing layer.
#[derive(Debug, Clone)]
pub(crate) struct LayerPlan {
    pub in_irreps: Vec<Irrep>,
    pub out_irreps: Vec<Irrep>,
    /// Allowed `(in_irrep, l_edge → out_irrep)` paths.
    pub paths: Vec<CouplingPath>,
    /// Pairs `(in_idx, out_idx)` where `in_irreps[in_idx] == out_irreps[out_idx]`.
    pub self_pairs: Vec<(usize, usize)>,
    /// Indices into `out_irreps` of every non-`0e` irrep (gated by `0e` scalars).
    pub gated_irreps: Vec<usize>,
}

impl EquivariantBasis {
    pub fn check(&self) -> Result<(), NeuralError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.cutoff)
            || self.radial.is_empty()
            || self
                .radial
                .iter()
                .any(|(eta, mu)| !(positive(*eta) && mu.is_finite()))
        {
            return Err(NeuralError::Format(
                "the equivariant basis needs a positive cutoff and radial functions with η > 0"
                    .to_string(),
            ));
        }
        if self.l_max > 6 {
            return Err(NeuralError::Format(
                "l_max above 6 is not supported by the equivariant basis".to_string(),
            ));
        }
        Ok(())
    }

    /// The hidden-layer irrep list; index `0` is always the true scalar `0e`.
    pub fn hidden_irreps(&self) -> Vec<Irrep> {
        let mut out = vec![Irrep::SCALAR];
        if self.pseudotensors {
            out.push(Irrep {
                l: 0,
                parity: Parity::Odd,
            });
        }
        for l in 1..=self.l_max {
            let nat = Parity::natural(l);
            out.push(Irrep { l, parity: nat });
            if self.pseudotensors {
                out.push(Irrep {
                    l,
                    parity: nat.opposite(),
                });
            }
        }
        out
    }

    /// The irrep/CG plan for layer `layer_index` (`0` takes `[0e]`, later layers take
    /// `hidden_irreps()`). It depends only on `l_max`, `pseudotensors` and whether the layer
    /// is the first, so it is built once per process and shared.
    pub(crate) fn layer_plan(&self, layer_index: usize) -> Arc<LayerPlan> {
        type Key = (usize, bool, bool);
        static PLANS: OnceLock<Mutex<HashMap<Key, Arc<LayerPlan>>>> = OnceLock::new();
        let key = (self.l_max, self.pseudotensors, layer_index == 0);
        let plans = PLANS.get_or_init(Mutex::default);
        if let Some(plan) = plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Arc::clone(plan);
        }
        let plan = Arc::new(self.build_layer_plan(layer_index == 0));
        Arc::clone(
            plans
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key)
                .or_insert(plan),
        )
    }

    fn build_layer_plan(&self, first: bool) -> LayerPlan {
        let in_irreps = if first {
            vec![Irrep::SCALAR]
        } else {
            self.hidden_irreps()
        };
        let out_irreps = self.hidden_irreps();
        let mut paths = Vec::new();
        for (a_idx, a) in in_irreps.iter().enumerate() {
            for l_edge in 0..=self.l_max {
                let p_edge = Parity::natural(l_edge);
                let p_out = a.parity * p_edge;
                for (b_idx, b) in out_irreps.iter().enumerate() {
                    if b.parity != p_out || b.l < a.l.abs_diff(l_edge) || b.l > a.l + l_edge {
                        continue;
                    }
                    let cg = real_clebsch_gordan(a.l, l_edge, b.l);
                    if !cg.is_empty() {
                        paths.push(CouplingPath {
                            in_irrep: a_idx,
                            l_edge,
                            out_irrep: b_idx,
                            cg,
                        });
                    }
                }
            }
        }
        let mut self_pairs = Vec::new();
        for (b_idx, b) in out_irreps.iter().enumerate() {
            if let Some(a_idx) = in_irreps.iter().position(|a| a == b) {
                self_pairs.push((a_idx, b_idx));
            }
        }
        let gated_irreps = out_irreps
            .iter()
            .enumerate()
            .filter_map(|(b_idx, b)| (!b.is_scalar()).then_some(b_idx))
            .collect();
        LayerPlan {
            in_irreps,
            out_irreps,
            paths,
            self_pairs,
            gated_irreps,
        }
    }

    /// Cosine cutoff and its derivative.
    fn cut(&self, r: f64) -> (f64, f64) {
        if r >= self.cutoff {
            return (0.0, 0.0);
        }
        let x = PI * (r / self.cutoff);
        (0.5 * (x.cos() + 1.0), -0.5 * PI / self.cutoff * x.sin())
    }

    /// Evaluate all radial basis functions `B_k(r)` and their derivatives `dB_k/dr`.
    fn radial_values(&self, r: f64) -> (Vec<f64>, Vec<f64>) {
        let (cut, d_cut) = self.cut(r);
        let mut vals = Vec::with_capacity(self.radial.len());
        let mut ders = Vec::with_capacity(self.radial.len());
        for &(eta, mu) in &self.radial {
            let diff = r - mu;
            let gauss = (-eta * diff * diff).exp();
            vals.push(gauss * cut);
            ders.push(gauss * (-2.0 * eta * diff * cut + d_cut));
        }
        (vals, ders)
    }

    /// Width of the parameter-independent $O(3)$-invariant domain descriptor per atom.
    pub fn domain_width(&self, species: usize) -> usize {
        species * self.radial.len() * (self.l_max + 1)
    }

    /// Parameter-independent $O(3)$-invariant power-spectrum features for every atom, used by
    /// the committee's `OutOfDomain` gate.
    ///
    /// For each neighbor species `s`, radial function `k`, and angular momentum `l`:
    /// - `l == 0`: $\sum_{j \in s} B_k(r_{ij})$
    /// - `l >= 1`: $\sum_{m} \left(\sum_{j \in s} B_k(r_{ij})\, S_\ell^m(\hat{\mathbf{r}}_{ij})\right)^2$
    pub fn invariants(&self, configuration: &Configuration, species: usize) -> Vec<Vec<f64>> {
        self.invariants_until(configuration, species, crate::Deadline(None))
            .expect("unlimited computation")
    }
    fn invariants_until(
        &self,
        configuration: &Configuration,
        species: usize,
        deadline: crate::Deadline,
    ) -> Result<Vec<Vec<f64>>, NeuralError> {
        let atoms = configuration.atoms();
        let n_rad = self.radial.len();
        let n_l = self.l_max + 1;
        let width = self.domain_width(species);
        let mut out = vec![vec![0.0; width]; atoms];

        for i in 0..atoms {
            deadline.check()?;
            // Accumulate complex-free real spherical expansion per (s, k, l, m).
            let mut acc: Vec<Vec<Vec<Vec<f64>>>> = (0..species)
                .map(|_| {
                    (0..n_rad)
                        .map(|_| (0..n_l).map(|l| vec![0.0; 2 * l + 1]).collect())
                        .collect()
                })
                .collect();
            for j in 0..atoms {
                if i == j {
                    continue;
                }
                let dv = [
                    configuration.positions[j][0] - configuration.positions[i][0],
                    configuration.positions[j][1] - configuration.positions[i][1],
                    configuration.positions[j][2] - configuration.positions[i][2],
                ];
                let r = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                if r == 0.0 || r >= self.cutoff {
                    continue;
                }
                let s = configuration.species[j];
                let (rad, _) = self.radial_values(r);
                let (sh, _) = real_spherical_harmonics(self.l_max, dv);
                for (k, &b_k) in rad.iter().enumerate() {
                    acc[s][k][0][0] += b_k;
                    for l in 1..n_l {
                        for (m, &y) in sh[l].iter().enumerate() {
                            acc[s][k][l][m] += b_k * y;
                        }
                    }
                }
            }
            let row = &mut out[i];
            for (s, acc_s) in acc.iter().enumerate() {
                for (k, acc_sk) in acc_s.iter().enumerate() {
                    let base = (s * n_rad + k) * n_l;
                    row[base] = acc_sk[0][0];
                    for (l, comp) in acc_sk.iter().enumerate().skip(1) {
                        row[base + l] = comp.iter().map(|v| v * v).sum();
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Parameters of one $O(3)$-equivariant message-passing layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageLayer {
    /// Radial linear weights per allowed CG path: `[path][channel][radial_k]`.
    pub radial_weights: Vec<Vec<Vec<f64>>>,
    /// Equivariant channel mixing per output irrep: `[out_irrep][out_c][in_c]`.
    pub mix_weights: Vec<Vec<Vec<f64>>>,
    /// Species-conditioned self-connection for output irreps present in `in_irreps`:
    /// `[species][self_pair_idx][out_c][in_c]`.
    pub self_weights: Vec<Vec<Vec<Vec<f64>>>>,
    /// Per-species bias for the `0e` scalar output channel: `[species][out_c]`.
    pub scalar_bias: Vec<Vec<f64>>,
    /// Scalar gate linear weights mapping `0e` pre-activations to gates for every non-`0e`
    /// irrep: `[gated_idx][out_c][in_c]`.
    pub gate_weights: Vec<Vec<Vec<f64>>>,
    /// Scalar gate bias for every non-`0e` irrep: `[gated_idx][out_c]`.
    pub gate_bias: Vec<Vec<f64>>,
}

impl MessageLayer {
    fn check(
        &self,
        plan: &LayerPlan,
        species: usize,
        channels: usize,
        n_radial: usize,
    ) -> Result<(), NeuralError> {
        let bad = |why: &str| Err(NeuralError::Format(format!("an equivariant layer {why}")));
        fn all_finite(mut it: impl Iterator<Item = f64>) -> bool {
            it.all(f64::is_finite)
        }

        if self.radial_weights.len() != plan.paths.len()
            || self
                .radial_weights
                .iter()
                .any(|p| p.len() != channels || p.iter().any(|c| c.len() != n_radial))
        {
            return bad("has radial_weights of the wrong shape");
        }
        if !all_finite(self.radial_weights.iter().flatten().flatten().copied()) {
            return bad("has a non-finite radial weight");
        }
        if self.mix_weights.len() != plan.out_irreps.len()
            || self
                .mix_weights
                .iter()
                .any(|m| m.len() != channels || m.iter().any(|row| row.len() != channels))
        {
            return bad("has mix_weights of the wrong shape");
        }
        if !all_finite(self.mix_weights.iter().flatten().flatten().copied()) {
            return bad("has a non-finite mix weight");
        }
        if self.self_weights.len() != species
            || self.self_weights.iter().any(|by_s| {
                by_s.len() != plan.self_pairs.len()
                    || by_s
                        .iter()
                        .any(|m| m.len() != channels || m.iter().any(|row| row.len() != channels))
            })
        {
            return bad("has self_weights of the wrong shape");
        }
        if !all_finite(
            self.self_weights
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .copied(),
        ) {
            return bad("has a non-finite self weight");
        }
        if self.scalar_bias.len() != species || self.scalar_bias.iter().any(|b| b.len() != channels)
        {
            return bad("has scalar_bias of the wrong shape");
        }
        if !all_finite(self.scalar_bias.iter().flatten().copied()) {
            return bad("has a non-finite scalar bias");
        }
        let n_gated = plan.gated_irreps.len();
        if self.gate_weights.len() != n_gated
            || self
                .gate_weights
                .iter()
                .any(|m| m.len() != channels || m.iter().any(|row| row.len() != channels))
        {
            return bad("has gate_weights of the wrong shape");
        }
        if !all_finite(self.gate_weights.iter().flatten().flatten().copied()) {
            return bad("has a non-finite gate weight");
        }
        if self.gate_bias.len() != n_gated || self.gate_bias.iter().any(|b| b.len() != channels) {
            return bad("has gate_bias of the wrong shape");
        }
        if !all_finite(self.gate_bias.iter().flatten().copied()) {
            return bad("has a non-finite gate bias");
        }
        Ok(())
    }

    fn parameter_count(&self) -> usize {
        self.radial_weights
            .iter()
            .flatten()
            .map(Vec::len)
            .sum::<usize>()
            + self
                .mix_weights
                .iter()
                .flatten()
                .map(Vec::len)
                .sum::<usize>()
            + self
                .self_weights
                .iter()
                .flatten()
                .flatten()
                .map(Vec::len)
                .sum::<usize>()
            + self.scalar_bias.iter().map(Vec::len).sum::<usize>()
            + self
                .gate_weights
                .iter()
                .flatten()
                .map(Vec::len)
                .sum::<usize>()
            + self.gate_bias.iter().map(Vec::len).sum::<usize>()
    }

    fn push_parameters(&self, out: &mut Vec<f64>) {
        out.extend(self.radial_weights.iter().flatten().flatten().copied());
        out.extend(self.mix_weights.iter().flatten().flatten().copied());
        out.extend(
            self.self_weights
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .copied(),
        );
        out.extend(self.scalar_bias.iter().flatten().copied());
        out.extend(self.gate_weights.iter().flatten().flatten().copied());
        out.extend(self.gate_bias.iter().flatten().copied());
    }

    fn load_parameters(&mut self, values: &[f64], at: &mut usize) {
        for x in self.radial_weights.iter_mut().flatten().flatten() {
            *x = values[*at];
            *at += 1;
        }
        for x in self.mix_weights.iter_mut().flatten().flatten() {
            *x = values[*at];
            *at += 1;
        }
        for x in self.self_weights.iter_mut().flatten().flatten().flatten() {
            *x = values[*at];
            *at += 1;
        }
        for x in self.scalar_bias.iter_mut().flatten() {
            *x = values[*at];
            *at += 1;
        }
        for x in self.gate_weights.iter_mut().flatten().flatten() {
            *x = values[*at];
            *at += 1;
        }
        for x in self.gate_bias.iter_mut().flatten() {
            *x = values[*at];
            *at += 1;
        }
    }
}

/// One $O(3)$-equivariant message-passing neural potential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquivariantNetwork {
    pub activation: Activation,
    pub channels: usize,
    /// Initial `0e` embedding per species: `[species][channel]`.
    pub species_embedding: Vec<Vec<f64>>,
    /// Message-passing interaction layers (at least one).
    pub layers: Vec<MessageLayer>,
    /// Per-species readout MLP mapping the final `O(3)`-invariant vector to atomic energy.
    pub readout: Vec<Network>,
}

/// Directed neighbor edge with precomputed radial basis, spherical harmonics, and their
/// derivatives in the displacement `r_vec = r_src - r_dst`.
#[path = "equivariant_gpu.rs"]
mod gpu;
pub(crate) struct Edge {
    src: usize,
    dst: usize,
    unit: [f64; 3],
    pub(crate) radial: Vec<f64>,
    pub(crate) d_radial: Vec<f64>,
    sh: Vec<Vec<f64>>,
    d_sh: Vec<Vec<[f64; 3]>>,
}

impl EquivariantBasis {
    pub(crate) fn edges(
        &self,
        configuration: &Configuration,
        deadline: crate::Deadline,
    ) -> Result<Vec<Edge>, NeuralError> {
        let atoms = configuration.atoms();
        // Build directed edge list within cutoff.
        let mut edges = Vec::new();
        for dst in 0..atoms {
            deadline.check()?;
            for src in 0..atoms {
                if src == dst {
                    continue;
                }
                let dv = [
                    configuration.positions[src][0] - configuration.positions[dst][0],
                    configuration.positions[src][1] - configuration.positions[dst][1],
                    configuration.positions[src][2] - configuration.positions[dst][2],
                ];
                let r = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                if r == 0.0 || r >= self.cutoff {
                    continue;
                }
                let inv_r = 1.0 / r;
                let (radial, d_radial) = self.radial_values(r);
                let (sh, d_sh) = real_spherical_harmonics(self.l_max, dv);
                edges.push(Edge {
                    src,
                    dst,
                    unit: [dv[0] * inv_r, dv[1] * inv_r, dv[2] * inv_r],
                    radial,
                    d_radial,
                    sh,
                    d_sh,
                });
            }
        }

        Ok(edges)
    }
}
/// Atom-major dense storage; each irreducible block has its own magnetic width.
struct Features<T> {
    data: Vec<T>,
    offsets: Vec<usize>,
    dims: Vec<usize>,
    stride: usize,
}
impl<T: Clone> Features<T> {
    fn new(atoms: usize, irreps: &[Irrep], channels: usize, initial: T) -> Self {
        let dims: Vec<_> = irreps.iter().map(|ir| ir.dim()).collect();
        let mut stride = 0;
        let offsets = dims
            .iter()
            .map(|&d| {
                let offset = stride;
                stride += d * channels;
                offset
            })
            .collect();
        Self {
            data: vec![initial; stride * atoms],
            offsets,
            dims,
            stride,
        }
    }
    fn offset(&self, atom: usize, ir: usize, c: usize) -> usize {
        atom * self.stride + self.offsets[ir] + c * self.dims[ir]
    }
}
impl<T: Clone> std::ops::Index<(usize, usize, usize)> for Features<T> {
    type Output = [T];
    fn index(&self, (i, b, c): (usize, usize, usize)) -> &[T] {
        let at = self.offset(i, b, c);
        &self.data[at..at + self.dims[b]]
    }
}
impl<T: Clone> std::ops::IndexMut<(usize, usize, usize)> for Features<T> {
    fn index_mut(&mut self, (i, b, c): (usize, usize, usize)) -> &mut [T] {
        let at = self.offset(i, b, c);
        &mut self.data[at..at + self.dims[b]]
    }
}
type NodeFeatures = Features<f64>;
fn zeros_features(atoms: usize, irreps: &[Irrep], channels: usize) -> NodeFeatures {
    Features::new(atoms, irreps, channels, 0.)
}
struct LayerCache {
    h_in: NodeFeatures,
    msg: NodeFeatures,
    pre: NodeFeatures,
    gate_sig: Vec<Vec<Vec<f64>>>,
}

impl EquivariantNetwork {
    pub fn check(&self, basis: &EquivariantBasis, species: usize) -> Result<(), NeuralError> {
        let bad = |why: &str| Err(NeuralError::Format(format!("an equivariant network {why}")));
        if self.channels == 0 || self.layers.is_empty() {
            return bad("needs positive channels and at least one layer");
        }
        if self.species_embedding.len() != species
            || self
                .species_embedding
                .iter()
                .any(|e| e.len() != self.channels || e.iter().any(|x| !x.is_finite()))
        {
            return bad("has an invalid species_embedding");
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            let plan = basis.layer_plan(idx);
            layer.check(&plan, species, self.channels, basis.radial.len())?;
        }
        let readout_inputs = basis.hidden_irreps().len() * self.channels;
        if self.readout.len() != species {
            return bad("does not have one readout network per species");
        }
        for net in &self.readout {
            net.check(readout_inputs)?;
        }
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.species_embedding.iter().map(Vec::len).sum::<usize>()
            + self
                .layers
                .iter()
                .map(MessageLayer::parameter_count)
                .sum::<usize>()
            + self
                .readout
                .iter()
                .map(|n| n.parameters().len())
                .sum::<usize>()
    }

    /// All trainable parameters in deterministic order.
    pub fn parameters(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.parameter_count());
        out.extend(self.species_embedding.iter().flatten().copied());
        for layer in &self.layers {
            layer.push_parameters(&mut out);
        }
        for net in &self.readout {
            out.extend(net.parameters());
        }
        out
    }

    pub fn set_parameters(&mut self, values: &[f64]) {
        let mut at = 0;
        for x in self.species_embedding.iter_mut().flatten() {
            *x = values[at];
            at += 1;
        }
        for layer in &mut self.layers {
            layer.load_parameters(values, &mut at);
        }
        for net in &mut self.readout {
            let count = net.parameters().len();
            net.set_parameters(&values[at..at + count]);
            at += count;
        }
    }

    /// Evaluate energy, exact analytical forces (`−∂E/∂r`), and optionally parameter gradients
    /// in the order of [`Self::parameters`].
    pub fn evaluate_with_gradients(
        &self,
        basis: &EquivariantBasis,
        configuration: &Configuration,
        need_params: bool,
    ) -> (f64, Vec<[f64; 3]>, Vec<f64>) {
        self.evaluate_until(basis, configuration, need_params, crate::Deadline(None))
            .expect("unlimited computation")
    }
    fn evaluate_until(
        &self,
        basis: &EquivariantBasis,
        configuration: &Configuration,
        need_params: bool,
        deadline: crate::Deadline,
    ) -> GradientResult {
        let edges = basis.edges(configuration, deadline)?;
        if let Some(pred) = self.gpu_prediction(basis, configuration, &edges, need_params, deadline)
        {
            deadline.check()?;
            return Ok(pred);
        }
        self.evaluate_edges(basis, configuration, &edges, need_params, true, deadline)
    }
    pub(crate) fn evaluate_edges(
        &self,
        basis: &EquivariantBasis,
        configuration: &Configuration,
        edges: &[Edge],
        need_params: bool,
        forces_needed: bool,
        deadline: crate::Deadline,
    ) -> GradientResult {
        self.evaluate_projected(
            basis,
            configuration,
            edges,
            need_params,
            forces_needed,
            deadline,
            |_, _, _, _| None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_projected(
        &self,
        basis: &EquivariantBasis,
        configuration: &Configuration,
        edges: &[Edge],
        need_params: bool,
        forces_needed: bool,
        deadline: crate::Deadline,
        radial: impl Fn(usize, usize, usize, usize) -> Option<(f64, f64)>,
    ) -> GradientResult {
        let atoms = configuration.atoms();
        let species = self.species_embedding.len();
        let channels = self.channels;
        let n_rad = basis.radial.len();

        // Layer 0 input: species scalar embedding (0e).
        let mut h = zeros_features(atoms, &[Irrep::SCALAR], channels);
        for i in 0..atoms {
            deadline.check()?;
            let s = configuration.species[i];
            for c in 0..channels {
                h[(i, 0, c)][0] = self.species_embedding[s][c];
            }
        }

        let plans: Vec<Arc<LayerPlan>> = (0..self.layers.len())
            .map(|idx| basis.layer_plan(idx))
            .collect();
        let mut caches = Vec::with_capacity(self.layers.len());

        // Forward through all message-passing layers.
        for (layer_idx, (layer, plan)) in self.layers.iter().zip(&plans).enumerate() {
            let mut msg = zeros_features(atoms, &plan.out_irreps, channels);
            for (edge_idx, edge) in edges.iter().enumerate() {
                deadline.check()?;
                for (p_idx, path) in plan.paths.iter().enumerate() {
                    let w_rad = &layer.radial_weights[p_idx];
                    let sh_l = &edge.sh[path.l_edge];
                    for c in 0..channels {
                        let w_c = radial(layer_idx, edge_idx, p_idx, c)
                            .map(|v| v.0)
                            .unwrap_or_else(|| {
                                w_rad[c].iter().zip(&edge.radial).map(|(w, b)| w * b).sum()
                            });
                        if w_c == 0.0 {
                            continue;
                        }
                        let h_c = &h[(edge.src, path.in_irrep, c)];
                        let m_c = &mut msg[(edge.dst, path.out_irrep, c)];
                        for &(k1, k2, k3, gamma) in &path.cg {
                            m_c[k3] += w_c * gamma * h_c[k1] * sh_l[k2];
                        }
                    }
                }
            }

            let mut pre = zeros_features(atoms, &plan.out_irreps, channels);
            let mut gate_sig = vec![vec![vec![0.0; channels]; plan.gated_irreps.len()]; atoms];
            let mut h_next = zeros_features(atoms, &plan.out_irreps, channels);

            for i in 0..atoms {
                deadline.check()?;
                let s = configuration.species[i];
                // Equivariant channel mixing.
                for (b_idx, ir) in plan.out_irreps.iter().enumerate() {
                    let dim = ir.dim();
                    for co in 0..channels {
                        for ci in 0..channels {
                            let w = layer.mix_weights[b_idx][co][ci];
                            for m in 0..dim {
                                pre[(i, b_idx, co)][m] += w * msg[(i, b_idx, ci)][m];
                            }
                        }
                    }
                }
                // Species-conditioned self-connection.
                for (sp_idx, &(a_idx, b_idx)) in plan.self_pairs.iter().enumerate() {
                    let dim = plan.out_irreps[b_idx].dim();
                    for co in 0..channels {
                        for ci in 0..channels {
                            let w = layer.self_weights[s][sp_idx][co][ci];
                            for m in 0..dim {
                                pre[(i, b_idx, co)][m] += w * h[(i, a_idx, ci)][m];
                            }
                        }
                    }
                }
                // Scalar bias (0e only, index 0).
                for co in 0..channels {
                    pre[(i, 0, co)][0] += layer.scalar_bias[s][co];
                }
                // Nonlinearity on 0e.
                for co in 0..channels {
                    h_next[(i, 0, co)][0] = self.activation.value(pre[(i, 0, co)][0]);
                }
                // Scalar-gated nonlinearity on every non-0e irrep.
                for (g_idx, &b_idx) in plan.gated_irreps.iter().enumerate() {
                    let dim = plan.out_irreps[b_idx].dim();
                    for co in 0..channels {
                        let mut gp = layer.gate_bias[g_idx][co];
                        for ci in 0..channels {
                            gp += layer.gate_weights[g_idx][co][ci] * pre[(i, 0, ci)][0];
                        }
                        let sig = Activation::sigmoid(gp);
                        gate_sig[i][g_idx][co] = sig;
                        for m in 0..dim {
                            h_next[(i, b_idx, co)][m] = sig * pre[(i, b_idx, co)][m];
                        }
                    }
                }
            }

            if need_params || forces_needed {
                caches.push(LayerCache {
                    h_in: h,
                    msg,
                    pre,
                    gate_sig,
                });
            }
            h = h_next;
        }

        // O(3)-invariant readout -> per-species MLP -> total energy.
        let final_irreps = basis.hidden_irreps();
        let inv_width = final_irreps.len() * channels;
        let mut energy = 0.0;
        let mut dh = zeros_features(atoms, &final_irreps, channels);
        let mut d_readout: Vec<Vec<f64>> = if need_params {
            self.readout
                .iter()
                .map(|net| vec![0.0; net.parameters().len()])
                .collect()
        } else {
            Vec::new()
        };

        for i in 0..atoms {
            deadline.check()?;
            let mut phi = Vec::with_capacity(inv_width);
            for (b_idx, ir) in final_irreps.iter().enumerate() {
                let block = (0..channels).map(|c| &h[(i, b_idx, c)]);
                if ir.is_scalar() {
                    phi.extend(block.map(|comp| comp[0]));
                } else {
                    phi.extend(block.map(|comp| comp.iter().map(|v| v * v).sum::<f64>()));
                }
            }
            let s = configuration.species[i];
            if !need_params && !forces_needed {
                energy += self.readout[s].value(&phi);
                continue;
            }
            let (e_i, d_phi, d_net) =
                self.readout[s].gradients_until(&phi, need_params, deadline)?;
            energy += e_i;
            if need_params {
                for (acc, g) in d_readout[s].iter_mut().zip(&d_net) {
                    *acc += g;
                }
            }
            let mut offset = 0;
            for (b_idx, ir) in final_irreps.iter().enumerate() {
                if ir.is_scalar() {
                    for c in 0..channels {
                        dh[(i, b_idx, c)][0] = d_phi[offset + c];
                    }
                } else {
                    let dim = ir.dim();
                    for c in 0..channels {
                        let scale = 2.0 * d_phi[offset + c];
                        for m in 0..dim {
                            dh[(i, b_idx, c)][m] = scale * h[(i, b_idx, c)][m];
                        }
                    }
                }
                offset += channels;
            }
        }

        if !need_params && !forces_needed {
            return Ok((energy, Vec::new(), Vec::new()));
        }
        // Backward through message-passing layers in reverse.
        let mut forces = vec![[0.0; 3]; atoms];
        let mut d_layers: Vec<MessageLayer> = if need_params {
            self.layers
                .iter()
                .zip(&plans)
                .map(|(_, plan)| MessageLayer {
                    radial_weights: vec![vec![vec![0.0; n_rad]; channels]; plan.paths.len()],
                    mix_weights: vec![vec![vec![0.0; channels]; channels]; plan.out_irreps.len()],
                    self_weights: vec![
                        vec![
                            vec![vec![0.0; channels]; channels];
                            plan.self_pairs.len()
                        ];
                        species
                    ],
                    scalar_bias: vec![vec![0.0; channels]; species],
                    gate_weights: vec![
                        vec![vec![0.0; channels]; channels];
                        plan.gated_irreps.len()
                    ],
                    gate_bias: vec![vec![0.0; channels]; plan.gated_irreps.len()],
                })
                .collect()
        } else {
            Vec::new()
        };

        for layer_idx in (0..self.layers.len()).rev() {
            let layer = &self.layers[layer_idx];
            let plan = &plans[layer_idx];
            let cache = &caches[layer_idx];

            let mut d_pre = zeros_features(atoms, &plan.out_irreps, channels);
            let mut d_msg = zeros_features(atoms, &plan.out_irreps, channels);
            let mut dh_in = zeros_features(atoms, &plan.in_irreps, channels);

            for i in 0..atoms {
                deadline.check()?;
                let s = configuration.species[i];
                // Backward through 0e activation.
                for co in 0..channels {
                    d_pre[(i, 0, co)][0] =
                        self.activation.derivative(cache.pre[(i, 0, co)][0]) * dh[(i, 0, co)][0];
                }
                // Backward through gated nonlinearities + gate linear projections.
                for (g_idx, &b_idx) in plan.gated_irreps.iter().enumerate() {
                    let dim = plan.out_irreps[b_idx].dim();
                    for co in 0..channels {
                        let sig = cache.gate_sig[i][g_idx][co];
                        let mut dot = 0.0;
                        for m in 0..dim {
                            d_pre[(i, b_idx, co)][m] = sig * dh[(i, b_idx, co)][m];
                            dot += cache.pre[(i, b_idx, co)][m] * dh[(i, b_idx, co)][m];
                        }
                        let d_gp = sig * (1.0 - sig) * dot;
                        if need_params {
                            d_layers[layer_idx].gate_bias[g_idx][co] += d_gp;
                            for ci in 0..channels {
                                d_layers[layer_idx].gate_weights[g_idx][co][ci] +=
                                    d_gp * cache.pre[(i, 0, ci)][0];
                            }
                        }
                        for ci in 0..channels {
                            d_pre[(i, 0, ci)][0] += layer.gate_weights[g_idx][co][ci] * d_gp;
                        }
                    }
                }
                // Backward through scalar bias.
                if need_params {
                    for co in 0..channels {
                        d_layers[layer_idx].scalar_bias[s][co] += d_pre[(i, 0, co)][0];
                    }
                }
                // Backward through species-conditioned self-connection.
                for (sp_idx, &(a_idx, b_idx)) in plan.self_pairs.iter().enumerate() {
                    let dim = plan.out_irreps[b_idx].dim();
                    for co in 0..channels {
                        for ci in 0..channels {
                            let w = layer.self_weights[s][sp_idx][co][ci];
                            let mut acc_w = 0.0;
                            for m in 0..dim {
                                let dp = d_pre[(i, b_idx, co)][m];
                                dh_in[(i, a_idx, ci)][m] += w * dp;
                                acc_w += dp * cache.h_in[(i, a_idx, ci)][m];
                            }
                            if need_params {
                                d_layers[layer_idx].self_weights[s][sp_idx][co][ci] += acc_w;
                            }
                        }
                    }
                }
                // Backward through equivariant channel mixing.
                for (b_idx, ir) in plan.out_irreps.iter().enumerate() {
                    let dim = ir.dim();
                    for co in 0..channels {
                        for ci in 0..channels {
                            let w = layer.mix_weights[b_idx][co][ci];
                            let mut acc_w = 0.0;
                            for m in 0..dim {
                                let dp = d_pre[(i, b_idx, co)][m];
                                d_msg[(i, b_idx, ci)][m] += w * dp;
                                acc_w += dp * cache.msg[(i, b_idx, ci)][m];
                            }
                            if need_params {
                                d_layers[layer_idx].mix_weights[b_idx][co][ci] += acc_w;
                            }
                        }
                    }
                }
            }

            // Backward through edge message aggregation -> dh_in, d_radial_weights, forces.
            for (edge_idx, edge) in edges.iter().enumerate() {
                deadline.check()?;
                let mut d_r_edge = 0.0;
                let mut d_sh_edge: Vec<Vec<f64>> = if forces_needed {
                    (0..=basis.l_max).map(|l| vec![0.; 2 * l + 1]).collect()
                } else {
                    Vec::new()
                };

                for (p_idx, path) in plan.paths.iter().enumerate() {
                    let w_rad = &layer.radial_weights[p_idx];
                    let sh_l = &edge.sh[path.l_edge];
                    for c in 0..channels {
                        let (w_c, dw_dr_c) =
                            radial(layer_idx, edge_idx, p_idx, c).unwrap_or_else(|| {
                                let mut w_c = 0.0;
                                let mut dw_dr_c = 0.0;
                                for k in 0..n_rad {
                                    let wk = w_rad[c][k];
                                    w_c += wk * edge.radial[k];
                                    if forces_needed {
                                        dw_dr_c += wk * edge.d_radial[k];
                                    }
                                }
                                (w_c, dw_dr_c)
                            });
                        let mut d_w_c = 0.0;
                        for &(k1, k2, k3, gamma) in &path.cg {
                            let adj = d_msg[(edge.dst, path.out_irrep, c)][k3];
                            if adj == 0.0 {
                                continue;
                            }
                            let h_val = cache.h_in[(edge.src, path.in_irrep, c)][k1];
                            let y_val = sh_l[k2];
                            let ag = adj * gamma;
                            d_w_c += ag * h_val * y_val;
                            dh_in[(edge.src, path.in_irrep, c)][k1] += ag * w_c * y_val;
                            if forces_needed {
                                d_sh_edge[path.l_edge][k2] += ag * w_c * h_val;
                            }
                        }
                        if d_w_c != 0.0 {
                            d_r_edge += d_w_c * dw_dr_c;
                            if need_params {
                                for k in 0..n_rad {
                                    d_layers[layer_idx].radial_weights[p_idx][c][k] +=
                                        d_w_c * edge.radial[k];
                                }
                            }
                        }
                    }
                }

                // Coordinate gradient g_e = dE / d(r_src - r_dst); force F = -dE/dr.
                if !forces_needed {
                    continue;
                }
                for axis in 0..3 {
                    let mut g = d_r_edge * edge.unit[axis];
                    for l in 0..=basis.l_max {
                        for m in 0..(2 * l + 1) {
                            g += d_sh_edge[l][m] * edge.d_sh[l][m][axis];
                        }
                    }
                    forces[edge.src][axis] -= g;
                    forces[edge.dst][axis] += g;
                }
            }

            dh = dh_in;
        }

        let mut param_grads = Vec::new();
        if need_params {
            let mut d_emb = vec![vec![0.0; channels]; species];
            for i in 0..atoms {
                deadline.check()?;
                let s = configuration.species[i];
                for c in 0..channels {
                    d_emb[s][c] += dh[(i, 0, c)][0];
                }
            }
            param_grads.reserve(self.parameter_count());
            param_grads.extend(d_emb.into_iter().flatten());
            for dl in &d_layers {
                dl.push_parameters(&mut param_grads);
            }
            for dn in d_readout {
                param_grads.extend(dn);
            }
        }

        Ok((energy, forces, param_grads))
    }
}

/// A committee of independently fitted $O(3)$-equivariant message-passing networks sharing
/// one basis and domain table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquivariantCommittee {
    pub name: String,
    pub species: Vec<String>,
    pub basis: EquivariantBasis,
    /// Per-species training ranges of `basis.invariants` for `OutOfDomain` gating.
    pub ranges: Vec<Vec<(f64, f64)>>,
    pub members: Vec<EquivariantNetwork>,
}

impl EquivariantCommittee {
    pub fn check(&self) -> Result<(), NeuralError> {
        let bad = |why: String| Err(NeuralError::Format(why));
        if self.species.is_empty() {
            return bad("an equivariant committee needs at least one species".to_string());
        }
        if self.members.is_empty() {
            return bad("a committee needs at least one member".to_string());
        }
        self.basis.check()?;
        let width = self.basis.domain_width(self.species.len());
        if self.ranges.len() != self.species.len()
            || self.ranges.iter().any(|r| {
                r.len() != width
                    || r.iter()
                        .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
            })
        {
            return bad(format!(
                "expected {} ranges of {width} invariant components",
                self.species.len()
            ));
        }
        for member in &self.members {
            member.check(&self.basis, self.species.len())?;
        }
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.members
            .iter()
            .map(EquivariantNetwork::parameter_count)
            .sum()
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

    /// The first $O(3)$-invariant domain component outside its training range by more than
    /// `margin` range widths: `(atom, component, value, low, high)`.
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
        let invs = self
            .basis
            .invariants_until(configuration, self.species.len(), deadline)
            .ok()?;
        for (atom, inv) in invs.iter().enumerate() {
            for (component, (x, (lo, hi))) in inv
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

    /// The committee's mean energy and forces with the population variance across members.
    pub fn predict(&self, configuration: &Configuration) -> Result<Prediction, NeuralError> {
        self.predict_until(configuration, crate::Deadline(None))
    }

    pub(super) fn predict_until(
        &self,
        configuration: &Configuration,
        deadline: crate::Deadline,
    ) -> Result<Prediction, NeuralError> {
        self.validate(configuration, deadline)?;
        let results: Vec<(f64, Vec<[f64; 3]>)> = self
            .members
            .iter()
            .map(|m| {
                let (e, f, _) = m.evaluate_until(&self.basis, configuration, false, deadline)?;
                Ok((e, f))
            })
            .collect::<Result<_, NeuralError>>()?;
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
