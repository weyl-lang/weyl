//! Solver-facing affine SDP evaluation with numerical PSD diagnostics.

use crate::{FfiError, Kernels};
use serde::Serialize;
use weyl_tir::{TirKernel, sdp::ObjectiveSense};

#[derive(Debug, Serialize)]
pub struct EvaluatedBlock {
    pub name: String,
    pub dimension: usize,
    pub matrix: Vec<f64>,
    pub eigenvalues: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct SdpEvaluation {
    pub objective: f64,
    pub sense: ObjectiveSense,
    pub blocks: Vec<EvaluatedBlock>,
    /// The source program's error tag, retained through numerical evaluation.
    pub source_error: weyl_types::Err,
}

fn error(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "sdp",
        message: message.into(),
    }
}

pub(crate) fn evaluate_output(
    kernel: &TirKernel,
    output: Vec<f64>,
    backend: &str,
) -> Result<SdpEvaluation, FfiError> {
    let TirKernel::AffineMap(map) = kernel else {
        return Err(error("an SDP affine kernel is required"));
    };
    map.validate().map_err(error)?;
    let layout = map
        .sdp
        .as_ref()
        .ok_or_else(|| error("kernel has no SDP block layout"))?;
    if output.len() != map.outputs.len() || output.iter().any(|x| !x.is_finite()) {
        return Err(error("SDP output has the wrong length or nonfinite values"));
    }
    let solver = crate::dense::solver(backend)?;
    let blocks = layout
        .blocks
        .iter()
        .map(|block| {
            let matrix =
                output[block.offset..block.offset + block.dimension * block.dimension].to_vec();
            let eigenvalues = solver.eigenvalues(block.dimension, &matrix)?;
            Ok(EvaluatedBlock {
                name: block.name.clone(),
                dimension: block.dimension,
                matrix,
                eigenvalues,
            })
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    Ok(SdpEvaluation {
        objective: output[0],
        sense: layout.sense,
        blocks,
        source_error: map.err.clone(),
    })
}

impl Kernels {
    pub fn sdp(
        &self,
        index: usize,
        input: &[f64],
        backend: &str,
    ) -> Result<SdpEvaluation, FfiError> {
        if input.iter().any(|x| !x.is_finite()) {
            return Err(error("SDP variables must be finite"));
        }
        evaluate_output(self.get(index)?, self.apply(index, input)?, backend)
    }
}

#[cfg(feature = "native")]
impl crate::native::NativeKernels {
    pub fn sdp(
        &self,
        index: usize,
        input: &[f64],
        backend: &str,
    ) -> Result<SdpEvaluation, FfiError> {
        if input.iter().any(|x| !x.is_finite()) {
            return Err(error("SDP variables must be finite"));
        }
        evaluate_output(
            &self.export(index)?.kernel,
            self.call(index, input)?,
            backend,
        )
    }
}

/// How an SDP solve ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SdpStatus {
    /// Primal and dual feasible to the tolerance with a relative gap below it.
    Optimal,
    /// The external solver stopped near, but not at, the requested accuracy.
    Inaccurate,
    /// No variables make every block PSD: `dual` holds the Farkas certificate, a PSD
    /// `Z` with `Tr(G_i Z) ≈ 0` for every variable and `Tr(G_0 Z) < 0`.
    PrimalInfeasible,
    /// The objective is unbounded along a ray: `variables` point along `d` with
    /// `Σ d_i G_i ⪰ 0` improving the objective.
    Unbounded,
    /// The iteration limit was reached first.
    IterationLimit,
    /// The steps became too short to make progress.
    Stalled,
}

/// One block at the returned point.
#[derive(Debug, Clone, Serialize)]
pub struct SolvedBlock {
    pub name: String,
    pub dimension: usize,
    /// `F(x) = G_0 + Σ x_i G_i`, row-major.
    pub slack: Vec<f64>,
    pub slack_eigenvalues: Vec<f64>,
    /// The dual matrix `Z ⪰ 0`, row-major (see [`SdpSolution`]).
    pub dual: Vec<f64>,
}

/// A numerical SDP solution. Writing the problem as `minimize s·(c_0 + c·x)` subject
/// to `F_b(x) = G_{0,b} + Σ x_i G_{i,b} ⪰ 0` (`s = 1` to minimize, `-1` to maximize),
/// the dual matrices satisfy `Σ_b Tr(G_{i,b} Z_b) = s c_i`, and the dual bound is
/// `c_0 − s Σ_b Tr(G_{0,b} Z_b)`. Every number is a floating-point estimate: the
/// result carries the source's error tag and is never an exact value.
#[derive(Debug, Clone, Serialize)]
pub struct SdpSolution {
    pub solver: String,
    pub status: SdpStatus,
    pub sense: ObjectiveSense,
    /// The objective at `variables`, in the problem's own sense, with its constant.
    pub objective: f64,
    /// The bound from the dual matrices, in the same sense.
    pub dual_objective: f64,
    pub variables: Vec<f64>,
    pub blocks: Vec<SolvedBlock>,
    /// `|objective − dual_objective| / (1 + |objective| + |dual_objective|)`.
    pub relative_gap: f64,
    /// The most negative slack eigenvalue (zero when every block is PSD), relative to
    /// `1 + max ‖G_0‖`.
    pub primal_infeasibility: f64,
    /// `‖(Tr(G_i Z) − s c_i)_i‖ / (1 + ‖c‖)`.
    pub dual_infeasibility: f64,
    pub iterations: usize,
    pub source_error: weyl_types::Err,
}

/// Settings of [`solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdpOptions {
    /// The relative gap and infeasibilities to reach.
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl Default for SdpOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iterations: 200,
        }
    }
}

/// A block-diagonal symmetric matrix, one row-major square per block.
type Blocks = Vec<Vec<f64>>;

/// The numerical data of an SDP kernel, in the minimizing orientation.
struct Problem {
    names: Vec<String>,
    dims: Vec<usize>,
    sense: ObjectiveSense,
    /// `s`: +1 to minimize, −1 to maximize.
    sign: f64,
    constant: f64,
    /// `s c`.
    cost: Vec<f64>,
    g0: Blocks,
    /// `G_0` exactly, for decisions that do not depend on rounding.
    g0_exact: Vec<Vec<weyl_num::Rational>>,
    /// `g[i][b]`: the coefficient matrix of variable `i` in block `b`.
    g: Vec<Blocks>,
    err: weyl_types::Err,
}

fn finite(value: &weyl_num::Rational) -> Result<f64, FfiError> {
    let x = value.to_f64();
    if x.is_finite() {
        Ok(x)
    } else {
        Err(error("an SDP coefficient is outside the f64 range"))
    }
}

impl Problem {
    fn from_kernel(kernel: &TirKernel) -> Result<Self, FfiError> {
        let TirKernel::AffineMap(map) = kernel else {
            return Err(error("an SDP affine kernel is required"));
        };
        map.validate().map_err(error)?;
        let layout = map
            .sdp
            .as_ref()
            .ok_or_else(|| error("kernel has no SDP block layout"))?;
        let m = map.inputs.len();
        let sign = match layout.sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut cost = vec![0.0; m];
        for (&i, value) in &map.rows[0] {
            *cost
                .get_mut(i)
                .ok_or_else(|| error("objective names no variable"))? = sign * finite(value)?;
        }
        let dims: Vec<usize> = layout.blocks.iter().map(|b| b.dimension).collect();
        let mut g0: Blocks = dims.iter().map(|d| vec![0.0; d * d]).collect();
        let mut g: Vec<Blocks> = (0..m).map(|_| g0.clone()).collect();
        let mut g0_exact = Vec::with_capacity(dims.len());
        for (b, block) in layout.blocks.iter().enumerate() {
            g0_exact.push(map.offset[block.offset..block.offset + dims[b] * dims[b]].to_vec());
            for (k, slot) in g0[b].iter_mut().enumerate() {
                let out = block.offset + k;
                *slot = finite(&map.offset[out])?;
                for (&i, value) in &map.rows[out] {
                    g.get_mut(i)
                        .ok_or_else(|| error("a block entry names no variable"))?[b][k] =
                        finite(value)?;
                }
            }
        }
        Ok(Self {
            names: layout.blocks.iter().map(|b| b.name.clone()).collect(),
            dims,
            sense: layout.sense,
            sign,
            constant: finite(&map.offset[0])?,
            cost,
            g0,
            g0_exact,
            g,
            err: map.err.clone(),
        })
    }

    fn slack(&self, x: &[f64]) -> Blocks {
        let mut f = self.g0.clone();
        for (xi, gi) in x.iter().zip(&self.g) {
            if *xi != 0.0 {
                for (fb, gb) in f.iter_mut().zip(gi) {
                    axpy(fb, *xi, gb);
                }
            }
        }
        f
    }

    /// `(Σ_b Tr(G_{i,b} Z_b))_i`.
    fn adjoint(&self, z: &Blocks) -> Vec<f64> {
        self.g
            .iter()
            .map(|gi| gi.iter().zip(z).map(|(gb, zb)| dot(gb, zb)).sum())
            .collect()
    }

    /// The problem when every variable is idle, so every block is its constant `G_0`:
    /// optimal at zero with the constant objective and `Z = 0` if each `G_0` block is
    /// PSD, decided exactly; otherwise primal infeasible, with `Z = v vᵀ` in a block
    /// where `vᵀ G_0 v < 0` as the Farkas certificate.
    fn solve_constant(&self, solver: &str) -> Result<SdpSolution, FfiError> {
        let mut z: Blocks = self.dims.iter().map(|n| vec![0.0; n * n]).collect();
        let mut status = SdpStatus::Optimal;
        for (b, (&n, g0)) in self.dims.iter().zip(&self.g0_exact).enumerate() {
            if let Some(v) = negative_direction(n, g0) {
                // Scaled exactly to unit maximum, so the certificate stays in range.
                let scale = v.iter().map(weyl_num::Rational::abs).max().expect("n > 0");
                let v: Vec<f64> = v.iter().map(|x| (x / &scale).to_f64()).collect();
                for i in 0..n {
                    for j in 0..n {
                        z[b][i * n + j] = v[i] * v[j];
                    }
                }
                status = SdpStatus::PrimalInfeasible;
                break;
            }
        }
        self.assemble(solver, status, vec![0.0; self.cost.len()], z, 0)
    }

    fn assemble(
        &self,
        solver: &str,
        status: SdpStatus,
        x: Vec<f64>,
        z: Blocks,
        iterations: usize,
    ) -> Result<SdpSolution, FfiError> {
        let slack = self.slack(&x);
        let jacobi = crate::dense::Jacobi;
        let mut lowest = 0.0f64;
        let mut blocks = Vec::new();
        for (b, (fb, zb)) in slack.into_iter().zip(z.iter()).enumerate() {
            let values = jacobi.eigenvalues(self.dims[b], &symmetrized(self.dims[b], &fb))?;
            lowest = lowest.min(values[0]);
            blocks.push(SolvedBlock {
                name: self.names[b].clone(),
                dimension: self.dims[b],
                slack: fb,
                slack_eigenvalues: values,
                dual: zb.clone(),
            });
        }
        let primal = self.constant + self.sign * dot(&self.cost, &x);
        let dual =
            self.constant - self.sign * self.g0.iter().zip(&z).map(|(g, z)| dot(g, z)).sum::<f64>();
        let residual: Vec<f64> = self
            .adjoint(&z)
            .iter()
            .zip(&self.cost)
            .map(|(a, c)| a - c)
            .collect();
        let g0_norm = self.g0.iter().map(|g| norm(g)).fold(0.0, f64::max);
        Ok(SdpSolution {
            solver: solver.to_string(),
            status,
            sense: self.sense,
            objective: primal,
            dual_objective: dual,
            variables: x,
            blocks,
            relative_gap: (primal - dual).abs() / (1.0 + primal.abs() + dual.abs()),
            primal_infeasibility: (-lowest).max(0.0) / (1.0 + g0_norm),
            dual_infeasibility: norm(&residual) / (1.0 + norm(&self.cost)),
            iterations,
            source_error: self.err.clone(),
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

fn matmul(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik != 0.0 {
                for j in 0..n {
                    c[i * n + j] += aik * b[k * n + j];
                }
            }
        }
    }
    c
}

fn symmetrized(n: usize, a: &[f64]) -> Vec<f64> {
    let mut s = a.to_vec();
    for i in 0..n {
        for j in 0..i {
            let mean = 0.5 * (a[i * n + j] + a[j * n + i]);
            s[i * n + j] = mean;
            s[j * n + i] = mean;
        }
    }
    s
}

fn identity(n: usize, scale: f64) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = scale;
    }
    a
}

/// A vector `v` with `vᵀ A v < 0` for the symmetric part `A` of the `n × n` matrix `a`,
/// or `None` when `A` is positive semidefinite; decided exactly.
///
/// Symmetric elimination keeps `S = Tᵀ A T` over the columns of `T` not yet used as a
/// pivot: a negative diagonal entry of `S` is a direction, a positive one is
/// eliminated, and once every remaining diagonal entry is zero a nonzero `S_ij` gives
/// `(t_i − sign(S_ij) t_j)ᵀ A (t_i − sign(S_ij) t_j) = −2 |S_ij|`.
fn negative_direction(n: usize, a: &[weyl_num::Rational]) -> Option<Vec<weyl_num::Rational>> {
    use weyl_num::Rational;
    let half = &Rational::one() / &Rational::from_i64(2);
    let mut s: Vec<Rational> = (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            &(&a[i * n + j] + &a[j * n + i]) * &half
        })
        .collect();
    let mut t: Vec<Rational> = (0..n * n)
        .map(|k| {
            if k / n == k % n {
                Rational::one()
            } else {
                Rational::zero()
            }
        })
        .collect();
    let column = |t: &[Rational], j: usize| (0..n).map(|r| t[r * n + j].clone()).collect();
    let mut remaining: Vec<usize> = (0..n).collect();
    loop {
        if let Some(&j) = remaining.iter().find(|&&j| s[j * n + j] < Rational::zero()) {
            return Some(column(&t, j));
        }
        let Some(position) = remaining
            .iter()
            .position(|&j| s[j * n + j] > Rational::zero())
        else {
            for (x, &i) in remaining.iter().enumerate() {
                for &j in &remaining[x + 1..] {
                    let sij = &s[i * n + j];
                    if !sij.is_zero() {
                        let negative = *sij < Rational::zero();
                        return Some(
                            (0..n)
                                .map(|r| {
                                    if negative {
                                        &t[r * n + i] + &t[r * n + j]
                                    } else {
                                        &t[r * n + i] - &t[r * n + j]
                                    }
                                })
                                .collect(),
                        );
                    }
                }
            }
            return None;
        };
        let k = remaining.swap_remove(position);
        let pivot = s[k * n + k].clone();
        for &j in &remaining {
            let factor = &s[k * n + j] / &pivot;
            if factor.is_zero() {
                continue;
            }
            for r in 0..n {
                let tk = &t[r * n + k] * &factor;
                t[r * n + j] = &t[r * n + j] - &tk;
            }
            for &l in &remaining {
                let update = &factor * &s[k * n + l];
                s[j * n + l] = &s[j * n + l] - &update;
            }
        }
        // Row and column `k` of the reduced `S` vanish; only `remaining` is read.
        for &j in &remaining {
            s[j * n + k] = Rational::zero();
            s[k * n + j] = Rational::zero();
        }
    }
}

/// The lower Cholesky factor of a symmetric positive definite matrix, or `None`.
fn cholesky(n: usize, a: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    Some(l)
}

/// Solve `L Lᵀ x = b` in place.
fn cholesky_solve(n: usize, l: &[f64], b: &mut [f64]) {
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i * n + k] * b[k]).sum();
        b[i] = (b[i] - s) / l[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k * n + i] * b[k]).sum();
        b[i] = (b[i] - s) / l[i * n + i];
    }
}

fn cholesky_inverse(n: usize, l: &[f64]) -> Vec<f64> {
    let mut inverse = vec![0.0; n * n];
    for j in 0..n {
        let mut column = vec![0.0; n];
        column[j] = 1.0;
        cholesky_solve(n, l, &mut column);
        for i in 0..n {
            inverse[i * n + j] = column[i];
        }
    }
    symmetrized(n, &inverse)
}

/// The largest `α` (possibly infinite) keeping `X + α D` positive semidefinite, for a
/// positive definite `X` with Cholesky factor `l`.
fn step_to_boundary(n: usize, l: &[f64], d: &[f64]) -> Result<f64, FfiError> {
    // W = L⁻¹ D L⁻ᵀ: solve column by column, then the rows.
    let mut w = d.to_vec();
    let forward = |w: &mut [f64], stride: usize, offset: usize| {
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[i * n + k] * w[k * stride + offset]).sum();
            w[i * stride + offset] = (w[i * stride + offset] - s) / l[i * n + i];
        }
    };
    for column in 0..n {
        forward(&mut w, n, column);
    }
    for row in 0..n {
        let start = row * n;
        forward(&mut w[start..start + n], 1, 0);
    }
    let lowest = crate::dense::Jacobi.eigenvalues(n, &symmetrized(n, &w))?[0];
    Ok(if lowest < 0.0 {
        -1.0 / lowest
    } else {
        f64::INFINITY
    })
}

fn blocks_step(dims: &[usize], factors: &[Vec<f64>], d: &Blocks) -> Result<f64, FfiError> {
    let mut alpha = f64::INFINITY;
    for ((n, l), db) in dims.iter().zip(factors).zip(d) {
        alpha = alpha.min(step_to_boundary(*n, l, db)?);
    }
    Ok(alpha)
}

use crate::dense::SymmetricEigen;

/// A primal–dual interior-point solve of an SDP kernel: an infeasible start, the
/// HKM search direction and Mehrotra's predictor–corrector. Dense throughout, for
/// problems of up to a few hundred variables and block rows.
pub fn solve(kernel: &TirKernel, options: SdpOptions) -> Result<SdpSolution, FfiError> {
    if !(options.tolerance.is_finite() && options.tolerance > 0.0) || options.max_iterations == 0 {
        return Err(error(
            "the tolerance must be positive and the iteration limit nonzero",
        ));
    }
    let p = Problem::from_kernel(kernel)?;
    p.solve_with_free_cost(|p| solve_interior(p, options))
}

fn solve_interior(p: &Problem, options: SdpOptions) -> Result<SdpSolution, FfiError> {
    if p.constrained().is_empty() {
        return p.solve_constant("interior point (built in)");
    }
    let tol = options.tolerance;
    let m = p.cost.len();
    let dims = p.dims.clone();
    let total: usize = dims.iter().sum();
    // Variables in no block and not in the objective are free and stay at zero.
    let active = p.constrained();
    let g_norm =
        p.g.iter()
            .map(|gi| gi.iter().map(|b| dot(b, b)).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
    let g0_norm = p.g0.iter().map(|g| dot(g, g)).sum::<f64>().sqrt();
    let c_norm = norm(&p.cost);
    let omega = 10.0
        * [1.0, g0_norm, g_norm, c_norm]
            .into_iter()
            .fold(0.0, f64::max)
            .sqrt()
            .max(1.0);
    let mut x = vec![0.0; m];
    let mut s: Blocks = dims.iter().map(|&n| identity(n, omega)).collect();
    let mut z: Blocks = s.clone();
    let mut short_steps = 0;
    for iteration in 0..options.max_iterations {
        let f = p.slack(&x);
        let rp: Blocks = s
            .iter()
            .zip(&f)
            .map(|(sb, fb)| sb.iter().zip(fb).map(|(a, b)| a - b).collect())
            .collect();
        let az = p.adjoint(&z);
        let rd: Vec<f64> = p.cost.iter().zip(&az).map(|(c, a)| c - a).collect();
        let mu = s.iter().zip(&z).map(|(a, b)| dot(a, b)).sum::<f64>() / total as f64;
        let primal = dot(&p.cost, &x);
        let dual = -p.g0.iter().zip(&z).map(|(g, z)| dot(g, z)).sum::<f64>();
        let rp_norm = rp.iter().map(|r| dot(r, r)).sum::<f64>().sqrt();
        let pinf = rp_norm / (1.0 + g0_norm);
        let dinf = norm(&rd) / (1.0 + c_norm);
        let gap = (primal - dual).abs() / (1.0 + primal.abs() + dual.abs());
        if pinf <= tol && dinf <= tol && gap <= tol {
            return p.assemble(
                "interior point (built in)",
                SdpStatus::Optimal,
                x,
                z,
                iteration,
            );
        }
        // Farkas certificates, read once an iterate has run away.
        let z_trace: f64 = z
            .iter()
            .zip(&dims)
            .map(|(zb, &n)| (0..n).map(|i| zb[i * n + i]).sum::<f64>())
            .sum();
        if z_trace > 1e6 * omega * total as f64 {
            let a = norm(&az) / z_trace / (1.0 + g_norm);
            let b = dual / z_trace / (1.0 + g0_norm);
            if b > 0.0 && a <= tol * b {
                return p.assemble(
                    "interior point (built in)",
                    SdpStatus::PrimalInfeasible,
                    x,
                    z,
                    iteration,
                );
            }
        }
        let x_norm = norm(&x);
        if x_norm > 1e6 * omega && pinf <= tol.sqrt() {
            let d: Vec<f64> = x.iter().map(|v| v / x_norm).collect();
            let descent = -dot(&p.cost, &d) / (1.0 + c_norm);
            let mut ray = vec![0.0; 0];
            let mut lowest = f64::INFINITY;
            for b in 0..dims.len() {
                ray.clear();
                ray.resize(dims[b] * dims[b], 0.0);
                for (di, gi) in d.iter().zip(&p.g) {
                    axpy(&mut ray, *di, &gi[b]);
                }
                lowest = lowest.min(
                    crate::dense::Jacobi.eigenvalues(dims[b], &symmetrized(dims[b], &ray))?[0],
                );
            }
            if descent > 0.0 && (-lowest).max(0.0) / (1.0 + g_norm) <= tol * descent {
                return p.assemble(
                    "interior point (built in)",
                    SdpStatus::Unbounded,
                    d,
                    z,
                    iteration,
                );
            }
        }
        let s_factors: Vec<Vec<f64>> = dims
            .iter()
            .zip(&s)
            .map(|(&n, sb)| cholesky(n, sb))
            .collect::<Option<_>>()
            .ok_or_else(|| error("the primal slack lost positive definiteness"))?;
        let z_factors: Vec<Vec<f64>> = dims
            .iter()
            .zip(&z)
            .map(|(&n, zb)| cholesky(n, zb))
            .collect::<Option<_>>()
            .ok_or_else(|| error("the dual matrix lost positive definiteness"))?;
        let s_inv: Blocks = dims
            .iter()
            .zip(&s_factors)
            .map(|(&n, l)| cholesky_inverse(n, l))
            .collect();
        // H_i = S⁻¹ G_i Z per block, and the Schur complement M_ij = Tr(G_j H_i).
        let h: Vec<Blocks> = active
            .iter()
            .map(|&i| {
                dims.iter()
                    .enumerate()
                    .map(|(b, &n)| matmul(n, &matmul(n, &s_inv[b], &p.g[i][b]), &z[b]))
                    .collect()
            })
            .collect();
        let k = active.len();
        let mut schur = vec![0.0; k * k];
        for (a, hi) in h.iter().enumerate() {
            for (c, &j) in active.iter().enumerate() {
                let value: f64 = dims
                    .iter()
                    .enumerate()
                    .map(|(b, &n)| {
                        let (gj, hb) = (&p.g[j][b], &hi[b]);
                        (0..n)
                            .map(|r| (0..n).map(|t| gj[r * n + t] * hb[t * n + r]).sum::<f64>())
                            .sum::<f64>()
                    })
                    .sum();
                schur[a * k + c] = value;
            }
        }
        let schur = symmetrized(k, &schur);
        let schur_factor = cholesky(k, &schur).ok_or_else(|| {
            error("the Schur complement is singular: the block coefficient matrices of the variables are linearly dependent")
        })?;
        // S⁻¹ Rp Z, the same for both directions.
        let feasibility: Blocks = dims
            .iter()
            .enumerate()
            .map(|(b, &n)| matmul(n, &matmul(n, &s_inv[b], &rp[b]), &z[b]))
            .collect();
        let direction = |sigma: f64, correction: Option<&Blocks>| -> (Vec<f64>, Blocks, Blocks) {
            // T = σμ S⁻¹ − Z + S⁻¹ Rp Z + C; Tr(G_i T) − rd_i is the right-hand side.
            let t: Blocks = dims
                .iter()
                .enumerate()
                .map(|(b, &n)| {
                    let mut t: Vec<f64> = (0..n * n)
                        .map(|e| sigma * mu * s_inv[b][e] - z[b][e] + feasibility[b][e])
                        .collect();
                    if let Some(c) = correction {
                        axpy(&mut t, 1.0, &c[b]);
                    }
                    symmetrized(n, &t)
                })
                .collect();
            let mut rhs: Vec<f64> = active
                .iter()
                .map(|&i| p.g[i].iter().zip(&t).map(|(g, t)| dot(g, t)).sum::<f64>() - rd[i])
                .collect();
            cholesky_solve(k, &schur_factor, &mut rhs);
            let mut dx = vec![0.0; m];
            for (a, &i) in active.iter().enumerate() {
                dx[i] = rhs[a];
            }
            let ds: Blocks = (0..dims.len())
                .map(|b| {
                    let mut d: Vec<f64> = rp[b].iter().map(|r| -r).collect();
                    for &i in &active {
                        axpy(&mut d, dx[i], &p.g[i][b]);
                    }
                    d
                })
                .collect();
            let dz: Blocks = dims
                .iter()
                .enumerate()
                .map(|(b, &n)| {
                    let coupling = matmul(n, &matmul(n, &s_inv[b], &ds[b]), &z[b]);
                    let mut d: Vec<f64> = (0..n * n)
                        .map(|e| sigma * mu * s_inv[b][e] - z[b][e] - coupling[e])
                        .collect();
                    if let Some(c) = correction {
                        axpy(&mut d, 1.0, &c[b]);
                    }
                    symmetrized(n, &d)
                })
                .collect();
            (dx, ds, dz)
        };
        let (_, ds_aff, dz_aff) = direction(0.0, None);
        let ap = blocks_step(&dims, &s_factors, &ds_aff)?.min(1.0);
        let ad = blocks_step(&dims, &z_factors, &dz_aff)?.min(1.0);
        let mu_aff = (0..dims.len())
            .map(|b| {
                let sb: Vec<f64> = s[b]
                    .iter()
                    .zip(&ds_aff[b])
                    .map(|(s, d)| s + ap * d)
                    .collect();
                let zb: Vec<f64> = z[b]
                    .iter()
                    .zip(&dz_aff[b])
                    .map(|(z, d)| z + ad * d)
                    .collect();
                dot(&sb, &zb)
            })
            .sum::<f64>()
            / total as f64;
        let sigma = (mu_aff / mu)
            .clamp(0.0, 1.0)
            .powi(3)
            .max(if pinf > tol || dinf > tol { 0.1 } else { 0.0 });
        // Mehrotra's second-order term −S⁻¹ ΔS_aff ΔZ_aff.
        let correction: Blocks = dims
            .iter()
            .enumerate()
            .map(|(b, &n)| {
                matmul(n, &matmul(n, &s_inv[b], &ds_aff[b]), &dz_aff[b])
                    .into_iter()
                    .map(|v| -v)
                    .collect()
            })
            .collect();
        let (dx, ds, dz) = direction(sigma, Some(&correction));
        let ap = (0.95 * blocks_step(&dims, &s_factors, &ds)?).min(1.0);
        let ad = (0.95 * blocks_step(&dims, &z_factors, &dz)?).min(1.0);
        if ap.max(ad) < 1e-10 {
            short_steps += 1;
            if short_steps >= 3 {
                return p.assemble(
                    "interior point (built in)",
                    SdpStatus::Stalled,
                    x,
                    z,
                    iteration,
                );
            }
        } else {
            short_steps = 0;
        }
        axpy(&mut x, ap, &dx);
        for b in 0..dims.len() {
            axpy(&mut s[b], ap, &ds[b]);
            axpy(&mut z[b], ad, &dz[b]);
            s[b] = symmetrized(dims[b], &s[b]);
            z[b] = symmetrized(dims[b], &z[b]);
        }
        if x.iter()
            .chain(s.iter().flatten())
            .chain(z.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(error("the interior-point iterates left the f64 range"));
        }
    }
    p.assemble(
        "interior point (built in)",
        SdpStatus::IterationLimit,
        x,
        z,
        options.max_iterations,
    )
}

/// The SDP kernel in SDPA's sparse format (`.dat-s`) for its minimizing orientation:
/// `minimize Σ s c_i x_i` subject to `Σ x_i G_i − (−G_0) ⪰ 0`, so the format's
/// `F_0` is `−G_0` and `F_i` is `G_i`. The objective constant and the sign `s` are
/// not part of the format; [`solve_csdp`] restores them.
pub fn sdpa(kernel: &TirKernel) -> Result<String, FfiError> {
    Ok(Problem::from_kernel(kernel)?.sdpa())
}

impl Problem {
    /// A free variable with nonzero cost provides a descent ray once feasibility
    /// is established. Solve the same blocks with a zero objective first.
    fn solve_with_free_cost(
        mut self,
        solve: impl FnOnce(&Self) -> Result<SdpSolution, FfiError>,
    ) -> Result<SdpSolution, FfiError> {
        let Some(i) = self
            .cost
            .iter()
            .enumerate()
            .position(|(i, c)| *c != 0.0 && self.g[i].iter().flatten().all(|v| *v == 0.0))
        else {
            return solve(&self);
        };
        let n = self.cost.len();
        let cost = std::mem::replace(&mut self.cost, vec![0.0; n]);
        let feasible = solve(&self)?;
        self.cost = cost;
        let dual = feasible.blocks.into_iter().map(|b| b.dual).collect();
        if feasible.status == SdpStatus::Optimal {
            let mut direction = vec![0.0; n];
            direction[i] = -self.cost[i].signum();
            self.assemble(
                &feasible.solver,
                SdpStatus::Unbounded,
                direction,
                dual,
                feasible.iterations,
            )
        } else {
            self.assemble(
                &feasible.solver,
                feasible.status,
                feasible.variables,
                dual,
                feasible.iterations,
            )
        }
    }

    fn constrained(&self) -> Vec<usize> {
        (0..self.cost.len())
            .filter(|&i| self.g[i].iter().any(|b| b.iter().any(|x| *x != 0.0)))
            .collect()
    }

    fn sdpa(&self) -> String {
        self.sdpa_of(&(0..self.cost.len()).collect::<Vec<_>>())
    }

    /// The SDPA text of the problem restricted to `variables`, numbered in that order.
    fn sdpa_of(&self, variables: &[usize]) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "* weyl SDP, minimizing orientation");
        let _ = writeln!(out, "{}", variables.len());
        let _ = writeln!(out, "{}", self.dims.len());
        let dims: Vec<String> = self.dims.iter().map(|d| d.to_string()).collect();
        let _ = writeln!(out, "{}", dims.join(" "));
        let cost: Vec<String> = variables
            .iter()
            .map(|&i| format!("{:?}", self.cost[i]))
            .collect();
        let _ = writeln!(out, "{}", cost.join(" "));
        let matrices = std::iter::once((0usize, &self.g0, -1.0)).chain(
            variables
                .iter()
                .enumerate()
                .map(|(k, &i)| (k + 1, &self.g[i], 1.0)),
        );
        for (number, blocks, sign) in matrices {
            for (b, (block, &n)) in blocks.iter().zip(&self.dims).enumerate() {
                for i in 0..n {
                    for j in i..n {
                        let value = sign * block[i * n + j];
                        if value != 0.0 {
                            let _ =
                                writeln!(out, "{number} {} {} {} {value:?}", b + 1, i + 1, j + 1);
                        }
                    }
                }
            }
        }
        out
    }
}

/// Solve the SDP kernel with the external CSDP program `csdp` (for example
/// `/usr/bin/csdp` from coinor-csdp), exchanging SDPA files in `directory`, which must
/// exist; the two files are removed afterwards. CSDP's `y` is `x`, and its `X` is the
/// dual matrix `Z` of [`SdpSolution`]; residuals are recomputed here from those.
pub fn solve_csdp(
    kernel: &TirKernel,
    csdp: &std::path::Path,
    directory: &std::path::Path,
) -> Result<SdpSolution, FfiError> {
    Problem::from_kernel(kernel)?.solve_with_free_cost(|p| solve_csdp_problem(p, csdp, directory))
}

fn solve_csdp_problem(
    p: &Problem,
    csdp: &std::path::Path,
    directory: &std::path::Path,
) -> Result<SdpSolution, FfiError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static RUN: AtomicUsize = AtomicUsize::new(0);
    // CSDP rejects a problem with no constraint matrix at all (mDIM = 0). With every
    // variable idle the blocks are constant: decided here, without CSDP.
    if p.constrained().is_empty() {
        return p.solve_constant("csdp");
    }
    let io = |e: std::io::Error| error(format!("CSDP files in {}: {e}", directory.display()));
    // Absolute, so the paths still name the files once CSDP runs inside the directory.
    let directory = &directory.canonicalize().map_err(io)?;
    let stem = format!(
        "weyl-sdp-{}-{}",
        std::process::id(),
        RUN.fetch_add(1, Ordering::Relaxed)
    );
    let input = directory.join(format!("{stem}.dat-s"));
    let output = directory.join(format!("{stem}.sol"));
    // CSDP rejects an empty constraint matrix, so idle variables are left out of its
    // problem and restored as zeros afterwards.
    let constrained = p.constrained();
    std::fs::write(&input, p.sdpa_of(&constrained)).map_err(io)?;
    // A path with a directory names a file relative to the caller's directory, not to
    // the exchange directory CSDP runs in; a bare name is still looked up on PATH.
    let program = if csdp.components().count() > 1 {
        std::path::absolute(csdp)
            .map_err(|e| error(format!("could not resolve {}: {e}", csdp.display())))?
    } else {
        csdp.to_path_buf()
    };
    let run = std::process::Command::new(&program)
        .arg(&input)
        .arg(&output)
        .current_dir(directory)
        .output();
    let solution = std::fs::read_to_string(&output);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    let run = run.map_err(|e| error(format!("could not run {}: {e}", csdp.display())))?;
    let stdout = String::from_utf8_lossy(&run.stdout);
    let status = match run.status.code() {
        Some(0) => SdpStatus::Optimal,
        // CSDP's primal is the problem in Z: its infeasibility is our unboundedness.
        Some(1) => SdpStatus::Unbounded,
        Some(2) => SdpStatus::PrimalInfeasible,
        Some(3) => SdpStatus::Inaccurate,
        Some(4) => SdpStatus::IterationLimit,
        Some(5..=7) => SdpStatus::Stalled,
        code => {
            return Err(error(format!(
                "CSDP failed ({code:?}): {}{}",
                stdout.lines().last().unwrap_or(""),
                String::from_utf8_lossy(&run.stderr).trim()
            )));
        }
    };
    let solution = solution.map_err(io)?;
    let mut lines = solution.lines();
    let y: Vec<f64> = lines
        .next()
        .ok_or_else(|| error("CSDP wrote an empty solution"))?
        .split_whitespace()
        .map(|v| v.parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|e| error(format!("CSDP's y vector: {e}")))?;
    if y.len() != constrained.len() {
        return Err(error(format!(
            "CSDP returned {} values for {} variables",
            y.len(),
            constrained.len()
        )));
    }
    let mut x = vec![0.0; p.cost.len()];
    for (&i, v) in constrained.iter().zip(y) {
        x[i] = v;
    }
    let mut z: Blocks = p.dims.iter().map(|n| vec![0.0; n * n]).collect();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let parsed = (|| -> Option<(usize, usize, usize, usize, f64)> {
            match fields.as_slice() {
                [m, b, i, j, v] => Some((
                    m.parse().ok()?,
                    b.parse().ok()?,
                    i.parse().ok()?,
                    j.parse().ok()?,
                    v.parse().ok()?,
                )),
                _ => None,
            }
        })();
        let (matrix, b, i, j, v) =
            parsed.ok_or_else(|| error(format!("CSDP solution line `{line}`")))?;
        if matrix != 2 {
            continue;
        }
        let n = *p
            .dims
            .get(b.wrapping_sub(1))
            .ok_or_else(|| error(format!("CSDP solution names block {b}")))?;
        if i == 0 || j == 0 || i > n || j > n {
            return Err(error(format!(
                "CSDP solution entry ({i}, {j}) of block {b}"
            )));
        }
        z[b - 1][(i - 1) * n + (j - 1)] = v;
        z[b - 1][(j - 1) * n + (i - 1)] = v;
    }
    let iterations = stdout.lines().filter(|l| l.starts_with("Iter:")).count();
    p.assemble("csdp", status, x, z, iterations)
}

impl Kernels {
    /// Solve SDP kernel `index` with the built-in interior-point method.
    pub fn solve_sdp(&self, index: usize, options: SdpOptions) -> Result<SdpSolution, FfiError> {
        solve(self.get(index)?, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_num::{Rational, linear::SparseRow};
    use weyl_tir::sdp::{AffineExpression, MatrixEntry, SdpBlock, SdpProblem};

    fn expression(constant: i64, coefficients: &[(usize, i64)]) -> AffineExpression {
        AffineExpression {
            constant: Rational::from_i64(constant),
            coefficients: coefficients
                .iter()
                .map(|&(i, c)| (i, Rational::from_i64(c)))
                .collect::<SparseRow>(),
        }
    }

    fn block(
        name: &str,
        dimension: usize,
        entries: Vec<(usize, usize, AffineExpression)>,
    ) -> SdpBlock {
        SdpBlock {
            name: name.into(),
            dimension,
            entries: entries
                .into_iter()
                .map(|(row, column, value)| MatrixEntry { row, column, value })
                .collect(),
        }
    }

    fn kernel(
        variables: &[&str],
        sense: ObjectiveSense,
        objective: AffineExpression,
        blocks: Vec<SdpBlock>,
    ) -> TirKernel {
        SdpProblem {
            name: "test".into(),
            variables: variables.iter().map(|v| v.to_string()).collect(),
            sense,
            objective,
            blocks,
            err: Default::default(),
        }
        .kernel()
        .unwrap()
    }

    /// maximize t subject to A − t I ⪰ 0: the lowest eigenvalue of A.
    fn lowest_eigenvalue() -> TirKernel {
        let a = [[2, 1, 0], [1, 2, 1], [0, 1, 2]];
        let mut entries = Vec::new();
        for (i, row) in a.iter().enumerate() {
            for (j, &value) in row.iter().enumerate().skip(i) {
                let t = if i == j { vec![(0, -1)] } else { vec![] };
                if value != 0 || i == j {
                    entries.push((i, j, expression(value, &t)));
                }
            }
        }
        kernel(
            &["t"],
            ObjectiveSense::Maximize,
            expression(0, &[(0, 1)]),
            vec![block("shifted", 3, entries)],
        )
    }

    /// The Lovász theta of the 5-cycle, √5: minimize t subject to
    /// t I − J − Σ_{edges} y_e (e_i e_jᵀ + e_j e_iᵀ) ⪰ 0.
    fn lovasz_pentagon() -> TirKernel {
        let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)];
        let mut entries = Vec::new();
        for i in 0..5 {
            for j in i..5 {
                let mut coefficients = Vec::new();
                if i == j {
                    coefficients.push((0, 1));
                }
                if let Some(e) = edges.iter().position(|&edge| edge == (i, j)) {
                    coefficients.push((e + 1, -1));
                }
                entries.push((i, j, expression(-1, &coefficients)));
            }
        }
        kernel(
            &["t", "y01", "y12", "y23", "y34", "y04"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1)]),
            vec![block("theta", 5, entries)],
        )
    }

    /// maximize 3 + 2t subject to 1 − t ≥ 0 and t ≥ 0: 5 at t = 1.
    fn constant_objective() -> TirKernel {
        kernel(
            &["t"],
            ObjectiveSense::Maximize,
            expression(3, &[(0, 2)]),
            vec![
                block("upper", 1, vec![(0, 0, expression(1, &[(0, -1)]))]),
                block("lower", 1, vec![(0, 0, expression(0, &[(0, 1)]))]),
            ],
        )
    }

    /// [[x, 1], [1, −x]] has a negative determinant for every x.
    fn infeasible() -> TirKernel {
        kernel(
            &["x"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1)]),
            vec![block(
                "never",
                2,
                vec![
                    (0, 0, expression(0, &[(0, 1)])),
                    (0, 1, expression(1, &[])),
                    (1, 1, expression(0, &[(0, -1)])),
                ],
            )],
        )
    }

    /// minimize −x subject to x ≥ 0.
    fn unbounded() -> TirKernel {
        kernel(
            &["x"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, -1)]),
            vec![block("ray", 1, vec![(0, 0, expression(0, &[(0, 1)]))])],
        )
    }

    fn spectral() -> TirKernel {
        let problem: SdpProblem =
            serde_json::from_str(include_str!("../../../examples/spectral_sdp.json")).unwrap();
        problem.kernel().unwrap()
    }

    fn optima() -> Vec<(&'static str, TirKernel, f64)> {
        vec![
            ("spectral", spectral(), 1.0),
            ("lowest eigenvalue", lowest_eigenvalue(), 2.0 - 2f64.sqrt()),
            ("lovasz", lovasz_pentagon(), 5f64.sqrt()),
            ("constant", constant_objective(), 5.0),
        ]
    }

    fn check_optimal(name: &str, solution: &SdpSolution, optimum: f64, tolerance: f64) {
        assert_eq!(solution.status, SdpStatus::Optimal, "{name}: {solution:?}");
        assert!(
            (solution.objective - optimum).abs() < tolerance,
            "{name}: {} vs {optimum}",
            solution.objective
        );
        assert!(
            (solution.dual_objective - optimum).abs() < tolerance,
            "{name}"
        );
        assert!(solution.primal_infeasibility < tolerance, "{name}");
        assert!(solution.dual_infeasibility < tolerance, "{name}");
        for block in &solution.blocks {
            assert!(block.slack_eigenvalues[0] > -tolerance, "{name}");
            let dual = crate::dense::Jacobi
                .eigenvalues(block.dimension, &block.dual)
                .unwrap();
            assert!(dual[0] > -tolerance, "{name}");
        }
    }

    #[test]
    fn interior_point_reaches_known_optima() {
        for (name, kernel, optimum) in optima() {
            let solution = solve(&kernel, SdpOptions::default()).unwrap();
            check_optimal(name, &solution, optimum, 1e-7);
            assert!(solution.iterations < 60, "{name}: {}", solution.iterations);
        }
        // The pentagon's theta certificate: complementary slackness, Tr(F(x) Z) ≈ 0.
        let solution = solve(&lovasz_pentagon(), SdpOptions::default()).unwrap();
        let block = &solution.blocks[0];
        assert!(dot(&block.slack, &block.dual).abs() < 1e-7);
    }

    #[test]
    fn interior_point_certifies_infeasibility_and_unboundedness() {
        let solution = solve(&infeasible(), SdpOptions::default()).unwrap();
        assert_eq!(solution.status, SdpStatus::PrimalInfeasible, "{solution:?}");
        // The Farkas certificate: Z ⪰ 0, Tr(G_x Z) ≈ 0 and Tr(G_0 Z) < 0.
        let z = &solution.blocks[0].dual;
        let trace = z[0] + z[3];
        assert!((z[0] - z[3]).abs() / trace < 1e-6 && z[1] / trace < -0.4);
        let solution = solve(&unbounded(), SdpOptions::default()).unwrap();
        assert_eq!(solution.status, SdpStatus::Unbounded, "{solution:?}");
        assert!((solution.variables[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn interior_point_rejects_degenerate_input() {
        let twins = kernel(
            &["x", "y"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1), (1, 1)]),
            vec![block(
                "sum",
                1,
                vec![(0, 0, expression(0, &[(0, 1), (1, 1)]))],
            )],
        );
        let message = solve(&twins, SdpOptions::default())
            .unwrap_err()
            .to_string();
        assert!(message.contains("linearly dependent"), "{message}");
        let options = SdpOptions {
            tolerance: 0.0,
            ..Default::default()
        };
        assert!(solve(&spectral(), options).is_err());
    }

    #[test]
    fn sdpa_format_of_the_spectral_epigraph() {
        assert_eq!(
            sdpa(&spectral()).unwrap(),
            "* weyl SDP, minimizing orientation\n1\n2\n2 1\n1.0\n0 1 1 2 -1.0\n1 1 1 1 1.0\n1 1 2 2 1.0\n1 2 1 1 1.0\n"
        );
    }

    /// CSDP (`WEYL_CSDP`, default `csdp` on the path) agrees with the built-in solver.
    #[test]
    fn csdp_agrees_with_the_interior_point_method() {
        let csdp = std::env::var_os("WEYL_CSDP").unwrap_or_else(|| "csdp".into());
        if std::process::Command::new(&csdp)
            .arg("/nonexistent")
            .output()
            .is_err()
        {
            println!("skipped: no CSDP");
            return;
        }
        let csdp = std::path::Path::new(&csdp);
        let directory = std::path::PathBuf::from(env!("OUT_DIR"));
        for (name, kernel, optimum) in optima() {
            let external = solve_csdp(&kernel, csdp, &directory).unwrap();
            assert_eq!(external.solver, "csdp");
            check_optimal(name, &external, optimum, 1e-6);
            let internal = solve(&kernel, SdpOptions::default()).unwrap();
            assert!(
                (external.objective - internal.objective).abs() < 1e-6,
                "{name}"
            );
        }
        assert_eq!(
            solve_csdp(&infeasible(), csdp, &directory).unwrap().status,
            SdpStatus::PrimalInfeasible
        );
        assert_eq!(
            solve_csdp(&unbounded(), csdp, &directory).unwrap().status,
            SdpStatus::Unbounded
        );
        assert_eq!(
            solve_csdp(&objective_only(), csdp, &directory)
                .unwrap()
                .status,
            SdpStatus::Unbounded
        );
        let external = solve_csdp(&idle_variable(), csdp, &directory).unwrap();
        check_optimal("idle variable", &external, 1.0, 1e-6);
        assert_eq!(external.variables[1], 0.0);
    }

    /// Minimize `x` subject to `x − 1 ⪰ 0`, with a variable `y` used nowhere.
    fn idle_variable() -> TirKernel {
        kernel(
            &["x", "y"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1)]),
            vec![block("bound", 1, vec![(0, 0, expression(-1, &[(0, 1)]))])],
        )
    }

    #[test]
    fn an_idle_variable_is_zero_and_left_out_of_the_csdp_problem() {
        let p = Problem::from_kernel(&idle_variable()).unwrap();
        assert_eq!(p.constrained(), vec![0]);
        assert_eq!(
            p.sdpa_of(&p.constrained()),
            "* weyl SDP, minimizing orientation\n1\n1\n1\n1.0\n0 1 1 1 1.0\n1 1 1 1 1.0\n"
        );
        let solution = solve(&idle_variable(), SdpOptions::default()).unwrap();
        check_optimal("idle variable", &solution, 1.0, 1e-7);
        assert_eq!(solution.variables[1], 0.0);
    }

    /// Minimize the constant 7 subject to the constant block `entries`, with a variable
    /// `y` used nowhere.
    fn all_idle(n: usize, entries: &[(usize, usize, i64)]) -> TirKernel {
        kernel(
            &["y"],
            ObjectiveSense::Minimize,
            expression(7, &[]),
            vec![block(
                "constant",
                n,
                entries
                    .iter()
                    .map(|&(i, j, v)| (i, j, expression(v, &[])))
                    .collect(),
            )],
        )
    }

    /// With every variable idle CSDP is never run: the constant blocks are decided.
    #[test]
    fn all_idle_variables_are_decided_without_csdp() {
        let absent = std::path::Path::new("/nonexistent/csdp");
        let directory = std::path::PathBuf::from(env!("OUT_DIR"));
        let feasible = solve_csdp(&all_idle(1, &[(0, 0, 1)]), absent, &directory).unwrap();
        check_optimal("constant", &feasible, 7.0, 1e-12);
        assert_eq!(feasible.variables, vec![0.0]);
        assert_eq!(feasible.relative_gap, 0.0);
        // A singular PSD block is feasible, decided without rounding.
        let singular = all_idle(2, &[(0, 0, 1), (0, 1, 1), (1, 1, 1)]);
        assert_eq!(
            solve_csdp(&singular, absent, &directory).unwrap().status,
            SdpStatus::Optimal
        );
        // A negative eigenvalue after a positive pivot, and a zero diagonal.
        for entries in [vec![(0, 0, 1), (0, 1, 2), (1, 1, 1)], vec![(0, 1, 1)]] {
            let solution = solve_csdp(&all_idle(2, &entries), absent, &directory).unwrap();
            assert_eq!(solution.status, SdpStatus::PrimalInfeasible, "{entries:?}");
            let p = Problem::from_kernel(&all_idle(2, &entries)).unwrap();
            let z = &solution.blocks[0].dual;
            assert!(dot(&p.g0[0], z) < 0.0, "{entries:?}");
            let values = crate::dense::Jacobi.eigenvalues(2, z).unwrap();
            assert!(values[0] > -1e-12, "{entries:?}");
        }
    }

    /// Minimize `x` subject to `[1] ⪰ 0`: `x` is in no block.
    fn objective_only() -> TirKernel {
        kernel(
            &["x"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1)]),
            vec![block("constant", 1, vec![(0, 0, expression(1, &[]))])],
        )
    }

    #[test]
    fn a_free_cost_variable_gives_an_unbounded_ray() {
        assert_eq!(
            sdpa(&objective_only()).unwrap(),
            "* weyl SDP, minimizing orientation\n1\n1\n1\n1.0\n0 1 1 1 -1.0\n"
        );
        let solution = solve(&objective_only(), SdpOptions::default()).unwrap();
        assert_eq!(solution.status, SdpStatus::Unbounded);
        assert_eq!(solution.variables, [-1.0]);
        let impossible = kernel(
            &["x"],
            ObjectiveSense::Minimize,
            expression(0, &[(0, 1)]),
            vec![block("constant", 1, vec![(0, 0, expression(-1, &[]))])],
        );
        assert_eq!(
            solve(&impossible, SdpOptions::default()).unwrap().status,
            SdpStatus::PrimalInfeasible
        );
    }
}
