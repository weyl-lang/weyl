//! Finite-dimensional exact-rational Schrieffer–Wolff algebraic certificate
//! emitter and Lean 4 kernel verifier over `WeylLib.SchriefferWolff`.
//!
//! Given a finite-dimensional perturbed Hamiltonian
//! `H(ε) = H₀ + ε H₁ + ε² H₂ + …` on `Matrix (Fin d) (Fin d) ℚ` with diagonal `H₀`,
//! together with a submitted unitary similarity
//! `U(ε) = I + ε U₁ + ε² U₂ + …` and effective Hamiltonian
//! `E(ε) = H₀ + ε E₁ + ε² E₂ + …`, [`emit_sw_certificate`] emits a self-contained
//! Lean 4 module importing `WeylLib.SchriefferWolff.Unitary` that proves directly
//! in `Matrix (Fin d) (Fin d) ℚ`, for each order `k = 1..=n`:
//!
//! 1. `sw_e_block_diagonal_{k}`: `E_k ∈ WeylLib.SchriefferWolff.blockDiagonal ℚ H₀`
//!    (exact commutation `H₀ * E_k = E_k * H₀`).
//! 2. `sw_e_hermitian_{k}`: `IsSelfAdjoint E_k` (symmetric rational matrix = Hermitian).
//! 3. `sw_intertwining_{k}`: the exact order-`k` intertwining / homological identity
//!    from `WeylLib.SchriefferWolff.comm_coeff_succ_add_of_intertwines`:
//!    `comm ℚ H₀ U_k + E_k = (∑_{j=0}^{k-1} U_j * H_{k-j}) - (∑_{j=1}^{k-1} E_j * U_{k-j})`.
//! 4. `sw_unitary_{k}`: order-`k` unitarity `∑_{j=0}^k U_j * U_{k-j}ᵀ = 0` (`U * Uᵀ = I`
//!    through order `n`).
//!
//! [`verify_sw_certificate`] never trusts or recomputes `u_orders` or `e_orders`:
//! it certifies the emitted file in Lean's kernel via [`LeanProject::certify`] and
//! audits `#print axioms` for every generated theorem against `STANDARD_AXIOMS`.

use std::fmt::Write;
use weyl_num::Rational;

use crate::lean::{LeanProject, forbidden_word};

type RatMatrix = Vec<Vec<Rational>>;

/// Finite-dimensional exact-rational Schrieffer–Wolff certificate input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwAlgebraicCert {
    /// Dimension `d` of the finite Hilbert space (`Matrix (Fin d) (Fin d) ℚ`).
    pub dim: usize,
    /// Diagonal entries of the unperturbed Hamiltonian `H₀` (`H₀ = Matrix.diagonal h0_diag`).
    pub h0_diag: Vec<Rational>,
    /// Perturbation matrices `H₁, H₂, ...` (order `1..=h_orders.len()`), each `d × d` row-major.
    pub h_orders: Vec<Vec<Vec<Rational>>>,
    /// Similarity transformation coefficients `U₁, U₂, ...` (`U = I + ε U₁ + ε² U₂ + ...`),
    /// each `d × d` row-major.
    pub u_orders: Vec<Vec<Vec<Rational>>>,
    /// Effective Hamiltonian coefficients `E₁, E₂, ...` (`E = H₀ + ε E₁ + ε² E₂ + ...`),
    /// each `d × d` row-major.
    pub e_orders: Vec<Vec<Vec<Rational>>>,
}

impl SwAlgebraicCert {
    /// Truncation order submitted by this certificate (`u_orders.len()`).
    pub fn submitted_order(&self) -> usize {
        self.u_orders.len()
    }

    /// Validate matrix dimensions and order consistency without checking or
    /// recomputing the Schrieffer–Wolff equations (those are checked by Lean's kernel).
    pub fn validate(&self) -> Result<(), String> {
        if self.dim == 0 {
            return Err("Hilbert space dimension must be positive".into());
        }
        if self.h0_diag.len() != self.dim {
            return Err(format!(
                "h0_diag has length {}, expected {}",
                self.h0_diag.len(),
                self.dim
            ));
        }
        if self.u_orders.is_empty() {
            return Err("Schrieffer-Wolff certificate requires at least order 1".into());
        }
        if self.u_orders.len() != self.e_orders.len() {
            return Err(format!(
                "u_orders has {} orders, e_orders has {}",
                self.u_orders.len(),
                self.e_orders.len()
            ));
        }
        if self.h_orders.len() > self.u_orders.len() {
            return Err(format!(
                "h_orders has {} perturbation orders, exceeding submitted order {}",
                self.h_orders.len(),
                self.u_orders.len()
            ));
        }
        for (idx, mat) in self.h_orders.iter().enumerate() {
            validate_matrix_shape(mat, self.dim, &format!("h_orders[{idx}]"))?;
        }
        for (idx, mat) in self.u_orders.iter().enumerate() {
            validate_matrix_shape(mat, self.dim, &format!("u_orders[{idx}]"))?;
        }
        for (idx, mat) in self.e_orders.iter().enumerate() {
            validate_matrix_shape(mat, self.dim, &format!("e_orders[{idx}]"))?;
        }
        Ok(())
    }

    /// Verify untrusted, externally submitted Schrieffer–Wolff matrices `(u_orders, e_orders)`
    /// for `H(ε) = Matrix.diagonal h0_diag + ∑_{m ≥ 1} ε^m h_orders[m - 1]` directly in
    /// Lean's kernel via [`verify_sw_certificate`].
    ///
    /// Unlike [`Self::from_unitary_sw`] and [`Self::from_unitary_sw_orders`], this entry
    /// point performs no Schrieffer–Wolff computation or recomputation in Rust: `u_orders`
    /// and `e_orders` are treated strictly as untrusted candidate witnesses and verified
    /// independently by Lean's kernel.
    pub fn verify_submitted(
        dim: usize,
        h0_diag: Vec<Rational>,
        h_orders: Vec<Vec<Vec<Rational>>>,
        u_orders: Vec<Vec<Vec<Rational>>>,
        e_orders: Vec<Vec<Vec<Rational>>>,
    ) -> Result<(), String> {
        let cert = Self {
            dim,
            h0_diag,
            h_orders,
            u_orders,
            e_orders,
        };
        verify_sw_certificate(&cert)
    }

    /// Compute the exact rational unitary Schrieffer–Wolff expansion `U = exp(S)` and
    /// `E = exp(S) * (H₀ + ε V) * exp(-S)` through `order` for a real symmetric perturbation `V`.
    pub fn from_unitary_sw(
        dim: usize,
        h0_diag: Vec<Rational>,
        v_matrix: Vec<Vec<Rational>>,
        order: usize,
    ) -> Result<Self, String> {
        Self::from_unitary_sw_orders(dim, h0_diag, vec![v_matrix], order)
    }

    /// Compute the exact rational unitary Schrieffer–Wolff expansion `U = exp(S)` and
    /// `E = exp(S) * H * exp(-S)` through `order` for a multi-order real symmetric
    /// perturbation `H(ε) = Matrix.diagonal h0_diag + ∑_{m ≥ 1} ε^m h_orders[m - 1]`.
    pub fn from_unitary_sw_orders(
        dim: usize,
        h0_diag: Vec<Rational>,
        h_orders: Vec<Vec<Vec<Rational>>>,
        order: usize,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("Hilbert space dimension must be positive".into());
        }
        if order == 0 {
            return Err("perturbation order must be at least 1".into());
        }
        if h_orders.len() > order {
            return Err(format!(
                "h_orders has {} perturbation orders, exceeding requested order {order}",
                h_orders.len()
            ));
        }
        if h0_diag.len() != dim {
            return Err(format!(
                "h0_diag has length {}, expected {dim}",
                h0_diag.len()
            ));
        }
        for (idx, mat) in h_orders.iter().enumerate() {
            let label = format!("h_orders[{idx}]");
            validate_matrix_shape(mat, dim, &label)?;
            if !mat_is_symmetric(mat) {
                return Err(format!("{label} must be symmetric (Hermitian over ℚ)"));
            }
        }

        let mut h_series = Vec::with_capacity(order + 1);
        h_series.push(mat_diag(&h0_diag));
        for m in 1..=order {
            if let Some(mat) = h_orders.get(m - 1) {
                h_series.push(mat.clone());
            } else {
                h_series.push(mat_zero(dim));
            }
        }

        // Order-by-order construction of the off-diagonal anti-symmetric generator
        // `S = ∑_{k=1}^{order} ε^k S_k` (cf. `WeylLib.SchriefferWolff.Exponential.generatorSeq`).
        let mut s_series = vec![mat_zero(dim); order + 1];
        for k in 1..=order {
            let u_prev = series_exp(&s_series[..=k], k, dim);
            let neg_s: Vec<RatMatrix> = s_series[..=k].iter().map(|m| mat_neg(m)).collect();
            let u_inv_prev = series_exp(&neg_s, k, dim);
            let uh = series_mul(&u_prev, &h_series[..=k], k, dim);
            let h_tilde = series_mul(&uh, &u_inv_prev, k, dim);
            let r_k = &h_tilde[k];

            let mut s_k = mat_zero(dim);
            for i in 0..dim {
                for j in 0..dim {
                    if h0_diag[i] != h0_diag[j] {
                        let gap = &h0_diag[i] - &h0_diag[j];
                        s_k[i][j] = &r_k[i][j] / &gap;
                    }
                }
            }
            s_series[k] = s_k;
        }

        let u_series = series_exp(&s_series, order, dim);
        let neg_s: Vec<RatMatrix> = s_series.iter().map(|m| mat_neg(m)).collect();
        let u_inv = series_exp(&neg_s, order, dim);
        let uh = series_mul(&u_series, &h_series, order, dim);
        let e_series = series_mul(&uh, &u_inv, order, dim);

        Ok(Self {
            dim,
            h0_diag,
            h_orders,
            u_orders: u_series[1..].to_vec(),
            e_orders: e_series[1..].to_vec(),
        })
    }
}

fn validate_matrix_shape(mat: &[Vec<Rational>], dim: usize, label: &str) -> Result<(), String> {
    if mat.len() != dim {
        return Err(format!("{label} has {} rows, expected {dim}", mat.len()));
    }
    for (r, row) in mat.iter().enumerate() {
        if row.len() != dim {
            return Err(format!(
                "{label} row {r} has length {}, expected {dim}",
                row.len()
            ));
        }
    }
    Ok(())
}

fn mat_zero(dim: usize) -> RatMatrix {
    vec![vec![Rational::zero(); dim]; dim]
}

fn mat_identity(dim: usize) -> RatMatrix {
    let mut m = mat_zero(dim);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = Rational::one();
    }
    m
}

fn mat_diag(diag: &[Rational]) -> RatMatrix {
    let mut m = mat_zero(diag.len());
    for (i, (row, val)) in m.iter_mut().zip(diag).enumerate() {
        row[i] = val.clone();
    }
    m
}

fn mat_is_symmetric(mat: &[Vec<Rational>]) -> bool {
    let d = mat.len();
    for i in 0..d {
        for j in (i + 1)..d {
            if mat[i][j] != mat[j][i] {
                return false;
            }
        }
    }
    true
}

fn mat_add(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> RatMatrix {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x + y).collect())
        .collect()
}

fn mat_neg(a: &[Vec<Rational>]) -> RatMatrix {
    a.iter()
        .map(|row| row.iter().map(|x| -x.clone()).collect())
        .collect()
}

fn mat_div_u64(a: &[Vec<Rational>], denom: u64) -> RatMatrix {
    let d = Rational::from_u64(denom);
    a.iter()
        .map(|row| row.iter().map(|x| x / &d).collect())
        .collect()
}

fn mat_mul(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> RatMatrix {
    let d = a.len();
    let mut out = mat_zero(d);
    for i in 0..d {
        for k in 0..d {
            if a[i][k].is_zero() {
                continue;
            }
            for j in 0..d {
                if b[k][j].is_zero() {
                    continue;
                }
                let prod = &a[i][k] * &b[k][j];
                out[i][j] = &out[i][j] + &prod;
            }
        }
    }
    out
}

fn series_mul(a: &[RatMatrix], b: &[RatMatrix], max_order: usize, dim: usize) -> Vec<RatMatrix> {
    let mut out = vec![mat_zero(dim); max_order + 1];
    for (k, slot) in out.iter_mut().enumerate() {
        for j in 0..=k {
            if let (Some(aj), Some(bkj)) = (a.get(j), b.get(k - j)) {
                let prod = mat_mul(aj, bkj);
                *slot = mat_add(slot, &prod);
            }
        }
    }
    out
}

/// Truncated exponential `∑_{m=0}^{max_order} S^m / m!` for a series `s` with `s[0] = 0`.
fn series_exp(s: &[RatMatrix], max_order: usize, dim: usize) -> Vec<RatMatrix> {
    let mut result = vec![mat_zero(dim); max_order + 1];
    result[0] = mat_identity(dim);

    let mut power = vec![mat_zero(dim); max_order + 1];
    power[0] = mat_identity(dim);

    for m in 1..=max_order {
        let next_power = series_mul(&power, s, max_order, dim);
        power = next_power
            .iter()
            .map(|mat| mat_div_u64(mat, m as u64))
            .collect();
        for (acc, term) in result.iter_mut().zip(&power).skip(m) {
            *acc = mat_add(acc, term);
        }
    }
    result
}

fn lean_rational(q: &Rational) -> String {
    if q.is_integer() {
        format!("({} : ℚ)", q.numer())
    } else {
        format!("(({} : ℚ) / {})", q.numer(), q.denom())
    }
}

fn lean_vec(entries: &[Rational]) -> String {
    let items: Vec<String> = entries.iter().map(lean_rational).collect();
    format!("![{}]", items.join(", "))
}

fn lean_matrix(rows: &[Vec<Rational>]) -> String {
    let row_strs: Vec<String> = rows.iter().map(|r| lean_vec(r)).collect();
    format!("Matrix.of ![{}]", row_strs.join(", "))
}

/// Emit a self-contained Lean 4 algebraic certificate for `cert` and return
/// `(lean_source, theorem_names)` for axiom-audited verification.
pub fn emit_sw_certificate(cert: &SwAlgebraicCert) -> Result<(String, Vec<String>), String> {
    cert.validate()?;

    let d = cert.dim;
    let order = cert.u_orders.len();
    let mut source = String::new();
    let mut names = Vec::with_capacity(4 * order);

    source.push_str(
        "import WeylLib.SchriefferWolff.Unitary\n\
         import Mathlib.Algebra.Field.Rat\n\
         import Mathlib.Algebra.Star.SelfAdjoint\n\
         import Mathlib.Data.Fin.VecNotation\n\
         import Mathlib.Data.Matrix.Basic\n\
         import Mathlib.LinearAlgebra.Matrix.ConjTranspose\n\
         import Mathlib.Tactic.FinCases\n\
         import Mathlib.Tactic.NormNum\n\n\
         open scoped Matrix\n\n",
    );

    let _ = writeln!(
        source,
        "def swH0 : Matrix (Fin {d}) (Fin {d}) ℚ :=\n  Matrix.diagonal {}\n",
        lean_vec(&cert.h0_diag)
    );
    let _ = writeln!(source, "def swU0 : Matrix (Fin {d}) (Fin {d}) ℚ := 1\n");

    for m in 1..=order {
        if let Some(mat) = cert.h_orders.get(m - 1) {
            let _ = writeln!(
                source,
                "def swH{m} : Matrix (Fin {d}) (Fin {d}) ℚ :=\n  {}\n",
                lean_matrix(mat)
            );
        } else {
            let _ = writeln!(source, "def swH{m} : Matrix (Fin {d}) (Fin {d}) ℚ := 0\n");
        }
    }

    for k in 1..=order {
        let _ = writeln!(
            source,
            "def swU{k} : Matrix (Fin {d}) (Fin {d}) ℚ :=\n  {}\n",
            lean_matrix(&cert.u_orders[k - 1])
        );
        let _ = writeln!(
            source,
            "def swE{k} : Matrix (Fin {d}) (Fin {d}) ℚ :=\n  {}\n",
            lean_matrix(&cert.e_orders[k - 1])
        );
    }

    for k in 1..=order {
        // 1. Block-diagonality: E_k ∈ blockDiagonal ℚ H₀ (i.e. H₀ * E_k = E_k * H₀).
        let bd_name = format!("sw_e_block_diagonal_{k}");
        let _ = writeln!(
            source,
            "theorem {bd_name} :\n    \
             swE{k} ∈ WeylLib.SchriefferWolff.blockDiagonal ℚ swH0 := by\n  \
             rw [WeylLib.SchriefferWolff.mem_blockDiagonal_iff, Commute, SemiconjBy]\n  \
             ext i j\n  \
             fin_cases i <;> fin_cases j <;>\n    \
             simp [swH0, swE{k}, Matrix.diagonal_mul, Matrix.mul_diagonal] <;>\n    \
             norm_num\n\n\
             #print axioms {bd_name}\n"
        );
        names.push(bd_name);

        // 2. Hermiticity: IsSelfAdjoint E_k (real symmetric matrix over ℚ).
        let herm_name = format!("sw_e_hermitian_{k}");
        let _ = writeln!(
            source,
            "theorem {herm_name} : IsSelfAdjoint swE{k} := by\n  \
             rw [isSelfAdjoint_iff]\n  \
             ext i j\n  \
             fin_cases i <;> fin_cases j <;>\n    \
             simp [swE{k}] <;>\n    \
             norm_num\n\n\
             #print axioms {herm_name}\n"
        );
        names.push(herm_name);

        // 3. Order-k intertwining / homological equation:
        //    comm ℚ H₀ U_k + E_k = (∑_{j=0}^{k-1} U_j * H_{k-j}) - (∑_{j=1}^{k-1} E_j * U_{k-j}).
        let inter_name = format!("sw_intertwining_{k}");
        let uh_sum = (0..k)
            .map(|j| format!("swU{j} * swH{}", k - j))
            .collect::<Vec<_>>()
            .join(" + ");
        let rhs = if k == 1 {
            uh_sum
        } else {
            let eu_sum = (1..k)
                .map(|j| format!("swE{j} * swU{}", k - j))
                .collect::<Vec<_>>()
                .join(" + ");
            format!("({uh_sum}) - ({eu_sum})")
        };
        let mut inter_defs = vec!["WeylLib.SchriefferWolff.comm_apply".to_string()];
        inter_defs.push("swH0".into());
        inter_defs.push("swU0".into());
        for m in 1..=k {
            inter_defs.push(format!("swH{m}"));
        }
        for m in 1..=k {
            inter_defs.push(format!("swU{m}"));
        }
        for m in 1..=k {
            inter_defs.push(format!("swE{m}"));
        }
        let _ = writeln!(
            source,
            "theorem {inter_name} :\n    \
             WeylLib.SchriefferWolff.comm ℚ swH0 swU{k} + swE{k} =\n      \
             {rhs} := by\n  \
             simp only [{}]\n  \
             ext i j\n  \
             simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.neg_apply, Matrix.zero_apply,\n    \
             Matrix.diagonal_mul, Matrix.mul_diagonal, one_mul, mul_one, mul_zero, zero_mul]\n  \
             fin_cases i <;> fin_cases j <;>\n    \
             simp [Matrix.mul_apply, Fin.sum_univ_succ, Fin.sum_univ_zero] <;>\n    \
             norm_num\n\n\
             #print axioms {inter_name}\n",
            inter_defs.join(", ")
        );
        names.push(inter_name);

        // 4. Order-k unitarity: ∑_{j=0}^k U_j * U_{k-j}ᵀ = 0 (U * Uᵀ = I through order n).
        let unit_name = format!("sw_unitary_{k}");
        let unit_sum = (0..=k)
            .map(|j| format!("swU{j} * swU{}ᵀ", k - j))
            .collect::<Vec<_>>()
            .join(" + ");
        let unit_defs: Vec<String> = (1..=k).map(|j| format!("swU{j}")).collect();
        let _ = writeln!(
            source,
            "theorem {unit_name} :\n    \
             {unit_sum} = 0 := by\n  \
             simp only [swU0, Matrix.transpose_one, one_mul, mul_one]\n  \
             ext i j\n  \
             simp only [Matrix.add_apply, Matrix.zero_apply, Matrix.mul_apply, Matrix.transpose_apply]\n  \
             simp only [{}]\n  \
             fin_cases i <;> fin_cases j <;>\n    \
             simp [Fin.sum_univ_succ, Fin.sum_univ_zero] <;>\n    \
             norm_num\n\n\
             #print axioms {unit_name}\n",
            unit_defs.join(", ")
        );
        names.push(unit_name);
    }

    Ok((source, names))
}

/// Verify a Schrieffer–Wolff algebraic certificate in Lean's kernel using the
/// discovered Lean project, auditing `#print axioms` against `STANDARD_AXIOMS`.
pub fn verify_sw_certificate(cert: &SwAlgebraicCert) -> Result<(), String> {
    verify_sw_certificate_with(&LeanProject::discover(), cert)
}

/// Verify a Schrieffer–Wolff algebraic certificate against an explicit [`LeanProject`].
pub fn verify_sw_certificate_with(
    project: &LeanProject,
    cert: &SwAlgebraicCert,
) -> Result<(), String> {
    let (source, names) = emit_sw_certificate(cert)?;
    if let Some(word) = forbidden_word(&source) {
        return Err(format!(
            "emitted SW certificate contains forbidden token `{word}`"
        ));
    }
    project.certify(&source, &names)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn i(n: i64) -> Rational {
        Rational::from_i64(n)
    }

    #[test]
    fn two_level_unitary_sw_matches_exact_expansion_through_order_3() {
        let h0 = vec![i(0), i(2)];
        let v = vec![vec![i(0), i(1)], vec![i(1), i(0)]];
        let cert = SwAlgebraicCert::from_unitary_sw(2, h0, v, 3).unwrap();

        assert_eq!(
            cert.u_orders[0],
            vec![vec![i(0), q(-1, 2)], vec![q(1, 2), i(0)]]
        );
        assert_eq!(cert.e_orders[0], vec![vec![i(0), i(0)], vec![i(0), i(0)]]);

        assert_eq!(
            cert.u_orders[1],
            vec![vec![q(-1, 8), i(0)], vec![i(0), q(-1, 8)]]
        );
        assert_eq!(
            cert.e_orders[1],
            vec![vec![q(-1, 2), i(0)], vec![i(0), q(1, 2)]]
        );

        assert_eq!(
            cert.u_orders[2],
            vec![vec![i(0), q(3, 16)], vec![q(-3, 16), i(0)]]
        );
        assert_eq!(cert.e_orders[2], vec![vec![i(0), i(0)], vec![i(0), i(0)]]);

        let (source, names) = emit_sw_certificate(&cert).unwrap();
        assert_eq!(names.len(), 12);
        assert_eq!(forbidden_word(&source), None);
        for name in &names {
            assert!(
                source.contains(&format!("#print axioms {name}")),
                "missing axiom audit for {name}"
            );
        }
    }

    #[test]
    fn hubbard_dimer_effective_exchange_is_exact_and_block_diagonal() {
        let h0 = vec![i(0), i(0), i(4), i(4)];
        let v = vec![
            vec![i(0), i(0), i(1), i(-1)],
            vec![i(0), i(0), i(-1), i(1)],
            vec![i(1), i(-1), i(0), i(0)],
            vec![i(-1), i(1), i(0), i(0)],
        ];
        let cert = SwAlgebraicCert::from_unitary_sw(4, h0, v, 2).unwrap();

        assert_eq!(cert.e_orders[0], mat_zero(4));
        assert_eq!(
            cert.e_orders[1],
            vec![
                vec![q(-1, 2), q(1, 2), i(0), i(0)],
                vec![q(1, 2), q(-1, 2), i(0), i(0)],
                vec![i(0), i(0), q(1, 2), q(-1, 2)],
                vec![i(0), i(0), q(-1, 2), q(1, 2)],
            ]
        );

        let (source, names) = emit_sw_certificate(&cert).unwrap();
        assert_eq!(names.len(), 8);
        assert_eq!(forbidden_word(&source), None);
    }

    #[test]
    fn validate_rejects_malformed_inputs() {
        let valid = SwAlgebraicCert::from_unitary_sw(
            2,
            vec![i(0), i(2)],
            vec![vec![i(0), i(1)], vec![i(1), i(0)]],
            1,
        )
        .unwrap();

        let mut bad_dim = valid.clone();
        bad_dim.dim = 0;
        assert!(emit_sw_certificate(&bad_dim).is_err());

        let mut bad_h0 = valid.clone();
        bad_h0.h0_diag.pop();
        assert!(emit_sw_certificate(&bad_h0).is_err());

        let mut empty_orders = valid.clone();
        empty_orders.u_orders.clear();
        empty_orders.e_orders.clear();
        assert!(emit_sw_certificate(&empty_orders).is_err());

        let mut mismatched = valid.clone();
        mismatched.e_orders.clear();
        assert!(emit_sw_certificate(&mismatched).is_err());

        let mut ragged = valid;
        ragged.e_orders[0][0].pop();
        assert!(emit_sw_certificate(&ragged).is_err());

        let nonsym = SwAlgebraicCert::from_unitary_sw(
            2,
            vec![i(0), i(2)],
            vec![vec![i(0), i(1)], vec![i(-1), i(0)]],
            1,
        );
        assert!(nonsym.is_err());
    }

    #[test]
    fn validate_rejects_perturbation_orders_beyond_submitted_order() {
        let v = vec![vec![i(0), i(1)], vec![i(1), i(0)]];
        let mut cert = SwAlgebraicCert::from_unitary_sw(2, vec![i(0), i(2)], v.clone(), 1).unwrap();
        assert_eq!(cert.submitted_order(), 1);
        cert.h_orders.push(v.clone());
        let err = cert.validate().unwrap_err();
        assert!(
            err.contains("exceeding submitted order"),
            "unexpected error message: {err}"
        );
        assert!(emit_sw_certificate(&cert).is_err());
        assert!(
            SwAlgebraicCert::from_unitary_sw_orders(2, vec![i(0), i(2)], vec![v.clone(), v], 1)
                .is_err()
        );
    }
}
