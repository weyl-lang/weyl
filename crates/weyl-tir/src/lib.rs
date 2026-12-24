//! Numerical Target Intermediate Representation (TIR) and reference interpreter
//! (zero certificate coupling).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_num::Rational;
use weyl_types::Err;

pub mod affine;
pub mod sdp;
pub use affine::AffineMap;

/// Numerical floating-point precision for TIR kernels.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Precision {
    #[default]
    F64,
    DoubleDouble,
}

/// Basis of a symmetry/stabilizer sector for matrix-free `MatVec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorBasis {
    pub n_qubits: u32,
    pub label: String,
    /// Explicitly enumerated computational-basis bitstrings spanning the sector.
    pub states: Vec<u64>,
}

impl SectorBasis {
    pub fn full(n_qubits: u32) -> Self {
        assert!(
            n_qubits < 64,
            "SectorBasis::full qubit count {n_qubits} overflows"
        );
        let dim = 1u64 << n_qubits;
        Self {
            n_qubits,
            label: format!("full({n_qubits}q)"),
            states: (0..dim).collect(),
        }
    }

    pub fn dim(&self) -> usize {
        self.states.len()
    }
}

/// Single weighted Pauli operator term in a TIR `MatVec` kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PauliTerm {
    pub coeff: Rational,
    pub phase: Phase,
    pub word: PauliWord,
}

/// Verified numerical kernel IR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermionOperator {
    /// The source effective Hamiltonian and this coefficient's basis label.
    pub source: String,
    pub label: String,
    pub modes: Vec<String>,
    /// Boson modes of a mixed cluster, indexed by boson mode number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose_modes: Vec<String>,
    /// Spins of the cluster with their `2S`, indexed by spin number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spins: Vec<(String, u16)>,
    /// Normal-ordered monomials. Lists follow written operator order.
    pub terms: Vec<FermionMonomial>,
}

/// `(re + i·im) c†_{create…} c_{annihilate…} Π (a†_mode)^cre (a_mode)^ann Π E_{shift,m}`,
/// boson factors `(mode, cre, ann)` by ascending mode after the fermions, then spin
/// factors `(spin, shift, 2m)` standing for `(S⁺)^shift Π_m` (`(S⁻)^{−shift} Π_m` when
/// `shift < 0`) by ascending spin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermionMonomial {
    pub create: Vec<u32>,
    pub annihilate: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose: Vec<(u32, u16, u16)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin: Vec<(u32, i16, i16)>,
    pub re: Rational,
    pub im: Rational,
}

/// Verified numerical kernel IR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TirKernel {
    /// Sparse affine map with named coordinates, used by reductions and SDP blocks.
    AffineMap(AffineMap),
    /// Matrix-free Hamiltonian action $H \cdot v$ (for Lanczos / ED reference).
    MatVec {
        basis: SectorBasis,
        terms: Vec<PauliTerm>,
        precision: Precision,
    },
    /// Univariate exact rational power series table carrying its static error grade.
    SeriesTable {
        var: String,
        coeffs: Vec<Rational>,
        err: Err,
    },
    /// Multivariate exact rational power series: the nonzero coefficients by exponent
    /// vector over `vars`, sorted by total degree and then by exponents, descending.
    MultiSeriesTable {
        vars: Vec<String>,
        terms: Vec<(Vec<u32>, Rational)>,
        err: Err,
    },
    /// A scalar coefficient multiplying the recorded fermionic operator.
    /// Together these kernels reconstruct the perturbative correction to H₀.
    OperatorSeries {
        operator: FermionOperator,
        vars: Vec<String>,
        terms: Vec<(Vec<u32>, Rational)>,
        err: Err,
    },
}

impl TirKernel {
    /// Shape invariants required by numerical execution.
    pub fn validate_numerical_shape(&self) -> Result<(), String> {
        if let Self::OperatorSeries { operator, .. } = self {
            for term in &operator.terms {
                if term
                    .create
                    .iter()
                    .chain(&term.annihilate)
                    .any(|mode| *mode as usize >= operator.modes.len())
                {
                    return Err("a fermion operator acts outside the declared modes".into());
                }
                if term
                    .bose
                    .iter()
                    .any(|&(mode, _, _)| mode as usize >= operator.bose_modes.len())
                {
                    return Err("a boson operator acts outside the declared modes".into());
                }
                for &(spin, shift, m2) in &term.spin {
                    let Some((_, two_s)) = operator.spins.get(spin as usize) else {
                        return Err("a spin operator acts outside the declared spins".into());
                    };
                    let (s2, m2) = (i32::from(*two_s), i32::from(m2));
                    if (s2 - m2) % 2 != 0 || m2.abs() > s2 || (m2 + 2 * i32::from(shift)).abs() > s2
                    {
                        return Err("a spin operator names a weight outside its spin".into());
                    }
                }
            }
        }
        match self {
            Self::AffineMap(map) => map.validate()?,
            Self::MatVec { basis, terms, .. } => {
                if basis.n_qubits > 64 {
                    return Err("basis states use at most 64 qubits".into());
                }
                if basis.n_qubits < 64
                    && basis.states.iter().any(|s| *s >= (1u64 << basis.n_qubits))
                {
                    return Err("a basis state exceeds the declared qubit count".into());
                }
                // Full computational bases and ordered sectors are already unique.
                if !basis.states.windows(2).all(|pair| pair[0] < pair[1]) {
                    let unique: std::collections::BTreeSet<_> = basis.states.iter().collect();
                    if unique.len() != basis.states.len() {
                        return Err("basis states must be distinct".into());
                    }
                }
                if terms
                    .iter()
                    .any(|t| t.word.entries().any(|(site, _)| site >= basis.n_qubits))
                {
                    return Err("a Pauli operator acts outside the declared basis".into());
                }
                if terms.iter().any(|t| !t.coeff.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
            Self::SeriesTable { coeffs, .. } => {
                if coeffs.iter().any(|c| !c.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
            Self::MultiSeriesTable { vars, terms, .. }
            | Self::OperatorSeries { vars, terms, .. } => {
                if terms
                    .iter()
                    .any(|(exponents, _)| exponents.len() != vars.len())
                {
                    return Err("each monomial must have one exponent per variable".into());
                }
                if terms.iter().any(|(_, c)| !c.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
        }
        Ok(())
    }

    /// Multivariate evaluation.
    pub fn eval_multi_series_f64(&self, point: &[f64]) -> Option<f64> {
        let (Self::MultiSeriesTable { vars, terms, .. } | Self::OperatorSeries { vars, terms, .. }) =
            self
        else {
            return None;
        };
        if point.len() != vars.len()
            || point.iter().any(|x| !x.is_finite())
            || self.validate_numerical_shape().is_err()
        {
            return None;
        }
        let mut sum = 0.0;
        for (exponents, coefficient) in terms {
            let mut product = 1.0;
            for (exponent, x) in exponents.iter().zip(point) {
                for _ in 0..*exponent {
                    product *= x;
                }
            }
            sum += coefficient.to_f64() * product;
        }
        sum.is_finite().then_some(sum)
    }

    /// Evaluate a `SeriesTable` at floating-point point `x` via Horner's method.
    pub fn eval_series_f64(&self, x: f64) -> Option<f64> {
        let Self::SeriesTable { coeffs, .. } = self else {
            return None;
        };
        if !x.is_finite() {
            return None;
        }
        let mut acc = 0.0f64;
        for c in coeffs.iter().rev() {
            acc = acc * x + c.to_f64();
        }
        acc.is_finite().then_some(acc)
    }

    /// A `MultiSeriesTable` from coefficients in any order; zeros are dropped.
    pub fn multi_series(
        vars: Vec<String>,
        terms: impl IntoIterator<Item = (Vec<u32>, Rational)>,
        err: Err,
    ) -> Self {
        let mut terms: Vec<(Vec<u32>, Rational)> =
            terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
        terms.sort_by(|(a, _), (b, _)| {
            let da: u64 = a.iter().map(|&e| u64::from(e)).sum();
            let db: u64 = b.iter().map(|&e| u64::from(e)).sum();
            da.cmp(&db).then_with(|| b.cmp(a))
        });
        Self::MultiSeriesTable { vars, terms, err }
    }

    /// The univariate series of a `MultiSeriesTable` along the ray `vars = t · direction`,
    /// through total degree `max_degree`: the coefficient of `t^n` is the sum of the
    /// degree-`n` terms evaluated at `direction`.
    pub fn along_ray(&self, direction: &[Rational], max_degree: u32) -> Option<Vec<Rational>> {
        let (Self::MultiSeriesTable { vars, terms, .. } | Self::OperatorSeries { vars, terms, .. }) =
            self
        else {
            return None;
        };
        if direction.len() != vars.len() {
            return None;
        }
        let mut out = vec![Rational::zero(); max_degree as usize + 1];
        for (exps, c) in terms {
            if exps.len() != vars.len() {
                return None;
            }
            let degree: u64 = exps.iter().map(|&e| u64::from(e)).sum();
            if degree > u64::from(max_degree) {
                continue;
            }
            let mut value = c.clone();
            for (d, &e) in direction.iter().zip(exps) {
                for _ in 0..e {
                    value = &value * d;
                }
            }
            out[degree as usize] = &out[degree as usize] + &value;
        }
        Some(out)
    }

    /// Format a series table in human-readable polynomial + remainder form.
    pub fn format_series(&self) -> Option<String> {
        if let Self::MultiSeriesTable { vars, terms, err }
        | Self::OperatorSeries {
            vars, terms, err, ..
        } = self
        {
            let parts: Vec<String> = terms
                .iter()
                .map(|(exps, c)| {
                    let mono: Vec<String> = vars
                        .iter()
                        .zip(exps)
                        .filter(|(_, e)| **e > 0)
                        .map(|(v, &e)| {
                            if e == 1 {
                                v.clone()
                            } else {
                                format!("{v}^{e}")
                            }
                        })
                        .collect();
                    if mono.is_empty() {
                        c.to_string()
                    } else {
                        format!("({c})·{}", mono.join("·"))
                    }
                })
                .collect();
            let poly = if parts.is_empty() {
                "0".to_string()
            } else {
                parts.join(" + ")
            };
            return Some(if err.is_exact() {
                poly
            } else {
                format!("{poly} + {err}")
            });
        }
        let Self::SeriesTable { var, coeffs, err } = self else {
            return None;
        };
        let mut parts = Vec::new();
        for (order, c) in coeffs.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            if order == 0 {
                parts.push(c.to_string());
            } else if order == 1 {
                parts.push(format!("({c})·{var}"));
            } else {
                parts.push(format!("({c})·{var}^{order}"));
            }
        }
        let poly = if parts.is_empty() {
            "0".to_string()
        } else {
            parts.join(" + ")
        };
        if err.is_exact() {
            Some(poly)
        } else {
            Some(format!("{poly} + {err}"))
        }
    }

    /// Whether a `MatVec` kernel has a term with an imaginary matrix element, after
    /// each `Y` contributes its factor of `i`. `None` for any other kernel.
    pub fn matvec_is_complex(&self) -> Option<bool> {
        let Self::MatVec { terms, .. } = self else {
            return None;
        };
        Some(terms.iter().filter(|t| !t.coeff.is_zero()).any(|term| {
            let phase = term
                .word
                .entries()
                .filter(|(_, axis)| *axis == PauliAxis::Y)
                .fold(term.phase, |p, _| p * Phase::I);
            matches!(phase, Phase::I | Phase::MinusI)
        }))
    }

    /// The number of `dim`-long planes a `MatVec` buffer holds: 1 (real `f64`),
    /// 2 (`[re, im]` complex `f64` or `[hi, lo]` real double-double) or 4
    /// (`[re_hi, re_lo, im_hi, im_lo]` complex double-double).
    pub fn matvec_planes(&self) -> Option<usize> {
        let Self::MatVec { precision, .. } = self else {
            return None;
        };
        let complex = self.matvec_is_complex()?;
        Some(match (precision, complex) {
            (Precision::F64, false) => 1,
            (Precision::F64, true) | (Precision::DoubleDouble, false) => 2,
            (Precision::DoubleDouble, true) => 4,
        })
    }

    /// Reference f64 matrix-free application $y = H \cdot v$ for real symmetric `MatVec` kernels.
    pub fn apply_matvec_f64(&self, input: &[f64]) -> Option<Vec<f64>> {
        // A real numerical interface must not silently discard imaginary terms.
        if self.matvec_is_complex()? {
            return None;
        }
        let zero = vec![0.0f64; input.len()];
        self.apply_matvec_complex_f64(input, &zero)
            .map(|(re, _)| re)
    }

    /// Reference f64 matrix-free application $y = H \cdot v$ for any `MatVec` kernel, on
    /// a complex vector given as its real and imaginary parts. Basis states the operator
    /// maps outside the sector are dropped.
    pub fn apply_matvec_complex_f64(&self, re: &[f64], im: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        self.validate_numerical_shape().ok()?;
        let Self::MatVec { basis, terms, .. } = self else {
            return None;
        };
        if re.len() != basis.dim() || im.len() != basis.dim() {
            return None;
        }
        // Fast lookup from basis bitstring -> index
        let mut index_of = std::collections::HashMap::with_capacity(basis.dim());
        for (idx, &state) in basis.states.iter().enumerate() {
            index_of.insert(state, idx);
        }

        let mut out_re = vec![0.0f64; basis.dim()];
        let mut out_im = vec![0.0f64; basis.dim()];
        for term in terms {
            let c = term.coeff.to_f64();
            for (col, &ket) in basis.states.iter().enumerate() {
                let (a, b) = (re[col], im[col]);
                if a == 0.0 && b == 0.0 {
                    continue;
                }
                let mut target = ket;
                let mut phase = term.phase;
                for (site, axis) in term.word.entries() {
                    let bit = (ket >> site) & 1;
                    match axis {
                        PauliAxis::X => {
                            target ^= 1u64 << site;
                        }
                        PauliAxis::Y => {
                            target ^= 1u64 << site;
                            // Y|0> = i|1>, Y|1> = -i|0>
                            phase = phase * if bit == 0 { Phase::I } else { Phase::MinusI };
                        }
                        PauliAxis::Z => {
                            if bit == 1 {
                                phase = phase.neg();
                            }
                        }
                    }
                }
                if let Some(&row) = index_of.get(&target) {
                    // c · phase · (a + i b)
                    let (pr, pi) = match phase {
                        Phase::One => (a, b),
                        Phase::MinusOne => (-a, -b),
                        Phase::I => (-b, a),
                        Phase::MinusI => (b, -a),
                    };
                    out_re[row] += c * pr;
                    out_im[row] += c * pi;
                }
            }
        }
        Some((out_re, out_im))
    }

    /// Human-readable TIR dump (`weylc dump-ir --emit tir`).
    pub fn dump(&self) -> String {
        let mut out = String::new();
        if let Self::OperatorSeries { operator, .. } = self {
            let _ = writeln!(
                out,
                "Operator coefficient {}.{}: {:?}",
                operator.source, operator.label, operator.terms
            );
        }
        match self {
            Self::MatVec {
                basis,
                terms,
                precision,
            } => {
                let _ = writeln!(
                    out,
                    "TirKernel::MatVec (basis={}, dim={}, terms={}, precision={precision:?})",
                    basis.label,
                    basis.dim(),
                    terms.len()
                );
                for t in terms {
                    let _ = writeln!(out, "  ({}) * ({}) {}", t.coeff, t.phase, t.word);
                }
            }
            Self::AffineMap(map) => {
                let _ = writeln!(
                    out,
                    "TirKernel::AffineMap {} ({} inputs, {} outputs, err={})",
                    map.name,
                    map.inputs.len(),
                    map.outputs.len(),
                    map.err
                );
            }
            Self::SeriesTable { var, coeffs, err } => {
                let _ = writeln!(
                    out,
                    "TirKernel::SeriesTable (var={var}, len={}, err={err})",
                    coeffs.len()
                );
                if let Some(s) = self.format_series() {
                    let _ = writeln!(out, "  {s}");
                }
            }
            Self::MultiSeriesTable { vars, terms, err }
            | Self::OperatorSeries {
                vars, terms, err, ..
            } => {
                let _ = writeln!(
                    out,
                    "TirKernel::MultiSeriesTable (vars={}, terms={}, err={err})",
                    vars.join(","),
                    terms.len()
                );
                if let Some(s) = self.format_series() {
                    let _ = writeln!(out, "  {s}");
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use weyl_types::Trunc;

    use super::*;

    #[test]
    fn series_table_horner_eval_and_formatting() {
        // Stage A ground-state energy density e0(x) = -1 - x^2/4 - x^4/64 + O(x^5)
        let k = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(-1),
                Rational::zero(),
                Rational::new_i64(-1, 4).unwrap(),
                Rational::zero(),
                Rational::new_i64(-1, 64).unwrap(),
            ],
            err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
        };
        let val = k.eval_series_f64(0.5).unwrap();
        let expected = -1.0 - 0.25 / 4.0 - 0.0625 / 64.0;
        assert!((val - expected).abs() < 1e-12);
        let fmt = k.format_series().unwrap();
        assert!(fmt.contains("-1/4"));
        assert!(fmt.contains("O(x^5)"));
    }

    #[test]
    fn matvec_reference_interpreter_applies_pauli_terms() {
        // H = -Z_0 - X_0 on 1 qubit: H|0> = -|0> - |1>
        let k = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![
                PauliTerm {
                    coeff: Rational::from_i64(-1),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::Z),
                },
                PauliTerm {
                    coeff: Rational::from_i64(-1),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::X),
                },
            ],
            precision: Precision::F64,
        };
        let out = k.apply_matvec_f64(&[1.0, 0.0]).unwrap();
        assert!((out[0] - (-1.0)).abs() < 1e-12);
        assert!((out[1] - (-1.0)).abs() < 1e-12);
    }
}
