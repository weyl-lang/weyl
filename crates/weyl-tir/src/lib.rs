//! Numerical Target Intermediate Representation (TIR) and reference interpreter
//! (zero certificate coupling).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_num::Rational;
use weyl_types::Err;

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
    /// Computational-basis bitstrings spanning the sector (empty => full $2^n$ space).
    pub states: Vec<u64>,
}

impl SectorBasis {
    pub fn full(n_qubits: u32) -> Self {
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
pub enum TirKernel {
    /// Matrix-free Hamiltonian action $H \cdot v$ (for Lanczos / ED reference & Cranelift JIT).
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
}

impl TirKernel {
    /// Evaluate a `SeriesTable` at floating-point point `x` via Horner's method.
    pub fn eval_series_f64(&self, x: f64) -> Option<f64> {
        let Self::SeriesTable { coeffs, .. } = self else {
            return None;
        };
        let mut acc = 0.0f64;
        for c in coeffs.iter().rev() {
            acc = acc * x + c.to_f64();
        }
        Some(acc)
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
            let (da, db): (u32, u32) = (a.iter().sum(), b.iter().sum());
            da.cmp(&db).then_with(|| b.cmp(a))
        });
        Self::MultiSeriesTable { vars, terms, err }
    }

    /// The univariate series of a `MultiSeriesTable` along the ray `vars = t · direction`,
    /// through total degree `max_degree`: the coefficient of `t^n` is the sum of the
    /// degree-`n` terms evaluated at `direction`.
    pub fn along_ray(&self, direction: &[Rational], max_degree: u32) -> Option<Vec<Rational>> {
        let Self::MultiSeriesTable { vars, terms, .. } = self else {
            return None;
        };
        if direction.len() != vars.len() {
            return None;
        }
        let mut out = vec![Rational::zero(); max_degree as usize + 1];
        for (exps, c) in terms {
            let degree: u32 = exps.iter().sum();
            if degree > max_degree {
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
        if let Self::MultiSeriesTable { vars, terms, err } = self {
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

    /// Reference f64 matrix-free application $y = H \cdot v$ for real symmetric `MatVec` kernels.
    pub fn apply_matvec_f64(&self, input: &[f64]) -> Option<Vec<f64>> {
        let Self::MatVec { basis, terms, .. } = self else {
            return None;
        };
        if input.len() != basis.dim() {
            return None;
        }
        // Fast lookup from basis bitstring -> index
        let mut index_of = std::collections::HashMap::with_capacity(basis.dim());
        for (idx, &state) in basis.states.iter().enumerate() {
            index_of.insert(state, idx);
        }

        let mut out = vec![0.0f64; basis.dim()];
        for term in terms {
            let c = term.coeff.to_f64();
            for (col, &ket) in basis.states.iter().enumerate() {
                let amp = input[col];
                if amp == 0.0 {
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
                    let sign = match phase {
                        Phase::One => 1.0,
                        Phase::MinusOne => -1.0,
                        _ => 0.0,
                    };
                    out[row] += c * sign * amp;
                }
            }
        }
        Some(out)
    }

    /// Human-readable TIR dump (`weylc dump-ir --emit tir`).
    pub fn dump(&self) -> String {
        let mut out = String::new();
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
            Self::MultiSeriesTable { vars, terms, err } => {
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
