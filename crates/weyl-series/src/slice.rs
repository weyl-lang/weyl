//! One-variable slices of a multivariate series truncated at a total order.
//!
//! A series known through total order `N − 1` in `(x, κ₁, …)` gives, at fixed rational
//! values of every variable but `x`, a series in `x` whose coefficients through `x^{N−1}` are
//! exact rationals. They are not the coefficients of the function at that point: the
//! coefficient of `xⁿ` lacks every monomial `xⁿ κ^a` with `n + |a| ≥ N`, an error of order
//! `κ^{N−n}`. Only where every fixed value is zero is the slice the formal substitution
//! `κ = 0`, exact through `x^{N−1}`.

use std::fmt;

use weyl_num::Rational;

/// Why a slice could not be taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SliceError {
    /// The variable to keep is not one of the series' variables.
    UnknownVariable(String),
    /// A fixed value names no variable of the series, or the kept variable.
    NotFixable(String),
    /// A monomial does not have one exponent per variable.
    Shape,
    /// A coefficient at or beyond the first unknown total order: the table is not a
    /// total-order truncation at that order.
    BeyondTruncation { exponents: Vec<u32> },
}

impl fmt::Display for SliceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVariable(v) => write!(f, "the series has no variable `{v}`"),
            Self::NotFixable(v) => write!(
                f,
                "`{v}` cannot be fixed: it is not a variable of the series other than the one kept"
            ),
            Self::Shape => write!(f, "a monomial does not have one exponent per variable"),
            Self::BeyondTruncation { exponents } => write!(
                f,
                "the monomial {exponents:?} lies at or beyond the first unknown total order"
            ),
        }
    }
}

impl std::error::Error for SliceError {}

/// The coefficients of `x^0 … x^{N−1}` of the series `terms` over `vars` with every other
/// variable fixed at `at` (unnamed ones at zero), `N` being the first unknown total order.
/// Exact rational arithmetic throughout.
pub fn total_order_slice(
    vars: &[String],
    terms: &[(Vec<u32>, Rational)],
    keep: &str,
    at: &[(String, Rational)],
    first_unknown: u32,
) -> Result<Vec<Rational>, SliceError> {
    let k = vars
        .iter()
        .position(|v| v == keep)
        .ok_or_else(|| SliceError::UnknownVariable(keep.to_string()))?;
    let mut values = vec![Rational::zero(); vars.len()];
    for (name, value) in at {
        match vars.iter().position(|v| v == name) {
            Some(i) if i != k => values[i] = value.clone(),
            _ => return Err(SliceError::NotFixable(name.clone())),
        }
    }
    let mut out = vec![Rational::zero(); first_unknown as usize];
    for (exponents, c) in terms {
        if exponents.len() != vars.len() {
            return Err(SliceError::Shape);
        }
        if exponents.iter().sum::<u32>() >= first_unknown {
            return Err(SliceError::BeyondTruncation {
                exponents: exponents.clone(),
            });
        }
        let mut term = c.clone();
        for (i, (&e, v)) in exponents.iter().zip(&values).enumerate() {
            if i == k || e == 0 {
                continue;
            }
            if v.is_zero() {
                term = Rational::zero();
                break;
            }
            term = &term * &pow(v, e);
        }
        if !term.is_zero() {
            let slot = &mut out[exponents[k] as usize];
            *slot = &*slot + &term;
        }
    }
    Ok(out)
}

fn pow(base: &Rational, exp: u32) -> Rational {
    let mut acc = Rational::one();
    for _ in 0..exp {
        acc = &acc * base;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn vars() -> Vec<String> {
        ["x", "κ₁", "κ₂"].map(String::from).to_vec()
    }

    #[test]
    fn origin_is_the_formal_substitution() {
        // 2 − 2x + 3κ₁² − x κ₁² + 5 x² κ₂, first unknown total order 4.
        let terms = vec![
            (vec![0, 0, 0], q(2, 1)),
            (vec![1, 0, 0], q(-2, 1)),
            (vec![0, 2, 0], q(3, 1)),
            (vec![1, 2, 0], q(-1, 1)),
            (vec![2, 0, 1], q(5, 1)),
        ];
        let s = total_order_slice(&vars(), &terms, "x", &[], 4).unwrap();
        assert_eq!(s, vec![q(2, 1), q(-2, 1), q(0, 1), q(0, 1)]);
        let s = total_order_slice(
            &vars(),
            &terms,
            "x",
            &[("κ₁".into(), q(1, 2)), ("κ₂".into(), q(1, 3))],
            4,
        )
        .unwrap();
        // x⁰: 2 + 3/4; x¹: −2 − 1/4; x²: 5/3.
        assert_eq!(s, vec![q(11, 4), q(-9, 4), q(5, 3), q(0, 1)]);
    }

    #[test]
    fn rejects_bad_inputs() {
        let terms = vec![(vec![2, 2, 0], q(1, 1))];
        assert_eq!(
            total_order_slice(&vars(), &terms, "x", &[], 4),
            Err(SliceError::BeyondTruncation {
                exponents: vec![2, 2, 0]
            })
        );
        assert!(matches!(
            total_order_slice(&vars(), &[], "y", &[], 4),
            Err(SliceError::UnknownVariable(_))
        ));
        assert!(matches!(
            total_order_slice(&vars(), &[], "x", &[("x".into(), q(1, 1))], 4),
            Err(SliceError::NotFixable(_))
        ));
    }
}
