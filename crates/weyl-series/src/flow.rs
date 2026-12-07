//! Exact Knetter–Uhrig flow-equation ODE integrator over finite rational-exponential sums.
//!
//! Represents flow functions of the form
//! $$F(l; m) = \sum_{p, q \ge 0} a_{p, q}\, l^p e^{-q l}, \qquad a_{p,q} \in \mathbb{Q},$$
//! and solves the exact Knetter–Uhrig ODE:
//! $$\frac{dF(l; m)}{dl} = -|M(m)|\,F(l; m) + \sum_{m = (m_1, m_2)} \big[\operatorname{sgn} M(m_1) - \operatorname{sgn} M(m_2)\big]\,F(l; m_1)\,F(l; m_2)$$
//! with $F(0; (m_1)) = 1$ for $|m| = 1$ and $F(0; m) = 0$ for $|m| > 1$.

use std::collections::HashMap;
use std::fmt;

use weyl_num::Rational;

/// A single term $a_{p,q}\, l^p e^{-q l}$ in a [`FlowFunc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowTerm {
    pub p: u32,
    pub q: u32,
    pub coeff: Rational,
}

/// Error returned when a flow function contains an uncancelled secular term ($q = 0, p > 0$)
/// as $l \to \infty$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowDivergenceError {
    pub p: u32,
    pub coeff: Rational,
}

impl fmt::Display for FlowDivergenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "pCUT flow diverged: secular term ({}) * l^{} with q = 0 (requires q == 0 => p == 0)",
            self.coeff, self.p
        )
    }
}

impl std::error::Error for FlowDivergenceError {}

/// Finite sum $F(l) = \sum_{p, q \ge 0} a_{p,q}\, l^p e^{-q l}$ with exact rational coefficients,
/// stored canonically sorted by `(q, p)` with zero terms omitted.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FlowFunc {
    terms: Vec<FlowTerm>,
}

impl FlowFunc {
    /// Additive zero flow function $F(l) \equiv 0$.
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Returns `true` if all coefficients are zero.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Base-case $|m| = 1$ flow function $F(l; (m_1)) = e^{-|m_1| l}$ ($F(0) = 1$).
    pub fn unit_exp(q: u32) -> Self {
        Self {
            terms: vec![FlowTerm {
                p: 0,
                q,
                coeff: Rational::one(),
            }],
        }
    }

    /// Base-case $|m| = 1$ flow function for a quasiparticle step $\Delta Q = m_1$.
    pub fn from_single(delta_q: i32) -> Self {
        Self::unit_exp(delta_q.unsigned_abs())
    }

    /// Build a canonical [`FlowFunc`] from arbitrary terms, sorting by `(q, p)`,
    /// merging like terms, and dropping zeros.
    pub fn from_terms(terms: impl IntoIterator<Item = FlowTerm>) -> Self {
        let mut raw: Vec<FlowTerm> = terms.into_iter().filter(|t| !t.coeff.is_zero()).collect();
        if raw.is_empty() {
            return Self::zero();
        }
        raw.sort_by_key(|a| (a.q, a.p));
        let mut merged: Vec<FlowTerm> = Vec::with_capacity(raw.len());
        for term in raw {
            if let Some(last) = merged.last_mut()
                && last.q == term.q
                && last.p == term.p
            {
                last.coeff = last.coeff.clone() + term.coeff;
                if last.coeff.is_zero() {
                    merged.pop();
                }
                continue;
            }
            merged.push(term);
        }
        Self { terms: merged }
    }

    /// Borrow the canonically sorted `(q, p)` nonzero terms.
    pub fn terms(&self) -> &[FlowTerm] {
        &self.terms
    }

    /// Additive negation $-F(l)$.
    pub fn negate(&self) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|t| FlowTerm {
                p: t.p,
                q: t.q,
                coeff: -t.coeff.clone(),
            })
            .collect();
        Self { terms }
    }

    /// Scalar multiplication $c \cdot F(l)$.
    pub fn scale(&self, factor: &Rational) -> Self {
        if factor.is_zero() || self.is_zero() {
            return Self::zero();
        }
        if *factor == Rational::one() {
            return self.clone();
        }
        let terms = self
            .terms
            .iter()
            .map(|t| FlowTerm {
                p: t.p,
                q: t.q,
                coeff: &t.coeff * factor,
            })
            .collect();
        Self { terms }
    }

    /// Exact sum $F(l) + G(l)$.
    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let mut out = Vec::with_capacity(self.terms.len() + other.terms.len());
        let a = &self.terms;
        let b = &other.terms;
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match (a[i].q, a[i].p).cmp(&(b[j].q, b[j].p)) {
                std::cmp::Ordering::Less => {
                    out.push(a[i].clone());
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push(b[j].clone());
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let sum = &a[i].coeff + &b[j].coeff;
                    if !sum.is_zero() {
                        out.push(FlowTerm {
                            p: a[i].p,
                            q: a[i].q,
                            coeff: sum,
                        });
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        Self { terms: out }
    }

    /// Exact product $F(l) \cdot G(l)$.
    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut raw = Vec::with_capacity(self.terms.len() * other.terms.len());
        for ta in &self.terms {
            for tb in &other.terms {
                raw.push(FlowTerm {
                    p: ta
                        .p
                        .checked_add(tb.p)
                        .expect("flow polynomial degree overflow"),
                    q: ta.q.checked_add(tb.q).expect("flow decay rate overflow"),
                    coeff: &ta.coeff * &tb.coeff,
                });
            }
        }
        Self::from_terms(raw)
    }

    /// Evaluate $F(0)$ (sum of coefficients with $p = 0$).
    pub fn eval_at_zero(&self) -> Rational {
        let mut acc = Rational::zero();
        for t in &self.terms {
            if t.p == 0 {
                acc = acc + t.coeff.clone();
            }
        }
        acc
    }

    /// Checked limit $\lim_{l \to \infty} F(l)$: retains $q = 0$ terms and verifies $q = 0 \implies p = 0$.
    pub fn checked_limit_l_inf(&self) -> Result<Rational, FlowDivergenceError> {
        let mut constant = Rational::zero();
        for t in &self.terms {
            if t.q > 0 {
                break;
            }
            if !t.coeff.is_zero() {
                if t.p > 0 {
                    return Err(FlowDivergenceError {
                        p: t.p,
                        coeff: t.coeff.clone(),
                    });
                }
                constant = t.coeff.clone();
            }
        }
        Ok(constant)
    }

    /// Limit $\lim_{l \to \infty} F(l)$ with mandatory secular-term hard assertion (`q == 0 => p == 0`).
    ///
    /// # Panics
    /// Panics immediately if any nonzero term has `q == 0 && p > 0`.
    pub fn limit_l_inf(&self) -> Rational {
        match self.checked_limit_l_inf() {
            Ok(val) => val,
            Err(err) => panic!("{err}"),
        }
    }
}

/// Closed-form integrating-factor ODE solver for
/// $$\frac{dF}{dl} + \mu F = R(l), \qquad F(0) = 0,$$
/// where $\mu = |M(m)| \in \mathbb{Z}_{\ge 0}$ and $R(l) = \sum b_{p,q} l^p e^{-q l}$.
///
/// - **Resonance ($q = \mu$)**: $\int_0^l b_{p,\mu} t^p\,dt\,e^{-\mu l} = \frac{b_{p,\mu}}{p+1} l^{p+1} e^{-\mu l}$.
/// - **Non-resonance ($q \neq \mu$, $\alpha = q - \mu$)**: exact $O(P_q)$ downward recurrence
///   $c_r = \frac{b_{r,q} + (r+1) c_{r+1}}{\alpha}$ emitting $-c_r l^r e^{-q l}$ and $+c_0 e^{-\mu l}$,
///   guaranteeing exact $F(0) = 0$ cancellation.
pub fn integrate_flow_ode(mu: u32, rhs: &FlowFunc) -> FlowFunc {
    if rhs.is_zero() {
        return FlowFunc::zero();
    }
    let terms = rhs.terms();
    let mut raw: Vec<FlowTerm> = Vec::with_capacity(terms.len() * 2);
    let mut i = 0;
    while i < terms.len() {
        let q = terms[i].q;
        let start = i;
        while i < terms.len() && terms[i].q == q {
            i += 1;
        }
        let group = &terms[start..i];
        if q == mu {
            for t in group {
                let p_next = t.p.checked_add(1).expect("flow polynomial degree overflow");
                let coeff = t.coeff.clone() / Rational::from_i64(i64::from(p_next));
                raw.push(FlowTerm {
                    p: p_next,
                    q: mu,
                    coeff,
                });
            }
        } else {
            let alpha = Rational::from_i64((q as i64) - (mu as i64));
            let mut idx = group.len();
            let p_max = group[idx - 1].p;
            let mut c = Rational::zero();
            for r in (0..=p_max).rev() {
                let mut b = Rational::zero();
                if idx > 0 && group[idx - 1].p == r {
                    idx -= 1;
                    b = group[idx].coeff.clone();
                }
                let numer = if c.is_zero() {
                    b
                } else {
                    b + c * Rational::from_i64((r + 1) as i64)
                };
                c = numer / alpha.clone();
                if !c.is_zero() {
                    raw.push(FlowTerm {
                        p: r,
                        q,
                        coeff: -c.clone(),
                    });
                }
            }
            if !c.is_zero() {
                raw.push(FlowTerm {
                    p: 0,
                    q: mu,
                    coeff: c,
                });
            }
        }
    }
    FlowFunc::from_terms(raw)
}

/// Top-order ($M(m) = 0 \implies \mu = 0$) evaluation of $\lim_{l \to \infty} F(l; m)$ directly
/// from the ODE RHS $R(l) = \sum b_{p,q} l^p e^{-q l}$ without building all transient $q > 0$ terms.
///
/// Still verifies the convergence invariant `q == 0 => no nonzero term in rhs` (since any $b_{p,0} \neq 0$
/// would integrate to a secular $\frac{b_{p,0}}{p+1} l^{p+1}$ term).
pub fn integrate_zero_mode_limit(rhs: &FlowFunc) -> Result<Rational, FlowDivergenceError> {
    if rhs.is_zero() {
        return Ok(Rational::zero());
    }
    let terms = rhs.terms();
    let mut total = Rational::zero();
    let mut i = 0;
    while i < terms.len() {
        let q = terms[i].q;
        let start = i;
        while i < terms.len() && terms[i].q == q {
            i += 1;
        }
        let group = &terms[start..i];
        if q == 0 {
            if let Some(bad) = group.iter().find(|t| !t.coeff.is_zero()) {
                let p_next = bad.p + 1;
                return Err(FlowDivergenceError {
                    p: p_next,
                    coeff: bad.coeff.clone() / Rational::from_i64(p_next as i64),
                });
            }
            continue;
        }
        let q_rat = Rational::from_i64(q as i64);
        let mut idx = group.len();
        let p_max = group[idx - 1].p;
        let mut c = Rational::zero();
        for r in (0..=p_max).rev() {
            let mut b = Rational::zero();
            if idx > 0 && group[idx - 1].p == r {
                idx -= 1;
                b = group[idx].coeff.clone();
            }
            let numer = if c.is_zero() {
                b
            } else {
                b + c * Rational::from_i64((r + 1) as i64)
            };
            c = numer / q_rat.clone();
        }
        total = total + c;
    }
    Ok(total)
}

#[inline]
pub(crate) fn sgn_i64(x: i64) -> i64 {
    x.signum()
}

/// Unpruned reference solver for a single sequence $m = (m_1, \dots, m_k)$ using [`FlowFunc`] directly.
///
/// Useful for independent verification against symmetry-canonicalized / pruned tables.
pub fn solve_flow_sequence(seq: &[i32]) -> FlowFunc {
    if seq.is_empty() {
        return FlowFunc::unit_exp(0);
    }
    let mut memo: HashMap<Vec<i32>, FlowFunc> = HashMap::new();
    solve_flow_rec(seq, &mut memo)
}

fn solve_flow_rec(seq: &[i32], memo: &mut HashMap<Vec<i32>, FlowFunc>) -> FlowFunc {
    if let Some(existing) = memo.get(seq) {
        return existing.clone();
    }
    if seq.len() == 1 {
        let f = FlowFunc::from_single(seq[0]);
        memo.insert(seq.to_vec(), f.clone());
        return f;
    }
    let mut rhs = FlowFunc::zero();
    for split in 1..seq.len() {
        let left = &seq[..split];
        let right = &seq[split..];
        let m_left: i64 = left.iter().map(|&x| x as i64).sum();
        let m_right: i64 = right.iter().map(|&x| x as i64).sum();
        let sgn_diff = sgn_i64(m_left) - sgn_i64(m_right);
        if sgn_diff == 0 {
            continue;
        }
        let f_left = solve_flow_rec(left, memo);
        if f_left.is_zero() {
            continue;
        }
        let f_right = solve_flow_rec(right, memo);
        if f_right.is_zero() {
            continue;
        }
        let prod = f_left.mul(&f_right).scale(&Rational::from_i64(sgn_diff));
        rhs = rhs.add(&prod);
    }
    let res = if rhs.is_zero() {
        FlowFunc::zero()
    } else {
        let total_m: i64 = seq.iter().map(|&x| x as i64).sum();
        let mu = u32::try_from(total_m.unsigned_abs()).expect("flow decay rate overflow");
        integrate_flow_ode(mu, &rhs)
    };
    memo.insert(seq.to_vec(), res.clone());
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_order_one_and_two() {
        assert_eq!(solve_flow_sequence(&[]).limit_l_inf(), Rational::one());
        assert_eq!(solve_flow_sequence(&[0]).limit_l_inf(), Rational::one());
        assert_eq!(solve_flow_sequence(&[0, 0]).limit_l_inf(), Rational::zero());

        for n in [1_i32, 2, 3, 5] {
            let f_neg_pos = solve_flow_sequence(&[-n, n]);
            let f_pos_neg = solve_flow_sequence(&[n, -n]);
            assert_eq!(f_neg_pos.eval_at_zero(), Rational::zero());
            assert_eq!(f_pos_neg.eval_at_zero(), Rational::zero());
            assert_eq!(
                f_neg_pos.limit_l_inf(),
                Rational::new_i64(-1, n as i64).unwrap()
            );
            assert_eq!(
                f_pos_neg.limit_l_inf(),
                Rational::new_i64(1, n as i64).unwrap()
            );
        }
    }

    #[test]
    fn resonance_and_non_resonance_cancel_at_zero() {
        // (-2, 0, 2) exercises both resonance (0, 2) -> -l e^{-2l} and non-resonance -> C = +1/4.
        let f = solve_flow_sequence(&[-2, 0, 2]);
        assert_eq!(f.eval_at_zero(), Rational::zero());
        assert_eq!(f.limit_l_inf(), Rational::new_i64(1, 4).unwrap());

        let f_order4 = solve_flow_sequence(&[-2, 0, 0, 2]);
        assert_eq!(f_order4.eval_at_zero(), Rational::zero());
        assert_eq!(f_order4.limit_l_inf(), Rational::new_i64(-1, 8).unwrap());
    }

    #[test]
    fn checked_limit_reports_secular_divergence() {
        let secular = FlowFunc::from_terms([
            FlowTerm {
                p: 0,
                q: 0,
                coeff: Rational::one(),
            },
            FlowTerm {
                p: 1,
                q: 0,
                coeff: Rational::new_i64(1, 2).unwrap(),
            },
        ]);
        let err = secular.checked_limit_l_inf().unwrap_err();
        assert_eq!(err.p, 1);
        assert_eq!(err.coeff, Rational::new_i64(1, 2).unwrap());

        let rhs_with_q0 = FlowFunc::from_terms([FlowTerm {
            p: 0,
            q: 0,
            coeff: Rational::one(),
        }]);
        let err2 = integrate_zero_mode_limit(&rhs_with_q0).unwrap_err();
        assert_eq!(err2.p, 1);
        assert_eq!(err2.coeff, Rational::one());
    }

    #[test]
    #[should_panic(expected = "q == 0 => p == 0")]
    fn limit_l_inf_panics_on_secular_term() {
        let secular = FlowFunc::from_terms([FlowTerm {
            p: 2,
            q: 0,
            coeff: Rational::one(),
        }]);
        let _ = secular.limit_l_inf();
    }
}
