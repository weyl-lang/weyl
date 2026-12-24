//! Boson (CCR) normal form: `[a_i, a_j†] = δ_ij`.
//!
//! A word is a product over modes of `(a†)^p a^q`, modes ascending. Different modes
//! commute; on one mode
//! `(a†)^p a^q (a†)^r a^s = Σ_k k! C(q,k) C(r,k) (a†)^{p+r−k} a^{q+s−k}`.
//! The algebra is the untruncated one: a `Boson<nmax>` space is a quotient that the
//! numeric back end applies, never the symbolic kernel.

use smallvec::SmallVec;
use weyl_num::Rational;

use crate::algebra::Grade;
use crate::opalg::{Monomial, Poly};
use crate::scalar::CRational;

/// One mode's factor `(a†)^cre a^ann`, not both zero.
/// When `max_occ > 0`, the mode is truncated to Fock states `|0⟩, …, |max_occ⟩`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoseFactor {
    pub mode: u32,
    pub cre: u16,
    pub ann: u16,
    pub max_occ: u16,
}

/// A normal-ordered boson word.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BoseWord {
    factors: SmallVec<[BoseFactor; 4]>,
}

impl BoseWord {
    /// `(a†_mode)^cre (a_mode)^ann` in the untruncated CCR algebra.
    pub fn power(mode: u32, cre: u16, ann: u16) -> Self {
        Self::power_truncated(mode, cre, ann, 0)
    }

    /// `(a†_mode)^cre (a_mode)^ann`, truncated to `0..=max_occ` when `max_occ > 0`.
    pub fn power_truncated(mode: u32, cre: u16, ann: u16, max_occ: u16) -> Self {
        let mut factors = SmallVec::new();
        if cre != 0 || ann != 0 {
            factors.push(BoseFactor {
                mode,
                cre,
                ann,
                max_occ,
            });
        }
        Self { factors }
    }

    /// The word `Π (a†_mode)^cre (a_mode)^ann` over distinct modes, in any order; factors
    /// with `cre = ann = 0` are dropped. `None` when a mode repeats.
    pub fn from_factors(factors: impl IntoIterator<Item = BoseFactor>) -> Option<Self> {
        let mut factors: SmallVec<[BoseFactor; 4]> = factors
            .into_iter()
            .filter(|f| f.cre != 0 || f.ann != 0)
            .collect();
        factors.sort_unstable_by_key(|f| f.mode);
        if factors.windows(2).any(|w| w[0].mode == w[1].mode) {
            return None;
        }
        Some(Self { factors })
    }

    pub fn factors(&self) -> &[BoseFactor] {
        &self.factors
    }

    /// Change of a U(1) charge that assigns `charge(mode)` to each quantum of a mode,
    /// accumulated in `i128` to avoid overflow.
    pub fn charge_change_i128(&self, charge: impl Fn(u32) -> i64) -> i128 {
        self.factors
            .iter()
            .map(|f| i128::from(charge(f.mode)) * (i128::from(f.cre) - i128::from(f.ann)))
            .sum()
    }

    /// Change of a U(1) charge that assigns `charge(mode)` to each quantum of a mode.
    pub fn charge_change(&self, charge: impl Fn(u32) -> i64) -> i64 {
        i64::try_from(self.charge_change_i128(charge)).expect("boson charge change overflow")
    }
}

fn binomial(n: u16, k: u16) -> Rational {
    let mut out = Rational::one();
    for j in 0..k {
        out =
            &(&out * &Rational::from_i64(i64::from(n - j))) / &Rational::from_i64(i64::from(j + 1));
    }
    out
}

fn factorial_q(n: u16) -> Rational {
    let mut out = Rational::one();
    for j in 2..=n {
        out = &out * &Rational::from_i64(i64::from(j));
    }
    out
}

/// Exact rational multiplication of `(a†)^p a^q · (a†)^r a^s` on the truncated Fock space
/// `span{|0⟩, …, |n_max⟩}`, expressed in the normal-ordered basis `{(a†)^{p'} a^{q'}}`.
///
/// The square roots in the Fock matrix elements cancel identically between the product and
/// the basis operators of the same charge change `Δ = (p − q) + (r − s)`, yielding a
/// unit-diagonal lower-triangular rational system solved by forward substitution.
fn mul_truncated_mode(l: BoseFactor, r: BoseFactor, n_max: u16) -> Vec<(u16, u16, Rational)> {
    if l.cre > n_max || l.ann > n_max || r.cre > n_max || r.ann > n_max {
        return Vec::new();
    }
    let delta = (i32::from(l.cre) - i32::from(l.ann)) + (i32::from(r.cre) - i32::from(r.ann));
    let p0 = delta.max(0) as u16;
    let q0 = (-delta).max(0) as u16;
    let base = p0.max(q0);
    if base > n_max {
        return Vec::new();
    }
    let steps = (n_max - base) as usize;
    let mut coeffs: Vec<Rational> = Vec::with_capacity(steps + 1);
    for u in 0..=steps {
        let u16_u = u as u16;
        let n = q0 + u16_u;
        let v = if n >= r.ann {
            let rem_r = n - r.ann;
            let m = rem_r.checked_add(r.cre);
            if let Some(m) = m
                && m <= n_max
                && m >= l.ann
                && m - l.ann + l.cre <= n_max
            {
                let denom = &factorial_q(rem_r) * &factorial_q(m - l.ann);
                &factorial_q(m) / &denom
            } else {
                Rational::zero()
            }
        } else {
            Rational::zero()
        };
        let mut c = v;
        for (t, prev) in coeffs.iter().enumerate() {
            if !prev.is_zero() {
                c = &c - &(prev / &factorial_q((u - t) as u16));
            }
        }
        coeffs.push(c);
    }
    coeffs
        .into_iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(u, c)| (p0 + u as u16, q0 + u as u16, c))
        .collect()
}

impl Monomial for BoseWord {
    fn known_commuting(&self, rhs: &Self) -> bool {
        self.factors
            .iter()
            .all(|a| rhs.factors.iter().all(|b| a.mode != b.mode || a == b))
    }
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        // Any factor exceeding its own occupation cutoff annihilates the word.
        if self
            .factors
            .iter()
            .chain(rhs.factors.iter())
            .any(|f| f.max_occ > 0 && (f.cre > f.max_occ || f.ann > f.max_occ))
        {
            return;
        }
        // Partial products over the merged mode list.
        let mut partial: Vec<(SmallVec<[BoseFactor; 4]>, Rational)> =
            vec![(SmallVec::new(), Rational::one())];
        let (mut i, mut j) = (0, 0);
        while i < self.factors.len() || j < rhs.factors.len() {
            let left = self.factors.get(i);
            let right = rhs.factors.get(j);
            match (left, right) {
                (Some(l), Some(r)) if l.mode == r.mode => {
                    let cap = match (l.max_occ, r.max_occ) {
                        (0, c) | (c, 0) => c,
                        (a, b) => a.min(b),
                    };
                    let mut next = Vec::with_capacity(partial.len() * 2);
                    if cap > 0 {
                        for (cre, ann, weight) in mul_truncated_mode(*l, *r, cap) {
                            for (factors, c) in &partial {
                                let mut factors = factors.clone();
                                if cre != 0 || ann != 0 {
                                    factors.push(BoseFactor {
                                        mode: l.mode,
                                        cre,
                                        ann,
                                        max_occ: cap,
                                    });
                                }
                                next.push((factors, c * &weight));
                            }
                        }
                    } else {
                        let mut factorial = Rational::one();
                        for k in 0..=l.ann.min(r.cre) {
                            if k > 0 {
                                factorial = &factorial * &Rational::from_i64(i64::from(k));
                            }
                            let weight = &(&factorial * &binomial(l.ann, k)) * &binomial(r.cre, k);
                            let cre = l
                                .cre
                                .checked_add(r.cre - k)
                                .expect("boson creation exponent overflow");
                            let ann = (l.ann - k)
                                .checked_add(r.ann)
                                .expect("boson annihilation exponent overflow");
                            for (factors, c) in &partial {
                                let mut factors = factors.clone();
                                if cre != 0 || ann != 0 {
                                    factors.push(BoseFactor {
                                        mode: l.mode,
                                        cre,
                                        ann,
                                        max_occ: 0,
                                    });
                                }
                                next.push((factors, c * &weight));
                            }
                        }
                    }
                    partial = next;
                    if partial.is_empty() {
                        return;
                    }
                    i += 1;
                    j += 1;
                }
                (Some(l), Some(r)) if l.mode < r.mode => {
                    partial.iter_mut().for_each(|(f, _)| f.push(*l));
                    i += 1;
                }
                (Some(l), None) => {
                    partial.iter_mut().for_each(|(f, _)| f.push(*l));
                    i += 1;
                }
                (_, Some(r)) => {
                    partial.iter_mut().for_each(|(f, _)| f.push(*r));
                    j += 1;
                }
                (None, None) => unreachable!("the loop condition holds"),
            }
        }
        out.extend(
            partial
                .into_iter()
                .map(|(factors, c)| (Self { factors }, CRational::real(c))),
        );
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        let factors = self
            .factors
            .iter()
            .map(|f| BoseFactor {
                mode: f.mode,
                cre: f.ann,
                ann: f.cre,
                max_occ: f.max_occ,
            })
            .collect();
        out.push((Self { factors }, CRational::one()));
    }

    fn grade(&self) -> Grade {
        Grade::Even
    }

    fn support(&self) -> Vec<u32> {
        self.factors.iter().map(|f| f.mode).collect()
    }
}

/// Polynomials in boson creation and annihilation operators, normal-ordered.
pub type BosePoly = Poly<BoseWord>;

impl Poly<BoseWord> {
    /// `a†_mode`.
    pub fn create(mode: u32) -> Self {
        Self::monomial(BoseWord::power(mode, 1, 0), CRational::one())
    }

    /// `a_mode`.
    pub fn annihilate(mode: u32) -> Self {
        Self::monomial(BoseWord::power(mode, 0, 1), CRational::one())
    }

    /// `n_mode = a†_mode a_mode`.
    pub fn number(mode: u32) -> Self {
        Self::monomial(BoseWord::power(mode, 1, 1), CRational::one())
    }

    /// Whether the operator commutes with the charge `Σ charge(mode) n_mode`.
    pub fn conserves(&self, charge: impl Fn(u32) -> i64) -> bool {
        self.terms()
            .all(|(w, _)| w.charge_change_i128(&charge) == 0)
    }

    /// Action on the unnormalized number state `Π_m (a†_m)^{occ[m]} |0⟩`, in the same
    /// unnormalized basis (where `a e_n = n e_{n−1}` and `a† e_n = e_{n+1}`, so the
    /// amplitudes stay rational): `(occupations, amplitude)` pairs, unmerged.
    pub fn apply(&self, occ: &[u32]) -> Vec<(Vec<u32>, CRational)> {
        let mut out = Vec::new();
        'terms: for (word, coeff) in self.terms() {
            let mut state = occ.to_vec();
            let mut amp = Rational::one();
            for f in word.factors() {
                let m = f.mode as usize;
                assert!(m < state.len(), "mode {m} is outside the given state");
                for _ in 0..f.ann {
                    if state[m] == 0 {
                        continue 'terms;
                    }
                    amp = &amp * &Rational::from_i64(i64::from(state[m]));
                    state[m] -= 1;
                }
                state[m] = state[m]
                    .checked_add(u32::from(f.cre))
                    .expect("boson occupation overflow");
            }
            out.push((state, coeff.scale(&amp)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use weyl_num::DetRng;

    use super::*;
    use crate::opalg::OperatorAlgebra;

    type State = BTreeMap<Vec<u32>, CRational>;

    fn apply_state(op: &BosePoly, state: &State) -> State {
        let mut out = State::new();
        for (occ, amp) in state {
            for (image, c) in op.apply(occ) {
                let slot = out.entry(image).or_default();
                *slot = &*slot + &(&c * amp);
            }
        }
        out.retain(|_, c| !c.is_zero());
        out
    }

    #[test]
    fn ccr_relations_hold_in_normal_form() {
        let (a, ad) = (BosePoly::annihilate(0), BosePoly::create(0));
        let (b, bd) = (BosePoly::annihilate(1), BosePoly::create(1));
        assert_eq!(a.commutator(&ad), BosePoly::identity());
        assert!(a.commutator(&bd).is_zero());
        assert!(a.commutator(&b).is_zero());
        // [n, a†] = a†, [n, a] = −a.
        let n = BosePoly::number(0);
        assert_eq!(n.commutator(&ad), ad);
        assert_eq!(n.commutator(&a), a.neg());
        // a² (a†)² = (a†)² a² + 4 a† a + 2.
        let lhs = a.pow(2).mul(&ad.pow(2));
        let rhs = ad
            .pow(2)
            .mul(&a.pow(2))
            .add(&n.scale(&CRational::from_i64(4)))
            .add(&BosePoly::scalar(CRational::from_i64(2)));
        assert_eq!(lhs, rhs);
        // x = a + a† and p = −i(a − a†) are Hermitian with [x, p] = 2i.
        let x = a.add(&ad);
        let p = a.sub(&ad).scale(&-CRational::i());
        assert!(x.is_hermitian() && p.is_hermitian());
        assert_eq!(
            x.commutator(&p),
            BosePoly::scalar(CRational::i().scale(&Rational::from_i64(2)))
        );
        assert!(bd.mul(&a).add(&ad.mul(&b)).conserves(|_| 1));
        assert!(!x.conserves(|_| 1));
    }

    #[test]
    fn random_ccr_products_act_as_the_composition_on_number_states() {
        let mut rng = DetRng::from_u64(0xB05E_0CC2);
        let random = |rng: &mut DetRng| -> BosePoly {
            let mut poly = BosePoly::zero();
            for _ in 0..1 + rng.gen_range(3) {
                let mut term = BosePoly::scalar(CRational::from_i64(rng.gen_range(5) as i64 - 2));
                for _ in 0..rng.gen_range(5) {
                    let mode = rng.gen_range(2) as u32;
                    term = term.mul(&if rng.gen_range(2) == 1 {
                        BosePoly::create(mode)
                    } else {
                        BosePoly::annihilate(mode)
                    });
                }
                poly = poly.add(&term);
            }
            poly
        };
        for case in 0..120u64 {
            let (x, y) = (random(&mut rng), random(&mut rng));
            let occ = vec![rng.gen_range(5) as u32, rng.gen_range(5) as u32];
            let start: State = [(occ, CRational::one())].into_iter().collect();
            assert_eq!(
                apply_state(&x.mul(&y), &start),
                apply_state(&x, &apply_state(&y, &start)),
                "product, case {case}"
            );
            assert_eq!(
                x.mul(&y).adjoint(),
                y.adjoint().mul(&x.adjoint()),
                "case {case}"
            );
        }
    }

    #[test]
    fn truncated_boson_algebra_is_exact_associative_and_hermitian() {
        // Hard-core boson (max_occ = 1): a a† = 1 - a†a, (a†)^2 = 0.
        let ad1 = BosePoly::monomial(BoseWord::power_truncated(0, 1, 0, 1), CRational::one());
        let a1 = BosePoly::monomial(BoseWord::power_truncated(0, 0, 1, 1), CRational::one());
        let n1 = ad1.mul(&a1);
        assert_eq!(a1.mul(&ad1), BosePoly::scalar(CRational::one()).sub(&n1));
        assert!(ad1.mul(&ad1).is_zero());
        assert!(a1.mul(&a1).is_zero());

        // max_occ = 2: a a† = 1 + a†a - (3/2)(a†)^2 a^2, (a†)^3 = 0, and exact associativity
        // across all 9 basis monomials (a†)^p a^q (0 <= p, q <= 2).
        let ad2 = BosePoly::monomial(BoseWord::power_truncated(0, 1, 0, 2), CRational::one());
        let a2 = BosePoly::monomial(BoseWord::power_truncated(0, 0, 1, 2), CRational::one());
        let expected_aa_dag = BosePoly::scalar(CRational::one())
            .add(&BosePoly::monomial(
                BoseWord::power_truncated(0, 1, 1, 2),
                CRational::one(),
            ))
            .add(&BosePoly::monomial(
                BoseWord::power_truncated(0, 2, 2, 2),
                CRational::real(Rational::new_i64(-3, 2).unwrap()),
            ));
        assert_eq!(a2.mul(&ad2), expected_aa_dag);
        assert!(ad2.mul(&ad2).mul(&ad2).is_zero());

        let basis: Vec<BosePoly> = (0..=2u16)
            .flat_map(|p| {
                (0..=2u16).map(move |q| {
                    BosePoly::monomial(BoseWord::power_truncated(0, p, q, 2), CRational::one())
                })
            })
            .collect();
        for x in &basis {
            for y in &basis {
                assert_eq!(x.mul(y).adjoint(), y.adjoint().mul(&x.adjoint()));
                for z in &basis {
                    assert_eq!(x.mul(y).mul(z), x.mul(&y.mul(z)));
                }
            }
        }
    }
}
