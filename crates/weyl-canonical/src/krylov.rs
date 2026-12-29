//! Exact linear dependencies and spectral projections in a polynomial operator basis.
//! The caller supplies the action (e.g. multiplication by H or a commutator)
//! and controls the term and degree budgets.
use crate::{CRational, Monomial, OperatorAlgebra, Poly};
use weyl_num::Rational;

pub struct Krylov<W: Monomial> {
    echelon: Vec<(W, Poly<W>, Vec<CRational>)>,
}

impl<W: Monomial> Default for Krylov<W> {
    fn default() -> Self {
        Self {
            echelon: Vec::new(),
        }
    }
}

impl<W: Monomial> Krylov<W> {
    /// Feed v, A v, … in order until the first monic relation on v.
    pub fn relation(&mut self, vector: &Poly<W>) -> Option<Vec<CRational>> {
        let k = self.echelon.len();
        let mut rest = vector.clone();
        let mut combo = vec![CRational::zero(); k + 1];
        combo[k] = CRational::one();
        for (pivot, reduced, expansion) in &self.echelon {
            let c = rest.coeff(pivot);
            if c.is_zero() {
                continue;
            }
            rest = rest.sub(&reduced.scale(&c));
            for (slot, e) in combo.iter_mut().zip(expansion) {
                *slot = &*slot - &(&c * e);
            }
        }
        let Some((pivot, lead)) = rest.terms().next().map(|(w, c)| (w.clone(), c.clone())) else {
            // v_k is a combination of the earlier ones: Σ_j combo[j] v_j = 0, monic.
            return Some(combo);
        };
        let inv = lead.inv().expect("a stored coefficient is nonzero");
        let expansion = combo.iter().map(|c| c * &inv).collect();
        self.echelon.push((pivot, rest.scale(&inv), expansion));
        None
    }
}

/// Apply the i-th Lagrange projector with distinct roots to a Krylov sequence.
pub fn project<W: Monomial>(krylov: &[Poly<W>], roots: &[Rational], i: usize) -> Poly<W> {
    assert!(krylov.len() >= roots.len());
    let m = &roots[i];
    let mut numer = vec![Rational::one()];
    let mut denom = Rational::one();
    for (k, other) in roots.iter().enumerate() {
        if k == i {
            continue;
        }
        // numer ← numer · (λ − other)
        let mut next = vec![Rational::zero(); numer.len() + 1];
        for (j, c) in numer.iter().enumerate() {
            next[j + 1] = &next[j + 1] + c;
            next[j] = &next[j] - &(c * other);
        }
        numer = next;
        denom = &denom * &(m - other);
    }
    let mut component = Poly::zero();
    for (c, vk) in numer.iter().zip(krylov) {
        component += vk.scale(&CRational::real(c / &denom));
    }
    component
}
