//! The ribbon operator algebra `Ribbon(G)` and the consistency conditions of a gapped
//! boundary. See Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512),
//! Eq. (33) for the vacuum and Eqs. (83), (85), (86) for the four conditions.
//!
//! The algebra has basis `F[g, h]`, `g, h ∈ G`, with
//!
//! ```text
//! F[g, h] · F[g', h'] = δ_{g,g'} F[g, h h']      S[F[g, h]] = F[h, g⁻¹]      T[F[g, h]] = F[g, g h]
//! ```
//!
//! `S` and `T` are linear permutations of the whole `|G|²`-dimensional space. They are not
//! algebra homomorphisms, and `(ST)³ = S²` holds only on the span of commuting pairs;
//! boundary elements are nevertheless sought in the whole space.
//!
//! A boundary element `A` is consistent when `A² = A`, `A Ω = Ω`, `S[A] = A`, `T[A] = A`
//! with the vacuum `Ω = 1/|G| Σ_h F[1, h]`. The known solutions are
//! `A_H^μ = 1/|H| Σ_{h₁,h₂ ∈ H} alt_μ(h₁, h₂) F[h₁, h₂]`, `alt_μ(a, b) = μ(a,b)/μ(b,a)`:
//! for every subgroup with the trivial cocycle (Theorem V.5) and for every abelian
//! subgroup with any cocycle (Theorem V.7). Coefficients are exact in `Q(ζ_n)`.

use std::collections::BTreeMap;

use weyl_num::{Cyclotomic, Rational};

use crate::cohomology::Cocycle;
use weyl_group::group::FinGroup;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RibbonProduct {
    Fixed,
    Endpoint,
}

impl RibbonProduct {
    pub fn source(self, group: &FinGroup, g: u32, h: u32) -> u32 {
        match self {
            Self::Fixed => g,
            Self::Endpoint => group.conjugate(g, group.inverse(h)),
        }
    }
}

impl std::fmt::Display for RibbonProduct {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Fixed => "fixed",
            Self::Endpoint => "endpoint",
        })
    }
}

/// An element of `Ribbon(G)` with coefficients in `Q(ζ_n)`; zero coefficients are not stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RibbonElement {
    n: u32,
    terms: BTreeMap<(u32, u32), Cyclotomic>,
}

#[cfg(test)]
/// Which of the four consistency conditions an element violates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inconsistency {
    NotIdempotent,
    VacuumNotAbsorbed,
    NotSInvariant,
    NotTInvariant,
}

impl RibbonElement {
    pub fn zero(n: u32) -> Self {
        Self {
            n,
            terms: BTreeMap::new(),
        }
    }

    /// `F[g, h]`.
    pub fn basis(n: u32, g: u32, h: u32) -> Self {
        let mut out = Self::zero(n);
        out.add_term(g, h, &Cyclotomic::one(n));
        out
    }

    pub fn order(&self) -> u32 {
        self.n
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn terms(&self) -> impl Iterator<Item = (u32, u32, &Cyclotomic)> {
        self.terms.iter().map(|((g, h), c)| (*g, *h, c))
    }

    pub fn coefficient(&self, g: u32, h: u32) -> Cyclotomic {
        self.terms
            .get(&(g, h))
            .cloned()
            .unwrap_or_else(|| Cyclotomic::zero(self.n))
    }

    pub fn add_term(&mut self, g: u32, h: u32, c: &Cyclotomic) {
        assert_eq!(c.order(), self.n, "RibbonElement cyclotomic field mismatch");
        if c.is_zero() {
            return;
        }
        let sum = match self.terms.get(&(g, h)) {
            Some(old) => old + c,
            None => c.clone(),
        };
        if sum.is_zero() {
            self.terms.remove(&(g, h));
        } else {
            self.terms.insert((g, h), sum);
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "RibbonElement cyclotomic field mismatch");
        let mut out = self.clone();
        for (g, h, c) in rhs.terms() {
            out.add_term(g, h, c);
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "RibbonElement cyclotomic field mismatch");
        let mut out = self.clone();
        for (g, h, c) in rhs.terms() {
            out.add_term(g, h, &-c);
        }
        out
    }

    pub fn scale(&self, by: &Cyclotomic) -> Self {
        assert_eq!(
            by.order(),
            self.n,
            "RibbonElement cyclotomic field mismatch"
        );
        let mut out = Self::zero(self.n);
        for (g, h, c) in self.terms() {
            out.add_term(g, h, &(c * by));
        }
        out
    }

    /// The product on a common path.
    pub fn mul(&self, rhs: &Self, group: &FinGroup) -> Self {
        self.compose(rhs, group, RibbonProduct::Fixed)
    }

    pub fn compose(&self, rhs: &Self, group: &FinGroup, product: RibbonProduct) -> Self {
        let mut out = Self::zero(self.n);
        for (g, h, c) in self.terms() {
            let source = product.source(group, g, h);
            for ((_, h2), c2) in rhs.terms.range((source, 0)..=(source, u32::MAX)) {
                out.add_term(g, group.multiply(h, *h2), &(c * c2));
            }
        }
        out
    }

    pub fn ground(&self, group: &FinGroup) -> Self {
        let mut out = Self::zero(self.n);
        let weight = Rational::new_i64(1, i64::from(group.order)).expect("group is nonempty");
        for (g, h, c) in self.terms().filter(|(g, h, _)| group.commute(*g, *h)) {
            let c = c.scale(&weight);
            for x in 0..group.order {
                out.add_term(group.conjugate(g, x), group.conjugate(h, x), &c);
            }
        }
        out
    }

    /// The modular `S` transformation.
    pub fn s(&self, group: &FinGroup) -> Self {
        let mut out = Self::zero(self.n);
        for (g, h, c) in self.terms() {
            out.add_term(h, group.inverse(g), c);
        }
        out
    }

    /// The modular `T` transformation.
    pub fn t(&self, group: &FinGroup) -> Self {
        let mut out = Self::zero(self.n);
        for (g, h, c) in self.terms() {
            out.add_term(g, group.multiply(g, h), c);
        }
        out
    }

    /// The vacuum projector `Ω = 1/|G| Σ_h F[1, h]`.
    pub fn vacuum(n: u32, group: &FinGroup) -> Self {
        let c = Cyclotomic::from_rational(
            n,
            Rational::new_i64(1, i64::from(group.order)).expect("groups are not empty"),
        );
        let mut out = Self::zero(n);
        for h in 0..group.order {
            out.add_term(0, h, &c);
        }
        out
    }

    /// `A_H^μ` for the subgroup `subgroup` (sorted elements of `G`) and a cocycle on it.
    /// `None` if a value of `alt_μ` lies outside `Q(ζ_n)`.
    pub fn boundary(n: u32, subgroup: &[u32], cocycle: &Cocycle) -> Option<Self> {
        Self::weighted_boundary(n, subgroup, cocycle, |g, _| g)
    }

    pub fn weighted_boundary(
        n: u32,
        subgroup: &[u32],
        cocycle: &Cocycle,
        source: impl Fn(u32, u32) -> u32,
    ) -> Option<Self> {
        let norm = Rational::new_i64(1, subgroup.len() as i64).ok()?;
        let mut out = Self::zero(n);
        for (i, &h1) in subgroup.iter().enumerate() {
            for (j, &h2) in subgroup.iter().enumerate() {
                let alt = Cyclotomic::root_of_unity(
                    n,
                    i64::from(cocycle.transport_phase(
                        i as u32,
                        j as u32,
                        source(i as u32, j as u32),
                    )),
                    cocycle.den,
                )?;
                out.add_term(h1, h2, &alt.scale(&norm));
            }
        }
        Some(out)
    }

    /// The image under conjugation of both labels by `x`: the same boundary seen from a
    /// conjugate subgroup.
    pub fn conjugated(&self, group: &FinGroup, x: u32) -> Self {
        let mut out = Self::zero(self.n);
        for (g, h, c) in self.terms() {
            out.add_term(group.conjugate(g, x), group.conjugate(h, x), c);
        }
        out
    }

    #[cfg(test)]
    /// Check the four consistency conditions, reporting the first that fails.
    pub fn check_boundary(&self, group: &FinGroup) -> Result<(), Inconsistency> {
        let omega = Self::vacuum(self.n, group);
        if self.mul(self, group) != *self {
            return Err(Inconsistency::NotIdempotent);
        }
        if self.mul(&omega, group) != omega {
            return Err(Inconsistency::VacuumNotAbsorbed);
        }
        if self.s(group) != *self {
            return Err(Inconsistency::NotSInvariant);
        }
        if self.t(group) != *self {
            return Err(Inconsistency::NotTInvariant);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohomology::SecondCohomology;

    fn z2z2() -> FinGroup {
        FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2))
    }

    #[test]
    fn modular_maps_are_permutations_with_the_stated_relations() {
        for group in [
            FinGroup::cyclic(4),
            FinGroup::symmetric(3),
            FinGroup::quaternion(),
        ] {
            let n = group.exponent();
            for g in 0..group.order {
                for h in 0..group.order {
                    let f = RibbonElement::basis(n, g, h);
                    // S⁴ = 1 on the whole space.
                    let s4 = f.s(&group).s(&group).s(&group).s(&group);
                    assert_eq!(s4, f);
                    // (ST)³ = S² exactly on commuting pairs.
                    let st = |x: &RibbonElement| x.t(&group).s(&group);
                    let st3 = st(&st(&st(&f)));
                    let s2 = f.s(&group).s(&group);
                    assert_eq!(st3 == s2, group.commute(g, h), "{} {g} {h}", group.name);
                    // The product rule.
                    let p = f.mul(&RibbonElement::basis(n, g, h), &group);
                    assert_eq!(p, RibbonElement::basis(n, g, group.multiply(h, h)));
                    if g != h {
                        assert!(f.mul(&RibbonElement::basis(n, h, g), &group).is_zero());
                    }
                }
            }
            // S is not an algebra map (Eq. 39): a counterexample exists in every group.
            let (a, b) = (RibbonElement::basis(n, 0, 1), RibbonElement::basis(n, 0, 1));
            assert_ne!(
                a.mul(&b, &group).s(&group),
                a.s(&group).mul(&b.s(&group), &group)
            );
            let omega = RibbonElement::vacuum(n, &group);
            assert_eq!(omega.mul(&omega, &group), omega);
        }
    }

    #[test]
    fn every_boundary_of_the_acceptance_groups_is_consistent() {
        // Theorem V.5's A_H and Theorem V.7's alt_μ terms
        // satisfy the four conditions for all (H, ω) of Z₂, Z₂ × Z₂ and S₃.
        for (group, expected) in [
            (FinGroup::cyclic(2), 2),
            (z2z2(), 6),
            (FinGroup::symmetric(3), 4),
        ] {
            let n = group.exponent();
            let mut found = Vec::new();
            for subgroup in group.subgroup_classes() {
                let h = group.subgroup(&subgroup);
                let cohomology = SecondCohomology::compute(&h).unwrap();
                for class in cohomology.classes() {
                    let a =
                        RibbonElement::boundary(n, &subgroup, &cohomology.cocycle(&class)).unwrap();
                    assert_eq!(
                        a.check_boundary(&group),
                        Ok(()),
                        "{} {subgroup:?} {class:?}",
                        group.name
                    );
                    // Conjugate subgroups give consistent elements too.
                    for x in 0..group.order {
                        assert_eq!(a.conjugated(&group, x).check_boundary(&group), Ok(()));
                    }
                    assert!(!found.contains(&a));
                    found.push(a);
                }
            }
            assert_eq!(found.len(), expected, "{}", group.name);
        }
    }

    #[test]
    fn the_tabulated_boundary_terms_are_reproduced() {
        // Li–Yang–Dong, Table I and Eq. (129), call the nontrivial flux e and the pure
        // charge m, opposite to double.rs. Keep the table's names here. Its smooth
        // term is F[1,1] (identity labels) and its rough term is ½ Σ F[a, b].
        let z2 = FinGroup::cyclic(2);
        let smooth = RibbonElement::boundary(2, &[0], &Cocycle::trivial(1)).unwrap();
        assert_eq!(smooth, RibbonElement::basis(2, 0, 0));
        let rough = RibbonElement::boundary(2, &[0, 1], &Cocycle::trivial(2)).unwrap();
        let half = Cyclotomic::from_rational(2, Rational::new_i64(1, 2).unwrap());
        assert!((0..2).all(|a| (0..2).all(|b| rough.coefficient(a, b) == half)));
        assert_eq!(rough.check_boundary(&z2), Ok(()));
        // Table 4, last row: the twisted boundary of Z₂ × Z₂ has coefficient ¼·(±1), with
        // −1 exactly on pairs of distinct non-identity elements.
        let v4 = z2z2();
        let cohomology = SecondCohomology::compute(&v4).unwrap();
        let twisted = RibbonElement::boundary(2, &[0, 1, 2, 3], &cohomology.cocycle(&[1])).unwrap();
        for a in 0..4 {
            for b in 0..4 {
                let sign = if a != 0 && b != 0 && a != b { -1 } else { 1 };
                let expected = Cyclotomic::from_rational(2, Rational::new_i64(sign, 4).unwrap());
                assert_eq!(twisted.coefficient(a, b), expected, "{a} {b}");
            }
        }
    }

    #[test]
    fn each_condition_can_fail_alone() {
        let g = FinGroup::cyclic(2);
        let one = Cyclotomic::one(2);
        let f = |a, b| RibbonElement::basis(2, a, b);
        // 2·F[1,1]: not idempotent.
        assert_eq!(
            f(0, 0)
                .scale(&Cyclotomic::from_i64(2, 2))
                .check_boundary(&g),
            Err(Inconsistency::NotIdempotent)
        );
        // Zero is idempotent but does not absorb the vacuum.
        assert_eq!(
            RibbonElement::zero(2).check_boundary(&g),
            Err(Inconsistency::VacuumNotAbsorbed)
        );
        // F[1,1] + F[x,1]: idempotent, absorbs Ω, but S moves F[x,1] to F[1,x].
        let mut a = f(0, 0);
        a.add_term(1, 0, &one);
        assert_eq!(a.check_boundary(&g), Err(Inconsistency::NotSInvariant));
        // The {1, f} would-be algebra: ½ Σ (−1)^{ab} F[a,b] is S-invariant but not T-invariant.
        let half = Cyclotomic::from_rational(2, Rational::new_i64(1, 2).unwrap());
        let mut fermion = RibbonElement::zero(2);
        for a in 0..2u32 {
            for b in 0..2u32 {
                let sign = if a == 1 && b == 1 {
                    -&half
                } else {
                    half.clone()
                };
                fermion.add_term(a, b, &sign);
            }
        }
        assert_eq!(fermion.mul(&fermion, &g), fermion);
        assert_eq!(
            fermion.check_boundary(&g),
            Err(Inconsistency::NotTInvariant)
        );
    }
}
