//! Operators on group qudits `Qudit<G>` in normal form.
//!
//! The local space is `C[G]` with basis `|g⟩`. Its operator algebra is spanned by the
//! `|G|²` elements `L^h δ_k` (`δ_k` projects onto `|k⟩`, `L^h|g⟩ = |hg⟩`), with
//!
//! ```text
//! (L^h δ_k)(L^{h'} δ_{k'}) = [k = h'k'] · L^{hh'} δ_{k'} ,      (L^h δ_k)† = L^{h⁻¹} δ_{hk} .
//! ```
//!
//! An operator on several sites is a sum of tensor products of such elements over its
//! support. A site may also carry a bare shift `L^h = Σ_k L^h δ_k`, so that a gauge
//! transformation is one term and not `|G|` per site; the canonical form writes every
//! diagonal part on exactly the sites it depends on. For non-abelian `G` two such operators do not commute up to a phase, so this
//! algebra is `Ungraded`: commutation is decided by computing the commutator on the union
//! of the supports and testing it for zero. [`QuditOp::dense_mod_p`] computes the same
//! operator as a dense matrix over a prime field, by a different route, for cross-checks.

use std::collections::BTreeMap;

use weyl_num::{Cyclotomic, Rational, is_prime_u64, mod_inv_u64};

use crate::group::FinGroup;

/// In a term, the `k` of a site whose factor is `L^h` with no projection: `Σ_k L^h δ_k`.
const ANY: u32 = u32::MAX;

/// An operator on the qudits at `sites`, coefficients in `Q(ζ_n)`.
///
/// Always in canonical form: for every tuple of shifts `h`, the diagonal part is written
/// on exactly the sites it depends on, and the support holds exactly the sites on which
/// the operator is not the identity. Equal operators are equal values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuditOp {
    n: u32,
    /// The support, sorted.
    sites: Vec<u32>,
    /// One `(h, k)` per site of the support, meaning `L^h δ_k` there, or `L^h` if `k` is
    /// [`ANY`].
    terms: BTreeMap<Vec<(u32, u32)>, Cyclotomic>,
}

fn accumulate<K: Ord>(into: &mut BTreeMap<K, Cyclotomic>, key: K, c: &Cyclotomic) {
    match into.get_mut(&key) {
        Some(old) => {
            let sum = &*old + c;
            if sum.is_zero() {
                into.remove(&key);
            } else {
                *old = sum;
            }
        }
        None => {
            if !c.is_zero() {
                into.insert(key, c.clone());
            }
        }
    }
}

/// Run `f` on every completion of `pattern`, whose entries at `open` take all values.
fn for_each_completion(pattern: &mut [u32], open: &[usize], order: u32, f: &mut dyn FnMut(&[u32])) {
    match open.split_first() {
        None => f(pattern),
        Some((first, rest)) => {
            for k in 0..order {
                pattern[*first] = k;
                for_each_completion(pattern, rest, order, f);
            }
            pattern[*first] = ANY;
        }
    }
}

impl QuditOp {
    pub fn zero(n: u32) -> Self {
        Self {
            n,
            sites: Vec::new(),
            terms: BTreeMap::new(),
        }
    }

    /// The identity, with empty support.
    pub fn identity(n: u32) -> Self {
        let mut out = Self::zero(n);
        out.terms.insert(Vec::new(), Cyclotomic::one(n));
        out
    }

    fn single(n: u32, site: u32, entries: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let one = Cyclotomic::one(n);
        Self {
            n,
            sites: vec![site],
            terms: entries
                .into_iter()
                .map(|e| (vec![e], one.clone()))
                .collect(),
        }
    }

    /// `δ_k` on one site.
    pub fn delta(n: u32, site: u32, k: u32) -> Self {
        Self::single(n, site, [(0, k)])
    }

    /// Left multiplication `L^h|g⟩ = |hg⟩`.
    pub fn left(group: &FinGroup, n: u32, site: u32, h: u32) -> Self {
        Self::single(n, site, [(h, ANY)]).normalized(group)
    }

    /// Right multiplication `R^h|g⟩ = |gh⁻¹⟩`.
    pub fn right(group: &FinGroup, n: u32, site: u32, h: u32) -> Self {
        // |k⟩ ↦ |k h⁻¹⟩ = |(k h⁻¹ k⁻¹) k⟩.
        Self::single(
            n,
            site,
            (0..group.order).map(|k| (group.conjugate(group.inverse(h), k), k)),
        )
        .normalized(group)
    }

    /// The Pauli operators of `Qudit<Z₂> ≅ Qubit`: `X = L^1`, `Z = δ_0 − δ_1`, `Y = iXZ`.
    /// `n` must be a multiple of 4 for `Y`.
    pub fn pauli(group: &FinGroup, n: u32, site: u32, axis: char) -> Option<Self> {
        if group.order != 2 {
            return None;
        }
        let x = Self::left(group, n, site, 1);
        let z = Self::delta(n, site, 0).sub(group, &Self::delta(n, site, 1));
        match axis {
            'X' => Some(x),
            'Z' => Some(z),
            'Y' => Some(x.mul(group, &z).scale(&Cyclotomic::root_of_unity(n, 1, 4)?)),
            _ => None,
        }
    }

    pub fn order(&self) -> u32 {
        self.n
    }

    pub fn sites(&self) -> &[u32] {
        &self.sites
    }

    /// The number of terms of the canonical form.
    pub fn n_terms(&self) -> usize {
        self.terms.len()
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// The same operator written on a larger support, the identity elsewhere.
    fn extended(&self, sites: &[u32]) -> Self {
        if self.sites == sites {
            return self.clone();
        }
        let slot: Vec<Option<usize>> = sites
            .iter()
            .map(|s| self.sites.binary_search(s).ok())
            .collect();
        debug_assert_eq!(
            slot.iter().flatten().count(),
            self.sites.len(),
            "the new support contains the old"
        );
        Self {
            n: self.n,
            sites: sites.to_vec(),
            terms: self
                .terms
                .iter()
                .map(|(term, c)| {
                    (
                        slot.iter()
                            .map(|s| s.map_or((0, ANY), |i| term[i]))
                            .collect(),
                        c.clone(),
                    )
                })
                .collect(),
        }
    }

    /// Every term written with a projection on every site of `sites`.
    fn expanded(&self, group: &FinGroup, sites: &[u32]) -> BTreeMap<Vec<(u32, u32)>, Cyclotomic> {
        let full = self.extended(sites);
        let mut out = BTreeMap::new();
        for (term, c) in &full.terms {
            let shifts: Vec<u32> = term.iter().map(|(h, _)| *h).collect();
            let mut pattern: Vec<u32> = term.iter().map(|(_, k)| *k).collect();
            let open: Vec<usize> = (0..pattern.len()).filter(|i| pattern[*i] == ANY).collect();
            for_each_completion(&mut pattern, &open, group.order, &mut |ks| {
                accumulate(
                    &mut out,
                    shifts.iter().copied().zip(ks.iter().copied()).collect(),
                    c,
                );
            });
        }
        out
    }

    fn union(&self, rhs: &Self) -> Vec<u32> {
        let mut sites: Vec<u32> = self.sites.iter().chain(&rhs.sites).copied().collect();
        sites.sort_unstable();
        sites.dedup();
        sites
    }

    /// The canonical form. For each tuple of shifts, the diagonal part is a function of
    /// the basis state; it is tabulated on the sites some term projects on, and then
    /// written without the sites it does not depend on. Which sites a function depends
    /// on is a property of the function, so the result does not depend on how the
    /// operator was written.
    fn normalized(mut self, group: &FinGroup) -> Self {
        let width = self.sites.len();
        let mut by_shift: BTreeMap<Vec<u32>, Vec<(Vec<u32>, Cyclotomic)>> = BTreeMap::new();
        for (term, c) in std::mem::take(&mut self.terms) {
            let (shifts, pattern): (Vec<u32>, Vec<u32>) = term.into_iter().unzip();
            by_shift.entry(shifts).or_default().push((pattern, c));
        }
        for (shifts, patterns) in by_shift {
            // The sites some term projects on.
            let mut fixed: Vec<usize> = (0..width)
                .filter(|i| patterns.iter().any(|(p, _)| p[*i] != ANY))
                .collect();
            let mut table: BTreeMap<Vec<u32>, Cyclotomic> = BTreeMap::new();
            for (mut pattern, c) in patterns {
                let open: Vec<usize> = fixed
                    .iter()
                    .copied()
                    .filter(|i| pattern[*i] == ANY)
                    .collect();
                for_each_completion(&mut pattern, &open, group.order, &mut |ks| {
                    accumulate(&mut table, fixed.iter().map(|i| ks[*i]).collect(), &c);
                });
            }
            // Drop the sites the table does not depend on.
            let mut at = 0;
            while at < fixed.len() && !table.is_empty() {
                let mut reduced: BTreeMap<Vec<u32>, (u32, &Cyclotomic, bool)> = BTreeMap::new();
                for (ks, c) in &table {
                    let mut rest = ks.clone();
                    rest.remove(at);
                    reduced
                        .entry(rest)
                        .and_modify(|(count, first, same)| {
                            *count += 1;
                            *same &= *first == c;
                        })
                        .or_insert((1, c, true));
                }
                if reduced
                    .values()
                    .all(|(count, _, same)| *count == group.order && *same)
                {
                    table = reduced
                        .into_iter()
                        .map(|(rest, (_, c, _))| (rest, c.clone()))
                        .collect();
                    fixed.remove(at);
                } else {
                    at += 1;
                }
            }
            for (ks, c) in table {
                let mut term: Vec<(u32, u32)> = shifts.iter().map(|h| (*h, ANY)).collect();
                for (i, k) in fixed.iter().zip(ks) {
                    term[*i].1 = k;
                }
                self.terms.insert(term, c);
            }
        }
        // The support: the sites on which some term is not the identity.
        if self.terms.is_empty() {
            self.sites.clear();
            return self;
        }
        let keep: Vec<usize> = (0..width)
            .filter(|i| self.terms.keys().any(|t| t[*i] != (0, ANY)))
            .collect();
        if keep.len() < width {
            self.sites = keep.iter().map(|i| self.sites[*i]).collect();
            self.terms = std::mem::take(&mut self.terms)
                .into_iter()
                .map(|(term, c)| (keep.iter().map(|i| term[*i]).collect(), c))
                .collect();
        }
        self
    }

    pub fn add(&self, group: &FinGroup, rhs: &Self) -> Self {
        assert_eq!(
            self.n, rhs.n,
            "QuditOp fields Q(ζ_{}) and Q(ζ_{}) do not mix",
            self.n, rhs.n
        );
        let sites = self.union(rhs);
        let mut out = self.extended(&sites);
        for (term, c) in rhs.extended(&sites).terms {
            accumulate(&mut out.terms, term, &c);
        }
        out.normalized(group)
    }

    /// `c` embedded in the coefficient field `ℚ(ζ_n)`, if it lies in it.
    pub fn lift(&self, c: &Cyclotomic) -> Option<Cyclotomic> {
        if c.order() == self.n {
            return Some(c.clone());
        }
        c.embed(self.n).or_else(|| c.restrict(self.n))
    }

    pub fn scale(&self, by: &Cyclotomic) -> Self {
        assert_eq!(
            self.n,
            by.order(),
            "QuditOp field Q(ζ_{}) and scalar Q(ζ_{}) do not mix",
            self.n,
            by.order()
        );
        if by.is_zero() {
            return Self::zero(self.n);
        }
        Self {
            n: self.n,
            sites: self.sites.clone(),
            terms: self
                .terms
                .iter()
                .map(|(t, c)| (t.clone(), c * by))
                .collect(),
        }
    }

    pub fn sub(&self, group: &FinGroup, rhs: &Self) -> Self {
        self.add(group, &rhs.scale(&Cyclotomic::from_i64(self.n, -1)))
    }

    /// The operator product `self · rhs`.
    ///
    /// Only the sites the two operators share interact: `(L^h δ_k)(L^{h'} δ_{k'})` is
    /// `L^{hh'} δ_{k'}` if `k = h'k'` and zero otherwise, and `δ_k L^{h'} = L^{h'}
    /// δ_{h'⁻¹k}`. On the other sites a term of either factor is carried over as it is.
    pub fn mul(&self, group: &FinGroup, rhs: &Self) -> Self {
        let sites = self.union(rhs);
        let place = |op: &Self| -> Vec<Option<usize>> {
            sites
                .iter()
                .map(|s| op.sites.binary_search(s).ok())
                .collect()
        };
        let (in_a, in_b) = (place(self), place(rhs));
        let shared: Vec<(usize, usize)> = in_a
            .iter()
            .zip(&in_b)
            .filter_map(|(a, b)| Some(((*a)?, (*b)?)))
            .collect();
        // Index the right factor by the basis state it leaves on the shared sites, where
        // it leaves a definite one.
        type Entry<'a> = (&'a Vec<(u32, u32)>, &'a Cyclotomic);
        let mut by_output: BTreeMap<Vec<u32>, Vec<Entry<'_>>> = BTreeMap::new();
        let mut open: Vec<Entry<'_>> = Vec::new();
        for (term, c) in &rhs.terms {
            if shared.iter().any(|(_, j)| term[*j].1 == ANY) {
                open.push((term, c));
            } else {
                let output: Vec<u32> = shared
                    .iter()
                    .map(|(_, j)| group.multiply(term[*j].0, term[*j].1))
                    .collect();
                by_output.entry(output).or_default().push((term, c));
            }
        }
        let mut terms: BTreeMap<Vec<(u32, u32)>, Cyclotomic> = BTreeMap::new();
        let mut combine =
            |term: &Vec<(u32, u32)>, c: &Cyclotomic, term2: &Vec<(u32, u32)>, c2: &Cyclotomic| {
                let mut key: Vec<(u32, u32)> = Vec::with_capacity(sites.len());
                for (a, b) in in_a.iter().zip(&in_b) {
                    key.push(match (a, b) {
                        (Some(i), Some(j)) => {
                            let ((h, k), (h2, k2)) = (term[*i], term2[*j]);
                            let projection = if k == ANY {
                                k2
                            } else if k2 == ANY {
                                group.multiply(group.inverse(h2), k)
                            } else if k == group.multiply(h2, k2) {
                                k2
                            } else {
                                return;
                            };
                            (group.multiply(h, h2), projection)
                        }
                        (Some(i), None) => term[*i],
                        (None, Some(j)) => term2[*j],
                        (None, None) => unreachable!("a site of the union is in one of the two"),
                    });
                }
                accumulate(&mut terms, key, &(c * c2));
            };
        for (term, c) in &self.terms {
            if shared.iter().any(|(i, _)| term[*i].1 == ANY) {
                for (term2, c2) in &rhs.terms {
                    combine(term, c, term2, c2);
                }
            } else {
                let input: Vec<u32> = shared.iter().map(|(i, _)| term[*i].1).collect();
                for (term2, c2) in by_output.get(&input).into_iter().flatten().chain(&open) {
                    combine(term, c, term2, c2);
                }
            }
        }
        Self {
            n: self.n,
            sites,
            terms,
        }
        .normalized(group)
    }

    /// The Hermitian adjoint: `(L^h δ_k)† = L^{h⁻¹} δ_{hk}` and `(L^h)† = L^{h⁻¹}`.
    pub fn adjoint(&self, group: &FinGroup) -> Self {
        Self {
            n: self.n,
            sites: self.sites.clone(),
            terms: self
                .terms
                .iter()
                .map(|(term, c)| {
                    let key = term
                        .iter()
                        .map(|(h, k)| {
                            (
                                group.inverse(*h),
                                if *k == ANY {
                                    ANY
                                } else {
                                    group.multiply(*h, *k)
                                },
                            )
                        })
                        .collect();
                    (key, c.conj())
                })
                .collect(),
        }
        .normalized(group)
    }

    pub fn commutator(&self, group: &FinGroup, rhs: &Self) -> Self {
        self.mul(group, rhs).sub(group, &rhs.mul(group, self))
    }

    pub fn commutes_with(&self, group: &FinGroup, rhs: &Self) -> bool {
        self.commutator(group, rhs).is_zero()
    }

    pub fn is_hermitian(&self, group: &FinGroup) -> bool {
        let norm = self.clone().normalized(group);
        norm.adjoint(group) == norm
    }

    pub fn is_projector(&self, group: &FinGroup) -> bool {
        let norm = self.clone().normalized(group);
        norm.adjoint(group) == norm && norm.mul(group, &norm) == norm
    }

    pub fn is_unitary(&self, group: &FinGroup) -> bool {
        self.mul(group, &self.adjoint(group)) == Self::identity(self.n)
    }

    /// The trace over the qudits at `sites` (which must contain the support).
    pub fn trace(&self, group: &FinGroup, sites: &[u32]) -> Cyclotomic {
        assert!(
            self.sites.iter().all(|s| sites.contains(s)),
            "the trace is over the support at least"
        );
        let order = num_bigint::BigInt::from(group.order);
        let outside = (sites.len() - self.sites.len()) as u32;
        let mut total = Cyclotomic::zero(self.n);
        for (term, c) in &self.terms {
            if term.iter().any(|(h, _)| *h != 0) {
                continue;
            }
            // A site without a projection contributes |G|, one with a projection 1.
            let free = term.iter().filter(|(_, k)| *k == ANY).count() as u32 + outside;
            let mult = weyl_num::Rational::from_bigint(order.pow(free));
            total = &total + &(c * &Cyclotomic::from_rational(self.n, mult));
        }
        total
    }

    /// The matrix of the operator on the qudits at `sites`, entries reduced modulo a prime
    /// `p ≡ 1 (mod n)` under `ζ ↦ ω`. Row and column indices are base-`|G|` numbers with
    /// the first site most significant. Built by acting on basis states, not through the
    /// product rule. Returns `(p, matrix)`.
    pub fn dense_mod_p(&self, group: &FinGroup, sites: &[u32]) -> (u64, Vec<Vec<u64>>) {
        let order = u64::from(group.order);
        let n_sites = u32::try_from(sites.len()).expect("dense_mod_p site count overflow");
        let dim_u64 = order
            .checked_pow(n_sites)
            .expect("dense_mod_p Hilbert dimension overflow");
        let dim = usize::try_from(dim_u64).expect("dense_mod_p Hilbert dimension overflow");
        assert!(
            dim.checked_mul(dim).is_some(),
            "dense_mod_p dense matrix size overflow"
        );
        let full = self.expanded(group, sites);
        let divides_any_denom = |prime: u64| -> bool {
            let p_big = num_bigint::BigUint::from(prime);
            full.iter().any(|(_, c)| {
                c.coeffs()
                    .iter()
                    .any(|q| (q.denom() % &p_big) == num_bigint::BigUint::from(0u32))
            })
        };
        let mut p = (1u64 << 31) / u64::from(self.n) * u64::from(self.n) + 1;
        while !is_prime_u64(p) || divides_any_denom(p) {
            p += u64::from(self.n);
        }
        let pow = |mut b: u64, mut e: u64| {
            let mut out = 1u64;
            while e > 0 {
                if e & 1 == 1 {
                    out = out * b % p;
                }
                b = b * b % p;
                e >>= 1;
            }
            out
        };
        let omega = (2..p)
            .map(|g| pow(g, (p - 1) / u64::from(self.n)))
            .find(|w| self.n == 1 || (1..self.n).all(|k| pow(*w, u64::from(k)) != 1))
            .expect("F_p has an element of order n");
        let reduce = |c: &Cyclotomic| -> u64 {
            c.coeffs().iter().rev().fold(0u64, |acc, q| {
                let num = u64::try_from(q.numer().clone() % p as i64 + p as i64)
                    .expect("non-negative")
                    % p;
                let den = u64::try_from(q.denom().clone() % p).expect("fits");
                (acc * omega + num * mod_inv_u64(den, p).expect("p does not divide a denominator"))
                    % p
            })
        };
        let mut matrix = vec![vec![0u64; dim]; dim];
        for (term, c) in &full {
            // ⊗ L^h δ_k maps the basis state (k_1, …) to (h_1 k_1, …).
            let (mut col, mut row) = (0usize, 0usize);
            for (h, k) in term {
                col = col * order as usize + *k as usize;
                row = row * order as usize + group.multiply(*h, *k) as usize;
            }
            matrix[row][col] = (matrix[row][col] + reduce(c)) % p;
        }
        (p, matrix)
    }
}

/// `Σ_i ops[i]`.
pub fn sum(group: &FinGroup, n: u32, ops: impl IntoIterator<Item = QuditOp>) -> QuditOp {
    ops.into_iter()
        .fold(QuditOp::zero(n), |acc, op| acc.add(group, &op))
}

/// `1/|S| Σ_{g ∈ S} ops(g)`: a group average.
pub fn average(group: &FinGroup, n: u32, over: &[u32], ops: impl Fn(u32) -> QuditOp) -> QuditOp {
    let norm = Cyclotomic::from_rational(
        n,
        Rational::new_i64(1, over.len() as i64).expect("not empty"),
    );
    sum(group, n, over.iter().map(|g| ops(*g))).scale(&norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_mul(a: &[Vec<u64>], b: &[Vec<u64>], p: u64) -> Vec<Vec<u64>> {
        let d = a.len();
        (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| (0..d).fold(0u64, |acc, k| (acc + a[i][k] * b[k][j]) % p))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn single_site_relations() {
        for g in [
            FinGroup::cyclic(3),
            FinGroup::symmetric(3),
            FinGroup::quaternion(),
        ] {
            let n = g.exponent();
            let id = QuditOp::identity(n);
            for a in 0..g.order {
                let (la, ra) = (QuditOp::left(&g, n, 0, a), QuditOp::right(&g, n, 0, a));
                assert!(la.is_unitary(&g) && ra.is_unitary(&g));
                assert_eq!(la.adjoint(&g), QuditOp::left(&g, n, 0, g.inverse(a)));
                for b in 0..g.order {
                    // Both are representations, and left commutes with right.
                    assert_eq!(
                        la.mul(&g, &QuditOp::left(&g, n, 0, b)),
                        QuditOp::left(&g, n, 0, g.multiply(a, b))
                    );
                    assert_eq!(
                        ra.mul(&g, &QuditOp::right(&g, n, 0, b)),
                        QuditOp::right(&g, n, 0, g.multiply(a, b))
                    );
                    assert!(la.commutes_with(&g, &QuditOp::right(&g, n, 0, b)));
                    // L^a δ_b = δ_{ab} L^a.
                    let db = QuditOp::delta(n, 0, b);
                    assert_eq!(
                        la.mul(&g, &db),
                        QuditOp::delta(n, 0, g.multiply(a, b)).mul(&g, &la)
                    );
                    // Left multiplications commute exactly when the elements do.
                    assert_eq!(
                        la.commutes_with(&g, &QuditOp::left(&g, n, 0, b)),
                        g.commute(a, b)
                    );
                    assert_eq!(db.mul(&g, &QuditOp::delta(n, 0, a)).is_zero(), a != b);
                }
                assert!(QuditOp::delta(n, 0, a).is_projector(&g));
            }
            // Σ_k δ_k = 1, and L^1 = 1: the support is trimmed.
            assert_eq!(
                sum(&g, n, (0..g.order).map(|k| QuditOp::delta(n, 0, k))),
                id
            );
            assert_eq!(QuditOp::left(&g, n, 5, 0), id);
            assert!(QuditOp::left(&g, n, 5, 0).sites().is_empty());
            assert_eq!(
                id.trace(&g, &[0, 1]).as_rational(),
                Some(Rational::from_i64(i64::from(g.order).pow(2)))
            );
            // Operators on different sites commute and their supports add.
            let two = QuditOp::left(&g, n, 0, 1).mul(&g, &QuditOp::delta(n, 3, 1));
            assert_eq!(two.sites(), [0, 3]);
            assert!(QuditOp::left(&g, n, 0, 1).commutes_with(&g, &QuditOp::delta(n, 3, 1)));
        }
    }

    #[test]
    fn the_z2_qudit_is_a_qubit() {
        let g = FinGroup::cyclic(2);
        let n = 4;
        let p = |axis| QuditOp::pauli(&g, n, 0, axis).unwrap();
        let (x, y, z) = (p('X'), p('Y'), p('Z'));
        let id = QuditOp::identity(n);
        let i = Cyclotomic::root(4, 1);
        for op in [&x, &y, &z] {
            assert!(op.is_hermitian(&g) && op.is_unitary(&g));
            assert_eq!(op.mul(&g, op), id);
        }
        assert_eq!(x.mul(&g, &y), z.scale(&i));
        assert_eq!(y.mul(&g, &z), x.scale(&i));
        assert_eq!(z.mul(&g, &x), y.scale(&i));
        assert_eq!(
            x.mul(&g, &z),
            z.mul(&g, &x).scale(&Cyclotomic::from_i64(4, -1))
        );
        // The toric-code star and plaquette on shared edges 1, 2 commute.
        let star = [0, 1, 2].iter().fold(id.clone(), |acc, s| {
            acc.mul(&g, &QuditOp::pauli(&g, n, *s, 'X').unwrap())
        });
        let plaq = [1, 2, 3].iter().fold(id.clone(), |acc, s| {
            acc.mul(&g, &QuditOp::pauli(&g, n, *s, 'Z').unwrap())
        });
        assert!(star.commutes_with(&g, &plaq));
        let odd = [2, 3].iter().fold(id.clone(), |acc, s| {
            acc.mul(&g, &QuditOp::pauli(&g, n, *s, 'Z').unwrap())
        });
        assert!(!star.commutes_with(&g, &odd));
        assert!(QuditOp::pauli(&FinGroup::cyclic(3), 3, 0, 'X').is_none());
    }

    #[test]
    fn normal_form_products_agree_with_dense_matrices() {
        // A.10.2 cross-check: the product rule against matrices built from the action on
        // basis states, for random-looking operators on two and three sites.
        for g in [
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            FinGroup::quaternion(),
        ] {
            let n = g.exponent();
            let zeta = Cyclotomic::root(n, 1);
            let a = QuditOp::left(&g, n, 0, 1)
                .mul(&g, &QuditOp::right(&g, n, 1, 2))
                .add(&g, &QuditOp::delta(n, 1, 3).scale(&zeta))
                .add(
                    &g,
                    &QuditOp::left(&g, n, 2, 3).mul(&g, &QuditOp::delta(n, 0, 2)),
                );
            let b = QuditOp::right(&g, n, 0, 3)
                .mul(&g, &QuditOp::left(&g, n, 1, 1))
                .sub(
                    &g,
                    &QuditOp::delta(n, 0, 1)
                        .mul(&g, &QuditOp::left(&g, n, 2, 2))
                        .scale(&zeta.pow(2)),
                );
            let sites = [0, 1, 2];
            let (p, ma) = a.dense_mod_p(&g, &sites);
            let (_, mb) = b.dense_mod_p(&g, &sites);
            assert_eq!(
                a.mul(&g, &b).dense_mod_p(&g, &sites).1,
                mat_mul(&ma, &mb, p),
                "{}",
                g.name
            );
            assert_eq!(
                b.mul(&g, &a).dense_mod_p(&g, &sites).1,
                mat_mul(&mb, &ma, p),
                "{}",
                g.name
            );
            assert!(!a.commutes_with(&g, &b));
            // The adjoint is the conjugate transpose: for the real permutation part,
            // the transpose.
            let perm = QuditOp::left(&g, n, 0, 1).mul(&g, &QuditOp::right(&g, n, 1, 2));
            let (_, m) = perm.dense_mod_p(&g, &[0, 1]);
            let (_, mt) = perm.adjoint(&g).dense_mod_p(&g, &[0, 1]);
            let d = m.len();
            assert!((0..d).all(|i| (0..d).all(|j| m[i][j] == mt[j][i])));
        }
    }
}

/// A [`QuditOp`] together with its group: the operator algebra of `Qudit<G>` behind the
/// common [`OperatorAlgebra`](weyl_canonical::OperatorAlgebra) interface, so the type
/// rules treat it like any other normal form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupQuditOp {
    pub group: std::sync::Arc<FinGroup>,
    pub op: QuditOp,
}

impl GroupQuditOp {
    pub fn new(group: std::sync::Arc<FinGroup>, op: QuditOp) -> Self {
        Self { group, op }
    }

    fn with(&self, op: QuditOp) -> Self {
        Self {
            group: self.group.clone(),
            op,
        }
    }
}

impl weyl_canonical::OperatorAlgebra for GroupQuditOp {
    type Scalar = Cyclotomic;

    fn zero_like(&self) -> Self {
        self.with(QuditOp::zero(self.op.order()))
    }

    fn identity_like(&self) -> Self {
        self.with(QuditOp::identity(self.op.order()))
    }

    fn is_zero(&self) -> bool {
        self.op.is_zero()
    }

    fn add(&self, rhs: &Self) -> Self {
        self.with(self.op.add(&self.group, &rhs.op))
    }

    fn neg(&self) -> Self {
        self.with(self.op.scale(&Cyclotomic::from_i64(self.op.order(), -1)))
    }

    fn scale(&self, by: &Cyclotomic) -> Self {
        self.with(self.op.scale(by))
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.with(self.op.mul(&self.group, &rhs.op))
    }

    fn adjoint(&self) -> Self {
        self.with(self.op.adjoint(&self.group))
    }

    fn n_terms(&self) -> usize {
        self.op.n_terms()
    }
}
