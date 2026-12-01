//! Exact finite-dimensional local operators in the matrix-unit basis.
use std::collections::BTreeMap;
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;

type Terms = BTreeMap<Vec<(u32, u32)>, Cyclotomic>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixUnitOp {
    n: u32,
    dim: u32,
    sites: Vec<u32>,
    terms: Terms,
}

pub type LocalSpaceOp = MatrixUnitOp;

fn accumulate(terms: &mut Terms, key: Vec<(u32, u32)>, value: Cyclotomic) {
    let sum = terms
        .get(&key)
        .map_or_else(|| value.clone(), |old| old + &value);
    if sum.is_zero() {
        terms.remove(&key);
    } else {
        terms.insert(key, sum);
    }
}

impl MatrixUnitOp {
    pub fn zero(n: u32, dim: u32) -> Self {
        assert!(n > 0 && dim > 0);
        Self {
            n,
            dim,
            sites: vec![],
            terms: BTreeMap::new(),
        }
    }
    pub fn identity(n: u32, dim: u32) -> Self {
        Self::from_terms(n, dim, vec![], [(vec![], Cyclotomic::one(n))])
    }
    pub fn ket_bra(n: u32, dim: u32, site: u32, i: u32, j: u32) -> Self {
        Self::from_terms(n, dim, vec![site], [(vec![(i, j)], Cyclotomic::one(n))])
    }
    pub fn diag(n: u32, dim: u32, site: u32, weights: &[Cyclotomic]) -> Self {
        assert_eq!(weights.len(), dim as usize);
        Self::from_terms(
            n,
            dim,
            vec![site],
            weights
                .iter()
                .enumerate()
                .map(|(i, c)| (vec![(i as u32, i as u32)], c.clone())),
        )
    }
    /// Sort support, combine repeated terms, and remove all identity tensor factors.
    /// Duplicate sites and out-of-range matrix indices are invalid inputs.
    pub fn from_terms(
        n: u32,
        dim: u32,
        sites: Vec<u32>,
        terms: impl IntoIterator<Item = (Vec<(u32, u32)>, Cyclotomic)>,
    ) -> Self {
        let mut out = Self::zero(n, dim);
        let mut order: Vec<_> = (0..sites.len()).collect();
        order.sort_by_key(|&i| sites[i]);
        out.sites = order.iter().map(|&i| sites[i]).collect();
        assert!(out.sites.windows(2).all(|w| w[0] != w[1]));
        for (term, c) in terms {
            assert_eq!(term.len(), sites.len());
            assert_eq!(c.order(), n);
            assert!(term.iter().all(|&(i, j)| i < dim && j < dim));
            accumulate(&mut out.terms, order.iter().map(|&i| term[i]).collect(), c);
        }
        let mut at = 0;
        while at < out.sites.len() && !out.terms.is_empty() {
            let mut reduced: BTreeMap<Vec<(u32, u32)>, (u32, Cyclotomic)> = BTreeMap::new();
            let mut identity = true;
            for (term, c) in &out.terms {
                if term[at].0 != term[at].1 {
                    identity = false;
                    break;
                }
                let mut rest = term.clone();
                rest.remove(at);
                let entry = reduced.entry(rest).or_insert((0, c.clone()));
                entry.0 += 1;
                if entry.1 != *c {
                    identity = false;
                    break;
                }
            }
            if identity && reduced.values().all(|(count, _)| *count == dim) {
                out.terms = reduced.into_iter().map(|(t, (_, c))| (t, c)).collect();
                out.sites.remove(at);
            } else {
                at += 1;
            }
        }
        if out.terms.is_empty() {
            out.sites.clear();
        }
        out
    }
    pub fn order(&self) -> u32 {
        self.n
    }
    pub fn dim(&self) -> u32 {
        self.dim
    }
    pub fn sites(&self) -> &[u32] {
        &self.sites
    }
    pub fn terms(&self) -> &Terms {
        &self.terms
    }
    fn union(&self, rhs: &Self) -> Vec<u32> {
        assert_eq!((self.n, self.dim), (rhs.n, rhs.dim));
        let mut sites = self.sites.clone();
        sites.extend(&rhs.sites);
        sites.sort_unstable();
        sites.dedup();
        sites
    }
    fn expanded(&self, sites: &[u32]) -> Terms {
        let mut terms = self.terms.clone();
        let mut support = self.sites.clone();
        for (at, &site) in sites.iter().enumerate() {
            if support.get(at) == Some(&site) {
                continue;
            }
            terms = terms
                .into_iter()
                .flat_map(|(term, c)| {
                    (0..self.dim).map(move |k| {
                        let mut t = term.clone();
                        t.insert(at, (k, k));
                        (t, c.clone())
                    })
                })
                .collect();
            support.insert(at, site);
        }
        terms
    }
    /// Tensor product on disjoint named supports.
    pub fn tensor_product(&self, rhs: &Self) -> Self {
        assert!(self.sites.iter().all(|s| !rhs.sites.contains(s)));
        self.mul(rhs)
    }
    pub fn trace(&self, total_sites: usize) -> Cyclotomic {
        assert!(total_sites >= self.sites.len());
        let mut result = Cyclotomic::zero(self.n);
        for (t, c) in &self.terms {
            if t.iter().all(|(i, j)| i == j) {
                result = &result + c;
            }
        }
        for _ in self.sites.len()..total_sites {
            result = &result * &Cyclotomic::from_i64(self.n, self.dim.into());
        }
        result
    }
    fn metric_operator(&self, metric: &[Cyclotomic]) -> Option<Self> {
        if metric.len() != self.dim as usize
            || metric
                .iter()
                .any(|c| c.order() != self.n || c.is_zero() || c.conj() != *c)
        {
            return None;
        }
        Some(self.sites.iter().fold(self.identity_like(), |op, &s| {
            op.tensor_product(&Self::diag(self.n, self.dim, s, metric))
        }))
    }
    /// Checks η_i B_ij = conjugate(B_ji) η_j on the full support.
    /// A metric must be real, nonsingular, and have one entry per local state.
    pub fn is_metric_hermitian(&self, metric: &[Cyclotomic]) -> bool {
        let Some(eta) = self.metric_operator(metric) else {
            return false;
        };
        eta.mul(self) == self.adjoint().mul(&eta)
    }
    pub fn is_metric_unitary(&self, metric: &[Cyclotomic]) -> bool {
        let Some(eta) = self.metric_operator(metric) else {
            return false;
        };
        let inverse: Vec<_> = metric.iter().map(|c| c.inv().unwrap()).collect();
        let inv = self.metric_operator(&inverse).unwrap();
        self.adjoint().mul(&eta).mul(self) == eta && self.mul(&inv).mul(&self.adjoint()) == inv
    }
}

impl OperatorAlgebra for MatrixUnitOp {
    type Scalar = Cyclotomic;
    fn zero_like(&self) -> Self {
        Self::zero(self.n, self.dim)
    }
    fn identity_like(&self) -> Self {
        Self::identity(self.n, self.dim)
    }
    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }
    fn n_terms(&self) -> usize {
        self.terms.len()
    }
    fn add(&self, rhs: &Self) -> Self {
        let sites = self.union(rhs);
        Self::from_terms(
            self.n,
            self.dim,
            sites.clone(),
            self.expanded(&sites)
                .into_iter()
                .chain(rhs.expanded(&sites)),
        )
    }
    fn neg(&self) -> Self {
        self.scale(&Cyclotomic::from_i64(self.n, -1))
    }
    fn scale(&self, by: &Cyclotomic) -> Self {
        assert_eq!(by.order(), self.n);
        Self::from_terms(
            self.n,
            self.dim,
            self.sites.clone(),
            self.terms.iter().map(|(t, c)| (t.clone(), c * by)),
        )
    }
    fn mul(&self, rhs: &Self) -> Self {
        let sites = self.union(rhs);
        let slots: Vec<_> = sites
            .iter()
            .map(|s| {
                (
                    self.sites.binary_search(s).ok(),
                    rhs.sites.binary_search(s).ok(),
                )
            })
            .collect();
        let mut terms = BTreeMap::new();
        for (a, ca) in &self.terms {
            for (b, cb) in &rhs.terms {
                let mut t = Vec::new();
                for &(i, j) in &slots {
                    match (i, j) {
                        (Some(i), Some(j)) if a[i].1 == b[j].0 => t.push((a[i].0, b[j].1)),
                        (Some(_), Some(_)) => break,
                        (Some(i), None) => t.push(a[i]),
                        (None, Some(j)) => t.push(b[j]),
                        _ => unreachable!(),
                    }
                }
                if t.len() == sites.len() {
                    accumulate(&mut terms, t, ca * cb);
                }
            }
        }
        Self::from_terms(self.n, self.dim, sites, terms)
    }
    fn adjoint(&self) -> Self {
        Self::from_terms(
            self.n,
            self.dim,
            self.sites.clone(),
            self.terms
                .iter()
                .map(|(t, c)| (t.iter().map(|&(i, j)| (j, i)).collect(), c.conj())),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FinGroup, FusionData, QuditOp};

    #[test]
    fn matrix_units_form_an_exact_operator_algebra() {
        let e = |s, i, j| MatrixUnitOp::ket_bra(4, 3, s, i, j);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        assert_eq!(
                            e(0, i, j).mul(&e(0, k, l)),
                            if j == k {
                                e(0, i, l)
                            } else {
                                MatrixUnitOp::zero(4, 3)
                            }
                        );
                    }
                }
            }
        }
        let a = e(0, 0, 1).scale(&Cyclotomic::root(4, 1));
        assert_eq!(a.adjoint(), e(0, 1, 0).scale(&Cyclotomic::root(4, -1)));
        assert_eq!(a.adjoint().adjoint(), a);
        assert_eq!(
            e(0, 0, 1).commutator(&e(0, 1, 0)),
            e(0, 0, 0).sub(&e(0, 1, 1))
        );
        assert!(e(0, 1, 1).is_projector());
        assert!(!e(0, 0, 1).is_projector());
        assert!(a.commutes_with(&e(9, 1, 2)));
        let b = e(9, 2, 1).add(&e(0, 1, 0));
        assert_eq!(a.mul(&b).adjoint(), b.adjoint().mul(&a.adjoint()));
        assert_eq!(a.mul(&b.add(&a)), a.mul(&b).add(&a.mul(&a)));
        assert_eq!(a.tensor_product(&e(9, 1, 1)).sites(), &[0, 9]);
    }

    #[test]
    fn canonical_support_and_trace() {
        let one = Cyclotomic::one(4);
        let id = MatrixUnitOp::identity(4, 2);
        assert_eq!(MatrixUnitOp::diag(4, 2, 7, &[one.clone(), one.clone()]), id);
        let a = MatrixUnitOp::ket_bra(4, 2, 3, 0, 1);
        let terms = (0..2)
            .flat_map(|i| (0..2).map(move |j| (vec![(j, j), (0, 1), (i, i)], Cyclotomic::one(4))));
        assert_eq!(MatrixUnitOp::from_terms(4, 2, vec![8, 3, 1], terms), a);
        assert_eq!(a.sub(&a), MatrixUnitOp::zero(4, 2));
        assert_eq!(id.trace(80), Cyclotomic::from_i64(4, 2).pow(80));
        assert!(a.trace(2).is_zero());
        assert_eq!(
            MatrixUnitOp::ket_bra(4, 2, 9, 1, 1).trace(3),
            Cyclotomic::from_i64(4, 4)
        );
        assert_eq!(
            MatrixUnitOp::from_terms(
                4,
                2,
                vec![1],
                [(vec![(0, 0)], one.clone()), (vec![(0, 0)], -&one)]
            ),
            id.zero_like()
        );
        assert_eq!(
            MatrixUnitOp::ket_bra(4, 1, 20, 0, 0),
            MatrixUnitOp::identity(4, 1)
        );
        let partial = MatrixUnitOp::diag(4, 3, 0, &[one.clone(), one.clone(), Cyclotomic::zero(4)]);
        assert_eq!(partial.sites(), &[0]);
        let differing = MatrixUnitOp::diag(4, 2, 0, &[one.clone(), -&one]);
        assert_eq!(differing.sites(), &[0]);
    }

    #[test]
    fn fibonacci_metric_and_tensor_products() {
        let data = FusionData::fibonacci();
        let t = Cyclotomic::root(10, 2) + Cyclotomic::root(10, -2);
        let one = Cyclotomic::one(10);
        assert_eq!(&(&t * &t) + &t, one);
        let metric = [one.clone(), t.clone()];
        let f = MatrixUnitOp::from_terms(
            10,
            2,
            vec![0],
            [
                (vec![(0, 0)], t.clone()),
                (vec![(0, 1)], t.clone()),
                (vec![(1, 0)], one.clone()),
                (vec![(1, 1)], -&t),
            ],
        );
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(
                    f.terms[&vec![(i, j)]],
                    data.f(1, 1, 1, 1, (i as usize, 0, 0), (j as usize, 0, 0))
                );
            }
        }
        assert!(!f.is_hermitian());
        assert!(f.is_metric_hermitian(&metric));
        assert!(f.is_metric_unitary(&metric));
        assert_eq!(f.mul(&f), f.identity_like());
        let second = MatrixUnitOp::from_terms(10, 2, vec![5], f.terms.clone());
        assert!(f.tensor_product(&second).is_metric_hermitian(&metric));
        assert!(f.tensor_product(&second).is_metric_unitary(&metric));
        assert!(!f.is_metric_hermitian(&[one.clone(), one.clone()]));
        assert!(
            !f.scale(&Cyclotomic::from_i64(10, 2))
                .is_metric_unitary(&metric)
        );
        assert!(!f.is_metric_unitary(&[one.clone(), Cyclotomic::zero(10)]));
        assert!(!f.is_metric_hermitian(&[one]));
        let phase = MatrixUnitOp::identity(10, 2).scale(&Cyclotomic::root(10, 1));
        assert!(phase.is_metric_unitary(&metric));
        assert!(!phase.is_metric_hermitian(&metric));
    }

    fn as_qudit(op: &MatrixUnitOp, group: &FinGroup) -> QuditOp {
        op.terms.iter().fold(QuditOp::zero(op.n), |sum, (term, c)| {
            let monomial =
                op.sites
                    .iter()
                    .zip(term)
                    .fold(QuditOp::identity(op.n), |prod, (&s, &(i, j))| {
                        let h = group.multiply(i, group.inverse(j));
                        prod.mul(
                            group,
                            &QuditOp::left(group, op.n, s, h)
                                .mul(group, &QuditOp::delta(op.n, s, j)),
                        )
                    });
            sum.add(group, &monomial.scale(c))
        })
    }

    #[test]
    fn s3_cross_check_with_group_qudits() {
        let g = FinGroup::symmetric(3);
        let n = g.exponent();
        let make = |seed: u32| {
            MatrixUnitOp::from_terms(
                n,
                6,
                vec![7, 2],
                (0..18).map(|k| {
                    (
                        vec![
                            ((k + seed) % 6, (k * 3 + seed) % 6),
                            ((k * 5 + seed) % 6, (k + 2 * seed) % 6),
                        ],
                        Cyclotomic::root(n, k as i64),
                    )
                }),
            )
            .add(&MatrixUnitOp::ket_bra(n, 6, 2, seed % 6, (seed + 1) % 6))
        };
        for seed in 0..6 {
            let (a, b) = (make(seed), make(seed + 1));
            let (qa, qb) = (as_qudit(&a, &g), as_qudit(&b, &g));
            assert_eq!(as_qudit(&a.mul(&b), &g), qa.mul(&g, &qb));
            assert_eq!(as_qudit(&a.add(&b), &g), qa.add(&g, &qb));
            assert_eq!(as_qudit(&a.adjoint(), &g), qa.adjoint(&g));
            assert_eq!(as_qudit(&a.commutator(&b), &g), qa.commutator(&g, &qb));
            assert_eq!(a.trace(2), qa.trace(&g, &[2, 7]));
        }
    }

    #[test]
    #[should_panic]
    fn rejects_duplicate_support() {
        MatrixUnitOp::from_terms(4, 2, vec![1, 1], []);
    }

    #[test]
    #[should_panic]
    fn rejects_out_of_range_indices() {
        MatrixUnitOp::ket_bra(4, 2, 0, 2, 0);
    }
}
