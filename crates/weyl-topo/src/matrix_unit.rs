//! Exact finite-dimensional local operators in the matrix-unit basis.
use std::collections::BTreeMap;
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;

/// One matrix unit `(i, j)`, meaning `|i⟩⟨j|`, per support site, in site order.
type Key = Vec<(u32, u32)>;
type Terms = BTreeMap<Key, Cyclotomic>;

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
        assert!(n > 0 && dim > 0);
        let mut order: Vec<_> = (0..sites.len()).collect();
        order.sort_by_key(|&i| sites[i]);
        let sorted: Vec<_> = order.iter().map(|&i| sites[i]).collect();
        assert!(sorted.windows(2).all(|w| w[0] != w[1]));
        let mut combined = Terms::new();
        for (term, c) in terms {
            assert_eq!(term.len(), sites.len());
            assert_eq!(c.order(), n);
            assert!(term.iter().all(|&(i, j)| i < dim && j < dim));
            accumulate(&mut combined, order.iter().map(|&i| term[i]).collect(), c);
        }
        Self::canonical(n, dim, sorted, combined)
    }
    /// Remove identity tensor factors from sorted sites and combined nonzero terms.
    /// Whether a site is an identity factor does not depend on the other sites, so one
    /// pass in site order reaches the unique minimal support.
    fn canonical(n: u32, dim: u32, mut sites: Vec<u32>, mut terms: Terms) -> Self {
        let mut at = 0;
        while at < sites.len() && !terms.is_empty() {
            match Self::strip_identity(&terms, at, dim) {
                Some(reduced) => {
                    terms = reduced;
                    sites.remove(at);
                }
                None => at += 1,
            }
        }
        if terms.is_empty() {
            sites.clear();
        }
        Self {
            n,
            dim,
            sites,
            terms,
        }
    }
    /// `Some(A)` when the operator is `A ⊗ 1` on slot `at`.
    fn strip_identity(terms: &Terms, at: usize, dim: u32) -> Option<Terms> {
        if !terms.len().is_multiple_of(dim as usize) {
            return None;
        }
        let mut reduced: BTreeMap<Vec<(u32, u32)>, (u32, &Cyclotomic)> = BTreeMap::new();
        for (term, c) in terms {
            if term[at].0 != term[at].1 {
                return None;
            }
            let mut rest = term.clone();
            rest.remove(at);
            let entry = reduced.entry(rest).or_insert((0, c));
            if entry.1 != c {
                return None;
            }
            entry.0 += 1;
        }
        reduced
            .into_iter()
            .map(|(t, (count, c))| (count == dim).then(|| (t, c.clone())))
            .collect()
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
    /// Matrix entries on an explicitly ordered superset of the canonical support.
    pub fn entries_on(&self, sites: &[u32]) -> Terms {
        assert!(sites.windows(2).all(|w| w[0] < w[1]));
        assert!(self.sites.iter().all(|s| sites.binary_search(s).is_ok()));
        self.expanded(sites)
    }
    /// Tensor product on disjoint named supports.
    pub fn tensor_product(&self, rhs: &Self) -> Self {
        assert!(self.sites.iter().all(|s| !rhs.sites.contains(s)));
        self.mul(rhs)
    }
    pub fn trace(&self, total_sites: usize) -> Cyclotomic {
        assert!(total_sites >= self.sites.len());
        let diagonal = self
            .terms
            .iter()
            .filter(|(t, _)| t.iter().all(|(i, j)| i == j))
            .fold(Cyclotomic::zero(self.n), |acc, (_, c)| &acc + c);
        let idle = u32::try_from(total_sites - self.sites.len()).expect("site count fits u32");
        &diagonal * &Cyclotomic::from_i64(self.n, self.dim.into()).pow(idle)
    }
    /// A metric must be real, nonsingular, and have one entry per local state.
    fn is_valid_metric(&self, metric: &[Cyclotomic]) -> bool {
        metric.len() == self.dim as usize
            && metric
                .iter()
                .all(|c| c.order() == self.n && !c.is_zero() && c.conj() == *c)
    }
    /// `(η_I, η_J)` for the matrix unit `|I⟩⟨J|`, with `η = ⊗_s diag(metric)`.
    fn metric_weights(metric: &[Cyclotomic], term: &[(u32, u32)]) -> (Cyclotomic, Cyclotomic) {
        let n = metric[0].order();
        term.iter().fold(
            (Cyclotomic::one(n), Cyclotomic::one(n)),
            |(row, col), &(i, j)| (&row * &metric[i as usize], &col * &metric[j as usize]),
        )
    }
    /// `η B = B† η`, i.e. `η_I B_IJ = conj(B_JI) η_J`, checked entrywise in `O(|terms|)`.
    /// Sites outside the support contribute a common nonzero factor, so the support suffices.
    pub fn is_metric_hermitian(&self, metric: &[Cyclotomic]) -> bool {
        self.is_valid_metric(metric)
            && self.terms.iter().all(|(t, c)| {
                let transposed: Vec<_> = t.iter().map(|&(i, j)| (j, i)).collect();
                self.terms.get(&transposed).is_some_and(|d| {
                    let (row, col) = Self::metric_weights(metric, t);
                    &row * c == &d.conj() * &col
                })
            })
    }
    /// The first matrix unit |I⟩⟨J| violating `weight(I) B_IJ = conj(B_JI) weight(J)`,
    /// with configurations spelled on `sites`, a sorted superset of the support, so
    /// that the callback always sees whole configurations. Weights must be real and
    /// nonzero; a stored entry whose transpose is absent is a defect in both directions.
    pub fn config_metric_defect(
        &self,
        sites: &[u32],
        weight: impl Fn(&[u32]) -> Cyclotomic,
    ) -> Option<Key> {
        let entries = self.entries_on(sites);
        let valid = |w: &Cyclotomic| w.order() == self.n && !w.is_zero() && w.conj() == *w;
        entries
            .iter()
            .find(|(term, coefficient)| {
                let transposed: Key = term.iter().map(|&(i, j)| (j, i)).collect();
                let (row, col): (Vec<_>, Vec<_>) = term.iter().copied().unzip();
                let (wi, wj) = (weight(&row), weight(&col));
                !(valid(&wi)
                    && valid(&wj)
                    && entries
                        .get(&transposed)
                        .is_some_and(|reverse| &wi * *coefficient == &reverse.conj() * &wj))
            })
            .map(|(term, _)| term.clone())
    }
    /// The metric adjoint `η⁻¹ B† η`, entrywise `conj(B_JI) η_J / η_I`: one entry per
    /// term of B, on the same support. The metric must be valid.
    pub fn metric_adjoint(&self, metric: &[Cyclotomic]) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(t, c)| {
                    let (row, col) = Self::metric_weights(metric, t);
                    let entry = &(&c.conj() * &row) * &col.inv().expect("nonsingular metric");
                    (t.iter().map(|&(i, j)| (j, i)).collect(), entry)
                })
                .collect(),
            ..self.clone_shape()
        }
    }
    /// `B† η B = η`, checked as `(η⁻¹ B† η) B = 1`. In finite dimension this already makes
    /// `η⁻¹ B† η` the two-sided inverse, so `B η⁻¹ B† = η⁻¹` follows.
    pub fn is_metric_unitary(&self, metric: &[Cyclotomic]) -> bool {
        self.is_valid_metric(metric)
            && self.metric_adjoint(metric).mul(self) == self.identity_like()
    }
    fn clone_shape(&self) -> Self {
        Self {
            n: self.n,
            dim: self.dim,
            sites: self.sites.clone(),
            terms: Terms::new(),
        }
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
        let mut terms = self.expanded(&sites);
        for (t, c) in rhs.expanded(&sites) {
            accumulate(&mut terms, t, c);
        }
        Self::canonical(self.n, self.dim, sites, terms)
    }
    fn neg(&self) -> Self {
        self.scale(&Cyclotomic::from_i64(self.n, -1))
    }
    /// Scaling by a nonzero factor keeps the support minimal.
    fn scale(&self, by: &Cyclotomic) -> Self {
        assert_eq!(by.order(), self.n);
        if by.is_zero() {
            return self.zero_like();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|(t, c)| (t.clone(), c * by))
                .collect(),
            ..self.clone_shape()
        }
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
        // Index rhs by its row indices on the shared sites, so each lhs term meets only
        // the rhs terms it contracts with: cost follows the output, not |lhs|·|rhs|.
        let shared: Vec<_> = slots.iter().filter_map(|&(i, j)| Some((i?, j?))).collect();
        let mut by_row: BTreeMap<Vec<u32>, Vec<(&Key, &Cyclotomic)>> = BTreeMap::new();
        for (b, cb) in &rhs.terms {
            let key = shared.iter().map(|&(_, j)| b[j].0).collect();
            by_row.entry(key).or_default().push((b, cb));
        }
        let mut terms = Terms::new();
        for (a, ca) in &self.terms {
            let key: Vec<_> = shared.iter().map(|&(i, _)| a[i].1).collect();
            for &(b, cb) in by_row.get(&key).into_iter().flatten() {
                let t = slots
                    .iter()
                    .map(|&slot| match slot {
                        (Some(i), Some(j)) => (a[i].0, b[j].1),
                        (Some(i), None) => a[i],
                        (None, Some(j)) => b[j],
                        (None, None) => unreachable!("slots come from the union"),
                    })
                    .collect();
                accumulate(&mut terms, t, ca * cb);
            }
        }
        Self::canonical(self.n, self.dim, sites, terms)
    }
    /// Transposition keeps keys distinct and the support minimal.
    fn adjoint(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(t, c)| (t.iter().map(|&(i, j)| (j, i)).collect(), c.conj()))
                .collect(),
            ..self.clone_shape()
        }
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

    #[test]
    fn metric_checks_stay_sparse_on_twelve_sites() {
        // `η = ⊗ diag(1, 2, 2)` on 12 sites has 3¹² terms; the checks never build it.
        let n = 4;
        let c = |k| Cyclotomic::from_i64(n, k);
        let metric = [c(1), c(2), c(2)];
        let sites: Vec<u32> = (0..12).collect();
        let up = vec![(1, 0); 12];
        let down = vec![(0, 1); 12];
        // η_I B_IJ = conj(B_JI) η_J with η_I = 2¹², η_J = 1.
        let b =
            MatrixUnitOp::from_terms(n, 3, sites.clone(), [(up.clone(), c(1)), (down, c(4096))]);
        assert!(b.is_metric_hermitian(&metric));
        assert!(!b.is_hermitian());
        let one_sided = MatrixUnitOp::from_terms(n, 3, sites.clone(), [(up, c(1))]);
        assert!(!one_sided.is_metric_hermitian(&metric));
        // A swap of the two weight-2 states on every site preserves η. A unitary has at
        // least d^k terms on its support, so this check is kept to six sites.
        let swap = (0..6).fold(MatrixUnitOp::identity(n, 3), |op, s| {
            op.tensor_product(&MatrixUnitOp::from_terms(
                n,
                3,
                vec![s],
                [
                    (vec![(0, 0)], c(1)),
                    (vec![(1, 2)], c(1)),
                    (vec![(2, 1)], c(1)),
                ],
            ))
        });
        assert_eq!(swap.sites(), &sites[..6]);
        assert!(swap.is_metric_unitary(&metric));
        assert!(swap.is_metric_hermitian(&metric));
    }

    #[test]
    fn configuration_metric_checks_correlated_weights() {
        let phi = &Cyclotomic::root(10, 1) + &Cyclotomic::root(10, -1);
        let t = phi.inv().unwrap();
        let op = MatrixUnitOp::from_terms(
            10,
            2,
            vec![3, 8],
            [
                (vec![(0, 1), (0, 1)], Cyclotomic::one(10)),
                (vec![(1, 0), (1, 0)], t),
            ],
        );
        let weight = |a: &[u32]| {
            if a == [1, 1] {
                phi.clone()
            } else {
                Cyclotomic::one(10)
            }
        };
        assert_eq!(op.config_metric_defect(&[3, 8], weight), None);
        assert!(!op.is_metric_hermitian(&[Cyclotomic::one(10), Cyclotomic::one(10)]));
        assert!(
            op.config_metric_defect(&[3, 8], |_| Cyclotomic::zero(10))
                .is_some()
        );
        // A one-site entry is spelled on both sites; its transpose is missing.
        let broken = op.add(&MatrixUnitOp::ket_bra(10, 2, 3, 0, 1));
        assert!(broken.config_metric_defect(&[3, 8], weight).is_some());
        assert!(
            op.config_metric_defect(&[3, 5, 8], |a| weight(&[a[0], a[2]]))
                .is_none()
        );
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
