//! Kitaev's quantum double model on a finite oriented lattice with gapped boundaries.
//!
//! Edges carry `Qudit<G>`. An edge from `u` to `v` labelled `g` transforms under vertex
//! gauge transformations as `g ↦ x_u g x_v⁻¹`: at a vertex, outgoing edges are multiplied
//! from the left (`L₊^x = L^x`) and incoming ones from the right (`L₋^x = R^x`). The
//! holonomy of a path is the ordered product of its labels, inverted on edges traversed
//! backwards. A boundary of type `K ≤ G` restricts its edges to `K` (`T_l^K`) and its
//! vertex transformations to `K` (`A_v^K`).
//!
//! Two things are computed here independently of the anyon data: the Hamiltonian terms as
//! [`QuditOp`]s (so that "all terms commute" is checked on operators), and the
//! ground-state degeneracy as the number of gauge orbits of flat configurations.

use std::collections::BTreeMap;

use weyl_num::Cyclotomic;

use crate::group::FinGroup;
use crate::qudit::{QuditOp, average, sum};

/// An oriented cell complex with marked boundary components.
#[derive(Debug, Clone)]
pub struct GaugeLattice {
    pub n_vertices: usize,
    /// `(from, to)` for every edge.
    pub edges: Vec<(u32, u32)>,
    /// Every plaquette as the closed path around it: `(edge, traversed forwards)`.
    pub plaquettes: Vec<Vec<(u32, bool)>>,
    /// The boundary component each vertex lies on, if any.
    pub vertex_boundary: Vec<Option<usize>>,
    /// The boundary component each edge lies on, if any.
    pub edge_boundary: Vec<Option<usize>>,
}

impl GaugeLattice {
    /// A cylinder: `w + 1` rings of `l` vertices joined by `w` rows of rungs. Ring `0` is
    /// boundary component 0 and ring `w` is component 1.
    pub fn cylinder(l: u32, w: u32) -> Self {
        assert!(l >= 1 && w >= 1, "a cylinder needs a ring and a height");
        let vertex = |r: u32, i: u32| r * l + i % l;
        let mut edges = Vec::new();
        let mut edge_boundary = Vec::new();
        let boundary = |r: u32| {
            if r == 0 {
                Some(0)
            } else if r == w {
                Some(1)
            } else {
                None
            }
        };
        // Ring edges first, then rungs.
        for r in 0..=w {
            for i in 0..l {
                edges.push((vertex(r, i), vertex(r, i + 1)));
                edge_boundary.push(boundary(r));
            }
        }
        let ring = |r: u32, i: u32| r * l + i % l;
        let rung_base = (w + 1) * l;
        let rung = |r: u32, i: u32| rung_base + r * l + i % l;
        for r in 0..w {
            for i in 0..l {
                edges.push((vertex(r, i), vertex(r + 1, i)));
                edge_boundary.push(None);
            }
        }
        let mut plaquettes = Vec::new();
        for r in 0..w {
            for i in 0..l {
                plaquettes.push(vec![
                    (ring(r, i), true),
                    (rung(r, i + 1), true),
                    (ring(r + 1, i), false),
                    (rung(r, i), false),
                ]);
            }
        }
        Self {
            n_vertices: ((w + 1) * l) as usize,
            edges,
            plaquettes,
            vertex_boundary: (0..=w)
                .flat_map(|r| (0..l).map(move |_| boundary(r)))
                .collect(),
            edge_boundary,
        }
    }

    /// The gauge transformation by `x` at vertex `v`, on a configuration.
    fn transform(&self, group: &FinGroup, config: &mut [u32], v: u32, x: u32) {
        for (e, (from, to)) in self.edges.iter().enumerate() {
            if *from == v {
                config[e] = group.multiply(x, config[e]);
            }
            if *to == v {
                config[e] = group.multiply(config[e], group.inverse(x));
            }
        }
    }

    fn holonomy(&self, group: &FinGroup, config: &[u32], path: &[(u32, bool)]) -> u32 {
        path.iter().fold(0, |acc, (e, forward)| {
            let g = config[*e as usize];
            group.multiply(acc, if *forward { g } else { group.inverse(g) })
        })
    }

    /// The elements allowed on boundary component `b`.
    fn allowed<'a>(boundaries: &'a [Vec<u32>], b: Option<usize>, all: &'a [u32]) -> &'a [u32] {
        b.map_or(all, |b| boundaries[b].as_slice())
    }

    /// The ground-state degeneracy with the given boundary subgroups: the number of
    /// gauge orbits on flat configurations whose boundary edges lie in the subgroups.
    pub fn ground_state_degeneracy(&self, group: &FinGroup, boundaries: &[Vec<u32>]) -> usize {
        let all: Vec<u32> = (0..group.order).collect();
        let n_edges = self.edges.len();
        // Enumerate edge labellings within the boundary restrictions.
        let choices: Vec<&[u32]> = self
            .edge_boundary
            .iter()
            .map(|b| Self::allowed(boundaries, *b, &all))
            .collect();
        let mut index: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        let mut configs: Vec<Vec<u32>> = Vec::new();
        let mut counter = vec![0usize; n_edges];
        'all: loop {
            let config: Vec<u32> = counter.iter().zip(&choices).map(|(i, c)| c[*i]).collect();
            if self
                .plaquettes
                .iter()
                .all(|p| self.holonomy(group, &config, p) == 0)
            {
                index.insert(config.clone(), configs.len());
                configs.push(config);
            }
            for e in 0..n_edges {
                counter[e] += 1;
                if counter[e] < choices[e].len() {
                    continue 'all;
                }
                counter[e] = 0;
            }
            break;
        }
        // Union–find over the gauge action.
        let mut parent: Vec<usize> = (0..configs.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (i, config) in configs.iter().enumerate() {
            for v in 0..self.n_vertices as u32 {
                for &x in Self::allowed(boundaries, self.vertex_boundary[v as usize], &all) {
                    if x == 0 {
                        continue;
                    }
                    let mut moved = config.clone();
                    self.transform(group, &mut moved, v, x);
                    let j = *index
                        .get(&moved)
                        .expect("gauge transformations preserve the constraints");
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    if a != b {
                        parent[a] = b;
                    }
                }
            }
        }
        (0..configs.len())
            .filter(|i| find(&mut parent, *i) == *i)
            .count()
    }

    /// `A_v^g`: the gauge transformation by `g` at `v` as an operator.
    pub fn vertex_transformation(&self, group: &FinGroup, n: u32, v: u32, g: u32) -> QuditOp {
        let mut op = QuditOp::identity(n);
        for (e, (from, to)) in self.edges.iter().enumerate() {
            if *from == v {
                op = op.mul(group, &QuditOp::left(group, n, e as u32, g));
            }
            if *to == v {
                op = op.mul(group, &QuditOp::right(group, n, e as u32, g));
            }
        }
        op
    }

    /// The vertex term: the average of `A_v^g` over `G`, or over the boundary subgroup.
    pub fn vertex_term(
        &self,
        group: &FinGroup,
        n: u32,
        v: u32,
        boundaries: &[Vec<u32>],
    ) -> QuditOp {
        let all: Vec<u32> = (0..group.order).collect();
        let over = Self::allowed(boundaries, self.vertex_boundary[v as usize], &all);
        average(group, n, over, |g| {
            self.vertex_transformation(group, n, v, g)
        })
    }

    /// The plaquette term: the projector onto trivial holonomy.
    pub fn plaquette_term(&self, group: &FinGroup, n: u32, p: usize) -> QuditOp {
        let path = &self.plaquettes[p];
        let mut distinct: Vec<u32> = path.iter().map(|(e, _)| *e).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let mut config = vec![0u32; self.edges.len()];
        let mut counter = vec![0u32; distinct.len()];
        let mut terms = Vec::new();
        'all: loop {
            for (e, g) in distinct.iter().zip(&counter) {
                config[*e as usize] = *g;
            }
            if self.holonomy(group, &config, path) == 0 {
                terms.push(
                    distinct
                        .iter()
                        .zip(&counter)
                        .fold(QuditOp::identity(n), |acc, (e, g)| {
                            acc.mul(group, &QuditOp::delta(n, *e, *g))
                        }),
                );
            }
            for c in counter.iter_mut() {
                *c += 1;
                if *c < group.order {
                    continue 'all;
                }
                *c = 0;
            }
            break;
        }
        sum(group, n, terms)
    }

    /// The boundary edge term `T_l^K = Σ_{k ∈ K} δ_k`.
    pub fn edge_term(
        &self,
        group: &FinGroup,
        n: u32,
        e: u32,
        boundaries: &[Vec<u32>],
    ) -> Option<QuditOp> {
        let b = self.edge_boundary[e as usize]?;
        Some(sum(
            group,
            n,
            boundaries[b].iter().map(|k| QuditOp::delta(n, e, *k)),
        ))
    }

    /// Every term of `H = −Σ A_v − Σ B_p − Σ A_v^K − Σ T_l^K`, labelled.
    pub fn hamiltonian_terms(
        &self,
        group: &FinGroup,
        n: u32,
        boundaries: &[Vec<u32>],
    ) -> Vec<(String, QuditOp)> {
        let mut out = Vec::new();
        for v in 0..self.n_vertices as u32 {
            out.push((
                format!("A_v[{v}]"),
                self.vertex_term(group, n, v, boundaries),
            ));
        }
        for p in 0..self.plaquettes.len() {
            out.push((format!("B_p[{p}]"), self.plaquette_term(group, n, p)));
        }
        for e in 0..self.edges.len() as u32 {
            if let Some(term) = self.edge_term(group, n, e, boundaries) {
                out.push((format!("T_l[{e}]"), term));
            }
        }
        out
    }

    /// `Tr ∏ terms`: the degeneracy computed from the operators themselves. Exponential
    /// in the number of edges; for the smallest lattices only.
    pub fn degeneracy_from_operators(
        &self,
        group: &FinGroup,
        n: u32,
        boundaries: &[Vec<u32>],
    ) -> Cyclotomic {
        let sites: Vec<u32> = (0..self.edges.len() as u32).collect();
        let product = self
            .hamiltonian_terms(group, n, boundaries)
            .into_iter()
            .fold(QuditOp::identity(n), |acc, (_, term)| acc.mul(group, &term));
        product.trace(group, &sites)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::double::QuantumDouble;
    use weyl_num::Rational;

    fn z2z2() -> FinGroup {
        FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2))
    }

    #[test]
    fn the_cylinder_complex_is_closed() {
        for (l, w) in [(1, 1), (1, 2), (2, 1), (3, 2)] {
            let lattice = GaugeLattice::cylinder(l, w);
            assert_eq!(lattice.n_vertices as u32, (w + 1) * l);
            assert_eq!(lattice.edges.len() as u32, (w + 1) * l + w * l);
            assert_eq!(lattice.plaquettes.len() as u32, w * l);
            // Euler characteristic of a cylinder is 0.
            assert_eq!(
                lattice.n_vertices + lattice.plaquettes.len(),
                lattice.edges.len()
            );
            // Every plaquette is a closed path.
            for path in &lattice.plaquettes {
                let end = |(e, f): (u32, bool)| {
                    let (a, b) = lattice.edges[e as usize];
                    if f { (a, b) } else { (b, a) }
                };
                for i in 0..path.len() {
                    assert_eq!(end(path[i]).1, end(path[(i + 1) % path.len()]).0);
                }
            }
        }
    }

    #[test]
    fn hamiltonian_terms_are_commuting_projectors() {
        // A_v^g is a unitary representation; A_v, B_p, A_v^K, T_l^K are
        // projectors; all terms commute. Checked on operators for every boundary type.
        for (group, l, w) in [
            (FinGroup::cyclic(2), 2, 1),
            (FinGroup::symmetric(3), 1, 1),
            (FinGroup::symmetric(3), 1, 2),
        ] {
            let n = group.exponent();
            let lattice = GaugeLattice::cylinder(l, w);
            for v in 0..lattice.n_vertices as u32 {
                for g in 0..group.order {
                    let a = lattice.vertex_transformation(&group, n, v, g);
                    assert!(a.is_unitary(&group));
                    for h in 0..group.order {
                        let b = lattice.vertex_transformation(&group, n, v, h);
                        assert_eq!(
                            a.mul(&group, &b),
                            lattice.vertex_transformation(&group, n, v, group.multiply(g, h))
                        );
                    }
                }
            }
            let subgroups = group.subgroups();
            for k in &subgroups {
                for k2 in [&subgroups[0], subgroups.last().unwrap(), k] {
                    let boundaries = [k.clone(), k2.clone()];
                    let terms = lattice.hamiltonian_terms(&group, n, &boundaries);
                    for (name, term) in &terms {
                        assert!(
                            term.is_projector(&group),
                            "{}: {name} for {k:?}",
                            group.name
                        );
                    }
                    for (i, (na, a)) in terms.iter().enumerate() {
                        for (nb, b) in &terms[i + 1..] {
                            assert!(
                                a.commutes_with(&group, b),
                                "{}: [{na}, {nb}] for {k:?}, {k2:?}",
                                group.name
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_boundary_term_of_the_wrong_group_does_not_commute() {
        // An edge restricted to a subset that is not a subgroup breaks commutation with
        // the boundary vertex term of Z₃ ≤ S₃.
        let group = FinGroup::symmetric(3);
        let n = group.exponent();
        let lattice = GaugeLattice::cylinder(1, 1);
        let z3 = group.subgroup_classes()[2].clone();
        assert_eq!(z3.len(), 3);
        let vertex = lattice.vertex_term(&group, n, 0, &[z3.clone(), z3.clone()]);
        let good = lattice
            .edge_term(&group, n, 0, &[z3.clone(), z3.clone()])
            .unwrap();
        assert!(vertex.commutes_with(&group, &good));
        // A transposition together with the identity is a subgroup, but not one that the
        // Z₃ vertex term preserves.
        let z2 = group.subgroup_classes()[1].clone();
        let bad = lattice.edge_term(&group, n, 0, &[z2.clone(), z2]).unwrap();
        assert!(!vertex.commutes_with(&group, &bad));
    }

    #[test]
    fn degeneracy_from_orbits_agrees_with_the_trace_of_the_projector() {
        for (group, l, w) in [
            (FinGroup::cyclic(2), 2, 1),
            (FinGroup::cyclic(2), 1, 2),
            (FinGroup::symmetric(3), 1, 1),
        ] {
            let n = group.exponent();
            let lattice = GaugeLattice::cylinder(l, w);
            for k in group.subgroups() {
                for k2 in group.subgroups() {
                    let boundaries = [k.clone(), k2.clone()];
                    let orbits = lattice.ground_state_degeneracy(&group, &boundaries);
                    let trace = lattice.degeneracy_from_operators(&group, n, &boundaries);
                    assert_eq!(
                        trace.as_rational(),
                        Some(Rational::from_i64(orbits as i64)),
                        "{} {k:?} {k2:?}",
                        group.name
                    );
                }
            }
        }
    }

    #[test]
    fn cylinder_degeneracy_is_the_overlap_of_the_lagrangian_algebras() {
        // The lattice count equals Σ_a K_a K'_a from the
        // modular data, for every pair of subgroups (not only up to conjugacy) and
        // independently of the size of the cylinder.
        for group in [FinGroup::cyclic(2), z2z2(), FinGroup::symmetric(3)] {
            let double = QuantumDouble::new(group.clone()).unwrap();
            let trivial = |k: &[u32]| crate::cohomology::Cocycle::trivial(k.len() as u32);
            let subgroups = group.subgroups();
            let multiplicities: Vec<Vec<u32>> = subgroups
                .iter()
                .map(|k| double.multiplicities(k, &trivial(k)).unwrap())
                .collect();
            let shapes: &[(u32, u32)] = if group.order <= 4 {
                &[(1, 1), (2, 1), (1, 2), (2, 2)]
            } else {
                &[(1, 1), (2, 1), (1, 2)]
            };
            for (i, k) in subgroups.iter().enumerate() {
                for (j, k2) in subgroups.iter().enumerate() {
                    let expected =
                        double.cylinder_degeneracy(&multiplicities[i], &multiplicities[j]) as usize;
                    for &(l, w) in shapes {
                        let found = GaugeLattice::cylinder(l, w)
                            .ground_state_degeneracy(&group, &[k.clone(), k2.clone()]);
                        assert_eq!(found, expected, "{} {k:?} {k2:?} on {l}×{w}", group.name);
                    }
                }
            }
        }
    }
}
