//! Group-cohomology fixed points on oriented, branched triangulations.
//!
//! On the closed tetrahedral sphere, D(h)=∏_[ijk] ν(1,h_i,h_j,h_k)^orientation
//! is invariant under simultaneous left translation. Thus D P⁺_v D† has the physical
//! on-site bulk symmetry. On an open triangle we explicitly use the dressed symmetry
//! D L_g D†; this finite-patch construction is distinct from the anomalous CZX edge.
use crate::{FinGroup, MatrixUnitOp, NCocycle};
use weyl_canonical::OperatorAlgebra;
use weyl_num::{Cyclotomic, Rational};

#[derive(Debug, Clone)]
pub struct SptModel {
    pub group: FinGroup,
    pub omega: NCocycle,
    pub faces: Vec<([usize; 3], i32)>,
    pub sites: usize,
    pub closed: bool,
    pub projectors: Vec<MatrixUnitOp>,
    pub symmetries: Vec<MatrixUnitOp>,
    pub hamiltonian: MatrixUnitOp,
}
fn configurations(m: u32, sites: usize) -> Vec<Vec<u32>> {
    (0..m.pow(sites as u32))
        .map(|mut k| {
            let mut a = vec![0; sites];
            for x in a.iter_mut().rev() {
                *x = k % m;
                k /= m;
            }
            a
        })
        .collect()
}
impl SptModel {
    /// The boundary of an oriented tetrahedron, branched by the vertex order 0<1<2<3.
    pub fn new(group: FinGroup, omega: NCocycle) -> Result<Self, String> {
        Self::build(
            group,
            omega,
            4,
            vec![
                ([1, 2, 3], 1),
                ([0, 2, 3], -1),
                ([0, 1, 3], 1),
                ([0, 1, 2], -1),
            ],
            true,
        )
    }
    /// A single branched triangle with symmetry D L_g D†. Its unique symmetric state
    /// uses this dressed action; it does not supply a gapped symmetric CZX edge.
    pub fn dressed_patch(group: FinGroup, omega: NCocycle) -> Result<Self, String> {
        Self::build(group, omega, 3, vec![([0, 1, 2], 1)], false)
    }
    fn build(
        group: FinGroup,
        omega: NCocycle,
        sites: usize,
        faces: Vec<([usize; 3], i32)>,
        closed: bool,
    ) -> Result<Self, String> {
        if omega.degree != 3 || !omega.is_cocycle(&group) {
            return Err("SPT requires a normalized 3-cocycle".into());
        }
        if group
            .order
            .checked_pow(sites as u32)
            .is_none_or(|n| n > 4096)
        {
            return Err("SPT patch exceeds 4096 configurations".into());
        }
        let m = group.order;
        let n = omega.den;
        let states = configurations(m, sites);
        let support: Vec<_> = (0..sites as u32).collect();
        let phase = |a: &[u32]| {
            let power = faces
                .iter()
                .map(|([i, j, k], sign)| {
                    i64::from(*sign)
                        * i64::from(omega.value(&[
                            a[*i],
                            group.multiply(group.inverse(a[*i]), a[*j]),
                            group.multiply(group.inverse(a[*j]), a[*k]),
                        ]))
                })
                .sum::<i64>();
            Cyclotomic::root(n, power)
        };
        let norm = Rational::new_i64(1, i64::from(m)).unwrap();
        let projectors: Vec<_> = (0..sites)
            .map(|v| {
                MatrixUnitOp::from_terms(
                    n,
                    m,
                    support.clone(),
                    states.iter().flat_map(|a| {
                        let phase = &phase;
                        let norm = &norm;
                        (0..m).map(move |h| {
                            let mut b = a.clone();
                            b[v] = h;
                            (
                                b.iter().zip(a).map(|(i, j)| (*i, *j)).collect(),
                                (&phase(&b) * &phase(a).conj()).scale(norm),
                            )
                        })
                    }),
                )
            })
            .collect();
        let symmetries = (0..m)
            .map(|g| {
                MatrixUnitOp::from_terms(
                    n,
                    m,
                    support.clone(),
                    states.iter().map(|a| {
                        let b: Vec<_> = a.iter().map(|h| group.multiply(g, *h)).collect();
                        let weight = if closed {
                            Cyclotomic::one(n)
                        } else {
                            &phase(&b) * &phase(a).conj()
                        };
                        (b.iter().zip(a).map(|(i, j)| (*i, *j)).collect(), weight)
                    }),
                )
            })
            .collect();
        let hamiltonian = projectors
            .iter()
            .fold(MatrixUnitOp::zero(n, m), |h, p| h.sub(p));
        let out = Self {
            group,
            omega,
            faces,
            sites,
            closed,
            projectors,
            symmetries,
            hamiltonian,
        };
        out.verify()?;
        Ok(out)
    }
    /// Exact operator identities and the trace of the joint ground-space projector.
    pub fn verify(&self) -> Result<(), String> {
        let id = MatrixUnitOp::identity(self.omega.den, self.group.order);
        let mut ground = id.clone();
        for (i, p) in self.projectors.iter().enumerate() {
            if !p.is_projector() || !p.is_hermitian() {
                return Err(format!("P_{i} is not a Hermitian projector"));
            }
            for q in &self.projectors[..i] {
                if !p.commutes_with(q) {
                    return Err("SPT projectors do not commute".into());
                }
            }
            ground = ground.mul(p);
        }
        if !ground.trace(self.sites).is_one() {
            return Err("SPT ground space is not one-dimensional".into());
        }
        for (g, u) in self.symmetries.iter().enumerate() {
            if u.mul(&u.adjoint()) != id {
                return Err(format!("U_{g} is not unitary"));
            }
            for (h, v) in self.symmetries.iter().enumerate() {
                if u.mul(v) != self.symmetries[self.group.multiply(g as u32, h as u32) as usize] {
                    return Err("SPT symmetry is not a representation".into());
                }
            }
            for p in &self.projectors {
                if !u.commutes_with(p) {
                    return Err("SPT symmetry does not commute with vertex projector".into());
                }
            }
        }
        Ok(())
    }
    pub fn ground_state_degeneracy(&self) -> Cyclotomic {
        self.projectors
            .iter()
            .fold(
                MatrixUnitOp::identity(self.omega.den, self.group.order),
                |a, p| a.mul(p),
            )
            .trace(self.sites)
    }
}

/// The edge action of the group-cohomology SPT on a ring of `sites` boundary spins,
/// derived from ω: U_g|h⟩ = ∏_i ω(g, h_i, h_i⁻¹h_{i+1}) |gh⟩.
///
/// Each factor is ν(g⁻¹, 1, h_i, h_{i+1}): the phase that the on-site L_g leaves on the cone
/// disk ∏_i ν(1, h_c, h_i, h_{i+1}), independent of the bulk spin h_c by the cocycle
/// identity. For ℤ₂ and the nontrivial ω this is the CZX edge (∏X)(∏CZ), up to the on-site ∏Z.
pub fn edge_symmetry(
    group: &FinGroup,
    omega: &NCocycle,
    sites: usize,
) -> Result<Vec<MatrixUnitOp>, String> {
    if omega.degree != 3 || !omega.is_cocycle(group) {
        return Err("SPT edge requires a normalized 3-cocycle".into());
    }
    let sites_u32 = u32::try_from(sites).map_err(|_| {
        "SPT edge needs a ring of at least 3 sites and at most 4096 configurations".to_string()
    })?;
    if !(3..=4096).contains(&sites) || group.order.checked_pow(sites_u32).is_none_or(|n| n > 4096) {
        return Err(
            "SPT edge needs a ring of at least 3 sites and at most 4096 configurations".into(),
        );
    }
    let n = omega.den;
    let states = configurations(group.order, sites);
    let symmetries: Vec<_> = (0..group.order)
        .map(|g| {
            MatrixUnitOp::from_terms(
                n,
                group.order,
                (0..sites as u32).collect(),
                states.iter().map(|h| {
                    let power = (0..sites)
                        .map(|i| {
                            let (a, b) = (h[i], h[(i + 1) % sites]);
                            i64::from(omega.value(&[g, a, group.multiply(group.inverse(a), b)]))
                        })
                        .sum::<i64>();
                    (
                        h.iter().map(|x| (group.multiply(g, *x), *x)).collect(),
                        Cyclotomic::root(n, power),
                    )
                }),
            )
        })
        .collect();
    let id = MatrixUnitOp::identity(n, group.order);
    for (g, u) in symmetries.iter().enumerate() {
        if u.mul(&u.adjoint()) != id {
            return Err(format!("edge U_{g} is not unitary"));
        }
        for (h, v) in symmetries.iter().enumerate() {
            if u.mul(v) != symmetries[group.multiply(g as u32, h as u32) as usize] {
                return Err("edge symmetry is not a representation".into());
            }
        }
    }
    Ok(symmetries)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::GroupCohomology;
    fn onsite(group: &FinGroup, n: u32, g: u32, sites: usize) -> MatrixUnitOp {
        (0..sites as u32).fold(MatrixUnitOp::identity(n, group.order), |u, s| {
            u.tensor_product(&MatrixUnitOp::from_terms(
                n,
                group.order,
                vec![s],
                (0..group.order).map(|h| (vec![(group.multiply(g, h), h)], Cyclotomic::one(n))),
            ))
        })
    }
    fn generator(m: u32) -> NCocycle {
        GroupCohomology::compute(&FinGroup::cyclic(m), 3)
            .unwrap()
            .generator(0)
            .unwrap()
    }
    #[test]
    fn closed_fixed_points_and_dressed_patches() {
        for m in [2, 3] {
            let g = FinGroup::cyclic(m);
            for omega in [NCocycle::trivial(m, 3), generator(m)] {
                let bulk = SptModel::new(g.clone(), omega.clone()).unwrap();
                assert!(bulk.ground_state_degeneracy().is_one());
                for h in 0..m {
                    assert_eq!(bulk.symmetries[h as usize], onsite(&g, omega.den, h, 4));
                }
                let patch = SptModel::dressed_patch(g.clone(), omega.clone()).unwrap();
                if omega.den == 1 {
                    assert_eq!(patch.symmetries[1], onsite(&g, 1, 1, 3));
                } else {
                    assert_ne!(patch.symmetries[1], onsite(&g, omega.den, 1, 3));
                }
            }
        }
    }
    /// ω enters the bulk: the ground state on the tetrahedral sphere is
    /// Σ_h ν(h₀,h₁,h₂,h₃)|h⟩, so the projectors differ from the trivial paramagnet.
    #[test]
    fn bulk_ground_state_is_the_cocycle_wavefunction() {
        for m in [2, 3] {
            let g = FinGroup::cyclic(m);
            let omega = generator(m);
            let n = omega.den;
            let twisted = SptModel::new(g.clone(), omega.clone()).unwrap();
            let flat = Rational::new_i64(1, i64::from(m)).unwrap();
            assert!(
                twisted.projectors[0]
                    .entries_on(&[0, 1, 2, 3])
                    .values()
                    .any(|c| c.as_rational() != Some(flat.clone()))
            );
            let states = configurations(m, 4);
            let psi: Vec<_> = states
                .iter()
                .map(|h| {
                    Cyclotomic::root(
                        n,
                        i64::from(omega.value(&[
                            g.multiply(g.inverse(h[0]), h[1]),
                            g.multiply(g.inverse(h[1]), h[2]),
                            g.multiply(g.inverse(h[2]), h[3]),
                        ])),
                    )
                })
                .collect();
            let norm = Rational::new_i64(1, i64::from(m.pow(4))).unwrap();
            let ground = MatrixUnitOp::from_terms(
                n,
                m,
                (0..4).collect(),
                states.iter().enumerate().flat_map(|(i, b)| {
                    let (psi, norm) = (&psi, &norm);
                    states.iter().enumerate().map(move |(j, a)| {
                        (
                            b.iter().zip(a).map(|(x, y)| (*x, *y)).collect(),
                            (&psi[i] * &psi[j].conj()).scale(norm),
                        )
                    })
                }),
            );
            let product = twisted
                .projectors
                .iter()
                .fold(MatrixUnitOp::identity(n, m), |a, p| a.mul(p));
            assert_eq!(product, ground);
        }
    }
    #[test]
    fn edge_symmetry_is_derived_from_omega() {
        let z2 = FinGroup::cyclic(2);
        let trivial = edge_symmetry(&z2, &NCocycle::trivial(2, 3), 4).unwrap();
        assert_eq!(trivial[1], onsite(&z2, 1, 1, 4));
        let u = &edge_symmetry(&z2, &generator(2), 4).unwrap()[1];
        // (∏X)(∏CZ)(∏Z): the CZX edge with an on-site Z, in the order the matrix acts.
        let czx_z = MatrixUnitOp::from_terms(
            2,
            2,
            (0..4).collect(),
            configurations(2, 4).into_iter().map(|a| {
                let sign: u32 = (0..4).map(|i| a[i] * a[(i + 1) % 4] + a[i]).sum();
                (
                    a.iter().map(|h| (1 - h, *h)).collect(),
                    Cyclotomic::root(2, i64::from(sign)),
                )
            }),
        );
        assert_eq!(*u, czx_z);
        assert_eq!(u.mul(u), u.identity_like());
        // A product of one-site phases has vanishing mixed phase ratio; the derived edge does not.
        let entries = u.entries_on(&[0, 1, 2, 3]);
        let coefficient =
            |a: &[u32]| entries[&a.iter().map(|h| (1 - h, *h)).collect::<Vec<_>>()].clone();
        assert_ne!(
            &coefficient(&[0, 0, 0, 0]) * &coefficient(&[1, 1, 0, 0]),
            &coefficient(&[1, 0, 0, 0]) * &coefficient(&[0, 1, 0, 0])
        );
        // ℤ₃: a genuine representation of the group, not only an involution.
        let z3 = FinGroup::cyclic(3);
        let u = edge_symmetry(&z3, &generator(3), 3).unwrap();
        assert_eq!(u[1].mul(&u[1]), u[2]);
        assert_ne!(u[1], onsite(&z3, 3, 1, 3));
    }
}
