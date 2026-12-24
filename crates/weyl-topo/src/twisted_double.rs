//! D^ω(G) from central-extension characters and DPR character transport.
//! The twisted multiplication and transport use θ of arXiv:0705.0665, §4 (19–20).
use crate::{DoubleAnyon, NCocycle, trivializes_on_subgroup};
use num_integer::Integer;
use weyl_group::{CharacterTable, FinGroup};
use weyl_num::{Cyclotomic, Rational};

#[derive(Debug, Clone)]
pub struct ProjectiveCentralizer {
    pub representative: u32,
    pub elements: Vec<u32>,
    pub extension: FinGroup,
    pub table: CharacterTable,
    pub irreps: Vec<usize>,
}
#[derive(Debug, Clone)]
pub struct TwistedQuantumDouble {
    pub group: FinGroup,
    pub omega: NCocycle,
    pub n: u32,
    pub classes: Vec<Vec<u32>>,
    pub centralizers: Vec<ProjectiveCentralizer>,
    pub anyons: Vec<DoubleAnyon>,
    pub s: Vec<Vec<Cyclotomic>>,
    pub t: Vec<Cyclotomic>,
}
impl TwistedQuantumDouble {
    pub fn new(group: FinGroup, omega: NCocycle) -> Result<Self, String> {
        if omega.degree != 3 || !omega.is_cocycle(&group) {
            return Err("expected a normalized 3-cocycle".into());
        }
        let classes = group.conjugacy_classes();
        let den = omega.den;
        let mut extensions = Vec::new();
        let mut n = group.exponent();
        for class in &classes {
            let elements = group.centralizer(class[0]);
            let local = group.subgroup(&elements);
            let beta = omega.slant(&group, class[0], &elements);
            let size = local
                .order
                .checked_mul(den)
                .ok_or("central extension is too large")?;
            if size > 512 {
                return Err("central extension exceeds 512 elements".into());
            }
            let table: Vec<Vec<_>> = (0..size)
                .map(|a| {
                    (0..size)
                        .map(|b| {
                            local.multiply(a / den, b / den) * den
                                + ((u64::from(a % den)
                                    + u64::from(b % den)
                                    + u64::from(beta.value(a / den, b / den)))
                                    % u64::from(den)) as u32
                        })
                        .collect()
                })
                .collect();
            let extension = FinGroup::from_table("projective central extension", &table)
                .ok_or("invalid central extension")?;
            n = n.lcm(&extension.exponent());
            extensions.push((elements, extension));
        }
        let mut centralizers = Vec::new();
        let mut anyons = Vec::new();
        for (c, (elements, extension)) in extensions.into_iter().enumerate() {
            let table = CharacterTable::compute(&extension, n)?;
            let mut irreps: Vec<_> = (0..table.n_irreps())
                .filter(|&i| {
                    *table.value(i, 1 % den)
                        == Cyclotomic::root(n, i64::from(n / den))
                            .scale(&Rational::from_i64(i64::from(table.degree(i))))
                })
                .collect();
            if c == 0 {
                irreps.sort_by_key(|&r| {
                    !((0..elements.len() as u32).all(|z| table.value(r, z * den).is_one()))
                });
            }
            for (i, &r) in irreps.iter().enumerate() {
                anyons.push(DoubleAnyon {
                    class: c,
                    irrep: i,
                    dim: classes[c].len() as u32 * table.degree(r),
                });
            }
            centralizers.push(ProjectiveCentralizer {
                representative: classes[c][0],
                elements,
                extension,
                table,
                irreps,
            });
        }
        let mut out = Self {
            group,
            omega,
            n,
            classes,
            centralizers,
            anyons,
            s: vec![],
            t: vec![],
        };
        out.t = out
            .anyons
            .iter()
            .map(|a| {
                let z = &out.centralizers[a.class];
                let r = z.irreps[a.irrep];
                out.character(a, z.representative)
                    .scale(&Rational::new_i64(1, i64::from(z.table.degree(r))).unwrap())
            })
            .collect();
        // Trace of inverse double braiding over all commuting flux pairs, divided by |G|.
        out.s = out
            .anyons
            .iter()
            .map(|a| {
                out.anyons
                    .iter()
                    .map(|b| {
                        let mut sum = Cyclotomic::zero(n);
                        for &g in &out.classes[a.class] {
                            for &h in &out.classes[b.class] {
                                if out.group.commute(g, h) {
                                    sum = &sum
                                        + &(&out.transported(a, g, h).conj()
                                            * &out.transported(b, h, g).conj());
                                }
                            }
                        }
                        sum.scale(&Rational::new_i64(1, i64::from(out.group.order)).unwrap())
                    })
                    .collect()
            })
            .collect();
        Ok(out)
    }
    fn character(&self, a: &DoubleAnyon, h: u32) -> Cyclotomic {
        let z = &self.centralizers[a.class];
        let at = z.elements.binary_search(&h).expect("centralizer element") as u32;
        z.table
            .value(z.irreps[a.irrep], at * self.omega.den)
            .clone()
    }
    /// θ_g(x,y)=ω(g,x,y)ω(x,y,(xy)⁻¹gxy)/ω(x,x⁻¹gx,y).
    fn theta(&self, g: u32, x: u32, y: u32) -> i64 {
        let group = &self.group;
        let w = &self.omega;
        i64::from(w.value(&[g, x, y]))
            + i64::from(w.value(&[
                x,
                y,
                group.conjugate(g, group.inverse(group.multiply(x, y))),
            ]))
            - i64::from(w.value(&[x, group.conjugate(g, group.inverse(x)), y]))
    }
    /// Induce the projective representation from the representative a to g=p a p⁻¹.
    fn transported(&self, a: &DoubleAnyon, g: u32, h: u32) -> Cyclotomic {
        let r = self.centralizers[a.class].representative;
        let p = (0..self.group.order)
            .find(|p| self.group.conjugate(r, *p) == g)
            .unwrap();
        let z = self.group.conjugate(h, self.group.inverse(p));
        let phase = self.theta(g, h, p) - self.theta(g, p, z);
        &Cyclotomic::root(self.n, phase * i64::from(self.n / self.omega.den))
            * &self.character(a, z)
    }
    pub fn multiplicities(
        &self,
        subgroup: &[u32],
        cocycle: &crate::Cocycle,
    ) -> Result<Vec<u32>, String> {
        if self.omega.values.iter().any(|&x| x != 0) {
            return Err("these subgroup projectors require an untwisted bulk".into());
        }
        self.modular().multiplicities(
            &self.group,
            subgroup,
            cocycle,
            |i| {
                (
                    self.centralizers[i].representative,
                    &self.centralizers[i].elements,
                )
            },
            |a, z| self.character(a, z),
        )
    }

    pub fn character_at(&self, i: usize, g: u32, h: u32) -> Cyclotomic {
        let a = &self.anyons[i];
        if self.classes[a.class].contains(&g) && self.group.commute(g, h) {
            self.transported(a, g, h)
        } else {
            Cyclotomic::zero(self.n)
        }
    }

    pub fn n_anyons(&self) -> usize {
        self.anyons.len()
    }
    /// A Lagrangian boundary with unbroken subgroup `K`. Without `ψ` this decides existence:
    /// ω|_K must be trivial in H³(K, U(1)). With `ψ` it checks that this explicit 2-cochain
    /// on `K` satisfies dψ = ω|_K exactly.
    pub fn check_boundary(&self, subgroup: &[u32], psi: Option<&NCocycle>) -> Result<(), String> {
        if !self.group.is_subgroup(subgroup) {
            return Err("expected a sorted subgroup containing identity 0".into());
        }
        let Some(psi) = psi else {
            return trivializes_on_subgroup(&self.omega, &self.group, subgroup)?
                .map(|_| ())
                .ok_or_else(|| {
                    "ω|_K is non-trivial in H³(K, U(1)); boundary is obstructed".into()
                });
        };
        let local = self.group.subgroup(subgroup);
        if psi.degree != 2
            || psi.order != local.order
            || psi.den == 0
            || psi.values.len() != (local.order as usize).pow(2)
            || psi.values.iter().any(|v| *v >= psi.den)
        {
            return Err("invalid boundary 2-cochain".into());
        }
        if psi
            .coboundary(&local)
            .same_phases(&self.omega.restrict(subgroup))
        {
            Ok(())
        } else {
            Err("boundary witness does not satisfy dψ = ω|_K".into())
        }
    }
    pub fn modular(&self) -> crate::modular::ModularData<'_> {
        crate::modular::ModularData {
            n: self.n,
            order: self.group.order,
            anyons: &self.anyons,
            s: &self.s,
            t: &self.t,
        }
    }
    pub fn conjugate(&self, i: usize) -> Option<usize> {
        self.modular().conjugate(i)
    }
    pub fn fusion(&self, i: usize, j: usize, k: usize) -> Option<u32> {
        self.modular().fusion(i, j, k)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FusionData, GroupCohomology, QuantumDouble, string_net::StringNet};
    #[test]
    fn untwisted_and_twisted_modular_data() {
        for g in [
            FinGroup::cyclic(2),
            FinGroup::cyclic(3),
            FinGroup::symmetric(3),
        ] {
            let d = QuantumDouble::new(g.clone()).unwrap();
            let trivial =
                TwistedQuantumDouble::new(g.clone(), NCocycle::trivial(g.order, 3)).unwrap();
            assert_eq!(trivial.s, d.s);
            assert_eq!(trivial.t, d.t);
            assert_eq!(trivial.anyons, d.anyons);
            let w = GroupCohomology::compute(&g, 3)
                .unwrap()
                .generator(0)
                .unwrap();
            let twisted = TwistedQuantumDouble::new(g.clone(), w).unwrap();
            assert_eq!(twisted.n_anyons(), d.n_anyons());
            if g.order == 2 {
                let n = twisted.n;
                let mut spins = twisted.t.clone();
                for phase in [0, 0, 1, 3] {
                    let c = Cyclotomic::root(n, phase * i64::from(n / 4));
                    let at = spins.iter().position(|x| *x == c).unwrap();
                    spins.remove(at);
                }
                for a in 0..4 {
                    assert_eq!(twisted.fusion(a, a, 0), Some(1));
                }
                assert!(twisted.check_boundary(&[0], None).is_ok());
                assert!(twisted.check_boundary(&[0, 1], None).is_err());
            }
            if g.order == 3 {
                assert!(twisted.t.iter().any(|t| !t.pow(3).is_one()));
            }
        }
    }
    #[test]
    fn projective_transport_handles_coboundary_changes() {
        let g = FinGroup::symmetric(3);
        let h = GroupCohomology::compute(&g, 3).unwrap();
        let mut w = h.generator(0).unwrap();
        let mut psi = NCocycle::trivial(g.order, 2);
        psi.den = w.den;
        for a in 1..g.order {
            for b in 1..g.order {
                psi.values[(a * g.order + b) as usize] = (a + 2 * b) % psi.den;
            }
        }
        let delta = psi.coboundary(&g);
        for (v, d) in w.values.iter_mut().zip(delta.values) {
            *v = (*v + d) % w.den;
        }
        assert_eq!(h.class_of(&w), Ok(vec![1]));
        let twisted = TwistedQuantumDouble::new(g, w).unwrap();
        assert_eq!(twisted.n_anyons(), 8);
    }

    #[test]
    fn twisted_string_net_uses_existing_hamiltonian() {
        for m in [2, 3] {
            let g = FinGroup::cyclic(m);
            let w = GroupCohomology::compute(&g, 3)
                .unwrap()
                .generator(0)
                .unwrap();
            let net = StringNet::new(FusionData::vec_group_twisted(&g, &w).unwrap()).unwrap();
            let report = net.verify_torus(2, 2).unwrap();
            assert_eq!(
                report.ground_state_degeneracy,
                Cyclotomic::from_i64(net.category.n, i64::from(m * m))
            );
        }
    }

    /// D^ω(S₃) for every ω ∈ H³(S₃, U(1)) ≅ ℤ₆ (Coste–Gannon–Ruelle): eight anyons of
    /// dimensions 1,1,2 | 3,3 | 2,2,2; transposition spins ±i^k; 3-cycle spins
    /// e^{2πi(k+3q)/9}. Construction already proves S, T modular and Verlinde integral.
    #[test]
    fn twisted_s3_spectrum_for_every_class() {
        let g = FinGroup::symmetric(3);
        let h = GroupCohomology::compute(&g, 3).unwrap();
        assert_eq!(h.invariants(), [6]);
        for k in 0..6 {
            let d = TwistedQuantumDouble::new(g.clone(), h.cocycle(&[k])).unwrap();
            let n = i64::from(d.n);
            let sector = |size: usize| -> Vec<_> {
                let c = d.classes.iter().position(|c| c.len() == size).unwrap();
                d.anyons
                    .iter()
                    .zip(&d.t)
                    .filter(|(a, _)| a.class == c)
                    .map(|(a, t)| (a.dim, t.clone()))
                    .collect()
            };
            let mut dims: Vec<_> = d.anyons.iter().map(|a| a.dim).collect();
            dims.sort();
            assert_eq!(dims, [1, 1, 2, 2, 2, 2, 3, 3]);
            let root = |num: i64, den: i64| Cyclotomic::root(d.n, num * n / den);
            let k = i64::from(k);
            for (dim, t) in sector(3) {
                assert_eq!(dim, 3);
                assert!([root(k, 4), root(k + 2, 4)].contains(&t), "k={k}: {t}");
            }
            for (dim, t) in sector(2) {
                assert_eq!(dim, 2);
                assert!((0..3).any(|q| t == root(k + 3 * q, 9)), "k={k}: {t}");
            }
            assert!(d.check_boundary(&[0], None).is_ok());
            // ω restricts to the class k mod 2 on ⟨(12)⟩ and k mod 3 on ⟨(123)⟩.
            let transposition = (1..6).find(|x| g.element_order(*x) == 2).unwrap();
            let rotation = (1..6).find(|x| g.element_order(*x) == 3).unwrap();
            for (x, m) in [(transposition, 2), (rotation, 3)] {
                let sub = g.subgroup_generated_by(&[x]);
                assert_eq!(
                    d.check_boundary(&sub, None).is_ok(),
                    k % m == 0,
                    "k={k}, {sub:?}"
                );
            }
        }
    }
}
