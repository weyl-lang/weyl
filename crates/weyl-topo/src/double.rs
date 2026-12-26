//! The quantum double `D(G)` of an arbitrary finite group and its Lagrangian algebras.
//!
//! Anyons are pairs `[C, R]` of a conjugacy class and an irreducible representation of the
//! centralizer of its representative; no `F` or `R` symbols are needed. The modular data
//! is computed from characters in `Q(ζ_n)`, `n = exp(G)`:
//!
//! ```text
//! S_{(a,χ),(b,χ')} = 1/(|Z(a)||Z(b)|) Σ_{g : a·gbg⁻¹ = gbg⁻¹·a} conj χ(gbg⁻¹) · conj χ'(g⁻¹ag)
//! T_{(a,χ)}        = χ(a) / χ(1)
//! ```
//!
//! Lagrangian algebras `A = Σ_a K_a · a` are **enumerated constructively** from pairs
//! `(H, ω)` of a subgroup up to conjugacy and a class in `H²(H, U(1))` up to the action of
//! the normalizer. The multiplicities are those of the `D(G)`-module of `ω`-twisted
//! functions on `{(xH, k) : k ∈ xHx⁻¹}`:
//!
//! ```text
//! K_{(a,π)} = 1/|Z(a)| Σ_{z ∈ Z(a)} conj π(z) Σ_{xH : x⁻¹ax, x⁻¹zx ∈ H} β_ω(x⁻¹ax, x⁻¹zx)
//! ```
//!
//! with `β_ω(h, k) = ω(h,k)/ω(k,h)`, the convention that fixes which class in
//! `H²(H, U(1))` labels an algebra: for abelian `G` and `H = G` the flux `a` condenses
//! with the charge `z ↦ β_ω(a, z)`, and the conjugate class `ω̄` gives the conjugate
//! charges.

use std::collections::BTreeSet;

use weyl_num::{Cyclotomic, Rational};

use crate::cohomology::{Cocycle, SecondCohomology};
use crate::ribbon::RibbonElement;
use weyl_group::character::CharacterTable;
use weyl_group::group::FinGroup;

/// The centralizer of a class representative, with its characters.
#[derive(Debug, Clone)]
pub struct Centralizer {
    /// The class representative `a`.
    pub representative: u32,
    /// The elements of `Z(a)` in the numbering of `G`, sorted.
    pub elements: Vec<u32>,
    pub table: CharacterTable,
}

impl Centralizer {
    /// The value of irreducible character `irrep` of `Z(a)` at the element `g` of `G`.
    fn value(&self, irrep: usize, g: u32) -> &Cyclotomic {
        let local = self
            .elements
            .binary_search(&g)
            .expect("an element of the centralizer");
        self.table.value(irrep, local as u32)
    }
}

/// An anyon `[C, R]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoubleAnyon {
    /// Index of the conjugacy class (flux).
    pub class: usize,
    /// Index of the irreducible representation of the centralizer (charge).
    pub irrep: usize,
    /// Quantum dimension `|C| · dim R`.
    pub dim: u32,
}

/// A Lagrangian algebra of `D(G)` with the boundary data it was built from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LagrangianAlgebra {
    /// The subgroup `H`, as sorted elements of `G`.
    pub subgroup: Vec<u32>,
    /// The class of `ω` in `H²(H, U(1))`, as exponents of the cyclic factors.
    pub class: Vec<u32>,
    /// A representative cocycle on `H` (elements numbered as in `subgroup`).
    pub cocycle: Cocycle,
    /// The multiplicities `K_a`, indexed like [`DoubleCharacters::anyons`].
    pub multiplicities: Vec<u32>,
}

/// A representative of one conjugacy orbit, before computing its bulk
/// multiplicities. Label checks need only this part of the classification.
pub(crate) struct InducingPair {
    pub subgroup: Vec<u32>,
    pub class: Vec<u32>,
    pub cocycle: Cocycle,
}

impl InducingPair {
    pub fn enumerate(g: &FinGroup) -> Result<Vec<Self>, String> {
        let mut out = Vec::new();
        for subgroup in g.subgroup_classes() {
            let h = g.subgroup(&subgroup);
            let cohomology = SecondCohomology::compute(&h)?;
            let action = g.normalizer_action(&subgroup);
            let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
            for class in cohomology.classes() {
                if seen.contains(&class) {
                    continue;
                }
                let cocycle = cohomology.cocycle(&class);
                // Inversion permutes the normalizer, so x⁻¹ax and xax⁻¹ give the
                // same orbit. Only the orbit enters the choice of representative.
                for (_, permutation) in &action {
                    let moved = cocycle.pullback(|i| permutation[i as usize] as u32);
                    seen.insert(
                        cohomology
                            .class_of(&moved)
                            .ok_or("a conjugated cocycle is not a cocycle")?,
                    );
                }
                out.push(Self {
                    subgroup: subgroup.clone(),
                    class,
                    cocycle,
                });
            }
        }
        Ok(out)
    }

    pub fn algebra(self, qd: &QuantumDouble) -> Result<LagrangianAlgebra, String> {
        Ok(LagrangianAlgebra {
            multiplicities: qd.multiplicities(&self.subgroup, &self.cocycle)?,
            subgroup: self.subgroup,
            class: self.class,
            cocycle: self.cocycle,
        })
    }
}

/// The modular tensor category `D(G)` as data.
#[derive(Debug, Clone)]
pub struct QuantumDouble {
    pub characters: DoubleCharacters,
    pub s: Vec<Vec<Cyclotomic>>,
    pub t: Vec<Cyclotomic>,
}

impl std::ops::Deref for QuantumDouble {
    type Target = DoubleCharacters;

    fn deref(&self) -> &Self::Target {
        &self.characters
    }
}

/// Character data independent of the generated modular matrices.
#[derive(Debug, Clone)]
pub struct DoubleCharacters {
    pub group: FinGroup,
    /// Values live in `Q(ζ_n)`, `n = exp(G)`.
    pub n: u32,
    pub classes: Vec<Vec<u32>>,
    pub class_of: Vec<u32>,
    pub centralizers: Vec<Centralizer>,
    pub anyons: Vec<DoubleAnyon>,
}

impl QuantumDouble {
    pub fn new(group: FinGroup) -> Result<Self, String> {
        Self::with_creating_rows(group).map(|(double, _)| double)
    }

    pub(crate) fn with_creating_rows(
        group: FinGroup,
    ) -> Result<(Self, Vec<RibbonElement>), String> {
        if !group.validate() {
            return Err(format!("{} is not a group", group.name));
        }
        let n = group.exponent();
        let classes = group.conjugacy_classes();
        let mut class_of = vec![0u32; group.order as usize];
        for (c, class) in classes.iter().enumerate() {
            for &g in class {
                class_of[g as usize] = c as u32;
            }
        }
        let mut centralizers = Vec::with_capacity(classes.len());
        let mut anyons = Vec::new();
        for (c, class) in classes.iter().enumerate() {
            let representative = class[0];
            let elements = group.centralizer(representative);
            let table = CharacterTable::compute(&group.subgroup(&elements), n)?;
            for irrep in 0..table.n_irreps() {
                anyons.push(DoubleAnyon {
                    class: c,
                    irrep,
                    dim: class.len() as u32 * table.degree(irrep),
                });
            }
            centralizers.push(Centralizer {
                representative,
                elements,
                table,
            });
        }

        let characters = DoubleCharacters {
            group,
            n,
            classes,
            class_of,
            centralizers,
            anyons,
        };
        let rows = characters.creating_rows();
        let (s, t) =
            crate::modular::trace_matrices(n, characters.group.order, &characters.anyons, &rows);
        Ok((Self { characters, s, t }, rows))
    }

    /// A readable label: flux class representative and charge index.
    pub fn anyon_name(&self, i: usize) -> String {
        let a = &self.anyons[i];
        format!(
            "[{}; {}]",
            self.centralizers[a.class].representative, a.irrep
        )
    }

    /// The vacuum: trivial flux, trivial charge.
    pub fn vacuum(&self) -> usize {
        0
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

    /// The multiplicities `K_a` of the algebra built from the subgroup `subgroup` (sorted
    /// elements of `G`) and a cocycle on it.
    pub fn multiplicities(&self, subgroup: &[u32], cocycle: &Cocycle) -> Result<Vec<u32>, String> {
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
            |a, z| self.centralizers[a.class].value(a.irrep, z),
        )
    }

    /// Every Lagrangian algebra of `D(G)`, one per pair `(H, ω)` up to conjugation.
    pub fn lagrangian_algebras(&self) -> Result<Vec<LagrangianAlgebra>, String> {
        InducingPair::enumerate(&self.group)?
            .into_iter()
            .map(|pair| pair.algebra(self))
            .collect()
    }

    /// Ground-state degeneracy on a cylinder between two gapped boundaries: `Σ_a K_a K'_a`.
    pub fn cylinder_degeneracy(&self, k: &[u32], k_prime: &[u32]) -> u64 {
        k.iter()
            .zip(k_prime)
            .map(|(a, b)| u64::from(*a) * u64::from(*b))
            .sum()
    }
}

impl DoubleCharacters {
    /// A full subgroup witness supplies the normalized two-cocycle. The
    /// centralizer character is multiplied by its commutator on commuting pairs.
    pub fn cocycle_image(&self, h: &[u32], psi: &Cocycle) -> Option<(Cocycle, Vec<usize>)> {
        if psi.order != self.group.order || !psi.is_cochain_on(h.len()) || psi.is_trivial() {
            return None;
        }
        let mut twist = psi.clone();
        let mut seen = vec![false; h.len()];
        for (i, &a) in h.iter().enumerate() {
            if std::mem::replace(seen.get_mut(a as usize)?, true) {
                return None;
            }
            for (j, &b) in h.iter().enumerate() {
                *twist.values.get_mut(a as usize * h.len() + b as usize)? =
                    psi.values[i * h.len() + j];
            }
        }
        // The commutator of a cocycle on commuting pairs is invariant
        // under simultaneous conjugation. Work at each representative.
        let mut image = Vec::with_capacity(self.n_anyons());
        for a in &self.anyons {
            let z = &self.centralizers[a.class];
            let twisted = z
                .elements
                .iter()
                .map(|&t| {
                    let phase = twist.commutator_phase(z.representative, t);
                    let root = Cyclotomic::root_of_unity(self.n, i64::from(phase), twist.den)?;
                    Some(z.value(a.irrep, t) * &root)
                })
                .collect::<Option<Vec<_>>>()?;
            image.push(self.anyons.iter().position(|b| {
                a.class == b.class
                    && z.elements
                        .iter()
                        .zip(&twisted)
                        .all(|(&t, x)| z.value(b.irrep, t) == x)
            })?);
        }
        Some((twist, image))
    }

    pub fn n_anyons(&self) -> usize {
        self.anyons.len()
    }

    /// For every element `c` of the class of `anyon`, a `p` with `p r p⁻¹ = c`, where
    /// `r` is the class representative.
    pub(crate) fn transversal(&self, anyon: &DoubleAnyon) -> Vec<u32> {
        crate::modular::transversal(&self.group, &self.classes[anyon.class])
    }

    fn characters_on(
        &self,
        charges: &[DoubleAnyon],
        mut emit: impl FnMut(&mut RibbonElement, u32, u32, &Cyclotomic),
    ) -> Vec<RibbonElement> {
        crate::modular::character_rows(
            &self.group,
            self.n,
            &self.classes,
            charges,
            |c| &self.centralizers[c].elements,
            |col, charges, rows| {
                let table = &self.centralizers[charges[0].class].table;
                for (a, row) in charges.iter().zip(rows) {
                    emit(row, col.holonomy, col.flux, table.value(a.irrep, col.local));
                }
            },
        )
    }

    /// The sparse character table in anyon order, sharing a transversal
    /// across the irreducible representations of each centralizer.
    pub fn creating_rows(&self) -> Vec<RibbonElement> {
        self.characters_on(&self.anyons, RibbonElement::add_term)
    }

    /// Creating loop traced over internal anyon indices, Eq. (28) of
    /// Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512).
    /// `M^{[C,R]} = Σ_p Σ_{z ∈ Z(r_C)} χ_R(z) F[p z p⁻¹, p r_C p⁻¹]`.
    pub fn creating(&self, a: usize) -> RibbonElement {
        self.characters_on(&self.anyons[a..=a], RibbonElement::add_term)
            .pop()
            .expect("one character")
    }

    /// Probing projector with the conjugate character trace, Eq. (23) of
    /// Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512).
    /// `P^{[C,R]} = |C| d_R / |G| · Σ_p Σ_{z ∈ Z(r_C)} conj χ_R(z) F[p r_C p⁻¹, p z p⁻¹]`.
    pub fn probing(&self, a: usize) -> RibbonElement {
        let anyon = &self.anyons[a];
        let norm = Rational::new_i64(i64::from(anyon.dim), i64::from(self.group.order))
            .expect("groups are not empty");
        self.characters_on(&self.anyons[a..=a], |out, t, a, chi| {
            out.add_term(a, t, &chi.conj().scale(&norm));
        })
        .pop()
        .expect("one character")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double(group: FinGroup) -> QuantumDouble {
        QuantumDouble::new(group).unwrap()
    }

    fn z2z2() -> FinGroup {
        FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2))
    }

    #[test]
    fn anyon_counts_and_dimensions() {
        // (group, anyons, sorted dimensions)
        let cases: Vec<(FinGroup, usize, Vec<u32>)> = vec![
            (FinGroup::cyclic(2), 4, vec![1; 4]),
            (z2z2(), 16, vec![1; 16]),
            (FinGroup::cyclic(3), 9, vec![1; 9]),
            (FinGroup::symmetric(3), 8, vec![1, 1, 2, 2, 2, 2, 3, 3]),
            (
                FinGroup::dihedral(4),
                22,
                [vec![1; 8], vec![2; 14]].concat(),
            ),
            (
                FinGroup::quaternion(),
                22,
                [vec![1; 8], vec![2; 14]].concat(),
            ),
            (
                FinGroup::alternating(4),
                14,
                vec![1, 1, 1, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4],
            ),
        ];
        for (group, anyons, dims) in cases {
            let name = group.name.clone();
            let d = double(group);
            assert_eq!(d.n_anyons(), anyons, "{name}");
            let mut found: Vec<u32> = d.anyons.iter().map(|a| a.dim).collect();
            found.sort_unstable();
            assert_eq!(found, dims, "{name}");
        }
    }

    #[test]
    fn the_double_of_z2_is_the_toric_code() {
        let d = double(FinGroup::cyclic(2));
        // Anyons in order: 1, e (charge), m (flux), f.
        let spins: Vec<Option<Rational>> = d.t.iter().map(Cyclotomic::as_rational).collect();
        let q = |x: i64| Some(Rational::from_i64(x));
        assert_eq!(spins, [q(1), q(1), q(1), q(-1)]);
        let half = |x: i64| Some(Rational::new_i64(x, 2).unwrap());
        let s: Vec<Vec<Option<Rational>>> =
            d.s.iter()
                .map(|row| row.iter().map(Cyclotomic::as_rational).collect())
                .collect();
        assert_eq!(s[1], [half(1), half(1), half(-1), half(-1)]);
        assert_eq!(s[2], [half(1), half(-1), half(1), half(-1)]);
        assert_eq!(s[3], [half(1), half(-1), half(-1), half(1)]);
        // e × m = f.
        assert_eq!(d.fusion(1, 2, 3), Some(1));
        assert_eq!(d.fusion(1, 1, 0), Some(1));
        assert_eq!(d.fusion(1, 2, 0), Some(0));
    }

    #[test]
    fn s3_fusion_has_the_known_non_abelian_channels() {
        let d = double(FinGroup::symmetric(3));
        let dim2: Vec<usize> = (0..8).filter(|i| d.anyons[*i].dim == 2).collect();
        let dim3: Vec<usize> = (0..8).filter(|i| d.anyons[*i].dim == 3).collect();
        assert_eq!((dim2.len(), dim3.len()), (4, 2));
        // The four two-dimensional anyons are permuted by the S₃ triality of D(S₃); each
        // squares to 1 + sign + itself.
        for &c in &dim2 {
            let channels: Vec<usize> = (0..8).filter(|k| d.fusion(c, c, *k) == Some(1)).collect();
            assert_eq!(channels.len(), 3);
            assert!(channels.contains(&0) && channels.contains(&c));
        }
        // A three-dimensional anyon squared contains every anyon of dimension ≤ 2 with
        // spin 1 … in total dimension 9.
        let total: u32 = (0..8)
            .map(|k| d.fusion(dim3[0], dim3[0], k).unwrap() * d.anyons[k].dim)
            .sum();
        assert_eq!(total, 9);
        // Spins: the two 3-dimensional anyons are a boson and a fermion.
        let spins: BTreeSet<Option<Rational>> =
            dim3.iter().map(|i| d.t[*i].as_rational()).collect();
        assert_eq!(spins.len(), 2);
        // The Z₃ fluxes carry spins 1, ζ₃, ζ₃².
        let cubic = dim2
            .iter()
            .filter(|i| d.t[**i].as_rational().is_none())
            .count();
        assert_eq!(cubic, 2);
    }

    #[test]
    fn lagrangian_algebras_are_counted_as_in_the_literature() {
        // Acceptance counts: 2, 6 and 4 gapped boundaries for Z₂, Z₂ × Z₂ and S₃; D₄ has
        // 11 and A₄ has 7 (subgroup classes plus nontrivial cocycle classes).
        let cases = [
            (FinGroup::cyclic(2), 2),
            (z2z2(), 6),
            (FinGroup::symmetric(3), 4),
            (FinGroup::cyclic(4), 3),
            (FinGroup::dihedral(4), 11),
            (FinGroup::quaternion(), 6),
            (FinGroup::alternating(4), 7),
        ];
        for (group, count) in cases {
            let name = group.name.clone();
            let order = group.order;
            let d = double(group);
            let algebras = d.lagrangian_algebras().unwrap();
            assert_eq!(algebras.len(), count, "{name}");
            for algebra in &algebras {
                assert!(
                    algebra
                        .cocycle
                        .is_cocycle(&d.group.subgroup(&algebra.subgroup))
                );
            }
            // The two canonical boundaries: H = 1 condenses all charges, H = G all fluxes.
            let charge = &algebras[0];
            assert_eq!(charge.subgroup, [0]);
            for (i, a) in d.anyons.iter().enumerate() {
                let expected = if a.class == 0 { a.dim } else { 0 };
                assert_eq!(
                    charge.multiplicities[i], expected,
                    "{name}: charge condensate"
                );
            }
            let flux = algebras
                .iter()
                .find(|a| a.subgroup.len() == order as usize && a.cocycle.is_trivial())
                .unwrap();
            for (i, a) in d.anyons.iter().enumerate() {
                assert_eq!(
                    flux.multiplicities[i],
                    u32::from(a.irrep == 0),
                    "{name}: flux condensate"
                );
            }
        }
    }

    #[test]
    fn twisted_flux_condensate_carries_the_commutator_phase_charge() {
        let z3 = FinGroup::cyclic(3);
        let d = double(FinGroup::direct_product(&z3, &z3));
        let full: Vec<u32> = (0..d.group.order).collect();
        let twisted: Vec<_> = d
            .lagrangian_algebras()
            .unwrap()
            .into_iter()
            .filter(|a| a.subgroup == full && !a.cocycle.is_trivial())
            .collect();
        assert_eq!(twisted.len(), 2);
        for algebra in &twisted {
            let phase = |a: u32, z: u32, sign: i64| {
                Cyclotomic::root_of_unity(
                    d.n,
                    sign * i64::from(algebra.cocycle.commutator_phase(a, z)),
                    algebra.cocycle.den,
                )
                .unwrap()
            };
            let mut conjugate_differs = false;
            for (i, anyon) in d.anyons.iter().enumerate() {
                let z = &d.centralizers[anyon.class];
                let a = z.representative;
                let matches = |sign| {
                    z.elements
                        .iter()
                        .all(|&g| *z.value(anyon.irrep, g) == phase(a, g, sign))
                };
                assert_eq!(
                    algebra.multiplicities[i] == 1,
                    matches(1),
                    "{}",
                    d.anyon_name(i)
                );
                conjugate_differs |= matches(1) != matches(-1);
            }
            assert!(conjugate_differs);
        }
    }

    #[test]
    fn cylinder_degeneracy_counts_boundary_excitations() {
        // Between the boundaries of subgroups H and K (trivial
        // cocycles) the degeneracy Σ_a K_a K'_a is the number of simple H–K bimodule
        // objects: one for every double coset H x K and irreducible representation of
        // its stabilizer H ∩ xKx⁻¹. This count uses no modular data at all.
        for group in [
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            z2z2(),
            FinGroup::alternating(4),
        ] {
            let d = double(group);
            let g = &d.group;
            let algebras: Vec<LagrangianAlgebra> = d
                .lagrangian_algebras()
                .unwrap()
                .into_iter()
                .filter(|a| a.cocycle.is_trivial())
                .collect();
            for a in &algebras {
                for b in &algebras {
                    let expected: usize = g
                        .double_coset_representatives(&a.subgroup, &b.subgroup)
                        .into_iter()
                        .map(|x| {
                            let moved = g.conjugate_subgroup(&b.subgroup, x);
                            let stabilizer: Vec<u32> = a
                                .subgroup
                                .iter()
                                .copied()
                                .filter(|h| moved.binary_search(h).is_ok())
                                .collect();
                            g.subgroup(&stabilizer).conjugacy_classes().len()
                        })
                        .sum();
                    assert_eq!(
                        d.cylinder_degeneracy(&a.multiplicities, &b.multiplicities),
                        expected as u64,
                        "{}: {:?} / {:?}",
                        g.name,
                        a.subgroup,
                        b.subgroup
                    );
                }
            }
            // Against the charge condensate (H = 1) this is the number of cosets.
            for b in &algebras {
                assert_eq!(
                    d.cylinder_degeneracy(&algebras[0].multiplicities, &b.multiplicities),
                    g.double_cosets(&[0], &b.subgroup) as u64
                );
            }
        }
    }

    #[test]
    fn cocycle_must_belong_to_the_declared_subgroup() {
        let d = double(FinGroup::cyclic(2));
        assert!(d.multiplicities(&[0, 1], &Cocycle::trivial(1)).is_err());
    }

    #[test]
    fn cocycle_images_at_representatives_match_all_commuting_pairs() {
        for group in [z2z2(), FinGroup::dihedral(4), FinGroup::alternating(4)] {
            let d = double(group);
            let h: Vec<_> = (0..d.group.order).collect();
            let h2 = SecondCohomology::compute(&d.group).unwrap();
            let rows = d.creating_rows();
            let mut count = 0;
            for class in h2
                .classes()
                .into_iter()
                .filter(|k| k.iter().any(|&x| x != 0))
            {
                let psi = h2.cocycle(&class);
                let (_, image) = d.cocycle_image(&h, &psi).unwrap();
                for (i, &j) in image.iter().enumerate() {
                    let mut transformed = RibbonElement::zero(d.n);
                    for (t, a, value) in rows[i].terms() {
                        let phase = i64::from(psi.commutator_phase(a, t));
                        let root = Cyclotomic::root_of_unity(d.n, phase, psi.den).unwrap();
                        transformed.add_term(t, a, &(value * &root));
                    }
                    assert_eq!(rows[j], transformed);
                }
                count += 1;
            }
            assert!(count > 0, "{}", d.group.name);
        }
    }
}

#[cfg(test)]
mod duality_tests {
    //! Exact character traces for creating and probing closed ribbons, Section IV.2 of
    //! Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512).
    use super::*;

    fn combination(
        double: &QuantumDouble,
        coefficients: impl Fn(usize) -> Cyclotomic,
        of: impl Fn(usize) -> RibbonElement,
    ) -> RibbonElement {
        (0..double.anyons.len()).fold(RibbonElement::zero(double.n), |acc, b| {
            acc.add(&of(b).scale(&coefficients(b)))
        })
    }

    #[test]
    fn probing_and_creating_operators_are_dual() {
        for group in [
            FinGroup::cyclic(2),
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            FinGroup::quaternion(),
        ] {
            let double = QuantumDouble::new(group.clone()).unwrap();
            let order = Cyclotomic::from_i64(double.n, i64::from(group.order));
            let rational = |num: i64, den: i64| {
                Cyclotomic::from_rational(double.n, Rational::new_i64(num, den).unwrap())
            };
            let m = double.creating_rows();
            let p: Vec<RibbonElement> = (0..double.anyons.len())
                .map(|a| double.probing(a))
                .collect();
            for a in 0..double.anyons.len() {
                let dim = i64::from(double.anyons[a].dim);
                // Eq. (40), traced: P = dim/|G| · S[M].
                assert_eq!(
                    p[a],
                    m[a].s(&group).scale(&rational(dim, i64::from(group.order))),
                    "{} anyon {a}",
                    group.name
                );
                // Eq. (66): S[M^a] = Σ_b S_{b,a} M^b, with the unitary S-matrix of D(G).
                let unitary = combination(&double, |b| double.s[b][a].clone(), |b| m[b].clone());
                assert_eq!(
                    m[a].s(&group),
                    unitary,
                    "{}: Eq. (66) with the unitary S-matrix, anyon {a}",
                    group.name
                );
                // Eq. (67): P^a = dim/|G| Σ_b S_{a,b} M^b.
                let rhs = combination(&double, |b| double.s[a][b].clone(), |b| m[b].clone())
                    .scale(&rational(dim, i64::from(group.order)));
                assert_eq!(p[a], rhs, "{}: Eq. (67), anyon {a}", group.name);
                // The inverse relation: M^a = Σ_b conj S_{a,b} S[M^b] = |G| Σ_b conj S_{a,b} P^b / dim_b.
                let inverse = combination(&double, |b| double.s[a][b].conj(), |b| m[b].s(&group));
                assert_eq!(
                    m[a], inverse,
                    "{}: the inverse of Eq. (66), anyon {a}",
                    group.name
                );
                let through_p = combination(
                    &double,
                    |b| &double.s[a][b].conj() * &rational(1, i64::from(double.anyons[b].dim)),
                    |b| p[b].clone(),
                )
                .scale(&order);
                assert_eq!(
                    m[a], through_p,
                    "{}: Eq. (68), second form, anyon {a}",
                    group.name
                );
                // Eq. (68) as printed has |G| in front of Σ_b conj S_{a,b} S[M^b] as well;
                // with the unitary S-matrix that is |G| times too large.
                if group.order > 1 {
                    assert_ne!(
                        m[a],
                        inverse.scale(&order),
                        "{}: Eq. (68), first form as printed",
                        group.name
                    );
                }
            }
            // Appendix D: a boundary of type K has |K\\G/K| sectors. The same number is
            // the pairing of the pure charges of 𝒜(K) with themselves, and Burnside's count
            // of the orbits of K × K on G.
            for k in group.subgroups() {
                let cosets = group.double_cosets(&k, &k) as u64;
                let n = double
                    .multiplicities(&k, &Cocycle::trivial(k.len() as u32))
                    .unwrap();
                let charges: u64 = double
                    .anyons
                    .iter()
                    .zip(&n)
                    .filter(|(anyon, _)| double.centralizers[anyon.class].representative == 0)
                    .map(|(_, n)| u64::from(*n) * u64::from(*n))
                    .sum();
                assert_eq!(cosets, charges, "{} K = {k:?}", group.name);
                let fixed: u64 = k
                    .iter()
                    .flat_map(|a| k.iter().map(move |b| (*a, *b)))
                    .map(|(a, b)| {
                        (0..group.order)
                            .filter(|v| {
                                group.multiply(group.multiply(a, *v), group.inverse(b)) == *v
                            })
                            .count() as u64
                    })
                    .sum();
                assert_eq!(
                    cosets * (k.len() * k.len()) as u64,
                    fixed,
                    "{} K = {k:?}",
                    group.name
                );
            }
            // The probing operators are orthogonal idempotents of the ribbon algebra.
            for a in 0..double.anyons.len() {
                for b in 0..double.anyons.len() {
                    let product = p[a].mul(&p[b], &group);
                    if a == b {
                        assert_eq!(product, p[a], "{} P{a}² ", group.name);
                    } else {
                        assert!(product.is_zero(), "{} P{a} P{b}", group.name);
                    }
                }
            }
        }
    }
}
