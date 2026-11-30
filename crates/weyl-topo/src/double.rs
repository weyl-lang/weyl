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
//! and [`QuantumDouble::verify_modular`] proves that `S` is symmetric and unitary, that
//! `(ST)³ = S²`, that `S²` is charge conjugation and that the Verlinde formula gives
//! non-negative integers.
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
//! with `β_ω(h, k) = ω(h,k)/ω(k,h)`. The necessary conditions (`K_1 = 1`,
//! `Σ K_a d_a = |G|`, `SK = K`, `TK = K`) are checked on every enumerated algebra, but a
//! vector `K` is accepted as a Lagrangian algebra only if it is in the enumeration: the
//! necessary conditions alone do not characterize them.

use std::collections::BTreeSet;

use weyl_num::{Cyclotomic, Rational};

use crate::character::CharacterTable;
use crate::cohomology::{Cocycle, SecondCohomology};
use crate::group::FinGroup;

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
    /// The multiplicities `K_a`, indexed like [`QuantumDouble::anyons`].
    pub multiplicities: Vec<u32>,
}

/// The modular tensor category `D(G)` as data.
#[derive(Debug, Clone)]
pub struct QuantumDouble {
    pub group: FinGroup,
    /// Values live in `Q(ζ_n)`, `n = exp(G)`.
    pub n: u32,
    pub classes: Vec<Vec<u32>>,
    pub class_of: Vec<u32>,
    pub centralizers: Vec<Centralizer>,
    pub anyons: Vec<DoubleAnyon>,
    pub s: Vec<Vec<Cyclotomic>>,
    pub t: Vec<Cyclotomic>,
}

impl QuantumDouble {
    pub fn new(group: FinGroup) -> Result<Self, String> {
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

        let t: Vec<Cyclotomic> = anyons
            .iter()
            .map(|x| {
                let z = &centralizers[x.class];
                let degree = Rational::from_i64(i64::from(z.table.degree(x.irrep)));
                z.value(x.irrep, z.representative)
                    .scale(&degree.inv().expect("degrees are positive"))
            })
            .collect();

        // For each pair of classes, the pairs (g b g⁻¹, g⁻¹ a g) that commute suitably.
        let n_classes = classes.len();
        let mut pairs: Vec<Vec<Vec<(u32, u32)>>> = vec![vec![Vec::new(); n_classes]; n_classes];
        for (ca, za) in centralizers.iter().enumerate() {
            for (cb, zb) in centralizers.iter().enumerate() {
                let (a, b) = (za.representative, zb.representative);
                for g in 0..group.order {
                    let b_g = group.conjugate(b, g);
                    if group.commute(a, b_g) {
                        pairs[ca][cb].push((b_g, group.conjugate(a, group.inverse(g))));
                    }
                }
            }
        }
        // Every entry is computed from the formula; symmetry is proved, not assumed.
        let mut s = vec![vec![Cyclotomic::zero(n); anyons.len()]; anyons.len()];
        for (i, x) in anyons.iter().enumerate() {
            for (j, y) in anyons.iter().enumerate() {
                let (zx, zy) = (&centralizers[x.class], &centralizers[y.class]);
                let mut sum = Cyclotomic::zero(n);
                for &(b_g, a_g) in &pairs[x.class][y.class] {
                    sum = &sum + &(&zx.value(x.irrep, b_g).conj() * &zy.value(y.irrep, a_g).conj());
                }
                let norm = Rational::new_i64(1, (zx.elements.len() * zy.elements.len()) as i64)
                    .expect("centralizers are not empty");
                s[i][j] = sum.scale(&norm);
            }
        }
        Ok(Self {
            group,
            n,
            classes,
            class_of,
            centralizers,
            anyons,
            s,
            t,
        })
    }

    pub fn n_anyons(&self) -> usize {
        self.anyons.len()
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

    fn mat_mul(&self, a: &[Vec<Cyclotomic>], b: &[Vec<Cyclotomic>]) -> Vec<Vec<Cyclotomic>> {
        let m = a.len();
        (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        (0..m).fold(Cyclotomic::zero(self.n), |acc, k| {
                            &acc + &(&a[i][k] * &b[k][j])
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// The charge conjugate of anyon `i`: the anyon `j` with `(S²)_{ij} = 1`.
    pub fn conjugate(&self, i: usize) -> Option<usize> {
        let row: Vec<Cyclotomic> = (0..self.n_anyons())
            .map(|j| {
                (0..self.n_anyons()).fold(Cyclotomic::zero(self.n), |acc, k| {
                    &acc + &(&self.s[i][k] * &self.s[k][j])
                })
            })
            .collect();
        let at = row.iter().position(Cyclotomic::is_one)?;
        row.iter()
            .enumerate()
            .all(|(j, v)| j == at || v.is_zero())
            .then_some(at)
    }

    /// The fusion multiplicity `N_{ij}^k` from the Verlinde formula.
    pub fn fusion(&self, i: usize, j: usize, k: usize) -> Option<u32> {
        let mut sum = Cyclotomic::zero(self.n);
        for l in 0..self.n_anyons() {
            let inv = self.s[0][l].inv()?;
            sum = &sum + &(&(&self.s[i][l] * &self.s[j][l]) * &(&self.s[k][l].conj() * &inv));
        }
        let value = sum.as_rational()?;
        (value.is_integer() && value >= Rational::zero()).then(|| value.to_f64() as u32)
    }

    /// Prove the modular relations in `Q(ζ_n)`.
    pub fn verify_modular(&self) -> Result<(), String> {
        let m = self.n_anyons();
        let order = i64::from(self.group.order);
        let total: i64 = self.anyons.iter().map(|a| i64::from(a.dim).pow(2)).sum();
        if total != order * order {
            return Err(format!("Σ d² = {total}, expected |G|² = {}", order * order));
        }
        for i in 0..m {
            // The first row is d_a / |G|.
            let expected =
                Rational::new_i64(i64::from(self.anyons[i].dim), order).expect("|G| > 0");
            if self.s[0][i].as_rational() != Some(expected) {
                return Err(format!(
                    "S_{{1,{}}} = {} is not d/|G|",
                    self.anyon_name(i),
                    self.s[0][i]
                ));
            }
            for j in 0..m {
                if self.s[i][j] != self.s[j][i] {
                    return Err(format!("S is not symmetric at ({i}, {j})"));
                }
            }
            if !self.t[i].pow(self.n).is_one() {
                return Err(format!(
                    "T_{i} = {} is not an {}-th root of unity",
                    self.t[i], self.n
                ));
            }
        }
        if !self.t[0].is_one() {
            return Err("the vacuum has nontrivial spin".to_string());
        }
        let identity = |i: usize, j: usize| {
            if i == j {
                Cyclotomic::one(self.n)
            } else {
                Cyclotomic::zero(self.n)
            }
        };
        let s_dagger: Vec<Vec<Cyclotomic>> = (0..m)
            .map(|i| (0..m).map(|j| self.s[j][i].conj()).collect())
            .collect();
        let unitary = self.mat_mul(&self.s, &s_dagger);
        if (0..m).any(|i| (0..m).any(|j| unitary[i][j] != identity(i, j))) {
            return Err("S is not unitary".to_string());
        }
        let st: Vec<Vec<Cyclotomic>> = (0..m)
            .map(|i| (0..m).map(|j| &self.s[i][j] * &self.t[j]).collect())
            .collect();
        let st3 = self.mat_mul(&self.mat_mul(&st, &st), &st);
        let s2 = self.mat_mul(&self.s, &self.s);
        if st3 != s2 {
            return Err("(ST)³ ≠ S²".to_string());
        }
        // S² is a permutation matrix of order two fixing the vacuum, preserving T.
        for i in 0..m {
            let j = self
                .conjugate(i)
                .ok_or_else(|| format!("row {i} of S² is not a unit vector"))?;
            if self.conjugate(j) != Some(i)
                || self.t[i] != self.t[j]
                || self.anyons[i].dim != self.anyons[j].dim
            {
                return Err(format!("charge conjugation is inconsistent at {i}"));
            }
        }
        if self.conjugate(0) != Some(0) {
            return Err("the vacuum is not self-conjugate".to_string());
        }
        Ok(())
    }

    /// Prove that the Verlinde formula gives a fusion ring: non-negative integers, the
    /// vacuum as unit, dimensions multiplicative.
    pub fn verify_fusion(&self) -> Result<(), String> {
        let m = self.n_anyons();
        for i in 0..m {
            for j in i..m {
                let mut dim = 0u64;
                for k in 0..m {
                    let nijk = self.fusion(i, j, k).ok_or_else(|| {
                        format!("N_{{{i},{j}}}^{k} is not a non-negative integer")
                    })?;
                    if i == 0 && nijk != u32::from(j == k) {
                        return Err(format!("the vacuum is not the unit at ({j}, {k})"));
                    }
                    dim += u64::from(nijk) * u64::from(self.anyons[k].dim);
                }
                if dim != u64::from(self.anyons[i].dim) * u64::from(self.anyons[j].dim) {
                    return Err(format!("dimensions are not multiplicative at ({i}, {j})"));
                }
            }
        }
        Ok(())
    }

    /// The multiplicities `K_a` of the algebra built from the subgroup `subgroup` (sorted
    /// elements of `G`) and a cocycle on it.
    pub fn multiplicities(&self, subgroup: &[u32], cocycle: &Cocycle) -> Result<Vec<u32>, String> {
        let g = &self.group;
        if cocycle.order as usize != subgroup.len() {
            return Err("the cocycle is not on this subgroup".to_string());
        }
        let local = |x: u32| subgroup.binary_search(&x).ok().map(|i| i as u32);
        let cosets = g.left_cosets(subgroup);
        let mut out = Vec::with_capacity(self.n_anyons());
        for anyon in &self.anyons {
            let z = &self.centralizers[anyon.class];
            let a = z.representative;
            let mut sum = Cyclotomic::zero(self.n);
            for &zeta in &z.elements {
                let mut fixed = Cyclotomic::zero(self.n);
                for &x in &cosets {
                    let x_inv = g.inverse(x);
                    let (Some(h), Some(k)) = (
                        local(g.conjugate(a, x_inv)),
                        local(g.conjugate(zeta, x_inv)),
                    ) else {
                        continue;
                    };
                    let phase = Cyclotomic::root_of_unity(
                        self.n,
                        i64::from(cocycle.commutator_phase(h, k)),
                        cocycle.den,
                    )
                    .ok_or_else(|| {
                        format!(
                            "the cocycle takes a value outside Q(ζ_{}) on a commuting pair",
                            self.n
                        )
                    })?;
                    fixed = &fixed + &phase;
                }
                sum = &sum + &(&z.value(anyon.irrep, zeta).conj() * &fixed);
            }
            let value = sum
                .scale(&Rational::new_i64(1, z.elements.len() as i64).expect("not empty"))
                .as_rational()
                .filter(|v| v.is_integer() && *v >= Rational::zero())
                .ok_or_else(|| "a multiplicity is not a non-negative integer".to_string())?;
            out.push(value.to_f64() as u32);
        }
        Ok(out)
    }

    /// The necessary conditions on the multiplicities of a Lagrangian algebra:
    /// `K_1 = 1`, `Σ K_a d_a = |G|`, `SK = K`, `TK = K`.
    pub fn check_modular_invariant(&self, k: &[u32]) -> Result<(), String> {
        let m = self.n_anyons();
        if k.len() != m {
            return Err(format!("{} multiplicities for {m} anyons", k.len()));
        }
        if k[0] != 1 {
            return Err(format!("the vacuum appears {} times", k[0]));
        }
        let dim: u64 = k
            .iter()
            .zip(&self.anyons)
            .map(|(k, a)| u64::from(*k) * u64::from(a.dim))
            .sum();
        if dim != u64::from(self.group.order) {
            return Err(format!("Σ K_a d_a = {dim}, expected {}", self.group.order));
        }
        for i in 0..m {
            if k[i] != 0 && !self.t[i].is_one() {
                return Err(format!(
                    "{} has spin {} but appears in the algebra",
                    self.anyon_name(i),
                    self.t[i]
                ));
            }
            let sk = (0..m).fold(Cyclotomic::zero(self.n), |acc, j| {
                &acc + &self.s[i][j].scale(&Rational::from_i64(i64::from(k[j])))
            });
            if sk != Cyclotomic::from_i64(self.n, i64::from(k[i])) {
                return Err(format!("(SK)_{i} = {sk} ≠ K_{i} = {}", k[i]));
            }
        }
        Ok(())
    }

    /// Every Lagrangian algebra of `D(G)`, one per pair `(H, ω)` up to conjugation.
    pub fn lagrangian_algebras(&self) -> Result<Vec<LagrangianAlgebra>, String> {
        let g = &self.group;
        let mut out = Vec::new();
        for subgroup in g.subgroup_classes() {
            let h = g.subgroup(&subgroup);
            let cohomology = SecondCohomology::compute(&h)?;
            let normalizer = g.normalizer(&subgroup);
            let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
            for class in cohomology.classes() {
                if seen.contains(&class) {
                    continue;
                }
                let cocycle = cohomology.cocycle(&class);
                // The normalizer acts on the classes; one algebra per orbit.
                for &x in &normalizer {
                    let moved = cocycle.pullback(|i| {
                        let image = g.conjugate(subgroup[i as usize], x);
                        subgroup.binary_search(&image).expect("x normalizes H") as u32
                    });
                    seen.insert(
                        cohomology
                            .class_of(&moved)
                            .ok_or("a conjugated cocycle is not a cocycle")?,
                    );
                }
                let multiplicities = self.multiplicities(&subgroup, &cocycle)?;
                self.check_modular_invariant(&multiplicities).map_err(|e| {
                    format!(
                        "the algebra of ({subgroup:?}, {class:?}) is not modular invariant: {e}"
                    )
                })?;
                out.push(LagrangianAlgebra {
                    subgroup: subgroup.clone(),
                    class,
                    cocycle,
                    multiplicities,
                });
            }
        }
        Ok(out)
    }

    /// For every element `c` of the class of `anyon`, a `p` with `p r p⁻¹ = c`, where
    /// `r` is the class representative.
    fn transversal(&self, anyon: &DoubleAnyon) -> Vec<u32> {
        let g = &self.group;
        let r = self.centralizers[anyon.class].representative;
        self.classes[anyon.class]
            .iter()
            .map(|c| {
                (0..g.order)
                    .find(|p| g.conjugate(r, *p) == *c)
                    .expect("conjugate to the representative")
            })
            .collect()
    }

    /// The anyon-creating loop operator of arXiv:2504.19512, Eq. (28):
    /// `M^{[C,R]} = Σ_p Σ_{z ∈ Z(r_C)} χ_R(z) F[p z p⁻¹, p r_C p⁻¹]`.
    pub fn creating(&self, a: usize) -> crate::ribbon::RibbonElement {
        let (g, anyon) = (&self.group, &self.anyons[a]);
        let centralizer = &self.centralizers[anyon.class];
        let mut out = crate::ribbon::RibbonElement::zero(self.n);
        for p in self.transversal(anyon) {
            for &z in &centralizer.elements {
                let chi = centralizer.value(anyon.irrep, z);
                out.add_term(
                    g.conjugate(z, p),
                    g.conjugate(centralizer.representative, p),
                    chi,
                );
            }
        }
        out
    }

    /// The anyon-probing projector of arXiv:2504.19512, Eq. (23):
    /// `P^{[C,R]} = |C| d_R / |G| · Σ_p Σ_{z ∈ Z(r_C)} conj χ_R(z) F[p r_C p⁻¹, p z p⁻¹]`.
    pub fn probing(&self, a: usize) -> crate::ribbon::RibbonElement {
        let (g, anyon) = (&self.group, &self.anyons[a]);
        let centralizer = &self.centralizers[anyon.class];
        let norm = Cyclotomic::from_rational(
            self.n,
            Rational::new_i64(i64::from(anyon.dim), i64::from(g.order))
                .expect("groups are not empty"),
        );
        let mut out = crate::ribbon::RibbonElement::zero(self.n);
        for p in self.transversal(anyon) {
            for &z in &centralizer.elements {
                let chi = centralizer.value(anyon.irrep, z).conj();
                out.add_term(
                    g.conjugate(centralizer.representative, p),
                    g.conjugate(z, p),
                    &(&chi * &norm),
                );
            }
        }
        out
    }

    /// Ground-state degeneracy on a cylinder between two gapped boundaries: `Σ_a K_a K'_a`.
    pub fn cylinder_degeneracy(&self, k: &[u32], k_prime: &[u32]) -> u64 {
        k.iter()
            .zip(k_prime)
            .map(|(a, b)| u64::from(*a) * u64::from(*b))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double(group: FinGroup) -> QuantumDouble {
        let d = QuantumDouble::new(group).unwrap();
        d.verify_modular().unwrap();
        d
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
            d.verify_fusion().unwrap();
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
                d.check_modular_invariant(&algebra.multiplicities).unwrap();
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
    fn necessary_conditions_reject_what_is_not_an_algebra() {
        let d = double(FinGroup::cyclic(2));
        // {1, f}: the fermion has spin −1.
        assert!(d.check_modular_invariant(&[1, 0, 0, 1]).is_err());
        assert!(d.check_modular_invariant(&[1, 1, 0, 0]).is_ok());
        assert!(d.check_modular_invariant(&[1, 0, 1, 0]).is_ok());
        assert!(d.check_modular_invariant(&[1, 1, 1, 1]).is_err());
        assert!(d.check_modular_invariant(&[0, 1, 1, 0]).is_err());
        assert!(d.check_modular_invariant(&[1, 0]).is_err());
        // A cocycle on the wrong subgroup is refused.
        assert!(d.multiplicities(&[0, 1], &Cocycle::trivial(1)).is_err());
    }
}

#[cfg(test)]
mod duality_tests {
    //! Creating and probing operators (arXiv:2504.19512, Section IV.2), computed exactly.
    use super::*;
    use crate::ribbon::RibbonElement;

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
            let m: Vec<RibbonElement> = (0..double.anyons.len())
                .map(|a| double.creating(a))
                .collect();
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
