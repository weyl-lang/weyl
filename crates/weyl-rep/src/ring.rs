//! Representation rings and fusion rings.
//!
//! Every symmetry label Weyl attaches to an operator — a Pauli grade, a U(1) or ℤ_N
//! charge, a parity, an irrep of a point group, a spin, an anyon — is an element of a
//! ring of this kind. The type rules are the ring operations: a product of operators
//! carries the tensor product of their labels, a sum carries the direct sum, and a
//! selection rule is the statement that the unit does not occur.

use std::collections::BTreeMap;
use std::fmt;

use weyl_topo::{CharacterTable, FusionData, QuantumDouble};

/// A based ring with a unit, a duality and non-negative structure constants: the
/// representation ring of a group, or the fusion ring of a fusion category.
pub trait RepRing {
    /// A simple object: an irreducible representation or a simple anyon.
    type Label: Clone + Ord + fmt::Debug;

    /// The trivial representation (vacuum).
    fn unit(&self) -> Self::Label;

    /// The dual representation (antiparticle).
    fn dual(&self, a: &Self::Label) -> Self::Label;

    /// `a ⊗ b = ⊕ N_ab^c c`, as `(c, N_ab^c)` with `N > 0`.
    fn tensor(&self, a: &Self::Label, b: &Self::Label) -> Vec<(Self::Label, u32)>;

    /// The dimension, when it is an integer (it is not for most anyons).
    fn dim(&self, a: &Self::Label) -> Option<u64>;

    /// How the label is written in diagnostics.
    fn name(&self, a: &Self::Label) -> String;
}

/// A (virtual-free) representation: a direct sum of simples with multiplicities.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RingElem<L: Ord> {
    parts: BTreeMap<L, u32>,
}

impl<L: Ord + Clone> Default for RingElem<L> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<L: Ord + Clone> RingElem<L> {
    pub fn zero() -> Self {
        Self {
            parts: BTreeMap::new(),
        }
    }

    pub fn simple(label: L) -> Self {
        Self::with_multiplicity(label, 1)
    }

    pub fn with_multiplicity(label: L, n: u32) -> Self {
        let mut out = Self::zero();
        out.add(label, n);
        out
    }

    pub fn unit<R: RepRing<Label = L>>(ring: &R) -> Self {
        Self::simple(ring.unit())
    }

    pub fn add(&mut self, label: L, n: u32) {
        if n > 0 {
            let entry = self.parts.entry(label).or_insert(0);
            *entry = entry
                .checked_add(n)
                .expect("representation multiplicity overflow");
        }
    }

    pub fn is_zero(&self) -> bool {
        self.parts.is_empty()
    }

    pub fn multiplicity(&self, label: &L) -> u32 {
        self.parts.get(label).copied().unwrap_or(0)
    }

    pub fn parts(&self) -> impl Iterator<Item = (&L, u32)> {
        self.parts.iter().map(|(l, n)| (l, *n))
    }

    /// The simple constituents, without multiplicities.
    pub fn support(&self) -> impl Iterator<Item = &L> {
        self.parts.keys()
    }

    /// `self ⊕ rhs`.
    pub fn direct_sum(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        for (l, n) in &rhs.parts {
            out.add(l.clone(), *n);
        }
        out
    }

    /// `self ⊗ rhs`, decomposed into simples.
    pub fn tensor<R: RepRing<Label = L>>(&self, rhs: &Self, ring: &R) -> Self {
        let mut out = Self::zero();
        for (a, na) in &self.parts {
            for (b, nb) in &rhs.parts {
                for (c, n) in ring.tensor(a, b) {
                    let mult = n
                        .checked_mul(*na)
                        .and_then(|x| x.checked_mul(*nb))
                        .expect("representation multiplicity overflow");
                    out.add(c, mult);
                }
            }
        }
        out
    }

    pub fn dual<R: RepRing<Label = L>>(&self, ring: &R) -> Self {
        let mut out = Self::zero();
        for (a, n) in &self.parts {
            out.add(ring.dual(a), *n);
        }
        out
    }

    /// `dim Hom(1, self)`: the number of invariants.
    pub fn invariants<R: RepRing<Label = L>>(&self, ring: &R) -> u32 {
        self.multiplicity(&ring.unit())
    }

    /// The total dimension, when every constituent has an integer dimension.
    pub fn dim<R: RepRing<Label = L>>(&self, ring: &R) -> Option<u64> {
        self.parts.iter().try_fold(0u64, |acc, (l, n)| {
            let term = ring.dim(l)?.checked_mul(u64::from(*n))?;
            acc.checked_add(term)
        })
    }

    /// Render as `A₁ ⊕ 2E`.
    pub fn display<R: RepRing<Label = L>>(&self, ring: &R) -> String {
        if self.parts.is_empty() {
            return "0".into();
        }
        self.parts
            .iter()
            .map(|(l, n)| match n {
                1 => ring.name(l),
                _ => format!("{n}{}", ring.name(l)),
            })
            .collect::<Vec<_>>()
            .join(" ⊕ ")
    }
}

impl<L: Ord + fmt::Debug> fmt::Debug for RingElem<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.parts.iter()).finish()
    }
}

/// The Wigner–Eckart selection rule: `⟨bra| O |ket⟩` vanishes identically unless the
/// unit occurs in `bra* ⊗ O ⊗ ket`. Uses support-only fusion so arbitrarily large
/// multiplicities can never overflow to zero and certify a false selection zero.
pub fn matrix_element_forbidden<R: RepRing>(
    ring: &R,
    bra: &RingElem<R::Label>,
    op: &RingElem<R::Label>,
    ket: &RingElem<R::Label>,
) -> bool {
    let unit = ring.unit();
    let mut bra_op: std::collections::BTreeSet<R::Label> = std::collections::BTreeSet::new();
    for a in bra.support() {
        let a_dual = ring.dual(a);
        for b in op.support() {
            for (c, n) in ring.tensor(&a_dual, b) {
                if n > 0 {
                    bra_op.insert(c);
                }
            }
        }
    }
    for ab in &bra_op {
        for k in ket.support() {
            if ring
                .tensor(ab, k)
                .into_iter()
                .any(|(c, n)| n > 0 && c == unit)
            {
                return false;
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------------------
// Abelian groups: characters of ℤ_{n₁} × … × ℤ_{n_k} (modulus 0 stands for ℤ, i.e. U(1)).
// ---------------------------------------------------------------------------------------

/// Characters of a finitely generated abelian group. Pauli grades (ℤ₂^{2n}), U(1) and
/// ℤ_N charges, fermion parity and 𝒯/𝒫 parities are all of this kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbelianRing {
    /// `n_i` of each factor; `0` is the integers.
    pub moduli: Vec<u32>,
    /// Optional names of the factors (`N`, `S_z`, `𝒫`), used when rendering.
    pub factor_names: Vec<String>,
}

impl AbelianRing {
    pub fn new(moduli: Vec<u32>) -> Self {
        Self {
            moduli,
            factor_names: Vec::new(),
        }
    }

    pub fn named(moduli: Vec<u32>, names: &[&str]) -> Self {
        Self {
            moduli,
            factor_names: names.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Bring a charge vector to its canonical representative.
    pub fn reduce(&self, label: &[i64]) -> Vec<i64> {
        assert_eq!(label.len(), self.moduli.len(), "charge of the wrong length");
        label
            .iter()
            .zip(&self.moduli)
            .map(|(q, n)| {
                if *n == 0 {
                    *q
                } else {
                    q.rem_euclid(i64::from(*n))
                }
            })
            .collect()
    }
}

impl RepRing for AbelianRing {
    type Label = Vec<i64>;

    fn unit(&self) -> Vec<i64> {
        vec![0; self.moduli.len()]
    }

    fn dual(&self, a: &Vec<i64>) -> Vec<i64> {
        assert_eq!(a.len(), self.moduli.len(), "charge of the wrong length");
        a.iter()
            .zip(&self.moduli)
            .map(|(q, n)| {
                if *n == 0 {
                    q.checked_neg().expect("unbounded abelian charge overflow")
                } else {
                    (-i128::from(*q)).rem_euclid(i128::from(*n)) as i64
                }
            })
            .collect()
    }

    fn tensor(&self, a: &Vec<i64>, b: &Vec<i64>) -> Vec<(Vec<i64>, u32)> {
        assert_eq!(a.len(), self.moduli.len(), "charge of the wrong length");
        assert_eq!(b.len(), self.moduli.len(), "charge of the wrong length");
        let sum: Vec<i64> = a
            .iter()
            .zip(b)
            .zip(&self.moduli)
            .map(|((x, y), n)| {
                if *n == 0 {
                    x.checked_add(*y)
                        .expect("unbounded abelian charge overflow")
                } else {
                    (i128::from(*x) + i128::from(*y)).rem_euclid(i128::from(*n)) as i64
                }
            })
            .collect();
        vec![(sum, 1)]
    }

    fn dim(&self, _: &Vec<i64>) -> Option<u64> {
        Some(1)
    }

    fn name(&self, a: &Vec<i64>) -> String {
        let parts: Vec<String> = a
            .iter()
            .enumerate()
            .map(|(i, q)| match self.factor_names.get(i) {
                Some(n) => format!("{n}={q}"),
                None => q.to_string(),
            })
            .collect();
        format!("({})", parts.join(", "))
    }
}

// ---------------------------------------------------------------------------------------
// Finite groups, through their character tables.
// ---------------------------------------------------------------------------------------

/// The representation ring of a finite group. Labels are row indices of the character
/// table; row 0 is the trivial representation.
#[derive(Debug, Clone)]
pub struct FiniteGroupRing {
    pub table: CharacterTable,
    pub names: Vec<String>,
}

impl FiniteGroupRing {
    /// Irreps named `Γ₁, Γ₂, …` in table order.
    pub fn new(table: CharacterTable) -> Self {
        let names = (0..table.n_irreps())
            .map(|i| format!("Γ{}", subscript(i + 1)))
            .collect();
        Self { table, names }
    }

    pub fn with_names(table: CharacterTable, names: Vec<String>) -> Self {
        assert_eq!(names.len(), table.n_irreps(), "one name per irrep");
        Self { table, names }
    }

    fn unit_vector(&self, i: usize) -> Vec<u32> {
        let mut v = vec![0; self.table.n_irreps()];
        v[i] = 1;
        v
    }
}

impl RepRing for FiniteGroupRing {
    type Label = usize;

    fn unit(&self) -> usize {
        0
    }

    fn dual(&self, a: &usize) -> usize {
        let d = self.table.dual(&self.unit_vector(*a));
        d.iter()
            .position(|n| *n == 1)
            .expect("the dual of an irrep is an irrep")
    }

    fn tensor(&self, a: &usize, b: &usize) -> Vec<(usize, u32)> {
        self.table
            .tensor(&self.unit_vector(*a), &self.unit_vector(*b))
            .into_iter()
            .enumerate()
            .filter(|(_, n)| *n > 0)
            .collect()
    }

    fn dim(&self, a: &usize) -> Option<u64> {
        Some(u64::from(self.table.degree(*a)))
    }

    fn name(&self, a: &usize) -> String {
        self.names[*a].clone()
    }
}

// ---------------------------------------------------------------------------------------
// SU(2).
// ---------------------------------------------------------------------------------------

/// The representation ring of SU(2). A label is `2j`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Su2Ring;

impl RepRing for Su2Ring {
    type Label = u32;

    fn unit(&self) -> u32 {
        0
    }

    fn dual(&self, a: &u32) -> u32 {
        *a
    }

    /// Clebsch–Gordan series `j₁ ⊗ j₂ = |j₁ − j₂| ⊕ … ⊕ (j₁ + j₂)`.
    fn tensor(&self, a: &u32, b: &u32) -> Vec<(u32, u32)> {
        let lo = u64::from(a.abs_diff(*b));
        let hi = u64::from(*a) + u64::from(*b);
        assert!(
            hi <= u64::from(u32::MAX),
            "SU(2) doubled spin sum overflow ({a} + {b})"
        );
        (lo..=hi).step_by(2).map(|c| (c as u32, 1)).collect()
    }

    fn dim(&self, a: &u32) -> Option<u64> {
        Some(u64::from(*a) + 1)
    }

    fn name(&self, a: &u32) -> String {
        if a.is_multiple_of(2) {
            format!("j={}", a / 2)
        } else {
            format!("j={a}/2")
        }
    }
}

// ---------------------------------------------------------------------------------------
// Fusion rings: anyons.
// ---------------------------------------------------------------------------------------

/// A fusion ring given by its structure constants `N_ab^c`; object 0 is the unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionRing {
    pub names: Vec<String>,
    /// `n[a][b][c] = N_ab^c`.
    pub n: Vec<Vec<Vec<u32>>>,
    pub duals: Vec<usize>,
    /// Quantum dimensions, when they are integers and known (e.g. for `D(G)`).
    pub dims: Option<Vec<u64>>,
}

impl FusionRing {
    /// Check unit, duality and associativity of the structure constants.
    pub fn new(names: Vec<String>, n: Vec<Vec<Vec<u32>>>) -> Result<Self, String> {
        let k = names.len();
        if k == 0 {
            return Err("fusion ring must have at least one object (unit 0)".into());
        }
        if n.len() != k
            || n.iter()
                .any(|r| r.len() != k || r.iter().any(|c| c.len() != k))
        {
            return Err("structure constants of the wrong shape".into());
        }
        for a in 0..k {
            for c in 0..k {
                let want = u32::from(a == c);
                if n[0][a][c] != want || n[a][0][c] != want {
                    return Err(format!("object 0 is not a unit for `{}`", names[a]));
                }
            }
        }
        let mut duals = Vec::with_capacity(k);
        for a in 0..k {
            let found: Vec<usize> = (0..k)
                .filter(|b| n[a][*b][0] != 0 || n[*b][a][0] != 0)
                .collect();
            match found.as_slice() {
                [b] if n[a][*b][0] == 1 && n[*b][a][0] == 1 => duals.push(*b),
                _ => return Err(format!("`{}` has no unique dual", names[a])),
            }
        }
        for a in 0..k {
            for b in 0..k {
                for c in 0..k {
                    for d in 0..k {
                        let left: u128 = (0..k)
                            .map(|e| u128::from(n[a][b][e]) * u128::from(n[e][c][d]))
                            .sum();
                        let right: u128 = (0..k)
                            .map(|e| u128::from(n[b][c][e]) * u128::from(n[a][e][d]))
                            .sum();
                        if left != right {
                            return Err(format!(
                                "fusion is not associative at ({}, {}, {})",
                                names[a], names[b], names[c]
                            ));
                        }
                    }
                }
            }
        }
        Ok(Self {
            names,
            n,
            duals,
            dims: None,
        })
    }

    /// The fusion ring of a fusion category given by its `N`, `F`, `R` data.
    pub fn from_fusion_data(data: &FusionData) -> Result<Self, String> {
        let k = data.simples();
        let n = (0..k)
            .map(|a| {
                (0..k)
                    .map(|b| (0..k).map(|c| data.multiplicity(a, b, c) as u32).collect())
                    .collect()
            })
            .collect();
        Self::new(data.names.clone(), n)
    }

    /// The anyons of the quantum double `D(G)`, fused by the Verlinde formula.
    pub fn quantum_double(double: &QuantumDouble) -> Result<Self, String> {
        let k = double.n_anyons();
        let mut n = vec![vec![vec![0u32; k]; k]; k];
        for (a, row) in n.iter_mut().enumerate() {
            for (b, col) in row.iter_mut().enumerate() {
                for (c, slot) in col.iter_mut().enumerate() {
                    *slot = double.fusion(a, b, c).ok_or_else(|| {
                        "the Verlinde formula did not give an integer".to_string()
                    })?;
                }
            }
        }
        let mut ring = Self::new((0..k).map(|a| double.anyon_name(a)).collect(), n)?;
        ring.dims = Some(double.anyons.iter().map(|a| u64::from(a.dim)).collect());
        Ok(ring)
    }

    /// An object of the ring with the given multiplicity of each simple object.
    pub fn object(&self, multiplicities: &[u32]) -> RingElem<usize> {
        let mut out = RingElem::zero();
        for (a, &n) in multiplicities.iter().enumerate() {
            out.add(a, n);
        }
        out
    }

    /// The fusion-ring conditions on a Lagrangian algebra `A = ⊕ n_a a`:
    ///
    /// - the unit occurs once: `Hom(1, A) = ℂ`;
    /// - `A` is self-dual: `n_a = n_ā`;
    /// - the multiplication `A ⊗ A → A` can exist: for a connected étale algebra the
    ///   products `Hom(a, A) ⊗ Hom(b, A) → Hom(a ⊗ b, A)` are injective, so
    ///   `n_a n_b ≤ Σ_c N_{ab}^c n_c` for all `a, b` (for an abelian `A`: closure under
    ///   fusion);
    /// - `A` is Lagrangian: `dim A = √(Σ_a d_a²)`.
    ///
    /// The braided conditions (trivial twists, `S`-invariance) need modular data and are
    /// checked by the theory that has it.
    pub fn check_lagrangian(&self, algebra: &RingElem<usize>) -> Result<(), String> {
        let unit = algebra.multiplicity(&0);
        if unit != 1 {
            return Err(format!("the unit occurs {unit} times, not once"));
        }
        for (a, n) in algebra.parts() {
            let dual = self.duals[*a];
            if algebra.multiplicity(&dual) != n {
                return Err(format!(
                    "`{}` occurs {n} times but its dual `{}` {} times",
                    self.names[*a],
                    self.names[dual],
                    algebra.multiplicity(&dual)
                ));
            }
        }
        for (a, na) in algebra.parts() {
            for (b, nb) in algebra.parts() {
                let room: u64 = self
                    .tensor(a, b)
                    .into_iter()
                    .map(|(c, n)| u64::from(n) * u64::from(algebra.multiplicity(&c)))
                    .sum();
                if u64::from(na) * u64::from(nb) > room {
                    return Err(format!(
                        "A is not closed under fusion: `{}` ⊗ `{}` has room for {room} of its {} products in A",
                        self.names[*a],
                        self.names[*b],
                        u64::from(na) * u64::from(nb)
                    ));
                }
            }
        }
        let dims = self
            .dims
            .as_ref()
            .ok_or("the quantum dimensions are not known")?;
        let total: u64 = dims.iter().map(|d| d * d).sum();
        let root = (total as f64).sqrt().round() as u64;
        if root * root != total {
            return Err(format!("Σ d² = {total} is not a perfect square"));
        }
        let dim: u64 = algebra.parts().map(|(a, n)| u64::from(n) * dims[*a]).sum();
        if dim != root {
            return Err(format!(
                "dim A = {dim}, but a Lagrangian algebra has dimension √(Σ d²) = {root}"
            ));
        }
        Ok(())
    }
}

impl RepRing for FusionRing {
    type Label = usize;

    fn unit(&self) -> usize {
        0
    }

    fn dual(&self, a: &usize) -> usize {
        self.duals[*a]
    }

    fn tensor(&self, a: &usize, b: &usize) -> Vec<(usize, u32)> {
        self.n[*a][*b]
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(c, n)| (c, *n))
            .collect()
    }

    /// Integer quantum dimension: the known one when the ring carries dimensions,
    /// otherwise 1 for invertible objects (`a ⊗ ā = 1`) and unknown for the rest.
    fn dim(&self, a: &usize) -> Option<u64> {
        if let Some(dims) = &self.dims {
            return Some(dims[*a]);
        }
        let fused = self.tensor(a, &self.duals[*a]);
        (fused == [(0, 1)]).then_some(1)
    }

    fn name(&self, a: &usize) -> String {
        self.names[*a].clone()
    }
}

pub(crate) fn subscript(n: usize) -> String {
    const DIGITS: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
    n.to_string()
        .chars()
        .map(|c| DIGITS[c.to_digit(10).expect("decimal digit") as usize])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_topo::FinGroup;

    #[test]
    fn su2_clebsch_gordan_series() {
        let r = Su2Ring;
        let half = RingElem::simple(1u32);
        // ½ ⊗ ½ = 0 ⊕ 1.
        let two = half.tensor(&half, &r);
        assert_eq!(two.display(&r), "j=0 ⊕ j=1");
        // Three spins ½: ½ ⊕ ½ ⊕ 3/2, dimension 8.
        let three = two.tensor(&half, &r);
        assert_eq!(three.multiplicity(&1), 2);
        assert_eq!(three.multiplicity(&3), 1);
        assert_eq!(three.dim(&r), Some(8));
        // Wigner–Eckart: a vector operator cannot connect j=0 to j=0.
        let s = RingElem::simple(0u32);
        let vector = RingElem::simple(2u32);
        assert!(matrix_element_forbidden(&r, &s, &vector, &s));
        assert!(!matrix_element_forbidden(
            &r,
            &s,
            &vector,
            &RingElem::simple(2u32)
        ));
    }

    #[test]
    fn abelian_charges_add() {
        let r = AbelianRing::named(vec![0, 2], &["N", "P"]);
        let c = RingElem::simple(vec![1, 1]);
        let cdag = c.dual(&r);
        assert_eq!(cdag.display(&r), "(N=-1, P=1)");
        assert_eq!(c.tensor(&cdag, &r).invariants(&r), 1);
        assert_eq!(c.tensor(&c, &r).invariants(&r), 0);
    }

    #[test]
    fn dihedral_group_ring() {
        // D₄ has four 1d irreps and one 2d irrep E with E ⊗ E = A₁ ⊕ A₂ ⊕ B₁ ⊕ B₂.
        let g = FinGroup::dihedral(4);
        let table = CharacterTable::compute(&g, g.exponent()).unwrap();
        let ring = FiniteGroupRing::new(table);
        let e = (0..5).find(|i| ring.dim(i) == Some(2)).unwrap();
        let ee = RingElem::simple(e).tensor(&RingElem::simple(e), &ring);
        assert_eq!(ee.dim(&ring), Some(4));
        assert_eq!(ee.support().count(), 4);
        assert_eq!(ee.invariants(&ring), 1);
        assert_eq!(ring.dual(&e), e);
    }

    #[test]
    fn toric_code_anyons_from_the_quantum_double() {
        let double = QuantumDouble::new(FinGroup::cyclic(2)).unwrap();
        let ring = FusionRing::quantum_double(&double).unwrap();
        assert_eq!(ring.names.len(), 4);
        // Every anyon of D(ℤ₂) is its own antiparticle and fuses to one anyon.
        for a in 0..4 {
            assert_eq!(ring.dual(&a), a);
            assert_eq!(ring.tensor(&a, &a), vec![(0, 1)]);
        }
    }

    #[test]
    fn non_abelian_double_has_multichannel_fusion() {
        let double = QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        let ring = FusionRing::quantum_double(&double).unwrap();
        assert_eq!(ring.names.len(), 8);
        let multi = (0..8).any(|a| ring.tensor(&a, &ring.dual(&a)).len() > 1);
        assert!(multi, "D(S₃) has non-abelian anyons");
    }

    #[test]
    fn lagrangian_algebras_of_d_s3_pass_the_ring_conditions() {
        let double = QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        let ring = FusionRing::quantum_double(&double).unwrap();
        let algebras = double.lagrangian_algebras().unwrap();
        assert_eq!(algebras.len(), 4, "D(S₃) has four Lagrangian algebras");
        for a in &algebras {
            ring.check_lagrangian(&ring.object(&a.multiplicities))
                .unwrap();
        }
        // The unit alone is too small, twice the unit has the wrong unit multiplicity.
        let mut k = vec![0u32; 8];
        k[0] = 1;
        assert!(
            ring.check_lagrangian(&ring.object(&k))
                .unwrap_err()
                .contains("dim A")
        );
        k[0] = 2;
        assert!(
            ring.check_lagrangian(&ring.object(&k))
                .unwrap_err()
                .contains("unit")
        );
    }

    #[test]
    fn lagrangian_check_rejects_a_subset_not_closed_under_fusion() {
        let z2 = FinGroup::cyclic(2);
        let double = QuantumDouble::new(FinGroup::direct_product(&z2, &z2)).unwrap();
        let ring = FusionRing::quantum_double(&double).unwrap();
        let fuse = |a: usize, b: usize| ring.tensor(&a, &b)[0].0;
        // `1 ⊕ a ⊕ b ⊕ c` with `a ⊗ b ∉ {1, a, b, c}`: self-dual, of dimension 4 = √16.
        let (a, b) = (1, 2);
        let ab = fuse(a, b);
        let c = (3..16).find(|&c| c != ab).unwrap();
        let mut k = vec![0u32; 16];
        for x in [0, a, b, c] {
            k[x] = 1;
        }
        assert!(
            ring.check_lagrangian(&ring.object(&k))
                .unwrap_err()
                .contains("not closed")
        );
        // A subgroup `{1, a, b, ab}` passes the fusion-ring conditions.
        let mut k = vec![0u32; 16];
        for x in [0, a, b, ab] {
            k[x] = 1;
        }
        ring.check_lagrangian(&ring.object(&k)).unwrap();
    }
}
