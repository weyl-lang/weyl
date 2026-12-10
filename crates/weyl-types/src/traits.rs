//! Domain extension traits (`GradingGroup`, `AlgebraFamily`, `ChargeTheory`, `TopoTheory`)
//! and built-in Phase 1 `PauliAlgebraFamily`.

use std::hash::Hash;

use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, Phase};
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::{AbelianDouble, AnyonId, AnyonSubgroup, AnyonTheory, FusionResult, RootOfUnity};

use crate::ty::{Herm, PauliGrade};

/// Abelian grading group $\Gamma$ equipped with a bicharacter $\varepsilon: \Gamma \times \Gamma \to U(1)$.
pub trait GradingGroup {
    type Elem: Clone + Eq + Hash;

    fn add(a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn comm_factor(a: &Self::Elem, b: &Self::Elem) -> Phase;
}

/// Phase 1 Pauli symplectic grading over $\mathbb{F}_2^{2n}$ restricted to symbolic support.
#[derive(Debug, Copy, Clone, Default)]
pub struct PauliGrading;

impl GradingGroup for PauliGrading {
    type Elem = PauliGrade;

    fn add(a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        let mut factors = a.factors.clone();
        for (site, &ax_b) in &b.factors {
            match factors.get(site).copied() {
                None => {
                    factors.insert(site.clone(), ax_b);
                }
                Some(ax_a) => {
                    let (_, prod) = ax_a.mul(ax_b);
                    match prod {
                        Some(ax_c) => {
                            factors.insert(site.clone(), ax_c);
                        }
                        None => {
                            factors.remove(site);
                        }
                    }
                }
            }
        }
        PauliGrade { factors }
    }

    /// Bicharacter $\varepsilon(g, h) = (-1)^{\omega(g, h)}$ counting overlapping sites
    /// with distinct Pauli axes.
    fn comm_factor(a: &Self::Elem, b: &Self::Elem) -> Phase {
        let mut anticomm = 0u32;
        for (site, &ax_a) in &a.factors {
            if let Some(&ax_b) = b.factors.get(site)
                && ax_a != ax_b
            {
                anticomm += 1;
            }
        }
        if anticomm.is_multiple_of(2) {
            Phase::One
        } else {
            Phase::MinusOne
        }
    }
}

/// Local Hilbert space family.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum SpaceKind {
    Qubit,
    Qudit(u32),
    /// `Spin<S>`, carrying `2S`.
    Spin(u16),
    Fermion,
    Boson(u32),
    /// ℤ_N parafermion modes, carrying `N`.
    Parafermion(u32),
}

/// Specification of a generator within an [`AlgebraFamily`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenSpec {
    pub name: SmolStr,
    pub axis: PauliAxis,
    pub herm: Herm,
}

/// Algebraic relation description (e.g. `X^2 = 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relation {
    pub description: SmolStr,
}

/// Extensible generator algebra family.
pub trait AlgebraFamily {
    type Grading: GradingGroup;

    fn space(&self) -> SpaceKind;
    fn generators(&self) -> &[GenSpec];
    fn relations(&self) -> &[Relation];
}

/// Built-in Phase 1 Pauli algebra family for qubits.
#[derive(Debug, Clone)]
pub struct PauliAlgebraFamily {
    gens: Vec<GenSpec>,
    rels: Vec<Relation>,
}

impl Default for PauliAlgebraFamily {
    fn default() -> Self {
        Self::new()
    }
}

impl PauliAlgebraFamily {
    pub fn new() -> Self {
        Self {
            gens: vec![
                GenSpec {
                    name: SmolStr::new("σˣ"),
                    axis: PauliAxis::X,
                    herm: Herm::Herm,
                },
                GenSpec {
                    name: SmolStr::new("σʸ"),
                    axis: PauliAxis::Y,
                    herm: Herm::Herm,
                },
                GenSpec {
                    name: SmolStr::new("σᶻ"),
                    axis: PauliAxis::Z,
                    herm: Herm::Herm,
                },
            ],
            rels: vec![
                Relation {
                    description: SmolStr::new("X² = Y² = Z² = 1"),
                },
                Relation {
                    description: SmolStr::new("XY = iZ, YZ = iX, ZX = iY"),
                },
            ],
        }
    }
}

impl AlgebraFamily for PauliAlgebraFamily {
    type Grading = PauliGrading;

    fn space(&self) -> SpaceKind {
        SpaceKind::Qubit
    }

    fn generators(&self) -> &[GenSpec] {
        &self.gens
    }

    fn relations(&self) -> &[Relation] {
        &self.rels
    }
}

/// Extensible conserved-charge theory.
pub trait ChargeTheory {
    type Elem: Clone + Eq + Hash;

    fn of_generator(&self, axis: PauliAxis, site: &str) -> Self::Elem;
    fn fuse(&self, a: &Self::Elem, b: &Self::Elem) -> SmallVec<[Self::Elem; 2]>;
    fn is_trivial(&self, a: &Self::Elem) -> bool;
}

/// Extensible topological-order theory interface.
pub trait TopoTheory: AnyonTheory {
    fn verify_axioms(&self) -> Result<(), Diagnostic>;
}

/// Phase 1 `TopoTheory` backed by [`AbelianDouble`].
#[derive(Debug, Clone)]
pub struct AbelianTopoTheory {
    double: AbelianDouble,
}

impl AbelianTopoTheory {
    pub fn new(double: AbelianDouble) -> Self {
        Self { double }
    }

    pub fn z2() -> Self {
        Self {
            double: AbelianDouble::z2(),
        }
    }

    pub fn inner(&self) -> &AbelianDouble {
        &self.double
    }
}

impl AnyonTheory for AbelianTopoTheory {
    fn anyons(&self) -> &[AnyonId] {
        self.double.anyons()
    }

    fn anyon_name(&self, a: AnyonId) -> &str {
        self.double.anyon_name(a)
    }

    fn fuse(&self, a: AnyonId, b: AnyonId) -> FusionResult {
        self.double.fuse(a, b)
    }

    fn spin(&self, a: AnyonId) -> RootOfUnity {
        self.double.spin(a)
    }

    fn mutual(&self, a: AnyonId, b: AnyonId) -> RootOfUnity {
        self.double.mutual(a, b)
    }

    fn lagrangians(&self) -> Vec<AnyonSubgroup> {
        self.double.lagrangians()
    }
}

impl TopoTheory for AbelianTopoTheory {
    fn verify_axioms(&self) -> Result<(), Diagnostic> {
        // Verify modular ribbon identity M(a,b) = θ(a+b) / (θ(a)θ(b)) for all a, b
        for &a in self.anyons() {
            for &b in self.anyons() {
                let ab = self.double.fuse_abelian(a, b);
                let expected = self
                    .spin(ab)
                    .mul_phase(self.spin(a).conj())
                    .mul_phase(self.spin(b).conj());
                if self.mutual(a, b) != expected {
                    return Err(Diagnostic::error(
                        DiagCode::E0350,
                        "ribbon identity M(a,b) = θ(a+b)/(θ(a)θ(b)) violated",
                    )
                    .with_primary_label(Span::dummy(), "topological axiom failure"));
                }
            }
        }
        Ok(())
    }
}

/// Modular data of a topological order, abelian or not.
///
/// [`AnyonTheory`] is shaped for abelian theories: fusion has one outcome and braiding
/// is a phase. This is the interface both kinds satisfy, with fusion multiplicities and
/// Lagrangian *algebras* (multiplicity vectors `K_a`) in place of subgroups.
pub trait ModularTheory {
    fn n_anyons(&self) -> usize;
    fn name(&self, a: usize) -> String;
    fn quantum_dim(&self, a: usize) -> u32;
    /// The fusion multiplicity `N_{ab}^c`.
    fn fusion(&self, a: usize, b: usize, c: usize) -> u32;
    /// The topological spin `θ_a`.
    fn twist(&self, a: usize) -> RootOfUnity;
    /// The monodromy `S_ab S_00 / (S_0a S_0b)` when it is a phase; `None` when braiding
    /// `a` around `b` is not a scalar multiple of the identity.
    fn monodromy_phase(&self, a: usize, b: usize) -> Option<RootOfUnity>;
    /// Prove the defining relations (`(ST)³ = S²`, Verlinde integrality, …).
    fn verify_modular(&self) -> Result<(), Diagnostic>;
    /// The Lagrangian algebras, each as multiplicities `K_a` over the anyons.
    fn lagrangian_algebras(&self) -> Vec<Vec<u32>>;

    /// Check a proposed multiplicity vector against the Lagrangian algebras of the theory.
    fn check_lagrangian_algebra(&self, object: &[u32]) -> Result<(), String> {
        if self.lagrangian_algebras().iter().any(|a| a == object) {
            Ok(())
        } else {
            Err(format!(
                "{object:?} is not a Lagrangian algebra of this theory"
            ))
        }
    }

    /// The total quantum dimension squared `Σ d_a²`.
    fn global_dim_sq(&self) -> u32 {
        (0..self.n_anyons())
            .map(|a| self.quantum_dim(a).pow(2))
            .sum()
    }

    /// Whether every anyon has dimension one.
    fn is_abelian(&self) -> bool {
        (0..self.n_anyons()).all(|a| self.quantum_dim(a) == 1)
    }
}

impl ModularTheory for AbelianTopoTheory {
    fn n_anyons(&self) -> usize {
        self.anyons().len()
    }

    fn name(&self, a: usize) -> String {
        self.anyon_name(self.anyons()[a]).to_string()
    }

    fn quantum_dim(&self, _: usize) -> u32 {
        1
    }

    fn fusion(&self, a: usize, b: usize, c: usize) -> u32 {
        let ids = self.anyons();
        u32::from(self.fuse(ids[a], ids[b]).unique() == Some(ids[c]))
    }

    fn twist(&self, a: usize) -> RootOfUnity {
        self.spin(self.anyons()[a])
    }

    fn monodromy_phase(&self, a: usize, b: usize) -> Option<RootOfUnity> {
        Some(self.mutual(self.anyons()[a], self.anyons()[b]))
    }

    fn verify_modular(&self) -> Result<(), Diagnostic> {
        self.verify_axioms()
    }

    fn lagrangian_algebras(&self) -> Vec<Vec<u32>> {
        let ids = self.anyons();
        self.lagrangians()
            .into_iter()
            .map(|l| {
                ids.iter()
                    .map(|a| u32::from(l.elements.contains(a)))
                    .collect()
            })
            .collect()
    }
}

/// The quantum double `D(G)` of any finite group as a topological order of the type
/// system.
#[derive(Debug, Clone)]
pub struct DoubleTopoTheory {
    double: weyl_topo::QuantumDouble,
}

impl DoubleTopoTheory {
    pub fn new(group: weyl_topo::FinGroup) -> Result<Self, Diagnostic> {
        weyl_topo::QuantumDouble::new(group)
            .map(|double| Self { double })
            .map_err(|msg| {
                Diagnostic::error(DiagCode::E0370, msg)
                    .with_primary_label(Span::dummy(), "not a finite group")
            })
    }

    pub fn inner(&self) -> &weyl_topo::QuantumDouble {
        &self.double
    }

    /// Condensation multiplicities for an untwisted subgroup boundary.
    pub fn boundary_multiplicities(&self, subgroup: &[u32]) -> Result<Vec<u32>, String> {
        self.double.multiplicities(
            subgroup,
            &weyl_topo::Cocycle::trivial(subgroup.len() as u32),
        )
    }

    fn as_root(&self, x: &weyl_num::Cyclotomic) -> Option<RootOfUnity> {
        let n = self.double.n;
        (0..n)
            .find(|k| weyl_num::Cyclotomic::root(n, i64::from(*k)) == *x)
            .map(|k| RootOfUnity::new(i64::from(k), n))
    }
}

impl ModularTheory for DoubleTopoTheory {
    fn check_lagrangian_algebra(&self, object: &[u32]) -> Result<(), String> {
        self.double.check_modular_invariant(object)?;
        let ring = weyl_rep::FusionRing::quantum_double(&self.double)?;
        ring.check_lagrangian(&ring.object(object))?;
        let algebras = self.double.lagrangian_algebras()?;
        if algebras.iter().any(|a| a.multiplicities == object) {
            Ok(())
        } else {
            Err(format!(
                "{object:?} is not among the {} enumerated Lagrangian algebras",
                algebras.len()
            ))
        }
    }

    fn n_anyons(&self) -> usize {
        self.double.n_anyons()
    }

    fn name(&self, a: usize) -> String {
        self.double.anyon_name(a)
    }

    fn quantum_dim(&self, a: usize) -> u32 {
        self.double.anyons[a].dim
    }

    fn fusion(&self, a: usize, b: usize, c: usize) -> u32 {
        self.double.fusion(a, b, c).unwrap_or(0)
    }

    fn twist(&self, a: usize) -> RootOfUnity {
        self.as_root(&self.double.t[a])
            .expect("a topological spin of D(G) is a root of unity of order exp(G)")
    }

    fn monodromy_phase(&self, a: usize, b: usize) -> Option<RootOfUnity> {
        let s = &self.double.s;
        let denom = (&s[0][a] * &s[0][b]).inv()?;
        self.as_root(&(&(&s[a][b] * &s[0][0]) * &denom))
    }

    fn verify_modular(&self) -> Result<(), Diagnostic> {
        self.double
            .verify_modular()
            .and_then(|()| self.double.verify_fusion())
            .map_err(|msg| {
                Diagnostic::error(DiagCode::E0371, msg)
                    .with_primary_label(Span::dummy(), "modular data inconsistent")
            })
    }

    fn lagrangian_algebras(&self) -> Vec<Vec<u32>> {
        self.double
            .lagrangian_algebras()
            .map(|algebras| algebras.into_iter().map(|l| l.multiplicities).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_abelian_doubles_are_topological_orders_of_the_type_system() {
        let s3 = DoubleTopoTheory::new(weyl_topo::FinGroup::symmetric(3)).unwrap();
        s3.verify_modular().unwrap();
        assert_eq!(s3.n_anyons(), 8);
        assert_eq!(s3.global_dim_sq(), 36);
        assert!(!s3.is_abelian());
        let mut dims: Vec<u32> = (0..8).map(|a| s3.quantum_dim(a)).collect();
        dims.sort_unstable();
        assert_eq!(dims, [1, 1, 2, 2, 2, 2, 3, 3]);
        // Fusion is not single-valued: some pair has more than one outcome.
        let outcomes = |a, b| (0..8).filter(|c| s3.fusion(a, b, *c) > 0).count();
        assert!((0..8).any(|a| (0..8).any(|b| outcomes(a, b) > 1)));
        // Braiding with the vacuum is trivial; braiding two non-abelian anyons is in
        // general not a phase.
        assert!((0..8).all(|a| s3.monodromy_phase(0, a) == Some(RootOfUnity::new(0, 1))));
        assert!((0..8).any(|a| (0..8).any(|b| s3.monodromy_phase(a, b).is_none())));
        // The four gapped boundaries of D(S₃), one per subgroup class of S₃.
        let algebras = s3.lagrangian_algebras();
        assert_eq!(algebras.len(), 4);
        for k in &algebras {
            // dim A = Σ K_a d_a = |G|, and only bosons condense.
            let dim: u32 = k
                .iter()
                .enumerate()
                .map(|(a, m)| m * s3.quantum_dim(a))
                .sum();
            assert_eq!(dim, 6);
            assert!(
                k.iter()
                    .enumerate()
                    .all(|(a, m)| *m == 0 || s3.twist(a) == RootOfUnity::new(0, 1))
            );
        }

        // The abelian interface and the general one agree on the toric code.
        let abelian = AbelianTopoTheory::z2();
        let general = DoubleTopoTheory::new(weyl_topo::FinGroup::cyclic(2)).unwrap();
        assert!(abelian.is_abelian() && general.is_abelian());
        assert_eq!(abelian.n_anyons(), general.n_anyons());
        assert_eq!(
            abelian.lagrangian_algebras().len(),
            general.lagrangian_algebras().len()
        );
        let twists = |t: &dyn ModularTheory| {
            let mut v: Vec<(u32, u32)> = (0..4).map(|a| (t.twist(a).num, t.twist(a).den)).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(twists(&abelian), twists(&general));
    }
}
