//! Domain extension traits (`GradingGroup`, `AlgebraFamily`, `ChargeTheory`, `TopoTheory`)

use std::hash::Hash;

use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::{OperatorAlgebra, PauliAxis, Phase};
use weyl_group::FinGroup;
use weyl_group::{AbelianDouble, AnyonId, AnyonSubgroup, AnyonTheory, FusionResult, RootOfUnity};
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::ty::{CellOffset, Herm, PauliGrade, RegionClassId};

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
    pub period: Option<u32>,
    pub vector_component: bool,
    pub reps: crate::Reps,
    pub grade: weyl_canonical::Grade,
    /// The component a declared field is given to select this generator (`σˣ` has `x`).
    pub component: SmolStr,
    pub axis: Option<PauliAxis>,
    pub herm: Herm,
}

/// Algebraic relation description (e.g. `X^2 = 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relation {
    pub description: SmolStr,
}

/// Extensible generator algebra family.
pub trait AlgebraFamily {
    type Operator;
    fn space(&self) -> Option<SpaceKind>;
    fn generators(&self) -> Vec<GenSpec>;
    fn relations(&self) -> Vec<Relation>;
    fn canonical(&self, left: &Self::Operator, right: &Self::Operator) -> Option<Self::Operator>;
    fn generator(&self, component: &str) -> Option<GenSpec> {
        self.generators()
            .into_iter()
            .find(|g| g.component.eq_ignore_ascii_case(component))
    }
    fn resolve(&self, scripts: &[String]) -> Option<(GenSpec, Vec<String>)> {
        let (component, powers) = scripts.split_first()?;
        if let Some(spec) = self.generator(component) {
            return Some((spec, powers.to_vec()));
        }
        let start = component.find(|c: char| c.is_ascii_digit())?;
        let (name, exponent) = component.split_at(start);
        let spec = self.generator(name)?;
        Some((
            spec,
            std::iter::once(exponent.to_owned())
                .chain(powers.iter().cloned())
                .collect(),
        ))
    }
    fn components(&self) -> Vec<SmolStr> {
        self.generators().into_iter().map(|g| g.component).collect()
    }
}

impl AlgebraFamily for crate::algebra::AlgebraKind {
    type Operator = crate::LocalOp;
    fn space(&self) -> Option<SpaceKind> {
        Some(match self {
            Self::Pauli => SpaceKind::Qubit,
            Self::Car | Self::Majorana => SpaceKind::Fermion,
            Self::Ccr => SpaceKind::Boson(0),
            Self::Spin(s) => SpaceKind::Spin((*s)?),
            Self::Parafermion(n) => SpaceKind::Parafermion(*n),
            Self::GroupQudit(_) => return None,
        })
    }
    fn resolve(&self, scripts: &[String]) -> Option<(GenSpec, Vec<String>)> {
        match self {
            Self::Spin(_) | Self::Pauli => {
                let Some((first, rest)) = scripts
                    .split_first()
                    .filter(|(s, _)| !s.starts_with(|c: char| c.is_ascii_digit()))
                else {
                    return Some((self.generator("z")?, scripts.to_vec()));
                };
                let (component, power) = first.split_at(first.chars().next()?.len_utf8());
                let axis = weyl_canonical::SpinComponent::parse(component)?;
                let powers = (!power.is_empty())
                    .then(|| power.to_string())
                    .into_iter()
                    .chain(rest.iter().cloned())
                    .collect();
                Some((
                    self.generators().into_iter().find(|g| {
                        weyl_canonical::SpinComponent::parse(&g.component) == Some(axis)
                    })?,
                    powers,
                ))
            }
            _ => Some((self.generator("c")?, scripts.to_vec())),
        }
    }
    fn generators(&self) -> Vec<GenSpec> {
        let spec = |c: &str, axis, herm| GenSpec {
            period: match self {
                Self::Parafermion(n) => Some(*n),
                Self::Majorana | Self::Pauli => Some(2),
                _ => None,
            },
            vector_component: matches!(self, Self::Spin(_) | Self::Pauli),
            reps: match self {
                Self::Car => crate::Reps::fermion_mode(),
                Self::Majorana => crate::Reps::majorana_mode(),
                Self::Ccr => crate::Reps::boson_mode(),
                Self::Parafermion(_) => crate::Reps::parafermion_mode(),
                Self::Spin(_) => crate::Reps::spin_mode(),
                _ => crate::Reps::trivial(),
            },
            grade: if self.is_fermionic() {
                weyl_canonical::Grade::Odd
            } else {
                weyl_canonical::Grade::Even
            },
            component: c.into(),
            axis,
            herm,
        };
        match self {
            Self::Pauli | Self::Spin(_) => {
                let mut v = vec![
                    spec("x", Some(PauliAxis::X), Herm::Herm),
                    spec("y", Some(PauliAxis::Y), Herm::Herm),
                    spec("z", Some(PauliAxis::Z), Herm::Herm),
                ];
                if matches!(self, Self::Spin(_)) {
                    v.extend([spec("+", None, Herm::Gen), spec("-", None, Herm::Gen)])
                }
                v
            }
            Self::GroupQudit(_) => vec![spec("L", None, Herm::Gen), spec("δ", None, Herm::Herm)],
            Self::Majorana | Self::Parafermion(2) => vec![spec("c", None, Herm::Herm)],
            _ => vec![spec("c", None, Herm::Gen)],
        }
    }
    fn relations(&self) -> Vec<Relation> {
        self.relations()
            .iter()
            .map(|r| Relation {
                description: SmolStr::new(r),
            })
            .collect()
    }
    fn canonical(&self, left: &crate::LocalOp, right: &crate::LocalOp) -> Option<crate::LocalOp> {
        use crate::{AlgebraKind, LocalOp, algebra::spins_agree};
        use LocalOp::*;
        match (self, left, right) {
            (AlgebraKind::Pauli, Pauli(a), Pauli(b)) => Some(Pauli(a.mul(b))),
            (AlgebraKind::Car, Fermi(a), Fermi(b)) => Some(Fermi(a.mul(b))),
            (AlgebraKind::Majorana, Majorana(a), Majorana(b)) => Some(Majorana(a.mul(b))),
            (AlgebraKind::Ccr, Bose(a), Bose(b)) => Some(Bose(a.mul(b))),
            (AlgebraKind::Spin(_), Spin(a), Spin(b))
                if self == &left.kind() && spins_agree(a, b) =>
            {
                Some(Spin(a.mul(b)))
            }
            (AlgebraKind::Parafermion(n), Parafermion(a), Parafermion(b))
                if a.order() == *n && b.order() == *n =>
            {
                Some(Parafermion(a.mul(b)))
            }
            (AlgebraKind::GroupQudit(name), Qudit(a), Qudit(b))
                if a.group == b.group && name.as_str() == a.group.name =>
            {
                Some(Qudit(a.mul(b)))
            }
            _ => None,
        }
    }
}

/// Where a generator sits: its cell offset, its site label and the region class of the
/// site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteRef {
    pub offset: CellOffset,
    pub label: SmolStr,
    pub region: RegionClassId,
}

/// Extensible conserved-charge theory.
pub trait ChargeTheory {
    type Elem: Clone + Eq + Hash;
    type Generator;
    type Error;

    fn dual(&self, a: &Self::Elem) -> Self::Elem;
    /// The charge a single generator creates at `site`.
    fn of_generator(
        &self,
        axis: Self::Generator,
        site: &SiteRef,
    ) -> Result<Self::Elem, Self::Error>;
    /// Every channel of the charge of a product.
    fn fuse(&self, a: &Self::Elem, b: &Self::Elem) -> SmallVec<[Self::Elem; 2]>;
    fn is_trivial(&self, a: &Self::Elem) -> bool;
}

pub struct AnyonChannels<'a, T>(pub &'a T);

impl<T: AnyonTheory> ChargeTheory for AnyonChannels<'_, T> {
    type Generator = crate::AnyonCharge;
    type Elem = crate::AnyonCharge;
    type Error = std::convert::Infallible;
    fn of_generator(&self, c: Self::Elem, _: &SiteRef) -> Result<Self::Elem, Self::Error> {
        Ok(c)
    }
    fn fuse(&self, a: &Self::Elem, b: &Self::Elem) -> SmallVec<[Self::Elem; 2]> {
        a.fuse_channels(self.0, b)
    }
    fn dual(&self, a: &Self::Elem) -> Self::Elem {
        a.dual_in(self.0)
    }
    fn is_trivial(&self, a: &Self::Elem) -> bool {
        a.is_trivial()
    }
}

pub struct ParityCharges;

impl ChargeTheory for ParityCharges {
    type Generator = weyl_canonical::Grade;
    type Elem = crate::reps::ParitySet;
    type Error = std::convert::Infallible;
    fn of_generator(&self, c: Self::Generator, _: &SiteRef) -> Result<Self::Elem, Self::Error> {
        Ok(Self::Elem::from_grade(c))
    }
    fn fuse(&self, a: &Self::Elem, b: &Self::Elem) -> SmallVec<[Self::Elem; 2]> {
        smallvec::smallvec![a.combine(*b)]
    }
    fn dual(&self, a: &Self::Elem) -> Self::Elem {
        *a
    }
    fn is_trivial(&self, a: &Self::Elem) -> bool {
        a.is_even()
    }
}

pub struct CyclicCharges(pub std::num::NonZeroU32);

impl ChargeTheory for CyclicCharges {
    type Generator = u32;
    type Elem = u32;
    type Error = std::convert::Infallible;
    fn of_generator(&self, c: u32, _: &SiteRef) -> Result<u32, Self::Error> {
        Ok(c % self.0)
    }
    fn fuse(&self, a: &u32, b: &u32) -> SmallVec<[u32; 2]> {
        smallvec::smallvec![((u64::from(*a) + u64::from(*b)) % u64::from(self.0.get())) as u32]
    }
    fn dual(&self, a: &u32) -> u32 {
        let n = self.0.get();
        (n - *a % n) % n
    }
    fn is_trivial(&self, a: &u32) -> bool {
        a.is_multiple_of(self.0.get())
    }
}

/// Extensible topological-order theory interface.
pub trait TopoTheory: AnyonTheory {
    fn from_declaration(group: &str) -> Option<Self>
    where
        Self: Sized;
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

fn subscript_digits(text: &str) -> Option<u32> {
    let mut n = 0u32;
    let mut any = false;
    for c in text.chars() {
        let d = match c {
            '₀'..='₉' => c as u32 - '₀' as u32,
            '0'..='9' => c as u32 - '0' as u32,
            '_' | '{' | '}' => continue,
            _ => return None,
        };
        n = n.checked_mul(10)?.checked_add(d)?;
        any = true;
    }
    any.then_some(n)
}

/// The finite abelian group `ℤ₂`, `ℤ₂ × ℤ₄`, … written inside `D(…)`.
pub fn parse_abelian_group(text: &str) -> Option<FinGroup> {
    let compact: String = text.split_whitespace().collect();
    let mut group: Option<FinGroup> = None;
    for factor in compact.split('×') {
        let n = subscript_digits(
            factor
                .strip_prefix('ℤ')
                .or_else(|| factor.strip_prefix('Z'))?,
        )?;
        if !(2..=64).contains(&n) {
            return None;
        }
        let cyclic = FinGroup::cyclic(n);
        group = Some(match group {
            None => cyclic,
            Some(g) => FinGroup::direct_product(&g, &cyclic),
        });
    }
    group
}

impl TopoTheory for AbelianTopoTheory {
    fn from_declaration(group: &str) -> Option<Self> {
        Some(Self::new(AbelianDouble::from_group(parse_abelian_group(
            group,
        )?)))
    }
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
