//! Core type representations (`Kind`, `OpTy`, `Ty`, `Typed`, `TypeInterner`)
//! of the type system.

use std::collections::BTreeMap;
use std::fmt;

use indexmap::IndexSet;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_topo::{AnyonId, AnyonTheory};

use crate::err::{Err, Valuation, VarSet};
use crate::reps::Reps;

/// Identifier for a registered operator algebra family.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AlgId(pub u32);

/// Identifier for a translation-equivalence region class (bulk, rough boundary, smooth top, ...).
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct RegionClassId(pub u32);

/// Interned identifier for an [`OpTy`] inside [`TypeInterner`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OpTyId(pub u32);

/// 2D unit-cell integer offset `(dx, dy)` relative to a region-class representative.
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct CellOffset(pub [i32; 2]);

impl CellOffset {
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self([dx, dy])
    }

    pub fn manhattan_dist(self, other: Self) -> i32 {
        (self.0[0] - other.0[0]).abs() + (self.0[1] - other.0[1]).abs()
    }
}

/// Kinds distinguish namespaces (groups, lattices, operators, scalars, etc.).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Kind {
    Nat,
    Int,
    Real,
    Complex,
    Group,
    Lattice,
    SiteSet,
    Space,
    Algebra,
    Op,
    Topo,
    Sector,
    Series,
    Model,
}

/// Scalar base types.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarTy {
    Nat,
    Int,
    Real,
    Complex,
    Bool,
}

impl fmt::Display for ScalarTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nat => write!(f, "positive integer"),
            Self::Int => write!(f, "integer"),
            Self::Real => write!(f, "real number"),
            Self::Complex => write!(f, "complex number"),
            Self::Bool => write!(f, "boolean"),
        }
    }
}

/// Hermiticity refinement class.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Herm {
    Herm,
    AntiHerm,
    #[default]
    Gen,
}

impl Herm {
    pub fn intersect(self, other: Self) -> Self {
        if self == other { self } else { Self::Gen }
    }

    pub fn flip(self) -> Self {
        match self {
            Self::Herm => Self::AntiHerm,
            Self::AntiHerm => Self::Herm,
            Self::Gen => Self::Gen,
        }
    }
}

impl fmt::Display for Herm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Herm => write!(f, "Hermitian"),
            Self::AntiHerm => write!(f, "anti-Hermitian"),
            Self::Gen => write!(f, "general"),
        }
    }
}

/// O(3) vector transformation character (a strict index).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VectorKind {
    #[default]
    Scalar,
    Polar,
    Axial,
    PseudoScalar,
}

impl VectorKind {
    /// $O(3)$ tensor-product / scalar-contraction character multiplication.
    pub const fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Scalar, v) | (v, Self::Scalar) => v,
            (Self::Polar, Self::Polar)
            | (Self::Axial, Self::Axial)
            | (Self::PseudoScalar, Self::PseudoScalar) => Self::Scalar,
            (Self::Polar, Self::Axial) | (Self::Axial, Self::Polar) => Self::PseudoScalar,
            (Self::PseudoScalar, Self::Polar) | (Self::Polar, Self::PseudoScalar) => Self::Axial,
            (Self::PseudoScalar, Self::Axial) | (Self::Axial, Self::PseudoScalar) => Self::Polar,
        }
    }
}

/// Discrete $\mathbb{Z}_2$ parity ($\mathcal{T}$ or $\mathcal{P}$).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Parity {
    #[default]
    Even,
    Odd,
}

impl Parity {
    pub const fn flip(self) -> Self {
        match self {
            Self::Even => Self::Odd,
            Self::Odd => Self::Even,
        }
    }

    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, Self::Even) | (Self::Odd, Self::Odd) => Self::Even,
            (Self::Even, Self::Odd) | (Self::Odd, Self::Even) => Self::Odd,
        }
    }
}

impl fmt::Display for Parity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Even => write!(f, "even"),
            Self::Odd => write!(f, "odd"),
        }
    }
}

/// Strict physical indices that must match across addition.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct StrictIndices {
    /// Physical dimension exponent vector (e.g. `[energy, length, time, charge]`).
    pub dim: [i8; 4],
    pub vector_kind: VectorKind,
    /// Optional time-reversal $\mathcal{T}$ parity (`None` when unconstrained).
    pub t_parity: Option<Parity>,
    /// Optional spatial-inversion $\mathcal{P}$ parity (`None` when unconstrained).
    pub p_parity: Option<Parity>,
}

impl StrictIndices {
    pub const fn with_dim(dim: [i8; 4]) -> Self {
        Self {
            dim,
            vector_kind: VectorKind::Scalar,
            t_parity: None,
            p_parity: None,
        }
    }

    pub const fn scalar_even(dim: [i8; 4]) -> Self {
        Self {
            dim,
            vector_kind: VectorKind::Scalar,
            t_parity: Some(Parity::Even),
            p_parity: Some(Parity::Even),
        }
    }

    pub const fn with_vector_kind(mut self, vector_kind: VectorKind) -> Self {
        self.vector_kind = vector_kind;
        self
    }

    pub const fn with_parities(
        mut self,
        t_parity: Option<Parity>,
        p_parity: Option<Parity>,
    ) -> Self {
        self.t_parity = t_parity;
        self.p_parity = p_parity;
        self
    }
}

/// Symbolic support template: region class + finite set of `(cell_offset, site_label)` pairs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct SuppTemplate {
    pub region: RegionClassId,
    pub sites: SmallVec<[(CellOffset, SmolStr); 8]>,
}

impl SuppTemplate {
    pub fn single(region: RegionClassId, offset: CellOffset, label: impl Into<SmolStr>) -> Self {
        let mut sites = SmallVec::new();
        sites.push((offset, label.into()));
        Self { region, sites }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut sites = self.sites.clone();
        for s in &other.sites {
            if !sites.contains(s) {
                sites.push(s.clone());
            }
        }
        sites.sort();
        Self {
            region: self.region,
            sites,
        }
    }

    /// Maximum Manhattan cell diameter across the support template.
    pub fn diameter(&self) -> i32 {
        let mut max_d = 0;
        for (i, (a, _)) in self.sites.iter().enumerate() {
            for (b, _) in &self.sites[i + 1..] {
                max_d = max_d.max(a.manhattan_dist(*b));
            }
        }
        max_d
    }
}

/// Sparse symplectic grade vector over a symbolic support (L-independent).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PauliGrade {
    /// Sorted map from symbolic site `(CellOffset, site_label)` to non-identity Pauli axis.
    #[serde(with = "map_as_pairs")]
    pub factors: BTreeMap<(CellOffset, SmolStr), PauliAxis>,
}

impl PauliGrade {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn single(offset: CellOffset, site: impl Into<SmolStr>, axis: PauliAxis) -> Self {
        let mut factors = BTreeMap::new();
        factors.insert((offset, site.into()), axis);
        Self { factors }
    }

    pub fn is_identity(&self) -> bool {
        self.factors.is_empty()
    }
}

/// Homogeneous or mixed operator grade.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GradeSet {
    Single(PauliGrade),
    Mixed(SmallVec<[PauliGrade; 2]>),
}

impl GradeSet {
    pub fn identity() -> Self {
        Self::Single(PauliGrade::identity())
    }

    pub fn as_single(&self) -> Option<&PauliGrade> {
        match self {
            Self::Single(g) => Some(g),
            Self::Mixed(_) => None,
        }
    }

    /// The direct summands: one grade when homogeneous, each component when mixed.
    pub fn elems(&self) -> impl Iterator<Item = &PauliGrade> {
        match self {
            Self::Single(g) => std::slice::from_ref(g).iter(),
            Self::Mixed(gs) => gs.iter(),
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut items: SmallVec<[PauliGrade; 2]> = SmallVec::new();
        let mut push_unique = |g: &PauliGrade| {
            if !items.contains(g) {
                items.push(g.clone());
            }
        };
        match self {
            Self::Single(g) => push_unique(g),
            Self::Mixed(gs) => gs.iter().for_each(&mut push_unique),
        }
        match other {
            Self::Single(g) => push_unique(g),
            Self::Mixed(gs) => gs.iter().for_each(&mut push_unique),
        }
        if items.len() == 1 {
            Self::Single(items.pop().unwrap())
        } else {
            Self::Mixed(items)
        }
    }
}

/// Formal sum of anyon charges located at symbolic stabilizer positions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AnyonCharge {
    pub terms: SmallVec<[(SmolStr, AnyonId); 4]>,
}

impl AnyonCharge {
    pub fn trivial() -> Self {
        Self::default()
    }

    pub fn single(pos: impl Into<SmolStr>, anyon: AnyonId) -> Self {
        let mut terms = SmallVec::new();
        if anyon.0 != 0 {
            terms.push((pos.into(), anyon));
        }
        Self { terms }
    }

    pub fn is_trivial(&self) -> bool {
        self.terms.is_empty()
    }

    /// Build a canonical, position-sorted `AnyonCharge` by fusing entries at identical
    /// positions under `theory`.
    ///
    /// Fails with [`NonUniqueFusion`] when two anyons at the same position have more than
    /// one fusion channel: such a position carries no single charge, and no identifier
    /// arithmetic may stand in for the fusion.
    pub fn from_terms<T: AnyonTheory>(
        theory: &T,
        entries: impl IntoIterator<Item = (SmolStr, AnyonId)>,
    ) -> Result<Self, NonUniqueFusion> {
        let mut map: BTreeMap<SmolStr, AnyonId> = BTreeMap::new();
        for (pos, id) in entries {
            if id.0 == 0 {
                continue;
            }
            match map.get(&pos).copied() {
                None => {
                    map.insert(pos, id);
                }
                Some(prev) => {
                    let fused = fuse_unique(theory, prev, id)?;
                    if fused.0 == 0 {
                        map.remove(&pos);
                    } else {
                        map.insert(pos, fused);
                    }
                }
            }
        }
        let terms = map.into_iter().collect();
        Ok(Self { terms })
    }

    /// Fuse two `AnyonCharge`s position-wise under `theory` (the charge of a product).
    pub fn fuse_in<T: AnyonTheory>(
        &self,
        theory: &T,
        other: &Self,
    ) -> Result<Self, NonUniqueFusion> {
        Self::from_terms(theory, self.terms.iter().chain(&other.terms).cloned())
    }

    /// Every fusion channel of the product of two charges, position by position: the
    /// charge of a product is the tensor product in the fusion ring, a direct sum when
    /// some fusion has several channels.
    pub fn fuse_channels<T: AnyonTheory>(&self, theory: &T, other: &Self) -> SmallVec<[Self; 2]> {
        let mut branches: Vec<BTreeMap<SmolStr, AnyonId>> = vec![BTreeMap::new()];
        for (pos, id) in self.terms.iter().chain(&other.terms) {
            if id.0 == 0 {
                continue;
            }
            let mut next = Vec::with_capacity(branches.len());
            for branch in branches {
                match branch.get(pos).copied() {
                    None => {
                        let mut b = branch;
                        b.insert(pos.clone(), *id);
                        next.push(b);
                    }
                    Some(prev) => {
                        for (c, _) in theory.fuse(prev, *id).channels {
                            let mut b = branch.clone();
                            if c.0 == 0 {
                                b.remove(pos);
                            } else {
                                b.insert(pos.clone(), c);
                            }
                            if !next.contains(&b) {
                                next.push(b);
                            }
                        }
                    }
                }
            }
            branches = next;
        }
        branches
            .into_iter()
            .map(|b| Self {
                terms: b.into_iter().collect(),
            })
            .collect()
    }

    /// Every channel of the total bulk charge (all positions fused, positions ignored).
    pub fn net_channels<T: AnyonTheory>(&self, theory: &T) -> SmallVec<[AnyonId; 2]> {
        let mut acc: SmallVec<[AnyonId; 2]> = SmallVec::new();
        acc.push(AnyonId(0));
        for &(_, id) in &self.terms {
            let mut next: SmallVec<[AnyonId; 2]> = SmallVec::new();
            for a in &acc {
                for (c, _) in theory.fuse(*a, id).channels {
                    if !next.contains(&c) {
                        next.push(c);
                    }
                }
            }
            acc = next;
        }
        acc
    }

    /// Total fused bulk charge across all positions in `theory` (ignoring stabilizer
    /// position). Fails when some fusion along the way has no unique channel.
    pub fn net_charge<T: AnyonTheory>(&self, theory: &T) -> Result<AnyonId, NonUniqueFusion> {
        let mut acc = AnyonId(0);
        for &(_, id) in &self.terms {
            if acc.0 == 0 {
                acc = id;
            } else if id.0 != 0 {
                acc = fuse_unique(theory, acc, id)?;
            }
        }
        Ok(acc)
    }
}

/// Two anyons whose fusion has no unique outcome, so a charge built from them is not a
/// single anyon. Raised instead of guessing a channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonUniqueFusion {
    pub a: AnyonId,
    pub b: AnyonId,
    pub a_name: SmolStr,
    pub b_name: SmolStr,
    /// Number of distinct fusion channels (with multiplicity) of `a × b`.
    pub channels: u32,
}

impl fmt::Display for NonUniqueFusion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the fusion {} × {} has {} channels, so the charge is not a single anyon",
            self.a_name, self.b_name, self.channels
        )
    }
}

impl std::error::Error for NonUniqueFusion {}

/// The unique fusion channel of `a × b`, or [`NonUniqueFusion`].
pub fn fuse_unique<T: AnyonTheory>(
    theory: &T,
    a: AnyonId,
    b: AnyonId,
) -> Result<AnyonId, NonUniqueFusion> {
    let result = theory.fuse(a, b);
    result.unique().ok_or_else(|| NonUniqueFusion {
        a,
        b,
        a_name: SmolStr::new(theory.anyon_name(a)),
        b_name: SmolStr::new(theory.anyon_name(b)),
        channels: result.channels.iter().map(|&(_, n)| n).sum(),
    })
}

/// Homogeneous or mixed charge set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChargeSet {
    Single(AnyonCharge),
    Mixed(SmallVec<[AnyonCharge; 2]>),
}

impl ChargeSet {
    pub fn trivial() -> Self {
        Self::Single(AnyonCharge::trivial())
    }

    pub fn is_trivial(&self) -> bool {
        match self {
            Self::Single(c) => c.is_trivial(),
            Self::Mixed(cs) => cs.iter().all(AnyonCharge::is_trivial),
        }
    }

    /// Distinct net charges across all branches and fusion channels of this `ChargeSet`.
    pub fn net_charges<T: AnyonTheory>(&self, theory: &T) -> SmallVec<[AnyonId; 2]> {
        let mut out: SmallVec<[AnyonId; 2]> = SmallVec::new();
        for c in self.branches() {
            for net in c.net_channels(theory) {
                if !out.contains(&net) {
                    out.push(net);
                }
            }
        }
        out
    }

    /// The branches of this set (one for `Single`).
    pub fn branches(&self) -> &[AnyonCharge] {
        match self {
            Self::Single(c) => std::slice::from_ref(c),
            Self::Mixed(cs) => cs,
        }
    }

    /// Charge set of a product `a · b`: the tensor product in the fusion ring. Every branch
    /// of `self` is fused with every branch of `other` in every channel, deduplicated. (A
    /// sum combines branches by [`Self::union`] instead.)
    pub fn fuse_pairwise<T: AnyonTheory>(&self, theory: &T, other: &Self) -> Self {
        let mut items: SmallVec<[AnyonCharge; 2]> = SmallVec::new();
        for ca in self.branches() {
            for cb in other.branches() {
                for fused in ca.fuse_channels(theory, cb) {
                    if !items.contains(&fused) {
                        items.push(fused);
                    }
                }
            }
        }
        match items.len() {
            0 => Self::trivial(),
            1 => Self::Single(items.pop().unwrap()),
            _ => Self::Mixed(items),
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut items: SmallVec<[AnyonCharge; 2]> = SmallVec::new();
        let mut push_unique = |c: &AnyonCharge| {
            if !items.contains(c) {
                items.push(c.clone());
            }
        };
        match self {
            Self::Single(c) => push_unique(c),
            Self::Mixed(cs) => cs.iter().for_each(&mut push_unique),
        }
        match other {
            Self::Single(c) => push_unique(c),
            Self::Mixed(cs) => cs.iter().for_each(&mut push_unique),
        }
        if items.len() == 1 {
            Self::Single(items.pop().unwrap())
        } else {
            Self::Mixed(items)
        }
    }
}

/// Operator type: the algebra it lives in, where it is supported, its Hermiticity, and
/// its representation content under every symmetry it is graded by ([`Reps`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OpTy {
    pub alg: AlgId,
    pub supp: SuppTemplate,
    pub herm: Herm,
    pub reps: Reps,
}

/// Topological-order index of a model: the theory and the conditions under which the model
/// is at one of its fixed points. Away from them the type claims no phase.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TopoIndex {
    pub theory: SmolStr,
    /// Extra conditions defining the fixed point (`V = 0`, …); empty at the bare fixed point.
    pub fixed_point: Vec<SmolStr>,
}

/// High-level model type `Model[Λ; 𝔄; G; 𝒞@θ]`: a Hermitian local
/// Hamiltonian family on lattice `Λ` in algebra `𝔄`, with symmetry `G`, at a fixed point of
/// topological order `𝒞`, plus boundary condensations proven at that fixed point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelTy {
    pub lattice: SmolStr,
    pub alg: AlgId,
    /// Human description of the local algebra (`Qudit⟨ℤ₂⟩ on edges(Λ)`).
    pub algebra: SmolStr,
    pub symmetry: Option<SmolStr>,
    pub topo: Option<TopoIndex>,
    /// `(boundary, condensed anyons)` refinements carried by construction.
    pub condensates: Vec<(SmolStr, Vec<SmolStr>)>,
    /// The operator type the model is a subtype of.
    pub op: OpTy,
}

/// Core Weyl value type.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ty {
    Scalar(ScalarTy),
    Series {
        base: ScalarTy,
        vars: VarSet,
        val: Valuation,
    },
    Op(OpTyId),
    Zero,
    Model(Box<ModelTy>),
}

/// Value type paired with its static error grade `τ @ ε`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Typed {
    pub ty: Ty,
    pub err: Err,
}

impl Typed {
    pub fn exact(ty: Ty) -> Self {
        Self {
            ty,
            err: Err::exact(),
        }
    }

    pub fn new(ty: Ty, err: Err) -> Self {
        Self { ty, err }
    }

    /// Format in physicist-friendly vocabulary for `weylc explain`.
    pub fn explain(&self, interner: &TypeInterner) -> String {
        match &self.ty {
            Ty::Scalar(s) => {
                if self.err.is_exact() {
                    format!("{s}, exact")
                } else if !self.err.epi.is_exact() {
                    format!("{s} ± σ (extrapolated: {})", self.err.epi)
                } else {
                    format!("{s} + {}", self.err.trunc)
                }
            }
            Ty::Series { base, vars, .. } => {
                let vlist = vars
                    .vars
                    .iter()
                    .map(SmolStr::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                if self.err.is_exact() {
                    format!("power series in ({vlist}) of {base}, exact")
                } else {
                    format!("power series in ({vlist}) + {}", self.err)
                }
            }
            Ty::Op(id) => {
                let op = interner.get_op(*id);
                let supp_names: Vec<String> = op
                    .supp
                    .sites
                    .iter()
                    .map(|(off, lbl)| {
                        if off.0 == [0, 0] {
                            lbl.to_string()
                        } else {
                            format!("{lbl}@({},{})", off.0[0], off.0[1])
                        }
                    })
                    .collect();
                let err_str = if self.err.is_exact() {
                    "exact".to_string()
                } else {
                    format!("+ {}", self.err)
                };
                if supp_names.is_empty() {
                    format!("{} operator, {}", op.herm, err_str)
                } else {
                    format!(
                        "{} operator, support {{{}}}, {}",
                        op.herm,
                        supp_names.join(", "),
                        err_str
                    )
                }
            }
            Ty::Zero => "Zero (symmetry-forbidden), exact".to_string(),
            Ty::Model(m) => {
                let topo = m
                    .topo
                    .as_ref()
                    .map(|t| {
                        if t.fixed_point.is_empty() {
                            format!(", topological order {}", t.theory)
                        } else {
                            let at: Vec<&str> = t.fixed_point.iter().map(SmolStr::as_str).collect();
                            format!(", topological order {} at {}", t.theory, at.join(", "))
                        }
                    })
                    .unwrap_or_default();
                let sym = m
                    .symmetry
                    .as_ref()
                    .map(|g| format!(", symmetry {g}"))
                    .unwrap_or_default();
                let bdy: String = m
                    .condensates
                    .iter()
                    .map(|(b, l)| {
                        let names: Vec<&str> = l.iter().map(SmolStr::as_str).collect();
                        format!(", {b} condenses {{{}}}", names.join(", "))
                    })
                    .collect();
                let err = if self.err.is_exact() {
                    "exact".to_string()
                } else {
                    format!("+ {}", self.err)
                };
                format!("model on {}{topo}{sym}{bdy}, {err}", m.lattice)
            }
        }
    }
}

/// Deduplicating interner for [`OpTy`] so operator type comparisons are O(1) integer checks.
#[derive(Debug, Default, Clone)]
pub struct TypeInterner {
    ops: IndexSet<OpTy>,
}

impl TypeInterner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_op(&mut self, op: OpTy) -> OpTyId {
        let (idx, _) = self.ops.insert_full(op);
        OpTyId(idx as u32)
    }

    pub fn get_op(&self, id: OpTyId) -> &OpTy {
        self.ops
            .get_index(id.0 as usize)
            .expect("invalid OpTyId in TypeInterner")
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Serde form of a map whose keys are not strings: a list of `[key, value]` pairs in key
/// order, which every self-describing format (JSON included) can hold.
mod map_as_pairs {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<K, V, S>(map: &BTreeMap<K, V>, s: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        s.collect_seq(map.iter())
    }

    pub fn deserialize<'de, K, V, D>(d: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Ok(Vec::<(K, V)>::deserialize(d)?.into_iter().collect())
    }
}
