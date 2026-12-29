//! Fermion normal forms of HIR expressions.
//!
//! CAR has no pure-phase exchange law, so the bicharacter rules cannot decide whether
//! `c†_i c_j + c†_j c_i` is Hermitian or whether `[n_i, c†_i]` vanishes. For expressions
//! built from fermion modes the elaborator therefore computes the exact normal-ordered
//! polynomial, with the symbolic real couplings kept as commuting indeterminates, and
//! lets it refine the operator type and decide commutator claims.
//!
//! Symbolic sites with different labels are different modes. A sum `Σ_i f(i)` is
//! represented by its summand times a formal tag for the summation domain: the sum is
//! Hermitian if the summand is, sums over the same domain add, and nothing is concluded
//! from a product involving a sum.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use smol_str::SmolStr;
use weyl_canonical::{
    BoseWord, CRational, FermiWord, Monomial, OperatorAlgebra, ParaWord, ParamWord, Poly,
    SpinComponent, SpinPoly, SpinWord, Tensor,
};
use weyl_types::{ScalarTy, Ty};

use super::Elaborator;
mod exchange;
use crate::hir::{
    ClusterShape, CompIdx, DomainExpr, Expr, ExprId, LatticeCell, LatticeGeometry, LatticeSpec,
    ScalarExpr, SiteExpr,
};
use crate::lattice::Extent;

/// The species of a declared mode field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Species {
    Finite,
    Fermion,
    Boson,
    Majorana,
    /// Spin `S`, carrying `2S`.
    Spin(u16),
    /// ℤ_N parafermions, carrying `N`.
    Parafermion(u32),
}

impl Species {
    pub(super) fn field(
        identity: &crate::hir::GivenIdentity,
    ) -> Option<(Self, &crate::hir::SiteSet)> {
        use crate::hir::GivenIdentity as G;
        Some(match identity {
            G::FermionField { on_sites } => (Self::Fermion, on_sites),
            G::BosonField { on_sites, .. } => (Self::Boson, on_sites),
            G::MajoranaField { on_sites } => (Self::Majorana, on_sites),
            G::SpaceField { on_sites, .. } => (Self::Finite, on_sites),
            G::SpinField {
                on_sites, two_s, ..
            } => (Self::Spin(*two_s), on_sites),
            G::ParafermionField { n, on_sites } => (Self::Parafermion(*n), on_sites),
            _ => return None,
        })
    }

    pub(super) fn resolve(
        self,
        space: Option<&weyl_types::space::FiniteSpace>,
        scripts: &[String],
    ) -> Option<(weyl_types::GenSpec, Vec<String>)> {
        use weyl_types::{AlgebraFamily, AlgebraKind};
        let family = match self {
            Self::Finite => return space?.resolve(scripts),
            Self::Fermion => AlgebraKind::Car,
            Self::Majorana => AlgebraKind::Majorana,
            Self::Boson => AlgebraKind::Ccr,
            Self::Spin(s) => AlgebraKind::Spin(Some(s)),
            Self::Parafermion(n) => AlgebraKind::Parafermion(n),
        };
        family.resolve(scripts)
    }
}

/// A word of the graded tensor product CAR ⊗ CCR ⊗ Spin ⊗ ℤ_N: odd words (fermion
/// modes, and ℤ₂ parafermions, which are Majorana modes) anticommute with each other and
/// every other pair commutes; ℤ_N parafermions with N > 2 are parity-even and carry their
/// ω-exchange inside the word. A Majorana field is `γ = c + c†` on a fermion mode of its
/// own. Parafermion phases outside `ℚ(i)` are part of the [`ParaWord`].
pub(super) type FieldWord = Tensor<FermiWord, Tensor<BoseWord, Tensor<SpinWord, ParaWord>>>;
pub(super) type SymFermi = Poly<Tensor<ParamWord, FieldWord>>;

/// A normal form together with what it may be used for.
#[derive(Debug, Clone)]
pub(super) struct FermiNf {
    pub poly: SymFermi,
    /// Carries a summation tag: sound for sums and adjoints, not for products.
    pub summed: bool,
    /// Whether a mode, spin or parafermion generator occurs, or a Pauli operator at a
    /// site that a ring's period reduces: the normal form, not the Pauli bicharacter,
    /// then decides the expression's claims.
    pub fermionic: bool,
    /// Whether any operator occurs, a Pauli operator included (otherwise the expression
    /// is a plain scalar).
    pub operator: bool,
}

/// Numbering of the symbolic modes and parameters met while normalizing.
///
/// Fermion, boson and spin modes only need distinct numbers, so they are numbered by
/// first occurrence. A parafermion exchange phase depends on which site comes first on
/// the lattice, so a parafermion mode is numbered by its lattice position (ties at one
/// site broken by declaration order of the field). Concrete sites sit at their value;
/// the sites `i + δ` of one symbolic label sit at `δ`. When the relative position of
/// different labels (or of a label and a concrete site) matters, the position of each
/// label is a site-order scenario: see [`under_every_site_order`].
#[derive(Debug, Default)]
pub(super) struct ModeTable {
    charge_action: Option<u32>,
    bond_origin: Option<i64>,
    distinct: Vec<(SmolStr, SmolStr)>,
    spin_image: Option<SpinImage>,
    physical: BTreeMap<u32, usize>,
    labels: Vec<(SmolStr, SmolStr)>,
    pub(super) params: Vec<SmolStr>,
    /// Synthetic inverse-linear-form atoms (`__inv(…)`) mapped to `(h0_params, LinearForm)`
    /// for symbolic-denominator SW results read back into downstream normal forms.
    pub(super) sym_rat_atoms: BTreeMap<SmolStr, (Vec<SmolStr>, crate::sir::LinearForm)>,
    /// The parafermion sites met, as `(label, δ)`; a concrete site has an integer label.
    para_sites: Vec<(SmolStr, i64)>,
    /// The lattice offset of each symbolic label in the current scenario. `None`: the
    /// first symbolic label sits at 0 and a second one makes the order ambiguous.
    offsets: Option<Vec<(SmolStr, i64)>>,
    ambiguous: bool,
    /// The normal form of each definition body met in this scenario, so that a
    /// definition shared by several references is normalized once; keyed also by the
    /// number of enclosing binders, which fixes the names its own binders get, and for a
    /// family member by the site its index is bound to.
    defined: HashMap<DefinitionKey, Option<FermiNf>>,
    /// The sum binders in scope, innermost last. The `k`-th is renamed `⟨Σk⟩`, so that
    /// `Σ_i c_i` and `Σ_j c_j` are one normal form. A binder of an enclosing scope that a
    /// definition body cannot see is kept as an empty name, which no site matches.
    bound: Vec<SmolStr>,
    /// The site each binder of `bound` stands for, as `(δ, label)`: while a sum is
    /// written out site by site (see `expand`), or for the index of a family reference
    /// (`A_1`, `A_{i+1}`) read where it is referenced; `None` for a symbolic binder.
    bound_at: Vec<Option<(i64, SmolStr)>>,
    /// Write a sum over the vertices of the one lattice out over its `n` sites, instead
    /// of keeping it symbolic; `expand_budget` bounds the bodies so normalized.
    expand: Option<i64>,
    expand_budget: usize,
    /// Expression nodes a cluster normal form has visited, across nested sums and the
    /// definitions they reference (see [`MAX_CLUSTER_STEPS`]).
    cluster_steps: usize,
    /// While expanding: a site was met that is symbolic, or outside the open chain, so
    /// the written-out sum does not stand for the claim.
    pub(super) unexpanded: bool,
    /// The walk reached [`MAX_NF_DEPTH`] since the flag was last cleared: a result so
    /// cut off depends on how deep it was asked for, and is not memoized.
    depth_cut: bool,
    /// The label of each parafermion mode id met in this scenario; a position that two
    /// labels reach in one scenario is kept as [`SHARED_SITE`].
    para_labels: HashMap<u32, SmolStr>,
    /// Whether the lattice may close on itself, so that `i + 1` may sit before `i` (the
    /// closing bond of a ring): each symbolic site `i + δ` (δ reduced by a known period)
    /// is then placed as a label of its own, ordered freely against `i`.
    wrap: Wrap,
    /// A site was placed as a label of its own, so some scenarios may not be realizable
    /// on the lattice: they can confirm a claim that holds in all of them, never refute.
    approximate: bool,
    /// The symbolic parafermion sites `(label, δ)` on a chain, ring or cluster of `n`
    /// sites, which keep `1 ≤ x + δ ≤ n` in every scenario.
    para_bounds: Vec<(SmolStr, i64, i64)>,
}

/// A definition body, the number of binders around it, and the site a family member's
/// index is bound to.
type DefinitionKey = (ExprId, usize, Option<(i64, SmolStr)>);

/// The shape of the lattices the fields live on: whether symbolic sites keep their
/// order along the lattice, and the lengths that bound or wrap them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Wrap {
    /// Some lattice may close on itself (with none declared, the implicit one may).
    pub(super) closed: bool,
    /// The shape of every field's lattice when exactly one lattice is declared.
    pub(super) all: Option<Shape>,
    /// The shape of each field's lattice when several are declared.
    pub(super) fields: Rc<[(SmolStr, Shape)]>,
    /// Some field lives off the vertices (on edges, plaquettes, …), so a sum over an
    /// implicit index need not run over the vertices.
    pub(super) off_vertex: bool,
}

/// The shape of one declared lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// An open chain, of this many sites if known: `i < i + 1`, sites in `1..=n`.
    Chain(Option<i64>),
    /// A ring of this many sites if known: `i + 1` may sit before `i`.
    Ring(Option<i64>),
    /// A lattice that may close on itself, of unknown length.
    MayClose,
    /// A finite cluster of this many sites, not periodic, whose symbolic sites keep no
    /// known order (a `dimer`, a cluster not declared `open`).
    Cluster(i64),
}

impl Wrap {
    /// The shape of the lattice `field` lives on.
    fn shape(&self, field: &str) -> Shape {
        self.fields
            .iter()
            .find(|(name, _)| name.as_str() == field)
            .map(|&(_, shape)| shape)
            .or(self.all)
            .unwrap_or(if self.closed {
                Shape::MayClose
            } else {
                Shape::Chain(None)
            })
    }

    /// Whether the lattice `field` lives on may close on itself.
    fn closes(&self, field: &str) -> bool {
        !matches!(self.shape(field), Shape::Chain(_))
    }

    /// The period of the ring `field` lives on, if it is known.
    pub(super) fn period(&self, field: &str) -> Option<i64> {
        match self.shape(field) {
            Shape::Ring(period) => period.filter(|&p| p > 0),
            _ => None,
        }
    }

    /// The number of sites, numbered `1..=n`, of the chain, ring or cluster `field` lives
    /// on, if it is known.
    fn site_count(&self, field: &str) -> Option<i64> {
        match self.shape(field) {
            Shape::Chain(n) | Shape::Ring(n) => n.filter(|&n| n > 0),
            Shape::Cluster(n) => (n > 0).then_some(n),
            Shape::MayClose => None,
        }
    }

    /// The number of vertices of the one lattice every field lives on, when it is a
    /// chain, ring or finite cluster of known size: a sum over its vertices can be written
    /// out site by site. (An implicit index runs over the vertices only when every field
    /// lives on them; see [`ModeTable::expands`].)
    pub(super) fn sites(&self) -> Option<i64> {
        match self.all? {
            Shape::Chain(n) | Shape::Ring(n) if self.fields.is_empty() => n.filter(|&n| n > 0),
            Shape::Cluster(n) if self.fields.is_empty() && n > 0 => Some(n),
            _ => None,
        }
    }
}

/// The label of a parafermion position that several labels reached: it may coincide
/// with any site.
const SHARED_SITE: &str = "⟨Σshared⟩";

/// The largest number of site-order scenarios worth enumerating, and of placements
/// tried while enumerating them.
const MAX_SITE_ORDERS: usize = 4096;
const MAX_PLACEMENTS: usize = 1 << 16;
/// The most terms a product of normal forms may have before it is given up: a bound on
/// the product of the factors' term counts, checked before multiplying.
pub(super) const MAX_NF_TERMS: usize = 1 << 16;
/// The most sum bodies normalized while sums are written out site by site.
const MAX_EXPANDED_BODIES: usize = 4096;
/// The highest power of a coupling a product may reach before it is given up, far
/// below the `u16` exponents of a parameter word.
pub(super) const MAX_PARAM_POWER: u32 = 1 << 12;
/// The highest boson exponent a product may reach before it is given up, far below the
/// `u16` exponents of a boson word.
const MAX_BOSE_POWER: u32 = 1 << 12;
/// The most bits a coefficient of a product may reach before it is given up: a product's
/// coefficients have at most the sum of its factors' bits, plus the few its terms add.
pub(super) const MAX_COEFF_BITS: u64 = 1 << 14;
/// Why a cluster normal form was given up past the budget.
const OVER_BUDGET: &str = "the normal form exceeds its term budget";
/// Most sites one sum over a finite cluster may range over.
const MAX_CLUSTER_SUM_TERMS: i64 = 1 << 12;
/// Most modes a cluster an invariance is decided on may have: its doublets, generator
/// images and mode names are allocated mode by mode.
const MAX_CLUSTER_MODES: i64 = 1 << 12;
/// Most expression nodes one cluster normal form may visit: each sum is bounded by
/// [`MAX_CLUSTER_SUM_TERMS`], but sums nest, and a definition is expanded wherever it is
/// referenced, so only a bound on the whole walk bounds the work.
const MAX_CLUSTER_STEPS: usize = 1 << 20;
/// The deepest expression nesting, definitions included, the normal form follows.
const MAX_NF_DEPTH: u32 = 256;
/// Parafermion positions are kept within `±PARA_SPAN`.
const PARA_SPAN: i64 = 1 << 20;

impl ModeTable {
    pub(super) fn restrict(&self, mut op: SymFermi) -> Option<SymFermi> {
        for (&first, &d) in &self.physical {
            let bits = d.next_power_of_two().trailing_zeros().max(1);
            for v in d..(1usize << bits) {
                let mut projector = SpinPoly::identity();
                for bit in 0..bits {
                    let weight = if v & (1 << bit) == 0 { -1 } else { 1 };
                    projector = projector.mul(&SpinPoly::spin_projector(first + bit, 1, weight));
                }
                let excluded = bounded_mul(&op, &spin(&projector))?;
                op = within_nf(op.sub(&excluded))?;
            }
        }
        Some(op)
    }
    pub(super) fn equal(&self, a: &SymFermi, b: &SymFermi) -> Option<bool> {
        if a == b {
            return Some(true);
        }
        if self.physical.is_empty() {
            return Some(false);
        }
        Some(self.restrict(a.sub(b))?.is_zero())
    }
    fn imaginary(&self) -> CRational {
        if self.spin_image.as_ref().is_some_and(|a| a.anti) {
            CRational::i().conj()
        } else {
            CRational::i()
        }
    }
    /// `f`, and whether the depth cut-off was reached inside it; the flag stays set for
    /// the enclosing walk.
    fn tracking_cut<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> (T, bool) {
        let outer = std::mem::replace(&mut self.depth_cut, false);
        let value = f(self);
        let cut = self.depth_cut;
        self.depth_cut |= outer;
        (value, cut)
    }

    /// Index `name` as `(δ, label)`: a bound index by its binder depth, or the site it
    /// stands for.
    fn index_site(&self, name: &SmolStr) -> (i64, SmolStr) {
        match self.bound.iter().rposition(|b| b == name) {
            Some(k) => match self.bound_at.get(k).cloned().flatten() {
                Some(site) => site,
                None => (0, SmolStr::new(format!("⟨Σ{k}⟩"))),
            },
            None => (0, name.clone()),
        }
    }

    /// The name of index `name`, an offset included.
    fn index_name(&self, name: &SmolStr) -> SmolStr {
        match self.index_site(name) {
            (0, label) => label,
            (delta, label) => match label.parse::<i64>().ok().and_then(|v| v.checked_add(delta)) {
                Some(at) => SmolStr::new(at.to_string()),
                None => SmolStr::new(format!("{label}{delta:+}")),
            },
        }
    }

    /// A site as `(δ, label)`: `i + δ` for a bare index; a family site `d_{i+δ}` keeps
    /// its index in the label, so `d_i` and `d_j` are distinct sites.
    fn site_key(&self, site: &SiteExpr) -> (i64, SmolStr) {
        // A concrete site keeps no offset and one spelling: `1 + 1` and `02` are site `2`.
        let fold = |(delta, label): (i64, SmolStr)| match label.parse::<i64>() {
            Ok(value) => match value.checked_add(delta) {
                Some(at) => (0, SmolStr::new(at.to_string())),
                None => (delta, label),
            },
            _ => (delta, label),
        };
        fold(match site {
            // An offset is a sum of `i32` deltas along at most `MAX_NF_DEPTH` family
            // references: far inside `i64`.
            SiteExpr::Indexed { prefix, var, delta } if prefix == var => {
                let (offset, label) = self.index_site(var);
                (offset + i64::from(*delta), label)
            }
            // The displacement shifts the family index: with `i` at 1, `d_{i+1}` is `d_2`.
            SiteExpr::Indexed { prefix, var, delta } => {
                let (offset, label) = self.index_site(var);
                let delta = offset + i64::from(*delta);
                match label.parse::<i64>().ok().and_then(|v| v.checked_add(delta)) {
                    Some(at) => (0, SmolStr::new(format!("{prefix}_{at}"))),
                    None => (delta, SmolStr::new(format!("{prefix}_{label}"))),
                }
            }
            SiteExpr::Var(v) => self.index_site(v),
            SiteExpr::Raw(r) => (0, r.clone()),
        })
    }

    /// Whether `poly` has a summed operator term. Two of them cannot be multiplied
    /// term by term: their bound indices share names but range independently.
    fn summed(&self, poly: &SymFermi) -> bool {
        poly.terms().any(|(Tensor(params, word), _)| {
            *word != FieldWord::identity()
                && params
                    .powers()
                    .iter()
                    .any(|&(v, _)| self.params[v as usize].starts_with("Σ⟨"))
        })
    }

    /// The parameter tagging a sum over `domain` with index `binder`, read in the scope
    /// around the sum: a bare `Σ_i` ranges over an implicit domain named by its binder,
    /// so `Σ_i` and `Σ_j` share one tag, and a domain built on a bound index names it
    /// by its depth.
    fn sum_tag(&mut self, binder: &SmolStr, domain: &DomainExpr) -> u32 {
        let tag = match domain {
            DomainExpr::Named(name) if name == binder => "⟨implicit⟩".to_owned(),
            DomainExpr::Named(name) => format!("named {}", self.index_name(name)),
            DomainExpr::IncidentEdges { vertex } => {
                format!("edges at {}", self.index_name(vertex))
            }
            DomainExpr::BoundaryEdges { plaquette } => {
                format!("edges of {}", self.index_name(plaquette))
            }
            other => format!("{other:?}"),
        };
        self.param(&format!("Σ⟨{tag}⟩"))
    }

    /// Runs `f` in the scope of a definition body, which sees none of the binders in
    /// scope at its reference but numbers its own past them.
    fn in_definition<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let hidden = vec![SmolStr::default(); self.bound.len()];
        let outer = std::mem::replace(&mut self.bound, hidden);
        let outer_at = std::mem::replace(&mut self.bound_at, vec![None; outer.len()]);
        let out = f(self);
        self.bound = outer;
        self.bound_at = outer_at;
        out
    }

    /// Runs `f` with `binder` bound.
    /// The concrete site the innermost binder `name` stands for, if it stands for one.
    fn bound_number(&self, name: &SmolStr) -> Option<i64> {
        let at = self.bound.iter().rposition(|b| b == name)?;
        let (delta, label) = self.bound_at[at].as_ref()?;
        label.parse::<i64>().ok()?.checked_add(*delta)
    }

    fn binding<T>(&mut self, binder: &SmolStr, f: impl FnOnce(&mut Self) -> T) -> T {
        self.binding_at(binder, None, f)
    }

    /// Runs `f` with `binder` bound, to the site `at` if given.
    fn binding_at<T>(
        &mut self,
        binder: &SmolStr,
        at: Option<(i64, SmolStr)>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.bound.push(binder.clone());
        self.bound_at.push(at);
        let out = f(self);
        self.bound.pop();
        self.bound_at.pop();
        out
    }

    /// Writes every sum over the vertices of the one lattice out over its `n` sites.
    pub(super) fn expand_over(&mut self, n: i64) {
        self.expand = Some(n);
        self.expand_budget = MAX_EXPANDED_BODIES;
    }

    /// Whether, while sums are written out, the sum over `binder ∈ domain` is one of them:
    /// an explicit sum over the sites or vertices of the lattice `host`, written with it
    /// or without a lattice, or an implicit index when every field lives on the vertices.
    fn expands(&self, binder: &str, domain: &DomainExpr, host: &str) -> bool {
        self.expand.is_some()
            && match domain {
                DomainExpr::Vertices(lattice) | DomainExpr::Sites(lattice) => {
                    lattice.is_empty() || lattice == host
                }
                DomainExpr::Named(name) => name == binder && !self.wrap.off_vertex,
                _ => false,
            }
    }

    /// While expanding, notes a site that the written-out sums cannot stand for.
    fn note_site(&mut self, field: &str, delta: i64, label: &str) {
        let Some(n) = self.expand else {
            return;
        };
        let inside = match label.parse::<i64>() {
            Ok(value) => {
                self.wrap.period(field).is_some()
                    || value
                        .checked_add(delta)
                        .is_some_and(|at| (1..=n).contains(&at))
            }
            Err(_) => false,
        };
        self.unexpanded |= !inside;
    }

    /// A site on a ring of known period, reduced to one representative: concrete
    /// positions, and the concrete index of a family site, into `1..=period`, offsets of a symbolic index modulo the period into
    /// `(−period/2, period/2]`, so that a near neighbour keeps a small offset.
    fn wrapped(&self, field: &str, delta: i64, label: SmolStr) -> Option<(i64, SmolStr)> {
        let Some(period) = self.wrap.period(field) else {
            return Some((delta, label));
        };
        let reduce = |value: i64| -> Option<i64> {
            Some(value.checked_add(delta)?.checked_sub(1)?.rem_euclid(period) + 1)
        };
        Some(match label.parse::<i64>() {
            Ok(value) => (0, SmolStr::new(reduce(value)?.to_string())),
            // A family site `d_5` is indexed by a site of the ring, like `d_{i+4}`.
            Err(_)
                if let Some((prefix, index)) = label.rsplit_once('_')
                    && let Ok(value) = index.parse::<i64>() =>
            {
                (0, SmolStr::new(format!("{prefix}_{}", reduce(value)?)))
            }
            Err(_) => {
                let delta = delta.rem_euclid(period);
                let delta = if delta > period / 2 {
                    delta - period
                } else {
                    delta
                };
                (delta, label)
            }
        })
    }

    /// Whether the ring `field` lives on reduces `site` to another representative.
    fn folds(&self, field: &str, site: &SiteExpr) -> bool {
        let (delta, label) = self.site_key(site);
        self.wrapped(field, delta, label.clone()) != Some((delta, label))
    }

    fn mode(&mut self, field: &SmolStr, site: &SiteExpr) -> Option<u32> {
        let (delta, label) = self.site_key(site);
        self.note_site(field, delta, &label);
        let (delta, label) = self.wrapped(field, delta, label)?;
        let key = (label, field.clone());
        let id = match self.labels.iter().position(|k| *k == key) {
            Some(at) => at,
            None => {
                self.labels.push(key);
                self.labels.len() - 1
            }
        };
        let shifted = u32::try_from(delta.checked_add(1 << 10)?).ok()?;
        (shifted < (1 << 11) && id < (1 << 20)).then_some(shifted << 20 | id as u32)
    }

    /// The lattice-ordered mode of the parafermion field with declaration index `field`.
    fn para_mode(&mut self, field: usize, name: &str, site: &SiteExpr) -> Option<u32> {
        let (delta, label) = self.site_key(site);
        self.note_site(name, delta, &label);
        // A concrete site, or the concrete index of a family site, has one representative.
        let concrete_index = label
            .rsplit_once('_')
            .is_some_and(|(_, index)| index.parse::<i64>().is_ok());
        let (delta, label) = if label.parse::<i64>().is_ok() || concrete_index {
            self.wrapped(name, delta, label)?
        } else {
            (delta, label)
        };
        let concrete = label.parse::<i64>().ok();
        // On a closing lattice the order of `i + δ` against `i` is a scenario too; the
        // site keeps its label for `coincident`, which only asks which index it shares.
        let (delta, label, site_label) = match concrete {
            None if self.wrap.closes(name) => {
                let delta = self
                    .wrap
                    .period(name)
                    .map_or(delta, |l| delta.rem_euclid(l));
                if delta == 0 {
                    (0, label.clone(), label)
                } else {
                    self.approximate = true;
                    (0, SmolStr::new(format!("{label}{delta:+}")), label)
                }
            }
            _ => (delta, label.clone(), label),
        };
        // Every position is a site `1..=n`: on an open chain, a ring or a cluster alike,
        // a symbolic site never comes before site 1 — and neither does the site index it
        // is displaced from, mentioned on its own or not.
        if concrete.is_none()
            && let Some(n) = self.wrap.site_count(name)
        {
            for bound in [(label.clone(), delta, n), (label.clone(), 0, n)] {
                if !self.para_bounds.contains(&bound) {
                    self.para_bounds.push(bound);
                }
            }
        }
        if !self
            .para_sites
            .iter()
            .any(|(l, d)| *l == label && *d == delta)
        {
            let symbolic = |l: &SmolStr| l.parse::<i64>().is_err();
            let clash = match concrete {
                Some(_) => self.para_sites.iter().any(|(l, _)| symbolic(l)),
                None => self.para_sites.iter().any(|(l, _)| *l != label),
            };
            self.ambiguous |= clash;
            self.para_sites.push((label.clone(), delta));
        }
        let base = match concrete {
            Some(value) => value,
            None => match &self.offsets {
                Some(offsets) => offsets.iter().find(|(l, _)| *l == label)?.1,
                None => 0,
            },
        };
        let pos = base.checked_add(delta)?;
        if pos.unsigned_abs() >= PARA_SPAN.unsigned_abs() || field >= 1 << 8 {
            return None;
        }
        let id = ((pos + PARA_SPAN) as u32) << 8 | field as u32;
        // Before the scenarios every symbolic label sits at 0; that pass is discarded as
        // ambiguous whenever two labels meet, so only a scenario records a shared site.
        let scenario = self.offsets.is_some();
        let known = self
            .para_labels
            .entry(id)
            .or_insert_with(|| site_label.clone());
        if scenario && *known != site_label {
            *known = SmolStr::new(SHARED_SITE);
        }
        Some(id)
    }

    /// The `(label, field)` of a mode id; every parafermion field is reported as one,
    /// since parafermions of different fields at one site exchange by their field order.
    fn mode_site(&self, mode: u32, para: bool) -> Option<(&str, &str)> {
        if para {
            Some((self.para_labels.get(&mode)?.as_str(), "⟨para⟩"))
        } else {
            let (label, field) = self.labels.get((mode & 0xF_FFFF) as usize)?;
            Some((label.as_str(), field.as_str()))
        }
    }

    /// Whether multiplying `x · y` (and `y · x` for a bracket) moves an operator past one
    /// at a site it may coincide with: sites of distinct labels are distinct in the normal
    /// form, which is exact for free labels but not for a bound index, which ranges over
    /// every site, nor for a parafermion position that labels share.
    fn coincident(&self, x: &SymFermi, y: &SymFermi, bracket: bool) -> bool {
        let sites = |p: &SymFermi, left: bool| {
            let mut out: Vec<(&str, &str)> = Vec::new();
            for (Tensor(_, Tensor(f, Tensor(b, Tensor(s, q)))), _) in p.terms() {
                let fermions = if left { f.annihilators() } else { f.creators() };
                let modes = fermions.iter().map(|&m| (m, false));
                let bosons = b
                    .factors()
                    .iter()
                    .filter(|x| if left { x.ann > 0 } else { x.cre > 0 })
                    .map(|x| (x.mode, false));
                let spins = s.factors().iter().map(|x| (x.site, false));
                let paras = q.word().factors().iter().map(|&(m, _)| (m, true));
                for (mode, para) in modes.chain(bosons).chain(spins).chain(paras) {
                    // An unknown mode id may be anything: report it as shared.
                    let site = self.mode_site(mode, para).unwrap_or((SHARED_SITE, "⟨any⟩"));
                    if !out.contains(&site) {
                        out.push(site);
                    }
                }
            }
            out
        };
        let clash = |l: &[(&str, &str)], r: &[(&str, &str)]| {
            l.iter().any(|(la, fa)| {
                r.iter().any(|(lb, fb)| {
                    la != lb
                        && !self
                            .distinct
                            .iter()
                            .any(|(a, b)| (a == la && b == lb) || (a == lb && b == la))
                        && (fa == fb || *fa == "⟨any⟩" || *fb == "⟨any⟩")
                        && (la.contains("⟨Σ") || lb.contains("⟨Σ"))
                })
            })
        };
        clash(&sites(x, true), &sites(y, false))
            || (bracket && clash(&sites(y, true), &sites(x, false)))
    }

    /// Every relative order of the parafermion sites met that integer sites can realize,
    /// each as one realizing offset per symbolic label: distinct `(label, δ)` are distinct
    /// sites. `None` past [`MAX_SITE_ORDERS`] orders or [`MAX_PLACEMENTS`] steps, or if no
    /// order is realizable.
    ///
    /// A site is `x_v + c` for a node `v` (0: the origin, `x_0 = 0`, for concrete sites;
    /// `1 + k`: the offset of the `k`-th symbolic label). The labels are inserted one at a
    /// time into the sorted sequence of the sites placed so far, in every interleaving; a
    /// sequence is realizable iff its difference constraints `x_u + c_u < x_v + c_v` have
    /// no negative cycle, and a realization is read off the shortest paths.
    fn site_orders(&self) -> Option<Vec<Vec<(SmolStr, i64)>>> {
        let mut seq: Vec<(usize, i64)> = Vec::new();
        let mut labels: Vec<(SmolStr, Vec<i64>)> = Vec::new();
        for (label, delta) in &self.para_sites {
            match label.parse::<i64>() {
                Ok(value) => seq.push((0, value.checked_add(*delta)?)),
                Err(_) => match labels.iter_mut().find(|(l, _)| l == label) {
                    Some((_, deltas)) => deltas.push(*delta),
                    None => labels.push((label.clone(), vec![*delta])),
                },
            }
        }
        seq.sort_unstable_by_key(|&(_, c)| c);
        seq.dedup();
        for (_, deltas) in &mut labels {
            deltas.sort_unstable();
            deltas.dedup();
        }
        // `1 ≤ x_v + δ ≤ n` as `x_v − x_0 ≤ n − δ` and `x_0 − x_v ≤ δ − 1`.
        let mut bounds: Vec<(usize, usize, i64)> = Vec::new();
        for (label, delta, n) in &self.para_bounds {
            if let Some(k) = labels.iter().position(|(l, _)| l == label) {
                bounds.push((0, k + 1, n.checked_sub(*delta)?));
                bounds.push((k + 1, 0, delta.checked_sub(1)?));
            }
        }
        let mut search = OrderSearch {
            labels: &labels,
            bounds: &bounds,
            out: Vec::new(),
            budget: MAX_PLACEMENTS,
        };
        search.insert(&seq, 0)?;
        // No order is realizable when the chain leaves a label no free site: the claim
        // would hold vacuously, so it is undecided instead.
        (!search.out.is_empty()).then_some(search.out)
    }

    /// Whether every symbolic label has a value that keeps all its sites on the open
    /// chains bounding them: `1 − δ ≤ x ≤ n − δ` for each bound.
    fn bounds_feasible(&self) -> bool {
        let mut range: Vec<(&SmolStr, i64, i64)> = Vec::new();
        for (label, delta, n) in &self.para_bounds {
            let (Some(lo), Some(hi)) = (1i64.checked_sub(*delta), n.checked_sub(*delta)) else {
                return false;
            };
            match range.iter_mut().find(|(l, ..)| *l == label) {
                Some((_, a, b)) => {
                    *a = (*a).max(lo);
                    *b = (*b).min(hi);
                }
                None => range.push((label, lo, hi)),
            }
        }
        range.iter().all(|&(_, lo, hi)| lo <= hi)
    }

    /// One realizable order of the parafermion sites met: the symbolic labels, in the
    /// order first met, each past every concrete site and every earlier label; `None` if
    /// it leaves an open chain that bounds a label.
    fn spread_order(&self) -> Option<Vec<(SmolStr, i64)>> {
        let mut reach = 1i64;
        let mut labels: Vec<SmolStr> = Vec::new();
        for (label, delta) in &self.para_sites {
            let pos = match label.parse::<i64>() {
                Ok(value) => value.checked_add(*delta)?,
                Err(_) => {
                    if !labels.contains(label) {
                        labels.push(label.clone());
                    }
                    *delta
                }
            };
            reach = reach.max(pos.checked_abs()?.checked_add(1)?);
        }
        let gap = reach.checked_mul(2)?;
        let order: Vec<(SmolStr, i64)> = (1..=labels.len() as i64)
            .zip(labels)
            .map(|(k, label)| {
                let offset = gap.checked_mul(k)?;
                (offset.checked_add(reach)? < PARA_SPAN).then_some((label, offset))
            })
            .collect::<Option<_>>()?;
        // The spread must stay on every open chain that bounds a label.
        let on_chain = self.para_bounds.iter().all(|(label, delta, n)| {
            order
                .iter()
                .find(|(l, _)| l == label)
                .and_then(|(_, offset)| offset.checked_add(*delta))
                .is_none_or(|at| (1..=*n).contains(&at))
        });
        on_chain.then_some(order)
    }

    fn param(&mut self, name: &str) -> u32 {
        match self.params.iter().position(|p| p == name) {
            Some(at) => at as u32,
            None => {
                self.params.push(SmolStr::new(name));
                self.params.len() as u32 - 1
            }
        }
    }
}

/// The interleavings of symbolic parafermion labels into a sorted site sequence.
struct OrderSearch<'a> {
    labels: &'a [(SmolStr, Vec<i64>)],
    /// Difference constraints `(from, to, w)`, `x_to − x_from ≤ w`, every order obeys.
    bounds: &'a [(usize, usize, i64)],
    out: Vec<Vec<(SmolStr, i64)>>,
    budget: usize,
}

impl OrderSearch<'_> {
    /// Inserts the labels from `next` on into `seq` in every realizable way.
    fn insert(&mut self, seq: &[(usize, i64)], next: usize) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        let Some(dist) = realize(seq, self.bounds, self.labels.len() + 1) else {
            return Some(());
        };
        let Some((_, deltas)) = self.labels.get(next) else {
            if self.out.len() == MAX_SITE_ORDERS {
                return None;
            }
            self.out.push(
                self.labels
                    .iter()
                    .zip(&dist[1..])
                    .map(|((label, _), x)| (label.clone(), x - dist[0]))
                    .collect(),
            );
            return Some(());
        };
        // Slot positions for the label's sites, ascending with δ: non-decreasing indices
        // into `seq` (sites of one label keep their order and need no separator).
        let mut slots = vec![0usize; deltas.len()];
        loop {
            let mut grown = Vec::with_capacity(seq.len() + deltas.len());
            let mut k = 0;
            for (at, site) in seq.iter().enumerate() {
                while k < slots.len() && slots[k] == at {
                    grown.push((next + 1, deltas[k]));
                    k += 1;
                }
                grown.push(*site);
            }
            grown.extend(deltas[k..].iter().map(|&d| (next + 1, d)));
            self.insert(&grown, next + 1)?;
            // The next non-decreasing slot tuple in `0..=seq.len()`.
            let Some(at) = slots.iter().rposition(|&s| s < seq.len()) else {
                return Some(());
            };
            let bumped = slots[at] + 1;
            slots[at..].iter_mut().for_each(|s| *s = bumped);
        }
    }
}

/// A realization of the strictly increasing site sequence `seq` over `nodes` offsets
/// (`x_v` up to a common shift), or `None` if integer sites cannot be in this order.
/// Bellman–Ford on the constraints `x_u − x_v ≤ c_v − c_u − 1` of consecutive sites and
/// the fixed `bounds`.
fn realize(seq: &[(usize, i64)], bounds: &[(usize, usize, i64)], nodes: usize) -> Option<Vec<i64>> {
    let mut edges: Vec<(usize, usize, i64)> = seq
        .windows(2)
        .map(|w| {
            let ((u, cu), (v, cv)) = (w[0], w[1]);
            (v, u, cv - cu - 1)
        })
        .collect();
    edges.extend_from_slice(bounds);
    let mut dist = vec![0i64; nodes];
    for round in 0..=nodes {
        let mut changed = false;
        for &(from, to, w) in &edges {
            let via = dist[from].checked_add(w)?;
            if via < dist[to] {
                dist[to] = via;
                changed = true;
            }
        }
        if !changed {
            return Some(dist);
        }
        if round == nodes {
            return None;
        }
    }
    None
}

/// The results of `f` in every site-order scenario, and whether some scenario may not
/// be realizable on the lattice (see [`ModeTable::approximate`]).
pub(super) struct SiteVerdicts<T> {
    pub(super) values: Vec<T>,
    pub(super) approximate: bool,
}

/// Runs `f` under every relative order of the parafermion sites it meets: once when the
/// order is fixed by the sites themselves, once per scenario otherwise. `None` if `f`
/// fails in any scenario, there are too many scenarios, or no placement fits a fixed
/// order.
pub(super) fn under_every_site_order<T>(
    wrap: Wrap,
    mut f: impl FnMut(&mut ModeTable) -> Option<T>,
) -> Option<SiteVerdicts<T>> {
    let mut table = ModeTable {
        wrap: wrap.clone(),
        ..ModeTable::default()
    };
    let first = f(&mut table)?;
    if !table.ambiguous {
        // A fixed order still needs a placement: a claim no site realizes holds
        // vacuously, so it is undecided.
        return table.bounds_feasible().then(|| SiteVerdicts {
            values: vec![first],
            approximate: false,
        });
    }
    let values = table
        .site_orders()?
        .into_iter()
        .map(|offsets| {
            f(&mut ModeTable {
                offsets: Some(offsets),
                wrap: wrap.clone(),
                ..ModeTable::default()
            })
        })
        .collect::<Option<Vec<T>>>()?;
    Some(SiteVerdicts {
        values,
        approximate: table.approximate,
    })
}

/// `Θ x Θ⁻¹` for a polynomial in spins; `params` names the couplings, each mapped to
/// `±` itself by its declared 𝒯 parity (even when undeclared). `None` if a term carries a
/// fermion, boson or parafermion word, whose time reversal is not fixed by its statistics,
/// if a coupling has mixed 𝒯 parity, or if the image exceeds [`MAX_NF_TERMS`].
fn time_reversed(
    x: &SymFermi,
    params: &[SmolStr],
    t_parity: &dyn Fn(&str) -> Option<weyl_types::Parity>,
) -> Option<SymFermi> {
    let mut budget = 0usize;
    let mut out = SymFermi::zero();
    for (Tensor(params_word, Tensor(fermi, Tensor(bose, Tensor(spin, para)))), c) in x.terms() {
        if *fermi != FermiWord::identity()
            || *bose != BoseWord::identity()
            || *para != ParaWord::identity()
        {
            return None;
        }
        let mut odd = false;
        for &(v, p) in params_word.powers() {
            let name = params.get(v as usize)?;
            match t_parity(name) {
                Some(weyl_types::Parity::Odd) => odd ^= p % 2 == 1,
                Some(weyl_types::Parity::Mixed) => return None,
                Some(weyl_types::Parity::Even) | None => {}
            }
        }
        let c = if odd { -c.clone() } else { c.clone() };
        let monomial = SpinPoly::monomial(spin.clone(), c);
        budget = budget.saturating_add(monomial.time_reversed_len_bound());
        if budget > MAX_NF_TERMS {
            return None;
        }
        for (w, k) in monomial.time_reversed().terms() {
            let word = Tensor(
                params_word.clone(),
                Tensor(
                    fermi.clone(),
                    Tensor(bose.clone(), Tensor(w.clone(), para.clone())),
                ),
            );
            out.add_term(word, k);
        }
    }
    Some(out)
}

/// The highest power of any coupling in `x`.
pub(super) fn param_degree<W: Monomial>(x: &Poly<Tensor<ParamWord, W>>) -> u32 {
    x.terms()
        .flat_map(|(Tensor(params, _), _)| params.powers().iter().map(|&(_, p)| u32::from(p)))
        .max()
        .unwrap_or(0)
}

/// The most bits in the numerator or denominator of any coefficient of `x`.
pub(super) fn coeff_bits<W: Monomial>(x: &Poly<W>) -> u64 {
    let bits = |q: &weyl_num::Rational| q.numer().bits().max(q.denom().bits());
    x.terms()
        .map(|(_, c)| bits(&c.re).max(bits(&c.im)))
        .max()
        .unwrap_or(0)
}

/// The highest boson exponent, creation or annihilation, on one mode of one term: a
/// product's exponents are at most the sum of its factors', within the `u16` of a word.
fn bose_degree(x: &SymFermi) -> u32 {
    x.terms()
        .flat_map(|(Tensor(_, Tensor(_, Tensor(bose, _))), _)| {
            bose.factors().iter().map(|f| u32::from(f.cre.max(f.ann)))
        })
        .max()
        .unwrap_or(0)
}

/// How far the words of a polynomial can branch when multiplied. Per term: the most
/// fermion and boson annihilators and creators, and `Σ ⌈log₂(2S + 1)⌉` over its spin
/// factors. Per mode, over all terms: the fermion modes annihilated and created, the most
/// boson quanta annihilated and created, and the spin sites with their `⌈log₂(2S + 1)⌉`
/// (a shared spin site reduces to at most `2S + 1` words). And `⌈log₂ N⌉` if a term has
/// a ℤ_N parafermion word, whose exchange phase expands into at most `N` basis phases.
#[derive(Default)]
struct Branching {
    fermi_ann: u32,
    fermi_cre: u32,
    bose_ann: u32,
    bose_cre: u32,
    spin_bits: u32,
    ann_modes: BTreeSet<u32>,
    cre_modes: BTreeSet<u32>,
    bose_modes: BTreeMap<u32, (u16, u16)>,
    spin_sites: BTreeMap<u32, u32>,
    para_bits: u32,
}

/// `⌈log₂ n⌉`.
fn ceil_log2(n: u32) -> u32 {
    n.next_power_of_two().ilog2()
}

impl Branching {
    fn of(x: &SymFermi) -> Self {
        let mut b = Self::default();
        for (Tensor(_, Tensor(fermi, Tensor(bose, Tensor(spin, para)))), _) in x.terms() {
            b.fermi_ann = b.fermi_ann.max(count_u32(fermi.annihilators().len()));
            b.fermi_cre = b.fermi_cre.max(count_u32(fermi.creators().len()));
            b.ann_modes.extend(fermi.annihilators());
            b.cre_modes.extend(fermi.creators());
            let (mut ann, mut cre) = (0u32, 0u32);
            for f in bose.factors() {
                ann = ann.saturating_add(u32::from(f.ann));
                cre = cre.saturating_add(u32::from(f.cre));
                let at = b.bose_modes.entry(f.mode).or_default();
                *at = (at.0.max(f.ann), at.1.max(f.cre));
            }
            b.bose_ann = b.bose_ann.max(ann);
            b.bose_cre = b.bose_cre.max(cre);
            let mut bits = 0u32;
            for f in spin.factors() {
                let site = ceil_log2(u32::from(f.two_s) + 1);
                bits = bits.saturating_add(site);
                let at = b.spin_sites.entry(f.site).or_default();
                *at = (*at).max(site);
            }
            b.spin_bits = b.spin_bits.max(bits);
            if para.order() > 0 {
                b.para_bits = b.para_bits.max(ceil_log2(para.order()));
            }
        }
        b
    }

    /// `log₂` of the most words one term of `self` times one term of `rhs` can give:
    /// each annihilator of the left word contracts with a creator of its mode in the
    /// right word or not, `k` quanta of one boson mode in `k + 1` ways, a spin site
    /// shared by both words gives at most `2S + 1` words, and a parafermion phase at most
    /// `N` basis phases.
    fn product_bits(&self, rhs: &Self) -> u32 {
        let fermi = count_u32(self.ann_modes.intersection(&rhs.cre_modes).count())
            .min(self.fermi_ann)
            .min(rhs.fermi_cre);
        let bose = self
            .bose_modes
            .iter()
            .filter_map(|(m, &(ann, _))| {
                let (_, cre) = rhs.bose_modes.get(m)?;
                Some(ceil_log2(u32::from(ann.min(*cre)) + 1))
            })
            .fold(0u32, u32::saturating_add)
            .min(self.bose_ann.min(rhs.bose_cre));
        let spin = self
            .spin_sites
            .iter()
            .filter(|(site, _)| rhs.spin_sites.contains_key(site))
            .map(|(_, &bits)| bits)
            .fold(0u32, u32::saturating_add)
            .min(self.spin_bits.min(rhs.spin_bits));
        let para = self.para_bits.min(rhs.para_bits);
        fermi
            .saturating_add(bose)
            .saturating_add(spin)
            .saturating_add(para)
    }
}

fn count_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Whether `x · y` (and, for a bracket, `y · x`) stays within [`MAX_NF_TERMS`] terms,
/// counting the words each pair of terms can expand into, and within
/// [`MAX_PARAM_POWER`] powers of a coupling.
fn within_budget(x: &SymFermi, y: &SymFermi, bracket: bool) -> bool {
    if param_degree(x) + param_degree(y) > MAX_PARAM_POWER
        || bose_degree(x) + bose_degree(y) > MAX_BOSE_POWER
        || coeff_bits(x).saturating_add(coeff_bits(y)) > MAX_COEFF_BITS
    {
        return false;
    }
    let (bx, by) = (Branching::of(x), Branching::of(y));
    let mut bits = bx.product_bits(&by);
    if bracket {
        bits = bits.max(by.product_bits(&bx)).saturating_add(1);
    }
    let per_pair = 1usize.checked_shl(bits).unwrap_or(usize::MAX);
    x.n_terms()
        .checked_mul(y.n_terms())
        .and_then(|n| n.checked_mul(per_pair))
        .is_some_and(|n| n <= MAX_NF_TERMS)
}

/// `p`, the result of a sum, difference or division, unless it exceeds the normal-form
/// budget: [`MAX_NF_TERMS`] terms, or a coefficient of more than [`MAX_COEFF_BITS`] bits.
/// Operands within the budget give a result at most twice its size, so checking the
/// result bounds the work of every chain of such operations.
pub(super) fn within_nf<W: Monomial>(p: Poly<W>) -> Option<Poly<W>> {
    (p.n_terms() <= MAX_NF_TERMS && coeff_bits(&p) <= MAX_COEFF_BITS).then_some(p)
}

/// `x · y`, unless it may exceed the normal-form budget.
fn bounded_mul(x: &SymFermi, y: &SymFermi) -> Option<SymFermi> {
    within_budget(x, y, false).then(|| x.mul(y))
}

/// `[x, y]` (or `[x, y]₊`), unless it may exceed the normal-form budget.
fn bounded_bracket(x: &SymFermi, y: &SymFermi, anti: bool) -> Option<SymFermi> {
    within_budget(x, y, true).then(|| {
        if anti {
            x.anticommutator(y)
        } else {
            x.commutator(y)
        }
    })
}

/// `x^exp` by repeated [`bounded_mul`].
fn bounded_pow(x: &SymFermi, exp: u32) -> Option<SymFermi> {
    (0..exp).try_fold(scalar(CRational::one()), |acc, _| bounded_mul(&acc, x))
}

fn scalar(value: CRational) -> SymFermi {
    SymFermi::scalar(value)
}

fn field(word: FieldWord) -> SymFermi {
    SymFermi::monomial(Tensor(ParamWord::identity(), word), CRational::one())
}

fn fermi(word: FermiWord) -> SymFermi {
    field(Tensor(word, Monomial::identity()))
}

fn bose(word: BoseWord) -> SymFermi {
    field(Tensor(
        FermiWord::identity(),
        Tensor(word, Monomial::identity()),
    ))
}

fn spin(poly: &SpinPoly) -> SymFermi {
    SymFermi::from_terms(poly.terms().map(|(w, c)| {
        let word = Tensor(
            BoseWord::identity(),
            Tensor(w.clone(), ParaWord::identity()),
        );
        (
            Tensor(ParamWord::identity(), Tensor(FermiWord::identity(), word)),
            c.clone(),
        )
    }))
}

fn finite(poly: &Poly<Tensor<SpinWord, ParaWord>>) -> SymFermi {
    SymFermi::from_terms(poly.terms().map(|(w, c)| {
        (
            Tensor(
                ParamWord::identity(),
                Tensor(
                    FermiWord::identity(),
                    Tensor(BoseWord::identity(), w.clone()),
                ),
            ),
            c.clone(),
        )
    }))
}

fn para(word: ParaWord) -> SymFermi {
    let word = Tensor(BoseWord::identity(), Tensor(SpinWord::identity(), word));
    field(Tensor(FermiWord::identity(), word))
}

#[derive(Debug)]
struct SpinImage {
    sites: Vec<i64>,
    matrix: [[weyl_num::Rational; 3]; 3],
    anti: bool,
}
impl SpinImage {
    fn component(&self, index: u32, s: u16, c: SpinComponent) -> SpinPoly {
        use SpinComponent::*;
        let axis = |j: usize| {
            let mut image = SpinPoly::zero();
            for (i, a) in [X, Y, Z].into_iter().enumerate() {
                let q = &self.matrix[i][j];
                if !q.is_zero() {
                    image =
                        image.add(&SpinPoly::spin(index, s, a).scale(&CRational::real(q.clone())))
                }
            }
            image
        };
        match c {
            X => axis(0),
            Y => axis(1),
            Z => axis(2),
            Plus | Minus => {
                let y = axis(1).scale(&CRational::i());
                if (c == Plus) != self.anti {
                    axis(0).add(&y)
                } else {
                    axis(0).sub(&y)
                }
            }
        }
    }
}

mod cluster;
mod nf;

pub(super) use cluster::Cluster;
pub(super) use nf::ModeCharge;
