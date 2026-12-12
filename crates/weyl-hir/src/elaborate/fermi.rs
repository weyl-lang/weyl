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
use crate::hir::{CompIdx, DomainExpr, Expr, ExprId, ScalarExpr, SiteExpr};

/// The species of a declared mode field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Species {
    Fermion,
    Boson,
    Majorana,
    /// Spin `S`, carrying `2S`.
    Spin(u16),
    /// ℤ_N parafermions, carrying `N`.
    Parafermion(u32),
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
    labels: Vec<(SmolStr, SmolStr)>,
    pub(super) params: Vec<SmolStr>,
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

/// Whether a lattice of this description may close on itself: anything not declared
/// open, or declared periodic in some direction.
fn description_may_close(description: &str) -> bool {
    let lower = description.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).collect();
    !words.contains(&"open")
        || [
            "ring",
            "periodic",
            "cylinder",
            "torus",
            "circumference",
            "closed",
        ]
        .iter()
        .any(|w| words.contains(w))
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
    /// an explicit sum over the vertices of the lattice `host`, or an implicit index when
    /// every field lives on the vertices.
    fn expands(&self, binder: &str, domain: &DomainExpr, host: &str) -> bool {
        self.expand.is_some()
            && match domain {
                DomainExpr::Vertices(_) => true,
                // `Σ_{i ∈ vertices(Λ)}` keeps its domain as written.
                DomainExpr::Named(name) => {
                    (name == binder && !self.wrap.off_vertex) || {
                        let site_host = super::site_lattice(name.trim());
                        site_host != name.trim() && site_host == host
                    }
                }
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

/// The verdict of a universally quantified claim: `Some(true)` if `f` holds in every
/// relative order of the parafermion sites, `Some(false)` if it fails in one the lattice
/// realizes (on a closed lattice: in every order, the realizable ones included), `None`
/// if it fails only in some orders that may not be realizable.
pub(super) fn in_every_site_order(
    wrap: Wrap,
    f: impl FnMut(&mut ModeTable) -> Option<bool>,
) -> Option<bool> {
    let verdicts = under_every_site_order(wrap, f)?;
    if verdicts.values.iter().all(|&holds| holds) {
        Some(true)
    } else if !verdicts.approximate || !verdicts.values.contains(&true) {
        Some(false)
    } else {
        None
    }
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

fn para(word: ParaWord) -> SymFermi {
    let word = Tensor(BoseWord::identity(), Tensor(SpinWord::identity(), word));
    field(Tensor(FermiWord::identity(), word))
}

impl Elaborator {
    /// Whether scalar reference `id` is the imaginary unit: an `i` the elaborator typed
    /// complex, not a summation index `i`.
    fn is_imaginary_ref(&self, id: ExprId) -> bool {
        matches!(&self.module.exprs[id], Expr::ScalarRef(name) if name == "i")
            && self.module.symbols.get("i").is_none()
            && self
                .module
                .types
                .get_expr(id)
                .is_some_and(|t| t.ty == Ty::Scalar(ScalarTy::Complex))
    }

    /// A real indeterminate for the named scalar, unless it is declared complex; an
    /// undeclared `i` is the imaginary unit.
    fn param_nf(&self, name: &SmolStr, table: &mut ModeTable) -> Option<SymFermi> {
        if name == "i" && self.module.symbols.get(name).is_none() {
            return Some(scalar(CRational::i()));
        }
        if let Some(typed) = self.module.types.named_types.get(name)
            && !matches!(
                typed.ty,
                Ty::Scalar(ScalarTy::Real | ScalarTy::Int | ScalarTy::Nat)
            )
        {
            return None;
        }
        let var = ParamWord::var(table.param(name));
        Some(SymFermi::monomial(
            Tensor(var, FieldWord::identity()),
            CRational::one(),
        ))
    }

    fn scalar_nf(&self, s: &ScalarExpr, table: &mut ModeTable, depth: u32) -> Option<SymFermi> {
        match s {
            ScalarExpr::Int(n) => Some(scalar(CRational::from_i64(*n))),
            ScalarExpr::ImagUnit => Some(scalar(CRational::i())),
            // A summation index (`Σ_i i Sᶻ_i`) is the site it stands for, never the
            // imaginary unit, which the elaborator keeps as `ImagUnit`.
            ScalarExpr::Var(name) if table.bound.contains(name) => {
                Some(scalar(CRational::from_i64(table.bound_number(name)?)))
            }
            ScalarExpr::Var(name) => self.param_nf(name, table),
            ScalarExpr::Neg(inner) => Some(self.scalar_nf(inner, table, depth)?.neg()),
            ScalarExpr::Expr(id) => {
                let nf = self.fermion_nf(*id, table, depth + 1)?;
                (!nf.operator && !nf.summed).then_some(nf.poly)
            }
        }
    }

    /// The normal form of expression `id`, or `None` if it is not a polynomial in
    /// fermion modes with real symbolic couplings.
    pub(super) fn fermion_nf(
        &self,
        id: ExprId,
        table: &mut ModeTable,
        depth: u32,
    ) -> Option<FermiNf> {
        if depth > MAX_NF_DEPTH {
            table.depth_cut = true;
            return None;
        }
        let plain = |poly: SymFermi| FermiNf {
            poly,
            summed: false,
            fermionic: false,
            operator: false,
        };
        let d = depth + 1;
        Some(match &self.module.exprs[id] {
            // A Pauli operator is twice a spin-½ component.
            Expr::Gen {
                generator,
                comp: crate::hir::CompIdx::Pauli(axis),
                site,
            } if self.species_of(generator).is_none() => {
                let component = match axis {
                    weyl_canonical::PauliAxis::X => SpinComponent::X,
                    weyl_canonical::PauliAxis::Y => SpinComponent::Y,
                    weyl_canonical::PauliAxis::Z => SpinComponent::Z,
                };
                // A site the ring's period reduces is invisible to the bicharacter of
                // the reference strip, so the claim needs this normal form.
                let folded = table.folds(generator, site);
                FermiNf {
                    poly: scalar(CRational::from_i64(2)).mul(&spin(&SpinPoly::spin(
                        table.mode(generator, site)?,
                        1,
                        component,
                    ))),
                    summed: false,
                    fermionic: folded,
                    operator: true,
                }
            }
            Expr::Gen {
                generator,
                comp,
                site,
            } => {
                let species = self.species_of(generator)?;
                let mode = match species {
                    Species::Parafermion(_) => {
                        // Ties at one site follow the declaration order among the
                        // parafermion fields; the other species take no slot.
                        let field = self
                            .mode_fields
                            .iter()
                            .filter(|(_, s)| matches!(s, Species::Parafermion(_)))
                            .position(|(f, _)| f == generator)?;
                        table.para_mode(field, generator, site)?
                    }
                    _ => table.mode(generator, site)?,
                };
                let poly = match species {
                    Species::Fermion => fermi(FermiWord::annihilate(mode)),
                    // γ = c + c†: Hermitian, γ² = 1, distinct modes anticommute.
                    Species::Majorana => {
                        fermi(FermiWord::annihilate(mode)).add(&fermi(FermiWord::create(mode)))
                    }
                    Species::Boson => bose(BoseWord::power(mode, 0, 1)),
                    Species::Parafermion(n) => para(ParaWord::generator(n, mode)),
                    Species::Spin(two_s) => {
                        let crate::hir::CompIdx::Named(c) = comp else {
                            return None;
                        };
                        spin(&SpinPoly::spin(mode, two_s, SpinComponent::parse(c)?))
                    }
                };
                FermiNf {
                    poly,
                    summed: false,
                    fermionic: true,
                    operator: true,
                }
            }
            Expr::Number(n) => plain(scalar(CRational::from_i64(*n))),
            // A summation index used as a weight (`Σ_j j Sᶻ_j`) is the site it stands for
            // while the sum is written out; a symbolic site has no polynomial weight.
            // The elaborator types the imaginary unit complex and a bound `i` real.
            Expr::ScalarRef(name) if self.is_imaginary_ref(id) => plain(scalar(CRational::i())),
            Expr::ScalarRef(name) if table.bound.contains(name) => {
                plain(scalar(CRational::from_i64(table.bound_number(name)?)))
            }
            Expr::ScalarRef(name) => plain(self.param_nf(name, table)?),
            Expr::Adjoint(inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                FermiNf {
                    poly: x.poly.adjoint(),
                    ..x
                }
            }
            Expr::Neg(inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                FermiNf {
                    poly: x.poly.neg(),
                    ..x
                }
            }
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let (x, y) = (
                    self.fermion_nf(*a, table, d)?,
                    self.fermion_nf(*b, table, d)?,
                );
                let poly = within_nf(if matches!(self.module.exprs[id], Expr::Add(..)) {
                    x.poly.add(&y.poly)
                } else {
                    x.poly.sub(&y.poly)
                })?;
                FermiNf {
                    poly,
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
                }
            }
            Expr::Mul(a, b) => {
                let (x, y) = (
                    self.fermion_nf(*a, table, d)?,
                    self.fermion_nf(*b, table, d)?,
                );
                // A scalar may multiply a sum; two operators may not if either is one.
                if (x.summed && y.operator)
                    || (y.summed && x.operator)
                    || (x.summed && y.summed)
                    || table.coincident(&x.poly, &y.poly, false)
                {
                    return None;
                }
                FermiNf {
                    poly: bounded_mul(&x.poly, &y.poly)?,
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
                }
            }
            Expr::Div(a, b) => {
                // Division by a nonzero number only.
                let denom = self.fermion_nf(*b, table, d)?.poly;
                let inv = (denom == SymFermi::scalar(denom.constant()))
                    .then(|| denom.constant().inv())
                    .flatten()?;
                let x = self.fermion_nf(*a, table, d)?;
                FermiNf {
                    poly: within_nf(x.poly.scale(&inv))?,
                    ..x
                }
            }
            Expr::Scale(s, inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                let c = self.scalar_nf(s, table, d)?;
                FermiNf {
                    poly: bounded_mul(&c, &x.poly)?,
                    ..x
                }
            }
            Expr::Comm { lhs, rhs, anti } => {
                let (x, y) = (
                    self.fermion_nf(*lhs, table, d)?,
                    self.fermion_nf(*rhs, table, d)?,
                );
                if x.summed || y.summed || table.coincident(&x.poly, &y.poly, true) {
                    return None;
                }
                FermiNf {
                    poly: bounded_bracket(&x.poly, &y.poly, *anti)?,
                    summed: false,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
                }
            }
            Expr::Pow { base, exp } => {
                let x = self.fermion_nf(*base, table, d)?;
                // A parafermion monomial's power stays one term, so it reaches every
                // reduced exponent; any other power may grow, and is cut off sooner.
                let mut terms = x.poly.terms();
                let para_monomial = matches!(
                    (terms.next(), terms.next()),
                    (Some((Tensor(_, Tensor(f, Tensor(b, Tensor(s, _)))), _)), None)
                        if *f == FermiWord::identity()
                            && *b == BoseWord::identity()
                            && *s == SpinWord::identity()
                );
                let limit = if para_monomial {
                    weyl_canonical::MAX_PARAFERMION_ORDER as i32
                } else {
                    16
                };
                if x.summed
                    || !(0..=limit).contains(exp)
                    || (*exp > 1 && table.coincident(&x.poly, &x.poly, false))
                {
                    return None;
                }
                FermiNf {
                    poly: bounded_pow(&x.poly, *exp as u32)?,
                    ..x
                }
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } if table.expands(binder, domain, self.geom.name.as_str()) => {
                let n = table.expand?;
                let mut out = plain(SymFermi::zero());
                for at in 1..=n {
                    table.expand_budget = table.expand_budget.checked_sub(1)?;
                    let x = table.binding_at(
                        binder,
                        Some((0, SmolStr::new(at.to_string()))),
                        |table| self.fermion_nf(*body, table, d),
                    )?;
                    if x.summed {
                        return None;
                    }
                    out.poly += x.poly;
                    out.poly = within_nf(std::mem::take(&mut out.poly))?;
                    out.fermionic |= x.fermionic;
                    out.operator |= x.operator;
                }
                out
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                let x = table.binding(binder, |table| self.fermion_nf(*body, table, d))?;
                if x.summed {
                    return None;
                }
                let tag = ParamWord::var(table.sum_tag(binder, domain));
                let tag = SymFermi::monomial(Tensor(tag, FieldWord::identity()), CRational::one());
                FermiNf {
                    poly: bounded_mul(&tag, &x.poly)?,
                    summed: true,
                    fermionic: x.fermionic,
                    operator: x.operator,
                }
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                let body = *self.define_exprs.get(name)?;
                if body == id {
                    return None;
                }
                let key = (body, table.bound.len(), None);
                if let Some(nf) = table.defined.get(&key) {
                    return nf.clone();
                }
                let (nf, cut) = table.tracking_cut(|table| {
                    table.in_definition(|table| self.fermion_nf(body, table, d))
                });
                if !cut {
                    table.defined.insert(key, nf.clone());
                }
                nf?
            }
            // A family member `A_1`, `A_{i+1}`: the body with its index bound to the site
            // read where the member is referenced.
            Expr::Ref { name, indices, .. } if indices.len() == 1 => {
                let body = *self.define_exprs.get(name)?;
                let symbol = self.module.symbols.get(name)?;
                let crate::hir::Item::Define(def) = &self.module.items[symbol.item] else {
                    return None;
                };
                let param = def.index_param.clone().filter(|_| !def.is_function)?;
                if body == id {
                    return None;
                }
                let at = table.site_key(&indices[0]);
                let key = (body, table.bound.len(), Some(at.clone()));
                if let Some(nf) = table.defined.get(&key) {
                    return nf.clone();
                }
                let (nf, cut) = table.tracking_cut(|table| {
                    table.in_definition(|table| {
                        table.binding_at(&param, Some(at), |table| self.fermion_nf(body, table, d))
                    })
                });
                if !cut {
                    table.defined.insert(key, nf.clone());
                }
                nf?
            }
            _ => return None,
        })
    }

    /// The exact bracket `[a, b]` (or `[a, b]₊`) of two mode expressions, neither a sum;
    /// with `pauli`, also of two Pauli expressions, held as spin-½ components.
    fn mode_bracket(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
        pauli: bool,
        table: &mut ModeTable,
    ) -> Option<SymFermi> {
        let x = self.fermion_nf(a, table, 0)?;
        let y = self.fermion_nf(b, table, 0)?;
        if x.summed
            || y.summed
            || table.unexpanded
            || !(pauli || x.fermionic || y.fermionic)
            || table.coincident(&x.poly, &y.poly, true)
        {
            return None;
        }
        bounded_bracket(&x.poly, &y.poly, anti)
    }

    /// The exact verdict on `[a, b] = 0` (or `[a, b]₊ = 0`) for mode expressions:
    /// `Some(true)` if the bracket vanishes identically in every relative order of the
    /// parafermion sites, `Some(false)` if it does not in some order.
    pub(super) fn fermion_bracket_vanishes(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
    ) -> Option<bool> {
        self.bracket_verdict(a, b, anti, false, SymFermi::is_zero)
    }

    /// `test` on the bracket of `a` and `b` in every site order: with sums kept
    /// symbolic, else written out site by site on one lattice of known length.
    fn bracket_verdict(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
        pauli: bool,
        test: impl Fn(&SymFermi) -> bool,
    ) -> Option<bool> {
        let wrap = self.sites_wrap();
        let verdict = |expand: Option<i64>| {
            in_every_site_order(wrap.clone(), |table| {
                if let Some(n) = expand {
                    table.expand_over(n);
                }
                Some(test(&self.mode_bracket(a, b, anti, pauli, table)?))
            })
        };
        verdict(None).or_else(|| verdict(Some(wrap.sites()?)))
    }

    /// What the exact normal form of expression `id` shows in every relative order of the
    /// parafermion sites, when it is built from modes (and, unless `summed`, is no sum).
    /// `None` means the normal form cannot decide it, and the conservative type stands.
    /// `binders` are the sum binders enclosing `id`, outermost first: bound indices,
    /// which may coincide with any site.
    pub(super) fn mode_class(
        &self,
        id: ExprId,
        summed: bool,
        binders: &[SmolStr],
    ) -> Option<NfClass> {
        // Without a mode there is nothing to classify: skip expanding Pauli words, unless
        // they sit on a ring of known period, which may fold two sites into one.
        let wrap = self.sites_wrap();
        let wanted = |g: &str, comp: Option<&CompIdx>| {
            self.species_of(g).is_some()
                || (matches!(comp, Some(CompIdx::Pauli(_))) && wrap.period(g).is_some())
        };
        if !self.mentions(id, &wanted, &mut HashMap::new(), 0) {
            return None;
        }
        let classes = |expand: Option<i64>| {
            under_every_site_order(wrap.clone(), |table| {
                table.bound = binders.to_vec();
                table.bound_at = vec![None; binders.len()];
                if let Some(sites) = expand {
                    table.expand_over(sites);
                }
                let nf = self.fermion_nf(id, table, 0)?;
                (nf.fermionic && !table.unexpanded && (summed || !nf.summed)).then(|| NfClass {
                    zero: nf.poly.is_zero(),
                    herm: weyl_types::herm_of(&nf.poly),
                    grade: nf.poly.grade(),
                })
            })
            .map(|verdicts| verdicts.values)
        };
        let mut all = classes(None);
        // A definition whose symbolic sums hide a cancellation (`Σ_j χ_1 − 4 χ_1` on four
        // sites) is written out site by site on one lattice of known length.
        if summed
            && binders.is_empty()
            && all.as_ref().is_none_or(|all| {
                all.iter()
                    .any(|c| c.herm == weyl_types::Herm::Gen || c.grade.is_none())
            })
            && let Some(expanded) = wrap.sites().and_then(|sites| classes(Some(sites)))
        {
            all = Some(expanded);
        }
        let all = all?;
        let first = *all.first()?;
        Some(NfClass {
            zero: all.iter().all(|c| c.zero),
            herm: if all.iter().all(|c| c.herm == first.herm) {
                first.herm
            } else {
                weyl_types::Herm::Gen
            },
            grade: first
                .grade
                .filter(|g| all.iter().all(|c| c.grade == Some(*g))),
        })
    }

    /// The ℤ_N charge (N > 2) of expression `id` over every relative order of the
    /// parafermion sites. Pauli factors enter as exact spin-½ words, so a neutral factor
    /// cannot hide a charged term; a ℤ₂ charge is fermion parity, which the operator type
    /// carries.
    pub(super) fn mode_charge(&self, id: ExprId) -> ModeCharge {
        let Some(n) = self.mode_fields.iter().find_map(|(_, s)| match s {
            Species::Parafermion(n) if *n > 2 => Some(*n),
            _ => None,
        }) else {
            return ModeCharge::Neutral;
        };
        let wrap = self.sites_wrap();
        match self.mode_charge_with(id, n, &wrap, None) {
            ModeCharge::Neutral => ModeCharge::Neutral,
            // Sums kept symbolic do not cancel against their written-out terms
            // (`Σ_j χ_1 − 4 χ_1` on four sites): on one lattice of known length the sums
            // are written out site by site, which decides what the tags hide.
            symbolic => match wrap.sites() {
                Some(sites) => match self.mode_charge_with(id, n, &wrap, Some(sites)) {
                    ModeCharge::Undecided(_) => symbolic,
                    expanded => expanded,
                },
                None => symbolic,
            },
        }
    }

    /// [`Self::mode_charge`] of a ℤ_`n` program, with sums written out over `expand`
    /// sites when given.
    fn mode_charge_with(&self, id: ExprId, n: u32, wrap: &Wrap, expand: Option<i64>) -> ModeCharge {
        let mut mentions = HashMap::new();
        let mut verdict = |table: &mut ModeTable| {
            if let Some(sites) = expand {
                table.expand_over(sites);
            }
            let part = self.mode_part(id, table, &mut HashMap::new(), &mut mentions, 0);
            if table.unexpanded {
                return ModeCharge::Undecided(n);
            }
            match part {
                // A charged term outside every sum is a charge. Charged sums alone are
                // not: on a periodic domain `Σ_i χ_{i+1} − Σ_i χ_i` vanishes, though the
                // shifted index keeps the two terms apart in the normal form.
                ModePart::Exact { poly, .. } => {
                    let mut charged = poly
                        .terms()
                        .filter(|(Tensor(_, Tensor(_, Tensor(_, Tensor(_, para)))), _)| {
                            para.charge() != 0
                        })
                        .map(|(Tensor(params, _), _)| {
                            params
                                .powers()
                                .iter()
                                .any(|&(v, _)| table.params[v as usize].starts_with("Σ⟨"))
                        })
                        .peekable();
                    if charged.peek().is_none() {
                        ModeCharge::Neutral
                    } else if charged.any(|summed| !summed) {
                        ModeCharge::Charged(n)
                    } else {
                        ModeCharge::Undecided(n)
                    }
                }
                ModePart::Unknown => ModeCharge::Undecided(n),
            }
        };
        let mut first = ModeTable {
            wrap: wrap.clone(),
            ..ModeTable::default()
        };
        let at_first = verdict(&mut first);
        if !first.ambiguous {
            // One relative order, but a charge of a term no placement realizes is not shown.
            return match at_first {
                ModeCharge::Charged(n) if !first.bounds_feasible() => ModeCharge::Undecided(n),
                other => other,
            };
        }
        // A charge seen only in orders the lattice may not realize is not shown.
        let realized = |charge: ModeCharge| match charge {
            ModeCharge::Charged(n) if first.approximate => ModeCharge::Undecided(n),
            other => other,
        };
        let scenario = |offsets| ModeTable {
            offsets: Some(offsets),
            wrap: wrap.clone(),
            ..ModeTable::default()
        };
        match first.site_orders() {
            Some(orders) => orders
                .into_iter()
                .map(|offsets| realized(verdict(&mut scenario(offsets))))
                .fold(ModeCharge::Neutral, ModeCharge::join),
            // Too many orders to enumerate: a charge seen in one of them is a charge.
            None => match first
                .spread_order()
                .map(|offsets| realized(verdict(&mut scenario(offsets))))
            {
                Some(ModeCharge::Charged(n)) => ModeCharge::Charged(n),
                _ => ModeCharge::Undecided(n),
            },
        }
    }

    /// The mode polynomial of `id`, memoized by expression so that shared definitions are
    /// normalized once.
    fn mode_part(
        &self,
        id: ExprId,
        table: &mut ModeTable,
        memo: &mut HashMap<(ExprId, usize), ModePart>,
        mentions: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> ModePart {
        let key = (id, table.bound.len());
        if let Some(part) = memo.get(&key) {
            return part.clone();
        }
        if depth > MAX_NF_DEPTH {
            table.depth_cut = true;
            return ModePart::Unknown;
        }
        let d = depth + 1;
        let (part, cut) = table.tracking_cut(|table| match &self.module.exprs[id] {
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let x = self.mode_part(*a, table, memo, mentions, d);
                let y = self.mode_part(*b, table, memo, mentions, d);
                let sub = matches!(self.module.exprs[id], Expr::Sub(..));
                match (x, y) {
                    (
                        ModePart::Exact { poly: x, rest: rx },
                        ModePart::Exact { poly: y, rest: ry },
                    ) => within_nf(if sub { x.sub(&y) } else { x.add(&y) }).map_or(
                        ModePart::Unknown,
                        |poly| ModePart::Exact {
                            poly: Rc::new(poly),
                            rest: rx || ry,
                        },
                    ),
                    _ => ModePart::Unknown,
                }
            }
            Expr::Mul(a, b) => {
                let x = self.mode_part(*a, table, memo, mentions, d);
                let y = self.mode_part(*b, table, memo, mentions, d);
                match (x, y) {
                    // An opaque neutral remainder times a charged polynomial may vanish
                    // or not, so the charge of the product is out of reach.
                    (
                        ModePart::Exact { poly: x, rest: rx },
                        ModePart::Exact { poly: y, rest: ry },
                    ) if !(rx && para_charged(&y).is_some())
                        && !(ry && para_charged(&x).is_some())
                        && !(table.summed(&x) && table.summed(&y))
                        && !table.coincident(&x, &y, false) =>
                    {
                        bounded_mul(&x, &y).map_or(ModePart::Unknown, |poly| ModePart::Exact {
                            poly: Rc::new(poly),
                            rest: rx || ry,
                        })
                    }
                    _ => ModePart::Unknown,
                }
            }
            Expr::Neg(inner) => self
                .mode_part(*inner, table, memo, mentions, d)
                .map(|x| x.neg()),
            // Division by a nonzero number scales every term.
            Expr::Div(a, b) => {
                let inv = self
                    .fermion_nf(*b, table, d)
                    .filter(|x| x.poly == SymFermi::scalar(x.poly.constant()))
                    .and_then(|x| x.poly.constant().inv());
                match inv {
                    Some(inv) => self
                        .mode_part(*a, table, memo, mentions, d)
                        .and_then(|x| within_nf(x.scale(&inv))),
                    None => self.opaque_part(id, mentions),
                }
            }
            Expr::Adjoint(inner) => self
                .mode_part(*inner, table, memo, mentions, d)
                .map(|x| x.adjoint()),
            Expr::Scale(c, inner) => {
                let part = self.mode_part(*inner, table, memo, mentions, d);
                let c = self
                    .scalar_nf(c, table, d)
                    .or_else(|| complex_scalar_nf(c, table));
                match (c, part) {
                    (Some(c), part) => part.and_then(|x| bounded_mul(&c, x)),
                    (None, ModePart::Exact { poly, .. }) if para_charged(&poly).is_none() => {
                        ModePart::neutral()
                    }
                    (None, _) => ModePart::Unknown,
                }
            }
            // While sums are written out, the normal form expands this one.
            Expr::Sum { binder, domain, .. }
                if table.expands(binder, domain, self.geom.name.as_str()) =>
            {
                self.leaf_part(id, table, d).unwrap_or(ModePart::Unknown)
            }
            // A sum is tagged by its domain, as in the normal form: `Σ_i A − A` stays
            // charged when `A` is.
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                let part = table.binding(binder, |table| {
                    self.mode_part(*body, table, memo, mentions, d)
                });
                let tag = ParamWord::var(table.sum_tag(binder, domain));
                let tag = SymFermi::monomial(Tensor(tag, FieldWord::identity()), CRational::one());
                part.and_then(|x| bounded_mul(&tag, x))
            }
            Expr::Pow { base, exp } => match self.leaf_part(id, table, d) {
                Some(part) => part,
                None => match self.mode_part(*base, table, memo, mentions, d) {
                    part if *exp == 1 => part,
                    ModePart::Exact { poly, rest }
                        if (0..=16).contains(exp)
                            && !(rest && para_charged(&poly).is_some())
                            && !(*exp > 1
                                && (table.summed(&poly)
                                    || table.coincident(&poly, &poly, false))) =>
                    {
                        bounded_pow(&poly, *exp as u32).map_or(ModePart::Unknown, |x| {
                            ModePart::Exact {
                                poly: Rc::new(x),
                                rest: rest && *exp > 0,
                            }
                        })
                    }
                    _ => ModePart::Unknown,
                },
            },
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                match self.define_exprs.get(name) {
                    Some(&body) if body != id => {
                        table.in_definition(|table| self.mode_part(body, table, memo, mentions, d))
                    }
                    _ => self.opaque_part(id, mentions),
                }
            }
            _ => self
                .leaf_part(id, table, d)
                .unwrap_or_else(|| self.opaque_part(id, mentions)),
        });
        // Whatever cut the polynomial off, a part free of parafermions is neutral.
        let part = match part {
            ModePart::Unknown if !self.mentions_parafermion(id, mentions, 0) => ModePart::neutral(),
            part => part,
        };
        if !cut {
            memo.insert(key, part.clone());
        }
        part
    }

    fn leaf_part(&self, id: ExprId, table: &mut ModeTable, depth: u32) -> Option<ModePart> {
        self.fermion_nf(id, table, depth)
            .map(|nf| ModePart::exact(nf.poly))
    }

    /// An expression outside the normal form: neutral unless a parafermion occurs in it.
    fn opaque_part(&self, id: ExprId, mentions: &mut HashMap<ExprId, bool>) -> ModePart {
        if self.mentions_parafermion(id, mentions, 0) {
            ModePart::Unknown
        } else {
            ModePart::neutral()
        }
    }

    /// Whether a parafermion generator occurs in `id`, through definitions included.
    fn mentions_parafermion(
        &self,
        id: ExprId,
        memo: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> bool {
        let wanted = |g: &str, _: Option<&CompIdx>| {
            matches!(self.species_of(g), Some(Species::Parafermion(_)))
        };
        self.mentions(id, &wanted, memo, depth)
    }

    /// Whether `id` mentions a Cartesian component (`Sˣ_i`, `σᶻ_i`) of a field declared
    /// as a polar or axial vector: one component of a vector, whose rotation the strict
    /// indices of a term (parity characters, no axis) cannot follow.
    pub(super) fn mentions_vector_component(&self, id: ExprId) -> bool {
        let vector = |g: &str, _: Option<&CompIdx>| {
            self.module.types.named_strict.get(g).is_some_and(|s| {
                matches!(
                    s.vector_kind,
                    weyl_types::VectorKind::Axial | weyl_types::VectorKind::Polar
                )
            })
        };
        self.mentions(id, &vector, &mut HashMap::new(), 0)
    }

    /// Whether every element of `group` fixes each Cartesian component of a vector field
    /// that `id` mentions: then every such generator, and so the term, maps to itself.
    /// Spins and Pauli operators rotate with the spin fiber, other vectors with space;
    /// a ladder component needs both in-plane axes, and a whole vector field all three.
    /// When time reversal is known to fix the operator, an antilinear element is judged
    /// by its unitary part.
    pub(super) fn vector_components_fixed(
        &self,
        id: ExprId,
        group: &weyl_types::SpinGroup,
        time_reversal_fixed: bool,
    ) -> bool {
        use weyl_types::Slot;
        let fixed = std::cell::Cell::new(true);
        let check = |g: &str, comp: Option<&CompIdx>| {
            let Some(kind) = self.module.types.named_strict.get(g).map(|s| s.vector_kind) else {
                return false;
            };
            let slot = match (self.species_of(g), comp, kind) {
                (Some(Species::Spin(_)), ..) | (_, Some(CompIdx::Pauli(_)), _) => Slot::Spin,
                (_, _, weyl_types::VectorKind::Polar) => Slot::Polar,
                (_, _, weyl_types::VectorKind::Axial) => Slot::Axial,
                (_, _, weyl_types::VectorKind::PseudoScalar) => {
                    if !group.fixes_pseudoscalar(time_reversal_fixed) {
                        fixed.set(false);
                    }
                    return false;
                }
                // A scalar is fixed by every unitary element; an antilinear one fixes it
                // only when time reversal fixes the whole operator.
                (_, _, weyl_types::VectorKind::Scalar) => {
                    if group.has_antilinear() && !time_reversal_fixed {
                        fixed.set(false);
                    }
                    return false;
                }
            };
            let axes: &[u8] = match comp {
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::X)) => &[0],
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::Y)) => &[1],
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::Z)) => &[2],
                Some(CompIdx::Named(c)) => match SpinComponent::parse(c) {
                    Some(SpinComponent::X) => &[0],
                    Some(SpinComponent::Y) => &[1],
                    Some(SpinComponent::Z) => &[2],
                    Some(SpinComponent::Plus | SpinComponent::Minus) => &[0, 1],
                    None => &[0, 1, 2],
                },
                None => &[0, 1, 2],
            };
            if !axes
                .iter()
                .all(|&a| group.fixes_axis(slot, a, time_reversal_fixed))
            {
                fixed.set(false);
            }
            // Never a "mention": the walk visits every generator.
            false
        };
        // A walk cut short at the depth limit reads as a mention: undecided.
        !self.mentions(id, &check, &mut HashMap::new(), 0) && fixed.get()
    }

    /// Whether `id` mentions a spin ladder component `S⁺_i` or `S⁻_i`. Time reversal maps
    /// it to `−S∓_i`, another operator, so the strict indices of a term carry no
    /// 𝒯 parity for it.
    pub(super) fn mentions_spin_ladder(&self, id: ExprId) -> bool {
        let ladder = |g: &str, comp: Option<&CompIdx>| {
            matches!(self.species_of(g), Some(Species::Spin(_)))
                && matches!(comp, Some(CompIdx::Named(c))
                    if matches!(SpinComponent::parse(c), Some(SpinComponent::Plus | SpinComponent::Minus)))
        };
        self.mentions(id, &ladder, &mut HashMap::new(), 0)
    }

    /// Whether `id` is invariant under the antiunitary time reversal `Θ Sᵃ Θ⁻¹ = −Sᵃ`, by
    /// comparing its exact normal form with its image in every relative order of the
    /// parafermion sites. Decided only for polynomials in spins (Pauli operators
    /// included) with real couplings; a sum whose image differs is undecided, since a
    /// shift of the bound index may still match it.
    pub(super) fn time_reversal_invariant(&self, id: ExprId) -> Option<bool> {
        let verdicts = under_every_site_order(self.sites_wrap(), |table| {
            let nf = self.fermion_nf(id, table, 0)?;
            let t_parity = |name: &str| {
                self.module
                    .types
                    .named_strict
                    .get(name)
                    .and_then(|s| s.t_parity)
            };
            let image = time_reversed(&nf.poly, &table.params, &t_parity)?;
            Some((image == nf.poly, nf.summed))
        })?;
        let (verdicts, approximate) = (verdicts.values, verdicts.approximate);
        if verdicts.iter().all(|&(holds, _)| holds) {
            Some(true)
        } else if !approximate && verdicts.iter().any(|&(holds, summed)| !holds && !summed) {
            Some(false)
        } else {
            None
        }
    }

    /// Whether a generator that `wanted` accepts occurs in `id`, through definitions
    /// included.
    fn mentions(
        &self,
        id: ExprId,
        wanted: &dyn Fn(&str, Option<&CompIdx>) -> bool,
        memo: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> bool {
        if let Some(&seen) = memo.get(&id) {
            return seen;
        }
        if depth > MAX_NF_DEPTH {
            return true;
        }
        // A cycle through definitions reads as a mention until it is resolved.
        memo.insert(id, true);
        let d = depth + 1;
        let mut any = |ids: &[ExprId]| ids.iter().any(|&e| self.mentions(e, wanted, memo, d));
        let seen = match &self.module.exprs[id] {
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => any(&[*body]),
            Expr::Mul(a, b) | Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Div(a, b) => any(&[*a, *b]),
            Expr::Comm { lhs, rhs, .. } => any(&[*lhs, *rhs]),
            Expr::Neg(x) | Expr::Scale(_, x) | Expr::Adjoint(x) | Expr::Pow { base: x, .. } => {
                any(&[*x])
            }
            Expr::Act { on, .. } => any(&[*on]),
            Expr::Call { args, .. } => any(args),
            Expr::Braket { op, .. } => op.is_some_and(|op| any(&[op])),
            Expr::Gen {
                generator, comp, ..
            } => wanted(generator, Some(comp)),
            Expr::Ref { name, .. } => match self.define_exprs.get(name) {
                Some(&body) => any(&[body]),
                None => wanted(name, None),
            },
            Expr::Number(_)
            | Expr::ScalarRef(_)
            | Expr::State(_)
            | Expr::Morphism(_)
            | Expr::Phrase(_) => false,
        };
        memo.insert(id, seen);
        seen
    }

    /// The exact verdict on `[a, b] = n` (or `[a, b]₊ = n`) for a number `n`, in every
    /// relative order of the parafermion sites. A nonzero `n` is out of reach of the
    /// Pauli bicharacter, so Pauli operands are normal-ordered as well.
    pub(super) fn mode_bracket_equals(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
        n: i64,
    ) -> Option<bool> {
        let value = SymFermi::scalar(CRational::from_i64(n));
        self.bracket_verdict(a, b, anti, n != 0, |bracket| *bracket == value)
    }
}

/// The mode content of an expression: an exact mode polynomial plus, if `rest`, an
/// opaque ℤ_N-neutral remainder outside the normal form's reach; or out of reach
/// altogether.
#[derive(Debug, Clone)]
enum ModePart {
    Exact { poly: Rc<SymFermi>, rest: bool },
    Unknown,
}

impl ModePart {
    fn exact(poly: SymFermi) -> Self {
        Self::Exact {
            poly: Rc::new(poly),
            rest: false,
        }
    }

    /// An opaque neutral operator.
    fn neutral() -> Self {
        Self::Exact {
            poly: Rc::new(SymFermi::zero()),
            rest: true,
        }
    }

    /// `f` of the exact polynomial; out of reach where `f` gives up.
    fn and_then(self, f: impl FnOnce(&SymFermi) -> Option<SymFermi>) -> Self {
        match self {
            Self::Exact { poly, rest } => f(&poly).map_or(Self::Unknown, |poly| Self::Exact {
                poly: Rc::new(poly),
                rest,
            }),
            Self::Unknown => Self::Unknown,
        }
    }

    fn map(self, f: impl FnOnce(&SymFermi) -> SymFermi) -> Self {
        match self {
            Self::Exact { poly, rest } => Self::Exact {
                poly: Rc::new(f(&poly)),
                rest,
            },
            Self::Unknown => Self::Unknown,
        }
    }
}

/// The ℤ_N charge an operator shows over every relative order of the parafermion sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModeCharge {
    /// A term of nonzero ℤ_N charge in some order.
    Charged(u32),
    /// Neutral in every order.
    Neutral,
    /// No charged term found, but neutrality is out of the normal form's reach.
    Undecided(u32),
}

impl ModeCharge {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Charged(n), _) | (_, Self::Charged(n)) => Self::Charged(n),
            (Self::Undecided(n), _) | (_, Self::Undecided(n)) => Self::Undecided(n),
            _ => Self::Neutral,
        }
    }
}

/// What a mode normal form shows in every relative order of the parafermion sites:
/// zero in all of them, the Hermiticity class they share (else general), and their grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NfClass {
    pub zero: bool,
    pub herm: weyl_types::Herm,
    pub grade: Option<weyl_canonical::Grade>,
}

/// A coupling declared complex as `Re c + i Im c`, two real indeterminates: enough to
/// track charges, under which `c` and `c̄` stay distinct.
fn complex_scalar_nf(s: &ScalarExpr, table: &mut ModeTable) -> Option<SymFermi> {
    match s {
        // A summation index is no coupling: `Σ_z z χ` and `Σ_k z χ` differ.
        ScalarExpr::Var(name) if table.bound.iter().any(|b| b == name) => None,
        ScalarExpr::Var(name) => {
            let mut part = |tag: &str| {
                let var = ParamWord::var(table.param(&format!("{tag} {name}")));
                SymFermi::monomial(Tensor(var, FieldWord::identity()), CRational::one())
            };
            let re = part("Re");
            Some(re.add(&scalar(CRational::i()).mul(&part("Im"))))
        }
        ScalarExpr::Neg(inner) => Some(complex_scalar_nf(inner, table)?.neg()),
        _ => None,
    }
}

/// The `N` of a term of `poly` with nonzero ℤ_N charge (a parafermion analogue of odd
/// fermion parity), if there is one.
fn para_charged(poly: &SymFermi) -> Option<u32> {
    poly.terms()
        .find_map(|(Tensor(_, Tensor(_, Tensor(_, Tensor(_, para)))), _)| {
            (para.charge() != 0).then(|| para.order())
        })
}

// ---------------------------------------------------------------------------------------
// Concrete clusters: the fermion model handed to a Schrieffer–Wolff expansion
// ---------------------------------------------------------------------------------------

/// The geometry of a finite cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClusterKind {
    Chain,
    Square,
    Triangular,
    /// Two sites per unit cell: `A` and `B`.
    Honeycomb,
}

/// A finite cluster on which sums, bond sums and (on a chain) site shifts are evaluated:
/// a chain or ring, or an `Lx × Ly` patch of the square, triangular or honeycomb lattice,
/// open or periodic in each direction. Sites are numbered `1..=n_sites` row by row
/// (`1 + x + Lx·y`; on the honeycomb lattice `1 + 2(x + Lx·y) + s`, `s = 0` for `A`).
struct Cluster {
    host: SmolStr,
    kind: ClusterKind,
    dims: (i64, i64),
    periodic: (bool, bool),
    n_sites: i64,
    /// Fermion fields, in declaration order: mode `site0·|species| + s`.
    species: Vec<SmolStr>,
    /// Boson fields, in declaration order: boson mode `site0·|bosons| + b`.
    bosons: Vec<SmolStr>,
    /// Nearest-neighbour bonds `(i, j)`, `i < j`, 1-based, each once.
    bonds: Vec<(i64, i64)>,
}

/// `Lx × Ly` (or `Lx x Ly`) in a description, if written.
fn grid_dims(lower: &str) -> Option<(i64, i64)> {
    let chars: Vec<char> = lower.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let a: String = chars[start..i].iter().collect();
            let mut j = i;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '×' || chars[j] == 'x' || chars[j] == '*') {
                j += 1;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                }
                let start = j;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                if j > start {
                    let b: String = chars[start..j].iter().collect();
                    return Some((a.parse().ok()?, b.parse().ok()?));
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

impl Cluster {
    /// `open chain of 4 sites`, `ring of 6 sites`, `dimer`, `open square cluster of 2×2
    /// sites`, `periodic triangular cluster of 3×3 sites`, `honeycomb cluster of 2×1
    /// cells`, `square cylinder of 4×2 sites` (periodic along x), ….
    fn from_description(desc: &str, species: &[SmolStr], bosons: &[SmolStr]) -> Option<Self> {
        let lower = desc.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).collect();
        let has = |w: &str| words.contains(&w);
        let kind = if has("honeycomb") || has("graphene") || has("hexagonal") {
            ClusterKind::Honeycomb
        } else if has("triangular") {
            ClusterKind::Triangular
        } else if has("square") {
            ClusterKind::Square
        } else if ["chain", "ring", "dimer", "trimer", "tetramer"]
            .iter()
            .any(|word| has(word))
        {
            ClusterKind::Chain
        } else {
            return None;
        };
        let periodic_both = has("periodic") || has("torus") || has("ring");
        let (dims, periodic) = match kind {
            ClusterKind::Chain => {
                let counted = words
                    .windows(2)
                    .find(|w| w[1] == "sites" || w[1] == "site")
                    .and_then(|w| w[0].parse::<i64>().ok());
                let named = [("dimer", 2), ("trimer", 3), ("tetramer", 4)]
                    .into_iter()
                    .find(|(word, _)| has(word))
                    .map(|(_, n)| n);
                let n = counted.or(named).filter(|n| *n >= 1)?;
                ((n, 1), (periodic_both, false))
            }
            _ => {
                let (lx, ly) = grid_dims(&lower).filter(|(a, b)| *a >= 1 && *b >= 1)?;
                let cylinder = has("cylinder");
                ((lx, ly), (periodic_both || cylinder, periodic_both))
            }
        };
        let per_cell = if kind == ClusterKind::Honeycomb { 2 } else { 1 };
        let n_sites = dims.0.checked_mul(dims.1)?.checked_mul(per_cell)?;
        let mut cluster = Self {
            host: SmolStr::default(),
            kind,
            dims,
            periodic,
            n_sites,
            species: species.to_vec(),
            bosons: bosons.to_vec(),
            bonds: Vec::new(),
        };
        if n_sites <= MAX_CLUSTER_MODES {
            cluster.bonds = cluster.make_bonds();
        }
        Some(cluster)
    }

    fn is_chain(&self) -> bool {
        self.kind == ClusterKind::Chain
    }

    fn chain_distance(&self, x: i64, y: i64) -> i32 {
        let mut d = x.abs_diff(y);
        if self.periodic.0 {
            let n = self.n_sites as u64;
            d %= n;
            d = d.min(n - d);
        }
        i32::try_from(d).unwrap_or(i32::MAX)
    }

    fn distance(&self, x: i64, y: i64) -> Result<i32, String> {
        if self.is_chain() {
            return Ok(self.chain_distance(x, y));
        }
        if self.site0(x).is_none() || self.site0(y).is_none() {
            return Err(format!("cannot resolve sites {x} and {y} on this cluster"));
        }
        let honeycomb = self.kind == ClusterKind::Honeycomb;
        let (lx, ly) = self.dims;
        let cell = |site: i64| {
            let index = (site - 1) / if honeycomb { 2 } else { 1 };
            (i128::from(index % lx), i128::from(index / lx))
        };
        let (ax, ay) = cell(x);
        let (bx, by) = cell(y);
        let shifts = |n: i64, periodic: bool| {
            let width = if periodic { i128::from(n) } else { 0 };
            [-width, 0, width]
        };
        let triangular = |u: i128, v: i128| u.abs().max(v.abs()).max((u + v).abs());
        let mut best = i128::MAX;
        for sx in shifts(lx, self.periodic.0) {
            for sy in shifts(ly, self.periodic.1) {
                let (dx, dy) = (bx - ax + sx, by - ay + sy);
                let distance = match self.kind {
                    ClusterKind::Square => dx.abs() + dy.abs(),
                    ClusterKind::Triangular => triangular(dx, dy),
                    ClusterKind::Honeycomb if x % 2 == y % 2 => 2 * triangular(dx, dy),
                    ClusterKind::Honeycomb => {
                        let step = if x % 2 == 1 { 1 } else { -1 };
                        1 + 2 * triangular(dx, dy)
                            .min(triangular(dx + step, dy))
                            .min(triangular(dx, dy + step))
                    }
                    ClusterKind::Chain => unreachable!(),
                };
                best = best.min(distance);
            }
        }
        Ok(i32::try_from(best).unwrap_or(i32::MAX))
    }

    /// The 1-based site of cell `(x, y)`, sublattice `s`, with the periodic directions
    /// wrapped; `None` across an open edge.
    fn cell_site(&self, x: i64, y: i64, s: i64) -> Option<i64> {
        let (lx, ly) = self.dims;
        let wrap = |v: i64, l: i64, periodic: bool| {
            if periodic {
                Some(v.rem_euclid(l))
            } else {
                (0..l).contains(&v).then_some(v)
            }
        };
        let x = wrap(x, lx, self.periodic.0)?;
        let y = wrap(y, ly, self.periodic.1)?;
        Some(match self.kind {
            ClusterKind::Honeycomb => 1 + 2 * (x + lx * y) + s,
            _ => 1 + x + lx * y,
        })
    }

    /// Nearest-neighbour bonds, each unordered pair once (a periodic direction of length
    /// one or two adds no self-bond and no repeat).
    fn make_bonds(&self) -> Vec<(i64, i64)> {
        let (lx, ly) = self.dims;
        let mut bonds = std::collections::BTreeSet::new();
        let mut add = |a: Option<i64>, b: Option<i64>| {
            if let (Some(a), Some(b)) = (a, b)
                && a != b
            {
                bonds.insert((a.min(b), a.max(b)));
            }
        };
        for y in 0..ly {
            for x in 0..lx {
                match self.kind {
                    ClusterKind::Chain | ClusterKind::Square => {
                        add(self.cell_site(x, y, 0), self.cell_site(x + 1, y, 0));
                        if self.kind == ClusterKind::Square {
                            add(self.cell_site(x, y, 0), self.cell_site(x, y + 1, 0));
                        }
                    }
                    ClusterKind::Triangular => {
                        let here = self.cell_site(x, y, 0);
                        add(here, self.cell_site(x + 1, y, 0));
                        add(here, self.cell_site(x, y + 1, 0));
                        add(here, self.cell_site(x - 1, y + 1, 0));
                    }
                    ClusterKind::Honeycomb => {
                        let a = self.cell_site(x, y, 0);
                        add(a, self.cell_site(x, y, 1));
                        add(a, self.cell_site(x - 1, y, 1));
                        add(a, self.cell_site(x, y - 1, 1));
                    }
                }
            }
        }
        bonds.into_iter().collect()
    }

    /// The 0-based position of `site` (1-based), wrapping a ring; `None` outside an open
    /// chain or beyond a two-dimensional cluster.
    fn site0(&self, site: i64) -> Option<i64> {
        if self.is_chain() && self.periodic.0 {
            Some(((i128::from(site) - 1).rem_euclid(i128::from(self.n_sites))) as i64)
        } else if (1..=self.n_sites).contains(&site) {
            Some(site - 1)
        } else {
            None
        }
    }

    /// The fermion mode of `species` at the 1-based site `site`.
    fn mode(&self, species: &SmolStr, site: i64) -> Option<u32> {
        let s = self.species.iter().position(|x| x == species)? as i64;
        u32::try_from(
            self.site0(site)?
                .checked_mul(i64::try_from(self.species.len()).ok()?)?
                .checked_add(s)?,
        )
        .ok()
    }

    /// The boson mode of `field` at the 1-based site `site`.
    fn boson_mode(&self, field: &SmolStr, site: i64) -> Option<u32> {
        let b = self.bosons.iter().position(|x| x == field)? as i64;
        u32::try_from(
            self.site0(site)?
                .checked_mul(i64::try_from(self.bosons.len()).ok()?)?
                .checked_add(b)?,
        )
        .ok()
    }

    /// Refuse a cluster with more than [`MAX_CLUSTER_MODES`] modes before anything is
    /// allocated per mode.
    fn check_modes(&self) -> Result<(), String> {
        let per_site = (self.species.len() + self.bosons.len()).max(1) as i128;
        let modes = i128::from(self.n_sites) * per_site;
        if modes > i128::from(MAX_CLUSTER_MODES) {
            return Err(format!(
                "the cluster has {modes} modes, beyond the {MAX_CLUSTER_MODES} an exact check allocates"
            ));
        }
        Ok(())
    }

    fn mode_names(&self) -> Vec<SmolStr> {
        Self::names(self.n_sites, &self.species)
    }

    fn boson_names(&self) -> Vec<SmolStr> {
        Self::names(self.n_sites, &self.bosons)
    }

    fn names(n_sites: i64, fields: &[SmolStr]) -> Vec<SmolStr> {
        (1..=n_sites)
            .flat_map(|site| {
                fields
                    .iter()
                    .map(move |s| SmolStr::new(format!("{s}_{site}")))
            })
            .collect()
    }

    /// Sites, bonds and the site of every mode, 0-based, for the SIR.
    fn geometry(&self) -> crate::sir::ClusterGeometry {
        let site_of = |fields: usize| -> Vec<u32> {
            (0..self.n_sites as u32)
                .flat_map(|site| std::iter::repeat_n(site, fields))
                .collect()
        };
        crate::sir::ClusterGeometry {
            sites: self.n_sites as u32,
            bonds: self
                .bonds
                .iter()
                .map(|&(a, b)| ((a - 1) as u32, (b - 1) as u32))
                .collect(),
            fermion_site: site_of(self.species.len()),
            boson_site: site_of(self.bosons.len()),
        }
    }
}

/// The normal-ordered fermion and boson terms of a cluster operator; `Err` when a term
/// carries a spin or parafermion factor, which a cluster model has no mode for.
fn terms_of(poly: &SymFermi) -> Result<Vec<crate::sir::FermiTerm>, String> {
    poly.terms()
        .map(|(Tensor(_, Tensor(word, Tensor(bose, rest))), c)| {
            if *rest != <Tensor<SpinWord, ParaWord> as Monomial>::identity() {
                return Err(
                    "a cluster expansion takes fermion and boson modes only, not spins or parafermions"
                        .to_string(),
                );
            }
            Ok(crate::sir::FermiTerm {
                re: c.re.clone(),
                im: c.im.clone(),
                create: word.creators().to_vec(),
                annihilate: word.annihilators().to_vec(),
                bose: bose
                    .factors()
                    .iter()
                    .map(|f| crate::sir::BosePower {
                        mode: f.mode,
                        create: f.cre,
                        annihilate: f.ann,
                    })
                    .collect(),
            })
        })
        .collect()
}

impl Elaborator {
    fn cluster_scalar(
        &self,
        s: &ScalarExpr,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        match s {
            ScalarExpr::Int(n) => Ok(scalar(CRational::from_i64(*n))),
            ScalarExpr::ImagUnit => Ok(scalar(CRational::i())),
            ScalarExpr::Var(name) => match env.iter().rev().find(|(v, _)| v == name) {
                Some(&(_, at)) => Ok(scalar(CRational::from_i64(at))),
                None => self.cluster_param(name, table),
            },
            ScalarExpr::Neg(inner) => Ok(self
                .cluster_scalar(inner, env, cluster, table, depth)?
                .neg()),
            ScalarExpr::Expr(id) => self.cluster_nf(*id, env, cluster, table, depth + 1),
        }
    }

    /// A named scalar on the cluster: one for a quantity chosen as the unit, otherwise a
    /// real indeterminate.
    fn cluster_param(&self, name: &SmolStr, table: &mut ModeTable) -> Result<SymFermi, String> {
        if self.units.declared_units.iter().any(|u| u == name) {
            return Ok(scalar(CRational::one()));
        }
        self.param_nf(name, table)
            .ok_or_else(|| format!("`{name}` is not a real parameter"))
    }

    fn cluster_site(&self, site: &SiteExpr, env: &[(SmolStr, i64)]) -> Result<i64, String> {
        let lookup = |v: &SmolStr| {
            env.iter()
                .rev()
                .find(|(name, _)| name == v)
                .map(|(_, at)| *at)
                .or_else(|| v.parse::<i64>().ok())
                .ok_or_else(|| {
                    format!("the site index `{v}` is neither bound by a sum nor a number")
                })
        };
        match site {
            SiteExpr::Indexed { prefix, var, delta } if prefix == var => lookup(var)?
                .checked_add(i64::from(*delta))
                .ok_or_else(|| format!("site index `{var}` + {delta} overflows i64")),
            SiteExpr::Indexed { prefix, .. } => {
                Err(format!("`{prefix}_…` is not a site of the chain"))
            }
            SiteExpr::Var(v) | SiteExpr::Raw(v) => lookup(v),
        }
    }

    /// The expression `id` on a concrete cluster, with every sum carried out.
    fn cluster_nf(
        &self,
        id: ExprId,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        if depth > 96 {
            return Err("the expression is nested too deeply".into());
        }
        table.cluster_steps += 1;
        if table.cluster_steps > MAX_CLUSTER_STEPS {
            return Err(format!(
                "the cluster expansion exceeds {MAX_CLUSTER_STEPS} steps"
            ));
        }
        let d = depth + 1;
        Ok(match &self.module.exprs[id] {
            Expr::Gen {
                generator, site, ..
            } => {
                if let SiteExpr::Indexed { delta, var, .. } = site
                    && *delta != 0
                    && !cluster.is_chain()
                {
                    return Err(format!(
                        "a site shift `{var}{delta:+}` has no meaning on a two-dimensional cluster; sum over its bonds with `Σ_⟨i,j⟩`"
                    ));
                }
                let at = self.cluster_site(site, env)?;
                let boundary = cluster.is_chain()
                    && matches!(site,
                    SiteExpr::Indexed { var, delta, .. } if *delta != 0 &&
                    env.iter().rev().find(|(v, _)| v == var)
                        .is_some_and(|(_, i)| (1..=cluster.n_sites).contains(i)));
                if cluster.species.contains(generator) {
                    match cluster.mode(generator, at) {
                        Some(mode) => fermi(FermiWord::annihilate(mode)),
                        // Beyond the end of an open chain there is no mode: the term is absent.
                        None if boundary => SymFermi::zero(),
                        None => return Err(format!("site {at} is not on the cluster")),
                    }
                } else if cluster.bosons.contains(generator) {
                    match cluster.boson_mode(generator, at) {
                        Some(mode) => bose(BoseWord::power(mode, 0, 1)),
                        None if boundary => SymFermi::zero(),
                        None => return Err(format!("site {at} is not on the cluster")),
                    }
                } else {
                    return Err(format!("`{generator}` is not a fermion or boson field"));
                }
            }
            Expr::Number(n) => scalar(CRational::from_i64(*n)),
            Expr::ScalarRef(_) if self.is_imaginary_ref(id) => scalar(CRational::i()),
            Expr::ScalarRef(name) => match env.iter().rev().find(|(v, _)| v == name) {
                Some(&(_, at)) => scalar(CRational::from_i64(at)),
                None => self.cluster_param(name, table)?,
            },
            Expr::Adjoint(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.adjoint(),
            Expr::Neg(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.neg(),
            Expr::Add(a, b) => within_nf(
                self.cluster_nf(*a, env, cluster, table, d)?
                    .add(&self.cluster_nf(*b, env, cluster, table, d)?),
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Sub(a, b) => within_nf(
                self.cluster_nf(*a, env, cluster, table, d)?
                    .sub(&self.cluster_nf(*b, env, cluster, table, d)?),
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Mul(a, b) => bounded_mul(
                &self.cluster_nf(*a, env, cluster, table, d)?,
                &self.cluster_nf(*b, env, cluster, table, d)?,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Div(a, b) => {
                let denom = self.cluster_nf(*b, env, cluster, table, d)?;
                let inv = (denom == SymFermi::scalar(denom.constant()))
                    .then(|| denom.constant().inv())
                    .flatten()
                    .ok_or("only division by a nonzero number is supported")?;
                within_nf(self.cluster_nf(*a, env, cluster, table, d)?.scale(&inv))
                    .ok_or(OVER_BUDGET)?
            }
            Expr::Scale(s, inner) => bounded_mul(
                &self.cluster_scalar(s, env, cluster, table, d)?,
                &self.cluster_nf(*inner, env, cluster, table, d)?,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Pow { base, exp } if (0..=16).contains(exp) => bounded_pow(
                &self.cluster_nf(*base, env, cluster, table, d)?,
                *exp as u32,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Comm { lhs, rhs, anti } => {
                let x = self.cluster_nf(*lhs, env, cluster, table, d)?;
                let y = self.cluster_nf(*rhs, env, cluster, table, d)?;
                bounded_bracket(&x, &y, *anti).ok_or(OVER_BUDGET)?
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                if let crate::DomainExpr::Bonds { partner } = domain {
                    if cluster.bonds.len() as i64 > MAX_CLUSTER_SUM_TERMS {
                        return Err(format!(
                            "a sum over the bonds exceeds {MAX_CLUSTER_SUM_TERMS} terms"
                        ));
                    }
                    let mut total = SymFermi::zero();
                    for &(a, b) in &cluster.bonds {
                        env.push((binder.clone(), a));
                        env.push((partner.clone(), b));
                        let term = self.cluster_nf(*body, env, cluster, table, d);
                        env.truncate(env.len() - 2);
                        total = within_nf(total.add(&term?)).ok_or(OVER_BUDGET)?;
                    }
                    return Ok(total);
                }
                let sites: Vec<i64> = match domain {
                    crate::DomainExpr::Named(name)
                        if name == binder || super::site_lattice(name) == cluster.host.as_str() =>
                    {
                        if cluster.n_sites > MAX_CLUSTER_SUM_TERMS {
                            return Err(format!(
                                "a sum over the cluster exceeds {MAX_CLUSTER_SUM_TERMS} sites"
                            ));
                        }
                        (1..=cluster.n_sites).collect()
                    }
                    crate::DomainExpr::Named(name) => {
                        let trimmed = name
                            .trim()
                            .trim_start_matches('{')
                            .trim_end_matches('}')
                            .trim();
                        if let Some((a, b)) = trimmed
                            .split_once("..=")
                            .or_else(|| trimmed.split_once(".."))
                        {
                            let inclusive = trimmed.contains("..=");
                            let start = a.trim().parse::<i64>().map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?;
                            let end = b.trim().parse::<i64>().map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?;
                            // Every summand is a normal form of its own: a range far
                            // beyond the cluster is refused before it is allocated. The
                            // length is taken in `i128`, where no pair of endpoints overflows.
                            let len = i128::from(end) + i128::from(inclusive) - i128::from(start);
                            if len > i128::from(MAX_CLUSTER_SUM_TERMS) {
                                return Err(format!(
                                    "sum domain `{name}` exceeds {MAX_CLUSTER_SUM_TERMS} sites on a finite cluster"
                                ));
                            }
                            // `start + k` stays at or below the last site of the range.
                            (0..len.max(0) as i64).map(|k| start + k).collect()
                        } else if let Ok(k) = trimmed.parse::<i64>() {
                            vec![k]
                        } else {
                            if trimmed.split(',').count() as i64 > MAX_CLUSTER_SUM_TERMS {
                                return Err(format!(
                                    "sum domain `{name}` exceeds {MAX_CLUSTER_SUM_TERMS} sites on a finite cluster"
                                ));
                            }
                            let parts: Result<Vec<i64>, _> = trimmed
                                .split(',')
                                .map(|p| p.trim().parse::<i64>())
                                .collect();
                            parts.map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?
                        }
                    }
                    _ => {
                        return Err(format!(
                            "unsupported sum domain `{domain:?}` on finite cluster"
                        ));
                    }
                };
                let mut total = SymFermi::zero();
                for site in sites {
                    env.push((binder.clone(), site));
                    let term = self.cluster_nf(*body, env, cluster, table, d);
                    env.pop();
                    total = within_nf(total.add(&term?)).ok_or(OVER_BUDGET)?;
                }
                total
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                let body = *self
                    .define_exprs
                    .get(name)
                    .ok_or_else(|| format!("`{name}` is not defined"))?;
                // A definition sees none of the caller's summation indices: a coupling
                // `j` in its body is not the `j` of an enclosing `Σ_j`.
                self.cluster_nf(body, &mut Vec::new(), cluster, table, d)?
            }
            other => {
                return Err(format!(
                    "this construction is not a polynomial in fermion modes: {other:?}"
                ));
            }
        })
    }

    /// `expand X ≔ SW of H around H₀ to O(…)`: check the premises of the expansion
    /// (`T-SW`) and build the cluster model it runs on.
    ///
    /// Premises: the lattice is a finite cluster (chain, ring, or a patch of the square,
    /// triangular or honeycomb lattice) of at most 64 fermion and 64 boson modes; `H₀`
    /// and `H − H₀` are Hermitian and of even fermion parity; the couplings of `H₀` are numbers (after `units`), so that
    /// the energy denominators are rational; every term of `H − H₀` is linear in exactly
    /// one real parameter.
    pub(super) fn build_sw_model(
        &mut self,
        name: &SmolStr,
        target: ExprId,
        around: ExprId,
        trunc: &weyl_types::Trunc,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |code: DiagCode, message: String, label: &str, help: &str| {
            let mut d = Diagnostic::error(code, message).with_primary_label(span, label);
            if !help.is_empty() {
                d = d.with_help(help);
            }
            d
        };
        let cluster = match self.cluster(&[target, around]) {
            Ok(c) => c,
            Err(reason) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    reason,
                    "invalid SW cluster",
                    "use fields on one finite lattice, e.g. `given Λ : open chain of 2 sites`",
                ));
                return;
            }
        };
        // Fermion configurations are 64-bit words in the expansion's ground-space bound and
        // in the oracle; boson modes are numbered the same way.
        let count = |fields: usize| i128::from(cluster.n_sites) * fields as i128;
        let (n_fermi, n_bose) = (count(cluster.species.len()), count(cluster.bosons.len()));
        if n_fermi + n_bose == 0 || n_fermi > 64 || n_bose > 64 {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!(
                    "the cluster has {n_fermi} fermion and {n_bose} boson modes; the expansion supports 1 to 64 of each"
                ),
                "cluster size out of range",
                "",
            ));
            return;
        }
        let mut table = ModeTable::default();
        let eval = |id: ExprId, table: &mut ModeTable| {
            self.cluster_nf(id, &mut Vec::new(), &cluster, table, 0)
        };
        let (h0, h) = match (eval(around, &mut table), eval(target, &mut table)) {
            (Ok(h0), Ok(h)) => (h0, h),
            (Err(msg), _) | (_, Err(msg)) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("the Hamiltonian cannot be written on the cluster: {msg}"),
                    "not a fermion and boson polynomial",
                    "",
                ));
                return;
            }
        };
        let v = h.sub(&h0);
        let mixed = !cluster.bosons.is_empty();

        for (label, op) in [
            ("the unperturbed Hamiltonian", &h0),
            ("the perturbation", &v),
        ] {
            if !op.is_hermitian() || op.grade() != Some(weyl_canonical::Grade::Even) {
                self.diagnostics.push(fail(
                    DiagCode::E0301,
                    format!("{label} of `{name}` is not a Hermitian, parity-even operator on the cluster"),
                    "Schrieffer–Wolff needs Hermitian H₀ and V",
                    "",
                ));
                return;
            }
        }
        // H₀ must be numeric: its level spacings are the energy denominators.
        let symbolic: Vec<&str> = h0
            .terms()
            .flat_map(|(Tensor(p, _), _)| {
                p.powers()
                    .iter()
                    .map(|(v, _)| table.params[*v as usize].as_str())
            })
            .collect();
        if let Some(first) = symbolic.first() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("the unperturbed Hamiltonian depends on the symbolic parameter `{first}`; its level spacings must be rational numbers"),
                "symbolic energy denominator",
                &format!("choose it as the unit of energy (`units {first} = 1`) or write a number"),
            ));
            return;
        }
        // V = Σ_j x_j V_j, each term linear in one parameter.
        let mut perturbations: Vec<(SmolStr, SymFermi)> = Vec::new();
        for (Tensor(params, word), coeff) in v.terms() {
            let [(var, 1)] = params.powers() else {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    "every term of the perturbation must be linear in exactly one small parameter".into(),
                    "not linear in a small parameter",
                    "terms without a parameter belong to H₀; products of parameters are generated by the expansion, not written in V",
                ));
                return;
            };
            let var_name = table.params[*var as usize].clone();
            let term =
                SymFermi::monomial(Tensor(ParamWord::identity(), word.clone()), coeff.clone());
            match perturbations.iter_mut().find(|(n, _)| *n == var_name) {
                Some((_, op)) => *op = op.add(&term),
                None => perturbations.push((var_name, term)),
            }
        }
        if perturbations.is_empty() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: the Hamiltonian equals its unperturbed part, there is nothing to expand in"),
                "no perturbation",
                "",
            ));
            return;
        }
        if !trunc.vars.is_empty() {
            let missing: Vec<&str> = perturbations
                .iter()
                .map(|(n, _)| n.as_str())
                .filter(|n| trunc.vars.index_of(n).is_none())
                .collect();
            let extra: Vec<&str> = trunc
                .vars
                .vars
                .iter()
                .map(SmolStr::as_str)
                .filter(|v| !perturbations.iter().any(|(n, _)| n.as_str() == *v))
                .collect();
            if !missing.is_empty() || !extra.is_empty() {
                let mut detail = Vec::new();
                if !missing.is_empty() {
                    detail.push(format!(
                        "perturbation parameter(s) {} are not bounded by the truncation ideal",
                        missing.join(", ")
                    ));
                }
                if !extra.is_empty() {
                    detail.push(format!(
                        "truncation parameter(s) {} do not appear in the perturbation",
                        extra.join(", ")
                    ));
                }
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {}", detail.join("; ")),
                    "mismatched expansion parameter",
                    "expand to a remainder ideal over the same small parameters that appear in V",
                ));
                return;
            }
        }
        let min_rem_degree = trunc.minimum_degree().unwrap_or(3);
        if min_rem_degree <= 1 {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!(
                    "`{name}`: Schrieffer–Wolff expansion requires a truncation remainder of order at least 2 (got {min_rem_degree})"
                ),
                "truncation order too low",
                "specify a remainder of order at least 2, such as `to O(t²)`",
            ));
            return;
        }
        let order = min_rem_degree - 1;
        // A declared symmetry of H₀ under which every V_j transforms by a one-dimensional
        // representation χ_j grades the expansion: the order-e term transforms by Π χ_j^{e_j},
        // so H_eff can be reduced onto the operators of those characters.
        let mut symmetry = None;
        let mut broken = Vec::new();
        if mixed && !self.symmetry_actions.is_empty() {
            self.diagnostics.push(
                Diagnostic::warning(
                    DiagCode::E0520,
                    format!(
                        "`{name}`: the cluster has boson modes; the symmetry reduction acts on fermion modes only, so H_eff is left unreduced"
                    ),
                )
                .with_primary_label(span, "no symmetry reduction on a mixed cluster"),
            );
        }
        for raw in self.symmetry_actions.iter().filter(|_| !mixed) {
            let (group, data) = match self.resolve_action(raw, &cluster) {
                Ok(x) => x,
                Err(_) => continue, // reported by the invariance claim, if any
            };
            let h0_invariant = split_by_params(&h0)
                .is_some_and(|ps| ps.iter().all(|p| weyl_rep::is_invariant(&group, p)));
            let covariant = perturbations.iter().all(|(_, op)| {
                let Some(pieces) = split_by_params(op) else {
                    return false;
                };
                let mut chars = pieces
                    .iter()
                    .filter(|p| !p.is_zero())
                    .map(|p| weyl_rep::character_of(&group, p));
                match chars.next() {
                    Some(Some(first)) => chars.all(|c| c.as_ref() == Some(&first)),
                    _ => false,
                }
            });
            if h0_invariant && covariant {
                symmetry = Some(data);
                break;
            }
            broken.push(&raw.group);
        }
        if symmetry.is_none() && !broken.is_empty() {
            self.diagnostics.push(
                Diagnostic::warning(
                    DiagCode::E0520,
                    format!(
                        "`{name}`: H₀ is not invariant, or a perturbation does not transform by a one-dimensional representation, under {}; H_eff is left unreduced",
                        broken.iter().map(|g| format!("`{g}`")).collect::<Vec<_>>().join(", ")
                    ),
                )
                .with_primary_label(span, "no symmetry to reduce by"),
            );
        }
        // Spin rotations commuting with H₀ and every V_j bound the couplings on P₀ further.
        let mut spin = None;
        for (group, _, _) in self.spin_rotations.iter().filter(|_| !mixed) {
            let Some(Ok(doublets)) = self.spin_doublets(group, &cluster) else {
                continue;
            };
            let all = std::iter::once(&h0)
                .chain(perturbations.iter().map(|(_, op)| op))
                .map(split_by_params)
                .collect::<Option<Vec<_>>>();
            if all.is_some_and(|ps| ps.iter().flatten().all(|p| doublets.commutes(p))) {
                spin = Some(crate::sir::SpinRotations {
                    group: group.clone(),
                    doublets: doublets.0,
                });
                break;
            }
        }
        let terms = terms_of(&h0).and_then(|h0| {
            let perturbations = perturbations
                .iter()
                .map(|(n, op)| Ok((n.clone(), terms_of(op)?)))
                .collect::<Result<Vec<_>, String>>()?;
            Ok((h0, perturbations))
        });
        let (h0, perturbations) = match terms {
            Ok(t) => t,
            Err(msg) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {msg}"),
                    "not a fermion and boson polynomial",
                    "",
                ));
                return;
            }
        };
        self.module.sw_models.push(crate::sir::FermiSwModel {
            symmetry,
            spin,
            name: name.clone(),
            modes: cluster.mode_names(),
            h0,
            perturbations,
            order,
            bose_modes: cluster.boson_names(),
            geometry: cluster.geometry(),
        });
    }

    /// Whether a symbolic site `i + 1` may sit before `i`: unless every declared lattice
    /// is an open chain, some direction may close on itself. The period is known for a
    /// single declared ring of `L` sites.
    pub(super) fn sites_wrap(&self) -> Wrap {
        let items = self.module.items.len();
        if let Some((at, wrap)) = &*self.sites_wrap.borrow()
            && *at == items
        {
            return wrap.clone();
        }
        let wrap = self.read_sites_wrap();
        *self.sites_wrap.borrow_mut() = Some((items, wrap.clone()));
        wrap
    }

    /// Whether some declared field lives off the vertices of its lattice: on its
    /// `edges(Λ)`, say, rather than on `Λ`, `sites(Λ)` or `vertices(Λ)`.
    fn fields_off_vertex(&self) -> bool {
        use crate::hir::GivenIdentity as G;
        let lattices: Vec<&SmolStr> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) if matches!(g.identity, G::Lattice { .. }) => {
                    Some(g.names.iter())
                }
                _ => None,
            })
            .flatten()
            .collect();
        self.module.items.iter().any(|(_, item)| match item {
            crate::hir::Item::Given(g) => match &g.identity {
                G::FermionField { on_sites }
                | G::BosonField { on_sites }
                | G::MajoranaField { on_sites }
                | G::SpinField { on_sites, .. }
                | G::ParafermionField { on_sites, .. }
                | G::QubitField { on_sites, .. } => {
                    let host = super::site_lattice(on_sites.trim());
                    !lattices.iter().any(|name| name.as_str() == host)
                }
                _ => false,
            },
            _ => false,
        })
    }

    fn read_sites_wrap(&self) -> Wrap {
        let lattices: Vec<(SmolStr, Shape)> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) => match &g.identity {
                    crate::hir::GivenIdentity::Lattice { description } => Some((g, description)),
                    _ => None,
                },
                _ => None,
            })
            .flat_map(|(g, description)| {
                let cluster = Cluster::from_description(description, &[], &[]);
                let shape = match cluster {
                    // Sites of a two-dimensional patch keep no order along a chain.
                    Some(c) if !c.is_chain() => Shape::Cluster(c.n_sites),
                    cluster if !description_may_close(description) => {
                        Shape::Chain(cluster.map(|c| c.n_sites))
                    }
                    cluster => match cluster {
                        Some(c) if c.periodic.0 => Shape::Ring(Some(c.n_sites)),
                        Some(c) => Shape::Cluster(c.n_sites),
                        None => Shape::MayClose,
                    },
                };
                g.names.iter().map(move |name| (name.clone(), shape))
            })
            .collect();
        let closed = lattices.is_empty()
            || lattices
                .iter()
                .any(|(_, shape)| !matches!(shape, Shape::Chain(_)));
        if let [(_, shape)] = lattices.as_slice() {
            return Wrap {
                closed,
                all: Some(*shape),
                fields: Rc::from([]),
                off_vertex: self.fields_off_vertex(),
            };
        }
        // With several lattices, a field takes the shape of the lattice it is declared on.
        let fields: Vec<(SmolStr, Shape)> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) => {
                    use crate::hir::GivenIdentity as G;
                    let on_sites = match &g.identity {
                        G::FermionField { on_sites }
                        | G::BosonField { on_sites }
                        | G::MajoranaField { on_sites }
                        | G::SpinField { on_sites, .. }
                        | G::ParafermionField { on_sites, .. }
                        | G::QubitField { on_sites, .. } => on_sites,
                        _ => return None,
                    };
                    let shape = lattices.iter().find_map(|(name, shape)| {
                        let named = on_sites.as_str() == name.as_str()
                            || on_sites.contains(&format!("({name})"));
                        named.then_some(*shape)
                    })?;
                    Some(g.names.iter().map(move |name| (name.clone(), shape)))
                }
                _ => None,
            })
            .flatten()
            .collect();
        Wrap {
            closed,
            all: None,
            fields: fields.into(),
            off_vertex: self.fields_off_vertex(),
        }
    }

    pub(super) fn support_diameter(
        &self,
        supp: &weyl_types::SuppTemplate,
        body: Option<ExprId>,
    ) -> Result<i32, String> {
        use crate::hir::{GivenIdentity as G, Item};
        if supp.sites.len() < 2 {
            return Ok(0);
        }
        let mut hosts = std::collections::BTreeSet::new();
        for (_, item) in self.module.items.iter() {
            let Item::Given(g) = item else { continue };
            let on_sites = match &g.identity {
                G::FermionField { on_sites }
                | G::BosonField { on_sites }
                | G::MajoranaField { on_sites }
                | G::SpinField { on_sites, .. }
                | G::ParafermionField { on_sites, .. }
                | G::QubitField { on_sites, .. } => on_sites,
                _ => continue,
            };
            if body.is_some_and(|id| {
                self.mentions(
                    id,
                    &|field, _| g.names.iter().any(|n| n == field),
                    &mut HashMap::new(),
                    0,
                )
            }) {
                hosts.insert(super::site_lattice(on_sites.trim()));
            }
        }
        if hosts.len() > 1 {
            return Err("support spans distinct lattices without a shared distance".into());
        }
        let description = self.module.items.iter().find_map(|(_, item)| {
            let Item::Given(g) = item else { return None };
            let G::Lattice { description } = &g.identity else {
                return None;
            };
            g.names
                .iter()
                .any(|n| hosts.contains(n.as_str()))
                .then_some(description)
        });
        let Some(cluster) = description.and_then(|desc| Cluster::from_description(desc, &[], &[]))
        else {
            return Ok(supp.diameter());
        };
        let mut diameter = 0;
        for (i, (a, left)) in supp.sites.iter().enumerate() {
            for (b, right) in &supp.sites[i + 1..] {
                let distance = match (left.parse::<i64>(), right.parse::<i64>()) {
                    (Ok(x), Ok(y)) => cluster.distance(x, y)?,
                    (Err(_), Err(_)) if left == right && cluster.is_chain() => {
                        cluster.chain_distance(i64::from(a.0[0]), i64::from(b.0[0]))
                    }
                    (Err(_), Err(_)) if !cluster.is_chain() => a.manhattan_dist(*b),
                    _ => return Err(format!("unknown relative position of {left} and {right}")),
                };
                diameter = diameter.max(distance);
            }
        }
        Ok(diameter)
    }

    fn cluster(&self, roots: &[ExprId]) -> Result<Cluster, String> {
        use crate::hir::{GivenIdentity as G, Item};
        let mut hosts = HashMap::new();
        let mut lattices = HashMap::new();
        for (_, item) in self.module.items.iter() {
            let Item::Given(g) = item else { continue };
            for name in &g.names {
                match &g.identity {
                    G::Lattice { description } => {
                        lattices.insert(name.as_str(), description);
                    }
                    G::FermionField { on_sites } | G::BosonField { on_sites } => {
                        hosts.insert(name.as_str(), super::site_lattice(on_sites.trim()));
                    }
                    _ => {}
                }
            }
        }
        let mut selected = None;
        for (field, _) in &self.mode_fields {
            let Some(&host) = hosts.get(field.as_str()) else {
                continue;
            };
            if selected == Some(host) {
                continue;
            }
            let mut memo = HashMap::new();
            if roots
                .iter()
                .any(|&id| self.mentions(id, &|f, _| f == field.as_str(), &mut memo, 0))
            {
                if let Some(first) = selected {
                    return Err(format!(
                        "SW requires one lattice, but the Hamiltonian uses fields on both {first} and {host}"
                    ));
                }
                selected = Some(host);
            }
        }
        let host = selected.ok_or("no fermion or boson field identifies a finite cluster")?;
        let description = lattices
            .get(host)
            .ok_or_else(|| format!("no lattice declared for field domain {host}"))?;
        let fields = |species| {
            self.mode_fields
                .iter()
                .filter(|(f, s)| *s == species && hosts.get(f.as_str()) == Some(&host))
                .map(|(f, _)| f.clone())
                .collect::<Vec<_>>()
        };
        let mut cluster = Cluster::from_description(
            description,
            &fields(Species::Fermion),
            &fields(Species::Boson),
        )
        .ok_or_else(|| format!("lattice {host} does not declare a finite cluster of a supported geometry: {description}"))?;
        cluster.host = host.into();
        Ok(cluster)
    }

    /// A declared action put on the cluster: the group it generates, and the same data
    /// for the SIR.
    fn resolve_action(
        &self,
        raw: &super::action::RawAction,
        cluster: &Cluster,
    ) -> Result<
        (
            weyl_rep::SymmetryGroup<FermiWord>,
            crate::sir::ClusterSymmetry,
        ),
        String,
    > {
        let (group, gens) = raw.on_cluster(&cluster.species, cluster.n_sites, |f, site| {
            cluster.mode(f, site)
        })?;
        let data = crate::sir::ClusterSymmetry {
            group: raw.group.clone(),
            generators: gens
                .into_iter()
                .map(|(name, antilinear, images)| crate::sir::SymmetryGenerator {
                    name,
                    antilinear,
                    images: images
                        .into_iter()
                        .map(|(m, img)| (m, crate::sir::fermi_terms(&img)))
                        .collect(),
                })
                .collect(),
        };
        Ok((group, data))
    }

    /// The spin doublets `(c↑_i, c↓_i)` of a declared `spin rotations of (c↑, c↓)` on the
    /// cluster.
    fn spin_doublets(
        &self,
        name: &str,
        cluster: &Cluster,
    ) -> Option<Result<weyl_rep::spin::Doublets, String>> {
        let (_, up, down) = self.spin_rotations.iter().find(|(n, _, _)| n == name)?;
        if let Err(err) = cluster.check_modes() {
            return Some(Err(err));
        }
        let pairs: Option<Vec<(u32, u32)>> = (1..=cluster.n_sites)
            .map(|site| Some((cluster.mode(up, site)?, cluster.mode(down, site)?)))
            .collect();
        Some(match pairs {
            Some(p) => {
                let d = weyl_rep::spin::Doublets(p);
                d.check().map(|()| d)
            }
            None => Err(format!(
                "`{up}` and `{down}` must both be fermion fields on the cluster"
            )),
        })
    }

    /// `claim H : invariant under 𝒮` for spin rotations: `H` commutes with `S⁺`, `S⁻` and
    /// `S^z`, i.e. it is a rank-0 spherical tensor.
    pub(super) fn exact_spin_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<bool> {
        use weyl_syntax::{DiagCode, Diagnostic};
        let cluster = self.cluster(&[target]).ok()?;
        let doublets = match self.spin_doublets(sym_name, &cluster)? {
            Ok(d) => d,
            Err(err) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!("`{sym_name}` cannot act on the cluster: {err}"),
                    )
                    .with_primary_label(span, "invalid spin rotations"),
                );
                return Some(false);
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            if doublets.commutes(piece) {
                continue;
            }
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let fmt_half = |twice: i64| -> String {
                if twice % 2 == 0 {
                    format!("{}", twice / 2)
                } else {
                    format!("{twice}/2")
                }
            };
            let ranks = weyl_rep::spin::tensor_ranks_doubled(&doublets, piece);
            let parts: Vec<String> = ranks
                .iter()
                .filter(|(_, k2)| **k2 > 0)
                .map(|(q2, k2)| {
                    format!(
                        "rank ≤ {} with ΔS^z = {}",
                        fmt_half(i64::from(*k2)),
                        fmt_half(*q2)
                    )
                })
                .collect();
            let names = cluster.mode_names();
            let commutator = doublets
                .s_plus()
                .mul(piece)
                .sub(&piece.mul(&doublets.s_plus()));
            let commutator = if commutator.is_zero() {
                doublets.s_z().mul(piece).sub(&piece.mul(&doublets.s_z()))
            } else {
                commutator
            };
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0520,
                    format!(
                        "the operator is not invariant under the spin rotations `{sym_name}`{coupling}: it has a spherical-tensor component of {}",
                        parts.join(", ")
                    ),
                )
                .with_primary_label(
                    span,
                    format!(
                        "[S, H] = {}",
                        crate::sir::format_fermi_terms(&crate::sir::fermi_terms(&commutator), &names, &[])
                    ),
                )
                .with_reasoning(
                    "T-Select",
                    Some(span),
                    "an SU(2)-invariant operator lies in Hom(1, ρ); every rank k ≥ 1 component must vanish".to_string(),
                ),
            );
            return Some(false);
        }
        Some(true)
    }

    /// `claim H : invariant under 𝒢` decided exactly, when `𝒢` acts on the modes of a
    /// finite cluster: `Some(holds)` after reporting, `None` when the claim cannot be
    /// decided this way (no action, no cluster, or `H` not a fermion polynomial on it).
    pub(super) fn exact_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<bool> {
        use weyl_syntax::{DiagCode, Diagnostic};
        let raw = self
            .symmetry_actions
            .iter()
            .find(|a| a.group == sym_name)?
            .clone();
        let cluster = self.cluster(&[target]).ok()?;
        let (group, _) = match cluster
            .check_modes()
            .and_then(|()| self.resolve_action(&raw, &cluster))
        {
            Ok(x) => x,
            Err(err) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!("`{sym_name}` cannot act on the cluster: {err}"),
                    )
                    .with_primary_label(span, "invalid symmetry action"),
                );
                return Some(false);
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        let names = cluster.mode_names();
        let show = |p: &FermiPoly| {
            crate::sir::format_fermi_terms(&crate::sir::fermi_terms(p), &names, &[])
        };
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            let Some(v) = weyl_rep::violation(&group, piece) else {
                continue;
            };
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let mut d = Diagnostic::error(
                DiagCode::E0520,
                format!(
                    "the operator is not invariant under `{sym_name}`{coupling}: {} move{} it",
                    v.moved_by
                        .iter()
                        .map(|g| format!("`{g}`"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    if v.moved_by.len() == 1 { "s" } else { "" },
                ),
            )
            .with_primary_label(
                span,
                format!("symmetry-breaking part: {}", show(&v.breaking)),
            );
            if !v.components.is_empty() {
                let parts: Vec<String> = v
                    .components
                    .iter()
                    .map(|c| format!("{} in {}", show(&c.part), c.label))
                    .collect();
                d = d.with_help(format!(
                    "the breaking part transforms as {}; only the trivial component can appear",
                    parts.join("; ")
                ));
            }
            self.diagnostics.push(d);
            return Some(false);
        }
        Some(true)
    }
}

type FermiPoly = Poly<FermiWord>;

/// An operator split by its monomials in the couplings: one fermion polynomial per
/// distinct parameter word. `None` if a boson, spin or parafermion mode occurs.
fn split_by_params(op: &SymFermi) -> Option<Vec<FermiPoly>> {
    let mut keys: Vec<ParamWord> = Vec::new();
    let mut parts: Vec<FermiPoly> = Vec::new();
    for (Tensor(params, Tensor(word, rest)), c) in op.terms() {
        if *rest != Monomial::identity() {
            return None;
        }
        let term = FermiPoly::monomial(word.clone(), c.clone());
        match keys.iter().position(|k| k == params) {
            Some(i) => parts[i] = parts[i].add(&term),
            None => {
                keys.push(params.clone());
                parts.push(term);
            }
        }
    }
    Some(parts)
}

/// The parameter words of [`split_by_params`], in the same order, as text.
fn param_labels(op: &SymFermi, table: &ModeTable) -> Vec<String> {
    let mut keys: Vec<ParamWord> = Vec::new();
    for (Tensor(params, _), _) in op.terms() {
        if !keys.contains(params) {
            keys.push(params.clone());
        }
    }
    keys.iter()
        .map(|k| {
            k.powers()
                .iter()
                .map(|(v, e)| {
                    let n = table.params[*v as usize].as_str();
                    if *e == 1 {
                        n.to_string()
                    } else {
                        format!("{n}^{e}")
                    }
                })
                .collect::<Vec<_>>()
                .join("·")
        })
        .collect()
}
