//! High-Level Intermediate Representation (HIR) corresponding 1-to-1 with typed surface declarations
//!.

use std::fmt::Write as _;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::{CRational, PauliAxis};
use weyl_num::Rational;
use weyl_syntax::Span;
pub use weyl_syntax::ast::term::{Binder, Operator, Relation, Script, Term};
use weyl_types::{
    EpiKind, EpiMethod, EpiSource, Err, Kind, LatticeHarmonic, Trunc, TypeInterner, Typed,
};

use crate::arena::{Arena, Idx};
use crate::lattice::Extent;

pub type ItemId = Idx<Item>;
pub type ExprId = Idx<Expr>;

/// Variable identifier in HIR scopes.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VarId(pub u32);

/// Symbol table entry collected in Pass 1 of elaboration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolInfo {
    pub name: SmolStr,
    pub kind: Kind,
    pub item: ItemId,
    pub span: Span,
    pub is_generator: bool,
    pub is_function: bool,
    pub is_indexed_family: bool,
    pub is_small_param: bool,
    pub is_integer_param: bool,
    pub is_real_param: bool,
    pub boundary_termination: Option<BoundaryTermination>,
}

/// A lattice direction: `x` runs around the circumference, `y` along the height.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
}

impl std::fmt::Display for Axis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::X => "x",
            Self::Y => "y",
        })
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoundaryTermination {
    Rough,
    Smooth,
}

/// Collected symbol environment produced by Pass 1.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SymbolTable {
    pub entries: IndexMap<SmolStr, SymbolInfo>,
}

impl SymbolTable {
    pub fn insert(&mut self, info: SymbolInfo) {
        self.entries.insert(info.name.clone(), info);
    }

    pub fn get(&self, name: &str) -> Option<&SymbolInfo> {
        self.entries.get(name)
    }
}

/// Maps HIR items and expressions to their inferred types and error grades.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TypeTable {
    pub expr_types: FxHashMap<ExprId, Typed>,
    pub item_types: FxHashMap<ItemId, Typed>,
    pub named_types: IndexMap<SmolStr, Typed>,
    /// Strict physical indices of scalar expressions and named quantities.
    pub strict: FxHashMap<ExprId, weyl_types::StrictIndices>,
    pub named_strict: IndexMap<SmolStr, weyl_types::StrictIndices>,
}

impl TypeTable {
    pub fn set_expr(&mut self, id: ExprId, typed: Typed) {
        self.expr_types.insert(id, typed);
    }

    pub fn get_expr(&self, id: ExprId) -> Option<&Typed> {
        self.expr_types.get(&id)
    }

    pub fn set_item(&mut self, id: ItemId, name: impl Into<SmolStr>, typed: Typed) {
        self.item_types.insert(id, typed.clone());
        self.named_types.insert(name.into(), typed);
    }

    pub fn get_item(&self, id: ItemId) -> Option<&Typed> {
        self.item_types.get(&id)
    }
}

/// Maps HIR items and expressions back to source spans for diagnostics.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SpanMap {
    pub items: FxHashMap<ItemId, Span>,
    pub exprs: FxHashMap<ExprId, Span>,
}

/// An exact lattice harmonic for each symbolic parameter monomial.
pub type KFunction = std::collections::BTreeMap<String, weyl_types::LatticeHarmonic>;

/// The one-particle matrix of a quadratic momentum-space fermion operator
/// `Σ_k Σ_ab h_ab(k) c†_{ka} c_{kb}` over the internal labels `a, b` of its field.
///
/// The operator conserves momentum by construction; its spectrum is block-diagonal in
/// the connected components of the off-diagonal entries, and a 1×1 block is a band
/// `E_a(k) = h_aa(k)` known exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BandStructure {
    pub field: SmolStr,
    /// Internal labels of the field (`↑, ↓`); a single empty label for a one-component field.
    pub labels: Vec<SmolStr>,
    /// `2Sᶻ` of each label, when the labels are spin-½ states.
    pub spin: Vec<Option<i64>>,
    /// Row-major `h_ab(k)`, real trigonometric polynomials with symbolic coefficients.
    pub matrix: Vec<KFunction>,
    /// Imaginary parts in the same row-major order.
    pub imaginary: Vec<KFunction>,
}

impl BandStructure {
    pub fn entry(&self, a: usize, b: usize) -> &KFunction {
        &self.matrix[a * self.labels.len() + b]
    }

    pub fn imaginary_entry(&self, a: usize, b: usize) -> &KFunction {
        &self.imaginary[a * self.labels.len() + b]
    }

    /// Hermitian conjugation transposes the matrix and negates its imaginary part.
    pub fn hermitian(&self) -> bool {
        let n = self.labels.len();
        (0..n).all(|a| {
            (0..=a).all(|b| {
                let (im, transposed) = (self.imaginary_entry(a, b), self.imaginary_entry(b, a));
                self.entry(a, b) == self.entry(b, a)
                    && im.len() == transposed.len()
                    && im
                        .iter()
                        .all(|(key, h)| transposed.get(key).is_some_and(|v| h.add(v).is_zero()))
            })
        })
    }

    fn couples(&self, a: usize, b: usize) -> bool {
        !self.entry(a, b).is_empty() || !self.imaginary_entry(a, b).is_empty()
    }

    /// The labels coupled to `a` through non-zero off-diagonal entries.
    pub fn block(&self, a: usize) -> Vec<usize> {
        let n = self.labels.len();
        let mut block = vec![a];
        let mut at = 0;
        while at < block.len() {
            let x = block[at];
            for y in 0..n {
                if !block.contains(&y) && (self.couples(x, y) || self.couples(y, x)) {
                    block.push(y);
                }
            }
            at += 1;
        }
        block.sort_unstable();
        block
    }

    /// The exact band of a label whose block is 1×1.
    pub fn band(&self, label: &str) -> Option<&KFunction> {
        let a = self.labels.iter().position(|l| l == label)?;
        (self.block(a).len() == 1 && self.imaginary_entry(a, a).is_empty())
            .then(|| self.entry(a, a))
    }

    /// `[Sᶻ, H] = 0`: every label carries `Sᶻ` and no entry connects different `Sᶻ`.
    pub fn conserves_spin_z(&self) -> bool {
        let n = self.labels.len();
        self.spin.iter().all(Option::is_some)
            && (0..n).all(|a| (0..n).all(|b| self.spin[a] == self.spin[b] || !self.couples(a, b)))
    }

    /// `inverse_fourier`: each `cos(n·k)` and `sin(n·k)` splits into the two directed hops
    /// `±n`, using `sin θ = (e^{iθ} − e^{−iθ}) / 2i`.
    pub fn to_real(&self) -> RealSpaceHamiltonian {
        let half = CRational::ratio(1, 2);
        let matrix = self
            .matrix
            .iter()
            .zip(&self.imaginary)
            .map(|(re, im)| {
                let mut entry = HoppingEntry::new();
                for (imaginary, part) in [(false, re), (true, im)] {
                    for (key, h) in part {
                        for ((delta, sine), coeff) in h.terms() {
                            let amplitude = part_amplitude(coeff, imaginary);
                            if delta == [0; 3] {
                                add_hopping(&mut entry, delta, key, amplitude);
                                continue;
                            }
                            let forward = if sine {
                                &(&amplitude * &half) * &(-CRational::i())
                            } else {
                                &amplitude * &half
                            };
                            let backward = if sine { -&forward } else { forward.clone() };
                            add_hopping(&mut entry, delta, key, forward);
                            add_hopping(&mut entry, delta.map(|n| -n), key, backward);
                        }
                    }
                }
                entry
            })
            .collect();
        RealSpaceHamiltonian {
            field: self.field.clone(),
            labels: self.labels.clone(),
            spin: self.spin.clone(),
            matrix,
        }
    }
}

/// Directed hopping amplitudes keyed by (cell displacement, parameter monomial).
/// Each coefficient is a Gaussian rational.
pub type HoppingEntry = std::collections::BTreeMap<([i32; 3], String), CRational>;

/// A translation-invariant quadratic fermion operator in real space,
/// `Σ_r Σ_ab Σ_δ t_ab(δ) c†_{r,a} c_{r+δ,b}`, with the same label layout as
/// [`BandStructure`]; `fourier` maps it exactly to its Bloch matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealSpaceHamiltonian {
    pub field: SmolStr,
    pub labels: Vec<SmolStr>,
    pub spin: Vec<Option<i64>>,
    /// Row-major `t_ab`, indexed like [`BandStructure::matrix`].
    pub matrix: Vec<HoppingEntry>,
}

impl RealSpaceHamiltonian {
    /// `t_ab(δ)* = t_ba(−δ)`.
    pub fn hermitian(&self) -> bool {
        let n = self.labels.len();
        self.matrix.iter().enumerate().all(|(at, entry)| {
            let transposed = &self.matrix[(at % n) * n + at / n];
            entry.iter().all(|((delta, key), value)| {
                transposed.get(&(delta.map(|v| -v), key.clone())) == Some(&value.conj())
            })
        })
    }

    /// `fourier`: with `c_r = Σ_k e^{ik·r} c_k / √N`, a directed hop `δ` carries `e^{ik·δ}`.
    pub fn to_momentum(&self) -> BandStructure {
        let (matrix, imaginary) = self
            .matrix
            .iter()
            .map(|entry| {
                let (mut re, mut im) = (KFunction::new(), KFunction::new());
                for ((delta, key), amplitude) in entry {
                    let cos = |q: &Rational| LatticeHarmonic::cos(*delta, q.clone());
                    let sin = |q: &Rational| LatticeHarmonic::sin(*delta, q.clone());
                    let (a, b) = (&amplitude.re, &amplitude.im);
                    add_harmonic(&mut re, key.clone(), cos(a).sub(&sin(b)));
                    add_harmonic(&mut im, key.clone(), sin(a).add(&cos(b)));
                }
                (re, im)
            })
            .unzip();
        BandStructure {
            field: self.field.clone(),
            labels: self.labels.clone(),
            spin: self.spin.clone(),
            matrix,
            imaginary,
        }
    }
}

/// Add `term` to a sparse map, dropping the key when the sum cancels.
fn accumulate<K: Ord, V>(
    map: &mut std::collections::BTreeMap<K, V>,
    key: K,
    term: V,
    add: impl FnOnce(&V, &V) -> V,
    is_zero: impl Fn(&V) -> bool,
) {
    use std::collections::btree_map::Entry;
    match map.entry(key) {
        Entry::Vacant(slot) => {
            if !is_zero(&term) {
                slot.insert(term);
            }
        }
        Entry::Occupied(mut slot) => {
            let sum = add(slot.get(), &term);
            if is_zero(&sum) {
                slot.remove();
            } else {
                slot.insert(sum);
            }
        }
    }
}

pub(crate) fn add_harmonic(out: &mut KFunction, key: String, term: LatticeHarmonic) {
    accumulate(
        out,
        key,
        term,
        LatticeHarmonic::add,
        LatticeHarmonic::is_zero,
    );
}

pub(crate) fn add_hopping(entry: &mut HoppingEntry, delta: [i32; 3], key: &str, term: CRational) {
    accumulate(
        entry,
        (delta, key.to_owned()),
        term,
        |a, b| a + b,
        CRational::is_zero,
    );
}

/// A real coefficient placed in the real or the imaginary part.
pub(crate) fn part_amplitude(coeff: &Rational, imaginary: bool) -> CRational {
    if imaginary {
        CRational::new(Rational::zero(), coeff.clone())
    } else {
        CRational::real(coeff.clone())
    }
}

/// Complete typed HIR module.
#[derive(Debug, Default, Clone)]
pub struct HirModule {
    /// Finite-group operators, claims and their normal-form checks.
    pub gauge: Option<std::sync::Arc<crate::gauge_model::GaugeProgram>>,
    pub cohomology: Option<crate::cohomology_model::CohomologyProgram>,
    /// The tensor-network statements, when the program is one.
    pub tensor: Option<std::sync::Arc<crate::tensor_model::TensorModel>>,
    /// The Levin–Wen model, when the program declares a string-net edge space.
    pub string_net: Option<std::sync::Arc<crate::string_net_model::StringNetModel>>,
    pub model_title: Option<String>,
    /// The Hamiltonian a `claim … : Hermitian` declared, if any.
    pub hamiltonian: Option<SmolStr>,
    /// Named theory maps, including those lowered to core operators or expansion items.
    pub morphisms: std::collections::BTreeMap<SmolStr, TheoryMorphism>,
    /// Quadratic momentum-space operators, keyed by the defined name.
    pub band_structures: std::collections::BTreeMap<SmolStr, BandStructure>,
    pub real_space_hoppings: std::collections::BTreeMap<SmolStr, RealSpaceHamiltonian>,
    pub items: Arena<Item>,
    pub exprs: Arena<Expr>,
    pub types: TypeTable,
    pub spans: SpanMap,
    pub interner: TypeInterner,
    pub symbols: SymbolTable,
    /// `Cons(H)` per checked Hamiltonian: which rows of each stabilizer family commute with
    /// every term.
    pub conserved: Vec<ConservedSummary>,
    /// Boundary condensations proven by `T-Bdy`: `(boundary, condensed anyons)`.
    pub condensates: Vec<(SmolStr, Vec<SmolStr>)>,
    /// Every condensation `T-Bdy` verified: `(Hamiltonian, boundary, condensed anyons)`.
    pub verified_condensates: Vec<(SmolStr, SmolStr, Vec<SmolStr>)>,
    /// Model types of the definitions built from high-level constructions.
    pub models: Vec<crate::expand_model::ModelInfo>,
    /// The high-level constructions of the source with their microscopic expansions.
    pub constructs: Vec<crate::expand_model::Construct>,
    /// Topological orders defined by `condense … in …` and `⊠`.
    pub topo_defs: Vec<crate::expand_model::TopoDef>,
    pub modular_orders:
        std::collections::BTreeMap<SmolStr, weyl_types::modular_order::ModularOrder>,
    /// The core program the constructions expand to, when the source uses any.
    pub expanded_source: Option<String>,
    /// The statements other than definitions and claims in which a high-level construction
    /// is written.
    pub stray_constructions: Vec<Span>,
    /// Every unknown of a ribbon algebra named outside the equations of a `solve`, with
    /// the statement that names it.
    pub misplaced_unknowns: Vec<(SmolStr, Span)>,
    /// Lattice geometry produced by structure expansion.
    pub lattice: crate::lattice::Lattice,
    /// Per-region templates of every indexed operator family.
    pub families: Vec<FamilyTemplates>,
    /// Anyon-labelled stabilizer catalog on the reference strip, with proven condensates.
    pub catalog: weyl_types::StabilizerCatalog,
    /// Fermion cluster models built for `expand … ≔ SW of H around H₀`.
    pub sw_models: Vec<crate::sir::FermiSwModel>,
}

/// An indexed operator family (`A_v`, `B_p`, `P_i`) reduced to one template per region class.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyTemplates {
    /// Full name as written in the definition (`A_v`).
    pub name: SmolStr,
    /// Base name as referenced in expressions (`A`).
    pub base: SmolStr,
    pub templates: std::collections::BTreeMap<weyl_types::RegionClassId, weyl_types::PauliGrade>,
    pub y_domain: weyl_types::YDomain,
}

/// One stabilizer family's entry in `Cons(H)`, on the reference strip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConservedSummary {
    pub hamiltonian: SmolStr,
    pub family: SmolStr,
    pub conserved_rows: Vec<i32>,
    /// Rows a term demonstrably breaks (see `broken_by`).
    pub broken_rows: Vec<i32>,
    /// Rows neither shown conserved nor demonstrably broken (see `undecided_by`).
    #[serde(default)]
    pub undecided_rows: Vec<i32>,
    /// `(row, term)` pairs that break the family.
    pub broken_by: Vec<(i32, SmolStr)>,
    /// `(row, term)` pairs whose term has undecided grade, so the row is not claimed conserved.
    #[serde(default)]
    pub undecided_by: Vec<(i32, SmolStr)>,
}

impl HirModule {
    /// The body of the definition `name`.
    pub fn define_body(&self, name: &str) -> Option<ExprId> {
        self.items.iter().find_map(|(_, item)| match item {
            Item::Define(d) if d.name == name => Some(d.body),
            _ => None,
        })
    }

    /// Whether `id` reads a `spin_exchange` coefficient, directly or through definitions:
    /// such a value is computed, and a claim on it decided, by the `sw.observables` pass.
    pub fn depends_on_spin_exchange(&self, id: ExprId) -> bool {
        self.depends_on_spin_exchange_at(id, 0)
    }

    fn depends_on_spin_exchange_at(&self, id: ExprId, depth: usize) -> bool {
        if depth > 96 {
            return false;
        }
        let go = |id| self.depends_on_spin_exchange_at(id, depth + 1);
        match &self.exprs[id] {
            Expr::Call { callee, args } => callee == "spin_exchange" || args.iter().any(|a| go(*a)),
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                self.define_body(name).is_some_and(go)
            }
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                go(*a) || go(*b)
            }
            Expr::Neg(a)
            | Expr::Adjoint(a)
            | Expr::Pow { base: a, .. }
            | Expr::Sum { body: a, .. }
            | Expr::Prod { body: a, .. }
            | Expr::Act { on: a, .. } => go(*a),
            Expr::Comm { lhs, rhs, .. } => go(*lhs) || go(*rhs),
            Expr::Braket { op, .. } => op.is_some_and(go),
            Expr::Scale(s, a) => {
                go(*a)
                    || match s {
                        ScalarExpr::Expr(e) => go(*e),
                        ScalarExpr::Var(n) => self.define_body(n).is_some_and(go),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Human-readable dump of the HIR module (`weylc dump-ir --emit hir`).
    pub fn dump(&self) -> String {
        let mut out = String::new();
        if let Some(title) = &self.model_title {
            let _ = writeln!(out, "HirModule: {title}");
        } else {
            let _ = writeln!(out, "HirModule:");
        }
        for (id, item) in self.items.iter() {
            let ty_str = self
                .types
                .get_item(id)
                .map(|t| format!("  :: {}", t.explain(&self.interner)))
                .unwrap_or_default();
            let _ = writeln!(out, "  [{id:?}] {}{ty_str}", format_item(item, self));
        }
        out
    }
}

/// All 11 top-level HIR item variants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Item {
    Units(UnitsDecl),
    Given(GivenDecl),
    Define(DefineDecl),
    Claim(ClaimDecl),
    Check(CheckDecl),
    Require(RequireDecl),
    Expand(ExpandDecl),
    Solve(SolveDecl),
    Estimate(EstimateDecl),
    Compare(CompareDecl),
    Theorem(TheoremDecl),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitsDecl {
    /// The quantities set to one.
    pub names: Vec<SmolStr>,
}

/// A state, set of states, or functional on states built from a Hamiltonian-context
/// term. Operands are references into the module: an expression, or the name of a
/// declared sector or state. Its type (`Ty::State`/`States`/`Functional`) records
/// the refinement: invariance group, the Hamiltonian it is stationary for, sector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateExpr {
    /// `moment_cone of H in sector S`: states stationary under H in sector S.
    MomentCone {
        hamiltonian: ExprId,
        sector: SmolStr,
    },
    /// `response of J to F in ρ`: a linear-response functional of the state ρ.
    Response {
        observable: ExprId,
        field: ExprId,
        state: SmolStr,
    },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FourierDirection {
    ToMomentum,
    ToReal,
}

/// A theory morphism with a premise and an error contract (the family of `dual`,
/// `gauge` and the Schrieffer–Wolff `expand`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TheoryMorphism {
    Fourier {
        source: SmolStr,
        direction: FourierDirection,
    },
    /// `scaling_limit of M [by theorem T]`: lattice critical point → continuum CFT.
    ScalingLimit {
        model: SmolStr,
        theorem: Option<SmolStr>,
    },
    Gauge {
        group: SmolStr,
        model: SmolStr,
    },
    Dual {
        model: SmolStr,
        duality: SmolStr,
    },
    SchriefferWolff {
        target: ExprId,
        around: ExprId,
        trunc: Trunc,
        alt_trunc: Option<Trunc>,
        sector: Option<SmolStr>,
    },
}

impl TheoryMorphism {
    /// The input symbol name when this morphism acts directly on a named source.
    /// Returns `None` for `SchriefferWolff`, whose `target` is an arbitrary `ExprId`.
    pub fn source_name(&self) -> Option<&str> {
        match self {
            Self::Fourier { source, .. } => Some(source),
            Self::Gauge { model, .. }
            | Self::Dual { model, .. }
            | Self::ScalingLimit { model, .. } => Some(model),
            Self::SchriefferWolff { .. } => None,
        }
    }

    /// Transport the input grade and add the error introduced by this map.
    /// Verification discharges the cited scaling theorem's contribution only.
    pub fn error_contract(&self, input_err: &Err, verified: bool) -> Err {
        let mut err = input_err.clone();
        match self {
            Self::ScalingLimit { theorem, .. } if theorem.is_none() || !verified => {
                err.epi = err.epi.join(&EpiKind::from_source(
                    EpiSource::ScalingLimit,
                    EpiMethod::ConservativeBound,
                ));
            }
            Self::SchriefferWolff { trunc, .. } => err.trunc = err.trunc.join(trunc),
            _ => {}
        }
        err
    }
}

/// Which cells of a lattice a set names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CellSet {
    Sites,
    Vertices,
    Edges,
    Plaquettes,
    Cells,
    /// The Brillouin zone `BZ(Λ)`.
    Zone,
}

/// `vertices(Λ)`, `edges(∂Λ)`, `BZ(Λ)`, or a lattice by its name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SiteSet {
    pub cells: Option<CellSet>,
    pub lattice: SmolStr,
}

impl SiteSet {
    pub fn new(cells: CellSet, lattice: impl Into<SmolStr>) -> Self {
        Self {
            cells: Some(cells),
            lattice: lattice.into(),
        }
    }

    /// The lattice whose vertices the set is, or the set itself as written when it is
    /// another kind of cell: fields on `edges(Λ)` and on `Λ` have different hosts.
    pub fn host(&self) -> SmolStr {
        self.site_host()
            .map_or_else(|| SmolStr::new(self.to_string()), SmolStr::new)
    }

    /// The lattice whose sites these are: `Λ`, `sites(Λ)` and `vertices(Λ)` name the
    /// sites of `Λ`; its edges, plaquettes and Brillouin zone are other sets.
    pub fn site_host(&self) -> Option<&str> {
        matches!(self.cells, None | Some(CellSet::Sites | CellSet::Vertices))
            .then_some(self.lattice.as_str())
    }
}

impl std::fmt::Display for SiteSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cells = match self.cells {
            None => return write!(f, "{}", self.lattice),
            Some(CellSet::Sites) => "sites",
            Some(CellSet::Vertices) => "vertices",
            Some(CellSet::Edges) => "edges",
            Some(CellSet::Plaquettes) => "plaquettes",
            Some(CellSet::Cells) => "cells",
            Some(CellSet::Zone) => "BZ",
        };
        write!(f, "{cells}({})", self.lattice)
    }
}

/// The unit cell of a two-dimensional lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatticeCell {
    Square,
    Honeycomb,
    Triangular,
}

/// The surface a lattice is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatticeSurface {
    Torus,
    Cylinder,
    Strip,
    Plane,
    HalfPlane,
}

/// The outline of a finite cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClusterShape {
    Chain,
    Ring,
    Dimer,
    Trimer,
    Tetramer,
    /// A patch of a two-dimensional lattice.
    Patch,
    /// A patch periodic along its first direction.
    Cylinder,
    /// A patch periodic along both directions.
    Torus,
    /// A patch open along both directions.
    Strip,
}

/// How far a lattice reaches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatticeGeometry {
    /// A lattice on a surface: `square lattice on a cylinder (circumference L, height W)`.
    Extended {
        surface: Option<LatticeSurface>,
        circumference: Option<Extent>,
        height: Option<Extent>,
        width: Option<Extent>,
        length: Option<Extent>,
        /// `(L by M)`.
        size: Option<(Extent, Extent)>,
    },
    /// A finite cluster: `open chain of 4 sites`, `periodic triangular cluster of 3×3 sites`.
    Cluster {
        /// `open` (`Some(false)`) or `periodic` (`Some(true)`), if written.
        periodic: Option<bool>,
        shape: ClusterShape,
        size: Option<(Extent, Option<Extent>)>,
        /// Whether the size counts unit cells rather than sites.
        in_cells: bool,
    },
}

/// `lattice constant a : length`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatticeConstant {
    pub name: SmolStr,
    pub strict: Option<weyl_types::StrictIndices>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatticeSpec {
    pub oriented: bool,
    /// The unit cell; a chain has none.
    pub cell: Option<LatticeCell>,
    pub geometry: LatticeGeometry,
    /// The primitive vectors of `with basis (a₁, a₂)`, if written.
    pub basis: Option<Vec<SmolStr>>,
    pub constant: Option<LatticeConstant>,
}

impl LatticeSpec {
    /// Whether the lattice may close on itself: anything not declared open, or declared
    /// periodic in some direction.
    pub fn may_close(&self) -> bool {
        match &self.geometry {
            LatticeGeometry::Extended { .. } => true,
            LatticeGeometry::Cluster {
                periodic, shape, ..
            } => {
                *periodic != Some(false)
                    || matches!(
                        shape,
                        ClusterShape::Ring | ClusterShape::Cylinder | ClusterShape::Torus
                    )
            }
        }
    }
}

fn cell_word(cell: LatticeCell) -> &'static str {
    match cell {
        LatticeCell::Square => "square",
        LatticeCell::Honeycomb => "honeycomb",
        LatticeCell::Triangular => "triangular",
    }
}

impl std::fmt::Display for LatticeSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.oriented {
            write!(f, "oriented ")?;
        }
        match &self.geometry {
            LatticeGeometry::Extended {
                surface,
                circumference,
                height,
                width,
                length,
                size,
            } => {
                let cell = self.cell.map_or("square", cell_word);
                write!(f, "{cell} lattice")?;
                match surface {
                    Some(LatticeSurface::Torus) => write!(f, " on a torus")?,
                    Some(LatticeSurface::Cylinder) => write!(f, " on a cylinder")?,
                    Some(LatticeSurface::Strip) => write!(f, " on a strip")?,
                    Some(LatticeSurface::Plane) => write!(f, " on a plane")?,
                    Some(LatticeSurface::HalfPlane) => write!(f, " on a half-plane")?,
                    None => {}
                }
                let mut params = Vec::new();
                if let Some(c) = circumference {
                    params.push(format!("circumference {c}"));
                }
                if let Some(h) = height {
                    params.push(format!("height {h}"));
                }
                if let Some(w) = width {
                    params.push(format!("width {w}"));
                }
                if let Some(l) = length {
                    params.push(format!("length {l}"));
                }
                if let Some((l, m)) = size {
                    params.push(format!("{l} by {m}"));
                }
                if let Some(constant) = &self.constant {
                    params.push(format!("lattice constant {}", constant.name));
                }
                if !params.is_empty() {
                    write!(f, " ({})", params.join(", "))?;
                }
            }
            LatticeGeometry::Cluster {
                periodic,
                shape,
                size,
                in_cells,
            } => {
                match periodic {
                    Some(true) => write!(f, "periodic ")?,
                    Some(false) => write!(f, "open ")?,
                    None => {}
                }
                if let Some(cell) = self.cell {
                    write!(f, "{} ", cell_word(cell))?;
                }
                let shape = match shape {
                    ClusterShape::Chain => "chain",
                    ClusterShape::Ring => "ring",
                    ClusterShape::Dimer => "dimer",
                    ClusterShape::Trimer => "trimer",
                    ClusterShape::Tetramer => "tetramer",
                    ClusterShape::Patch => "cluster",
                    ClusterShape::Cylinder => "cylinder",
                    ClusterShape::Torus => "torus",
                    ClusterShape::Strip => "strip",
                };
                write!(f, "{shape}")?;
                let unit = if *in_cells { "cells" } else { "sites" };
                match size {
                    Some((x, Some(y))) => write!(f, " of {x}×{y} {unit}")?,
                    Some((n, None)) => write!(f, " of {n} {unit}")?,
                    None => {}
                }
            }
        }
        if let Some(basis) = &self.basis {
            write!(f, " with basis ({})", basis.join(", "))?;
        }
        Ok(())
    }
}

/// Where the uncertainty of a declared quantity comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UncertaintySource {
    /// `from neural potential M`.
    NeuralPotential(String),
    /// `from instrument`, `from measurement`.
    External(String),
}

/// `± σ [from SOURCE]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uncertainty {
    pub spread: SmolStr,
    pub source: Option<UncertaintySource>,
}

/// `[z-spin conductivity,] response of J to F in ρ [, T-odd part]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseSpec {
    pub observable: SmolStr,
    pub field: SmolStr,
    pub state: SmolStr,
    pub part: weyl_types::ResponsePart,
}

impl std::fmt::Display for ResponseSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "response of {} to {} in {}",
            self.observable, self.field, self.state
        )?;
        match self.part {
            weyl_types::ResponsePart::TOdd => write!(f, ", T-odd part"),
            weyl_types::ResponsePart::TEven => write!(f, ", T-even part"),
            weyl_types::ResponsePart::Full => Ok(()),
        }
    }
}

/// One way to detect an anyon: an operator family and the value it takes on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Detector {
    pub family: SmolStr,
    /// The value as written (`−1`), if one is.
    pub value: Option<SmolStr>,
}

/// `e ↔ A_v = −1 or P_j = −1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Excitation {
    pub anyon: SmolStr,
    pub detectors: Vec<Detector>,
}

impl Excitation {
    /// The detectors as written: `A_v = −1 or P_j = −1`.
    pub fn detectors_text(&self) -> String {
        self.detectors
            .iter()
            .map(|d| match &d.value {
                Some(value) => format!("{} = {value}", d.family),
                None => d.family.to_string(),
            })
            .collect::<Vec<_>>()
            .join(" or ")
    }
}

/// `F[a, b, c, d, e, f] = r`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FSymbolEntry {
    pub labels: Vec<SmolStr>,
    pub value: Rational,
}

/// The category a `fusion category` declaration names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FusionCategoryExpr {
    Fibonacci,
    /// `Vec(G)`, by the factors of `G`.
    Pointed(Vec<SmolStr>),
    /// Another declared category.
    Named(SmolStr),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GivenIdentity {
    /// A carrier declared directly: a covariant object, a state, or a functional.
    Carrier(weyl_types::Ty),
    /// An operator known only by name (`O : operator`).
    Operator,
    /// A symmetry sector (`S : sector`).
    Sector,
    /// External correlator family of a lattice model or critical point.
    LatticeModel {
        family: Option<SmolStr>,
    },
    /// Response operands resolve after physical indices and operators are available.
    Response(ResponseSpec),
    /// A tensor quantity the selection rules speak about (`σ : conductivity in ρ`),
    /// by its physical name.
    TensorQuantity {
        label: SmolStr,
        state: Option<SmolStr>,
        part: weyl_types::ResponsePart,
    },
    /// A physical observable by its name (`J : electric current`).
    Observable {
        label: SmolStr,
    },
    Lattice(LatticeSpec),
    Boundary {
        host: SmolStr,
        termination: BoundaryTermination,
        dangling_edge_prefix: Option<SmolStr>,
        /// The cell index written on the dangling edges (`i` of `d_i`).
        dangling_cell_index: Option<SmolStr>,
        /// `at y = 0`: the coordinate and its value.
        position: Option<(Axis, Extent)>,
    },
    /// Fermion modes `c_i`, `c†_i` (`c : fermion on vertices(Λ)`).
    FermionField {
        on_sites: SiteSet,
    },
    /// Boson modes `a_i`, `a†_i` (`a : boson on vertices(Λ)`).
    BosonField {
        on_sites: SiteSet,
    },
    /// Majorana modes `γ_i = γ†_i` (`γ : Majorana on vertices(Λ)`).
    MajoranaField {
        on_sites: SiteSet,
    },
    /// Spin-`S` operators `Sᵃ_i` (`a = x, y, z, +, −`) for `S ≥ 1`
    /// (`S : spin-1 on vertices(Λ)`); spin-½ fields are qubits.
    SpinField {
        on_sites: SiteSet,
        /// `2S`.
        two_s: u16,
        /// Physical identity of the field (axial, 𝒯-odd, 𝒫-even unless declared).
        identity: Option<weyl_types::StrictIndices>,
    },
    /// ℤ_N parafermions `χ_i`, `χ_j χ_k = ω χ_k χ_j` (`χ : ℤ_3 parafermion on vertices(Λ)`).
    ParafermionField {
        on_sites: SiteSet,
        n: u32,
    },
    QubitField {
        on_sites: SiteSet,
        /// Physical identity of the field (e.g. a spin: axial, 𝒯-odd, 𝒫-even), if declared.
        identity: Option<weyl_types::StrictIndices>,
    },
    /// A scalar or vector quantity with declared strict indices (`t : energy`).
    Physical {
        strict: weyl_types::StrictIndices,
        uncertainty: Option<Uncertainty>,
    },
    /// A symmetry group (`𝒢 : symmetry group with inversion, time reversal`).
    Symmetry(weyl_types::SymmetrySpec),
    /// A signature-registered strict index (`valley : strict index ℤ₂`): a superselection
    /// label that adds on multiplication and must match across addition.
    StrictIndex {
        kind: weyl_types::IndexKind,
    },
    /// A new base dimension (`Θ : base dimension`), extending `ℤᵏ`.
    BaseDimension {
        slot: usize,
    },
    PositiveInteger,
    Integer,
    RealNumber,
    SmallParameter,
    /// `topological order D(ℤ₂ × ℤ₂) with e ↔ A_v = −1`.
    TopoOrder {
        /// The factors of the gauge group written inside `D(…)`.
        group: Vec<SmolStr>,
        excitations: Vec<Excitation>,
    },
    /// `G : finite group`, or the instance `G : finite group = ℤ₂ × ℤ₂` by its factors.
    FiniteGroup {
        instance: Option<Vec<SmolStr>>,
    },
    /// `K : subgroup of G`.
    Subgroup {
        of: SmolStr,
    },
    /// `𝒞 : fusion category Fibonacci`, `Vec(G)`, with the declared F-symbols.
    FusionCategory {
        category: FusionCategoryExpr,
        f_symbols: Vec<FSymbolEntry>,
    },
    /// `|g⟩ : basis of ℂ[G] on edges(Λ) for g ∈ G`.
    EdgeBasis {
        group: SmolStr,
        on_sites: SiteSet,
        index: Option<SmolStr>,
    },
    /// `q : Qudit<G> on edges(Λ)`.
    Qudit {
        group: SmolStr,
        on_sites: Option<SiteSet>,
    },
    /// `s : StringNet<𝒞> on edges(Λ)`.
    StringNet {
        category: SmolStr,
        on_sites: SiteSet,
    },
    /// `c : unknown coefficients of Ribbon(G)`.
    RibbonCoefficients {
        group: SmolStr,
        /// The product multiplies ribbons at their endpoints rather than at a fixed site.
        endpoint: bool,
    },
    /// A description that matches no production; it has been reported.
    Unrecognized,
}

impl HirModule {
    /// Every item in source order, with the span of its statement.
    pub fn statements(&self) -> impl Iterator<Item = (&Item, Span)> {
        self.items_in_order().map(|(_, item, span)| (item, span))
    }

    /// [`Self::statements`] with the id of each.
    pub fn items_in_order(&self) -> impl Iterator<Item = (ItemId, &Item, Span)> {
        self.items
            .iter()
            .filter_map(|(id, item)| Some((id, item, self.spans.items.get(&id).copied()?)))
    }

    /// The `given` declarations in source order, each with the span of its statement.
    pub fn givens(&self) -> impl Iterator<Item = (&GivenDecl, Span)> {
        self.items.iter().filter_map(|(id, item)| match item {
            Item::Given(decl) => Some((decl, self.spans.items.get(&id).copied()?)),
            _ => None,
        })
    }
}

impl Item {
    /// What a statement of this kind is called in a message.
    pub fn noun(&self) -> &'static str {
        match self {
            Self::Units(_) => "a `units` statement",
            Self::Given(_) => "a `given` declaration",
            Self::Define(_) => "a definition",
            Self::Claim(_) => "a claim",
            Self::Check(_) => "a `check` statement",
            Self::Require(_) => "a `require` statement",
            Self::Expand(_) => "an `expand` statement",
            Self::Solve(_) => "a `solve` statement",
            Self::Estimate(_) => "an `estimate` statement",
            Self::Compare(_) => "a `compare` statement",
            Self::Theorem(_) => "a theorem",
        }
    }
}

impl GivenIdentity {
    /// What a declaration of this kind is called in a message.
    pub fn noun(&self) -> &'static str {
        match self {
            Self::Carrier(_) => "a carrier",
            Self::Operator => "an operator",
            Self::Sector => "a sector",
            Self::LatticeModel { .. } => "a lattice model",
            Self::Response(_) => "a response",
            Self::TensorQuantity { .. } => "a tensor quantity",
            Self::Observable { .. } => "an observable",
            Self::Lattice(_) => "a lattice",
            Self::Boundary { .. } => "a boundary",
            Self::FermionField { .. } => "a fermion field",
            Self::BosonField { .. } => "a boson field",
            Self::MajoranaField { .. } => "a Majorana field",
            Self::SpinField { .. } => "a spin field",
            Self::ParafermionField { .. } => "a parafermion field",
            Self::QubitField { .. } => "a qubit field",
            Self::Physical { .. } => "a physical quantity",
            Self::Symmetry(_) => "a symmetry",
            Self::StrictIndex { .. } => "a strict index",
            Self::BaseDimension { .. } => "a base dimension",
            Self::PositiveInteger => "a positive integer",
            Self::Integer => "an integer",
            Self::RealNumber => "a real number",
            Self::SmallParameter => "a small parameter",
            Self::TopoOrder { .. } => "a topological order",
            Self::FiniteGroup { .. } => "a finite group",
            Self::Subgroup { .. } => "a subgroup",
            Self::FusionCategory { .. } => "a fusion category",
            Self::EdgeBasis { .. } => "an edge basis",
            Self::Qudit { .. } => "a qudit space",
            Self::StringNet { .. } => "a string-net space",
            Self::RibbonCoefficients { .. } => "ribbon coefficients",
            Self::Unrecognized => "an unrecognized declaration",
        }
    }

    /// The gauge group of a topological order as one name: `ℤ₂×ℤ₂`.
    pub fn topo_group_name(group: &[SmolStr]) -> SmolStr {
        if group.is_empty() {
            SmolStr::new("G")
        } else {
            SmolStr::new(group.join("×"))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GivenDecl {
    pub names: Vec<SmolStr>,
    pub kind: Kind,
    pub identity: GivenIdentity,
}

/// `H³(G, U(1))`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CohomologyGroup {
    pub degree: i32,
    /// The factors of the group: `ℤ₂ × ℤ₂` is `[ℤ₂, ℤ₂]`.
    pub group: Vec<SmolStr>,
}

impl CohomologyGroup {
    /// The group as one name: `ℤ₂×ℤ₂`.
    pub fn group_name(&self) -> String {
        self.group.join("×")
    }
}

/// What a definition gives its names, as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DefinitionForm {
    Expression(Term),
    /// `projector onto holonomy(∂p) = 1`.
    Projector {
        onto: Term,
        value: Term,
    },
    /// `one-particle dispersion of H_eff`.
    Dispersion {
        of: SmolStr,
    },
    /// `generator 1 of H³(G, U(1))`.
    Cocycle {
        /// `None` for the trivial class `0 of H³(G, U(1))`.
        generator: Option<SmolStr>,
        cohomology: CohomologyGroup,
    },
    /// `trivialization of ω on K`.
    Trivialization {
        cocycle: SmolStr,
        on: SmolStr,
    },
    /// `LUCircuit([H(0)]; [CNOT(0, 1)])`: the gates of each layer.
    Circuit {
        layers: Vec<Vec<Term>>,
    },
}

/// What stands between two operands of a construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Link {
    MapsTo,
    Comma,
}

/// How an operand is put together, as far as a high-level construction looks into it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperandShape {
    /// `gauge G in M`, `duality g ↦ g′, h ↦ h′`: the head word, and what separates the
    /// operands.
    Construction {
        head: SmolStr,
        links: Vec<Link>,
    },
    Paren,
    Signed {
        negative: bool,
    },
    /// `None` where the operator is not one of a term.
    Binary(Option<Operator>),
    Juxtaposed,
    Name,
    Sum,
    Other,
}

/// An expression of a definition or claim where it was written: its text, its place, and
/// the expressions written directly inside it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Operand {
    /// The text without the surrounding blanks and comments.
    pub text: String,
    pub span: Span,
    pub shape: OperandShape,
    pub parts: Vec<Operand>,
    /// The tokens written directly in it, in order.
    pub words: Vec<SmolStr>,
}

impl Operand {
    /// Whether a high-level construction is written here or inside.
    pub fn has_construction(&self) -> bool {
        self.contains(&|operand| matches!(operand.shape, OperandShape::Construction { .. }))
    }

    /// Whether this operand or one written inside it satisfies `found`.
    pub fn contains(&self, found: &impl Fn(&Operand) -> bool) -> bool {
        found(self) || self.parts.iter().any(|part| part.contains(found))
    }

    /// The operand inside redundant parentheses.
    pub fn unparenthesized(&self) -> &Operand {
        match (&self.shape, self.parts.as_slice()) {
            (OperandShape::Paren, [inner]) => inner.unparenthesized(),
            _ => self,
        }
    }
}

/// The first name and the expression of `A ≔ BODY`, where they were written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenDefinition {
    pub head: SmolStr,
    pub body: Operand,
}

/// `for v ∈ vertices(Λ)`, `for σ ∈ {↑, ↓}`: the index of a family and what it ranges over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyIndex {
    pub var: SmolStr,
    /// `None` for a set of labels.
    pub cells: Option<SiteSet>,
    pub labels: Vec<SmolStr>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefineDecl {
    pub name: SmolStr,
    pub index_param: Option<SmolStr>,
    pub domain: Option<DomainExpr>,
    pub is_function: bool,
    pub fn_params: Vec<SmolStr>,
    pub body: ExprId,
    /// The names defined, as written: `A_v^g`, `ω(k)`, or `A, O`.
    pub heads: Vec<Term>,
    pub form: DefinitionForm,
    pub family: Option<FamilyIndex>,
    /// `None` unless the body is an expression.
    pub written: Option<WrittenDefinition>,
}

/// One property of a property claim.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Property {
    Hermitian,
    AntiHermitian,
    Hamiltonian,
    Local,
    Exact,
    Unitary,
    Projector,
    GInjective,
    Allowed,
    Forbidden,
    /// `invariant under 𝒢`.
    InvariantUnder(SmolStr),
    /// `depth 2 unitary`.
    DepthUnitary(u32),
    /// A word that names no property.
    Unknown(SmolStr),
}

impl Property {
    /// The property a word names, in any capitalization.
    pub fn named(word: &str) -> Self {
        match word.to_lowercase().as_str() {
            "hermitian" => Self::Hermitian,
            "anti-hermitian" | "antihermitian" => Self::AntiHermitian,
            "hamiltonian" => Self::Hamiltonian,
            "local" => Self::Local,
            "exact" => Self::Exact,
            "unitary" => Self::Unitary,
            "projector" => Self::Projector,
            "g-injective" => Self::GInjective,
            "allowed" => Self::Allowed,
            "forbidden" => Self::Forbidden,
            _ => Self::Unknown(SmolStr::new(word)),
        }
    }
}

impl CohomologyGroup {
    /// `H³(G, U(1))` as written.
    pub fn written(&self) -> Term {
        let name = |text: &str| Term::Name(SmolStr::new(text));
        Term::Apply {
            head: Box::new(Term::Scripted {
                base: Box::new(name("H")),
                scripts: vec![Script::Sup(vec![Term::Number(SmolStr::new(
                    self.degree.to_string(),
                ))])],
            }),
            square: false,
            args: vec![
                name(&self.group_name()),
                Term::Apply {
                    head: Box::new(name("U")),
                    square: false,
                    args: vec![Term::Number(SmolStr::new("1"))],
                },
            ],
        }
    }
}

impl DefinitionForm {
    /// The right-hand side of the definition as written.
    pub fn written(&self) -> Term {
        let word = |text: &str| Term::Word(SmolStr::new(text));
        let name = |text: &SmolStr| Term::Name(text.clone());
        match self {
            Self::Expression(term) => term.clone(),
            Self::Projector { onto, value } => Term::Construction(vec![
                word("projector"),
                word("onto"),
                onto.clone(),
                word("="),
                value.clone(),
            ]),
            Self::Dispersion { of } => Term::Construction(vec![
                word("one-particle"),
                word("dispersion"),
                word("of"),
                name(of),
            ]),
            Self::Cocycle {
                generator,
                cohomology,
            } => {
                let mut parts = match generator {
                    Some(index) => vec![word("generator"), Term::Number(index.clone())],
                    None => vec![Term::Number(SmolStr::new("0"))],
                };
                parts.extend([word("of"), cohomology.written()]);
                Term::Construction(parts)
            }
            Self::Trivialization { cocycle, on } => Term::Construction(vec![
                word("trivialization"),
                word("of"),
                name(cocycle),
                word("on"),
                name(on),
            ]),
            Self::Circuit { layers } => Term::Apply {
                head: Box::new(Term::Name(SmolStr::new("LUCircuit"))),
                square: false,
                args: layers
                    .iter()
                    .map(|gates| Term::Bracket {
                        args: gates.clone(),
                        anti: false,
                    })
                    .collect(),
            },
        }
    }
}

impl std::fmt::Display for Property {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hermitian => f.write_str("Hermitian"),
            Self::AntiHermitian => f.write_str("anti-Hermitian"),
            Self::Hamiltonian => f.write_str("Hamiltonian"),
            Self::Local => f.write_str("local"),
            Self::Exact => f.write_str("exact"),
            Self::Unitary => f.write_str("unitary"),
            Self::Projector => f.write_str("projector"),
            Self::GInjective => f.write_str("G-injective"),
            Self::Allowed => f.write_str("allowed"),
            Self::Forbidden => f.write_str("forbidden"),
            Self::InvariantUnder(group) => write!(f, "invariant under {group}"),
            Self::DepthUnitary(depth) => write!(f, "depth {depth} unitary"),
            Self::Unknown(word) => f.write_str(word),
        }
    }
}

/// Where a condensation is claimed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CondensationPlace {
    /// `at x = 0, κ₁ = 0 [in K]`.
    Point {
        point: Vec<(SmolStr, PointValue)>,
        within: Option<SmolStr>,
    },
    /// `at fixed point of K`.
    FixedPoint(SmolStr),
}

/// Both signs, or one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocusSign {
    Plus,
    Minus,
    Both,
}

/// What a momentum component is set to on a locus.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocusValue {
    /// `0`.
    Number(SmolStr),
    /// `k_y`, `π`, `π/c`.
    Name {
        name: SmolStr,
        over: Option<SmolStr>,
    },
}

/// `k_x = ± k_y`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Locus {
    pub component: SmolStr,
    pub sign: Option<LocusSign>,
    pub value: LocusValue,
    /// The locus as written.
    pub text: String,
}

/// One clause of a claim. Expressions the Hamiltonian elaborator checks are held by
/// their `ExprId`; every other expression is held as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimKind {
    /// `A_v, B_p : Hermitian, local`.
    Property {
        targets: Vec<Term>,
        properties: Vec<Property>,
    },
    /// `LHS = RHS`, `LHS ≈ RHS`.
    Equation {
        lhs: Term,
        rhs: Term,
        approx: bool,
        /// `within 3σ`: the number of standard deviations the two sides may differ by.
        tolerance: Option<u32>,
        /// The two sides as elaborated expressions, once the claim is checked.
        exprs: Option<(ExprId, ExprId)>,
    },
    /// `σ_xx = σ_yy`: a linear relation among the components of a tensor, decided by
    /// the symmetry of the state it is taken in.
    Vanishing { lhs: Term, rhs: Term },
    /// `ω ~ ω′`.
    Cohomologous { lhs: Term, rhs: Term },
    /// `∂Λ condenses {1, e} at x = 0`.
    Condenses {
        boundary: Term,
        condensate: Term,
        lagrangian_of: Option<SmolStr>,
        place: Option<CondensationPlace>,
        under: Option<SmolStr>,
    },
    /// `H conserves N, Sᶻ`.
    Conserves { target: Term, charges: Vec<SmolStr> },
    /// `all terms of H commute`.
    Commutation { of: SmolStr, under: Option<SmolStr> },
    /// `dim ground space of H = 4`.
    GroundSpace { of: SmolStr, dimension: Term },
    /// `dim ground space on a cylinder with boundaries K, K′ = …`.
    CylinderSpace {
        boundaries: [SmolStr; 2],
        dimension: Term,
        under: Option<SmolStr>,
    },
    /// `boundary K admissible for D^ω(ℤ₂)`.
    Admissibility { boundary: SmolStr, phase: Term },
    /// `class of MPO(𝒞) in H³(G, U(1)) = [1]`.
    Class {
        of: Term,
        cohomology: CohomologyGroup,
        class: Vec<SmolStr>,
    },
    /// `cylinder degeneracy of A with boundaries K, K′ = 3`.
    Degeneracy {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    /// `double coset rank of A with boundaries K, K′ = 1`.
    CosetRank {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    /// `PEPS(𝒞) is ground state of LevinWen(𝒞, Λ)`.
    GroundState { state: Term, of: Term },
    /// `O[τ] pulls through A`.
    PullThrough { operator: Term, tensor: SmolStr },
    /// `D(ℤ₂) ≁_LU D^ω(ℤ₂)`.
    Inequivalence { lhs: Term, rhs: Term },
    /// `g ↦ A_v^g : representation of G`.
    Representation {
        element: SmolStr,
        family: Term,
        group: Vec<SmolStr>,
    },
    /// `Δ : B₁g [at M] of 4/mmm`.
    Irrep {
        target: Term,
        label: SmolStr,
        point: Option<Term>,
        group: SmolStr,
    },
    /// `Δ(k) = 0 on k_x = ± k_y`.
    Node {
        target: Term,
        value: Term,
        locus: Locus,
    },
}

impl std::fmt::Display for CondensationPlace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Point { point, within } => {
                let pinned: Vec<String> = point
                    .iter()
                    .map(|(name, value)| format!("{name} = {value}"))
                    .collect();
                write!(f, "at {}", pinned.join(", "))?;
                match within {
                    Some(phase) => write!(f, " in {phase}"),
                    None => Ok(()),
                }
            }
            Self::FixedPoint(of) => write!(f, "at fixed point of {of}"),
        }
    }
}

impl std::fmt::Display for ClaimKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let under = |f: &mut std::fmt::Formatter<'_>, under: &Option<SmolStr>| match under {
            Some(name) => write!(f, " under {name}"),
            None => Ok(()),
        };
        match self {
            Self::Property {
                targets,
                properties,
            } => write!(
                f,
                "{} : {}",
                join_displayed(targets),
                join_displayed(properties)
            ),
            Self::Equation {
                lhs,
                rhs,
                approx,
                tolerance,
                ..
            } => {
                write!(f, "{lhs} {} {rhs}", if *approx { "≈" } else { "=" })?;
                match tolerance {
                    Some(sigmas) => write!(f, " within {sigmas}σ"),
                    None => Ok(()),
                }
            }
            Self::Vanishing { lhs, rhs } => write!(f, "{lhs} = {rhs}"),
            Self::Cohomologous { lhs, rhs } => write!(f, "{lhs} ~ {rhs}"),
            Self::Condenses {
                boundary,
                condensate,
                lagrangian_of,
                place,
                under: hamiltonian,
            } => {
                write!(f, "{boundary} condenses {condensate}")?;
                if let Some(order) = lagrangian_of {
                    write!(f, " : Lagrangian algebra of {order}")?;
                }
                if let Some(place) = place {
                    write!(f, " {place}")?;
                }
                under(f, hamiltonian)
            }
            Self::Conserves { target, charges } => {
                write!(f, "{target} conserves {}", charges.join(" and "))
            }
            Self::Commutation {
                of,
                under: hamiltonian,
            } => {
                write!(f, "all terms of {of} commute")?;
                under(f, hamiltonian)
            }
            Self::GroundSpace { of, dimension } => {
                write!(f, "dim ground space of {of} = {dimension}")
            }
            Self::CylinderSpace {
                boundaries: [a, b],
                dimension,
                under: hamiltonian,
            } => {
                write!(
                    f,
                    "dim ground space on a cylinder with boundaries {a}, {b} = {dimension}"
                )?;
                under(f, hamiltonian)
            }
            Self::Admissibility { boundary, phase } => {
                write!(f, "boundary {boundary} admissible for {phase}")
            }
            Self::Class {
                of,
                cohomology,
                class,
            } => write!(
                f,
                "class of {of} in {} = [{}]",
                cohomology.written(),
                class.join(", ")
            ),
            Self::Degeneracy {
                tensor,
                boundaries: [a, b],
                value,
            } => write!(
                f,
                "cylinder degeneracy of {tensor} with boundaries {a}, {b} = {value}"
            ),
            Self::CosetRank {
                tensor,
                boundaries: [a, b],
                value,
            } => write!(
                f,
                "double coset rank of {tensor} with boundaries {a}, {b} = {value}"
            ),
            Self::GroundState { state, of } => write!(f, "{state} is ground state of {of}"),
            Self::PullThrough { operator, tensor } => {
                write!(f, "{operator} pulls through {tensor}")
            }
            Self::Inequivalence { lhs, rhs } => write!(f, "{lhs} ≁_LU {rhs}"),
            Self::Representation {
                element,
                family,
                group,
            } => write!(
                f,
                "{element} ↦ {family} : representation of {}",
                group.join(" × ")
            ),
            Self::Irrep {
                target,
                label,
                point,
                group,
            } => {
                write!(f, "{target} : {label}")?;
                if let Some(point) = point {
                    write!(f, " at {point}")?;
                }
                write!(f, " of {group}")
            }
            Self::Node {
                target,
                value,
                locus,
            } => write!(f, "{target} = {value} on {}", locus.text),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimDecl {
    pub clauses: Vec<ClaimKind>,
    /// The expressions the claim relates or qualifies, in the order written.
    pub operands: Vec<Operand>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckDecl {
    /// `for G = S₃, K ∈ subgroups(S₃)`: the instances the claims are checked on.
    pub instances: Vec<GroupBinding>,
}

/// What a bound group name ranges over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupRange {
    /// `G = S₃`.
    One(String),
    /// `G ∈ {ℤ₂, S₃}`.
    AnyOf(Vec<String>),
    /// `K ∈ subgroups(S₃)`.
    SubgroupsOf(String),
}

/// `G = S₃`, `G ∈ {ℤ₂, S₃}`, `K ∈ subgroups(S₃)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupBinding {
    pub name: SmolStr,
    pub range: GroupRange,
}

impl GroupBinding {
    /// The finite groups `group` is bound to, in the order written; `None` when the
    /// binding is of another name or of subgroups.
    pub fn groups_of(&self, group: &str) -> Option<&[String]> {
        if self.name != group {
            return None;
        }
        match &self.range {
            GroupRange::One(name) => Some(std::slice::from_ref(name)),
            GroupRange::AnyOf(names) => Some(names),
            GroupRange::SubgroupsOf(_) => None,
        }
    }
}

impl std::fmt::Display for GroupBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.range {
            GroupRange::One(name) => write!(f, "{} = {name}", self.name),
            GroupRange::AnyOf(names) => write!(f, "{} ∈ {{{}}}", self.name, names.join(", ")),
            GroupRange::SubgroupsOf(name) => write!(f, "{} ∈ subgroups({name})", self.name),
        }
    }
}

/// `LHS = RHS` between terms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Equation {
    pub lhs: Term,
    pub rhs: Term,
    /// The equation as written, on one line.
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequireDecl {
    pub kind: RequireKind,
}

/// The two gate forms of `require`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequireKind {
    Known {
        target: SmolStr,
        trunc: Trunc,
    },
    /// `require uncertainty of x_c < 10⁻³ [otherwise …]`: a runtime threshold gate.
    Uncertainty {
        target: SmolStr,
        /// For a Cartesian component `F_x`: the vector `F` and the axis, counted from 0.
        component: Option<(SmolStr, u8)>,
        threshold: Threshold,
        otherwise: Option<Fallback>,
    },
}

/// `2.5 × 10⁻⁴ eV/atom`: the exact value `mantissa · 10^exponent`, in `unit` when one is
/// written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Threshold {
    pub mantissa: Rational,
    pub exponent: i32,
    pub unit: Option<SmolStr>,
}

impl Threshold {
    pub fn value(&self) -> f64 {
        self.mantissa.to_f64() * 10f64.powi(self.exponent)
    }
}

impl std::fmt::Display for Threshold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.exponent, self.mantissa == Rational::one()) {
            (0, _) => write!(f, "{}", self.mantissa)?,
            (e, true) => write!(f, "10^{e}")?,
            (e, false) => write!(f, "{} × 10^{e}", self.mantissa)?,
        }
        match &self.unit {
            Some(unit) => write!(f, " {unit}"),
            None => Ok(()),
        }
    }
}

/// What runs when an uncertainty gate does not hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fallback {
    ExpandHigherOrder,
    ExactSolver,
    Named(SmolStr),
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExpandHigherOrder => f.write_str("expand to higher order"),
            Self::ExactSolver => f.write_str("switch to the exact solver"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

impl std::fmt::Display for RequireKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Known { target, trunc } => write!(f, "{target} known to {trunc}"),
            Self::Uncertainty {
                target,
                threshold,
                otherwise,
                ..
            } => {
                write!(f, "uncertainty of {target} < {threshold}")?;
                match otherwise {
                    Some(fallback) => write!(f, " otherwise {fallback}"),
                    None => Ok(()),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpansionMethod {
    #[serde(rename = "pCUT")]
    Pcut,
    #[serde(rename = "SW")]
    Sw,
}

impl std::fmt::Display for ExpansionMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pcut => "pCUT",
            Self::Sw => "SW",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpansionSector {
    ConservedPlus(Vec<SmolStr>),
    Named(SmolStr),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandDecl {
    pub name: SmolStr,
    pub method: ExpansionMethod,
    pub target: ExprId,
    pub around: ExprId,
    pub primary_trunc: Trunc,
    pub zeroed: Vec<SmolStr>,
    pub point: Vec<(SmolStr, Rational)>,
    pub integers: std::collections::BTreeMap<SmolStr, i64>,
    pub alt_trunc: Option<Trunc>,
    pub sector: Option<ExpansionSector>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveDecl {
    pub unknown: SmolStr,
    pub equations: Vec<Equation>,
    pub modulo: Option<ModuloDecl>,
    /// `for G = S₃`: the finite groups to solve on.
    pub instances: Vec<GroupBinding>,
}

/// `modulo K` or `modulo ⟨K, a ↦ −S[a]⟩`: the group acting on the solutions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuloDecl {
    /// The clause as written, after `modulo`.
    pub text: String,
    /// Whether the clause is the bare `modulo K`.
    pub bare: bool,
    pub generators: Vec<ModuloGenerator>,
}

/// One generator of a `modulo` action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModuloGenerator {
    /// A group or subgroup, acting by conjugation.
    Named(SmolStr),
    /// `a ↦ −S[a]`.
    Map {
        variable: SmolStr,
        image: Term,
        /// The generator as written.
        text: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstimateDecl {
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    pub method: EstimateMethod,
    pub var: SmolStr,
    /// `at J = 1, κ₁ = 1/100`: the integer parameters selecting a computed table and the
    /// exact values of the small parameters fixed in it, as written. Empty for an estimate
    /// from the Stage A series itself.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<(SmolStr, PointValue)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EstimateMethod {
    #[serde(rename = "dlog-Padé")]
    DlogPade,
}

impl std::fmt::Display for EstimateMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("dlog-Padé")
    }
}

/// The value a parameter is fixed at in an `at` clause: an exact number, or `∞` for the
/// exact limit of a positive-integer parameter of `H₀`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointValue {
    Exact(weyl_num::Rational),
    Infinity,
}

impl PointValue {
    pub fn exact(&self) -> Option<&weyl_num::Rational> {
        match self {
            PointValue::Exact(v) => Some(v),
            PointValue::Infinity => None,
        }
    }
}

impl std::fmt::Display for PointValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PointValue::Exact(v) => write!(f, "{v}"),
            PointValue::Infinity => write!(f, "∞"),
        }
    }
}

impl EstimateDecl {
    /// `J = 1, κ₁ = 1/100`, or `None` without an `at` clause.
    pub fn point_label(&self) -> Option<String> {
        (!self.at.is_empty()).then(|| estimate_point_label(&self.at))
    }

    /// The names the estimate binds: `x_c`, or `x_c @ J = 1, κ₁ = 1/100` at a point.
    pub fn qualified_targets(&self) -> Vec<SmolStr> {
        match self.point_label() {
            None => self.targets.clone(),
            Some(label) => self
                .targets
                .iter()
                .map(|t| SmolStr::new(format!("{t} @ {label}")))
                .collect(),
        }
    }
}

/// `J = 1, κ₁ = 1/100`: the written `at` clause with canonical exact values. Estimates
/// taken at a point are named `x_c @ J = 1, κ₁ = 1/100`.
pub fn estimate_point_label(at: &[(SmolStr, PointValue)]) -> String {
    at.iter()
        .map(|(n, v)| format!("{n} = {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareDecl {
    pub target: SmolStr,
    pub order: Option<u32>,
    pub reference: Reference,
}

/// What a `compare` statement compares with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reference {
    ExactSpectrum,
    ExactDiagonalization(Diagonalization),
    /// The free-fermion solution, with these auxiliary small parameters at zero.
    FreeFermions {
        zero_couplings: Vec<SmolStr>,
    },
    /// A method named in words, which no oracle implements.
    Method {
        name: String,
        at: Vec<(SmolStr, PointValue)>,
    },
}

/// `exact diagonalization at t = 1/20 on L = 12, W = 2 by vacuum sector (…) …`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagonalization {
    pub at: Vec<(SmolStr, PointValue)>,
    pub sizes: Vec<(SmolStr, u32)>,
    pub sectors: Vec<ComparedSector>,
    pub precision: Option<Arithmetic>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arithmetic {
    #[serde(rename = "f64")]
    F64,
    #[serde(rename = "double-double")]
    DoubleDouble,
}

/// A sector a comparison is made in, as the statement states it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparedSector {
    /// The one-particle sector, rather than the vacuum sector.
    pub particle: bool,
    /// Each stated momentum; `None` for a bare `k`, every momentum.
    pub momenta: Vec<Option<SectorValue>>,
    /// The symmetries the sector fixes, with the stated eigenvalues.
    pub symmetries: Vec<(SmolStr, SectorValue)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SectorValue {
    Pi,
    Exact(Rational),
}

impl std::fmt::Display for SectorValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pi => f.write_str("π"),
            Self::Exact(value) => write!(f, "{value}"),
        }
    }
}

impl std::fmt::Display for Reference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let at = |f: &mut std::fmt::Formatter<'_>, at: &[(SmolStr, PointValue)]| {
            if at.is_empty() {
                Ok(())
            } else {
                write!(f, " at {}", estimate_point_label(at))
            }
        };
        match self {
            Self::ExactSpectrum => f.write_str("exact spectrum"),
            Self::ExactDiagonalization(ed) => {
                f.write_str("exact diagonalization")?;
                at(f, &ed.at)?;
                if !ed.sizes.is_empty() {
                    let sizes: Vec<_> =
                        ed.sizes.iter().map(|(n, v)| format!("{n} = {v}")).collect();
                    write!(f, " on {}", sizes.join(", "))?;
                }
                Ok(())
            }
            Self::FreeFermions { zero_couplings } => {
                f.write_str("free fermions")?;
                if !zero_couplings.is_empty() {
                    write!(f, " at {} = 0", zero_couplings.join(" = "))?;
                }
                Ok(())
            }
            Self::Method { name, at: point } => {
                f.write_str(name)?;
                at(f, point)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremDecl {
    pub name: Option<SmolStr>,
    pub params: Vec<TheoremParam>,
    /// The definitions and claims, in the order written: a claim sees the definitions
    /// before it.
    pub steps: Vec<TheoremStep>,
    pub proof: Option<ProofSource>,
    /// `falsify on G ∈ {S₃, D₄}`.
    pub falsify: Option<GroupBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TheoremStep {
    /// `define A ≔ …`.
    Define(SmolStr, Term),
    Claim(TheoremClaim),
}

impl TheoremDecl {
    pub fn claims(&self) -> impl Iterator<Item = &TheoremClaim> {
        self.steps.iter().filter_map(|step| match step {
            TheoremStep::Claim(claim) => Some(claim),
            TheoremStep::Define(..) => None,
        })
    }
}

/// A parameter a theorem quantifies over. Without a kind it is a declared name and has
/// the kind of its declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremParam {
    pub name: SmolStr,
    pub kind: Option<ParamKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParamKind {
    FiniteGroup,
    SubgroupOf(SmolStr),
    AbelianSubgroupOf(SmolStr),
    /// `2-cocycle on H valued in U(1)`.
    Cocycle(SmolStr),
    FusionCategory,
    Topo,
    LagAlg(SmolStr),
}

/// `claim for all g, h ∈ G with g h = h g : …`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremClaim {
    /// The quantified element names and the group they are taken from.
    pub elements: Option<(Vec<SmolStr>, SmolStr)>,
    pub hypotheses: Vec<Equation>,
    pub conclusions: Vec<Equation>,
}

/// How a theorem is to be established.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProofSource {
    /// `prove automatically [within 2 h]`, the budget in minutes.
    Automatic { minutes: Option<u32> },
    /// `by axiom cite("…")`.
    Axiom { cite: String },
    /// `by lean "path/Proof.lean"`.
    Lean { path: String },
}

/// Symbolic site/index expression (kept symbolic in HIR).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SiteExpr {
    Var(SmolStr),
    Indexed {
        prefix: SmolStr,
        var: SmolStr,
        delta: i32,
    },
    Raw(SmolStr),
}

impl SiteExpr {
    pub fn display_str(&self) -> String {
        match self {
            Self::Var(v) => v.to_string(),
            Self::Indexed { prefix, var, delta } => {
                if *delta == 0 {
                    format!("{prefix}_{var}")
                } else if *delta > 0 {
                    format!("{prefix}_{{{var}+{delta}}}")
                } else {
                    format!("{prefix}_{{{var}{delta}}}")
                }
            }
            Self::Raw(s) => s.to_string(),
        }
    }
}

/// Symbolic summation / product domain expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomainExpr {
    Vertices(SmolStr),
    Edges(SmolStr),
    Plaquettes(SmolStr),
    Cells(SmolStr),
    IncidentEdges {
        vertex: SmolStr,
    },
    BoundaryEdges {
        plaquette: SmolStr,
    },
    /// `Σ_{⟨i,j⟩}`: the nearest-neighbour bonds of a finite cluster, each once, with the
    /// binder at one end and `partner` at the other.
    Bonds {
        partner: SmolStr,
    },
    /// `Σ_{i ∈ sites(Λ)}`: every site of the lattice.
    Sites(SmolStr),
    /// `Σ_{i ∈ {1, 3, 4}}`: the sites listed.
    Listed(Vec<i64>),
    /// `Σ_{i ∈ {1..4}}`, `Σ_{i ∈ {1..=4}}`: the sites from `start` up to `end`.
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
    },
    Named(SmolStr),
}

impl std::fmt::Display for DomainExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vertices(host) => write!(f, "vertices({host})"),
            Self::Edges(host) => write!(f, "edges({host})"),
            Self::Plaquettes(host) => write!(f, "plaquettes({host})"),
            Self::Cells(host) => write!(f, "cells({host})"),
            Self::IncidentEdges { vertex } => write!(f, "∋ {vertex}"),
            Self::BoundaryEdges { plaquette } => write!(f, "∂{plaquette}"),
            Self::Bonds { partner } => write!(f, "⟨·, {partner}⟩"),
            Self::Sites(host) => write!(f, "sites({host})"),
            Self::Listed(sites) => {
                let sites: Vec<String> = sites.iter().map(i64::to_string).collect();
                write!(f, "{{{}}}", sites.join(", "))
            }
            Self::Range {
                start,
                end,
                inclusive,
            } => write!(f, "{{{start}..{}{end}}}", if *inclusive { "=" } else { "" }),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// Component index for a generator (e.g. Pauli `X`, `Y`, `Z`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompIdx {
    Pauli(PauliAxis),
    Named(SmolStr),
}

impl std::fmt::Display for CompIdx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pauli(ax) => write!(f, "{ax}"),
            Self::Named(s) => write!(f, "{s}"),
        }
    }
}

/// Scalar expression used in [`Expr::Scale`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarExpr {
    Int(i64),
    Var(SmolStr),
    Neg(Box<ScalarExpr>),
    ImagUnit,
    Expr(ExprId),
}

/// Physical expression AST in HIR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Expr {
    Sum {
        binder: SmolStr,
        domain: DomainExpr,
        body: ExprId,
    },
    Prod {
        binder: SmolStr,
        domain: DomainExpr,
        body: ExprId,
    },
    Mul(ExprId, ExprId),
    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Div(ExprId, ExprId),
    Neg(ExprId),
    Scale(ScalarExpr, ExprId),
    Comm {
        lhs: ExprId,
        rhs: ExprId,
        anti: bool,
    },
    Adjoint(ExprId),
    Act {
        sym: SmolStr,
        on: ExprId,
    },
    Gen {
        generator: SmolStr,
        comp: CompIdx,
        site: SiteExpr,
    },
    Ref {
        item: Option<ItemId>,
        name: SmolStr,
        indices: SmallVec<[SiteExpr; 2]>,
    },
    Call {
        callee: SmolStr,
        args: SmallVec<[ExprId; 2]>,
    },
    Pow {
        base: ExprId,
        exp: i32,
    },
    Braket {
        bra: Option<SmolStr>,
        op: Option<ExprId>,
        ket: Option<SmolStr>,
    },
    Number(i64),
    ScalarRef(SmolStr),
    State(StateExpr),
    Morphism(TheoryMorphism),
    /// An expression the Hamiltonian elaborator gives no meaning, as written.
    Written(Term),
}

fn format_item(item: &Item, hir: &HirModule) -> String {
    match item {
        Item::Units(u) => format!("units {} = 1", u.names.join(" = ")),
        Item::Given(g) => format!(
            "given {} : {:?} ({:?})",
            g.names
                .iter()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            g.kind,
            g.identity
        ),
        Item::Define(d) => {
            let idx = d
                .index_param
                .as_ref()
                .map(|i| format!("_{i}"))
                .unwrap_or_default();
            let fnp = if d.is_function {
                format!(
                    "({})",
                    d.fn_params
                        .iter()
                        .map(SmolStr::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                String::new()
            };
            format!("define {}{idx}{fnp} ≔ {}", d.name, format_expr(d.body, hir))
        }
        Item::Claim(c) => format!(
            "claim {}",
            c.clauses
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" and ")
        ),
        Item::Check(c) => {
            let mut out = "check all claims".to_string();
            if !c.instances.is_empty() {
                let _ = write!(out, " for {}", join_displayed(&c.instances));
            }
            out
        }
        Item::Require(r) => format!("require {}", r.kind),
        Item::Expand(e) => format!(
            "expand {} ≔ {} of {} around {} to {}",
            e.name,
            e.method,
            format_expr(e.target, hir),
            format_expr(e.around, hir),
            e.primary_trunc
        ),
        Item::Solve(s) => {
            let equations: Vec<&str> = s.equations.iter().map(|e| e.text.as_str()).collect();
            let mut out = format!("solve for {} such that {}", s.unknown, equations.join(", "));
            if let Some(modulo) = &s.modulo {
                let _ = write!(out, " modulo {}", modulo.text);
            }
            if !s.instances.is_empty() {
                let _ = write!(out, " for {}", join_displayed(&s.instances));
            }
            out
        }
        Item::Estimate(e) => format!(
            "estimate ({}) from {}{} by {} in {}",
            e.targets
                .iter()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            e.source,
            e.point_label()
                .map(|l| format!(" at {l}"))
                .unwrap_or_default(),
            e.method,
            e.var
        ),
        Item::Compare(c) => format!("compare {} with {}", c.target, c.reference),
        Item::Theorem(t) => {
            let claims: Vec<&str> = t
                .claims()
                .flat_map(|c| c.conclusions.iter().map(|e| e.text.as_str()))
                .collect();
            format!(
                "theorem {}: {}",
                t.name.as_deref().unwrap_or("_"),
                claims.join(" and ")
            )
        }
    }
}

fn join_displayed<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(T::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn format_expr(id: ExprId, hir: &HirModule) -> String {
    match &hir.exprs[id] {
        Expr::Sum {
            binder,
            domain,
            body,
        } => format!("Σ_{{{binder} ∈ {domain:?}}} ({})", format_expr(*body, hir)),
        Expr::Prod {
            binder,
            domain,
            body,
        } => format!("∏_{{{binder} ∈ {domain:?}}} ({})", format_expr(*body, hir)),
        Expr::Mul(a, b) => format!("({} * {})", format_expr(*a, hir), format_expr(*b, hir)),
        Expr::Add(a, b) => format!("({} + {})", format_expr(*a, hir), format_expr(*b, hir)),
        Expr::Sub(a, b) => format!("({} − {})", format_expr(*a, hir), format_expr(*b, hir)),
        Expr::Div(a, b) => format!("({} / {})", format_expr(*a, hir), format_expr(*b, hir)),
        Expr::Neg(a) => format!("(−{})", format_expr(*a, hir)),
        Expr::Scale(s, e) => format!("({s:?} · {})", format_expr(*e, hir)),
        Expr::Comm { lhs, rhs, anti } => {
            let close = if *anti { "]₊" } else { "]" };
            format!(
                "[{}, {}{close}",
                format_expr(*lhs, hir),
                format_expr(*rhs, hir)
            )
        }
        Expr::Adjoint(a) => format!("({})†", format_expr(*a, hir)),
        Expr::Act { sym, on } => format!("({sym} ▷ {})", format_expr(*on, hir)),
        Expr::Gen {
            generator,
            comp,
            site,
        } => format!("{generator}^{comp}_{{{}}}", site.display_str()),
        Expr::Ref { name, indices, .. } => {
            if indices.is_empty() {
                name.to_string()
            } else {
                let idx = indices
                    .iter()
                    .map(SiteExpr::display_str)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{name}_{{{idx}}}")
            }
        }
        Expr::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(|&x| format_expr(x, hir)).collect();
            format!("{callee}({})", a.join(", "))
        }
        Expr::Pow { base, exp } => format!("{}^{exp}", format_expr(*base, hir)),
        Expr::Braket { bra, op, ket } => {
            if bra.is_none()
                && ket.is_none()
                && let Some(inner) = op
            {
                return format!("⟨{}⟩", format_expr(*inner, hir));
            }
            let b = bra.as_deref().unwrap_or("");
            let o = op.map(|x| format_expr(x, hir)).unwrap_or_default();
            let k = ket.as_deref().unwrap_or("");
            format!("⟨{b}|{o}|{k}⟩")
        }
        Expr::Number(n) => n.to_string(),
        Expr::ScalarRef(s) => s.to_string(),
        Expr::State(StateExpr::MomentCone {
            hamiltonian,
            sector,
        }) => format!(
            "moment_cone of {} in sector {sector}",
            format_expr(*hamiltonian, hir)
        ),
        Expr::State(StateExpr::Response {
            observable,
            field,
            state,
        }) => format!(
            "response of {} to {} in {state}",
            format_expr(*observable, hir),
            format_expr(*field, hir)
        ),
        Expr::Morphism(TheoryMorphism::Fourier { source, direction }) => match direction {
            FourierDirection::ToMomentum => format!("fourier of {source}"),
            FourierDirection::ToReal => format!("inverse_fourier of {source}"),
        },
        Expr::Morphism(TheoryMorphism::ScalingLimit { model, theorem }) => match theorem {
            Some(t) => format!("scaling_limit of {model} by theorem {t}"),
            None => format!("scaling_limit of {model}"),
        },
        Expr::Morphism(TheoryMorphism::Gauge { group, model }) => {
            format!("gauge {group} in {model}")
        }
        Expr::Morphism(TheoryMorphism::Dual { model, duality }) => {
            format!("dual of {model} under {duality}")
        }
        Expr::Morphism(TheoryMorphism::SchriefferWolff {
            target,
            around,
            trunc,
            alt_trunc,
            sector,
        }) => {
            let mut text = format!(
                "SW of {} around {} to {trunc}",
                format_expr(*target, hir),
                format_expr(*around, hir),
            );
            if let Some(alt) = alt_trunc {
                let _ = write!(text, " to {alt}");
            }
            if let Some(s) = sector {
                let _ = write!(text, " in sector {s}");
            }
            text
        }
        Expr::Written(written) => format!("<{written}>"),
    }
}
