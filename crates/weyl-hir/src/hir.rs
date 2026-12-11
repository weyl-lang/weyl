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
use weyl_types::{
    EpiKind, EpiMethod, EpiSource, Err, Kind, LatticeHarmonic, Trunc, TypeInterner, Typed,
};

use crate::arena::{Arena, Idx};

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
    pub raw: String,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GivenIdentity {
    /// A carrier declared directly: a covariant object, a state, or a functional.
    Carrier(weyl_types::Ty),
    /// External correlator family of a lattice model or critical point.
    LatticeModel {
        family: Option<SmolStr>,
    },
    /// Response operands resolve after physical indices and operators are available.
    Response {
        clause: String,
    },
    Lattice {
        description: String,
    },
    Boundary {
        host: SmolStr,
        termination: BoundaryTermination,
        dangling_edge_prefix: Option<SmolStr>,
        description: String,
    },
    /// Fermion modes `c_i`, `c†_i` (`c : fermion on vertices(Λ)`).
    FermionField {
        on_sites: SmolStr,
    },
    /// Boson modes `a_i`, `a†_i` (`a : boson on vertices(Λ)`).
    BosonField {
        on_sites: SmolStr,
    },
    /// Majorana modes `γ_i = γ†_i` (`γ : Majorana on vertices(Λ)`).
    MajoranaField {
        on_sites: SmolStr,
    },
    /// Spin-`S` operators `Sᵃ_i` (`a = x, y, z, +, −`) for `S ≥ 1`
    /// (`S : spin-1 on vertices(Λ)`); spin-½ fields are qubits.
    SpinField {
        on_sites: SmolStr,
        /// `2S`.
        two_s: u16,
        /// Physical identity of the field (axial, 𝒯-odd, 𝒫-even unless declared).
        identity: Option<weyl_types::StrictIndices>,
    },
    /// ℤ_N parafermions `χ_i`, `χ_j χ_k = ω χ_k χ_j` (`χ : ℤ_3 parafermion on vertices(Λ)`).
    ParafermionField {
        on_sites: SmolStr,
        n: u32,
    },
    QubitField {
        on_sites: SmolStr,
        /// Physical identity of the field (e.g. a spin: axial, 𝒯-odd, 𝒫-even), if declared.
        identity: Option<weyl_types::StrictIndices>,
    },
    /// A scalar or vector quantity with declared strict indices (`t : energy`).
    Physical {
        strict: weyl_types::StrictIndices,
        description: String,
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
    TopoOrder {
        group_name: SmolStr,
        excitations: Vec<(SmolStr, String)>,
    },
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GivenDecl {
    pub names: Vec<SmolStr>,
    pub kind: Kind,
    pub identity: GivenIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefineDecl {
    pub name: SmolStr,
    pub index_param: Option<SmolStr>,
    pub domain: Option<DomainExpr>,
    pub is_function: bool,
    pub fn_params: Vec<SmolStr>,
    pub body: ExprId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimKind {
    Property {
        target: SmolStr,
        properties: Vec<SmolStr>,
    },
    Equation {
        lhs: ExprId,
        rhs: ExprId,
        approx: bool,
    },
    Condenses {
        boundary: SmolStr,
        anyons: Vec<SmolStr>,
        at_point: String,
    },
    Conserves {
        target: SmolStr,
        charges: Vec<SmolStr>,
    },
    Raw(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimDecl {
    pub clauses: Vec<ClaimKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckDecl {
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequireDecl {
    pub raw: String,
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
        threshold: String,
        otherwise: Option<String>,
    },
    Raw,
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
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstimateDecl {
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    pub method: String,
    pub var: SmolStr,
    /// `at J = 1, κ₁ = 1/100`: the integer parameters selecting a computed table and the
    /// exact values of the small parameters fixed in it, as written. Empty for an estimate
    /// from the Stage A series itself.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<(SmolStr, PointValue)>,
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
    pub free_fermion_point: Option<Vec<SmolStr>>,
    pub reference: String,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremDecl {
    pub raw: String,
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
    Named(SmolStr),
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
    Phrase(String),
}

fn format_item(item: &Item, hir: &HirModule) -> String {
    match item {
        Item::Units(u) => format!("units {}", u.raw),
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
        Item::Claim(c) => format!("claim {:?}", c.clauses),
        Item::Check(c) => format!("check {}", c.raw),
        Item::Require(r) => format!("require {}", r.raw),
        Item::Expand(e) => format!(
            "expand {} ≔ {} of {} around {} to {}",
            e.name,
            e.method,
            format_expr(e.target, hir),
            format_expr(e.around, hir),
            e.primary_trunc
        ),
        Item::Solve(s) => format!("solve {}", s.raw),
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
        Item::Theorem(t) => format!("theorem {}", t.raw),
    }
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
        Expr::Phrase(p) => format!("<{p}>"),
    }
}
