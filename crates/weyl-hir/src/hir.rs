//! High-Level Intermediate Representation (HIR) corresponding 1-to-1 with typed surface declarations
//!.

use std::fmt::Write as _;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use smol_str::SmolStr;
use weyl_canonical::CRational;
use weyl_num::Rational;
use weyl_syntax::Span;
pub use weyl_syntax::ast::term::{Binder, Operator, Relation, Script, Term};
use weyl_types::{Kind, LatticeHarmonic, TypeInterner, Typed};

use crate::arena::Arena;

pub use weyl_sir::hir::*;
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

/// Collected symbol environment produced by Pass 1.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SymbolTable {
    pub entries: IndexMap<SmolStr, SymbolInfo>,
}

impl SymbolTable {
    /// A local binding takes precedence over the implicit library declaration.
    pub fn reference_state(&self, name: &str) -> Option<weyl_types::prelude::ReferenceState> {
        if self.get(name).is_some() {
            return None;
        }
        weyl_types::prelude::reference_state(name)
    }

    pub fn band_charge(&self, name: &str) -> Option<weyl_types::prelude::BandCharge> {
        if self.get(name).is_some() {
            return None;
        }
        weyl_types::prelude::band_charge(name)
    }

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

/// Composable surface-model bundle attached to a [`HirModule`].
///
/// Any subset of orthogonal model payloads (quantum-double cylinder, lattice gauge,
/// cohomology, tensor network, string-net) may coexist alongside Hamiltonian and
/// explicit Core declarations without mutual exclusion.
#[derive(Debug, Default, Clone)]
pub struct ModelBundle {
    pub double_cylinder: Option<crate::elaborate::double::DoubleBoundary>,
    /// Includes inactive gauge probes with diagnostics after Hamiltonian elaboration.
    pub gauge: Option<std::sync::Arc<weyl_models::gauge_model::GaugeProgram>>,
    pub cohomology: Option<Box<weyl_models::cohomology_model::CohomologyProgram>>,
    pub tensor: Option<std::sync::Arc<weyl_models::tensor_model::TensorModel>>,
    pub string_net: Option<std::sync::Arc<weyl_models::string_net_model::StringNetModel>>,
}

impl ModelBundle {
    pub fn is_empty(&self) -> bool {
        self.double_cylinder.is_none()
            && self.gauge.is_none()
            && self.cohomology.is_none()
            && self.tensor.is_none()
            && self.string_net.is_none()
    }

    pub fn has_exact_models(&self) -> bool {
        self.gauge.is_some()
            || self.cohomology.is_some()
            || self.tensor.is_some()
            || self.string_net.is_some()
    }

    pub fn has_active_exact_models(&self) -> bool {
        self.gauge.as_ref().is_some_and(|m| m.active)
            || self.cohomology.as_ref().is_some_and(|m| m.active)
            || self.tensor.as_ref().is_some_and(|m| m.active)
            || self.string_net.as_ref().is_some_and(|m| m.active)
    }

    pub fn is_double_cylinder(&self) -> bool {
        self.double_cylinder.is_some()
    }
}

impl HirModule {
    pub fn has_exact_models(&self) -> bool {
        self.bundle.has_exact_models()
    }

    pub fn has_active_exact_models(&self) -> bool {
        self.bundle.has_active_exact_models()
    }

    pub fn is_double_cylinder(&self) -> bool {
        self.bundle.is_double_cylinder()
    }

    pub fn double_cylinder(&self) -> Option<&crate::elaborate::double::DoubleBoundary> {
        self.bundle.double_cylinder.as_ref()
    }

    pub fn gauge(&self) -> Option<&std::sync::Arc<weyl_models::gauge_model::GaugeProgram>> {
        self.bundle.gauge.as_ref()
    }

    pub fn cohomology(&self) -> Option<&weyl_models::cohomology_model::CohomologyProgram> {
        self.bundle.cohomology.as_deref()
    }

    pub fn tensor(&self) -> Option<&std::sync::Arc<weyl_models::tensor_model::TensorModel>> {
        self.bundle.tensor.as_ref()
    }

    pub fn string_net(
        &self,
    ) -> Option<&std::sync::Arc<weyl_models::string_net_model::StringNetModel>> {
        self.bundle.string_net.as_ref()
    }
}

/// Complete typed HIR module.
#[derive(Debug, Default, Clone)]
pub struct HirModule {
    pub bundle: ModelBundle,
    /// Unified Core Weyl module lowered from explicit `theory`/`rule`/`transform`/`derive`/`realize`
    /// items plus synthesized projections of declared surface models.
    pub core: weyl_core::CoreModule,
    pub spaces: std::collections::BTreeMap<SmolStr, weyl_types::space::FiniteSpace>,
    pub model_title: Option<String>,
    /// The Hamiltonian a `claim … : Hermitian` declared, if any.
    pub hamiltonian: Option<SmolStr>,
    /// Named theory maps, including those lowered to core operators or expansion items.
    pub morphisms: std::collections::BTreeMap<SmolStr, TheoryMorphism>,
    /// Quadratic momentum-space operators, keyed by the defined name.
    pub band_structures: std::collections::BTreeMap<SmolStr, BandStructure>,
    /// Fourier images whose hopping coefficients are computed by a later
    /// expansion pass. Store the producer and basis, not an empty Bloch matrix.
    pub expansion_fourier: std::collections::BTreeMap<SmolStr, (SmolStr, FourierDirection)>,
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
        std::collections::BTreeMap<SmolStr, weyl_models::modular_order::ModularOrder>,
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
    /// The cluster models of the expansions whose effective Hamiltonian is an operator:
    /// every Schrieffer–Wolff expansion, and a pCUT expansion small enough for it. The
    /// method of each is its `kind`.
    pub operator_models: Vec<crate::sir::SwModel>,
    /// SW models with a complete local spin-doublet basis in field order.
    /// This declares a basis only. A verified symmetry lives in `FermiSwModel::spin`.
    pub local_spin_bases: std::collections::BTreeSet<SmolStr>,
    /// Cascaded pCUTs must consume the polynomial operator, not microscopic templates.
    pub operator_pcuts: std::collections::BTreeSet<SmolStr>,
}

impl HirModule {
    /// The declared model omissions with their targets; none means the whole model.
    pub fn omissions(
        &self,
    ) -> impl Iterator<Item = (ItemId, &[SmolStr], weyl_types::ModelOmission)> {
        self.items.iter().flat_map(|(id, item)| {
            let declared = match item {
                Item::Given(GivenDecl {
                    names,
                    identity:
                        GivenIdentity::ModelOmission {
                            description,
                            scale,
                            targets,
                        },
                    ..
                }) => Some((names, description, scale, targets)),
                _ => None,
            };
            declared
                .into_iter()
                .flat_map(move |(names, description, scale, targets)| {
                    names.iter().map(move |name| {
                        let detail = description.as_ref().unwrap_or(name).to_string();
                        let omission = weyl_types::ModelOmission {
                            name: name.clone(),
                            detail,
                            scale: scale.clone(),
                        };
                        (id, targets.as_slice(), omission)
                    })
                })
        })
    }

    /// The idealizations of the model the result `name` is subject to: those its error tag
    /// carries, and the omissions declared for the whole model.
    pub fn idealizations_of(&self, name: &str) -> Vec<weyl_types::EpiSource> {
        let mut out: Vec<_> = self
            .omissions()
            .filter(|(_, targets, _)| targets.is_empty())
            .map(|(_, _, omission)| weyl_types::EpiSource::ModelOmission(omission))
            .collect();
        if let Some(typed) = self.types.named_types.get(name) {
            for source in &typed.err.epi.sources {
                if source.idealizes_model() && !out.contains(source) {
                    out.push(source.clone());
                }
            }
        }
        out
    }

    /// The model of the expansion `name`, by either method.
    pub fn operator_model(&self, name: &str) -> Option<&crate::sir::SwModel> {
        self.operator_models.iter().find(|m| m.name() == name)
    }

    /// Expansions that use the operator solver at execution time.
    pub fn operator_pass_models(&self) -> impl Iterator<Item = &crate::sir::SwModel> {
        self.operator_models.iter().filter(|m| {
            *m.kind() == crate::sir::SwExpansionKind::SchriefferWolff
                || self.operator_pcuts.contains(m.name())
        })
    }

    /// The models of the Schrieffer–Wolff expansions.
    pub fn sw_models(&self) -> impl Iterator<Item = &crate::sir::SwModel> {
        self.operator_models
            .iter()
            .filter(|m| *m.kind() == crate::sir::SwExpansionKind::SchriefferWolff)
    }

    /// The model of the Schrieffer–Wolff expansion `name`.
    pub fn sw_model(&self, name: &str) -> Option<&crate::sir::SwModel> {
        self.sw_models().find(|m| m.name() == name)
    }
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
    /// Whether `id` is the imaginary unit: an undeclared `i` typed complex, and not an index
    /// named `i`.
    pub fn is_imaginary_unit(&self, id: ExprId) -> bool {
        matches!(&self.exprs[id], Expr::ScalarRef(name) if name == "i")
            && self.symbols.get("i").is_none()
            && self
                .types
                .get_expr(id)
                .is_some_and(|t| t.ty == weyl_types::Ty::Scalar(weyl_types::ScalarTy::Complex))
    }

    /// The body of the definition `name`.
    pub fn define_body(&self, name: &str) -> Option<ExprId> {
        self.items.iter().find_map(|(_, item)| match item {
            Item::Define(d) if d.name == name => Some(d.body),
            _ => None,
        })
    }

    /// Whether `id` reads a spin coefficient of an SW result, directly or through
    /// definitions: such a value is computed, and a claim on it decided, by the
    /// `sw.observables` pass.
    pub fn depends_on_spin_coefficient(&self, id: ExprId) -> bool {
        self.depends_on_spin_coefficient_at(id, 0)
    }

    fn depends_on_spin_coefficient_at(&self, id: ExprId, depth: usize) -> bool {
        if depth > 96 {
            return false;
        }
        let go = |id| self.depends_on_spin_coefficient_at(id, depth + 1);
        match &self.exprs[id] {
            Expr::Call { callee, args } => {
                is_spin_coefficient(callee) || args.iter().any(|a| go(*a))
            }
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

impl HirModule {
    pub fn declarations(&self) -> Declarations<'_> {
        Declarations {
            items: &self.items,
            spans: &self.spans.items,
        }
    }
    /// Every item in source order, with the span of its statement.
    pub fn statements(&self) -> impl Iterator<Item = (&Item, Span)> {
        self.declarations().statements()
    }

    /// [`Self::statements`] with the id of each.
    pub fn items_in_order(&self) -> impl Iterator<Item = (ItemId, &Item, Span)> {
        self.declarations().items_in_order()
    }

    /// The `given` declarations in source order, each with the span of its statement.
    pub fn givens(&self) -> impl Iterator<Item = (&GivenDecl, Span)> {
        self.declarations().givens()
    }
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
            "expand {} ≔ {} of {} around {} to {}{}",
            e.name,
            e.method,
            format_expr(e.target, hir),
            format_expr(e.around, hir),
            e.primary_trunc,
            e.start_order
                .map(|n| format!(" starting at order {n}"))
                .unwrap_or_default()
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
        Item::Infer(i) => format!(
            "estimate ({}) from {}{}{} with {} of {}{} within {}σ by least squares{}",
            i.targets
                .iter()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            i.source,
            i.order
                .map(|n| format!(" through order {n}"))
                .unwrap_or_default(),
            if i.offset { " plus offset" } else { "" },
            i.column,
            i.dataset,
            if i.at.is_empty() {
                String::new()
            } else {
                format!(" at {}", estimate_point_label(&i.at))
            },
            i.sigmas,
            i.backend
                .as_ref()
                .map(|(b, s, n)| format!(" backend {b} seed {s} samples {n}"))
                .unwrap_or_default()
        ),
        Item::Compare(c) => match &c.reference {
            Reference::Data {
                rival: Some(rival),
                extra,
                ..
            } => format!(
                "compare {} against {} with {}",
                c.target,
                std::iter::once(rival)
                    .chain(extra)
                    .map(|r| r.target.as_str())
                    .collect::<Vec<_>>()
                    .join(" against "),
                c.reference
            ),
            _ => format!("compare {} with {}", c.target, c.reference),
        },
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
        Expr::Morphism(TheoryMorphism::Dress {
            observable,
            expansion,
        }) => format!("dress {observable} in {expansion}"),
        Expr::Written(written) => format!("<{written}>"),
    }
}

/// Number of integer indices before the perturbation exponents.
pub fn spin_block_indices(name: &str) -> Option<usize> {
    match name {
        "spin_dimension" | "spin_invariant_dimension" => Some(0),
        "spin_multiplicity" | "spin_moment" | "spin_dot" => Some(1),
        "spin_entry" | "spin_entry_im" => Some(3),
        _ => None,
    }
}

/// Spin-1 dimer coefficients take one exponent per small parameter.
pub fn is_triplet_coefficient(name: &str) -> bool {
    matches!(
        name,
        "triplet_constant" | "triplet_bilinear" | "triplet_biquadratic"
    )
}

/// Site-resolved couplings take site labels followed by one exponent per parameter.
pub fn is_projected_coefficient(name: &str) -> bool {
    matches!(
        name,
        "spin_exchange" | "spin_chirality" | "ring_exchange" | "spin_orbital"
    )
}

/// Whether `name` reads an exact coupling or ground-state observable from an SW result.
pub fn is_spin_coefficient(name: &str) -> bool {
    matches!(name, "spin_manifold" | "spin_wave_dispersion")
        || spin_block_indices(name).is_some()
        || is_triplet_coefficient(name)
        || is_projected_coefficient(name)
        || matches!(
            name,
            "sw_expectation" | "sw_ground_energy" | "static_structure_factor"
        )
}

/// Contract of a finite-order readout. Exact coefficients do not certify a
/// neglected tail or a thermodynamic extrapolation.
pub struct MappingContract {
    pub dimension: weyl_types::QuantityDim,
    pub conditions: &'static str,
    pub errors: &'static str,
}
pub fn mapping_contract(name: &str) -> Option<MappingContract> {
    use weyl_types::QuantityDim::*;
    let (dimension, conditions, errors) = match name {
        "spin_wave_dispersion" => (
            Energy,
            "square bipartite Néel state, one spin-1/2 per site (single occupancy), leading large-S linear spin-wave theory and wavevector-independent Z_c",
            "leading 1/S approximation and fixed Z_c are assumptions without certified bounds, SW truncation",
        ),
        "static_structure_factor" => (
            Dimensionless,
            "one dressed local probe per site in the same finite SW frame, single occupancy and unique ground state",
            "finite cluster, SW dressing and ground-state series truncation",
        ),
        "sw_expectation" => (
            Dimensionless,
            "finite cluster, common SW frame and unique ground state",
            "dressing and ground-state series truncation",
        ),
        "sw_ground_energy" => (
            Energy,
            "finite cluster, single occupancy and unique ground state",
            "ground-state series truncation",
        ),
        "spin_orbital" => (
            Energy,
            "one fermion per site, spin and orbital doublets",
            "finite support and SW truncation",
        ),
        "spin_exchange" | "ring_exchange" | "spin_chirality" => (
            Energy,
            "compatible cluster or unit cell, distinct sites, singly occupied or spin-1/2 sector and rotational invariance",
            "finite support and SW truncation",
        ),
        _ => return None,
    };
    Some(MappingContract {
        dimension,
        conditions,
        errors,
    })
}
impl MappingContract {
    pub fn source(&self, name: &str, order: u32) -> weyl_types::EpiSource {
        weyl_types::EpiSource::ObservableMapping {
            mapping: name.into(),
            conditions: self.conditions.into(),
            errors: format!("{} through order {order}", self.errors),
        }
    }
}

/// Natural energy scale actually referenced by this expansion's H₀.
pub fn sw_energy_unit(hir: &HirModule, target: &str) -> Option<String> {
    let root = hir.items.iter().find_map(|(_, item)| match item {
        Item::Expand(e) if e.name == target => Some(e.around),
        _ => None,
    })?;
    let mut refs = std::collections::BTreeSet::new();
    crate::query::collect_refs(hir, root, &mut refs);
    let mut seen = std::collections::BTreeSet::new();
    let mut units = std::collections::BTreeSet::new();
    while let Some(n) = refs.pop_first() {
        if !seen.insert(n.clone()) {
            continue;
        }
        if let Some(body) = hir.define_body(&n) {
            crate::query::collect_refs(hir, body, &mut refs);
            continue;
        }
        let normalized = hir
            .items
            .iter()
            .any(|(_, i)| matches!(i, Item::Units(u) if u.names.contains(&n)));
        let declared = hir.items.iter().find_map(|(_, i)| match i {
            Item::Given(g) if g.names.contains(&n) => Some(&g.identity),
            _ => None,
        });
        let energy = weyl_types::DimVec::from_arr([1, 0, 0, 0]);
        if normalized
            && declared.is_none_or(
                |id| matches!(id, GivenIdentity::Physical{strict,..} if strict.dim == energy),
            )
        {
            units.insert(n.to_string());
        }
    }
    (units.len() == 1).then(|| units.pop_first().unwrap())
}
