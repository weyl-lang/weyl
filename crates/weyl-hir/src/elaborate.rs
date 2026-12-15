//! Two-pass type-guided `CST → HIR` elaborator and physical type checker.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::{Grade, PauliAxis, SpinComponent};
use weyl_num::Rational;
use weyl_syntax::{
    DiagCode, Diagnostic, FileId, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind,
    decode_subscript, decode_superscript,
};
use weyl_types::{
    AbelianTopoTheory, AlgId, AnyonCharge, CellOffset, EpiKind, EpiMethod, EpiSource, Err,
    ErrLattice, Kind, OpTy, OpTyId, PcutTermInfo, RegionClassId, ScalarClass, ScalarTy,
    StabilizerCatalog, SymmetrySpec, Trunc, Ty, Typed, UnitContext, Valuation, ValueInfo, VarSet,
    check_operator_properties, check_pcut, synth_add_in_units, synth_comm_in, synth_gen, synth_mul,
    synth_mul_in, synth_scale,
};

use crate::hir::{
    BoundaryTermination, CheckDecl, ClaimDecl, ClaimKind, CompIdx, CompareDecl, DefineDecl,
    DomainExpr, EstimateDecl, ExpandDecl, ExpansionMethod, ExpansionSector, Expr, ExprId,
    GivenDecl, GivenIdentity, HirModule, Item, ItemId, RequireDecl, RequireKind, ScalarExpr,
    SiteExpr, SolveDecl, SymbolInfo, TheoremDecl, TheoryMorphism, UnitsDecl,
};

mod action;
mod fermi;
mod global;
pub(crate) mod incremental;
pub(crate) mod morphism;
mod pauli;
mod states;
mod strict;
mod symmetry;

use crate::lattice::Lattice;
use global::DeferredCondense;

/// Result of elaborating a parsed CST into a typed [`HirModule`].
#[derive(Debug, Clone)]
pub struct ElaborateResult {
    pub module: HirModule,
    pub diagnostics: Vec<Diagnostic>,
}

fn modular_module(
    root: &SyntaxNode,
    orders: &BTreeMap<String, weyl_types::modular_order::ModularOrder>,
    has_model: impl Fn(&str) -> bool,
) -> HirModule {
    let model_title = root
        .children()
        .iter()
        .find(|s| s.kind() == SyntaxKind::ModelStmt)
        .map(|s| {
            s.trimmed_text()
                .trim_start_matches("model")
                .trim()
                .to_owned()
        });
    let mut module = HirModule {
        model_title,
        modular_orders: orders
            .iter()
            .map(|(n, t)| (n.as_str().into(), t.clone()))
            .collect(),
        ..Default::default()
    };
    for stmt in root
        .children()
        .iter()
        .filter(|s| s.kind() == SyntaxKind::DefineStmt)
    {
        let nodes = stmt.children();
        if let [lhs, rhs] = nodes.as_slice() {
            let name = lhs.trimmed_text();
            if has_model(name.as_str())
                && let Some(map) = morphism::model_morphism(rhs)
            {
                module.morphisms.insert(name.as_str().into(), map.map);
            }
        }
    }
    module
}

/// Run the two-pass CST → HIR elaborator and static type checker.
pub fn elaborate(root: &SyntaxNode, file: FileId) -> ElaborateResult {
    elaborate_with_scaling_proofs(root, file, |_, _| false)
}

/// Elaborate with the host's theorem verifier. The callback must check the cited
/// proof against the convergence proposition for the specified external model.
pub fn elaborate_with_scaling_proofs(
    root: &SyntaxNode,
    file: FileId,
    verify: fn(&str, &str) -> bool,
) -> ElaborateResult {
    elaborate_incremental(root, file, verify, None)
}
pub(crate) fn elaborate_incremental(
    root: &SyntaxNode,
    file: FileId,
    verify: fn(&str, &str) -> bool,
    graph: Option<&mut incremental::ItemGraph>,
) -> ElaborateResult {
    let cohomology = crate::cohomology_model::analyze(root, file);
    if cohomology.active {
        let module = modular_module(root, &cohomology.orders, |n| {
            cohomology.gauged_models.contains_key(n)
        });
        return ElaborateResult {
            diagnostics: cohomology.diagnostics.clone(),
            module: HirModule {
                cohomology: Some(cohomology),
                ..module
            },
        };
    }
    let gauge = crate::gauge_model::elaborate(root, file);
    if gauge.active {
        let module = modular_module(root, &gauge.orders, |n| gauge.model_types.contains_key(n));
        return ElaborateResult {
            diagnostics: gauge.diagnostics.clone(),
            module: HirModule {
                types: crate::hir::TypeTable {
                    named_types: gauge
                        .model_types
                        .iter()
                        .map(|(name, ty)| {
                            (name.as_str().into(), Typed::exact(Ty::model(ty.clone())))
                        })
                        .collect(),
                    ..Default::default()
                },
                constructs: gauge.constructions.clone(),
                gauge: Some(std::sync::Arc::new(gauge)),
                ..module
            },
        };
    }
    let mut result = elaborate_hamiltonian(root, file, verify, graph);
    if !gauge.diagnostics.is_empty() {
        result.diagnostics.extend(gauge.diagnostics.iter().cloned());
        result.module.gauge = Some(std::sync::Arc::new(gauge));
    }
    result
}

fn elaborate_hamiltonian(
    root: &SyntaxNode,
    file: FileId,
    verify: fn(&str, &str) -> bool,
    graph: Option<&mut incremental::ItemGraph>,
) -> ElaborateResult {
    if !crate::expand_model::needs_expansion(root) {
        return elaborate_core(root, file, verify, Vec::new(), BTreeMap::new(), graph);
    }
    // High-level constructions are derived forms: expand them to core terms,
    // type-check the expansion with the ordinary rules, and compare with the rules' types.
    let mut expansion = crate::expand_model::expand(root, file);
    let parsed = weyl_syntax::parse(&expansion.source, file);
    let mut result = elaborate_core(
        &parsed.syntax(),
        file,
        verify,
        expansion.model_names(),
        std::mem::take(&mut expansion.morphisms),
        None,
    );
    let mut diagnostics = expansion.diagnostics.clone();
    diagnostics.extend(
        parsed
            .diagnostics
            .into_iter()
            .chain(std::mem::take(&mut result.diagnostics))
            .map(|d| expansion.remap_diagnostic(d)),
    );
    expansion.check_admissibility(&mut result.module, &mut diagnostics);
    result.diagnostics = diagnostics;
    result
}

/// Elaborate a program that contains core terms only.
fn elaborate_core(
    root: &SyntaxNode,
    file: FileId,
    verify: fn(&str, &str) -> bool,
    expanded_models: Vec<SmolStr>,
    expanded_morphisms: BTreeMap<u32, TheoryMorphism>,
    graph: Option<&mut incremental::ItemGraph>,
) -> ElaborateResult {
    let mut elab = Elaborator {
        verify_scaling: verify,
        expanded_models,
        file,
        expanded_morphisms,
        module: HirModule::default(),
        diagnostics: Vec::new(),
        stmt_item_ids: Vec::new(),
        define_exprs: FxHashMap::default(),
        define_spans: FxHashMap::default(),
        topo: AbelianTopoTheory::z2(),
        geom: Lattice::default(),
        r_max: 1,
        units: UnitContext::new(),
        index_registry: weyl_types::IndexRegistry::default(),
        symmetries: Vec::new(),
        verified_symmetries: Vec::new(),
        equilibrium_selections: Vec::new(),
        symmetry_actions: Vec::new(),
        spin_rotations: Vec::new(),
        spin_groups: Vec::new(),
        symmetric_states: Vec::new(),
        tensor_quantities: Vec::new(),
        bound_indices: Vec::new(),
        big_op_binders: Vec::new(),
        free_indices: FxHashMap::default(),
        track_free_indices: false,
        catalog: StabilizerCatalog::default(),
        region_ctx: Vec::new(),
        hamiltonian: None,
        deferred_condenses: Vec::new(),
        deferred_ham: Vec::new(),
        deferred_conserves: Vec::new(),
        deferred_equations: Vec::new(),
        indexed_fermions: FxHashMap::default(),
        primary_qubit: None,
        band_functions: FxHashMap::default(),
        momentum_binders: std::cell::RefCell::default(),
        cartesian_ky: std::cell::Cell::default(),
        cartesian_ky_bands: rustc_hash::FxHashSet::default(),
        mode_fields: Vec::new(),
        sites_wrap: std::cell::RefCell::default(),
    };
    elab.run(root, graph);
    ElaborateResult {
        module: elab.module,
        diagnostics: elab.diagnostics,
    }
}

/// A lattice fermion field, indexed by site or momentum and optionally by an internal label.
#[derive(Debug, Clone)]
pub(super) struct IndexedFermion {
    /// The declared momentum index (`k ∈ BZ(Λ)`), if any.
    pub momentum: Option<SmolStr>,
    /// The declared site index (`r ∈ Λ`), if any.
    pub site: Option<SiteIndex>,
    /// The Brillouin zone of the field's lattice.
    pub zone: SmolStr,
    /// The declared internal index (`σ`) and its values, if the field has components.
    pub internal: Option<SmolStr>,
    pub labels: Vec<SmolStr>,
}

/// A real-space site index and the ordered primitive vectors its displacements use.
#[derive(Debug, Clone)]
pub(super) struct SiteIndex {
    pub var: SmolStr,
    /// The declared domain (`Λ`, `sites(Λ)`, `vertices(Λ)`).
    pub domain: SmolStr,
    pub basis: Vec<SmolStr>,
}

/// `… with basis (a₁, a₂)`: at most three distinct, non-empty primitive vector names.
fn lattice_basis(description: &str) -> Option<Vec<SmolStr>> {
    let Some((_, tail)) = description.split_once("with basis") else {
        return Some(Vec::new());
    };
    let (axes, _) = tail.trim_start().strip_prefix('(')?.split_once(')')?;
    let basis: Vec<SmolStr> = axes.split(',').map(str::trim).map(SmolStr::new).collect();
    let valid = basis.len() <= 3
        && basis
            .iter()
            .enumerate()
            .all(|(i, v)| !v.is_empty() && !basis[..i].contains(v));
    valid.then_some(basis)
}

/// The internal part of a mode subscript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ModeLabel {
    /// A one-component field.
    Single,
    /// A fixed internal label (`↑`), by position.
    Label(usize),
    /// A bound internal index (`σ`).
    Var(SmolStr),
}

fn site_lattice(domain: &str) -> &str {
    domain
        .strip_prefix("sites(")
        .or_else(|| domain.strip_prefix("vertices("))
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(domain)
}

/// The bound site and the signed displacement following it in a mode subscript.
fn affine_site(site: &str) -> (&str, &str) {
    let site = site
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(site);
    site.split_at(site.find(['+', '-', '−']).unwrap_or(site.len()))
}

impl IndexedFermion {
    /// `name = c_{kσ}`, `desc = fermion, k ∈ BZ(Λ), σ ∈ {↑, ↓}`; with the base name `c`.
    fn parse(name: &str, desc: &str, module: &HirModule) -> Option<(SmolStr, Self)> {
        let compact: String = desc.split_whitespace().collect();
        let mut rest = compact.strip_prefix("fermion,")?;
        let mut clauses = Vec::new();
        while !rest.is_empty() {
            let (var, after) = rest.split_once('∈')?;
            let (domain, tail) = if after.starts_with('{') {
                let end = after.find('}')? + '}'.len_utf8();
                (&after[..end], &after[end..])
            } else {
                after.split_once(',').unwrap_or((after, ""))
            };
            if !(tail.is_empty() || tail.starts_with(',') || !after.starts_with('{')) {
                return None;
            }
            clauses.push((var, domain));
            rest = tail.strip_prefix(',').unwrap_or(tail);
        }
        let mut momentum = None;
        let mut site = None;
        let mut internal = None;
        for (var, domain) in clauses {
            if let Some(lattice) = domain.strip_prefix("BZ(").and_then(|s| s.strip_suffix(')')) {
                if module.symbols.get(lattice)?.kind != Kind::Lattice {
                    return None;
                }
                if momentum.replace((var, domain)).is_some() {
                    return None;
                }
            } else if !domain.starts_with('{') {
                let lattice = site_lattice(domain);
                let symbol = module.symbols.get(lattice)?;
                let Item::Given(GivenDecl {
                    identity: GivenIdentity::Lattice { description },
                    ..
                }) = &module.items[symbol.item]
                else {
                    return None;
                };
                let index = SiteIndex {
                    var: var.into(),
                    domain: domain.into(),
                    basis: lattice_basis(description)?,
                };
                if site.replace((index, lattice)).is_some() {
                    return None;
                }
            } else {
                let labels: Vec<SmolStr> = domain
                    .strip_prefix('{')?
                    .strip_suffix('}')?
                    .split(',')
                    .filter(|l| !l.is_empty())
                    .map(SmolStr::new)
                    .collect();
                if labels.is_empty() || internal.replace((var, labels)).is_some() {
                    return None;
                }
            }
        }
        let (coordinate, zone) = match (&site, momentum) {
            (Some((index, lattice)), dual) => {
                let zone = format!("BZ({lattice})");
                if dual.is_some_and(|(_, domain)| domain != zone) {
                    return None;
                }
                (index.var.as_str(), SmolStr::new(zone))
            }
            (None, Some((k, zone))) => (k, SmolStr::new(zone)),
            _ => return None,
        };
        let (base, sub) = name.split_once('_')?;
        let sub = sub
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .unwrap_or(sub);
        let declared = format!("{coordinate}{}", internal.as_ref().map_or("", |(v, _)| *v));
        let sub: String = sub.split_whitespace().collect();
        if !(sub == declared
            || internal
                .as_ref()
                .is_some_and(|(v, _)| sub == format!("{coordinate},{v}")))
            || base.is_empty()
        {
            return None;
        }
        let (internal, labels) = match internal {
            Some((v, labels)) => (Some(SmolStr::new(v)), labels),
            None => (None, Vec::new()),
        };
        Some((
            SmolStr::new(base),
            Self {
                momentum: momentum.map(|(k, _)| SmolStr::new(k)),
                site: site.map(|(index, _)| index),
                zone,
                internal,
                labels,
            },
        ))
    }

    /// Split a mode subscript into momentum and internal parts: `q↑` → (`q`, `↑`), and
    /// `qs` → (`q`, `s`) when `s` is a bound index.
    pub fn split<'a>(
        &self,
        sub: &'a str,
        bound: impl Fn(&str) -> bool,
    ) -> Option<(&'a str, ModeLabel)> {
        let Some(internal) = &self.internal else {
            return (!sub.is_empty()).then_some((sub, ModeLabel::Single));
        };
        let label_of = |value: &str| {
            if let Some(index) = self.labels.iter().position(|label| label == value) {
                Some(ModeLabel::Label(index))
            } else if internal == value || bound(value) {
                Some(ModeLabel::Var(value.into()))
            } else {
                None
            }
        };
        if let Some((coordinate, value)) = sub.rsplit_once(',') {
            return Some((coordinate, label_of(value)?));
        }
        // Longest suffix first, so an index called `in` cannot steal the end of `spin`.
        sub.char_indices().skip(1).find_map(|(at, _)| {
            let (coordinate, value) = sub.split_at(at);
            Some((coordinate, label_of(value)?))
        })
    }

    /// `2Sᶻ` of an internal label, when the labels are the spin-½ states.
    pub fn spin(&self, label: usize) -> Option<i64> {
        let spin = |l: &str| match l {
            "↑" => Some(1),
            "↓" => Some(-1),
            _ => None,
        };
        self.labels
            .iter()
            .all(|l| spin(l).is_some())
            .then(|| spin(&self.labels[label]))?
    }
}

struct Elaborator {
    verify_scaling: fn(&str, &str) -> bool,
    expanded_morphisms: BTreeMap<u32, TheoryMorphism>,
    expanded_models: Vec<SmolStr>,
    file: FileId,
    module: HirModule,
    diagnostics: Vec<Diagnostic>,
    stmt_item_ids: Vec<(SyntaxNode, Option<ItemId>)>,
    define_exprs: FxHashMap<SmolStr, ExprId>,
    define_spans: FxHashMap<SmolStr, Span>,
    topo: AbelianTopoTheory,
    /// Strip geometry (which open ends exist and how they terminate) from the `given`s.
    geom: Lattice,
    /// Largest support extent seen so far; rows closer than this to an open end are their
    /// own region classes.
    r_max: i32,
    /// Natural-unit quotient declared by `units … = 1`.
    units: UnitContext,
    /// Open strict indices and extra base dimensions declared by `given … : strict index …`
    /// and `given … : base dimension`.
    index_registry: weyl_types::IndexRegistry,
    /// Declared symmetry groups, and those a `claim X : invariant under …` has verified,
    /// each with the named operator `X` it was verified for.
    symmetries: Vec<SymmetrySpec>,
    verified_symmetries: Vec<(SmolStr, SymmetrySpec)>,
    /// `(H, span)` for every expectation value `T-Select` forced to vanish in the
    /// equilibrium state of `H`: rechecked against the final model Hamiltonian.
    equilibrium_selections: Vec<(SmolStr, Span)>,
    /// Symmetry groups whose `with` clause gives each generator's action on the modes.
    symmetry_actions: Vec<action::RawAction>,
    /// `given 𝒮 : spin rotations of (c↑, c↓)`: the group and its `(up, down)` fields.
    spin_rotations: Vec<(SmolStr, SmolStr, SmolStr)>,
    /// Declared spin groups, with spin and space fibers resolved.
    spin_groups: Vec<weyl_types::SpinGroup>,
    /// `(state, group)` for every `given ρ : equilibrium state invariant under 𝒢`.
    symmetric_states: Vec<symmetry::DeclaredState>,
    /// Declared expectation values and response tensors.
    tensor_quantities: Vec<symmetry::TensorQuantity>,
    /// Index variables bound by `for`, `Σ` or `∏` in the definition being elaborated.
    bound_indices: Vec<SmolStr>,
    /// The `Σ` and `∏` binders enclosing the expression being elaborated, outermost
    /// first: they range over every site, so a normal form taken inside one must let
    /// them coincide with other sites.
    big_op_binders: Vec<SmolStr>,
    /// Occurrences of index variables that no binder covers, in the current definition.
    free_indices: FxHashMap<SmolStr, u32>,
    track_free_indices: bool,
    /// Stabilizers labelled with anyons by the `with α ↔ S = −1` clause.
    catalog: StabilizerCatalog,
    /// Region class of the innermost enclosing binder (`for i ∈ cells(∂Λ)`, `Σ_i`), if fixed.
    region_ctx: Vec<Option<RegionClassId>>,
    /// Operator most recently claimed Hermitian; the Hamiltonian that `T-Bdy` evaluates.
    hamiltonian: Option<SmolStr>,
    deferred_condenses: Vec<DeferredCondense>,
    deferred_ham: Vec<(SmolStr, Span)>,
    deferred_conserves: Vec<(SmolStr, Vec<SmolStr>, Span)>,
    /// Exact operator equations, decided by normal form once the catalog is complete.
    deferred_equations: Vec<(ExprId, ExprId, Span)>,
    /// Indexed fermion fields and their declared coordinate and internal domains.
    indexed_fermions: FxHashMap<SmolStr, IndexedFermion>,
    /// The first declared qubit field, on whose qubits the lattice stabilizers act. The
    /// Pauli grades of any other qubit field name their field, so two fields at one site
    /// are distinct qubits, as they are in the normal forms.
    primary_qubit: Option<SmolStr>,
    /// `define E_σ(k) ≔ one-particle dispersion of H`: band functions by family base,
    /// with the operator whose bands they are and the subscript they are indexed by.
    band_functions: FxHashMap<SmolStr, (SmolStr, Option<SmolStr>)>,
    /// Momenta bound by the quadratic form being read (`Σ_q` over a Brillouin zone).
    momentum_binders: std::cell::RefCell<Vec<SmolStr>>,
    /// Set while reading a momentum function that names a Cartesian `k_y`. Harmonics are
    /// read in lattice coordinates, where the second component is `k·a₂`; that is `k_y a`
    /// on a Cartesian lattice but not on a hexagonal one, so claims decided in the
    /// hexagonal basis refuse such functions (`k_1`, `k_2`, `k_3` name `k·a_i` anywhere).
    cartesian_ky: std::cell::Cell<bool>,
    /// Quadratic operators whose band structure was read with a Cartesian `k_y`.
    cartesian_ky_bands: rustc_hash::FxHashSet<SmolStr>,
    /// The declared mode fields (fermion, boson, Majorana, spin-S, ℤ_N parafermion) in
    /// declaration order.
    mode_fields: Vec<(SmolStr, fermi::Species)>,
    /// The lattice shapes of [`Self::sites_wrap`], with the item count they were read
    /// at: items are only appended, and those replaced in place are never lattices or
    /// fields, so an unchanged count means unchanged shapes.
    sites_wrap: std::cell::RefCell<Option<(usize, fermi::Wrap)>>,
}

impl Elaborator {
    /// The species of a declared mode field.
    /// A field whose generators act on one site: a mode field or a qubit field.
    fn is_site_field(&self, name: &str) -> bool {
        self.species_of(name).is_some()
            || self
                .module
                .symbols
                .get(name)
                .is_some_and(|s| s.is_generator)
    }

    fn species_of(&self, field: &str) -> Option<fermi::Species> {
        self.mode_fields
            .iter()
            .find(|(f, _)| f == field)
            .map(|(_, s)| *s)
    }

    fn run(&mut self, root: &SyntaxNode, mut graph: Option<&mut incremental::ItemGraph>) {
        let stmts: Vec<SyntaxNode> = root.children();

        // =====================================================================
        // Pass 1: Symbol Collection (scan all `given`, `define`, `expand`, `estimate` headers)
        // =====================================================================
        for stmt in &stmts {
            match stmt.kind() {
                SyntaxKind::ModelStmt => {
                    let text = stmt.trimmed_text();
                    let title = text
                        .strip_prefix("model")
                        .unwrap_or(&text)
                        .trim()
                        .to_string();
                    self.module.model_title = Some(title);
                    self.stmt_item_ids.push((stmt.clone(), None));
                }
                SyntaxKind::GivenStmt => {
                    let item = self.collect_given(stmt);
                    let id = self.alloc_item(item, stmt.span(self.file));
                    self.register_given_symbols(id, stmt.span(self.file));
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::DefineStmt => {
                    let placeholder_expr = self.module.exprs.alloc(Expr::Number(0));
                    let (decl, full_name) = self.collect_define_header(stmt, placeholder_expr);
                    let span = stmt.span(self.file);
                    let id = self.alloc_item(Item::Define(decl.clone()), span);
                    self.module.symbols.insert(SymbolInfo {
                        name: decl.name.clone(),
                        kind: Kind::Op,
                        item: id,
                        span,
                        is_generator: false,
                        is_function: decl.is_function,
                        is_indexed_family: decl.index_param.is_some(),
                        is_small_param: false,
                        is_integer_param: false,
                        is_real_param: false,
                        boundary_termination: None,
                    });
                    if full_name != decl.name {
                        self.module.symbols.insert(SymbolInfo {
                            name: full_name,
                            kind: Kind::Op,
                            item: id,
                            span,
                            is_generator: false,
                            is_function: decl.is_function,
                            is_indexed_family: false,
                            is_small_param: false,
                            is_integer_param: false,
                            is_real_param: false,
                            boundary_termination: None,
                        });
                    }
                    self.define_spans.insert(decl.name.clone(), span);
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::ExpandStmt => {
                    let name = extract_expand_lhs(stmt);
                    let placeholder = self.module.exprs.alloc(Expr::Number(0));
                    let span = stmt.span(self.file);
                    let id = self.alloc_item(
                        Item::Expand(ExpandDecl {
                            name: name.clone(),
                            method: ExpansionMethod::Pcut,
                            target: placeholder,
                            around: placeholder,
                            primary_trunc: Trunc::exact(),
                            zeroed: Vec::new(),
                            point: Vec::new(),
                            integers: Default::default(),
                            alt_trunc: None,
                            sector: None,
                        }),
                        span,
                    );
                    self.module.symbols.insert(SymbolInfo {
                        name,
                        kind: Kind::Op,
                        item: id,
                        span,
                        is_generator: false,
                        is_function: false,
                        is_indexed_family: false,
                        is_small_param: false,
                        is_integer_param: false,
                        is_real_param: false,
                        boundary_termination: None,
                    });
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::EstimateStmt => {
                    let decl = EstimateDecl {
                        targets: extract_estimate_targets(stmt),
                        source: SmolStr::new(""),
                        method: String::new(),
                        var: SmolStr::new("x"),
                        // A malformed clause is reported in pass 2; the names stay bare.
                        at: parse_estimate_at(&stmt.trimmed_text()).unwrap_or_default(),
                    };
                    let targets = decl.qualified_targets();
                    let span = stmt.span(self.file);
                    let id = self.alloc_item(Item::Estimate(decl), span);
                    for t in targets {
                        self.module.symbols.insert(SymbolInfo {
                            name: t,
                            kind: Kind::Real,
                            item: id,
                            span,
                            is_generator: false,
                            is_function: false,
                            is_indexed_family: false,
                            is_small_param: false,
                            is_integer_param: false,
                            is_real_param: true,
                            boundary_termination: None,
                        });
                    }
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::ClaimStmt => {
                    let id = self.alloc_item(
                        Item::Claim(ClaimDecl {
                            clauses: Vec::new(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::CompareStmt => {
                    let id = self.alloc_item(
                        Item::Compare(CompareDecl {
                            order: None,
                            free_fermion_point: None,
                            target: SmolStr::new(""),
                            reference: String::new(),
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::UnitsStmt => {
                    self.collect_units(&stmt.trimmed_text(), stmt.span(self.file));
                    let id = self.alloc_item(
                        Item::Units(UnitsDecl {
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::CheckStmt => {
                    let id = self.alloc_item(
                        Item::Check(CheckDecl {
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::RequireStmt => {
                    let id = self.alloc_item(
                        Item::Require(RequireDecl {
                            raw: stmt.trimmed_text(),
                            kind: RequireKind::Raw,
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::SolveStmt => {
                    let id = self.alloc_item(
                        Item::Solve(SolveDecl {
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::TheoremStmt => {
                    let id = self.alloc_item(
                        Item::Theorem(TheoremDecl {
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                _ => {
                    self.stmt_item_ids.push((stmt.clone(), None));
                }
            }
        }

        // =====================================================================
        // Pass 2: Structural Disambiguation, Type Synthesis & Global Rules
        // =====================================================================
        let pairs = self.stmt_item_ids.clone();
        if let Some(g) = graph.as_deref_mut() {
            g.prepare(self);
        }

        // Stage 2 (structure expansion): strip geometry, then the stabilizer families and the
        // anyon labelling. Families are elaborated once up front so that every generator met
        // in the main pass can be given its syndrome against the complete catalog.
        self.init_geometry();
        self.init_topological_order();
        self.collect_physical_givens();
        if let Some(families) = graph.as_ref().and_then(|g| g.families()) {
            self.module.families = families;
        } else {
            let diag_mark = self.diagnostics.len();
            // Only the family templates survive this preliminary elaboration; its expressions
            // and types (synthesized without a catalog) are discarded.
            let saved = (
                self.module.exprs.clone(),
                self.module.types.clone(),
                self.module.spans.clone(),
                self.module.interner.clone(),
            );
            for (stmt, item_id_opt) in &pairs {
                if let Some(item_id) = item_id_opt
                    && stmt.kind() == SyntaxKind::DefineStmt
                    && matches!(&self.module.items[*item_id],
                    Item::Define(d) if d.index_param.is_some() && d.domain.is_some())
                {
                    self.elaborate_define(stmt, *item_id);
                }
            }
            self.diagnostics.truncate(diag_mark);
            (
                self.module.exprs,
                self.module.types,
                self.module.spans,
                self.module.interner,
            ) = saved;
            self.define_exprs.clear();
        }
        self.rebuild_catalog();

        for (stmt, item_id_opt) in pairs {
            let Some(item_id) = item_id_opt else { continue };
            match stmt.kind() {
                SyntaxKind::GivenStmt => {
                    self.elaborate_response_given(item_id, stmt.span(self.file))
                }
                SyntaxKind::DefineStmt => match graph.as_deref_mut() {
                    Some(g) => g.define(self, &stmt, item_id),
                    None => self.elaborate_define(&stmt, item_id),
                },
                SyntaxKind::ExpandStmt => self.elaborate_expand(&stmt, item_id),
                SyntaxKind::EstimateStmt => self.elaborate_estimate(&stmt, item_id),
                SyntaxKind::CompareStmt => self.elaborate_compare(&stmt, item_id),
                SyntaxKind::ClaimStmt => self.elaborate_claim(&stmt, item_id),
                SyntaxKind::RequireStmt => self.elaborate_require(&stmt, item_id),
                _ => {}
            }
        }

        // Stage 6 (global rules). `T-Bdy` runs first because `T-Ham` needs the proven
        // boundary condensates to decide which boundary charges are absorbed.
        self.run_global_rules();
        self.module.catalog = self.catalog.clone();
    }

    /// Record a use of the index variable of `site` for the `E0210` check.
    fn note_index_use(&mut self, site: &SiteExpr) {
        if !self.track_free_indices {
            return;
        }
        let var = match site {
            SiteExpr::Indexed { var, .. } | SiteExpr::Var(var) => var,
            SiteExpr::Raw(_) => return,
        };
        if var.parse::<i32>().is_err() && !self.bound_indices.contains(var) {
            *self.free_indices.entry(var.clone()).or_insert(0) += 1;
        }
    }

    /// Re-intern an operator type with its strict indices replaced.
    fn with_strict(
        &mut self,
        typed: &Typed,
        f: impl FnOnce(&weyl_types::StrictIndices) -> weyl_types::StrictIndices,
    ) -> Typed {
        let Some(op_id) = typed.ty.as_op() else {
            return typed.clone();
        };
        let mut op = self.module.interner.get_op(op_id).clone();
        op.reps.spacetime = f(&op.reps.spacetime);
        let id = self.module.interner.intern_op(op);
        Typed::new(Ty::op(id), typed.err.clone())
    }

    /// The strict indices of one Cartesian component (`Sᶻ_i`, `σˣ_i`) of the vector field
    /// `field`. A component keeps the field's dimension and its 𝒯 and 𝒫 characters; its
    /// rotational kind belongs to the whole vector, so an axial component is 𝒫-even like a
    /// scalar and a polar one 𝒫-odd like a pseudoscalar. Products of components (`Sˣ Sʸ`,
    /// `[Sˣ, Sʸ] = i Sᶻ`) then compare by parity, not by rank.
    fn component_strict(&self, field: &str) -> Option<weyl_types::StrictIndices> {
        let mut strict = self.module.types.named_strict.get(field)?.clone();
        strict.vector_kind = match strict.vector_kind {
            weyl_types::VectorKind::Axial => weyl_types::VectorKind::Scalar,
            weyl_types::VectorKind::Polar => weyl_types::VectorKind::PseudoScalar,
            kind => kind,
        };
        Some(strict)
    }

    fn alloc_item(&mut self, item: Item, span: Span) -> ItemId {
        let id = self.module.items.alloc(item);
        self.module.spans.items.insert(id, span);
        id
    }

    fn alloc_expr(&mut self, expr: Expr, span: Span) -> ExprId {
        // The equal-time expression rules have no implicit interpretation in the
        // covariant or correlation formalisms. A bare reference retains its type.
        let parallel = |id: &ExprId| {
            self.module
                .types
                .get_expr(*id)
                .is_some_and(|t| t.ty.outside_operators())
        };
        let outside = match &expr {
            Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Comm { lhs: a, rhs: b, .. } => parallel(a) || parallel(b),
            Expr::Sum { body, .. }
            | Expr::Prod { body, .. }
            | Expr::Pow { base: body, .. }
            | Expr::Adjoint(body)
            | Expr::Neg(body)
            | Expr::Act { on: body, .. }
            | Expr::Scale(_, body) => parallel(body),
            Expr::Braket { op, .. } => op.as_ref().is_some_and(parallel),
            Expr::Call { args, .. } => args.iter().any(parallel),
            _ => false,
        };
        if outside {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    "this operation has no typing rule for a covariant or correlation operand",
                )
                .with_primary_label(span, "operand belongs to a different formalism"),
            );
        }
        let id = self.module.exprs.alloc(expr);
        self.module.spans.exprs.insert(id, span);
        id
    }

    // =========================================================================
    // Pass 1 helpers
    // =========================================================================

    fn collect_given(&mut self, stmt: &SyntaxNode) -> Item {
        let mut names = Vec::new();
        let mut type_desc = String::new();
        let mut with_desc = String::new();

        for child in stmt.children() {
            match child.kind() {
                SyntaxKind::NameList => {
                    for elem in child.significant_children() {
                        if let SyntaxElement::Node(n) = elem {
                            let s = compact_atom_name(&n);
                            if !s.is_empty() {
                                names.push(SmolStr::new(s));
                            }
                        } else if let SyntaxElement::Token(t) = elem
                            && t.kind() == TokenKind::Ident
                        {
                            names.push(SmolStr::new(t.text()));
                        }
                    }
                }
                SyntaxKind::TypeDesc => {
                    type_desc = uncommented(&child).trim().to_owned();
                }
                SyntaxKind::WithClause => {
                    with_desc = child.trimmed_text();
                }
                _ => {}
            }
        }

        if type_desc
            .split(',')
            .next()
            .is_some_and(|head| head.trim() == "fermion")
            && type_desc.contains('∈')
        {
            let fields = names
                .iter()
                .map(|name| IndexedFermion::parse(name, &type_desc, &self.module))
                .collect::<Option<Vec<_>>>();
            if let Some(fields) = fields
                && let Some((_, first)) = fields.first()
            {
                let on_sites = first
                    .site
                    .as_ref()
                    .map_or_else(|| first.zone.clone(), |site| site.domain.clone());
                for (name, (base, field)) in names.iter_mut().zip(fields) {
                    *name = base.clone();
                    self.indexed_fermions.insert(base, field);
                }
                return Item::Given(GivenDecl {
                    names,
                    kind: Kind::Algebra,
                    identity: GivenIdentity::FermionField { on_sites },
                });
            }
            self.construction_error(
                format!("invalid indexed fermion declaration `{type_desc}`"),
                stmt.span(self.file),
            );
        }

        let lower = type_desc.to_lowercase();
        // A spin label on a particle (`spin-3/2 fermion`) names its multiplet, not a spin
        // algebra: the particle species decides the statistics.
        let particle = ["fermion", "boson", "majorana"]
            .iter()
            .any(|p| lower.contains(p));
        // A spin label on a vector (`spin-½ axial vector`) names how it transforms, not
        // a spin on lattice sites.
        let vector = lower.contains("vector");
        // The species is a word of the description before its sites: `boson on …`,
        // `spin-1 boson on …`.
        let boson = lower
            .split_once(" on ")
            .map_or(lower.as_str(), |(species, _)| species)
            .split_whitespace()
            .any(|w| matches!(w, "boson" | "bosons" | "bosonic"));
        // States and tensors that the spin-group selection rules speak about.
        let is_symmetry_given =
            self.collect_symmetry_given(&names, &format!("{type_desc} {with_desc}"));
        // A finite cluster (`open chain of 2 sites`, `ring of 6 sites`, `dimer`) is a lattice.
        let is_cluster = lower.split(|c: char| !c.is_alphanumeric()).any(|w| {
            matches!(
                w,
                "chain" | "ring" | "dimer" | "trimer" | "tetramer" | "cluster"
            )
        });
        let (kind, identity) = if let Some(clause) = states::response_declaration(&type_desc) {
            (Kind::State, GivenIdentity::Response { clause })
        } else if matches!(lower.as_str(), "sector" | "symmetry sector") {
            (Kind::Sector, GivenIdentity::Other(type_desc))
        } else if let Some(model) = morphism::model_description(&type_desc) {
            (Kind::Model, model)
        } else if let Some(state) = self
            .symmetric_states
            .iter()
            .rev()
            .find(|state| names.contains(&state.name))
        {
            (Kind::State, GivenIdentity::Carrier(Ty::State(state.ty())))
        } else if let Some((kind, ty)) = states::carrier(&lower) {
            (kind, GivenIdentity::Carrier(ty))
        } else if is_symmetry_given {
            (Kind::Real, GivenIdentity::Other(type_desc.clone()))
        } else if let Some(rest) = lower.trim().strip_prefix("strict index") {
            match strict::parse_index_kind(rest) {
                Some(index_kind) => {
                    for name in &names {
                        self.index_registry
                            .register_slot(name.clone(), index_kind.clone());
                    }
                    (Kind::Real, GivenIdentity::StrictIndex { kind: index_kind })
                }
                None => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            format!("`{}` is not a strict-index group", rest.trim()),
                        )
                        .with_primary_label(stmt.span(self.file), "unknown index group")
                        .with_help("write `strict index ℤ` (additive), `strict index ℤ₂` (cyclic) or `strict index tag`"),
                    );
                    (Kind::Real, GivenIdentity::Other(type_desc))
                }
            }
        } else if lower.trim() == "base dimension" {
            let slot = names
                .iter()
                .map(|n| self.index_registry.register_dim(n.to_lowercase()))
                .last()
                .unwrap_or(0);
            (Kind::Real, GivenIdentity::BaseDimension { slot })
        } else if lower.contains("lattice") || is_cluster {
            (
                Kind::Lattice,
                GivenIdentity::Lattice {
                    description: if with_desc.is_empty() {
                        type_desc
                    } else {
                        format!("{type_desc} {with_desc}")
                    },
                },
            )
        } else if lower.contains("boundary") || lower.contains("smooth termination") {
            let term = if lower.contains("smooth") {
                BoundaryTermination::Smooth
            } else {
                BoundaryTermination::Rough
            };
            let dangling = crate::lattice::dangling_edges(&type_desc).map(|(label, _)| label);
            let host = extract_word_after(&type_desc, "of")
                .filter(|h| !h.is_empty())
                .or_else(|| self.declared_lattice())
                .unwrap_or_default();
            (
                Kind::SiteSet,
                GivenIdentity::Boundary {
                    host,
                    termination: term,
                    dangling_edge_prefix: dangling,
                    description: type_desc,
                },
            )
        } else if lower.contains("parafermion") {
            let on_sites = SmolStr::new(
                type_desc
                    .split_once(" on ")
                    .map_or("vertices(Λ)", |(_, s)| s.trim()),
            );
            let name = names.first().cloned().unwrap_or_default();
            let max = weyl_canonical::MAX_PARAFERMION_ORDER;
            let n = strict::parafermion_order(&lower)
                .filter(|&n| n <= max)
                .unwrap_or_else(|| {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "`{name}`: a parafermion field needs its ℤ_N order, 2 ≤ N ≤ {max}"
                            ),
                        )
                        .with_primary_label(stmt.span(self.file), "order missing or out of range")
                        .with_help("write e.g. `given χ : ℤ_3 parafermion on vertices(Λ)`"),
                    );
                    3
                });
            (
                Kind::Algebra,
                GivenIdentity::ParafermionField { on_sites, n },
            )
        } else if let Some(two_s) = (!particle && !vector)
            .then(|| strict::spin_label(&lower).filter(|&t| t != 1))
            .flatten()
            .or_else(|| {
                if particle || vector {
                    return None;
                }
                let label = strict::malformed_spin_label(&lower)?;
                let name = names.first().cloned().unwrap_or_default();
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{name}`: `spin-{label}` is not a spin; S is a positive integer or half-integer"),
                    )
                    .with_primary_label(stmt.span(self.file), "unsupported spin label")
                    .with_help("write e.g. `spin-1` or `spin-3/2`"),
                );
                Some(2)
            })
        {
            let max = weyl_canonical::MAX_TWO_S;
            let two_s = if two_s > max {
                let name = names.first().cloned().unwrap_or_default();
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{name}`: spin S = {} exceeds the largest supported S = {}",
                            if two_s % 2 == 0 {
                                format!("{}", two_s / 2)
                            } else {
                                format!("{two_s}/2")
                            },
                            max / 2
                        ),
                    )
                    .with_primary_label(stmt.span(self.file), "spin out of range"),
                );
                max
            } else {
                two_s
            };
            let on_sites = SmolStr::new(
                type_desc
                    .split_once(" on ")
                    .map_or("vertices(Λ)", |(_, s)| s.trim()),
            );
            (
                Kind::Algebra,
                GivenIdentity::SpinField {
                    on_sites,
                    two_s,
                    identity: strict::parse_physical_identity(
                        &format!("{type_desc} {with_desc}"),
                        &self.index_registry,
                    ),
                },
            )
        } else if lower.contains("majorana") || boson {
            let on_sites = type_desc.split_once(" on ").map_or_else(
                || self.declared_lattice().map(|l| SmolStr::new(format!("vertices({l})"))).unwrap_or_default(),
                |(_, s)| SmolStr::new(s.trim()),
            );
            let identity = if boson {
                GivenIdentity::BosonField { on_sites }
            } else {
                GivenIdentity::MajoranaField { on_sites }
            };
            (Kind::Algebra, identity)
        } else if lower.contains("fermion") {
            let on_sites = type_desc.split_once(" on ").map_or_else(
                || {
                    self.declared_lattice()
                        .map(|l| format!("vertices({l})"))
                        .unwrap_or_default()
                },
                |(_, s)| s.trim().to_string(),
            );
            (
                Kind::Algebra,
                GivenIdentity::FermionField {
                    on_sites: on_sites.into(),
                },
            )
        } else if lower.contains("qubit")
            || (!vector && (lower.contains("spin-½") || lower.contains("spin-1/2")))
        {
            if self.primary_qubit.is_none() {
                self.primary_qubit = names.first().cloned();
            }
            (
                Kind::Algebra,
                GivenIdentity::QubitField {
                    on_sites: SmolStr::new(
                        type_desc
                            .split_once(" on ")
                            .map_or("edges(Λ)", |(_, s)| s.trim()),
                    ),
                    identity: strict::parse_physical_identity(
                        &format!("{type_desc} {with_desc}"),
                        &self.index_registry,
                    ),
                },
            )
        } else if lower.contains("spin rotations of") {
            // SU(2) acting on a pair of fermion fields as a doublet.
            let name = names.first().cloned().unwrap_or_default();
            let fields: Vec<SmolStr> = type_desc
                .split_once(" of ")
                .map(|(_, rest)| rest.trim().trim_start_matches('(').trim_end_matches(')'))
                .unwrap_or("")
                .split(',')
                .map(|f| SmolStr::new(f.split_whitespace().collect::<String>()))
                .filter(|f| !f.is_empty())
                .collect();
            if let [up, down] = &fields[..] {
                self.spin_rotations
                    .push((name.clone(), up.clone(), down.clone()));
            } else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!(
                            "`{name}`: spin rotations act on exactly two fields, an up and a down"
                        ),
                    )
                    .with_primary_label(stmt.span(self.file), "not a doublet")
                    .with_help("write `given 𝒮 : spin rotations of (c↑, c↓)`"),
                );
            }
            (
                Kind::Group,
                GivenIdentity::Symmetry(weyl_types::SymmetrySpec {
                    name,
                    ..Default::default()
                }),
            )
        } else if lower.contains("spin group") {
            // A spin group acts separately on the spin and space fibers. The
            // declaration is validated here; the coarse 𝒫/𝒯 rules see its pull-back.
            let name = names.first().cloned().unwrap_or_default();
            let text = format!("{type_desc} {with_desc}");
            let spec = match weyl_types::SpinGroup::parse(name.clone(), &text) {
                Ok(group) => {
                    let spec = strict::spin_group_pullback(&group);
                    self.spin_groups.push(group);
                    spec
                }
                Err(err) => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0520,
                            format!("the spin group `{name}` is not well formed: {err}"),
                        )
                        .with_primary_label(stmt.span(self.file), "invalid spin-group generator")
                        .with_help(
                            "write each generator as `[spin ‖ space]`, e.g. `[C₂x ‖ C₄z]` or `[𝒯_s C₂⊥ ‖ 𝒯_r]` (with `spin rotations about z`)",
                        ),
                    );
                    weyl_types::SymmetrySpec {
                        name,
                        ..Default::default()
                    }
                }
            };
            (Kind::Group, GivenIdentity::Symmetry(spec))
        } else if let Some(spec) = names
            .first()
            .and_then(|n| strict::parse_symmetry(n, &format!("{type_desc} {with_desc}")))
        {
            match action::parse_action(&spec.name, &with_desc) {
                Some(Ok(raw)) => self.symmetry_actions.push(raw),
                Some(Err(err)) => self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!("the action of `{}` is not well formed: {err}", spec.name),
                    )
                    .with_primary_label(stmt.span(self.file), "invalid generator action")
                    .with_help(
                        "write each generator as `P : (c↑_i, c↓_i) ↦ (c↑_{3−i}, c↓_{3−i})`, separated by commas",
                    ),
                ),
                None => {}
            }
            (Kind::Group, GivenIdentity::Symmetry(spec))
        } else if lower.contains("positive integer") {
            (Kind::Nat, GivenIdentity::PositiveInteger)
        } else if lower.contains("integer") {
            (Kind::Int, GivenIdentity::Integer)
        } else if lower.contains("small parameter") {
            (Kind::Real, GivenIdentity::SmallParameter)
        } else if lower.contains("real") {
            (Kind::Real, GivenIdentity::RealNumber)
        } else if lower.contains("topological order") {
            let mut excitations = Vec::new();
            if !with_desc.is_empty() {
                let body = with_desc.strip_prefix("with").unwrap_or(&with_desc);
                for part in body.split(',') {
                    if let Some((lhs, rhs)) =
                        part.split_once('↔').or_else(|| part.split_once("<->"))
                    {
                        excitations.push((SmolStr::new(lhs.trim()), rhs.trim().to_string()));
                    }
                }
            }
            // The gauge group is what is written inside `D(…)`.
            let compact: String = type_desc.split_whitespace().collect();
            let group_name = match compact
                .split_once("D(")
                .and_then(|(_, r)| r.split_once(')'))
            {
                Some((inner, _)) => SmolStr::new(inner.replace("Z2", "ℤ₂")),
                None => SmolStr::new("G"),
            };
            (
                Kind::Topo,
                GivenIdentity::TopoOrder {
                    group_name,
                    excitations,
                },
            )
        } else {
            let parsed_phys =
                strict::parse_physical_identity_checked(&type_desc, &self.index_registry);
            if let Some(strict) = parsed_phys.strict {
                for unknown in parsed_phys.unknown_clauses {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "unrecognized physical identity clause `{unknown}` in `given` declaration"
                            ),
                        )
                        .with_primary_label(
                            stmt.span(self.file),
                            format!("unknown modifier `{unknown}`"),
                        ),
                    );
                }
                (
                    Kind::Real,
                    GivenIdentity::Physical {
                        strict,
                        description: type_desc,
                    },
                )
            } else {
                (Kind::Real, GivenIdentity::Other(type_desc))
            }
        };

        Item::Given(GivenDecl {
            names,
            kind,
            identity,
        })
    }

    fn register_given_symbols(&mut self, id: ItemId, span: Span) {
        let Item::Given(decl) = self.module.items[id].clone() else {
            return;
        };
        // `given E : energy ± σ from neural potential M`: a quantity known only with an
        // epistemic uncertainty from an outside source (`T-Gate` may gate on it).
        let declared_epi = match &decl.identity {
            GivenIdentity::Physical { description, .. } => {
                description.split_once('±').map(|(_, after)| {
                    match after.split_once(" from ").map(|(_, s)| s.trim()) {
                        Some(s) if s.to_lowercase().starts_with("neural potential") => {
                            EpiKind::from_source(
                                EpiSource::NeuralPotential {
                                    model: s["neural potential".len()..].trim().to_string(),
                                },
                                EpiMethod::JointEnsemble,
                            )
                        }
                        Some(s) => EpiKind::from_source(
                            EpiSource::External(s.to_string()),
                            EpiMethod::ConservativeBound,
                        ),
                        None => EpiKind::from_source(
                            EpiSource::External(
                                decl.names
                                    .first()
                                    .map(|n| n.to_string())
                                    .unwrap_or_default(),
                            ),
                            EpiMethod::ConservativeBound,
                        ),
                    }
                })
            }
            _ => None,
        };
        for name in &decl.names {
            // A field whose ℤ_N clashes with an earlier one keeps its generator type
            // but gets no normal form: its products with the others are undefined.
            let mut clash = false;
            let species = match decl.identity {
                GivenIdentity::FermionField { .. } => Some(fermi::Species::Fermion),
                GivenIdentity::BosonField { .. } => Some(fermi::Species::Boson),
                GivenIdentity::MajoranaField { .. } => Some(fermi::Species::Majorana),
                GivenIdentity::SpinField { two_s, .. } => Some(fermi::Species::Spin(two_s)),
                GivenIdentity::ParafermionField { n, .. } => {
                    // One ℤ_N per program: parafermions of different orders have no
                    // common exchange phase.
                    if let Some((other, m)) = self.mode_fields.iter().find_map(|(f, s)| match s {
                        fermi::Species::Parafermion(m) if *m != n => Some((f.clone(), *m)),
                        _ => None,
                    }) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "`{name}` is a ℤ_{n} parafermion but `{other}` is a ℤ_{m} parafermion; a program uses one ℤ_N"
                                ),
                            )
                            .with_primary_label(span, "parafermion order differs"),
                        );
                        clash = true;
                    }
                    Some(fermi::Species::Parafermion(n))
                }
                _ => None,
            };
            let is_gen =
                species.is_some() || matches!(decl.identity, GivenIdentity::QubitField { .. });
            if let Some(species) = species.filter(|_| !clash) {
                self.mode_fields.push((name.clone(), species));
            }
            let is_small = matches!(decl.identity, GivenIdentity::SmallParameter);
            let is_int = matches!(
                decl.identity,
                GivenIdentity::PositiveInteger | GivenIdentity::Integer
            );
            let is_real = matches!(decl.identity, GivenIdentity::RealNumber);
            let bterm = match decl.identity {
                GivenIdentity::Boundary { termination, .. } => Some(termination),
                _ => None,
            };
            self.module.symbols.insert(SymbolInfo {
                name: name.clone(),
                kind: decl.kind,
                item: id,
                span,
                is_generator: is_gen,
                is_function: false,
                is_indexed_family: false,
                is_small_param: is_small,
                is_integer_param: is_int,
                is_real_param: is_real,
                boundary_termination: bterm,
            });

            // Record initial scalar/parameter types in TypeTable for `weylc explain`
            match &decl.identity {
                GivenIdentity::LatticeModel { .. } => {
                    self.module.types.set_item(
                        id,
                        name.clone(),
                        Typed::exact(Ty::Theory(weyl_types::TheoryTy::Lattice)),
                    );
                }
                GivenIdentity::Carrier(ty) => {
                    self.module
                        .types
                        .set_item(id, name.clone(), Typed::exact(ty.clone()));
                }
                GivenIdentity::PositiveInteger => {
                    self.module.types.set_item(
                        id,
                        name.clone(),
                        Typed::exact(Ty::Scalar(ScalarTy::Nat)),
                    );
                }
                GivenIdentity::Integer => {
                    self.module.types.set_item(
                        id,
                        name.clone(),
                        Typed::exact(Ty::Scalar(ScalarTy::Int)),
                    );
                }
                GivenIdentity::RealNumber
                | GivenIdentity::SmallParameter
                | GivenIdentity::Physical { .. } => {
                    let typed = match &declared_epi {
                        Some(epi) => {
                            Typed::new(Ty::Scalar(ScalarTy::Real), Err::epistemic(epi.clone()))
                        }
                        None => Typed::exact(Ty::Scalar(ScalarTy::Real)),
                    };
                    self.module.types.set_item(id, name.clone(), typed);
                }
                _ => {}
            }
        }
    }

    fn collect_define_header(&self, stmt: &SyntaxNode, body: ExprId) -> (DefineDecl, SmolStr) {
        let sig = stmt.significant_children();
        let mut base_name = SmolStr::new("");
        let mut full_name = SmolStr::new("");
        let mut index_param = None;
        let mut is_function = false;
        let mut fn_params = Vec::new();
        let mut domain = None;

        // First non-keyword child is LHS name / PostfixAtom
        for elem in &sig {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::ColonEq => break,
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::ParenExpr => {
                    is_function = true;
                    for tok in n.descendants_tokens() {
                        if tok.kind() == TokenKind::Ident {
                            fn_params.push(SmolStr::new(tok.text()));
                        }
                    }
                }
                SyntaxElement::Node(n) => {
                    let (b, idx, full) = split_define_lhs(n);
                    base_name = b;
                    index_param = idx;
                    full_name = full;
                }
                SyntaxElement::Token(t) if t.kind() == TokenKind::Ident => {
                    base_name = SmolStr::new(t.text());
                    full_name = base_name.clone();
                }
                _ => {}
            }
        }

        // Check for `ForClause`
        for child in stmt.children() {
            if child.kind() == SyntaxKind::ForClause {
                domain = Some(self.for_clause_domain(&child));
            }
        }

        // If `for` clause is NOT present and `index_param` looks like a name suffix (`H_eff`, `E_bulk`),
        // keep full name as the canonical symbol name.
        if domain.is_none() && index_param.is_some() {
            base_name = full_name.clone();
            index_param = None;
        }

        (
            DefineDecl {
                name: base_name,
                index_param,
                domain,
                is_function,
                fn_params,
                body,
            },
            full_name,
        )
    }

    // =========================================================================
    // Pass 2: Expression Elaboration & Type Synthesis
    // =========================================================================

    fn elaborate_define(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let sig = stmt.significant_children();
        let colon_eq_pos = sig
            .iter()
            .position(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::ColonEq));
        let Some(pos) = colon_eq_pos else { return };

        let rhs_elems: Vec<SyntaxElement> = sig[pos + 1..]
            .iter()
            .take_while(
                |e| !matches!(e, SyntaxElement::Node(n) if n.kind() == SyntaxKind::ForClause),
            )
            .cloned()
            .collect();

        let decl_clone = match &self.module.items[item_id] {
            Item::Define(d) => d.clone(),
            _ => return,
        };

        let ctx = match &decl_clone.domain {
            Some(DomainExpr::Cells(b)) => self.geom.region_of(b),
            _ => None,
        };
        self.region_ctx.push(ctx);
        self.bound_indices.clear();
        self.free_indices.clear();
        self.bound_indices.extend(decl_clone.index_param.clone());
        self.bound_indices
            .extend(decl_clone.fn_params.iter().cloned());
        self.track_free_indices = true;
        let body_id = if rhs_elems.len() == 1 {
            if let SyntaxElement::Node(n) = &rhs_elems[0] {
                if n.kind() == SyntaxKind::BridgeExpr {
                    self.elaborate_construction(n, &decl_clone.name)
                } else {
                    self.elaborate_expr(n)
                }
            } else {
                let raw = rhs_elems
                    .iter()
                    .map(elem_text)
                    .collect::<Vec<_>>()
                    .join(" ");
                self.alloc_expr(Expr::Phrase(raw), stmt.span(self.file))
            }
        } else {
            // Check for phrase like `one-particle dispersion of H_eff`
            let full_rhs = rhs_elems
                .iter()
                .map(elem_text)
                .collect::<Vec<_>>()
                .join(" ");
            let id = self.alloc_expr(Expr::Phrase(full_rhs.clone()), stmt.span(self.file));
            // Dispersion is derived from the named Hamiltonian expansion.
            let source = extract_word_after(&full_rhs, "of").unwrap_or_default();
            if full_rhs.contains("dispersion")
                && let Some(bands) = self.module.band_structures.get(source.as_str())
            {
                // The bands of a quadratic momentum-space operator, one per internal label.
                let (base, index) = match decl_clone.name.split_once('_') {
                    Some((base, index)) if bands.labels.len() > 1 => {
                        (SmolStr::new(base), Some(SmolStr::new(index)))
                    }
                    _ => (decl_clone.name.clone(), None),
                };
                let strict = self.module.types.named_strict.get(source.as_str()).cloned();
                if let Some(strict) = strict {
                    for label in &bands.labels {
                        let name = match &index {
                            Some(_) => SmolStr::new(format!("{base}_{label}")),
                            None => base.clone(),
                        };
                        self.module.types.named_strict.insert(name, strict.clone());
                    }
                }
                let err = self
                    .module
                    .types
                    .named_types
                    .get(source.as_str())
                    .map_or_else(Err::exact, |t| t.err.clone());
                self.band_functions
                    .insert(base, (SmolStr::new(&source), index));
                self.module
                    .types
                    .set_expr(id, Typed::new(Ty::Scalar(ScalarTy::Real), err));
            } else if full_rhs.contains("dispersion") {
                let input = self.module.types.named_types.get(&source);
                if input.is_some_and(|t| t.ty.outside_operators()) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("dispersion requires a Hamiltonian expansion, got `{source}`"),
                        )
                        .with_primary_label(
                            stmt.span(self.file),
                            "operand belongs to a different formalism",
                        ),
                    );
                }
                let err = input.map_or_else(Err::exact, |t| t.err.clone());
                let vars = if err.trunc.vars.is_empty() {
                    VarSet::new(vec![SmolStr::new("x")])
                } else {
                    err.trunc.vars.clone()
                };
                self.module.types.set_expr(
                    id,
                    Typed::new(
                        Ty::Series {
                            base: ScalarTy::Real,
                            vars,
                            val: Valuation::constant(),
                        },
                        err,
                    ),
                );
            }
            id
        };

        self.region_ctx.pop();
        self.track_free_indices = false;
        let body_strict = self.strict_of(body_id);
        self.module
            .types
            .named_strict
            .insert(decl_clone.name.clone(), body_strict);
        // E0210: an index that appears repeatedly must be bound by `for`, `Σ` or `∏`; there
        // is no implicit Einstein summation.
        let mut repeated: Vec<SmolStr> = self
            .free_indices
            .iter()
            .filter(|(var, count)| {
                **count >= 2
                    && !self.bound_indices.contains(var)
                    && !var.chars().all(|c| c.is_ascii_digit())
            })
            .map(|(var, _)| var.clone())
            .collect();
        repeated.sort();
        for var in repeated {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0210,
                    format!(
                        "index `{var}` is repeated in `{}` but not bound by a sum, product or `for` clause",
                        decl_clone.name
                    ),
                )
                .with_primary_label(stmt.span(self.file), format!("unbound repeated index `{var}`"))
                .with_help(format!("write `Σ_{var} …` or add `for {var} ∈ …`")),
            );
        }
        self.register_family(&decl_clone, body_id);

        if let Item::Define(d) = &mut self.module.items[item_id] {
            d.body = body_id;
        }
        self.define_exprs.insert(decl_clone.name.clone(), body_id);

        self.module.morphisms.remove(&decl_clone.name);
        if let Some(mut typed) = self.module.types.get_expr(body_id).cloned() {
            self.record_definition_morphism(
                &decl_clone.name,
                body_id,
                stmt.text_range().0,
                &mut typed,
            );
            // Fermion expressions: Hermiticity and parity come from the normal form
            // (overlapping-support clause of T-Mul), not from the bicharacter.
            let (form, reads_ky) = if typed.ty.is_op() {
                self.reading_ky(|this| this.defined_quadratic(body_id))
            } else {
                (None, false)
            };
            if let Some(form) = form {
                let hermitian = match form {
                    symmetry::QuadraticOperator::Momentum(bands) => {
                        if reads_ky {
                            self.cartesian_ky_bands.insert(decl_clone.name.clone());
                        }
                        let hermitian = bands.hermitian();
                        self.module
                            .band_structures
                            .insert(decl_clone.name.clone(), bands);
                        hermitian
                    }
                    symmetry::QuadraticOperator::Real(hops) => {
                        let hermitian = hops.hermitian();
                        self.module
                            .real_space_hoppings
                            .insert(decl_clone.name.clone(), hops);
                        hermitian
                    }
                };
                let herm = if hermitian {
                    weyl_types::Herm::Herm
                } else {
                    weyl_types::Herm::Gen
                };
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    herm,
                    Some(weyl_canonical::Grade::Even),
                );
                self.module.types.set_expr(body_id, typed.clone());
            } else if self.quadratic_expectation_zero(body_id) == Some(true)
                && typed.err.epi.is_exact()
            {
                let strict = self.strict_of(body_id);
                typed.ty = Ty::scalar_zero(strict);
                self.module.types.set_expr(body_id, typed.clone());
            } else if typed.ty.is_op()
                && let Some(class) = self.mode_class(body_id, true, &[])
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    class.herm,
                    class.grade,
                );
                self.module.types.set_expr(body_id, typed.clone());
            }
            // A function of a continuous argument (`ε(k) ≔ cos(k_x a) …`) is real-valued,
            // whatever integer literals its body starts with.
            if decl_clone.is_function
                && matches!(typed.ty, Ty::Scalar(ScalarTy::Int | ScalarTy::Nat))
            {
                typed = Typed::new(Ty::Scalar(ScalarTy::Real), typed.err.clone());
            }
            if let Some(symbol) = self.module.symbols.entries.get_mut(&decl_clone.name) {
                match typed.ty {
                    Ty::State(_) | Ty::States(_) | Ty::Functional(_) => {
                        symbol.kind = Kind::State;
                    }
                    Ty::Theory(_) => symbol.kind = Kind::Theory,
                    Ty::Cov(_) => symbol.kind = Kind::Covariant,
                    _ => {}
                }
            }
            self.module
                .types
                .set_item(item_id, decl_clone.name.clone(), typed);
        }
    }

    fn elaborate_expr(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        match node.kind() {
            SyntaxKind::CombinatorExpr => self.elaborate_model_morphism(node),
            SyntaxKind::NumberLit => {
                let raw = node.trimmed_text();
                if let Ok(n) = raw.parse::<i64>() {
                    let id = self.alloc_expr(Expr::Number(n), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    id
                } else if let Some((num, den)) =
                    parse_vulgar_fraction(&raw).or_else(|| parse_decimal_rational(&raw))
                {
                    let num_id = self.alloc_expr(Expr::Number(num), span);
                    self.module
                        .types
                        .set_expr(num_id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    let den_id = self.alloc_expr(Expr::Number(den), span);
                    self.module
                        .types
                        .set_expr(den_id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    let id = self.alloc_expr(Expr::Div(num_id, den_id), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                    id
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("numeric literal `{raw}` is out of range or unsupported"),
                        )
                        .with_primary_label(span, "invalid numeric literal"),
                    );
                    let id = self.alloc_expr(Expr::Phrase(raw), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                    id
                }
            }
            SyntaxKind::NameRef => {
                let name = SmolStr::new(node.trimmed_text());
                // A bare field name is its generator at the default site.
                if self.is_site_field(&name) {
                    let elems = [SyntaxElement::Node(node.clone())];
                    return self.elaborate_postfix_head(&elems, name.to_string(), span);
                }
                self.elaborate_name_ref(name, SmallVec::new(), span)
            }
            SyntaxKind::PostfixAtom => self.elaborate_postfix_atom(node),
            SyntaxKind::ParenExpr => {
                let inner_nodes: Vec<SyntaxNode> = node.children();
                if let Some(first) = inner_nodes.first() {
                    self.elaborate_expr(first)
                } else {
                    self.alloc_expr(Expr::Number(0), span)
                }
            }
            SyntaxKind::UnaryExpr => {
                let sig = node.significant_children();
                let is_neg = matches!(
                    sig.first(),
                    Some(SyntaxElement::Token(t)) if t.kind() == TokenKind::Minus
                );
                let operand = sig
                    .iter()
                    .find_map(|e| e.as_node().cloned())
                    .map(|n| self.elaborate_expr(&n))
                    .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
                if !is_neg {
                    return operand;
                }
                let id = self.alloc_expr(Expr::Neg(operand), span);
                if let Some(op_ty) = self.module.types.get_expr(operand).cloned() {
                    let scaled = if op_ty.ty.is_op() {
                        synth_scale(
                            &mut self.module.interner,
                            ScalarClass::Real,
                            &ValueInfo::exact_nonzero(),
                            &op_ty,
                        )
                    } else {
                        op_ty
                    };
                    self.module.types.set_expr(id, scaled);
                }
                id
            }
            SyntaxKind::BinaryExpr => {
                let sig = node.significant_children();
                let (Some(lhs_node), Some(op_tok), Some(rhs_node)) = (
                    sig.first().and_then(|e| e.as_node()),
                    sig.get(1).and_then(|e| e.as_token()),
                    sig.get(2).and_then(|e| e.as_node()),
                ) else {
                    return self.alloc_expr(Expr::Phrase(node.trimmed_text()), span);
                };
                let lhs = self.elaborate_expr(lhs_node);
                let rhs = self.elaborate_expr(rhs_node);
                let lhs_ty = self.module.types.get_expr(lhs).cloned();
                let rhs_ty = self.module.types.get_expr(rhs).cloned();

                match op_tok.kind() {
                    TokenKind::Plus => {
                        let id = self.alloc_expr(Expr::Add(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let res = self.combine_add(&lt, &rt, span);
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                    TokenKind::Minus => {
                        let id = self.alloc_expr(Expr::Sub(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let res = self.combine_add(&lt, &rt, span);
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                    TokenKind::Slash => {
                        let id = self.alloc_expr(Expr::Div(lhs, rhs), span);
                        if is_literal_zero(&self.module.exprs, rhs) {
                            self.diagnostics.push(
                                Diagnostic::error(DiagCode::E0530, "division by literal zero")
                                    .with_primary_label(span, "divisor is 0"),
                            );
                        }
                        if let Some(lt) = lhs_ty {
                            let typed = if let Some(rt) = &rhs_ty {
                                if let Err(d) = weyl_types::check_div_operand(rt, span) {
                                    self.diagnostics.push(d);
                                }
                                let l_val = self.expr_valuation(lhs, &lt);
                                let r_val = self.expr_valuation(rhs, rt);
                                let l_info = if lt.ty.is_zero() && lt.err.is_exact() {
                                    ValueInfo::exact_zero()
                                } else {
                                    ValueInfo::with_err(lt.err.clone(), l_val.clone())
                                };
                                let r_info = ValueInfo::with_err(rt.err.clone(), r_val.clone());
                                let err = weyl_types::div_err(&l_info, &r_info);

                                match (&lt.ty, &rt.ty) {
                                    (Ty::Scalar(a), Ty::Scalar(b)) => {
                                        Typed::new(Ty::Scalar(promote_scalar(*a, *b)), err)
                                    }
                                    (_, Ty::Scalar(st) | Ty::Series { base: st, .. })
                                        if lt.ty.is_op() =>
                                    {
                                        let sclass = self.scalar_class(rhs, *st);
                                        let mut scaled = synth_scale(
                                            &mut self.module.interner,
                                            sclass,
                                            &r_info,
                                            &lt,
                                        );
                                        scaled.err = err;
                                        let inv_strict = self.strict_of(rhs).inv();
                                        let mut mul_diags = Vec::new();
                                        let scaled = self.with_strict(&scaled, |s| {
                                            strict::strict_mul(&inv_strict, s, span, &mut mul_diags)
                                        });
                                        self.diagnostics.extend(mul_diags);
                                        scaled
                                    }
                                    _ if rt.ty.is_op() => {
                                        let is_scalar_comm = !lt.ty.is_op()
                                            && matches!(self.module.exprs[rhs], Expr::Comm { .. })
                                            && get_op_ty(&self.module, rhs).is_some_and(|op| {
                                                matches!(&op.reps.pauli, weyl_types::GradeSet::Single(g) if g.factors.is_empty())
                                            });
                                        if is_scalar_comm {
                                            Typed::new(lt.ty, err)
                                        } else {
                                            self.diagnostics.push(
                                                Diagnostic::error(
                                                    DiagCode::E0530,
                                                    "cannot divide by an operator; division requires a scalar or series denominator",
                                                )
                                                .with_primary_label(span, "operator denominator"),
                                            );
                                            if lt.ty.is_op() {
                                                let mut combined = self.combine_mul_with_val(
                                                    &lt, l_val, rt, r_val, span,
                                                );
                                                if let Some(op_id) = combined.ty.as_op() {
                                                    let mut op =
                                                        self.module.interner.get_op(op_id).clone();
                                                    op.herm = weyl_types::Herm::Gen;
                                                    combined.ty =
                                                        Ty::op(self.module.interner.intern_op(op));
                                                }
                                                combined.err = err;
                                                combined
                                            } else {
                                                Typed::new(lt.ty, err)
                                            }
                                        }
                                    }
                                    _ => Typed::new(lt.ty, err),
                                }
                            } else {
                                lt
                            };
                            self.module.types.set_expr(id, typed);
                        }
                        id
                    }
                    TokenKind::Star | TokenKind::Cdot => {
                        let id = self.alloc_expr(Expr::Mul(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let l_val = self.expr_valuation(lhs, &lt);
                            let r_val = self.expr_valuation(rhs, &rt);
                            let res = match (&lt.ty, &rt.ty) {
                                (Ty::Scalar(_), _) if rt.ty.is_op() => {
                                    self.scale_op(lhs, &lt, l_val, &rt, r_val, span)
                                }
                                (_, Ty::Scalar(_)) if lt.ty.is_op() => {
                                    self.scale_op(rhs, &rt, r_val, &lt, l_val, span)
                                }
                                _ => self.combine_mul_with_val(&lt, l_val, &rt, r_val, span),
                            };
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                    TokenKind::Act => {
                        let sym = SmolStr::new(lhs_node.trimmed_text());
                        let id = self.alloc_expr(Expr::Act { sym, on: rhs }, span);
                        if let Some(rt) = rhs_ty {
                            self.module.types.set_expr(id, rt);
                        }
                        id
                    }
                    _ => {
                        let id = self.alloc_expr(Expr::Mul(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let res = self.combine_mul(&lt, &rt, span);
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                }
            }
            SyntaxKind::SumExpr | SyntaxKind::ProdExpr => self.elaborate_big_op(node),
            SyntaxKind::JuxtaposeExpr => self.elaborate_juxtapose(node),
            SyntaxKind::CommExpr => self.elaborate_comm(node),
            SyntaxKind::BraketExpr => self.elaborate_braket(node),
            _ => self.alloc_expr(Expr::Phrase(node.trimmed_text()), span),
        }
    }

    /// Pass 2 disambiguation of `PostfixAtom`:
    /// - Generator with component & site (`σˣ_l`, `σᶻ_{d_i}`, `σᶻ_{d_{i+1}}`) -> `Expr::Gen`
    /// - Small parameter with numeric superscript (`x¹⁵`, `x²`) -> `Expr::Pow`
    /// - Named symbol (`H₀`, `H_eff`, `κ₁`, `κ₂`, `E_bulk`) -> `Expr::Ref` / `Expr::ScalarRef`
    /// - Indexed operator family (`A_v`, `B_p`, `P_i`) -> `Expr::Ref { indices }`
    ///
    /// Integer powers and daggers that close the atom (`Sˣ_1 ^ 2`, `H₀²`, `χ_1 ^ 2 ^ 2`)
    /// apply in order to the operator named before them, unless the whole atom is a
    /// declared name.
    fn elaborate_postfix_atom(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let elems = node.significant_children();
        if let Some(SyntaxElement::Node(paren)) = elems.first()
            && paren.kind() == SyntaxKind::ParenExpr
        {
            return self.elaborate_paren_postfix(node, paren, span);
        }
        let full_name = compact_atom_name(node).replace('†', "");
        if self.module.symbols.get(&full_name).is_some() {
            return self.elaborate_postfix_head(&elems, full_name, span);
        }
        // Strip trailing powers one at a time, stopping at the longest declared
        // prefix: with `A²` declared, `A² ^ 3` is `(A²)³`, not `A⁶`.
        let prefix_name = |cut: usize| {
            elems[..cut]
                .iter()
                .map(|e| match e {
                    SyntaxElement::Node(n) => n.trimmed_text(),
                    SyntaxElement::Token(t) => t.text().to_string(),
                })
                .collect::<String>()
                .replace('†', "")
        };
        let mut cut = elems.len();
        while cut > 1 && Self::is_power_script(&elems[cut - 1]) {
            cut -= 1;
            if self.module.symbols.get(&prefix_name(cut)).is_some() {
                break;
            }
        }
        if cut == elems.len() {
            return self.elaborate_postfix_head(&elems, full_name, span);
        }
        let id = self.elaborate_postfix_head(&elems[..cut], prefix_name(cut), span);
        self.apply_scripts(&elems[cut..], id, span)
    }

    /// A script that is an integer power or a dagger.
    fn is_power_script(elem: &SyntaxElement) -> bool {
        match elem {
            SyntaxElement::Token(t) => t.kind() == TokenKind::Dagger,
            SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                let decoded = decode_superscript(Self::script_body(&n.trimmed_text()));
                decoded == "†" || decoded.parse::<i32>().is_ok()
            }
            SyntaxElement::Node(_) => false,
        }
    }

    /// The body of a superscript: `^{2}`, `^ 2` and `²` give `2` (still encoded).
    fn script_body(raw: &str) -> &str {
        raw.trim_start_matches('^')
            .trim_start()
            .trim_start_matches('{')
            .trim_end_matches('}')
            .trim()
    }

    /// The atom named by `elems` (no trailing powers split off), as `full_name`.
    fn elaborate_postfix_head(
        &mut self,
        elems: &[SyntaxElement],
        full_name: String,
        span: Span,
    ) -> ExprId {
        // Extract base name, superscripts, subscripts, dagger
        let mut base = String::new();
        let mut sups: Vec<String> = Vec::new();
        let mut subs: Vec<String> = Vec::new();
        let mut has_dagger = false;

        for elem in elems.iter().cloned() {
            match elem {
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::NameRef => {
                    base = n.trimmed_text();
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::NumberLit => {
                    base = n.trimmed_text();
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                    let raw = n.trimmed_text();
                    let cleaned = raw
                        .trim_start_matches('^')
                        .trim_start()
                        .trim_start_matches('{')
                        .trim_end_matches('}');
                    match decode_superscript(cleaned) {
                        // Each dagger adjoins once more: `χ^{†}^{†}` is `χ`.
                        sup if sup == "†" => has_dagger = !has_dagger,
                        sup => sups.push(sup),
                    }
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SubscriptArg => {
                    let raw = n.trimmed_text();
                    let sub = raw.strip_prefix('_').unwrap_or(&raw);
                    let sub = sub
                        .strip_prefix('{')
                        .and_then(|s| s.strip_suffix('}'))
                        .unwrap_or(sub);
                    subs.push(if self.indexed_fermions.contains_key(base.as_str()) {
                        sub.to_owned()
                    } else {
                        decode_subscript(sub)
                    });
                }
                SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => {
                    has_dagger = !has_dagger;
                }
                _ => {}
            }
        }

        let base_sym = self.module.symbols.get(&base).cloned();

        // 1. Indexed operator family (`A_v`, `B_p`, `P_i`) takes priority over full-name alias
        if base_sym.as_ref().is_some_and(|s| s.is_indexed_family) && !subs.is_empty() {
            let mut indices = SmallVec::new();
            for s in subs {
                let site = parse_site_expr(&s);
                self.note_index_use(&site);
                indices.push(site);
            }
            let mut id = self.elaborate_name_ref(SmolStr::new(&base), indices, span);
            if has_dagger {
                id = self.wrap_adjoint(id, span);
            }
            if let Some(exp) = self.script_power(&sups, &full_name, span) {
                id = self.wrap_pow(id, exp, span);
            }
            return id;
        }

        // 2. Check if the exact full name is a known symbol (e.g. `H₀`, `H_eff`, `κ₁`, `E_bulk`, `e₀`)
        // Its superscripts are part of the name. A field's own name is its generator.
        if self.module.symbols.get(&full_name).is_some() && !self.is_site_field(&full_name) {
            let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        if let Some(info) = &base_sym
            && matches!(info.kind, Kind::Covariant | Kind::State | Kind::Theory)
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("no component or power rule is defined for `{full_name}`"),
                )
                .with_primary_label(span, "invalid use of a context carrier"),
            );
            return self.elaborate_name_ref(base.into(), SmallVec::new(), span);
        }

        // 3a. A mode on one site: fermion `c_i` / `c†_i`, boson `a_i`, Majorana `γ_i`,
        // parafermion `χ_i` (a superscript is a power), spin `Sᶻ_i`, `S⁺_i` (a superscript
        // is the component, a second one a power).
        if subs.len() > 1 && self.is_site_field(&base) {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0201,
                    format!("`{full_name}` takes one site subscript, not {}", subs.len()),
                )
                .with_primary_label(span, "a generator acts on one site")
                .with_help("write the site as one subscript, e.g. `σᶻ_{d_i}`"),
            );
        }
        if let Some(species) = self.species_of(base.as_str()) {
            let (comp, power) = match species {
                fermi::Species::Spin(_) => {
                    // One superscript run may carry the component and a power: `Sᶻ²_i`.
                    // A run of digits alone is a power of the default `z` component, as
                    // `S²_i` is `(S_i)²`.
                    let default_power = sups
                        .first()
                        .is_some_and(|c| !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()));
                    let comp_text = sups.first().filter(|_| !default_power).map(|c| {
                        let at = c.char_indices().nth(1).map_or(c.len(), |(at, _)| at);
                        c.split_at(at)
                    });
                    let comp =
                        comp_text.map_or(Some(SpinComponent::Z), |(c, _)| SpinComponent::parse(c));
                    let Some(comp) = comp else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "unknown spin component `{}` on `{base}`",
                                    sups.first().map_or("", String::as_str)
                                ),
                            )
                            .with_primary_label(span, "expected x, y, z, + or −"),
                        );
                        return self.elaborate_name_ref(base.into(), SmallVec::new(), span);
                    };
                    let name = match comp {
                        SpinComponent::X => "x",
                        SpinComponent::Y => "y",
                        SpinComponent::Z => "z",
                        SpinComponent::Plus => "+",
                        SpinComponent::Minus => "-",
                    };
                    // The rest of the first run, then every later superscript.
                    let powers: Vec<String> = comp_text
                        .map(|(_, rest)| rest)
                        .filter(|rest| !rest.is_empty())
                        .map(str::to_string)
                        .into_iter()
                        .chain(sups.iter().skip(usize::from(!default_power)).cloned())
                        .collect();
                    (name, powers)
                }
                _ => ("c", sups.clone()),
            };
            // An explicit power is an integer, never ignored.
            let power = self.script_power(&power, &full_name, span);
            let site_str = subs.first().cloned().unwrap_or_else(|| "i".to_string());
            let site_str: String = site_str.split_whitespace().collect();
            let site_expr = if self.indexed_fermions.contains_key(base.as_str()) {
                SiteExpr::Var(SmolStr::new(&site_str))
            } else {
                parse_site_expr(&site_str)
            };
            let split = self.indexed_fermions.get(base.as_str()).and_then(|field| {
                field
                    .split(&site_str, |v| self.bound_indices.iter().any(|b| b == v))
                    .map(|(k, label)| (SmolStr::new(affine_site(k).0), label))
            });
            if let Some((k, label)) = split {
                self.note_index_use(&SiteExpr::Var(k));
                if let ModeLabel::Var(v) = label {
                    self.note_index_use(&SiteExpr::Var(v));
                }
            } else {
                self.note_index_use(&site_expr);
            }
            let (offset, label) = site_expr_to_cell_site(&site_expr);
            let id = self.alloc_expr(
                Expr::Gen {
                    generator: SmolStr::new(&base),
                    comp: CompIdx::Named(SmolStr::new(comp)),
                    site: site_expr,
                },
                span,
            );
            let reps = match species {
                fermi::Species::Fermion => weyl_types::Reps::fermion_mode(),
                fermi::Species::Majorana => weyl_types::Reps::majorana_mode(),
                fermi::Species::Boson => weyl_types::Reps::boson_mode(),
                fermi::Species::Spin(_) => weyl_types::Reps::spin_mode(),
                fermi::Species::Parafermion(_) => weyl_types::Reps::parafermion_mode(),
            };
            let typed = weyl_types::synth_mode_gen(
                &mut self.module.interner,
                AlgId(0),
                reps,
                offset,
                label,
                crate::lattice::BULK,
            );
            // Each species carries its own algebra factor; Hermiticity and parity are
            // refined below.
            let refined = match species {
                fermi::Species::Fermion => None,
                fermi::Species::Majorana => Some((weyl_types::Herm::Herm, Grade::Odd)),
                // χ† = χ in ℤ₂: a Majorana.
                fermi::Species::Parafermion(2) => Some((weyl_types::Herm::Herm, Grade::Odd)),
                fermi::Species::Boson | fermi::Species::Parafermion(_) => {
                    Some((weyl_types::Herm::Gen, Grade::Even))
                }
                fermi::Species::Spin(_) if matches!(comp, "+" | "-") => {
                    Some((weyl_types::Herm::Gen, Grade::Even))
                }
                fermi::Species::Spin(_) => Some((weyl_types::Herm::Herm, Grade::Even)),
            };
            let typed = match refined {
                Some((herm, grade)) => weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    herm,
                    Some(grade),
                ),
                None => typed,
            };
            // 𝒯 maps S⁺ to −S⁻: a ladder component has no 𝒯 parity of its own.
            let typed = match (species, self.component_strict(&base)) {
                (fermi::Species::Spin(_), Some(mut strict)) => {
                    if matches!(comp, "+" | "-") {
                        strict.t_parity = None;
                    }
                    self.with_strict(&typed, |_| strict)
                }
                _ => typed,
            };
            self.module.types.set_expr(id, typed);
            let mut id = if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
            if let Some(exp) = power {
                // χᴺ = 1: a parafermion power is its residue, so any exponent normalizes.
                let exp = match species {
                    fermi::Species::Parafermion(n) => {
                        i32::try_from(n).map_or(exp, |n| exp.rem_euclid(n))
                    }
                    _ => exp,
                };
                id = self.wrap_pow(id, exp, span);
            }
            return id;
        }

        // 3. Generator with component superscript + site subscript (`σˣ_l`, `σᶻ_{d_i}`, `σᶻ_{d_{i+1}}`)
        if base_sym.as_ref().is_some_and(|s| s.is_generator) {
            let axis = match sups.first().map(String::as_str) {
                Some("x" | "X") => PauliAxis::X,
                Some("y" | "Y") => PauliAxis::Y,
                Some("z" | "Z") | None => PauliAxis::Z,
                Some(other) => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("unknown Pauli component `{other}` on generator `{base}`"),
                        )
                        .with_primary_label(span, "expected x, y, or z"),
                    );
                    PauliAxis::Z
                }
            };
            let site_str = subs.first().cloned().unwrap_or_else(|| "l".to_string());
            let site_expr = parse_site_expr(&site_str);
            self.note_index_use(&site_expr);
            // On a ring of known period a site has one representative (`σʸ_5` is `σʸ_1`
            // on four sites), so grades, charges and normal forms agree on coincidences.
            let site_expr = match self.sites_wrap().period(&base) {
                Some(period) => reduce_ring_site(site_expr, period),
                None => site_expr,
            };
            let (offset, label) = site_expr_to_cell_site(&site_expr);
            let grade_label = self.qubit_site_label(&base, &label);

            let id = self.alloc_expr(
                Expr::Gen {
                    generator: SmolStr::new(&base),
                    comp: CompIdx::Pauli(axis),
                    site: site_expr,
                },
                span,
            );
            // T-Gen: the charge is the local syndrome against the registered stabilizers.
            let region = self.gen_region(&label);
            let charge = self.gen_charge(
                axis,
                offset,
                grade_label.as_ref().unwrap_or(&label),
                region,
                span,
            );
            let mut typed = synth_gen(
                &mut self.module.interner,
                AlgId(0),
                axis,
                offset,
                label,
                region,
                charge,
            );
            if let Some(grade_label) = grade_label
                && let Some(op_id) = typed.ty.as_op()
            {
                let mut op = self.module.interner.get_op(op_id).clone();
                op.reps.pauli = weyl_types::GradeSet::Single(weyl_types::PauliGrade::single(
                    offset,
                    grade_label,
                    axis,
                ));
                typed.ty = Ty::op(self.module.interner.intern_op(op));
            }
            let typed = match self.component_strict(&base) {
                Some(strict) => self.with_strict(&typed, |_| strict),
                None => typed,
            };
            self.module.types.set_expr(id, typed);
            let id = if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
            // Superscripts after the axis are powers.
            let power = self.script_power(sups.get(1..).unwrap_or_default(), &full_name, span);
            return match power {
                Some(exp) => self.wrap_pow(id, exp, span),
                None => id,
            };
        }

        // 4. Power of a numeric literal, scalar, small parameter (`2³`, `x¹⁵`, `x²`), or Pauli operator (`A²`)
        if sups.first().is_some_and(|sup| sup.parse::<i32>().is_ok())
            && let Some(exp) = self.script_power(&sups, &full_name, span)
        {
            let base_id = if let Ok(n) = base.parse::<i64>() {
                let lit = self.alloc_expr(Expr::Number(n), span);
                self.module
                    .types
                    .set_expr(lit, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                lit
            } else {
                self.elaborate_name_ref(SmolStr::new(&base), SmallVec::new(), span)
            };
            return self.wrap_pow(base_id, exp, span);
        }

        // A bare numeric literal, whose powers were split off (`2 ^ 3`).
        if sups.is_empty()
            && subs.is_empty()
            && let Ok(n) = base.parse::<i64>()
        {
            let lit = self.alloc_expr(Expr::Number(n), span);
            self.module
                .types
                .set_expr(lit, Typed::exact(Ty::Scalar(ScalarTy::Real)));
            return lit;
        }
        // Fallback: treat full compact name as reference
        let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
        if has_dagger {
            self.wrap_adjoint(id, span)
        } else {
            id
        }
    }

    /// The power of superscripts read as successive integer powers (`χ^{2}^{2}_1` is
    /// `χ⁴_1`); `None` without one. A superscript that is no integer is an error, never
    /// dropped.
    fn script_power(&mut self, sups: &[String], full_name: &str, span: Span) -> Option<i32> {
        let mut power: Option<i32> = None;
        for sup in sups {
            let Ok(exp) = sup.parse::<i32>() else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{full_name}`: the superscript `{sup}` is not an integer power"),
                    )
                    .with_primary_label(span, "expected an integer power"),
                );
                return None;
            };
            let Some(total) = power.map_or(Some(exp), |p| p.checked_mul(exp)) else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{full_name}`: the power overflows"),
                    )
                    .with_primary_label(span, "power too large"),
                );
                return None;
            };
            power = Some(total);
        }
        power
    }

    /// `(A B)²`, `(A B)^3`, `(A B)†`: the scripts on a parenthesized expression, applied
    /// left to right. Only powers and daggers attach to a parenthesis.
    fn elaborate_paren_postfix(
        &mut self,
        node: &SyntaxNode,
        paren: &SyntaxNode,
        span: Span,
    ) -> ExprId {
        let id = self.elaborate_expr(paren);
        self.apply_paren_scripts(node, id, span)
    }

    /// The powers and daggers that follow the parenthesized primary of `node`, applied
    /// to `id`: the parenthesized expression itself, or the call it is the argument of.
    fn apply_paren_scripts(&mut self, node: &SyntaxNode, id: ExprId, span: Span) -> ExprId {
        let elems = node.significant_children();
        self.apply_scripts(elems.get(1..).unwrap_or_default(), id, span)
    }

    /// Powers and daggers applied to `id` left to right. A parafermion generator's power
    /// is its residue (`χᴺ = 1`).
    fn apply_scripts(&mut self, elems: &[SyntaxElement], mut id: ExprId, span: Span) -> ExprId {
        for elem in elems {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => {
                    id = self.wrap_adjoint(id, span);
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                    let raw = n.trimmed_text();
                    let decoded = decode_superscript(Self::script_body(&raw));
                    if decoded == "†" {
                        id = self.wrap_adjoint(id, span);
                    } else if let Ok(exp) = decoded.parse::<i32>() {
                        let exp = self
                            .parafermion_order(id)
                            .map_or(exp, |n| exp.rem_euclid(n));
                        id = self.wrap_pow(id, exp, span);
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0002,
                                format!("`{raw}` is not a power: a parenthesized expression takes an integer power or `†`"),
                            )
                            .with_primary_label(n.span(self.file), "expected an integer power"),
                        );
                    }
                }
                _ => {}
            }
        }
        id
    }

    /// The `N` of a ℤ_N parafermion generator, its adjoint or a power of either, whose
    /// `N`-th power is 1, so that a power of it reduces modulo `N`.
    fn parafermion_order(&self, mut id: ExprId) -> Option<i32> {
        loop {
            match &self.module.exprs[id] {
                Expr::Adjoint(inner) | Expr::Pow { base: inner, .. } => id = *inner,
                Expr::Gen { generator, .. } => {
                    return match self.species_of(generator) {
                        Some(fermi::Species::Parafermion(n)) => i32::try_from(n).ok(),
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
    }

    fn wrap_pow(&mut self, base_id: ExprId, exp: i32, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Pow { base: base_id, exp }, span);
        if let Some(mut bt) = self.module.types.get_expr(base_id).cloned() {
            if let Some(op_id) = bt.ty.as_op() {
                let mut op = self.module.interner.get_op(op_id).clone();
                if exp % 2 == 0 && op.herm == weyl_types::Herm::AntiHerm {
                    op.herm = weyl_types::Herm::Herm;
                }
                if exp > 0 && exp % 2 == 0 {
                    if let weyl_types::GradeSet::Single(grade) = &op.reps.pauli {
                        // A Pauli string squares to a scalar; a factor off the Pauli grade
                        // (a spin, mode or parafermion generator) keeps acting on its site.
                        // Only a purely Pauli operator: `σˣ_i Sᶻ_i` squares to `(Sᶻ_i)²`.
                        // A Majorana generator squares to 1 as well. Support keys a site by
                        // its label, the Pauli grade of a secondary qubit field by
                        // `label·field`.
                        let majorana = matches!(
                            &self.module.exprs[base_id],
                            Expr::Gen { generator, .. }
                                if self.species_of(generator) == Some(fermi::Species::Majorana)
                        );
                        let scalar = majorana
                            || !op.reps.has_modes()
                                && op.supp.sites.iter().all(|(offset, label)| {
                                    // A secondary qubit field grades `label·field`.
                                    grade.factors.keys().any(|(o, l)| {
                                        o == offset
                                            && l.strip_prefix(label.as_str()).is_some_and(|rest| {
                                                rest.is_empty() || rest.starts_with('·')
                                            })
                                    })
                                });
                        op.reps.pauli =
                            weyl_types::GradeSet::Single(weyl_types::PauliGrade::identity());
                        if scalar {
                            op.supp.sites.clear();
                            op.reps.anyon = weyl_types::ChargeSet::trivial();
                        }
                    } else {
                        op.reps.pauli = weyl_types::GradeSet::unknown();
                    }
                    op.reps.parity = weyl_types::ParitySet::Even;
                }
                if exp == 0 {
                    op.reps = weyl_types::Reps::trivial();
                    op.supp.sites.clear();
                    op.herm = weyl_types::Herm::Herm;
                }
                // T-Idx-Pow: dimension, parities and O(3) character all follow the power.
                if op.reps.spacetime.dim.try_scale(exp).is_some() {
                    op.reps.spacetime = op.reps.spacetime.pow(exp);
                }
                let new_op = self.module.interner.intern_op(op);
                bt.ty = Ty::op(new_op);
            }
            if exp == 0 {
                bt.err = Err::exact();
                match bt.ty {
                    Ty::Zero(weyl_types::ZeroOf::Op { alg, .. }) => {
                        let identity = OpTy {
                            alg,
                            supp: weyl_types::SuppTemplate {
                                region: RegionClassId(0),
                                sites: Default::default(),
                            },
                            herm: weyl_types::Herm::Herm,
                            reps: weyl_types::Reps::trivial(),
                        };
                        bt.ty = Ty::op(self.module.interner.intern_op(identity));
                    }
                    Ty::Scalar(_) | Ty::Series { .. } | Ty::Zero(_) => {
                        bt.ty = Ty::Scalar(ScalarTy::Int)
                    }
                    _ => {}
                }
            } else if exp < 0 && !self.expr_valuation(base_id, &bt).has_constant_term() {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0530,
                        "negative power of a quantity vanishing at the expansion point",
                    )
                    .with_primary_label(span, "singular inverse"),
                );
            }
            self.module.types.set_expr(id, bt);
        }
        id
    }

    fn wrap_adjoint(&mut self, inner: ExprId, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Adjoint(inner), span);
        if let Some(t) = self.module.types.get_expr(inner).cloned() {
            self.module.types.set_expr(id, t);
        }
        id
    }

    /// `i` is the imaginary unit unless a declaration or an enclosing binder claims it.
    fn is_imaginary_unit(&self, name: &str) -> bool {
        name == "i"
            && !self.bound_indices.iter().any(|v| v == name)
            && self.module.symbols.get(name).is_none()
    }

    fn elaborate_name_ref(
        &mut self,
        name: SmolStr,
        indices: SmallVec<[SiteExpr; 2]>,
        span: Span,
    ) -> ExprId {
        if self.is_imaginary_unit(&name) {
            let id = self.alloc_expr(Expr::ScalarRef(name), span);
            self.module
                .types
                .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Complex)));
            return id;
        }

        let sym = self.module.symbols.get(&name).cloned();
        if let Some(info) = sym {
            if matches!(
                info.kind,
                Kind::Nat | Kind::Int | Kind::Real | Kind::Complex
            ) {
                let id = self.alloc_expr(Expr::ScalarRef(name.clone()), span);
                let typed = self
                    .module
                    .types
                    .named_types
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| {
                        let st = match info.kind {
                            Kind::Nat => ScalarTy::Nat,
                            Kind::Int => ScalarTy::Int,
                            Kind::Complex => ScalarTy::Complex,
                            _ => ScalarTy::Real,
                        };
                        Typed::exact(Ty::Scalar(st))
                    });
                self.module.types.set_expr(id, typed);
                return id;
            }
            let id = self.alloc_expr(
                Expr::Ref {
                    item: Some(info.item),
                    name: name.clone(),
                    indices,
                },
                span,
            );
            if let Some(typed) = self
                .module
                .types
                .get_item(info.item)
                .or_else(|| self.module.types.named_types.get(&name))
                .cloned()
            {
                self.module.types.set_expr(id, typed);
            }
            id
        } else {
            // A summation index used as a scalar is the integer site it stands for; any
            // other undeclared name (a lattice size `L`) is a real parameter.
            let scalar = if self.bound_indices.contains(&name) {
                ScalarTy::Int
            } else {
                ScalarTy::Real
            };
            let id = self.alloc_expr(Expr::ScalarRef(name), span);
            self.module
                .types
                .set_expr(id, Typed::exact(Ty::Scalar(scalar)));
            id
        }
    }

    /// Consume a function and its argument list as one factor in a juxtaposed product.
    fn elaborate_factor(&mut self, factors: &mut &[SyntaxNode]) -> ExprId {
        let (head, tail) = factors.split_first().expect("nonempty product");
        *factors = tail;
        // The argument list, bare or carrying the call's powers (`sin(t)²`).
        let Some((arg_node, rest)) = tail.split_first().filter(|(n, _)| {
            n.kind() == SyntaxKind::ParenExpr || Self::scripted_paren(n).is_some()
        }) else {
            return self.elaborate_expr(head);
        };
        let scripted = (arg_node.kind() == SyntaxKind::PostfixAtom).then_some(arg_node);
        let paren = &scripted
            .and_then(Self::scripted_paren)
            .unwrap_or_else(|| arg_node.clone());
        let name = compact_atom_name(head);
        let symbol = self.module.symbols.get(&name);
        let declared = symbol.is_some_and(|s| s.is_function);
        let trig = symbol.is_none() && strict::TRANSCENDENTALS.contains(&name.as_str());
        let band = if symbol.is_none() {
            self.band_call(&name)
        } else {
            None
        };
        if !declared && !trig && band.is_none() && name != "spin_exchange" {
            return self.elaborate_expr(head);
        }
        *factors = rest;
        let span = head.span(self.file).merge(paren.span(self.file));
        let args: SmallVec<[_; 2]> = paren
            .children()
            .iter()
            .map(|n| self.elaborate_expr(n))
            .collect();
        if let Some((h, label)) = &band {
            let exact = self
                .module
                .band_structures
                .get(h)
                .and_then(|b| b.band(label))
                .is_some();
            if !exact || !self.is_momentum_argument(&args) {
                let why = if exact {
                    "the argument must be the momentum".to_string()
                } else {
                    format!(
                        "`{label}` lies in a block of {h} larger than 1×1, or is not a label of it"
                    )
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{name}` is not an exact band of {h}"),
                    )
                    .with_primary_label(span, "unresolved band")
                    .with_help(why),
                );
            }
        }
        // A series coefficient below the truncation order is exact; at or above
        // it the coefficient is part of the remainder.
        let below = |trunc: &weyl_types::Trunc| match args.get(3).map(|id| &self.module.exprs[*id])
        {
            Some(Expr::Number(n))
                if name == "spin_exchange" && *n >= 0 && trunc.vars.len() == 1 =>
            {
                let order = weyl_types::ExponentVector([*n as u32].into_iter().collect());
                !trunc.contains(&order)
            }
            _ => false,
        };
        let arg_err = args
            .iter()
            .filter_map(|id| self.module.types.get_expr(*id))
            .map(|arg| {
                let mut err = arg.err.clone();
                if below(&err.trunc) {
                    err.trunc = weyl_types::Trunc::exact();
                }
                err
            })
            .fold(Err::exact(), |acc, arg| acc.join(&arg));
        if trig && args.len() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("`{name}` expects exactly 1 argument, got {}", args.len()),
                )
                .with_primary_label(span, "invalid arity"),
            );
        }
        let typed = if declared {
            self.module
                .types
                .named_types
                .get(name.as_str())
                .cloned()
                .map(|mut t| {
                    t.err = t.err.join(&arg_err);
                    t
                })
        } else {
            let source = if let Some((h, _)) = &band {
                self.module
                    .types
                    .named_types
                    .get(h.as_str())
                    .map(|t| t.err.clone())
                    .unwrap_or_else(Err::exact)
            } else {
                Err::exact()
            };
            let ret_scalar = if trig
                && args.iter().any(|id| {
                    self.module.types.get_expr(*id).is_some_and(|t| {
                        matches!(
                            t.ty,
                            Ty::Scalar(ScalarTy::Complex)
                                | Ty::Series {
                                    base: ScalarTy::Complex,
                                    ..
                                }
                        )
                    })
                }) {
                ScalarTy::Complex
            } else {
                ScalarTy::Real
            };
            Some(Typed::new(Ty::Scalar(ret_scalar), source.join(&arg_err)))
        };
        let id = self.alloc_expr(
            Expr::Call {
                callee: name.into(),
                args,
            },
            span,
        );
        if let Some(t) = typed {
            self.module.types.set_expr(id, t);
        }
        if trig {
            self.strict_of(id);
        }
        match scripted {
            Some(node) => {
                let span = span.merge(node.span(self.file));
                self.apply_paren_scripts(node, id, span)
            }
            None => id,
        }
    }

    /// The parenthesized primary of a `PostfixAtom` such as `(t)²`.
    fn scripted_paren(node: &SyntaxNode) -> Option<SyntaxNode> {
        if node.kind() != SyntaxKind::PostfixAtom {
            return None;
        }
        match node.significant_children().first() {
            Some(SyntaxElement::Node(paren)) if paren.kind() == SyntaxKind::ParenExpr => {
                Some(paren.clone())
            }
            _ => None,
        }
    }

    fn elaborate_juxtapose(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let children = node.children();
        let mut factors = children.as_slice();
        if factors.is_empty() {
            return self.alloc_expr(Expr::Number(0), span);
        }
        let mut acc = self.elaborate_factor(&mut factors);
        while !factors.is_empty() {
            let rhs = self.elaborate_factor(&mut factors);
            let lhs_ty = self.module.types.get_expr(acc).cloned();
            let rhs_ty = self.module.types.get_expr(rhs).cloned();

            match (&lhs_ty, &rhs_ty) {
                (Some(lt), Some(rt))
                    if matches!(lt.ty, Ty::Scalar(_)) && rt.ty.is_op()
                        || lt.ty.is_op() && matches!(rt.ty, Ty::Scalar(_)) =>
                {
                    let (scalar, st, op, ot) = if lt.ty.is_op() {
                        (rhs, rt, acc, lt)
                    } else {
                        (acc, lt, rhs, rt)
                    };
                    let scalar_expr = expr_to_scalar(
                        &self.module.exprs[scalar],
                        scalar,
                        matches!(st.ty, Ty::Scalar(ScalarTy::Complex)),
                    );
                    let id = self.alloc_expr(Expr::Scale(scalar_expr, op), span);
                    let scaled = self.scale_op(
                        scalar,
                        st,
                        self.expr_valuation(scalar, st),
                        ot,
                        self.expr_valuation(op, ot),
                        span,
                    );
                    self.module.types.set_expr(id, scaled);
                    acc = id;
                }
                (Some(lt), Some(rt)) => {
                    // `a† a` is Hermitian for every operator `a`.
                    let adjoint_pair = matches!(
                        &self.module.exprs[acc],
                        Expr::Adjoint(inner) if self.module.exprs[*inner] == self.module.exprs[rhs]
                    );
                    let id = self.alloc_expr(Expr::Mul(acc, rhs), span);
                    let mut combined = self.combine_mul_with_val(
                        lt,
                        self.expr_valuation(acc, lt),
                        rt,
                        self.expr_valuation(rhs, rt),
                        span,
                    );
                    if adjoint_pair && let Some(op_id) = combined.ty.as_op() {
                        let mut op = self.module.interner.get_op(op_id).clone();
                        op.herm = weyl_types::Herm::Herm;
                        let herm_id = self.module.interner.intern_op(op);
                        combined = Typed::new(Ty::op(herm_id), combined.err.clone());
                    }
                    self.module.types.set_expr(id, combined);
                    acc = id;
                }
                _ => {
                    let id = self.alloc_expr(Expr::Mul(acc, rhs), span);
                    acc = id;
                }
            }
        }
        acc
    }

    /// The domain of a binder written without one: the declared domain of a family it
    /// indexes (`A_v` with `A_v ≔ … for v ∈ vertices(Λ)`), or the boundary owning a site
    /// label it indexes (`d_i` for the dangling edges `d` of `∂Λ`).
    /// The first declared lattice: the host of a domain written without one.
    fn declared_lattice(&self) -> Option<SmolStr> {
        self.module.items.iter().find_map(|(_, item)| match item {
            Item::Given(g) if g.kind == Kind::Lattice => g.names.first().cloned(),
            _ => None,
        })
    }

    /// `for v ∈ vertices(L)`, `plaquettes(L)`, `edges(L)`, `cells(∂L)`: the host is the
    /// name written in parentheses, else the declared lattice.
    fn for_clause_domain(&self, node: &SyntaxNode) -> DomainExpr {
        let text = node.trimmed_text();
        let argument = |keyword: &str| {
            let at = text.find(keyword)? + keyword.len();
            text[at..]
                .trim_start()
                .strip_prefix('(')
                .and_then(|rest| rest.split_once(')'))
                .map(|(name, _)| SmolStr::new(name.trim()))
                .filter(|name| !name.is_empty())
        };
        let host = |keyword: &str| {
            argument(keyword)
                .or_else(|| self.declared_lattice())
                .unwrap_or_default()
        };
        if text.contains("vertices") {
            DomainExpr::Vertices(host("vertices"))
        } else if text.contains("plaquettes") {
            DomainExpr::Plaquettes(host("plaquettes"))
        } else if text.contains("cells") {
            let boundary = argument("cells").unwrap_or_else(|| {
                SmolStr::new(format!("∂{}", self.declared_lattice().unwrap_or_default()))
            });
            DomainExpr::Cells(boundary)
        } else if text.contains("edges") {
            DomainExpr::Edges(host("edges"))
        } else {
            DomainExpr::Named(SmolStr::new(text))
        }
    }

    fn implicit_domain(&self, binder: &str, body: &SyntaxNode) -> Option<DomainExpr> {
        let text: String = body
            .descendants_tokens()
            .iter()
            .filter(|t| t.kind() != TokenKind::Comment)
            .map(|t| t.text().to_owned())
            .collect::<Vec<_>>()
            .join(" ");
        let is_ident = |c: char| c.is_alphanumeric() || c == '′';
        let mut owners = Vec::new();
        for (at, _) in text.match_indices(binder) {
            let before = text[..at].trim_end();
            let before = before.strip_suffix('{').unwrap_or(before).trim_end();
            let Some(before) = before.strip_suffix('_').map(str::trim_end) else {
                continue;
            };
            let after = text[at + binder.len()..].chars().next();
            if after.is_some_and(is_ident) {
                continue;
            }
            let start = before
                .char_indices()
                .rev()
                .take_while(|(_, c)| is_ident(*c))
                .last()
                .map(|(i, _)| i);
            if let Some(start) = start {
                owners.push(&before[start..]);
            }
        }
        owners
            .iter()
            .find_map(|owner| {
                self.module.items.iter().find_map(|(_, item)| match item {
                    Item::Define(d) if d.name == *owner && d.index_param.is_some() => {
                        d.domain.clone()
                    }
                    _ => None,
                })
            })
            .or_else(|| {
                owners.iter().find_map(|owner| {
                    let region = self.geom.region_of_label(owner)?;
                    let boundary = self.geom.boundary_name(region)?;
                    Some(DomainExpr::Cells(boundary.clone()))
                })
            })
            // The boundary declaration that names its cells by this index.
            .or_else(|| {
                self.geom
                    .boundary_of_index(binder)
                    .map(|b| DomainExpr::Cells(b.clone()))
            })
    }

    fn elaborate_big_op(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let is_prod = node.kind() == SyntaxKind::ProdExpr;
        let mut binder = SmolStr::new("i");
        let mut domain = None;
        let mut body_node: Option<SyntaxNode> = None;

        let prev_bound_len = self.bound_indices.len();
        let prev_big_op_len = self.big_op_binders.len();
        for child in node.children() {
            if child.kind() == SyntaxKind::SubscriptArg {
                let raw = child.trimmed_text();
                let subscript = raw.trim_start_matches('_');
                let cleaned = subscript
                    .strip_prefix('{')
                    .and_then(|s| s.strip_suffix('}'))
                    .unwrap_or(subscript);
                let (b, d) = parse_big_op_subscript(cleaned.trim());
                binder = b;
                domain = d;
                // Both endpoints of a bond binder are bound indices.
                let partner = match &domain {
                    Some(DomainExpr::Bonds { partner }) => Some(partner.clone()),
                    _ => None,
                };
                for bound in std::iter::once(&binder).chain(partner.as_ref()) {
                    if let Some(sym) = self.module.symbols.get(bound)
                        && let Item::Given(g) = &self.module.items[sym.item]
                        && matches!(
                            g.identity,
                            GivenIdentity::Physical { .. }
                                | GivenIdentity::PositiveInteger
                                | GivenIdentity::Integer
                                | GivenIdentity::RealNumber
                                | GivenIdentity::SmallParameter
                        )
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0210,
                                format!("bound index `{bound}` shadows declared parameter `{bound}`"),
                            )
                            .with_primary_label(
                                span,
                                format!("index `{bound}` collides with declared scalar `{bound}`"),
                            )
                            .with_help(
                                "use a fresh index variable that does not shadow a `given` parameter",
                            ),
                        );
                    }
                }
                self.bound_indices.push(binder.clone());
                self.big_op_binders.push(binder.clone());
                if let Some(DomainExpr::Bonds { partner }) = &domain {
                    self.bound_indices.push(partner.clone());
                    self.big_op_binders.push(partner.clone());
                }
            } else {
                body_node = Some(child);
            }
        }
        // A bare binder ranges over what it indexes in the summand, never over a domain
        // chosen by its spelling.
        let domain = domain.unwrap_or_else(|| {
            body_node
                .as_ref()
                .and_then(|body| self.implicit_domain(&binder, body))
                .unwrap_or_else(|| DomainExpr::Named(binder.clone()))
        });

        let ctx = match &domain {
            DomainExpr::Cells(b) => self.geom.region_of(b),
            _ => None,
        };
        self.region_ctx.push(ctx);
        let body_id = body_node
            .as_ref()
            .map(|n| self.elaborate_expr(n))
            .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
        self.region_ctx.pop();
        self.bound_indices.truncate(prev_bound_len);
        self.big_op_binders.truncate(prev_big_op_len);

        // Specialize symbolic star `∏_{l ∋ v} σˣ_l` and plaquette `∏_{l ∈ ∂p} σᶻ_l`
        // onto canonical 4-edge representative unit-cell supports so T-Comm and T-Pcut
        // verify `[A_v, B_p] = 0` via the genuine Pauli symplectic bicharacter!
        let synth_ty = if is_prod {
            self.synthesize_canonical_product(&binder, &domain, body_id, span)
        } else {
            self.module.types.get_expr(body_id).cloned()
        };

        let expr = if is_prod {
            Expr::Prod {
                binder,
                domain,
                body: body_id,
            }
        } else {
            Expr::Sum {
                binder,
                domain,
                body: body_id,
            }
        };
        let id = self.alloc_expr(expr, span);
        if let Some(t) = synth_ty {
            self.module.types.set_expr(id, t);
        }
        id
    }

    /// Synthesize `∏_{l ∋ v} σˣ_l` (4 star edges) and `∏_{l ∈ ∂p} σᶻ_l` (4 plaquette edges)
    /// using real `synth_gen` + `synth_mul` folds so overlaps (`{h_i, u_i}` -> 2 edges, ω = 0)
    /// are verified algebraically by `weyl-types`!
    /// The Pauli-grade site label of `generator` at `label`: qualified by the field when
    /// it is not the primary qubit field, so two fields at one site are distinct qubits.
    pub(super) fn qubit_site_label(&self, generator: &str, label: &str) -> Option<SmolStr> {
        match &self.primary_qubit {
            Some(primary) if primary.as_str() != generator => {
                Some(SmolStr::new(format!("{label}·{generator}")))
            }
            _ => None,
        }
    }

    fn synthesize_canonical_product(
        &mut self,
        binder: &str,
        domain: &DomainExpr,
        body_id: ExprId,
        span: Span,
    ) -> Option<Typed> {
        let (axis, generator) = match &self.module.exprs[body_id] {
            Expr::Gen {
                comp: CompIdx::Pauli(ax),
                site,
                generator,
            } => {
                let uses_binder = match site {
                    SiteExpr::Var(v) | SiteExpr::Raw(v) => v == binder,
                    SiteExpr::Indexed { var, .. } => var == binder,
                };
                if !uses_binder {
                    return self.module.types.get_expr(body_id).cloned();
                }
                (*ax, generator.clone())
            }
            _ => return self.module.types.get_expr(body_id).cloned(),
        };

        let sites: Vec<(CellOffset, &str)> = match domain {
            DomainExpr::IncidentEdges { .. } => vec![
                // Star around vertex v_{0,0}: d_0, h_0, h_{-1}, u_0
                (CellOffset::new(0, 0), "d"),
                (CellOffset::new(0, 0), "h"),
                (CellOffset::new(-1, 0), "h"),
                (CellOffset::new(0, 0), "u"),
            ],
            DomainExpr::BoundaryEdges { .. } => vec![
                // Plaquette p_{0,0}: h_0, u_0, h_{0,1}, u_{1,0}
                // Overlaps with star v_{0,0} on exactly 2 edges {h_0, u_0} -> ω = 2 ≡ 0!
                (CellOffset::new(0, 0), "h"),
                (CellOffset::new(0, 0), "u"),
                (CellOffset::new(0, 1), "h"),
                (CellOffset::new(1, 0), "u"),
            ],
            _ => return self.module.types.get_expr(body_id).cloned(),
        };

        let mut acc: Option<Typed> = None;
        for (off, lbl) in sites {
            let lbl = self
                .qubit_site_label(&generator, lbl)
                .unwrap_or_else(|| SmolStr::new(lbl));
            let factor = synth_gen(
                &mut self.module.interner,
                AlgId(0),
                axis,
                off,
                lbl,
                RegionClassId(0),
                AnyonCharge::trivial(),
            );
            acc = Some(match acc {
                None => factor,
                Some(prev) => synth_mul(&mut self.module.interner, &prev, &factor, span).ok()?,
            });
        }
        acc
    }

    /// A bracket of mode operators is decided by the fermion normal form, never by the Pauli
    /// bicharacter: `Zero` when the normal form vanishes, otherwise the operator type with
    /// the Hermiticity and parity of the normal form. Without a normal form (sums, mixed
    /// constructions) the conservative type from `T-Comm` stands.
    fn refine_mode_bracket(&mut self, id: ExprId, lt: &Typed, rt: &Typed, ty: Typed) -> Typed {
        let has_modes = |t: &Typed, interner: &weyl_types::TypeInterner| {
            t.ty.as_op()
                .is_some_and(|op| interner.get_op(op).reps.has_modes())
        };
        let interner = &self.module.interner;
        if !(has_modes(lt, interner) || has_modes(rt, interner)) || !ty.ty.is_op() {
            return ty;
        }
        let Some(class) = self.mode_class(id, false, &self.big_op_binders) else {
            return ty;
        };
        if class.zero {
            let (alg, spacetime) = ty
                .ty
                .as_op()
                .map(|op_id| {
                    let op = self.module.interner.get_op(op_id);
                    (op.alg, op.reps.spacetime.clone())
                })
                .unwrap_or_else(|| (AlgId(0), weyl_types::StrictIndices::default()));
            return Typed::new(Ty::op_zero(alg, spacetime), ty.err);
        }
        weyl_types::refine_herm_grade(&mut self.module.interner, &ty, class.herm, class.grade)
    }

    fn elaborate_comm(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let anti = node
            .significant_children()
            .iter()
            .any(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::RBracketPlus));
        let operands: Vec<SyntaxNode> = node.children();
        let lhs = operands
            .first()
            .map(|n| self.elaborate_expr(n))
            .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
        let rhs = operands
            .get(1)
            .map(|n| self.elaborate_expr(n))
            .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));

        let id = self.alloc_expr(Expr::Comm { lhs, rhs, anti }, span);
        if let (Some(lt), Some(rt)) = (
            self.module.types.get_expr(lhs).cloned(),
            self.module.types.get_expr(rhs).cloned(),
        ) {
            match synth_comm_in(&mut self.module.interner, &self.topo, &lt, &rt, anti, span) {
                Ok((ty, _)) => {
                    let ty = self.refine_mode_bracket(id, &lt, &rt, ty);
                    self.module.types.set_expr(id, ty);
                }
                Err(d) => self.diagnostics.push(d),
            }
        }
        id
    }

    fn elaborate_braket(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let mut bra_parts = String::new();
        let mut ket_parts = String::new();
        let mut op = None;
        let mut pipe_count = 0usize;
        let has_pipes = node
            .children_with_tokens()
            .into_iter()
            .any(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::Pipe));

        for elem in node.children_with_tokens() {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::Pipe => {
                    pipe_count += 1;
                }
                SyntaxElement::Token(t)
                    if has_pipes
                        && !t.kind().is_trivia()
                        && !matches!(t.kind(), TokenKind::LAngle | TokenKind::RAngle) =>
                {
                    if pipe_count == 0 {
                        bra_parts.push_str(t.text());
                    } else if pipe_count >= 2 {
                        ket_parts.push_str(t.text());
                    }
                }
                SyntaxElement::Node(n) => {
                    if !has_pipes {
                        op = Some(self.elaborate_expr(&n));
                    } else if pipe_count == 0 {
                        bra_parts.push_str(n.trimmed_text().trim());
                    } else if pipe_count == 1 {
                        op = Some(self.elaborate_expr(&n));
                    } else if pipe_count >= 2 {
                        ket_parts.push_str(n.trimmed_text().trim());
                    }
                }
                _ => {}
            }
        }
        let bra = (!bra_parts.is_empty()).then(|| SmolStr::new(bra_parts));
        let ket = (!ket_parts.is_empty()).then(|| SmolStr::new(ket_parts));

        let err = op
            .and_then(|o| self.module.types.get_expr(o))
            .map(|t| t.err.clone())
            .unwrap_or_else(Err::exact);
        let id = self.alloc_expr(
            Expr::Braket {
                bra: bra.clone(),
                op,
                ket: ket.clone(),
            },
            span,
        );
        let same_state = pipe_count >= 2 && bra.is_some() && bra == ket;
        // `⟨O⟩` without pipes is the expectation in the equilibrium state; `⟨ψ|O|ψ⟩` names it.
        let expectation_state = if has_pipes { bra.as_deref() } else { None };
        let forbidden = (same_state || !has_pipes)
            && err.epi.is_exact()
            && op.is_some_and(|o| {
                self.module.types.get_expr(o).is_some_and(|t| t.ty.is_op())
                    && self.expectation_is_forbidden(o, expectation_state, span)
            });
        let is_real_expectation = (!has_pipes || same_state)
            && op.is_none_or(|o| match self.module.types.get_expr(o).map(|t| &t.ty) {
                Some(Ty::Scalar(st) | Ty::Series { base: st, .. }) => {
                    self.scalar_class(o, *st) == ScalarClass::Real
                }
                Some(Ty::Zero(_)) => true,
                _ => get_op_ty(&self.module, o)
                    .is_some_and(|op_ty| op_ty.herm == weyl_types::Herm::Herm),
            });
        let base = if is_real_expectation {
            ScalarTy::Real
        } else {
            ScalarTy::Complex
        };
        let ty = if forbidden {
            // T-Select: the symmetry of the state forbids this expectation value.
            // Preserve the operator's strict indices so Zero cannot bypass dimensional/polar checks.
            let strict = op.map(|o| self.strict_of(o)).unwrap_or_default();
            Ty::scalar_zero(strict)
        } else if !err.trunc.is_exact() {
            Ty::Series {
                base,
                vars: err.trunc.vars.clone(),
                val: Valuation::constant(),
            }
        } else {
            Ty::Scalar(base)
        };
        self.module.types.set_expr(id, Typed::new(ty, err));
        id
    }

    /// Reliable lower-bound valuation of an expression (for `mul_err` / `Div` / `log`).
    fn expr_valuation(&self, id: ExprId, typed: &Typed) -> Valuation {
        self.valuation_inner(id, typed, &mut FxHashMap::default())
    }

    fn valuation_inner(
        &self,
        id: ExprId,
        typed: &Typed,
        memo: &mut FxHashMap<ExprId, Valuation>,
    ) -> Valuation {
        if let Some(value) = memo.get(&id) {
            return value.clone();
        }
        if typed.ty.is_zero() && typed.err.is_exact() {
            return Valuation::zero();
        }
        memo.insert(id, Valuation::constant());
        let mut child = |x: ExprId| {
            self.module
                .types
                .get_expr(x)
                .map_or_else(Valuation::constant, |t| self.valuation_inner(x, t, memo))
        };
        let mut named = |name: &SmolStr| {
            if self
                .module
                .symbols
                .get(name)
                .is_some_and(|sym| sym.is_small_param)
            {
                Valuation::of_var(name, 1)
            } else {
                self.define_exprs
                    .get(name)
                    .copied()
                    .map_or_else(Valuation::constant, &mut child)
            }
        };
        let value = match &self.module.exprs[id] {
            Expr::Number(0) => Valuation::zero(),
            Expr::ScalarRef(name) | Expr::Ref { name, .. }
                if self.define_exprs.contains_key(name)
                    || self
                        .module
                        .symbols
                        .get(name)
                        .is_some_and(|sym| sym.is_small_param) =>
            {
                named(name)
            }
            Expr::Neg(x) | Expr::Adjoint(x) | Expr::Sum { body: x, .. } => child(*x),
            Expr::Mul(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.mul_ideal(&child(*b).support_ideal))
            }
            Expr::Scale(s, b) => {
                let mut scalar = s;
                while let ScalarExpr::Neg(inner) = scalar {
                    scalar = inner;
                }
                let a = match scalar {
                    ScalarExpr::Int(0) => Valuation::zero(),
                    ScalarExpr::Expr(x) => child(*x),
                    ScalarExpr::Var(name) => named(name),
                    _ => Valuation::constant(),
                };
                Valuation::from_ideal(a.support_ideal.mul_ideal(&child(*b).support_ideal))
            }
            Expr::Div(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.div_by_valuation(&child(*b)))
            }
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.join(&child(*b).support_ideal))
            }
            Expr::Pow { base, exp } if *exp > 0 => {
                let mut n = *exp as u32;
                let mut factor = child(*base).support_ideal;
                let mut result = Valuation::constant().support_ideal;
                while n > 0 {
                    if n & 1 == 1 {
                        result = result.mul_ideal(&factor);
                    }
                    n >>= 1;
                    if n > 0 {
                        factor = factor.mul_ideal(&factor);
                    }
                }
                Valuation::from_ideal(result)
            }
            _ => match &typed.ty {
                Ty::Series { val, .. } => val.clone(),
                _ => Valuation::constant(),
            },
        };
        memo.insert(id, value.clone());
        value
    }

    fn combine_add(&mut self, lt: &Typed, rt: &Typed, span: Span) -> Typed {
        if lt.ty.is_op() && rt.ty.is_op() {
            match synth_add_in_units(&mut self.module.interner, &self.units, lt, rt, span) {
                Ok(t) => t,
                Err(d) => {
                    self.diagnostics.push(d);
                    lt.clone()
                }
            }
        } else if let Some((op_id, alg, spacetime)) = match (&lt.ty, &rt.ty) {
            (
                Ty::Ham(weyl_types::HamTy::Op(op_id)),
                Ty::Zero(weyl_types::ZeroOf::Op { alg, spacetime }),
            )
            | (
                Ty::Zero(weyl_types::ZeroOf::Op { alg, spacetime }),
                Ty::Ham(weyl_types::HamTy::Op(op_id)),
            ) => Some((*op_id, *alg, spacetime)),
            _ => None,
        } {
            let op = self.module.interner.get_op(op_id);
            if op.alg != alg {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        "cannot add operators from incompatible algebras",
                    )
                    .with_primary_label(span, "algebra mismatch"),
                );
            } else if let Err(d) =
                weyl_types::check_strict_add(&self.units, &op.reps.spacetime, spacetime, span)
            {
                self.diagnostics.push(d);
            }
            let err = weyl_types::add_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            Typed::new(Ty::op(op_id), err)
        } else {
            let err = weyl_types::add_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            let ty = if lt.ty.is_op() {
                lt.ty.clone()
            } else if rt.ty.is_op() {
                rt.ty.clone()
            } else if matches!(lt.ty, Ty::Series { .. }) {
                lt.ty.clone()
            } else if matches!(rt.ty, Ty::Series { .. }) || lt.ty.is_zero() {
                rt.ty.clone()
            } else if rt.ty.is_zero() {
                lt.ty.clone()
            } else if let (Ty::Scalar(a), Ty::Scalar(b)) = (&lt.ty, &rt.ty) {
                Ty::Scalar(promote_scalar(*a, *b))
            } else {
                lt.ty.clone()
            };
            Typed::new(ty, err)
        }
    }

    fn scalar_class(&self, scalar_id: ExprId, scalar_ty: ScalarTy) -> ScalarClass {
        match scalar_ty {
            ScalarTy::Complex => match self.imaginary_parity(scalar_id, 0) {
                Some(true) => ScalarClass::PureImaginary,
                Some(false) => ScalarClass::Real,
                None => ScalarClass::Complex,
            },
            _ => ScalarClass::Real,
        }
    }

    /// Whether scalar `id` is real (`Some(false)`) or purely imaginary (`Some(true)`):
    /// a product, quotient or integer power of real factors and the imaginary unit `i`.
    /// `None` for a general complex number.
    fn imaginary_parity(&self, id: ExprId, depth: u32) -> Option<bool> {
        if depth > 64 {
            return None;
        }
        let d = depth + 1;
        match &self.module.exprs[id] {
            Expr::ScalarRef(s) if self.is_imaginary_unit(s) => Some(true),
            Expr::Number(_) => Some(false),
            Expr::Neg(x) => self.imaginary_parity(*x, d),
            Expr::Mul(a, b) | Expr::Div(a, b) => {
                Some(self.imaginary_parity(*a, d)? ^ self.imaginary_parity(*b, d)?)
            }
            Expr::Pow { base, exp } => Some(self.imaginary_parity(*base, d)? && exp % 2 != 0),
            _ => match self.module.types.get_expr(id).map(|t| &t.ty) {
                Some(Ty::Scalar(ScalarTy::Complex)) | None => None,
                Some(Ty::Scalar(_)) => Some(false),
                Some(_) => None,
            },
        }
    }

    fn scale_op(
        &mut self,
        scalar_id: ExprId,
        scalar_typed: &Typed,
        scalar_val: Valuation,
        op_typed: &Typed,
        op_val: Valuation,
        span: Span,
    ) -> Typed {
        let scalar_ty = match scalar_typed.ty {
            Ty::Scalar(st) => st,
            _ => ScalarTy::Real,
        };
        let sclass = self.scalar_class(scalar_id, scalar_ty);
        let s_info = if scalar_typed.ty.is_zero() && scalar_typed.err.is_exact() {
            ValueInfo::exact_zero()
        } else {
            ValueInfo::with_err(scalar_typed.err.clone(), scalar_val)
        };
        let mut scaled = synth_scale(&mut self.module.interner, sclass, &s_info, op_typed);
        scaled.err =
            weyl_types::mul_err(&s_info, &ValueInfo::with_err(op_typed.err.clone(), op_val));
        let coeff_strict = self.strict_of(scalar_id);
        let mut mul_diags = Vec::new();
        let scaled = self.with_strict(&scaled, |s| {
            strict::strict_mul(&coeff_strict, s, span, &mut mul_diags)
        });
        self.diagnostics.extend(mul_diags);
        scaled
    }

    fn combine_mul(&mut self, lt: &Typed, rt: &Typed, span: Span) -> Typed {
        self.combine_mul_with_val(lt, Valuation::constant(), rt, Valuation::constant(), span)
    }

    fn combine_mul_with_val(
        &mut self,
        lt: &Typed,
        l_val: Valuation,
        rt: &Typed,
        r_val: Valuation,
        span: Span,
    ) -> Typed {
        if lt.ty.is_op() && rt.ty.is_op() {
            match synth_mul_in(&mut self.module.interner, &self.topo, lt, rt, span) {
                Ok(mut t) => {
                    t.err = weyl_types::mul_err(
                        &ValueInfo::with_err(lt.err.clone(), l_val),
                        &ValueInfo::with_err(rt.err.clone(), r_val),
                    );
                    t
                }
                Err(d) => {
                    self.diagnostics.push(d);
                    lt.clone()
                }
            }
        } else {
            let l_info = if lt.ty.is_zero() && lt.err.is_exact() {
                ValueInfo::exact_zero()
            } else {
                ValueInfo::with_err(lt.err.clone(), l_val)
            };
            let r_info = if rt.ty.is_zero() && rt.err.is_exact() {
                ValueInfo::exact_zero()
            } else {
                ValueInfo::with_err(rt.err.clone(), r_val)
            };
            let err = weyl_types::mul_err(&l_info, &r_info);
            let ty = if rt.ty.is_op() {
                rt.ty.clone()
            } else if lt.ty.is_op() {
                lt.ty.clone()
            } else if let (Ty::Scalar(a), Ty::Scalar(b)) = (&lt.ty, &rt.ty) {
                Ty::Scalar(promote_scalar(*a, *b))
            } else {
                lt.ty.clone()
            };
            Typed::new(ty, err)
        }
    }

    // =========================================================================
    // Pass 2: Global Rules (`claim`, `expand`, `estimate`, `compare`)
    // =========================================================================

    fn conserved_charges(&mut self, target: SmolStr, clause: &SyntaxNode, span: Span) -> ClaimKind {
        let charges: Vec<_> = clause
            .children()
            .iter()
            .map(|n| SmolStr::new(compact_atom_name(n)))
            .collect();
        self.deferred_conserves
            .push((target.clone(), charges.clone(), span));
        ClaimKind::Conserves { target, charges }
    }

    fn elaborate_claim(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        if self.try_symmetry_claim(stmt, item_id) {
            return;
        }
        let span = stmt.span(self.file);
        let sig = stmt.significant_children();
        let mut clauses = Vec::new();
        let mut i = 1; // skip `claim`

        while i < sig.len() {
            if matches!(&sig[i], SyntaxElement::Token(t) if t.kind() == TokenKind::KwAnd) {
                i += 1;
                continue;
            }
            if matches!(&sig[i], SyntaxElement::Node(n) if n.kind() == SyntaxKind::AtClause) {
                if let Some(ClaimKind::Condenses { at_point, .. }) = clauses.last_mut()
                    && let SyntaxElement::Node(n) = &sig[i]
                {
                    *at_point = n.trimmed_text();
                }
                i += 1;
                continue;
            }

            let Some(SyntaxElement::Node(lhs_node)) = sig.get(i) else {
                i += 1;
                continue;
            };

            match sig.get(i + 1) {
                // `claim H : Hermitian, local`
                Some(SyntaxElement::Node(td)) if td.kind() == SyntaxKind::TypeDesc => {
                    let target = SmolStr::new(compact_atom_name(lhs_node));
                    let props: Vec<SmolStr> = td
                        .descendants_tokens()
                        .into_iter()
                        .take_while(|t| t.kind() != TokenKind::KwConserves)
                        .filter(|t| t.kind() == TokenKind::Ident)
                        .map(|t| SmolStr::new(t.text()))
                        .collect();
                    if let Some(cc) = td
                        .children()
                        .iter()
                        .find(|n| n.kind() == SyntaxKind::ConservesClause)
                    {
                        clauses.push(self.conserved_charges(target.clone(), cc, span));
                    }
                    let subject = self.claim_subject(&target, lhs_node, &props);
                    let hamiltonian_ok = self.check_claim_property(&target, subject, &props, span);
                    // `invariant under 𝒢`: `under` is a keyword, so the group follows directly.
                    if let Some(pos) = props
                        .iter()
                        .position(|p| p.eq_ignore_ascii_case("invariant"))
                        && let Some(sym) = props.get(pos + 1)
                    {
                        // A verified group is recorded against the named operator, so that
                        // `T-Select` uses it only for that operator's equilibrium state; a
                        // bare expression is checked but names no state.
                        match subject {
                            ClaimSubject::Named => {
                                if let Some(group) = self.check_invariance(&target, None, sym, span)
                                {
                                    self.verified_symmetries.push((target.clone(), group));
                                }
                            }
                            ClaimSubject::Expr(root) => {
                                self.check_invariance(&target, Some(root), sym, span);
                            }
                            ClaimSubject::Undefined | ClaimSubject::Unchecked => {}
                        }
                    }
                    // Only a named operator shown Hermitian becomes the model's Hamiltonian:
                    // neither an undefined name, a bare expression, a scalar nor a refuted
                    // claim displaces the one declared.
                    if subject == ClaimSubject::Named
                        && hamiltonian_ok
                        && props.iter().any(|p| {
                            p.eq_ignore_ascii_case("Hermitian")
                                || p.eq_ignore_ascii_case("Hamiltonian")
                        })
                    {
                        self.hamiltonian = Some(target.clone());
                        self.deferred_ham.push((target.clone(), span));
                    }
                    clauses.push(ClaimKind::Property {
                        target,
                        properties: props,
                    });
                    i += 2;
                }
                // `claim ∂Λ condenses {1, e} at ...`
                Some(SyntaxElement::Node(cc)) if cc.kind() == SyntaxKind::CondenseClause => {
                    let boundary = SmolStr::new(compact_atom_name(lhs_node));
                    let anyons: Vec<SmolStr> = cc
                        .descendants_tokens()
                        .into_iter()
                        .filter(|t| matches!(t.kind(), TokenKind::Ident | TokenKind::Number))
                        .map(|t| SmolStr::new(t.text()))
                        .collect();
                    let at_point = if let Some(SyntaxElement::Node(at_n)) = sig.get(i + 2) {
                        if at_n.kind() == SyntaxKind::AtClause {
                            at_n.trimmed_text()
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    clauses.push(ClaimKind::Condenses {
                        boundary,
                        anyons,
                        at_point,
                    });
                    i += 2;
                }
                // `claim H conserves A_v, B_p`
                Some(SyntaxElement::Node(cc)) if cc.kind() == SyntaxKind::ConservesClause => {
                    let target = SmolStr::new(compact_atom_name(lhs_node));
                    clauses.push(self.conserved_charges(target, cc, span));
                    i += 2;
                }
                // `claim [A_v, B_p] = 0` or `claim x_c = 1`
                Some(SyntaxElement::Node(cl)) if cl.kind() == SyntaxKind::Clause => {
                    let approx = cl
                        .descendants_tokens()
                        .iter()
                        .any(|t| t.kind() == TokenKind::Approx);
                    let Some(rhs_node) = cl.children().into_iter().next() else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0002,
                                "this equation has no right-hand side",
                            )
                            .with_primary_label(span, "expected an expression after the relation"),
                        );
                        clauses.push(ClaimKind::Raw(lhs_node.trimmed_text()));
                        i += 2;
                        continue;
                    };
                    let lhs_id = self.elaborate_expr(lhs_node);
                    let rhs_id = self.elaborate_expr(&rhs_node);
                    self.check_claim_equation(lhs_id, rhs_id, approx, span);
                    self.check_equation_indices(lhs_id, rhs_id, span);
                    clauses.push(ClaimKind::Equation {
                        lhs: lhs_id,
                        rhs: rhs_id,
                        approx,
                    });
                    i += 2;
                }
                _ => {
                    clauses.push(ClaimKind::Raw(lhs_node.trimmed_text()));
                    i += 1;
                }
            }
        }

        // `T-Bdy` is a global rule: it is checked after every definition is elaborated.
        for clause in &clauses {
            if let ClaimKind::Condenses {
                boundary,
                anyons,
                at_point,
            } = clause
            {
                self.deferred_condenses.push(DeferredCondense {
                    boundary: boundary.clone(),
                    anyons: anyons.clone(),
                    at_point: at_point.clone(),
                    span,
                });
            }
        }

        self.module.items[item_id] = Item::Claim(ClaimDecl { clauses });
    }

    /// What a property claim is about. Only the properties checked here (`exact`,
    /// `Hermitian`, `local`, `invariant`) need the target resolved; a target that is not a
    /// declared name is then elaborated, and an undeclared name (`Missing`, `Missing₀`,
    /// `Missing_eff`), which as an expression would stand for a free real parameter, is
    /// told apart from an operator expression (`c_0`, `Σ_i S⁺_i`).
    fn claim_subject(
        &mut self,
        target: &str,
        lhs_node: &SyntaxNode,
        props: &[SmolStr],
    ) -> ClaimSubject {
        let checked = props.iter().any(|p| {
            ["exact", "Hermitian", "Hamiltonian", "local", "invariant"]
                .iter()
                .any(|q| p.eq_ignore_ascii_case(q))
        });
        if !checked {
            return ClaimSubject::Unchecked;
        }
        // A defined name is claimed by its name, whether or not a type was inferred for it.
        // `B₀` is a subscripted name rather than a `NameRef`, but is as much a name.
        if self.module.types.named_types.contains_key(target)
            || self.define_exprs.contains_key(target)
        {
            return ClaimSubject::Named;
        }
        // A bare name that is neither defined nor declared, nor the imaginary unit, is
        // undefined; a declared one (`i`, a coupling) is elaborated as the expression it is.
        if lhs_node.kind() == SyntaxKind::NameRef
            && self.module.symbols.get(target).is_none()
            && !self.is_imaginary_unit(target)
        {
            return ClaimSubject::Undefined;
        }
        let id = self.elaborate_expr(lhs_node);
        match &self.module.exprs[id] {
            Expr::ScalarRef(name)
                if !self.module.symbols.get(name).is_some() && !self.is_imaginary_unit(name) =>
            {
                ClaimSubject::Undefined
            }
            _ => ClaimSubject::Expr(id),
        }
    }

    /// Check the claimed `exact`, `Hermitian` and `local` of a named operator by its
    /// definition's type, and of an expression target (`Σ_i i Sᶻ_i`) by the type and
    /// normal form of the expression itself. An undefined name is reported as E0101.
    /// Returns whether the target was shown a Hermitian, fermion-parity-even and
    /// charge-neutral operator, the conditions on a model Hamiltonian.
    fn check_claim_property(
        &mut self,
        target: &str,
        subject: ClaimSubject,
        props: &[SmolStr],
        span: Span,
    ) -> bool {
        let (typed, body) = match subject {
            ClaimSubject::Unchecked => return false,
            ClaimSubject::Undefined => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{target}` is not defined, so it has no properties to claim"),
                    )
                    .with_primary_label(span, "undefined name"),
                );
                return false;
            }
            ClaimSubject::Named => (
                self.module.types.named_types.get(target).cloned(),
                self.define_exprs.get(target).copied(),
            ),
            ClaimSubject::Expr(id) => (self.module.types.get_expr(id).cloned(), Some(id)),
        };
        let wants_exact = props.iter().any(|p| p.eq_ignore_ascii_case("exact"));
        let hamiltonian = props.iter().any(|p| p.eq_ignore_ascii_case("Hamiltonian"));
        let wants_herm = hamiltonian || props.iter().any(|p| p.eq_ignore_ascii_case("Hermitian"));
        let wants_local = props.iter().any(|p| p.eq_ignore_ascii_case("local"));
        let Some(mut typed) = typed else {
            // An expression no type was inferred for: the claim is undecided, and an
            // undecided claim is not accepted.
            if wants_exact || wants_herm || wants_local {
                let help = if matches!(subject, ClaimSubject::Named) {
                    "fix the errors in its definition, from which its type is inferred"
                } else {
                    "define the operator and claim the property of its name"
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{target}` has no inferred type, so its properties are not decided"
                        ),
                    )
                    .with_primary_label(span, "claim not decided")
                    .with_help(help),
                );
            }
            return false;
        };
        if wants_exact && !typed.err.is_exact() {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "`{target}` carries {} and cannot be claimed exact",
                        typed.err
                    ),
                )
                .with_primary_label(span, "error grades are inferred"),
            );
        }
        if wants_herm || wants_local {
            // A definition's type is refined by its normal form when it is elaborated
            // (overlapping-support clause of T-Mul); an expression target is refined here.
            if let ClaimSubject::Expr(id) = subject
                && typed.ty.is_op()
                && let Some(class) = self.mode_class(id, true, &[])
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    class.herm,
                    class.grade,
                );
            }
            if let Some(body) = body
                && typed.ty.is_op()
                && let Some(poly) =
                    pauli::PauliNormalForms::new(self.sites_wrap()).normalize(&self.module, body)
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::herm_of(poly.as_ref()),
                    Some(weyl_canonical::Grade::Even),
                );
            }
            let def_span = self.define_spans.get(target).copied();
            let parity_even = typed
                .ty
                .as_op()
                .is_some_and(|op| self.module.interner.get_op(op).reps.parity.is_even());
            let hermitian = typed
                .ty
                .as_op()
                .is_some_and(|op| self.module.interner.get_op(op).herm == weyl_types::Herm::Herm);
            let locality = typed.ty.as_op().filter(|_| wants_local).map(|op| {
                let supp = &self.module.interner.get_op(op).supp;
                (4, self.support_diameter(supp, body))
            });
            let properties = check_operator_properties(
                &self.module.interner,
                target,
                &typed,
                weyl_types::OperatorClaim {
                    hermitian: wants_herm,
                    hamiltonian,
                    locality,
                },
                span,
                def_span,
            );
            let hermitian = hermitian && properties.is_ok();
            if let Err(diags) = properties {
                self.diagnostics.extend(diags);
            }
            // A ℤ_N-charged term is the parafermion analogue of odd fermion parity, and is
            // refused for the same reason under either claim: a charged operator fails to
            // commute with charged operators arbitrarily far away, so it is not local.
            if !parity_even {
                return false;
            }
            if let Some(body) = body {
                let (message, label) = match self.mode_charge(body) {
                    fermi::ModeCharge::Neutral => return hermitian,
                    _ if !wants_local && !hamiltonian => return false,
                    fermi::ModeCharge::Charged(n) => (
                        format!("`{target}` contains a ℤ_{n}-charged term"),
                        format!("nonzero ℤ_{n} charge"),
                    ),
                    fermi::ModeCharge::Undecided(n) => (
                        format!("`{target}` cannot be shown ℤ_{n}-neutral in every site order"),
                        format!("ℤ_{n} charge undecided"),
                    ),
                };
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0305, message)
                        .with_primary_label(span, label)
                        .with_help(
                            "a Hamiltonian and a local operator are both ℤ_N-neutral: a \
                             charged operator fails to commute with charged operators \
                             arbitrarily far away",
                        ),
                );
                return false;
            }
            return hermitian;
        }
        false
    }

    /// Both sides of an equation carry the same strict indices (`T-Idx-Add`).
    fn check_equation_indices(&mut self, lhs: ExprId, rhs: ExprId, span: Span) {
        if matches!(self.module.exprs[rhs], Expr::Number(0)) {
            return;
        }
        let (sl, sr) = (self.strict_of(lhs), self.strict_of(rhs));
        if let Err(d) = weyl_types::check_strict_add(&self.units, &sl, &sr, span) {
            self.diagnostics.push(d);
        }
    }

    fn check_claim_equation(&mut self, lhs: ExprId, rhs: ExprId, approx: bool, span: Span) {
        if !approx {
            // Exact equality `=` forbids non-Exact values (E0330), which then leave
            // nothing for a normal form to decide.
            let mut inexact = false;
            for eid in [lhs, rhs] {
                if let Some(t) = self.module.types.get_expr(eid)
                    && !t.err.is_exact()
                {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0330,
                            "uncertain or truncated value used where an exact value is required",
                        )
                        .with_primary_label(span, format!("value carries error grade {}", t.err))
                        .with_help("write `claim ... ≈ ... within 3σ` for approximate comparisons"),
                    );
                    inexact = true;
                }
            }
            if inexact {
                return;
            }

            if self.check_band_equation(lhs, rhs, span) {
                return;
            }
            // ClaimEq uses the complete set of operator definitions.
            self.deferred_equations.push((lhs, rhs, span));
        }
    }

    /// Check a numerical bracket not decided by the finite Pauli normal form.
    fn check_numeric_bracket_claim(&mut self, lhs: ExprId, rhs: ExprId, span: Span) {
        // Fermion-odd operators obey anticommutation relations (E0306).
        if let (
            Expr::Comm {
                lhs: a,
                rhs: b,
                anti,
            },
            Expr::Number(0),
        ) = (&self.module.exprs[lhs], &self.module.exprs[rhs])
        {
            let (a, b, anti) = (*a, *b, *anti);
            let odd =
                |id: ExprId| get_op_ty(&self.module, id).is_some_and(|op| op.reps.parity.is_odd());
            if odd(a) && odd(b) {
                if !anti {
                    // Any operator commutes with itself (`[c_i, c_i] = 0`); check the exact
                    // mode normal form (and syntactic identity) before diagnosing E0306.
                    if self.mode_bracket_equals(a, b, false, 0) == Some(true)
                        || self.module.exprs[a] == self.module.exprs[b]
                    {
                        return;
                    }
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0306,
                            "a commutator of two fermion-odd operators is claimed to vanish",
                        )
                        .with_primary_label(span, "fermion modes anticommute")
                        .with_reasoning(
                            "T-Ham",
                            Some(span),
                            "parity-odd operators satisfy canonical anticommutation relations: {c_i, c_j} = 0 and {c_i, c†_j} = δ_ij".to_string(),
                        )
                        .with_help("claim the anticommutator instead: `[c_i, c_j]₊ = 0`"),
                    );
                    return;
                } else {
                    // {c_i, c†_i} = 1: decided by the normal form where there is one,
                    // otherwise by recognizing an adjoint pair on the same mode.
                    let strip = |id: ExprId| match &self.module.exprs[id] {
                        Expr::Adjoint(inner) => (true, self.module.exprs[*inner].clone()),
                        other => (false, other.clone()),
                    };
                    let ((da, ea), (db, eb)) = (strip(a), strip(b));
                    // Neither decided nor an adjoint pair: the claim goes on to the rules
                    // below, which leave a mode bracket undecided rather than accept it.
                    let nonzero = match self.fermion_bracket_vanishes(a, b, true) {
                        Some(zero) => Some(!zero),
                        None => (da != db && ea == eb).then_some(true),
                    };
                    if let Some(nonzero) = nonzero {
                        if nonzero {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0340,
                                    "claimed anticommutator is zero, but the two odd operators share a mode",
                                )
                                .with_primary_label(span, "anticommutator is non-zero"),
                            );
                        }
                        return;
                    }
                }
            }
        }

        // Fermion operators of any parity: the bracket is computed in normal form
        // (`[n_i, c†_i] = c†_i` is not zero, whatever the grades say).
        if let (
            Expr::Comm {
                lhs: a,
                rhs: b,
                anti,
            },
            Expr::Number(value),
        ) = (&self.module.exprs[lhs], &self.module.exprs[rhs])
            && let Some(zero) = self.mode_bracket_equals(*a, *b, *anti, *value)
        {
            if !zero {
                let kind = if *anti {
                    "anticommutator"
                } else {
                    "commutator"
                };
                let claimed = if *value == 0 {
                    "zero".to_string()
                } else {
                    value.to_string()
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0340,
                        format!("claimed {kind} is {claimed}, but its normal form is not"),
                    )
                    .with_primary_label(span, format!("{kind} differs from the claim"))
                    .with_reasoning(
                        "T-Comm",
                        Some(span),
                        "the operands overlap, so the bracket was normal-ordered with the canonical (anti)commutation relations and compared with zero".to_string(),
                    ),
                );
            }
            return;
        }

        // Two mode operands are invisible to the Pauli bicharacter, which besides decides
        // only a vanishing bracket: without a normal form (past the expansion budget, or
        // outside the supported algebras) the claim is undecided, and an undecided claim
        // is not accepted.
        if let (Expr::Comm { lhs: a, rhs: b, .. }, Expr::Number(value)) =
            (&self.module.exprs[lhs], &self.module.exprs[rhs])
        {
            let modes =
                |id: ExprId| get_op_ty(&self.module, id).is_some_and(|op| op.reps.has_modes());
            if (modes(*a) && modes(*b)) || *value != 0 {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0340,
                        "the bracket has no normal form here, so the claim is not decided",
                    )
                    .with_primary_label(span, "bracket not decided")
                    .with_help("the expansion exceeds the normal-form budget or keeps a sum symbolic; claim it on smaller operators, a lower spin or a lattice of known length"),
                );
                return;
            }
        }

        // Verify commutator / anticommutator zero claims `[A, B] = 0` or `[A, B]₊ = 0`
        if let (
            Expr::Comm {
                lhs: a,
                rhs: b,
                anti,
            },
            Expr::Number(0),
        ) = (&self.module.exprs[lhs], &self.module.exprs[rhs])
            && let (Some(ta), Some(tb)) = (
                self.module.types.get_expr(*a).cloned(),
                self.module.types.get_expr(*b).cloned(),
            )
            && let Ok((_, Some(false))) =
                synth_comm_in(&mut self.module.interner, &self.topo, &ta, &tb, *anti, span)
        {
            let kind = if *anti {
                "anticommutator"
            } else {
                "commutator"
            };
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0340,
                    format!(
                        "claimed {kind} is zero, but the Pauli symplectic bicharacter disagrees"
                    ),
                )
                .with_primary_label(span, format!("{kind} is non-zero")),
            );
        }
    }

    fn elaborate_expand(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let name = extract_expand_lhs(stmt);
        let mut target_id = self.alloc_expr(Expr::Number(0), span);
        let mut around_id = self.alloc_expr(Expr::Number(0), span);
        let mut truncs: Vec<Trunc> = Vec::new();
        let mut point = None;
        let mut sector = None;

        // In prefix form the first operand is the method. In suffix form it is the target.
        let sig = stmt.significant_children();
        let first_operand = sig.windows(2).find_map(|pair| match pair {
            [SyntaxElement::Token(assign), SyntaxElement::Node(rhs)]
                if assign.kind() == TokenKind::ColonEq =>
            {
                Some(rhs)
            }
            _ => None,
        });
        let mut method =
            first_operand.map_or_else(|| SmolStr::new("pCUT"), |n| n.trimmed_text().into());
        let mut has_of = false;
        let mut has_by = false;

        for child in stmt.children() {
            match child.kind() {
                SyntaxKind::Clause => {
                    let c_sig = child.significant_children();
                    if let (Some(SyntaxElement::Token(kw)), Some(SyntaxElement::Node(expr_n))) =
                        (c_sig.first(), c_sig.get(1))
                    {
                        match kw.kind() {
                            TokenKind::KwOf => {
                                has_of = true;
                                target_id = self.elaborate_expr(expr_n);
                            }
                            TokenKind::KwBy => {
                                has_by = true;
                                method = SmolStr::new(expr_n.trimmed_text());
                                if let Some(target) = first_operand {
                                    target_id = self.elaborate_expr(target);
                                }
                            }
                            TokenKind::KwAround => around_id = self.elaborate_expr(expr_n),
                            _ => {}
                        }
                    }
                }
                SyntaxKind::ExpandSpec => {
                    let spec_text = uncommented(&child);
                    if let Some(at) = weyl_syntax::lex(&spec_text)
                        .iter()
                        .find(|t| t.kind == TokenKind::KwAt)
                    {
                        if !truncs.is_empty() {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0412,
                                    "only the primary pCUT expansion accepts an expansion point",
                                )
                                .with_primary_label(span, "unsupported expansion point"),
                            );
                            return;
                        }
                        point = Some(
                            spec_text[at.end()..]
                                .trim()
                                .trim_end_matches(',')
                                .to_string(),
                        );
                    }
                    match try_parse_expand_spec_trunc(&spec_text) {
                        Some(t) => truncs.push(t),
                        None => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0101,
                                    format!("cannot parse expansion truncation `{spec_text}`"),
                                )
                                .with_primary_label(
                                    child.span(self.file),
                                    "malformed truncation order",
                                ),
                            );
                        }
                    }
                }
                SyntaxKind::SectorClause => {
                    sector = Some(uncommented(&child).trim().to_string());
                }
                _ => {}
            }
        }

        if !has_of && !has_by {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("missing `of <target>` or `by <method>` in `expand` (got `{method}`)"),
                )
                .with_primary_label(span, "missing `of` or `by` clause"),
            );
            return;
        }

        if [target_id, around_id]
            .iter()
            .filter_map(|id| self.module.types.get_expr(*id))
            .any(|t| t.ty.outside_operators())
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    "Hamiltonian expansion requires Hamiltonian operands",
                )
                .with_primary_label(span, "operand belongs to a different formalism"),
            );
            return;
        }
        let primary_trunc = truncs
            .first()
            .cloned()
            .unwrap_or_else(|| Trunc::box_trunc(&[("x", 15)]));
        let alt_trunc = truncs.get(1).cloned();

        let method = match method.to_lowercase().as_str() {
            "pcut" => ExpansionMethod::Pcut,
            "sw" | "schrieffer-wolff" | "schrieffer–wolff" => ExpansionMethod::Sw,
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("unknown expansion method `{method}`; expected pCUT or SW"),
                    )
                    .with_primary_label(span, "unknown expansion method"),
                );
                return;
            }
        };
        let mut zeroed: Vec<SmolStr> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Given(g)
                    if method == ExpansionMethod::Pcut
                        && matches!(g.identity, GivenIdentity::SmallParameter) =>
                {
                    Some(&g.names)
                }
                _ => None,
            })
            .flatten()
            .filter(|v| primary_trunc.vars.index_of(v).is_none())
            .cloned()
            .collect();
        let mut fixed = Vec::new();
        let mut integers = std::collections::BTreeMap::new();
        if let Some(point) = point {
            let parse = || -> Result<_, String> {
                if method != ExpansionMethod::Pcut || primary_trunc.vars.len() != 1 {
                    return Err("an expansion point needs a single-variable pCUT series".into());
                }
                let mut seen = std::collections::BTreeSet::new();
                let mut fixed = Vec::new();
                let mut integers = std::collections::BTreeMap::new();
                for part in point.split(',') {
                    let (names, raw) = part
                        .rsplit_once('=')
                        .ok_or("expected parameter = rational value")?;
                    let value = raw
                        .trim()
                        .replace('−', "-")
                        .parse::<Rational>()
                        .map_err(|_| format!("expected an exact rational value, got {raw}"))?;
                    for name in names.split('=').map(str::trim) {
                        if !seen.insert(name) {
                            return Err(format!("{name} is fixed twice"));
                        }
                        if zeroed.iter().any(|n| n == name) {
                            if !value.is_zero() {
                                fixed.push((SmolStr::new(name), value.clone()));
                            }
                        } else if self
                            .module
                            .symbols
                            .get(name)
                            .is_some_and(|s| s.is_integer_param)
                        {
                            let v = value
                                .to_string()
                                .parse::<i64>()
                                .ok()
                                .filter(|v| *v > 0)
                                .ok_or_else(|| format!("{name} requires a positive integer"))?;
                            integers.insert(SmolStr::new(name), v);
                        } else {
                            return Err(format!("expected an auxiliary parameter, got {name}"));
                        }
                    }
                }
                if !integers.is_empty()
                    && self.module.items.iter().any(|(_, item)| {
                        matches!(item,
                    Item::Given(g) if matches!(g.identity, GivenIdentity::PositiveInteger) &&
                        g.names.iter().any(|n| !integers.contains_key(n)))
                    })
                {
                    return Err("specify all positive integer parameters together".into());
                }
                fixed.sort_by(|a, b| a.0.cmp(&b.0));
                Ok((fixed, integers))
            };
            match parse() {
                Ok(parsed) => (fixed, integers) = parsed,
                Err(why) => {
                    self.diagnostics.push(
                        Diagnostic::error(DiagCode::E0412, why)
                            .with_primary_label(span, "invalid pCUT expansion point"),
                    );
                    return;
                }
            }
            zeroed.retain(|v| !fixed.iter().any(|(n, _)| n == v));
        }
        let sector = if let Some(clause) = sector {
            let normalized = clause.split_whitespace().collect::<Vec<_>>().join(" ");
            let body = normalized
                .strip_prefix("in the sector ")
                .or_else(|| normalized.strip_prefix("in sector "));
            if let (ExpansionMethod::Sw, Some(name)) = (method, body)
                && name.split_whitespace().count() == 1
            {
                Some(ExpansionSector::Named(name.into()))
            } else if method == ExpansionMethod::Pcut
                && let Some((names, value)) = body
                    .and_then(|s| s.strip_prefix("where every conserved "))
                    .and_then(|s| s.split_once(" equals "))
                && matches!(value, "+1" | "1")
                && names.split(',').all(|s| !s.trim().is_empty())
            {
                Some(ExpansionSector::ConservedPlus(
                    names.split(',').map(|n| SmolStr::new(n.trim())).collect(),
                ))
            } else {
                self.diagnostics.push(Diagnostic::error(DiagCode::E0320,
                        format!("unsupported sector `{clause}`: pCUT requires conserved stabilizers with eigenvalue +1"))
                        .with_primary_label(span, "unsupported sector selection"));
                return;
            }
        } else {
            None
        };
        if method == ExpansionMethod::Pcut {
            let mut h0_terms = Vec::new();
            self.collect_pcut_terms(around_id, &mut h0_terms);
            if let Err(diags) = check_pcut(&self.module.interner, &h0_terms, span) {
                self.diagnostics.extend(diags);
            }
        }

        let decl = ExpandDecl {
            name,
            method,
            target: target_id,
            around: around_id,
            primary_trunc,
            zeroed,
            point: fixed,
            integers,
            alt_trunc,
            sector,
        };
        let target = self
            .module
            .types
            .get_expr(target_id)
            .cloned()
            .unwrap_or_else(|| Typed::exact(Ty::Scalar(ScalarTy::Real)));
        self.module.morphisms.remove(&decl.name);
        let err = if decl.method == ExpansionMethod::Sw {
            self.elaborate_sw_morphism(&decl, &target.err, span)
        } else {
            let mut err = target.err.clone();
            let names: Vec<_> = decl.point.iter().map(|(n, _)| n.as_str()).collect();
            let remainder = if names.is_empty() {
                Err::perturbative(decl.primary_trunc.clone())
            } else {
                Err::sliced_total(
                    Some(&decl.primary_trunc.vars.vars[0]),
                    &names,
                    decl.primary_trunc.total_order().unwrap_or(0),
                )
            };
            err.trunc = err.trunc.join(&remainder.trunc);
            err.epi = err.epi.join(&remainder.epi);
            err
        };
        self.module
            .types
            .set_item(item_id, decl.name.clone(), Typed::new(target.ty, err));
        self.module.items[item_id] = Item::Expand(decl);
    }

    /// Recursively collect additive terms of `around` expression (expanding top-level `Ref`
    /// such as `H₀`) for `T-Pcut` commutativity and integer-coupling checks.
    fn collect_pcut_terms(&self, expr_id: ExprId, out: &mut Vec<PcutTermInfo>) {
        let span = self
            .module
            .spans
            .exprs
            .get(&expr_id)
            .copied()
            .unwrap_or(Span::dummy());
        match &self.module.exprs[expr_id] {
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                self.collect_pcut_terms(*a, out);
                self.collect_pcut_terms(*b, out);
            }
            Expr::Neg(inner) => self.collect_pcut_terms(*inner, out),
            Expr::Ref { name, .. } => {
                if let Some(&body) = self.define_exprs.get(name) {
                    // Only expand composite Hamiltonian definitions (sums/diffs), keep leaf stabilizers
                    match &self.module.exprs[body] {
                        Expr::Add(_, _) | Expr::Sub(_, _) | Expr::Neg(_) | Expr::Scale(_, _) => {
                            self.collect_pcut_terms(body, out);
                            return;
                        }
                        _ => {}
                    }
                }
                if let Some(op_ty) = self.expr_op_ty_id(expr_id) {
                    out.push(PcutTermInfo {
                        name: name.clone(),
                        op_ty,
                        coeff_is_integer: true,
                        coeff_desc: SmolStr::new("1"),
                        span,
                    });
                }
            }
            Expr::Scale(scalar, inner) => {
                let (is_int, desc) = self.classify_pcut_scalar(scalar);
                let term_name = self.short_term_label(*inner);
                if let Some(op_ty) = self.expr_op_ty_id(*inner) {
                    out.push(PcutTermInfo {
                        name: term_name,
                        op_ty,
                        coeff_is_integer: is_int,
                        coeff_desc: desc,
                        span,
                    });
                }
            }
            Expr::Sum { body, .. } => {
                let term_name = self.short_term_label(*body);
                if let Some(op_ty) = self.expr_op_ty_id(*body) {
                    out.push(PcutTermInfo {
                        name: term_name,
                        op_ty,
                        coeff_is_integer: true,
                        coeff_desc: SmolStr::new("1"),
                        span,
                    });
                }
            }
            _ => {
                if let Some(op_ty) = self.expr_op_ty_id(expr_id) {
                    out.push(PcutTermInfo {
                        name: self.short_term_label(expr_id),
                        op_ty,
                        coeff_is_integer: true,
                        coeff_desc: SmolStr::new("1"),
                        span,
                    });
                }
            }
        }
    }

    fn classify_pcut_scalar(&self, scalar: &ScalarExpr) -> (bool, SmolStr) {
        match scalar {
            ScalarExpr::Int(n) => (true, SmolStr::new(n.to_string())),
            ScalarExpr::Neg(inner) => self.classify_pcut_scalar(inner),
            ScalarExpr::Var(name) => {
                if let Some(sym) = self.module.symbols.get(name) {
                    if sym.is_integer_param {
                        (true, name.clone())
                    } else if sym.is_real_param || sym.is_small_param {
                        (false, SmolStr::new(format!("{name} (continuous real)")))
                    } else {
                        (true, name.clone())
                    }
                } else {
                    (false, name.clone())
                }
            }
            ScalarExpr::ImagUnit => (false, SmolStr::new("i")),
            ScalarExpr::Expr(_) => (false, SmolStr::new("<expr>")),
        }
    }

    fn expr_op_ty_id(&self, expr_id: ExprId) -> Option<OpTyId> {
        self.module.types.get_expr(expr_id)?.ty.as_op()
    }

    fn short_term_label(&self, expr_id: ExprId) -> SmolStr {
        match &self.module.exprs[expr_id] {
            Expr::Sum { body, .. } => self.short_term_label(*body),
            Expr::Ref { name, .. } => name.clone(),
            Expr::Gen {
                generator,
                comp,
                site,
            } => SmolStr::new(format!("{generator}^{comp}_{{{}}}", site.display_str())),
            _ => SmolStr::new("term"),
        }
    }

    fn elaborate_estimate(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let text = uncommented(stmt);
        let targets = extract_estimate_targets(stmt);
        let source = extract_word_after(&text, "from").unwrap_or_else(|| SmolStr::new("Δ"));
        let var = extract_word_after(&text, "in").unwrap_or_else(|| SmolStr::new("x"));
        let method = extract_word_after(&text, "by")
            .unwrap_or_default()
            .to_string();
        if method != "dlog-Padé" {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("unsupported estimate method `{method}`; expected dlog-Padé"),
                )
                .with_primary_label(stmt.span(self.file), "invalid estimate method"),
            );
            return;
        }
        if targets.is_empty()
            || targets
                .iter()
                .enumerate()
                .any(|(i, n)| !matches!(n.as_str(), "x_c" | "zν") || targets[..i].contains(n))
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    "dlog-Padé estimates x_c and zν; specify each requested quantity once",
                )
                .with_primary_label(stmt.span(self.file), "invalid estimate targets"),
            );
            return;
        }

        if self
            .module
            .types
            .named_types
            .get(&source)
            .is_some_and(|t| t.ty.outside_operators())
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("series extrapolation requires a series, got `{source}`"),
                )
                .with_primary_label(stmt.span(self.file), "invalid estimate source"),
            );
            return;
        }
        let at = match parse_estimate_at(&text) {
            Ok(at) => at,
            Err(why) => {
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0101, format!("malformed `at` clause: {why}"))
                        .with_primary_label(stmt.span(self.file), "invalid estimate point"),
                );
                return;
            }
        };
        let pade_epi = EpiKind::from_source(
            EpiSource::PadeSpread {
                family: method.clone(),
            },
            EpiMethod::JointEnsemble,
        );
        let out_err = if at.is_empty() {
            // Project out only the extrapolated variable `var`, preserving any truncation in
            // remaining variables of a multivariate series and retaining existing epistemic
            // sources.
            if let Some(src_typed) = self.module.types.named_types.get(&source) {
                Err {
                    trunc: src_typed.err.trunc.extrapolate_var(&var),
                    epi: src_typed.err.epi.join(&pade_epi),
                }
            } else {
                Err::epistemic(pade_epi)
            }
        } else {
            match self.estimate_point_err(&source, &var, &at) {
                Ok(slice) => Err {
                    trunc: slice.trunc.extrapolate_var(&var),
                    epi: slice.epi.join(&pade_epi),
                },
                Err(why) => {
                    self.diagnostics.push(
                        Diagnostic::error(DiagCode::E0101, why)
                            .with_primary_label(stmt.span(self.file), "invalid estimate point"),
                    );
                    return;
                }
            }
        };
        let decl = EstimateDecl {
            targets,
            source,
            method,
            var,
            at,
        };
        for t in decl.qualified_targets() {
            self.module.types.set_item(
                item_id,
                t,
                Typed::new(Ty::Scalar(ScalarTy::Real), out_err.clone()),
            );
        }
        self.module.items[item_id] = Item::Estimate(decl);
    }

    /// The label of the one-variable slice of `source`'s multivariate table at `at`: the
    /// table's total-order truncation with every small parameter fixed at zero substituted
    /// formally, and a truncation source for each one fixed at a nonzero value, whose
    /// missing orders the slice cannot see. Checks that every name is an integer parameter
    /// at a positive integer or at `∞` (the exact large-parameter limit of its family), or a
    /// small parameter of the table other than `var` at an exact value.
    fn estimate_point_err(
        &self,
        source: &str,
        var: &str,
        at: &[(SmolStr, crate::hir::PointValue)],
    ) -> Result<Err, String> {
        // The expansion of `source` itself, else the one multivariate expansion of the
        // program that derived observables such as `Δ ≔ ω(0)` of `H_eff` come from.
        let own = self.module.items.iter().find_map(|(_, item)| match item {
            Item::Expand(e) if e.name == source => Some(e.alt_trunc.clone()),
            _ => None,
        });
        let multi = own.unwrap_or_else(|| {
            let mut all = self.module.items.iter().filter_map(|(_, item)| match item {
                Item::Expand(e) => e.alt_trunc.clone(),
                _ => None,
            });
            match (all.next(), all.next()) {
                (Some(only), None) => Some(only),
                _ => None,
            }
        });
        let Some(multi) = multi else {
            return Err(format!(
                "`{source}` has no multivariate expansion to take a slice of; \
                 an `at` clause needs one expansion with a total-order truncation in several variables"
            ));
        };
        let order = multi.minimum_degree().unwrap_or(0);
        let mut fixed = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (name, value) in at {
            if !seen.insert(name.clone()) {
                return Err(format!("`{name}` is fixed twice"));
            }
            if name == var {
                return Err(format!(
                    "`{name}` is the extrapolation variable; it cannot be fixed"
                ));
            }
            let sym = self.module.symbols.get(name);
            if sym.is_some_and(|s| s.is_integer_param) {
                let Some(value) = value.exact() else {
                    continue;
                };
                if !value.is_integer() || *value <= Rational::zero() {
                    return Err(format!(
                        "`{name}` is a positive integer parameter, got {value}"
                    ));
                }
            } else if sym.is_some_and(|s| s.is_small_param) {
                let Some(value) = value.exact() else {
                    return Err(format!(
                        "`{name}` is a small parameter; only an integer parameter can be taken to `∞`"
                    ));
                };
                if multi.vars.index_of(name).is_none() {
                    return Err(format!(
                        "`{name}` is not a variable of the multivariate expansion of `{source}`"
                    ));
                }
                if !value.is_zero() {
                    fixed.push(name.as_str());
                }
            } else {
                return Err(format!(
                    "`{name}` is neither a positive integer parameter nor a small parameter"
                ));
            }
        }
        if multi.vars.index_of(var).is_none() {
            return Err(format!(
                "`{var}` is not a variable of the multivariate expansion of `{source}`"
            ));
        }
        Ok(Err::sliced_total(Some(var), &fixed, order))
    }

    fn elaborate_compare(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let text = uncommented(stmt);
        let target = extract_word_after(&text, "compare").unwrap_or_default();
        let Some(with) = weyl_syntax::lex(&text)
            .into_iter()
            .find(|token| token.kind == TokenKind::KwWith)
        else {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    "expected `compare <target> with <reference>`",
                )
                .with_primary_label(stmt.span(self.file), "missing reference"),
            );
            return;
        };
        let lhs = &text[..with.start];
        let reference = text[with.end()..]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let fail = |why: String| {
            Diagnostic::error(DiagCode::E0101, why)
                .with_primary_label(stmt.span(self.file), "invalid comparison")
        };
        let words = lhs.split_whitespace().skip(2).collect::<Vec<_>>();
        let order = match words.as_slice() {
            [] => None,
            ["through", "total", "order", n] | ["through", "order", n] => match n.parse() {
                Ok(n) if n > 0 => Some(n),
                _ => {
                    self.diagnostics
                        .push(fail(format!("invalid comparison order `{n}`")));
                    return;
                }
            },
            _ => {
                self.diagnostics.push(fail(format!(
                    "unexpected comparison clause `{}`",
                    words.join(" ")
                )));
                return;
            }
        };
        let free_fermion_point = if reference.to_lowercase().starts_with("free fermion") {
            let mut names = Vec::new();
            let fields = reference.split_whitespace().collect::<Vec<_>>();
            match fields.as_slice() {
                [_, kind] if matches!(kind.to_lowercase().as_str(), "fermions" | "fermion") => (),
                [_, kind, "at", point @ ..]
                    if !point.is_empty()
                        && matches!(kind.to_lowercase().as_str(), "fermions" | "fermion") =>
                {
                    for part in point.join(" ").split(',') {
                        let Some((vars, value)) = part.rsplit_once('=') else {
                            self.diagnostics.push(fail(
                                "expected a free-fermion point such as κ₁ = κ₂ = 0".into(),
                            ));
                            return;
                        };
                        if !value.trim().parse::<Rational>().is_ok_and(|v| v.is_zero()) {
                            self.diagnostics.push(fail(
                                "the free-fermion solution requires zero auxiliary couplings"
                                    .into(),
                            ));
                            return;
                        }
                        for var in vars.split('=').map(str::trim) {
                            let small = self.module.items.iter().any(|(_,item)| {
                                matches!(item, Item::Given(g) if matches!(g.identity, GivenIdentity::SmallParameter)
                                    && g.names.iter().any(|n| n == var))
                            });
                            let kept = self.module.items.iter().any(|(_, item)| {
                                matches!(item, Item::Expand(e) if e.name == target
                                    && e.primary_trunc.vars.index_of(var).is_some())
                            });
                            if !small || kept || names.iter().any(|n: &SmolStr| n == var) {
                                self.diagnostics.push(fail(format!(
                                    "expected a distinct auxiliary small parameter, got `{var}`"
                                )));
                                return;
                            }
                            names.push(SmolStr::new(var));
                        }
                    }
                }
                _ => {
                    self.diagnostics.push(fail(format!(
                        "unsupported free-fermion reference `{reference}`"
                    )));
                    return;
                }
            }
            Some(names)
        } else {
            None
        };
        self.module.items[item_id] = Item::Compare(CompareDecl {
            target,
            order,
            free_fermion_point,
            reference,
            raw: text,
        });
    }
}

// =============================================================================
// CST extraction helpers
// =============================================================================

fn elem_text(e: &SyntaxElement) -> String {
    match e {
        SyntaxElement::Node(n) => n.text(),
        SyntaxElement::Token(t) => t.text().to_string(),
    }
}

fn uncommented(node: &SyntaxNode) -> String {
    node.descendants_tokens()
        .iter()
        .filter(|t| t.kind() != TokenKind::Comment)
        .map(|t| t.text())
        .collect()
}

/// The target of a `claim <target> : <properties>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClaimSubject {
    /// None of the claimed properties is checked against the target here.
    Unchecked,
    /// A declared name, checked by its type and definition.
    Named,
    /// An expression, checked by its own type and normal form.
    Expr(ExprId),
    /// A name that nothing declares.
    Undefined,
}

fn compact_atom_name(node: &SyntaxNode) -> String {
    node.text().trim().to_string()
}

fn split_define_lhs(node: &SyntaxNode) -> (SmolStr, Option<SmolStr>, SmolStr) {
    let full = SmolStr::new(compact_atom_name(node));
    if node.kind() != SyntaxKind::PostfixAtom {
        return (full.clone(), None, full);
    }
    let mut base = String::new();
    let mut sub = None;
    for child in node.children() {
        match child.kind() {
            SyntaxKind::NameRef => base = child.trimmed_text(),
            SyntaxKind::SubscriptArg => {
                let t = child.trimmed_text();
                if let Some(rest) = t.strip_prefix('_') {
                    sub = Some(SmolStr::new(
                        rest.trim_start_matches('{').trim_end_matches('}'),
                    ));
                }
            }
            _ => {}
        }
    }
    if base.is_empty() {
        (full.clone(), None, full)
    } else if sub.is_some() {
        (SmolStr::new(base), sub, full)
    } else {
        // Unicode subscript digit like `H₀`, `e₀` -> keep as atomic name
        (full.clone(), None, full)
    }
}

/// The binder and, when written, its domain.
fn parse_big_op_subscript(s: &str) -> (SmolStr, Option<DomainExpr>) {
    let bond = s
        .strip_prefix('⟨')
        .and_then(|r| r.strip_suffix('⟩'))
        .or_else(|| s.strip_prefix('<').and_then(|r| r.strip_suffix('>')));
    if let Some((i, j)) = bond.and_then(|inner| inner.split_once(','))
        && !i.trim().is_empty()
        && !j.trim().is_empty()
    {
        return (
            SmolStr::new(i.trim()),
            Some(DomainExpr::Bonds {
                partner: SmolStr::new(j.trim()),
            }),
        );
    }
    if let Some((lhs, rhs)) = s.split_once('∋').or_else(|| s.split_once("\\ni")) {
        return (
            SmolStr::new(lhs.trim()),
            Some(DomainExpr::IncidentEdges {
                vertex: SmolStr::new(rhs.trim()),
            }),
        );
    }
    if let Some((lhs, rhs)) = s.split_once('∈').or_else(|| s.split_once("\\in")) {
        let rhs_t = rhs.trim();
        let dom = if rhs_t.starts_with('∂') {
            DomainExpr::BoundaryEdges {
                plaquette: SmolStr::new(rhs_t.trim_start_matches('∂')),
            }
        } else {
            DomainExpr::Named(SmolStr::new(rhs_t))
        };
        return (SmolStr::new(lhs.trim()), Some(dom));
    }
    (SmolStr::new(s), None)
}

fn parse_site_expr(s: &str) -> SiteExpr {
    let trimmed = s.trim();
    if let Some((prefix, rest)) = trimmed.split_once('_') {
        let inner = rest.trim_start_matches('{').trim_end_matches('}').trim();
        if let Some((var, delta_s)) = inner.split_once('+')
            && let Ok(d) = delta_s.trim().parse::<i32>()
        {
            return SiteExpr::Indexed {
                prefix: SmolStr::new(prefix),
                var: SmolStr::new(var.trim()),
                delta: d,
            };
        }
        if let Some((var, delta_s)) = inner.split_once('-').or_else(|| inner.split_once('−'))
            && let Ok(d) = delta_s.trim().parse::<i32>()
            && let Some(neg_d) = d.checked_neg()
        {
            return SiteExpr::Indexed {
                prefix: SmolStr::new(prefix),
                var: SmolStr::new(var.trim()),
                delta: neg_d,
            };
        }
        return SiteExpr::Indexed {
            prefix: SmolStr::new(prefix),
            var: SmolStr::new(inner),
            delta: 0,
        };
    }
    // A bare shifted index `i+1` / `i−1` is the site `i` displaced by one cell;
    // when the base is a literal integer (e.g. `1+1`), fold it to its canonical site `2`.
    for (sep, neg) in [('+', false), ('-', true), ('−', true)] {
        if let Some((var, delta_s)) = trimmed.split_once(sep)
            && !var.trim().is_empty()
        {
            let var_t = var.trim();
            if let (Ok(base), Ok(d)) = (var_t.parse::<i64>(), delta_s.trim().parse::<i64>())
                && let Some(folded) = if neg {
                    base.checked_sub(d)
                } else {
                    base.checked_add(d)
                }
            {
                return SiteExpr::Var(SmolStr::new(folded.to_string()));
            }
            if let Ok(d) = delta_s.trim().parse::<i32>()
                && let Some(delta) = if neg { d.checked_neg() } else { Some(d) }
            {
                let var = SmolStr::new(var_t);
                return SiteExpr::Indexed {
                    prefix: var.clone(),
                    var,
                    delta,
                };
            }
        }
    }
    SiteExpr::Var(SmolStr::new(trimmed))
}

/// `site` reduced to its representative on a ring of `period` sites numbered
/// `1..=period`: a literal site modulo the period, a shifted index `i+δ` to the
/// displacement nearest zero.
fn reduce_ring_site(site: SiteExpr, period: i64) -> SiteExpr {
    match &site {
        SiteExpr::Var(v) if let Ok(n) = v.parse::<i64>() => n.checked_sub(1).map_or(site, |m| {
            SiteExpr::Var(SmolStr::new((m.rem_euclid(period) + 1).to_string()))
        }),
        SiteExpr::Indexed { prefix, var, delta } if prefix == var => {
            let d = i64::from(*delta).rem_euclid(period);
            let d = if d > period / 2 { d - period } else { d };
            match i32::try_from(d) {
                Ok(0) => SiteExpr::Var(var.clone()),
                Ok(delta) => SiteExpr::Indexed {
                    prefix: prefix.clone(),
                    var: var.clone(),
                    delta,
                },
                Err(_) => site,
            }
        }
        _ => site,
    }
}

fn site_expr_to_cell_site(site: &SiteExpr) -> (CellOffset, SmolStr) {
    match site {
        SiteExpr::Indexed { prefix, delta, .. } => (CellOffset::new(*delta, 0), prefix.clone()),
        SiteExpr::Var(v) => (CellOffset::new(0, 0), v.clone()),
        SiteExpr::Raw(r) => (CellOffset::new(0, 0), r.clone()),
    }
}

fn expr_to_scalar(expr: &Expr, id: ExprId, complex: bool) -> ScalarExpr {
    match expr {
        Expr::Number(n) => ScalarExpr::Int(*n),
        Expr::ScalarRef(s) if complex && s == "i" => ScalarExpr::ImagUnit,
        Expr::ScalarRef(s) => ScalarExpr::Var(s.clone()),
        Expr::Neg(inner) => ScalarExpr::Neg(Box::new(ScalarExpr::Expr(*inner))),
        _ => ScalarExpr::Expr(id),
    }
}

fn extract_expand_lhs(stmt: &SyntaxNode) -> SmolStr {
    if let Some(elem) = stmt.significant_children().into_iter().nth(1)
        && !matches!(&elem, SyntaxElement::Token(t) if t.kind() == TokenKind::ColonEq)
    {
        return SmolStr::new(elem_text(&elem).trim());
    }
    SmolStr::new("H_eff")
}

fn extract_estimate_targets(stmt: &SyntaxNode) -> Vec<SmolStr> {
    let mut targets = Vec::new();
    for elem in stmt.significant_children().into_iter().skip(1) {
        if matches!(&elem, SyntaxElement::Token(t) if t.kind() == TokenKind::KwFrom) {
            break;
        }
        match elem {
            SyntaxElement::Node(n) if n.kind() == SyntaxKind::ParenExpr => {
                // Split by `,` inside `(x_c, zν)`
                let inner = n
                    .trimmed_text()
                    .trim_start_matches('(')
                    .trim_end_matches(')')
                    .to_string();
                for part in inner.split(',') {
                    let p = part.trim();
                    if !p.is_empty() {
                        targets.push(SmolStr::new(p));
                    }
                }
            }
            SyntaxElement::Node(n) => targets.push(SmolStr::new(compact_atom_name(&n))),
            SyntaxElement::Token(t) if t.kind() == TokenKind::Ident => {
                targets.push(SmolStr::new(t.text()));
            }
            _ => {}
        }
    }
    targets
}

/// The `at J = 1, κ₁ = 1/100` clause of an `estimate`, between `at` and `by`/`in`: names
/// with exact values as written. Empty without the clause.
pub(crate) fn parse_estimate_at(
    text: &str,
) -> Result<Vec<(SmolStr, crate::hir::PointValue)>, String> {
    let tokens = weyl_syntax::lex(text);
    let Some(from) = tokens.iter().position(|t| t.kind == TokenKind::KwFrom) else {
        return Ok(Vec::new());
    };
    let Some(at) = tokens[from..]
        .iter()
        .position(|t| t.kind == TokenKind::KwAt)
    else {
        return Ok(Vec::new());
    };
    let start = tokens[from + at].end();
    let end = tokens[from + at..]
        .iter()
        .find(|t| matches!(t.kind, TokenKind::KwBy | TokenKind::KwIn))
        .map_or(text.len(), |t| t.start);
    parse_point_clause(&text[start..end])
}

/// `J = 1, κ₁ = 1/100`: names with exact values, or `J = ∞` for a limit.
pub(crate) fn parse_point_clause(
    clause: &str,
) -> Result<Vec<(SmolStr, crate::hir::PointValue)>, String> {
    let mut at = Vec::new();
    for part in clause.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (name, value) = part
            .split_once('=')
            .ok_or_else(|| format!("expected `name = value`, got `{part}`"))?;
        let (name, value) = (name.trim(), value.trim());
        if name.is_empty() {
            return Err(format!("expected `name = value`, got `{part}`"));
        }
        // `−` is the canonical minus; the number parser reads the ASCII one.
        let value = if value == "∞" {
            crate::hir::PointValue::Infinity
        } else {
            crate::hir::PointValue::Exact(
                value
                    .replace('\u{2212}', "-")
                    .parse::<Rational>()
                    .map_err(|_| format!("`{value}` is not an exact number or `∞`"))?,
            )
        };
        at.push((SmolStr::new(name), value));
    }
    if at.is_empty() {
        return Err("`at` names no parameter".to_string());
    }
    // One spelling per point, whatever order the assignments are written in, so that an
    // estimate and a gate naming the same point agree.
    at.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(at)
}

fn extract_word_after(text: &str, keyword: &str) -> Option<SmolStr> {
    let mut iter = text.split_whitespace();
    while let Some(w) = iter.next() {
        if w == keyword {
            return iter
                .next()
                .map(|s| SmolStr::new(s.trim_matches(&[',', '(', ')'][..])));
        }
    }
    None
}

pub(crate) fn try_parse_expand_spec_trunc(spec: &str) -> Option<Trunc> {
    // Handle `to O(x¹⁵)` / `to O(x^15)` / `to O(κ₁⁵)`
    if let Some(start) = spec.find("O(") {
        let rest = &spec[start + 2..];
        if let Some(end) = rest.find(')') {
            let inner = rest[..end].trim();
            // Extract variable prefix (including Unicode subscripts `₀..=₉`), stopping at
            // `^` or Unicode superscript digits `⁰..=⁹`.
            let is_superscript_digit =
                |c: char| matches!(c, '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹');
            let var: String = inner
                .chars()
                .take_while(|c| {
                    c.is_alphabetic()
                        || *c == '_'
                        || ('₀'..='₉').contains(c)
                        || (c.is_ascii_digit() && !inner.starts_with(*c))
                })
                .take_while(|c| *c != '^' && !is_superscript_digit(*c))
                .collect();
            if !var.is_empty() {
                let exp_raw = inner[var.len()..].trim();
                if exp_raw.is_empty() {
                    return Some(Trunc::box_trunc(&[(var.as_str(), 1)]));
                }
                let exp_part = exp_raw.strip_prefix('^').map(str::trim).unwrap_or(exp_raw);
                let exp_decoded = decode_superscript(exp_part);
                if let Ok(n) = exp_decoded.parse::<u32>() {
                    return Some(Trunc::box_trunc(&[(var.as_str(), n)]));
                }
            }
        }
        return None;
    }
    // Handle `to total order 10 in (x, κ₁, κ₂)` (keeping through order 10 => remainder order 11)
    if let Some(idx) = spec.find("total order") {
        let rest = &spec[idx + "total order".len()..];
        let order: u32 = rest.split_whitespace().next()?.parse::<u32>().ok()?;
        let rem_order = order.checked_add(1)?;
        let (lp, rp) = (rest.find('(')?, rest.find(')')?);
        if lp < rp {
            let vars_raw: Vec<String> = rest[lp + 1..rp]
                .split(',')
                .map(|s| s.trim().to_string())
                .collect();
            if !vars_raw.is_empty() && vars_raw.iter().all(|s| !s.is_empty()) {
                let var_refs: Vec<&str> = vars_raw.iter().map(String::as_str).collect();
                return Some(Trunc::total_trunc(&var_refs, rem_order));
            }
        }
        return None;
    }
    None
}

fn parse_vulgar_fraction(s: &str) -> Option<(i64, i64)> {
    match s.trim() {
        "½" => Some((1, 2)),
        "⅓" => Some((1, 3)),
        "⅔" => Some((2, 3)),
        "¼" => Some((1, 4)),
        "¾" => Some((3, 4)),
        "⅕" => Some((1, 5)),
        "⅖" => Some((2, 5)),
        "⅗" => Some((3, 5)),
        "⅘" => Some((4, 5)),
        "⅙" => Some((1, 6)),
        "⅚" => Some((5, 6)),
        "⅐" => Some((1, 7)),
        "⅛" => Some((1, 8)),
        "⅜" => Some((3, 8)),
        "⅝" => Some((5, 8)),
        "⅞" => Some((7, 8)),
        "⅑" => Some((1, 9)),
        "⅒" => Some((1, 10)),
        _ => None,
    }
}

/// Promote two scalar types to their common supertype (`Complex > Real > Int > Nat`).
fn promote_scalar(a: ScalarTy, b: ScalarTy) -> ScalarTy {
    match (a, b) {
        (ScalarTy::Complex, _) | (_, ScalarTy::Complex) => ScalarTy::Complex,
        (ScalarTy::Real, _) | (_, ScalarTy::Real) => ScalarTy::Real,
        (ScalarTy::Int, _) | (_, ScalarTy::Int) => ScalarTy::Int,
        (ScalarTy::Nat, _) | (_, ScalarTy::Nat) => ScalarTy::Nat,
        (ScalarTy::Bool, ScalarTy::Bool) => ScalarTy::Bool,
    }
}

/// True iff `id` is a syntactic literal zero (`0`, `-0`, `0.0` lowered to `0 / 1`, etc.).
pub(super) fn is_literal_zero(exprs: &crate::Arena<Expr>, id: ExprId) -> bool {
    match &exprs[id] {
        Expr::Number(0) => true,
        Expr::Neg(inner) => is_literal_zero(exprs, *inner),
        Expr::Div(num, _) => is_literal_zero(exprs, *num),
        _ => false,
    }
}

/// Parse a decimal literal (e.g. `0.5`, `1.25`) into a reduced `(numerator, denominator)` pair.
fn parse_decimal_rational(raw: &str) -> Option<(i64, i64)> {
    let (int_part, frac_part) = raw.split_once('.')?;
    if int_part.is_empty()
        || frac_part.is_empty()
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let frac_trimmed = frac_part.trim_end_matches('0');
    let int_val = int_part.parse::<i128>().ok()?;
    if frac_trimmed.is_empty() {
        return Some((i64::try_from(int_val).ok()?, 1));
    }
    let pow10 = 10i128.checked_pow(u32::try_from(frac_trimmed.len()).ok()?)?;
    let frac_val = frac_trimmed.parse::<i128>().ok()?;
    let num = int_val.checked_mul(pow10)?.checked_add(frac_val)?;
    let (mut a, mut b) = (num, pow10);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    let g = a.max(1);
    Some((i64::try_from(num / g).ok()?, i64::try_from(pow10 / g).ok()?))
}

/// Helper accessor for SIR lowering to inspect an interned `OpTy`.
pub fn get_op_ty(hir: &HirModule, id: ExprId) -> Option<OpTy> {
    let op_id = hir.types.get_expr(id)?.ty.as_op()?;
    Some(hir.interner.get_op(op_id).clone())
}
