//! Two-pass type-guided `CST → HIR` elaborator and physical type checker.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::{CRational, PauliAxis};
use weyl_num::Rational;
use weyl_syntax::ast;
use weyl_syntax::ast::term;
use weyl_syntax::{ClaimCause, ClaimDecision, ClaimFailure};
use weyl_syntax::{
    DiagCode, Diagnostic, FileId, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind,
};
use weyl_types::{
    AbelianTopoTheory, AlgId, AnyonCharge, CellOffset, EpiKind, EpiMethod, EpiSource, Err,
    ErrLattice, Kind, OpTy, OpTyId, PcutTermInfo, RegionClassId, ScalarClass, ScalarTy,
    StabilizerCatalog, SymmetrySpec, Trunc, Ty, Typed, UnitContext, Valuation, ValueInfo, VarSet,
    check_operator_properties, synth_add_in_units, synth_comm_in, synth_gen, synth_mul,
    synth_mul_in, synth_scale,
};

use crate::hir::{
    CellSet, ClaimDecl, ClaimKind, CompIdx, CompareDecl, DefineDecl, DefinitionForm, DomainExpr,
    ExpandDecl, ExpansionMethod, Expr, ExprId, FamilyIndex, GivenIdentity, HirModule, InferDecl,
    Item, ItemId, Property, Reference, ScalarExpr, Script, SiteExpr, SymbolInfo, Term,
    TheoryMorphism, WrittenDefinition, cohomology_group, definition_form, family_index,
};

mod action;
mod claim;
pub mod double;
mod expr;
mod fermi;
mod given;
mod global;
mod helpers;
pub(crate) mod incremental;
pub(crate) mod morphism;
mod native;
mod pauli;
pub(crate) mod statement;
mod states;
mod strict;
mod symmetry;

pub use helpers::get_op_ty;
use helpers::*;

use crate::lattice::Lattice;
use global::DeferredCondense;

/// Operator reads need only the effective Hamiltonian. The pass also needs the clusters.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ElaboratedExpansion {
    Finite(crate::sir::SwEffective),
    Lattice(std::sync::Arc<crate::sir::CompletedLatticeExpansion>),
}

impl ElaboratedExpansion {
    pub fn effective(&self) -> crate::sir::SwEffective {
        match self {
            Self::Finite(e) => e.clone(),
            Self::Lattice(e) => crate::sir::SwEffective::Numeric(e.effective.clone()),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ElaborationArtifacts {
    /// Keep the producing model so downstream passes can validate reuse.
    pub expansions: BTreeMap<SmolStr, (crate::sir::SwModel, ElaboratedExpansion)>,
    pub open_lean_obligations: Vec<(SmolStr, String)>,
    pub undecided_claims: Vec<(Span, String)>,
    pub refuted_scaling: Vec<(SmolStr, String)>,
}

/// Result of elaborating a parsed CST into a typed [`HirModule`].
#[derive(Debug, Clone)]
pub struct ElaborateResult {
    /// A host check needs to be retried even if the source is unchanged.
    pub has_transient_host_result: bool,
    pub module: HirModule,
    pub artifacts: ElaborationArtifacts,
    pub diagnostics: Vec<Diagnostic>,
}

fn modular_module(
    declared: HirModule,
    orders: &BTreeMap<String, weyl_models::modular_order::ModularOrder>,
    has_model: impl Fn(&str) -> bool,
) -> HirModule {
    let morphisms: Vec<(SmolStr, TheoryMorphism)> = declared
        .statements()
        .filter_map(|(item, _)| match item {
            Item::Define(DefineDecl {
                heads,
                form: DefinitionForm::Expression(term),
                written: Some(written),
                ..
            }) if heads.len() == 1 && has_model(written.head.as_str()) => {
                let map = morphism::model_morphism(term, &written.body)?;
                Some((written.head.clone(), map.map))
            }
            _ => None,
        })
        .collect();
    let mut module = declared;
    module
        .modular_orders
        .extend(orders.iter().map(|(n, t)| (n.as_str().into(), t.clone())));
    module.morphisms.extend(morphisms);
    module
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelOutcome {
    Proved,
    Refuted(String),
    NotRun(String),
}

/// Outcome of an elaboration-time expansion request.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ExpandOutcome {
    Ready(ElaboratedExpansion),
    Failed(Diagnostic),
}

pub type ScalingVerifier = fn(&str, &str) -> KernelOutcome;
pub type CondensateVerifier =
    fn(&weyl_group::AbelianDouble, &weyl_group::AnyonSubgroup) -> KernelOutcome;

pub type CoreEquivProver = fn(
    &weyl_core::CoreTheory,
    &[(SmolStr, weyl_core::Obj)],
    &weyl_core::CoreTerm,
    &weyl_core::CoreTerm,
) -> bool;

/// What elaboration asks of the program that runs it.
#[derive(Clone, Copy)]
pub struct Host {
    pub verify_condensate: Option<CondensateVerifier>,
    /// Checks the proof cited by `scaling_limit … by theorem` against the convergence
    /// proposition for the named external model: `(model, theorem)`.
    pub verify_scaling: Option<ScalingVerifier>,
    /// Computes the effective Hamiltonian of an expansion, for the statements that read
    /// it as an operator.
    pub expand: fn(&crate::sir::SwModel) -> ExpandOutcome,
    /// Optional exact equational prover for verifying strict Core realizations preserve
    /// source relations in the target theory.
    pub prove_core_equiv: CoreEquivProver,
    /// Normalizers `normalize(…)` may name besides those of `weyl-core`.
    pub core_carriers: weyl_core::HostCarriers<'static>,
    /// The closed MPO symmetry loops of a fusion category, or why it cannot be built.
    pub mpo_loops: fn(&weyl_types::FusionCat) -> Result<Vec<weyl_core::MpoLoop>, String>,
}

impl Default for Host {
    fn default() -> Self {
        Self {
            verify_scaling: None,
            verify_condensate: None,
            expand: |model| {
                ExpandOutcome::Failed(Diagnostic::error(
                    DiagCode::E0412,
                    format!(
                        "this host computes no expansions, so `{}` cannot be read as an operator",
                        model.name()
                    ),
                ))
            },
            prove_core_equiv: |_, _, _, _| false,
            core_carriers: &[],
            mpo_loops: |_| Ok(Vec::new()),
        }
    }
}

/// Run the two-pass CST → HIR elaborator and static type checker.
pub fn elaborate(root: &SyntaxNode, file: FileId) -> ElaborateResult {
    elaborate_with_host(root, file, Host::default())
}

/// Elaborate with the services of `host`.
pub fn elaborate_with_host(root: &SyntaxNode, file: FileId, host: Host) -> ElaborateResult {
    elaborate_incremental(root, file, host, None)
}
pub(crate) fn elaborate_incremental(
    root: &SyntaxNode,
    file: FileId,
    host: Host,
    mut graph: Option<&mut incremental::ItemGraph>,
) -> ElaborateResult {
    let declared = declared_elaborator(root, file);
    if let Some(g) = graph.as_deref_mut() {
        g.prepare(&declared);
    }
    let (mut result, expansion) =
        elaborate_family(root, file, declared, host, graph.as_deref_mut());
    let before_core = result.diagnostics.len();
    crate::core_lower::elaborate_core_items(
        expansion
            .as_ref()
            .and_then(|e| e.macro_root.as_ref())
            .unwrap_or(root),
        file,
        &mut result.module,
        &mut result.diagnostics,
        &host,
    );
    if let Some(expansion) = &expansion {
        let spans = &mut result.module.spans;
        for span in spans.items.values_mut().chain(spans.exprs.values_mut()) {
            *span = expansion.remap(*span);
        }
        let core = result.diagnostics.split_off(before_core);
        result
            .diagnostics
            .extend(core.into_iter().map(|d| expansion.remap_diagnostic(d)));
        for (span, _) in &mut result.artifacts.undecided_claims {
            *span = expansion.remap(*span);
        }
    }
    if let Some(g) = graph {
        g.commit(&result.module, expansion.is_none(), |span| span);
    }
    result
}

/// The diagnostics of the declarations followed by those of the model elaborated from
/// them, each once.
fn merged(declared: &[Diagnostic], model: &[Diagnostic]) -> Vec<Diagnostic> {
    let mut all = declared.to_vec();
    for d in model {
        if !all.contains(d) {
            all.push(d.clone());
        }
    }
    all
}

/// Whether the declared items include perturbative or microscopic Hamiltonian
/// constructs that require the Hamiltonian elaborator alongside any active
/// exact-layer model families.
fn has_hamiltonian_items(module: &HirModule) -> bool {
    module.items.iter().any(|(_, item)| match item {
        Item::Expand(_) | Item::Estimate(_) | Item::Infer(_) | Item::Compare(_) => true,
        Item::Given(g) => matches!(
            g.identity,
            GivenIdentity::QubitField { .. }
                | GivenIdentity::FermionField { .. }
                | GivenIdentity::BosonField { .. }
                | GivenIdentity::MajoranaField { .. }
                | GivenIdentity::SpinField { .. }
                | GivenIdentity::ParafermionField { .. }
                | GivenIdentity::SpaceField { .. }
        ),
        _ => false,
    })
}

/// Whether `statements` form a genuine, self-consistent Hamiltonian subsystem
/// (having an actual Hamiltonian computation or typed operator, with every physical
/// field sitting on a declared lattice).
fn has_valid_hamiltonian_subsystem(statements: &[(Item, Span)], elaborated: &HirModule) -> bool {
    let has_computation = statements.iter().any(|(item, _)| match item {
        Item::Expand(_) | Item::Estimate(_) | Item::Infer(_) | Item::Compare(_) => true,
        Item::Define(d) => {
            !matches!(
                d.form,
                DefinitionForm::Cocycle { .. }
                    | DefinitionForm::Trivialization { .. }
                    | DefinitionForm::Projector { .. }
                    | DefinitionForm::Circuit { .. }
            ) && elaborated
                .types
                .named_types
                .get(&d.name)
                .is_some_and(|t| t.ty.as_op().is_some())
        }
        _ => false,
    });
    if !has_computation {
        return false;
    }
    let lattices: BTreeSet<&str> = statements
        .iter()
        .filter_map(|(item, _)| match item {
            Item::Given(g) if matches!(g.identity, GivenIdentity::Lattice(_)) => {
                Some(g.names.iter().map(SmolStr::as_str))
            }
            _ => None,
        })
        .flatten()
        .collect();
    statements.iter().all(|(item, _)| match item {
        Item::Given(g) => match &g.identity {
            GivenIdentity::QubitField { on_sites, .. }
            | GivenIdentity::FermionField { on_sites }
            | GivenIdentity::BosonField { on_sites, .. }
            | GivenIdentity::MajoranaField { on_sites }
            | GivenIdentity::SpinField { on_sites, .. }
            | GivenIdentity::ParafermionField { on_sites, .. }
            | GivenIdentity::SpaceField { on_sites, .. } => {
                lattices.contains(on_sites.lattice.as_str())
            }
            _ => true,
        },
        _ => true,
    })
}

/// Whether `item` was cleanly claimed and typed by the Hamiltonian elaborator and
/// should be partitioned out of the exact-model declarations in a valid mixed program.
fn is_hamiltonian_owned_item(item: &Item, elaborated: &HirModule) -> bool {
    match item {
        Item::Units(_)
        | Item::Expand(_)
        | Item::Estimate(_)
        | Item::Infer(_)
        | Item::Compare(_) => true,
        Item::Check(_) | Item::Solve(_) => false,
        Item::Require(req) => match &req.kind {
            crate::hir::RequireKind::Known { target, .. } => {
                elaborated.types.named_types.contains_key(target)
            }
            crate::hir::RequireKind::Uncertainty {
                target, component, ..
            } => {
                elaborated.types.named_types.contains_key(target)
                    || component
                        .as_ref()
                        .is_some_and(|(vector, _)| elaborated.types.named_types.contains_key(vector))
            }
        },
        Item::Given(g) => match &g.identity {
            GivenIdentity::QubitField { .. }
            | GivenIdentity::FermionField { .. }
            | GivenIdentity::BosonField { .. }
            | GivenIdentity::MajoranaField { .. }
            | GivenIdentity::SpinField { .. }
            | GivenIdentity::ParafermionField { .. }
            | GivenIdentity::SpaceField { .. }
            | GivenIdentity::Physical { .. }
            | GivenIdentity::PositiveInteger
            | GivenIdentity::Integer
            | GivenIdentity::RealNumber
            | GivenIdentity::SmallParameter(_)
            | GivenIdentity::Dataset { .. }
            | GivenIdentity::ModelOmission { .. }
            | GivenIdentity::BaseDimension { .. }
            | GivenIdentity::StrictIndex { .. }
            | GivenIdentity::Symmetry(_) => true,
            GivenIdentity::Lattice(spec) => {
                !spec.oriented
                    && spec.cell.as_deref() != Some(&weyl_sir::hir::LatticeCell::honeycomb())
            }
            _ => false,
        },
        Item::Define(d) => match &d.form {
            DefinitionForm::Cocycle { .. }
            | DefinitionForm::Trivialization { .. }
            | DefinitionForm::Projector { .. }
            | DefinitionForm::Circuit { .. } => false,
            _ => elaborated.types.named_types.contains_key(&d.name),
        },
        _ => false,
    }
}

/// Elaborate a program across all composable model families its declarations select,
/// with the expansion its high-level constructions went through.
fn elaborate_family(
    root: &SyntaxNode,
    file: FileId,
    mut declared: Elaborator,
    host: Host,
    mut graph: Option<&mut incremental::ItemGraph>,
) -> (ElaborateResult, Option<crate::expand_model::Expansion>) {
    let mut selected = {
        let input = declared.module.declarations();
        let mut batch = incremental::ModelSteps::default();
        let steps = match graph.as_deref_mut() {
            Some(g) => &mut g.models,
            None => &mut batch,
        };
        weyl_models::read(&input, steps)
    };
    let has_exact = selected.has_active();
    let run_hamiltonian = !has_exact || has_hamiltonian_items(&declared.module);
    let mixed_statements = (has_exact && run_hamiltonian).then(|| {
        declared
            .module
            .statements()
            .map(|(item, span)| (item.clone(), span))
            .collect::<Vec<_>>()
    });

    let (mut result, expansion) = if run_hamiltonian {
        if !has_exact && double::try_elaborate(root, file, &mut declared) {
            (declared.into_result(), None)
        } else {
            elaborate_hamiltonian(root, file, &declared.module, host, graph)
        }
    } else {
        (
            ElaborateResult {
                has_transient_host_result: false,
                module: declared.module,
                artifacts: declared.artifacts,
                diagnostics: declared.diagnostics,
            },
            None,
        )
    };

    // In a genuinely mixed program whose Hamiltonian subsystem is self-consistent
    // (declares an actual Hamiltonian computation/operator and binds every physical
    // field to a declared lattice with zero elaboration errors), partition out the
    // Hamiltonian-owned declarations so exact-model analyzers validate only their own
    // statements (while stray/invalid Hamiltonian fragments still fail in exact models).
    if let Some(statements) = mixed_statements
        && !result.diagnostics.iter().any(|d| d.is_error())
        && has_valid_hamiltonian_subsystem(&statements, &result.module)
    {
        let mut exact_items = crate::Arena::new();
        let mut exact_spans = FxHashMap::default();
        for (item, span) in statements {
            if !is_hamiltonian_owned_item(&item, &result.module) {
                let id = exact_items.alloc(item);
                exact_spans.insert(id, span);
            }
        }
        let filtered = weyl_sir::hir::Declarations {
            items: &exact_items,
            spans: &exact_spans,
        };
        let mut exact_steps = incremental::ModelSteps::default();
        selected = weyl_models::read(&filtered, &mut exact_steps);
    }

    if has_exact {
        if let Some(model) = selected.tensor {
            result.diagnostics = merged(&result.diagnostics, &model.diagnostics);
            result.module.bundle.tensor = Some(model.into());
        }
        if let Some(model) = selected.string_net {
            result.diagnostics = merged(&result.diagnostics, &model.diagnostics);
            result.module.bundle.string_net = Some(model.into());
        }
        if let Some(model) = selected.cohomology {
            result.diagnostics = merged(&result.diagnostics, &model.diagnostics);
            result.module = modular_module(result.module, &model.orders, |n| {
                model.gauged_models.contains_key(n)
            });
            result.module.bundle.cohomology = Some(model);
        }
    }
    if let Some(model) = selected.gauge {
        if model.active {
            result.diagnostics = merged(&result.diagnostics, &model.diagnostics);
            result.module = modular_module(result.module, &model.orders, |n| {
                model.model_types.contains_key(n)
            });
            for (name, ty) in &model.model_types {
                result
                    .module
                    .types
                    .named_types
                    .insert(name.as_str().into(), Typed::exact(Ty::model(ty.clone())));
            }
            result.module.constructs.extend(model.constructions.clone());
            result.module.bundle.gauge = Some(model.into());
        } else if !model.diagnostics.is_empty() {
            result.diagnostics = merged(&result.diagnostics, &model.diagnostics);
            result.module.bundle.gauge = Some(model.into());
        }
    }
    (result, expansion)
}

fn elaborate_hamiltonian(
    root: &SyntaxNode,
    file: FileId,
    declared: &HirModule,
    host: Host,
    graph: Option<&mut incremental::ItemGraph>,
) -> (ElaborateResult, Option<crate::expand_model::Expansion>) {
    if !crate::expand_model::needs_expansion(declared) {
        return (
            elaborate_core(root, file, host, Vec::new(), BTreeMap::new(), graph),
            None,
        );
    }
    // High-level constructions are derived forms: expand them to core terms,
    // type-check the expansion with the ordinary rules, and compare with the rules' types.
    // `integrate out` is pCUT where the unperturbed part meets its preconditions and SW
    // otherwise. The preconditions are typing judgements, so the expansion is typed with
    // pCUT first and checked again with SW for the definitions the checker refused.
    let mut without_pcut = BTreeSet::new();
    let (expansion, mut result) = loop {
        let mut expansion = crate::expand_model::expand(root, file, declared, &without_pcut);
        let mut elab = Elaborator::check_expansion(root, file, host, &mut expansion, &without_pcut);
        // Retry only when the ordinary checker refused a new pCUT definition.
        let refused = without_pcut.len();
        without_pcut.append(&mut elab.without_pcut);
        if without_pcut.len() == refused {
            break (expansion, elab.into_result());
        }
    };
    let mut diagnostics = expansion.diagnostics.clone();
    diagnostics.extend(
        std::mem::take(&mut result.diagnostics)
            .into_iter()
            .map(|d| expansion.remap_diagnostic(d)),
    );
    expansion.check_admissibility(&mut result.module, &mut diagnostics);
    result.diagnostics = diagnostics;
    (result, Some(expansion))
}

/// Elaborate a program that contains core terms only.
fn elaborate_core(
    root: &SyntaxNode,
    file: FileId,
    host: Host,
    expanded_models: Vec<SmolStr>,
    expanded_morphisms: BTreeMap<u32, TheoryMorphism>,
    graph: Option<&mut incremental::ItemGraph>,
) -> ElaborateResult {
    let mut elab = Elaborator::new(file, host, expanded_models, expanded_morphisms);
    elab.run(root, graph);
    elab.into_result()
}

impl Elaborator {
    fn into_result(mut self) -> ElaborateResult {
        let transient = !self.artifacts.open_lean_obligations.is_empty();
        for (name, (model, res)) in self.effective.into_inner() {
            match res {
                ExpandOutcome::Ready(entry) => {
                    self.artifacts.expansions.insert(name, (model, entry));
                }
                ExpandOutcome::Failed(mut diag) => {
                    if diag.labels.is_empty()
                        && let Some((id, _)) = self
                            .module
                            .items
                            .iter()
                            .find(|(_, item)| matches!(item, Item::Expand(e) if e.name == name))
                        && let Some(span) = self.module.spans.items.get(&id).copied()
                    {
                        diag = diag.with_primary_label(span, "expansion failed during elaboration");
                    }
                    if !self
                        .diagnostics
                        .iter()
                        .any(|d| d.code == diag.code && d.message == diag.message)
                    {
                        self.diagnostics.push(diag);
                    }
                }
            }
        }
        ElaborateResult {
            has_transient_host_result: transient,
            module: self.module,
            artifacts: self.artifacts,
            diagnostics: self.diagnostics,
        }
    }
    fn new(
        file: FileId,
        host: Host,
        expanded_models: Vec<SmolStr>,
        expanded_morphisms: BTreeMap<u32, TheoryMorphism>,
    ) -> Self {
        Self {
            brackets: FxHashMap::default(),
            native: native::Native::default(),
            integrations: BTreeSet::new(),
            without_pcut: BTreeSet::new(),
            host,
            effective: Default::default(),
            unavailable_operators: Default::default(),
            omissions: Vec::new(),
            projected_defs: FxHashMap::default(),
            dressed_defs: FxHashMap::default(),
            expansion_roots: Default::default(),
            expanded_models,
            file,
            expanded_morphisms,
            module: HirModule::default(),
            artifacts: ElaborationArtifacts::default(),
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
            sw_clusters: FxHashMap::default(),
            momentum_binders: std::cell::RefCell::default(),
            cartesian_ky: std::cell::Cell::default(),
            cartesian_ky_bands: rustc_hash::FxHashSet::default(),
            mode_fields: Vec::new(),
            sites_wrap: std::cell::RefCell::default(),
            pauli_nf: std::cell::RefCell::default(),
        }
    }

    /// Bind the real quantities an `infer` or `estimate` statement gives.
    fn declare_real_targets(
        &mut self,
        targets: impl IntoIterator<Item = SmolStr>,
        item: ItemId,
        span: Span,
    ) {
        for name in targets {
            self.module.symbols.insert(SymbolInfo {
                name,
                kind: Kind::Real,
                item,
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
    }

    /// The Pauli normal forms of the module as it stands; a new item starts them afresh.
    fn with_pauli_forms<T>(&self, read: impl FnOnce(&mut pauli::PauliNormalForms) -> T) -> T {
        let key = self.module.items.len();
        let mut slot = self.pauli_nf.borrow_mut();
        if slot.as_ref().is_none_or(|(n, _)| *n != key) {
            *slot = None;
        }
        let (_, forms) =
            slot.get_or_insert_with(|| (key, pauli::PauliNormalForms::new(self.sites_wrap())));
        read(forms)
    }

    pub(super) fn pauli_normalize(
        &self,
        id: ExprId,
    ) -> Option<std::rc::Rc<pauli::PauliPolynomial>> {
        self.with_pauli_forms(|forms| forms.normalize(&self.module, id))
    }

    pub(super) fn pauli_bracket_scalar(
        &self,
        lhs: ExprId,
        rhs: ExprId,
        anti: bool,
    ) -> Option<Option<CRational>> {
        self.with_pauli_forms(|forms| forms.bracket_scalar(&self.module, lhs, rhs, anti))
    }
}

/// The title and the declarations of a program, one item for every statement that has a
/// production: what every model family is built from.
pub fn declarations(root: &SyntaxNode, file: FileId) -> ElaborateResult {
    let elab = declared_elaborator(root, file);
    ElaborateResult {
        has_transient_host_result: false,
        module: elab.module,
        artifacts: elab.artifacts,
        diagnostics: elab.diagnostics,
    }
}

fn declared_elaborator(root: &SyntaxNode, file: FileId) -> Elaborator {
    let mut elab = Elaborator::new(file, Host::default(), Vec::new(), BTreeMap::new());
    elab.collect(root);
    elab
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

/// The lattice whose sites a domain names: `Λ` of `sites(Λ)`, `vertices(Λ)` and `Λ`.
fn site_lattice(domain: &str) -> String {
    let written = term::read(domain);
    match &written {
        Term::Apply {
            head,
            square: false,
            args,
        } if args.len() == 1 && (head.is_name("sites") || head.is_name("vertices")) => {
            args[0].spelled()
        }
        other => other.spelled(),
    }
}

/// The internal label written at the end of a mode subscript, peeled off the rightmost
/// name: `k+q↑` → (`k+q`, `↑`). Longest label first, so an index called `in` cannot
/// steal the end of `spin`.
fn peel_label(
    site: &Term,
    label_of: &impl Fn(&str) -> Option<ModeLabel>,
) -> Option<(Term, ModeLabel)> {
    match site {
        Term::Name(name) => name.char_indices().skip(1).find_map(|(at, _)| {
            let (coordinate, value) = name.split_at(at);
            Some((Term::Name(coordinate.into()), label_of(value)?))
        }),
        Term::Binary { operator, lhs, rhs } => {
            let (rhs, label) = peel_label(rhs, label_of)?;
            Some((
                Term::Binary {
                    operator: *operator,
                    lhs: lhs.clone(),
                    rhs: Box::new(rhs),
                },
                label,
            ))
        }
        Term::Product(factors) => {
            let (last, rest) = factors.split_last()?;
            let (last, label) = peel_label(last, label_of)?;
            let mut factors = rest.to_vec();
            factors.push(last);
            Some((Term::Product(factors), label))
        }
        Term::Paren(inner) if inner.len() == 1 => peel_label(&inner[0], label_of),
        _ => None,
    }
}

/// The bound site an affine site is displaced from: `r` of `r+a₁−2a₂`.
fn affine_origin(site: &Term) -> String {
    match site.unparenthesized() {
        Term::Binary {
            operator: term::Operator::Add | term::Operator::Subtract,
            lhs,
            ..
        } => affine_origin(lhs),
        other => other.spelled(),
    }
}

impl IndexedFermion {
    /// Split a mode subscript into momentum and internal parts: `q↑` → (`q`, `↑`),
    /// `k, σ` → (`k`, `σ`), and `qs` → (`q`, `s`) when `s` is a bound index.
    pub fn split(
        &self,
        entries: &[Term],
        bound: impl Fn(&str) -> bool,
    ) -> Option<(Term, ModeLabel)> {
        let Some(internal) = &self.internal else {
            return match entries {
                [one] => Some((one.clone(), ModeLabel::Single)),
                _ => None,
            };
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
        match entries {
            [coordinate, value] => Some((coordinate.clone(), label_of(&value.spelled())?)),
            [one] => peel_label(one, &label_of),
            _ => None,
        }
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

enum BracketValue {
    Zero,
    Exact {
        values: Vec<Option<CRational>>,
        approximate: bool,
    },
    Nonzero,
    Undecided(ClaimCause),
}

enum BracketJudgment {
    IllTyped,
    Typed {
        anti: bool,
        zero: ClaimDecision,
        value: BracketValue,
    },
}

impl BracketValue {
    fn equals(&self, n: i64) -> ClaimDecision {
        let refuted = Err(ClaimFailure::Refuted(DiagCode::E0341));
        match self {
            Self::Zero if n == 0 => Ok(()),
            Self::Zero => refuted,
            Self::Nonzero if n == 0 => refuted,
            Self::Nonzero => Err(ClaimFailure::Undecided(ClaimCause::NormalForm)),
            Self::Undecided(cause) => Err(ClaimFailure::Undecided(*cause)),
            Self::Exact {
                values,
                approximate,
            } => {
                let expected = Some(CRational::from_i64(n));
                if values.iter().all(|v| v == &expected) {
                    Ok(())
                } else if *approximate && values.contains(&expected) {
                    Err(ClaimFailure::Undecided(ClaimCause::SiteOrder))
                } else {
                    refuted
                }
            }
        }
    }
}

type CachedSw = (crate::sir::SwModel, ExpandOutcome);

struct Elaborator {
    brackets: FxHashMap<ExprId, BracketJudgment>,
    native: native::Native,
    /// The expansions written `integrate out S in M`: their method follows the preconditions.
    integrations: BTreeSet<SmolStr>,
    /// The integrations whose unperturbed part fails the preconditions of pCUT.
    without_pcut: BTreeSet<SmolStr>,
    host: Host,
    /// Target and unperturbed part of every expansion.
    expansion_roots: FxHashMap<SmolStr, (crate::hir::ExprId, crate::hir::ExprId)>,
    /// The effective Hamiltonians the host computed alongside their producing models, by
    /// the name of their expansion.
    effective: std::cell::RefCell<FxHashMap<SmolStr, CachedSw>>,
    /// The pCUT expansions that cannot be read as an operator, and why.
    unavailable_operators: FxHashMap<SmolStr, String>,
    /// The declared model omissions: their targets and the source of error each adds.
    omissions: Vec<(Vec<SmolStr>, EpiKind)>,
    /// Definitions written `define H_p ≔ project H to …`, resolved on the cluster.
    projected_defs: FxHashMap<SmolStr, (SmolStr, crate::hir::ProjectionConstraint)>,
    /// Definitions written `D_eff ≔ dress D in H_eff`: `name ↦ (observable, expansion)`.
    dressed_defs: FxHashMap<SmolStr, (SmolStr, SmolStr)>,
    expanded_morphisms: BTreeMap<u32, TheoryMorphism>,
    expanded_models: Vec<SmolStr>,
    file: FileId,
    module: HirModule,
    artifacts: ElaborationArtifacts,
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
    spin_rotations: Vec<(SmolStr, Vec<SmolStr>)>,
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
    /// The cluster each Schrieffer–Wolff model is written on, by the name of its expansion.
    sw_clusters: FxHashMap<SmolStr, fermi::Cluster>,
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
    pauli_nf: std::cell::RefCell<Option<(usize, pauli::PauliNormalForms)>>,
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

    fn bind_define(
        &mut self,
        stmt: &SyntaxNode,
        decl: DefineDecl,
        full_name: SmolStr,
        span: Span,
    ) -> ItemId {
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
        id
    }
    fn bind_expansion(&mut self, stmt: &SyntaxNode, name: SmolStr, span: Span) -> ItemId {
        let placeholder = self.module.exprs.alloc(Expr::Number(0));

        let id = self.alloc_item(
            Item::Expand(ExpandDecl {
                start_order: None,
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
        id
    }

    /// Pass 1: one item for every statement that has a production, with the symbols its
    /// header declares. Bodies that need name resolution are filled in by [`Self::run`].
    fn collect(&mut self, root: &SyntaxNode) {
        for stmt in &root.children() {
            if let Some(steps) = self.native.plan.before.remove(&stmt.offset()) {
                self.collect_native(stmt, steps);
            }
            if !self.native.plan.omit.contains(&stmt.offset()) {
                self.collect_statement(stmt);
            }
            if let Some(steps) = self.native.plan.after.remove(&stmt.offset()) {
                self.collect_native(stmt, steps);
            }
        }
        self.collect_misplaced_unknowns(root);
    }

    fn collect_statement(&mut self, stmt: &SyntaxNode) {
        if !matches!(stmt.kind(), SyntaxKind::DefineStmt | SyntaxKind::ClaimStmt)
            && statement::has_construction(stmt)
        {
            self.module.stray_constructions.push(stmt.span(self.file));
        }
        match stmt.kind() {
            SyntaxKind::ModelStmt => {
                self.module.model_title = weyl_syntax::ast::model_title(stmt);
                self.stmt_item_ids.push((stmt.clone(), None));
            }
            SyntaxKind::GivenStmt => {
                let span = stmt.span(self.file);
                for item in self.collect_given(stmt) {
                    let id = self.alloc_item(item, span);
                    self.register_given_symbols(id, span);
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
            }
            SyntaxKind::DefineStmt => {
                let Some(definition) = ast::statement::definition(stmt) else {
                    self.stmt_item_ids.push((stmt.clone(), None));
                    return;
                };
                let placeholder_expr = self.module.exprs.alloc(Expr::Number(0));
                let (decl, full_name) = self.collect_define_header(&definition, placeholder_expr);
                let span = stmt.span(self.file);
                self.bind_define(stmt, decl, full_name, span);
            }
            SyntaxKind::ExpandStmt => {
                let Some(name) = ast::statement::expansion(stmt).map(|e| e.name) else {
                    self.stmt_item_ids.push((stmt.clone(), None));
                    return;
                };
                self.bind_expansion(stmt, name, stmt.span(self.file));
            }
            SyntaxKind::EstimateStmt => {
                if let Some(inference) = ast::statement::inference(stmt) {
                    let decl = InferDecl {
                        backend: None,
                        offset: inference.offset,
                        targets: inference.targets,
                        source: inference.source,
                        order: inference.order.and_then(|n| n.parse().ok()),
                        column: inference.column,
                        dataset: inference.dataset,
                        at: Vec::new(),
                        estimated: Vec::new(),
                        sigmas: 2,
                    };
                    let targets = decl.qualified_targets();
                    let span = stmt.span(self.file);
                    let id = self.alloc_item(Item::Infer(decl), span);
                    self.declare_real_targets(targets, id, span);
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                    return;
                }
                let Some(estimation) = ast::statement::estimation(stmt) else {
                    self.stmt_item_ids.push((stmt.clone(), None));
                    return;
                };
                let decl = statement::estimate_decl(&estimation);
                let targets = decl.qualified_targets();
                let span = stmt.span(self.file);
                let id = self.alloc_item(Item::Estimate(decl), span);
                self.declare_real_targets(targets, id, span);
                self.stmt_item_ids.push((stmt.clone(), Some(id)));
            }
            SyntaxKind::ClaimStmt => {
                let id = self.alloc_item(
                    Item::Claim(statement::claim_decl(stmt, self.file)),
                    stmt.span(self.file),
                );
                self.stmt_item_ids.push((stmt.clone(), Some(id)));
            }
            SyntaxKind::CompareStmt => {
                let id = ast::statement::comparison(stmt).map(|comparison| {
                    self.alloc_item(
                        Item::Compare(CompareDecl {
                            target: comparison.target,
                            order: None,
                            reference: Reference::ExactSpectrum,
                        }),
                        stmt.span(self.file),
                    )
                });
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            SyntaxKind::UnitsStmt => {
                let id = self
                    .collect_units(stmt)
                    .map(|decl| self.alloc_item(Item::Units(decl), stmt.span(self.file)));
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            SyntaxKind::CheckStmt => {
                let id = ast::statement::claim_check(stmt).map(|bindings| {
                    self.alloc_item(
                        Item::Check(statement::check_decl(&bindings)),
                        stmt.span(self.file),
                    )
                });
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            SyntaxKind::RequireStmt => {
                let id = match ast::statement::gate(stmt)
                    .as_ref()
                    .map(statement::require_decl)
                {
                    Some(Ok(decl)) => {
                        Some(self.alloc_item(Item::Require(decl), stmt.span(self.file)))
                    }
                    Some(Err(why)) => {
                        self.diagnostics.push(
                            Diagnostic::error(DiagCode::E0412, why)
                                .with_primary_label(stmt.span(self.file), "malformed gate"),
                        );
                        None
                    }
                    None => None,
                };
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            SyntaxKind::SolveStmt => {
                let id = ast::statement::equation_system(stmt).map(|system| {
                    self.alloc_item(
                        Item::Solve(statement::solve_decl(&system)),
                        stmt.span(self.file),
                    )
                });
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            SyntaxKind::TheoremStmt => {
                let id = match ast::statement::theorem(stmt)
                    .as_ref()
                    .map(statement::theorem_decl)
                {
                    Some(Ok(decl)) => {
                        Some(self.alloc_item(Item::Theorem(decl), stmt.span(self.file)))
                    }
                    Some(Err(why)) => {
                        self.diagnostics.push(
                            Diagnostic::error(DiagCode::E0002, format!("in a theorem: {why}"))
                                .with_primary_label(stmt.span(self.file), "here"),
                        );
                        None
                    }
                    None => None,
                };
                self.stmt_item_ids.push((stmt.clone(), id));
            }
            _ => {
                self.stmt_item_ids.push((stmt.clone(), None));
            }
        }
    }

    /// An unknown of a ribbon algebra may be named in the equations of a `solve` only.
    fn collect_misplaced_unknowns(&mut self, root: &SyntaxNode) {
        let unknowns: Vec<SmolStr> = self
            .module
            .givens()
            .filter(|(decl, _)| matches!(decl.identity, GivenIdentity::RibbonCoefficients { .. }))
            .flat_map(|(decl, _)| decl.names.clone())
            .collect();
        if unknowns.is_empty() {
            return;
        }
        for stmt in &root.children() {
            if matches!(
                stmt.kind(),
                SyntaxKind::GivenStmt
                    | SyntaxKind::ModelStmt
                    | SyntaxKind::CheckStmt
                    | SyntaxKind::TheoremStmt
                    | SyntaxKind::SolveStmt
            ) {
                continue;
            }
            let tokens = stmt.descendants_tokens();
            for name in &unknowns {
                if tokens
                    .iter()
                    .any(|token| token.kind() == TokenKind::Ident && token.text() == name.as_str())
                {
                    self.module
                        .misplaced_unknowns
                        .push((name.clone(), stmt.span(self.file)));
                }
            }
        }
    }

    fn run(&mut self, root: &SyntaxNode, mut graph: Option<&mut incremental::ItemGraph>) {
        self.collect(root);
        self.collect_omissions();

        // =====================================================================
        // Pass 2: Structural Disambiguation, Type Synthesis & Global Rules
        // =====================================================================
        let pairs = self.stmt_item_ids.clone();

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
            if self.check_native_item(item_id) {
                continue;
            }
            if self.native.definitions.contains_key(&item_id) {
                self.elaborate_define(&stmt, item_id);
                continue;
            }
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

    /// The model assumptions declared as omitted. They enter the error tag of what they
    /// name when its type is recorded, and from there reach every result derived from it.
    fn collect_omissions(&mut self) {
        let module = &self.module;
        let file = self.file;
        let span = |id: &ItemId| {
            let spans = &module.spans.items;
            spans.get(id).copied().unwrap_or(Span::new(file, 0, 0))
        };
        let mut unknown = Vec::new();
        let mut omissions = Vec::new();
        for (id, targets, omission) in module.omissions() {
            for t in targets {
                if !module.symbols.entries.contains_key(t) && !self.named_result(t) {
                    unknown.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "omitted model assumption `{}` targets unknown symbol `{t}`",
                                omission.name
                            ),
                        )
                        .with_primary_label(span(&id), "unknown omission target"),
                    );
                }
            }
            let source = EpiSource::ModelOmission(omission);
            let epi = EpiKind::from_source(source, EpiMethod::ConservativeBound);
            omissions.push((targets.to_vec(), epi));
        }
        self.omissions = omissions;
        self.diagnostics.extend(unknown);
        // The parameters already have their types.
        let recorded: Vec<(ItemId, SmolStr)> = self
            .module
            .items
            .iter()
            .filter_map(|(id, item)| match item {
                Item::Given(g) => Some(g.names.iter().map(move |n| (id, n.clone()))),
                _ => None,
            })
            .flatten()
            .collect();
        for (id, name) in recorded {
            if let Some(typed) = self.module.types.named_types.get(&name).cloned() {
                self.record_type(id, name, typed);
            } else if self.omissions.iter().any(|(on, _)| on.contains(&name)) {
                // A field, lattice or dataset has no error tag for the omission to enter.
                let span = self.module.spans.items.get(&id).copied();
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("an omitted interaction cannot bear on `{name}`, which carries no error tag; name the operators or results it affects"),
                    )
                    .with_primary_label(
                        span.unwrap_or(Span::new(self.file, 0, 0)),
                        "declared here",
                    ),
                );
            }
        }
    }

    /// Whether an expansion or an estimate defines `name`.
    fn named_result(&self, name: &SmolStr) -> bool {
        self.module.items.iter().any(|(_, item)| match item {
            Item::Expand(e) => e.name == *name,
            Item::Estimate(e) => e.targets.contains(name),
            Item::Infer(e) => e.targets.contains(name),
            _ => false,
        })
    }

    /// Record the type of what `item` calls `name`, with the assumptions omitted from it.
    /// An omission without targets concerns the model, so it enters at the results read
    /// from the model: the expansions and the estimates.
    fn record_type(&mut self, item: ItemId, name: impl Into<SmolStr>, mut typed: Typed) {
        let name = name.into();
        let (result, estimated) = match &self.module.items[item] {
            Item::Expand(_) => (true, None),
            Item::Estimate(e) => {
                let at = e.qualified_targets().iter().position(|t| *t == name);
                (true, at.map(|at| &e.targets[at]))
            }
            Item::Infer(e) => {
                let at = e.qualified_targets().iter().position(|t| *t == name);
                (true, at.map(|at| &e.targets[at]))
            }
            _ => (false, None),
        };
        for (targets, epi) in &self.omissions {
            let named = targets.contains(&name) || estimated.is_some_and(|t| targets.contains(t));
            if named || (result && targets.is_empty()) {
                typed.err.epi = typed.err.epi.join(epi);
            }
        }
        self.module.types.set_item(item, name, typed);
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

    fn register_given_symbols(&mut self, id: ItemId, span: Span) {
        let Item::Given(decl) = self.module.items[id].clone() else {
            return;
        };
        // `given E : energy ± σ from neural potential M`: a quantity known only with an
        // epistemic uncertainty from an outside source (`T-Gate` may gate on it).
        let declared_epi = match &decl.identity {
            GivenIdentity::Physical {
                uncertainty: Some(uncertainty),
                ..
            } => Some(match &uncertainty.source {
                Some(crate::hir::UncertaintySource::NeuralPotential(model)) => {
                    EpiKind::from_source(
                        EpiSource::NeuralPotential {
                            model: model.to_string(),
                        },
                        EpiMethod::JointEnsemble,
                    )
                }
                Some(crate::hir::UncertaintySource::External(source)) => EpiKind::from_source(
                    EpiSource::External(source.to_string()),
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
            }),
            _ => None,
        };
        for name in &decl.names {
            // A field whose ℤ_N clashes with an earlier one keeps its generator type
            // but gets no normal form: its products with the others are undefined.
            let mut clash = false;
            let species = fermi::Species::field(&decl.identity).map(|(s, _)| s);
            if let Some(fermi::Species::Parafermion(n)) = species {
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
            }
            let is_gen =
                species.is_some() || matches!(decl.identity, GivenIdentity::QubitField { .. });
            if let Some(species) = species.filter(|_| !clash) {
                self.mode_fields.push((name.clone(), species));
            }
            let is_small = matches!(decl.identity, GivenIdentity::SmallParameter(_));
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
                    self.record_type(
                        id,
                        name.clone(),
                        Typed::exact(Ty::Theory(weyl_types::TheoryTy::Lattice)),
                    );
                }
                GivenIdentity::Carrier(ty) => {
                    self.record_type(id, name.clone(), Typed::exact(ty.clone()));
                }
                GivenIdentity::PositiveInteger => {
                    self.record_type(id, name.clone(), Typed::exact(Ty::Scalar(ScalarTy::Nat)));
                }
                GivenIdentity::Integer => {
                    self.record_type(id, name.clone(), Typed::exact(Ty::Scalar(ScalarTy::Int)));
                }
                GivenIdentity::RealNumber
                | GivenIdentity::SmallParameter(_)
                | GivenIdentity::Physical { .. } => {
                    let typed = match &declared_epi {
                        Some(epi) => {
                            Typed::new(Ty::Scalar(ScalarTy::Real), Err::epistemic(epi.clone()))
                        }
                        None => Typed::exact(Ty::Scalar(ScalarTy::Real)),
                    };
                    self.record_type(id, name.clone(), typed);
                }
                _ => {}
            }
        }
    }

    fn collect_define_header(
        &self,
        definition: &ast::statement::Definition,
        body: ExprId,
    ) -> (DefineDecl, SmolStr) {
        let head = definition.heads.first();
        let (named, fn_params) = match head.map(|head| &head.term) {
            Some(Term::Apply {
                head: applied,
                square: false,
                args,
            }) => (
                applied.as_ref(),
                Some(
                    args.iter()
                        .filter_map(|arg| arg.name().map(SmolStr::new))
                        .collect::<Vec<_>>(),
                ),
            ),
            Some(term) => (term, None),
            None => (&Term::Unreadable, None),
        };
        let full_name = head.map(defined_name).unwrap_or_default();
        let subscript = match named {
            Term::Scripted { base, scripts } => {
                base.name()
                    .zip(scripts.iter().rev().find_map(|script| match script {
                        Script::Sub(entries) => match entries.as_slice() {
                            [Term::Name(index)] => Some(index.clone()),
                            _ => None,
                        },
                        _ => None,
                    }))
            }
            _ => None,
        };
        let family = definition.family.as_ref().map(family_index);
        let domain = family.as_ref().map(|family| self.family_domain(family));
        // Without a `for` clause a subscript is part of the name (`H_eff`, `E_bulk`).
        let (name, index_param) = match (subscript, &domain) {
            (Some((base, index)), Some(_)) => (SmolStr::new(base), Some(index)),
            _ => (full_name.clone(), None),
        };
        (
            DefineDecl {
                name,
                index_param,
                domain,
                is_function: fn_params.is_some(),
                fn_params: fn_params.unwrap_or_default(),
                body,
                heads: definition.heads.iter().map(|h| h.term.clone()).collect(),
                form: definition_form(&definition.body),
                family,
                written: match (head.and_then(|head| head.node.as_ref()), &definition.body) {
                    (Some(_), ast::statement::DefinitionBody::Expression(body)) => {
                        body.node.as_ref().map(|node| WrittenDefinition {
                            head: head.map(written_text).unwrap_or_default(),
                            body: statement::operand(node, self.file),
                        })
                    }
                    _ => None,
                },
            },
            full_name,
        )
    }

    // =========================================================================
    // Pass 2: Expression Elaboration & Type Synthesis
    // =========================================================================

    fn elaborate_define(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let native = self.native.definitions.get(&item_id).cloned();
        let definition = native
            .is_none()
            .then(|| ast::statement::definition(stmt))
            .flatten();
        let span = self.module.spans.items[&item_id];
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
        let body_id = if let Some(body) = native.as_ref() {
            self.elaborate_native(body, span)
        } else if let Some(ast::statement::DefinitionBody::Expression(written)) =
            definition.as_ref().map(|d| &d.body)
            && let Some(node) = &written.node
        {
            if node.kind() == SyntaxKind::BridgeExpr {
                self.elaborate_construction(node, &decl_clone.name)
            } else {
                self.elaborate_expr(node)
            }
        } else {
            let id = self.alloc_expr(Expr::Written(decl_clone.form.written()), span);
            // Dispersion, weight, or structure factor derived from a named Hamiltonian expansion.
            let source = match &decl_clone.form {
                DefinitionForm::Dispersion { of }
                | DefinitionForm::Weight { of, .. }
                | DefinitionForm::StructureFactor { of, .. } => Some(of.clone()),
                _ => None,
            };
            let weighs: Option<Vec<SmolStr>> = match &decl_clone.form {
                DefinitionForm::Weight {
                    observable,
                    partner,
                    ..
                } => Some(
                    std::iter::once(observable.clone())
                        .chain(partner.iter().cloned())
                        .collect(),
                ),
                DefinitionForm::StructureFactor { observables, .. } => Some(observables.clone()),
                _ => None,
            };
            if let DefinitionForm::Project {
                operator,
                constraint,
            } = &decl_clone.form
            {
                self.check_projection(&decl_clone.name, operator, constraint, id, span);
            } else if let DefinitionForm::Dress { observable, of } = &decl_clone.form {
                self.check_dress(&decl_clone.name, observable, of, id, span);
            } else if let Some(source) = &source
                && weighs.is_none()
                && let Some(bands) = self.module.band_structures.get(source.as_str())
            {
                // The bands of a quadratic momentum-space operator, one per internal label.
                let written = term::read(&decl_clone.name);
                let (base, index) = match written.subscripted() {
                    Some((base, [index])) if bands.labels.len() > 1 => {
                        (SmolStr::new(base), Some(SmolStr::new(index.spelled())))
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
                self.band_functions.insert(base, (source.clone(), index));
                self.module
                    .types
                    .set_expr(id, Typed::new(Ty::Scalar(ScalarTy::Real), err));
            } else if let Some(source) = &source {
                if self.geom.open_chain() && self.module.items.iter().any(|(_, item)| matches!(item, Item::Expand(e) if e.name == *source && e.method == crate::hir::ExpansionMethod::Pcut)) {
                    self.diagnostics.push(Diagnostic::error(DiagCode::E0412, "momentum dispersion requires translation symmetry").with_primary_label(span, "an open chain has endpoints").with_help("use a periodic chain for a momentum dispersion"));
                }
                let input = self.module.types.named_types.get(source);
                if input.is_some_and(|t| t.ty.outside_operators()) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "a one-particle {} requires a Hamiltonian expansion, got `{source}`",
                                if weighs.is_some() { "weight" } else { "dispersion" }
                            ),
                        )
                        .with_primary_label(
                            span,
                            "operand belongs to a different formalism",
                        ),
                    );
                }
                let mut err = input.map_or_else(Err::exact, |t| t.err.clone());
                // A weight is as uncertain as the observables it weighs.
                for observable in weighs.iter().flatten() {
                    if let Some(typed) = self.module.types.named_types.get(observable) {
                        err.epi = err.epi.join(&typed.err.epi);
                    }
                }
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
                if let Some(probes) = &weighs {
                    for probe in probes {
                        self.add_sw_probe(source, probe, span);
                    }
                }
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
                .with_primary_label(span, format!("unbound repeated index `{var}`"))
                .with_help(format!("write `Σ_{var} …` or add `for {var} ∈ …`")),
            );
        }
        self.register_family(&decl_clone, body_id);

        if let Item::Define(d) = &mut self.module.items[item_id] {
            d.body = body_id;
        }
        self.define_exprs.insert(decl_clone.name.clone(), body_id);
        self.pauli_nf.borrow_mut().take();

        self.module.morphisms.remove(&decl_clone.name);
        if let Some(mut typed) = self.module.types.get_expr(body_id).cloned() {
            if native.is_none() {
                self.record_definition_morphism(&decl_clone.name, body_id, span.start, &mut typed);
            }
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
                && !self.brackets.contains_key(&body_id)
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
            self.record_type(item_id, decl_clone.name.clone(), typed);
        }
    }
}
