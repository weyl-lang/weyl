//! Two-pass type-guided `CST → HIR` elaborator and physical type checker.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_syntax::{
    DiagCode, Diagnostic, FileId, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind,
    decode_subscript, decode_superscript,
};
use weyl_types::{
    AbelianTopoTheory, AlgId, AnyonCharge, CellOffset, EpiKind, EpiMethod, EpiSource, Err, Kind,
    OpTy, OpTyId, PcutTermInfo, RegionClassId, ScalarClass, ScalarTy, StabilizerCatalog,
    SymmetrySpec, Trunc, Ty, Typed, UnitContext, Valuation, ValueInfo, VarSet,
    check_hermitian_local, check_pcut, synth_add_in_units, synth_comm_in, synth_gen, synth_mul,
    synth_mul_in, synth_scale,
};

use crate::hir::{
    BoundaryTermination, CheckDecl, ClaimDecl, ClaimKind, CompIdx, CompareDecl, DefineDecl,
    DomainExpr, EstimateDecl, ExpandDecl, Expr, ExprId, GivenDecl, GivenIdentity, HirModule, Item,
    ItemId, RequireDecl, RequireKind, ScalarExpr, SiteExpr, SolveDecl, SymbolInfo, TheoremDecl,
    UnitsDecl,
};

mod action;
mod fermi;
mod global;
mod pauli;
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

/// Run the two-pass CST → HIR elaborator and static type checker.
pub fn elaborate(root: &SyntaxNode, file: FileId) -> ElaborateResult {
    if !crate::expand_model::has_combinators(root) {
        return elaborate_core(root, file);
    }
    // High-level constructions are derived forms: expand them to core terms,
    // type-check the expansion with the ordinary rules, and compare with the rules' types.
    let expansion = crate::expand_model::expand(root, file);
    let parsed = weyl_syntax::parse(&expansion.source, file);
    let mut result = elaborate_core(&parsed.syntax(), file);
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
fn elaborate_core(root: &SyntaxNode, file: FileId) -> ElaborateResult {
    let mut elab = Elaborator {
        file,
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
        symmetry_actions: Vec::new(),
        spin_rotations: Vec::new(),
        spin_groups: Vec::new(),
        symmetric_states: Vec::new(),
        tensor_quantities: Vec::new(),
        bound_indices: Vec::new(),
        free_indices: FxHashMap::default(),
        track_free_indices: false,
        catalog: StabilizerCatalog::default(),
        region_ctx: Vec::new(),
        hamiltonian: None,
        deferred_condenses: Vec::new(),
        deferred_ham: Vec::new(),
        deferred_conserves: Vec::new(),
        deferred_equations: Vec::new(),
        fermion_fields: Vec::new(),
        boson_fields: Vec::new(),
        majorana_fields: Vec::new(),
    };
    elab.run(root);
    ElaborateResult {
        module: elab.module,
        diagnostics: elab.diagnostics,
    }
}

struct Elaborator {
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
    /// Declared symmetry groups, and those a `claim … : invariant under …` has verified.
    symmetries: Vec<SymmetrySpec>,
    verified_symmetries: Vec<SymmetrySpec>,
    /// Symmetry groups whose `with` clause gives each generator's action on the modes.
    symmetry_actions: Vec<action::RawAction>,
    /// `given 𝒮 : spin rotations of (c↑, c↓)`: the group and its `(up, down)` fields.
    spin_rotations: Vec<(SmolStr, SmolStr, SmolStr)>,
    /// Declared spin groups, with spin and space fibers resolved.
    spin_groups: Vec<weyl_types::SpinGroup>,
    /// `(state, group)` for every `given ρ : equilibrium state invariant under 𝒢`.
    symmetric_states: Vec<(SmolStr, SmolStr)>,
    /// Declared expectation values and response tensors.
    tensor_quantities: Vec<symmetry::TensorQuantity>,
    /// Index variables bound by `for`, `Σ` or `∏` in the definition being elaborated.
    bound_indices: Vec<SmolStr>,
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
    /// Names of the declared fermion fields.
    fermion_fields: Vec<SmolStr>,
    /// Names of the declared boson fields.
    boson_fields: Vec<SmolStr>,
    /// Names of the declared Majorana fields.
    majorana_fields: Vec<SmolStr>,
}

impl Elaborator {
    fn run(&mut self, root: &SyntaxNode) {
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
                            method: SmolStr::new("pCUT"),
                            target: placeholder,
                            around: placeholder,
                            primary_trunc: Trunc::exact(),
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
                    let targets = extract_estimate_targets(stmt);
                    let span = stmt.span(self.file);
                    let id = self.alloc_item(
                        Item::Estimate(EstimateDecl {
                            targets: targets.clone(),
                            source: SmolStr::new(""),
                            method: String::new(),
                            var: SmolStr::new("x"),
                        }),
                        span,
                    );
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
                            target: SmolStr::new(""),
                            reference: String::new(),
                            raw: stmt.trimmed_text(),
                        }),
                        stmt.span(self.file),
                    );
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
                SyntaxKind::UnitsStmt => {
                    self.collect_units(&stmt.trimmed_text());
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

        // Stage 2 (structure expansion): strip geometry, then the stabilizer families and the
        // anyon labelling. Families are elaborated once up front so that every generator met
        // in the main pass can be given its syndrome against the complete catalog.
        self.init_geometry();
        self.init_topological_order();
        self.collect_physical_givens();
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
        self.rebuild_catalog();

        for (stmt, item_id_opt) in pairs {
            let Some(item_id) = item_id_opt else { continue };
            match stmt.kind() {
                SyntaxKind::DefineStmt => self.elaborate_define(&stmt, item_id),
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

    fn alloc_item(&mut self, item: Item, span: Span) -> ItemId {
        let id = self.module.items.alloc(item);
        self.module.spans.items.insert(id, span);
        id
    }

    fn alloc_expr(&mut self, expr: Expr, span: Span) -> ExprId {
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
                    type_desc = child.trimmed_text();
                }
                SyntaxKind::WithClause => {
                    with_desc = child.trimmed_text();
                }
                _ => {}
            }
        }

        let lower = type_desc.to_lowercase();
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
        let (kind, identity) = if is_symmetry_given {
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
                    description: type_desc,
                },
            )
        } else if lower.contains("boundary") || lower.contains("smooth termination") {
            let term = if lower.contains("smooth") {
                BoundaryTermination::Smooth
            } else {
                BoundaryTermination::Rough
            };
            let dangling = if lower.contains("dangling") {
                Some(SmolStr::new("d"))
            } else {
                None
            };
            (
                Kind::SiteSet,
                GivenIdentity::Boundary {
                    host: SmolStr::new("Λ"),
                    termination: term,
                    dangling_edge_prefix: dangling,
                    description: type_desc,
                },
            )
        } else if lower.contains("majorana") || lower.starts_with("boson") {
            let on_sites = SmolStr::new(
                type_desc
                    .split_once(" on ")
                    .map_or("vertices(Λ)", |(_, s)| s.trim()),
            );
            let identity = if lower.starts_with("boson") {
                GivenIdentity::BosonField { on_sites }
            } else {
                GivenIdentity::MajoranaField { on_sites }
            };
            (Kind::Algebra, identity)
        } else if lower.contains("fermion") {
            let on_sites = type_desc
                .split_once(" on ")
                .map(|(_, s)| s.trim().to_string())
                .unwrap_or_else(|| "vertices(Λ)".to_string());
            (
                Kind::Algebra,
                GivenIdentity::FermionField {
                    on_sites: SmolStr::new(on_sites),
                },
            )
        } else if lower.contains("qubit") || lower.contains("spin-½") || lower.contains("spin-1/2")
        {
            (
                Kind::Algebra,
                GivenIdentity::QubitField {
                    on_sites: SmolStr::new("edges(Λ)"),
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
                            "write each generator as `[spin ‖ space]`, e.g. `[C₂⊥ ‖ C₄z]` or `[𝒯_s C₂⊥ ‖ 𝒯_r]`",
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
        } else if let Some(strict) =
            strict::parse_physical_identity(&type_desc, &self.index_registry)
        {
            (
                Kind::Real,
                GivenIdentity::Physical {
                    strict,
                    description: type_desc,
                },
            )
        } else {
            (Kind::Real, GivenIdentity::Other(type_desc))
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
            let is_gen = matches!(
                decl.identity,
                GivenIdentity::QubitField { .. }
                    | GivenIdentity::FermionField { .. }
                    | GivenIdentity::BosonField { .. }
                    | GivenIdentity::MajoranaField { .. }
            );
            match decl.identity {
                GivenIdentity::BosonField { .. } => self.boson_fields.push(name.clone()),
                GivenIdentity::MajoranaField { .. } => self.majorana_fields.push(name.clone()),
                _ => {}
            }
            if matches!(decl.identity, GivenIdentity::FermionField { .. }) {
                self.fermion_fields.push(name.clone());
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
        for elem in sig.iter().skip(1) {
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
                domain = Some(parse_for_clause_domain(&child));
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
                self.elaborate_expr(n)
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
            // If it references an expanded series/operator (`of H_eff`), propagate its error grade
            if full_rhs.contains("dispersion") {
                let err = self
                    .module
                    .types
                    .named_types
                    .get("H_eff")
                    .map(|t| t.err.clone())
                    .unwrap_or_else(Err::exact);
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

        if let Some(mut typed) = self.module.types.get_expr(body_id).cloned() {
            // Fermion expressions: Hermiticity and parity come from the normal form
            // (overlapping-support clause of T-Mul), not from the bicharacter.
            if typed.ty.is_op()
                && let Some(nf) = self.fermion_nf(body_id, &mut fermi::ModeTable::default(), 0)
                && nf.fermionic
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::herm_of(&nf.poly),
                    nf.poly.grade(),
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
            self.module
                .types
                .set_item(item_id, decl_clone.name.clone(), typed);
        }
    }

    fn elaborate_expr(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        match node.kind() {
            SyntaxKind::NumberLit => {
                let n = node.trimmed_text().parse::<i64>().unwrap_or(0);
                let id = self.alloc_expr(Expr::Number(n), span);
                self.module
                    .types
                    .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                id
            }
            SyntaxKind::NameRef => {
                let name = SmolStr::new(node.trimmed_text());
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
                        if let Some(lt) = lhs_ty {
                            if matches!(rhs_ty.as_ref().map(|t| &t.ty), Some(Ty::Zero)) {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        DiagCode::E0530,
                                        "division by a symmetry-forbidden Zero quantity",
                                    )
                                    .with_primary_label(span, "divisor has type Zero"),
                                );
                            }
                            self.module.types.set_expr(id, lt);
                        }
                        id
                    }
                    TokenKind::Star | TokenKind::Cdot => {
                        let id = self.alloc_expr(Expr::Mul(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let res = self.combine_mul(&lt, &rt, span);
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
    fn elaborate_postfix_atom(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let full_name = compact_atom_name(node).replace('†', "");

        // Extract base name, superscripts, subscripts, dagger
        let mut base = String::new();
        let mut sups: Vec<String> = Vec::new();
        let mut subs: Vec<String> = Vec::new();
        let mut has_dagger = false;

        for elem in node.significant_children() {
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
                        .trim_start_matches('{')
                        .trim_end_matches('}');
                    sups.push(decode_superscript(cleaned));
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SubscriptArg => {
                    let raw = n.trimmed_text();
                    let cleaned = raw
                        .trim_start_matches('_')
                        .trim_start_matches('{')
                        .trim_end_matches('}');
                    subs.push(decode_subscript(cleaned));
                }
                SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => {
                    has_dagger = true;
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
            let id = self.elaborate_name_ref(SmolStr::new(&base), indices, span);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        // 2. Check if the exact full name is a known symbol (e.g. `H₀`, `H_eff`, `κ₁`, `E_bulk`, `e₀`)
        if self.module.symbols.get(&full_name).is_some() {
            let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        // 3a. Fermion mode `c_i` / `c†_i`: parity-odd generator on one site.
        let is_boson = self.boson_fields.iter().any(|f| f == base.as_str());
        let is_majorana = self.majorana_fields.iter().any(|f| f == base.as_str());
        if is_boson || is_majorana || self.fermion_fields.iter().any(|f| f == base.as_str()) {
            let site_str = subs.first().cloned().unwrap_or_else(|| "i".to_string());
            let site_expr = parse_site_expr(&site_str);
            self.note_index_use(&site_expr);
            let (offset, label) = site_expr_to_cell_site(&site_expr);
            let id = self.alloc_expr(
                Expr::Gen {
                    generator: SmolStr::new(&base),
                    comp: CompIdx::Named(SmolStr::new("c")),
                    site: site_expr,
                },
                span,
            );
            let typed = weyl_types::synth_fermion_gen(
                &mut self.module.interner,
                AlgId(0),
                offset,
                label,
                crate::lattice::BULK,
            );
            // A boson mode is parity-even; a Majorana mode is Hermitian and odd.
            let typed = if is_boson {
                weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::Herm::Gen,
                    Some(weyl_canonical::Grade::Even),
                )
            } else if is_majorana {
                weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::Herm::Herm,
                    Some(weyl_canonical::Grade::Odd),
                )
            } else {
                typed
            };
            self.module.types.set_expr(id, typed);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        // 3. Generator with component superscript + site subscript (`σˣ_l`, `σᶻ_{d_i}`, `σᶻ_{d_{i+1}}`)
        if base_sym.as_ref().is_some_and(|s| s.is_generator) {
            let axis = match sups.first().map(String::as_str) {
                Some("x" | "X") => PauliAxis::X,
                Some("y" | "Y") => PauliAxis::Y,
                Some("z" | "Z") => PauliAxis::Z,
                _ => PauliAxis::Z,
            };
            let site_str = subs.first().cloned().unwrap_or_else(|| "l".to_string());
            let site_expr = parse_site_expr(&site_str);
            self.note_index_use(&site_expr);
            let (offset, label) = site_expr_to_cell_site(&site_expr);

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
            let charge = self.gen_charge(axis, offset, &label, region, span);
            let typed = synth_gen(
                &mut self.module.interner,
                AlgId(0),
                axis,
                offset,
                label,
                region,
                charge,
            );
            let typed = match self.module.types.named_strict.get(base.as_str()).cloned() {
                Some(strict) => self.with_strict(&typed, |_| strict),
                None => typed,
            };
            self.module.types.set_expr(id, typed);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        // 4. Power of a scalar / small parameter (`x¹⁵`, `x²`)
        if let Some(sup_str) = sups.first()
            && let Ok(exp) = sup_str.parse::<i32>()
        {
            let base_id = self.elaborate_name_ref(SmolStr::new(&base), SmallVec::new(), span);
            let id = self.alloc_expr(Expr::Pow { base: base_id, exp }, span);
            if let Some(bt) = self.module.types.get_expr(base_id).cloned() {
                self.module.types.set_expr(id, bt);
            }
            return id;
        }

        // Fallback: treat full compact name as reference
        let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
        if has_dagger {
            self.wrap_adjoint(id, span)
        } else {
            id
        }
    }

    fn wrap_adjoint(&mut self, inner: ExprId, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Adjoint(inner), span);
        if let Some(t) = self.module.types.get_expr(inner).cloned() {
            self.module.types.set_expr(id, t);
        }
        id
    }

    fn elaborate_name_ref(
        &mut self,
        name: SmolStr,
        indices: SmallVec<[SiteExpr; 2]>,
        span: Span,
    ) -> ExprId {
        // Special imaginary unit `i` when not bound as a lattice/index symbol in operator scaling
        if name == "i" && self.module.symbols.get("i").is_none() {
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
            let id = self.alloc_expr(Expr::ScalarRef(name), span);
            self.module
                .types
                .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
            id
        }
    }

    /// Pass 2 disambiguation of `JuxtaposeExpr` into `Call`, `Scale`, or `Mul`.
    fn elaborate_juxtapose(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let factors: Vec<SyntaxNode> = node.children();
        if factors.is_empty() {
            return self.alloc_expr(Expr::Number(0), span);
        }

        // Check for function application: `ω(0)`, `ε(k)` where first factor is a declared function
        if factors.len() == 2 && factors[1].kind() == SyntaxKind::ParenExpr {
            let fname = compact_atom_name(&factors[0]);
            if fname == "spin_exchange" {
                let args = factors[1]
                    .children()
                    .iter()
                    .map(|n| self.elaborate_expr(n))
                    .collect();
                let id = self.alloc_expr(
                    Expr::Call {
                        callee: fname.into(),
                        args,
                    },
                    span,
                );
                self.module
                    .types
                    .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                return id;
            }
            if self
                .module
                .symbols
                .get(&fname)
                .is_some_and(|s| s.is_function)
            {
                let mut args = SmallVec::new();
                for arg_node in factors[1].children() {
                    args.push(self.elaborate_expr(&arg_node));
                }
                let id = self.alloc_expr(
                    Expr::Call {
                        callee: SmolStr::new(&fname),
                        args,
                    },
                    span,
                );
                if let Some(fn_ty) = self.module.types.named_types.get(fname.as_str()).cloned() {
                    self.module.types.set_expr(id, fn_ty);
                }
                return id;
            }
        }

        // Transcendental functions: `cos(k a)`, `exp(S)`, `log(x)`.
        if factors.len() == 2 && factors[1].kind() == SyntaxKind::ParenExpr {
            let fname = compact_atom_name(&factors[0]);
            if strict::TRANSCENDENTALS.contains(&fname.as_str())
                && self.module.symbols.get(&fname).is_none()
            {
                let mut args = SmallVec::new();
                let mut err = Err::exact();
                for arg_node in factors[1].children() {
                    let arg = self.elaborate_expr(&arg_node);
                    if let Some(t) = self.module.types.get_expr(arg) {
                        err = t.err.clone();
                    }
                    args.push(arg);
                }
                let id = self.alloc_expr(
                    Expr::Call {
                        callee: SmolStr::new(&fname),
                        args,
                    },
                    span,
                );
                self.module
                    .types
                    .set_expr(id, Typed::new(Ty::Scalar(ScalarTy::Real), err));
                self.strict_of(id);
                return id;
            }
        }

        // Fold left-to-right into `Scale` (scalar * op) or `Mul` (op * op or scalar * scalar)
        let mut acc = self.elaborate_expr(&factors[0]);
        for next_node in &factors[1..] {
            let rhs = self.elaborate_expr(next_node);
            let lhs_ty = self.module.types.get_expr(acc).cloned();
            let rhs_ty = self.module.types.get_expr(rhs).cloned();

            match (&lhs_ty, &rhs_ty) {
                (
                    Some(Typed {
                        ty: Ty::Scalar(st),
                        err: l_err,
                    }),
                    Some(rt),
                ) if rt.ty.is_op() => {
                    let sclass = match st {
                        ScalarTy::Complex => {
                            if matches!(&self.module.exprs[acc], Expr::ScalarRef(s) if s == "i") {
                                ScalarClass::PureImaginary
                            } else {
                                ScalarClass::Complex
                            }
                        }
                        _ => ScalarClass::Real,
                    };
                    let scalar_expr = expr_to_scalar(&self.module.exprs[acc], acc);
                    let id = self.alloc_expr(Expr::Scale(scalar_expr, rhs), span);
                    let scaled = synth_scale(
                        &mut self.module.interner,
                        sclass,
                        &ValueInfo::with_err(l_err.clone(), Valuation::constant()),
                        rt,
                    );
                    // T-Idx-Mul: the coefficient's dimension, parities and O(3) character.
                    let coeff_strict = self.strict_of(acc);
                    let mut mul_diags = Vec::new();
                    let scaled = self.with_strict(&scaled, |s| {
                        strict::strict_mul(&coeff_strict, s, span, &mut mul_diags)
                    });
                    self.diagnostics.extend(mul_diags);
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
                    let mut combined = self.combine_mul(lt, rt, span);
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

    fn elaborate_big_op(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let is_prod = node.kind() == SyntaxKind::ProdExpr;
        let mut binder = SmolStr::new("i");
        let mut domain = DomainExpr::Named(SmolStr::new("Λ"));
        let mut body_node: Option<SyntaxNode> = None;

        for child in node.children() {
            if child.kind() == SyntaxKind::SubscriptArg {
                let raw = child.trimmed_text();
                let cleaned = raw
                    .trim_start_matches('_')
                    .trim_start_matches('{')
                    .trim_end_matches('}')
                    .trim();
                let (b, d) = parse_big_op_subscript(cleaned);
                binder = b;
                domain = d;
                self.bound_indices.push(binder.clone());
            } else {
                body_node = Some(child);
            }
        }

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

        // Specialize symbolic star `∏_{l ∋ v} σˣ_l` and plaquette `∏_{l ∈ ∂p} σᶻ_l`
        // onto canonical 4-edge representative unit-cell supports so T-Comm and T-Pcut
        // verify `[A_v, B_p] = 0` via the genuine Pauli symplectic bicharacter!
        let synth_ty = if is_prod {
            self.synthesize_canonical_product(&domain, body_id, span)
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
    fn synthesize_canonical_product(
        &mut self,
        domain: &DomainExpr,
        body_id: ExprId,
        span: Span,
    ) -> Option<Typed> {
        let axis = match &self.module.exprs[body_id] {
            Expr::Gen {
                comp: CompIdx::Pauli(ax),
                ..
            } => *ax,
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
                .is_some_and(|op| interner.get_op(op).reps.modes)
        };
        let interner = &self.module.interner;
        if !(has_modes(lt, interner) || has_modes(rt, interner)) || !ty.ty.is_op() {
            return ty;
        }
        let Some(poly) = self.mode_bracket_nf(id) else {
            return ty;
        };
        if weyl_canonical::OperatorAlgebra::is_zero(&poly) {
            return Typed::new(Ty::Zero, ty.err);
        }
        weyl_types::refine_herm_grade(
            &mut self.module.interner,
            &ty,
            weyl_types::herm_of(&poly),
            poly.grade(),
        )
    }

    fn elaborate_comm(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let anti = node
            .descendants_tokens()
            .iter()
            .any(|t| t.kind() == TokenKind::RBracketPlus);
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
        let mut bra = None;
        let mut ket = None;
        let mut op = None;
        let mut pipe_count = 0usize;

        for elem in node.children_with_tokens() {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::Pipe => {
                    pipe_count += 1;
                }
                SyntaxElement::Token(t) if t.kind() == TokenKind::Ident => {
                    if pipe_count == 0 {
                        bra = Some(SmolStr::new(t.text()));
                    } else if pipe_count >= 2 {
                        ket = Some(SmolStr::new(t.text()));
                    }
                }
                SyntaxElement::Node(n) if pipe_count == 1 => {
                    op = Some(self.elaborate_expr(&n));
                }
                _ => {}
            }
        }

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
        let forbidden = bra == ket
            && op.is_some_and(|o| {
                self.module.types.get_expr(o).is_some_and(|t| t.ty.is_op())
                    && self.expectation_is_forbidden(o)
            });
        let ty = if forbidden {
            // T-Select: the symmetry of the state forbids this expectation value.
            Ty::Zero
        } else if !err.trunc.is_exact() {
            Ty::Series {
                base: ScalarTy::Real,
                vars: err.trunc.vars.clone(),
                val: Valuation::constant(),
            }
        } else {
            Ty::Scalar(ScalarTy::Real)
        };
        self.module.types.set_expr(id, Typed::new(ty, err));
        id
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
        } else {
            let err = weyl_types::add_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            let ty = if matches!(lt.ty, Ty::Series { .. }) {
                lt.ty.clone()
            } else {
                rt.ty.clone()
            };
            Typed::new(ty, err)
        }
    }

    fn combine_mul(&mut self, lt: &Typed, rt: &Typed, span: Span) -> Typed {
        if lt.ty.is_op() && rt.ty.is_op() {
            match synth_mul_in(&mut self.module.interner, &self.topo, lt, rt, span) {
                Ok(t) => t,
                Err(d) => {
                    self.diagnostics.push(d);
                    lt.clone()
                }
            }
        } else {
            let err = weyl_types::mul_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            Typed::new(lt.ty.clone(), err)
        }
    }

    // =========================================================================
    // Pass 2: Global Rules (`claim`, `expand`, `estimate`, `compare`)
    // =========================================================================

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
                        .filter(|t| t.kind() == TokenKind::Ident)
                        .map(|t| SmolStr::new(t.text()))
                        .collect();
                    self.check_claim_property(&target, &props, span);
                    // `invariant under 𝒢`: `under` is a keyword, so the group follows directly.
                    if let Some(pos) = props
                        .iter()
                        .position(|p| p.eq_ignore_ascii_case("invariant"))
                        && let Some(sym) = props.get(pos + 1)
                    {
                        self.check_invariance(&target, sym, span);
                    }
                    if props.iter().any(|p| p.eq_ignore_ascii_case("Hermitian")) {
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
                    let text = cc.trimmed_text();
                    let charges: Vec<SmolStr> = text
                        .trim_start_matches("conserves")
                        .split(',')
                        .map(|c| SmolStr::new(c.split_whitespace().collect::<String>()))
                        .filter(|c| !c.is_empty())
                        .collect();
                    self.deferred_conserves
                        .push((target.clone(), charges.clone(), span));
                    clauses.push(ClaimKind::Conserves { target, charges });
                    i += 2;
                }
                // `claim [A_v, B_p] = 0` or `claim x_c = 1`
                Some(SyntaxElement::Node(cl)) if cl.kind() == SyntaxKind::Clause => {
                    let approx = cl
                        .descendants_tokens()
                        .iter()
                        .any(|t| t.kind() == TokenKind::Approx);
                    let lhs_id = self.elaborate_expr(lhs_node);
                    let rhs_id = cl
                        .children()
                        .first()
                        .map(|n| self.elaborate_expr(n))
                        .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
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

    fn check_claim_property(&mut self, target: &str, props: &[SmolStr], span: Span) {
        let wants_herm = props.iter().any(|p| p.eq_ignore_ascii_case("Hermitian"));
        let wants_local = props.iter().any(|p| p.eq_ignore_ascii_case("local"));
        if (wants_herm || wants_local)
            && let Some(mut typed) = self.module.types.named_types.get(target).cloned()
        {
            if let Some(&body) = self.define_exprs.get(target)
                && typed.ty.is_op()
                && let Some(poly) = pauli::PauliNormalForms::default().normalize(&self.module, body)
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::herm_of(poly.as_ref()),
                    Some(weyl_canonical::Grade::Even),
                );
            }
            let def_span = self.define_spans.get(target).copied();
            if let Err(diags) =
                check_hermitian_local(&self.module.interner, target, &typed, 4, span, def_span)
            {
                self.diagnostics.extend(diags);
            }
        }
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
            // Exact equality `=` forbids non-Exact values (E0330)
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
                }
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
            let odd = |id: ExprId| {
                get_op_ty(&self.module, id)
                    .is_some_and(|op| op.reps.parity == weyl_canonical::Grade::Odd)
            };
            if odd(a) && odd(b) {
                if !anti {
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
                } else {
                    // {c_i, c†_i} = 1: decided by the normal form where there is one,
                    // otherwise by recognizing an adjoint pair on the same mode.
                    let strip = |id: ExprId| match &self.module.exprs[id] {
                        Expr::Adjoint(inner) => (true, self.module.exprs[*inner].clone()),
                        other => (false, other.clone()),
                    };
                    let ((da, ea), (db, eb)) = (strip(a), strip(b));
                    let nonzero = match self.fermion_bracket_vanishes(a, b, true) {
                        Some(zero) => !zero,
                        None => da != db && ea == eb,
                    };
                    if nonzero {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0340,
                                "claimed anticommutator is zero, but the two odd operators share a mode",
                            )
                            .with_primary_label(span, "anticommutator is non-zero"),
                        );
                    }
                }
                return;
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
        let mut method = SmolStr::new("pCUT");
        let mut target_id = self.alloc_expr(Expr::Number(0), span);
        let mut around_id = self.alloc_expr(Expr::Number(0), span);
        let mut truncs: Vec<Trunc> = Vec::new();
        let mut sector = None;

        // Extract method token (between `≔` and `of`)
        let sig = stmt.significant_children();
        if let Some(eq_idx) = sig
            .iter()
            .position(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::ColonEq))
            && let Some(m_elem) = sig.get(eq_idx + 1)
        {
            method = SmolStr::new(elem_text(m_elem).trim());
        }

        for child in stmt.children() {
            match child.kind() {
                SyntaxKind::Clause => {
                    let c_sig = child.significant_children();
                    if let (Some(SyntaxElement::Token(kw)), Some(SyntaxElement::Node(expr_n))) =
                        (c_sig.first(), c_sig.get(1))
                    {
                        match kw.kind() {
                            TokenKind::KwOf => target_id = self.elaborate_expr(expr_n),
                            TokenKind::KwAround => around_id = self.elaborate_expr(expr_n),
                            _ => {}
                        }
                    }
                }
                SyntaxKind::ExpandSpec => {
                    truncs.push(parse_expand_spec_trunc(&child.trimmed_text()));
                }
                SyntaxKind::SectorClause => {
                    sector = Some(child.trimmed_text());
                }
                _ => {}
            }
        }

        let primary_trunc = truncs
            .first()
            .cloned()
            .unwrap_or_else(|| Trunc::box_trunc(&[("x", 15)]));
        let alt_trunc = truncs.get(1).cloned();

        // T-SW: a Schrieffer–Wolff expansion of a fermion model on a finite cluster.
        if is_sw_method(&method) {
            self.build_sw_model(&name, target_id, around_id, &primary_trunc, span);
        }

        // Run T-Pcut check when method is pCUT
        if method.eq_ignore_ascii_case("pCUT") {
            let mut h0_terms = Vec::new();
            self.collect_pcut_terms(around_id, &mut h0_terms);
            if let Err(diags) = check_pcut(&self.module.interner, &h0_terms, span) {
                self.diagnostics.extend(diags);
            }
        }

        // Synthesize H_eff type: inherits operator type from target H, graded with primary_trunc
        let out_err = Err::perturbative(primary_trunc.clone());
        let target_ty = self
            .module
            .types
            .get_expr(target_id)
            .map(|t| t.ty.clone())
            .unwrap_or(Ty::Scalar(ScalarTy::Real));
        let eff_typed = Typed::new(target_ty, out_err);
        self.module.types.set_item(item_id, name.clone(), eff_typed);

        self.module.items[item_id] = Item::Expand(ExpandDecl {
            name,
            method,
            target: target_id,
            around: around_id,
            primary_trunc,
            alt_trunc,
            sector,
        });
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
        let text = stmt.trimmed_text();
        let targets = extract_estimate_targets(stmt);
        let source = extract_word_after(&text, "from").unwrap_or_else(|| SmolStr::new("Δ"));
        let var = extract_word_after(&text, "in").unwrap_or_else(|| SmolStr::new("x"));
        let method = if text.contains("dlog-Padé") {
            "dlog-Padé".to_string()
        } else {
            extract_word_after(&text, "by")
                .map(|s| s.to_string())
                .unwrap_or_else(|| "extrapolation".to_string())
        };

        let epi = EpiKind::from_source(
            EpiSource::PadeSpread {
                family: method.clone(),
            },
            EpiMethod::JointEnsemble,
        );
        for t in &targets {
            self.module.types.set_item(
                item_id,
                t.clone(),
                Typed::new(Ty::Scalar(ScalarTy::Real), Err::epistemic(epi.clone())),
            );
        }

        self.module.items[item_id] = Item::Estimate(EstimateDecl {
            targets,
            source,
            method,
            var,
        });
    }

    fn elaborate_compare(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let text = stmt.trimmed_text();
        let target = extract_word_after(&text, "compare").unwrap_or_else(|| SmolStr::new("H_eff"));
        let reference = if let Some((_, rhs)) = text.split_once("with") {
            let first_line = rhs.trim().lines().next().unwrap_or("");
            first_line
                .split_once("--")
                .map_or(first_line, |(before, _)| before)
                .trim()
                .to_string()
        } else {
            String::new()
        };
        self.module.items[item_id] = Item::Compare(CompareDecl {
            target,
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

fn parse_for_clause_domain(node: &SyntaxNode) -> DomainExpr {
    let text = node.trimmed_text();
    if text.contains("vertices") {
        DomainExpr::Vertices(SmolStr::new("Λ"))
    } else if text.contains("plaquettes") {
        DomainExpr::Plaquettes(SmolStr::new("Λ"))
    } else if let Some(idx) = text.find("cells") {
        // `cells(∂Λ)`: keep the boundary the user actually named.
        let inner = text[idx + "cells".len()..]
            .trim_start()
            .strip_prefix('(')
            .and_then(|rest| rest.split_once(')'))
            .map(|(name, _)| name.trim())
            .filter(|name| !name.is_empty())
            .unwrap_or("∂Λ");
        DomainExpr::Cells(SmolStr::new(inner))
    } else if text.contains("edges") {
        DomainExpr::Edges(SmolStr::new("Λ"))
    } else {
        DomainExpr::Named(SmolStr::new(text))
    }
}

fn parse_big_op_subscript(s: &str) -> (SmolStr, DomainExpr) {
    if let Some((lhs, rhs)) = s.split_once('∋').or_else(|| s.split_once("\\ni")) {
        return (
            SmolStr::new(lhs.trim()),
            DomainExpr::IncidentEdges {
                vertex: SmolStr::new(rhs.trim()),
            },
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
        return (SmolStr::new(lhs.trim()), dom);
    }
    let var = SmolStr::new(s);
    let dom = match s {
        "v" => DomainExpr::Vertices(SmolStr::new("Λ")),
        "p" => DomainExpr::Plaquettes(SmolStr::new("Λ")),
        "i" => DomainExpr::Cells(SmolStr::new("∂Λ")),
        _ => DomainExpr::Named(var.clone()),
    };
    (var, dom)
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
        {
            return SiteExpr::Indexed {
                prefix: SmolStr::new(prefix),
                var: SmolStr::new(var.trim()),
                delta: -d,
            };
        }
        return SiteExpr::Indexed {
            prefix: SmolStr::new(prefix),
            var: SmolStr::new(inner),
            delta: 0,
        };
    }
    // A bare shifted index `i+1` / `i−1` is the site `i` displaced by one cell.
    for (sep, sign) in [('+', 1), ('-', -1), ('−', -1)] {
        if let Some((var, delta_s)) = trimmed.split_once(sep)
            && let Ok(d) = delta_s.trim().parse::<i32>()
            && !var.trim().is_empty()
        {
            let var = SmolStr::new(var.trim());
            return SiteExpr::Indexed {
                prefix: var.clone(),
                var,
                delta: sign * d,
            };
        }
    }
    SiteExpr::Var(SmolStr::new(trimmed))
}

/// Whether an `expand` method names the Schrieffer–Wolff transformation.
pub(crate) fn is_sw_method(method: &str) -> bool {
    let m = method.to_lowercase();
    m == "sw" || m.contains("schrieffer")
}

fn site_expr_to_cell_site(site: &SiteExpr) -> (CellOffset, SmolStr) {
    match site {
        SiteExpr::Indexed { prefix, delta, .. } => (CellOffset::new(*delta, 0), prefix.clone()),
        SiteExpr::Var(v) => (CellOffset::new(0, 0), v.clone()),
        SiteExpr::Raw(r) => (CellOffset::new(0, 0), r.clone()),
    }
}

fn expr_to_scalar(expr: &Expr, id: ExprId) -> ScalarExpr {
    match expr {
        Expr::Number(n) => ScalarExpr::Int(*n),
        Expr::ScalarRef(s) if s == "i" => ScalarExpr::ImagUnit,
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

pub(crate) fn parse_expand_spec_trunc(spec: &str) -> Trunc {
    // Handle `to O(x¹⁵)` / `to O(x^15)`
    if let Some(start) = spec.find("O(") {
        let rest = &spec[start + 2..];
        if let Some(end) = rest.find(')') {
            let inner = rest[..end].trim();
            // Extract variable prefix + superscript/caret exponent
            let var: String = inner
                .chars()
                .take_while(|c| c.is_alphabetic() || *c == '_')
                .collect();
            let exp_part = inner[var.len()..].trim_start_matches('^');
            let exp_decoded = decode_superscript(exp_part);
            if let Ok(n) = exp_decoded.parse::<u32>() {
                return Trunc::box_trunc(&[(var.as_str(), n)]);
            }
        }
    }
    // Handle `to total order 10 in (x, κ₁, κ₂)` (keeping through order 10 => remainder order 11)
    if let Some(idx) = spec.find("total order") {
        let rest = &spec[idx + "total order".len()..];
        let order: u32 = rest
            .split_whitespace()
            .next()
            .and_then(|w| w.parse::<u32>().ok())
            .unwrap_or(10);
        if let (Some(lp), Some(rp)) = (rest.find('('), rest.find(')')) {
            let vars_raw: Vec<String> = rest[lp + 1..rp]
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let var_refs: Vec<&str> = vars_raw.iter().map(String::as_str).collect();
            return Trunc::total_trunc(&var_refs, order + 1);
        }
    }
    Trunc::box_trunc(&[("x", 15)])
}

/// Helper accessor for SIR lowering to inspect an interned `OpTy`.
pub fn get_op_ty(hir: &HirModule, id: ExprId) -> Option<OpTy> {
    let op_id = hir.types.get_expr(id)?.ty.as_op()?;
    Some(hir.interner.get_op(op_id).clone())
}
