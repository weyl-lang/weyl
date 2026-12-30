//! Exact-layer statements of a program: `unknown`
//! declarations, `solve for … such that …`, and `theorem`.
//!
//! [`analyze`] is the static half and runs as part of `check`. It applies T-Solve:
//!
//! * the group of `Ribbon(G)` must be declared (`E0370`);
//! * a `solve` equation may contain exact quantities only, and an unknown may occur
//!   nowhere but in `solve` (`E0374`);
//! * with `modulo K` or `modulo ⟨…⟩`, every equation set must be invariant under the action,
//!   checked by bounded exhaustion on the statement's instances (`E0375`).
//!
//! [`execute`] is the dynamic half and runs as part of `run`: it solves on each instance,
//! sorts the solutions into orbits, reports continuous families (`W0376`), and sends
//! theorems through the Lean pipeline.

mod certify;
pub(crate) mod gauge;
pub mod lower;
mod proof;
mod report;
mod solve;

use lower::{LowerError, Scope};
pub use proof::OperatorStatus;
use smol_str::SmolStr;
pub use solve::{FamilySummary, Generator, Modulo, SolveOutcome, SolveStmt, solve_on};
use solve::{check_invariance, modulo};
use weyl_core::LeanCheck;
use weyl_hir::hir::{GivenIdentity, HirModule, Item};
use weyl_lean::ir::{Kind, Prop, Theorem};
use weyl_lean::library;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::RibbonProduct;
/// The exact-layer content of a program.
#[derive(Debug, Clone, Default)]
pub struct ExactProgram {
    /// Declared `finite group` parameters.
    pub groups: Vec<String>,
    /// Declared subgroups with their groups.
    pub subgroups: Vec<(String, String)>,
    /// Declared unknowns with the group of their ribbon algebra.
    pub unknowns: Vec<(String, String, RibbonProduct)>,
    pub solves: Vec<SolveStmt>,
    pub theorems: Vec<(Theorem, Span)>,
    /// The lattice model over the group parameter, if the program has one.
    pub gauge: crate::gauge_model::GaugeProgram,
    pub tensor: crate::tensor_model::TensorProgram,
    pub string_net: crate::string_net_model::StringNetProgram,
    pub cohomology: weyl_models::cohomology_model::CohomologyProgram,
    /// Whether the program has no perturbative part (`expand`, `estimate`, `compare`).
    pub pure: bool,
    pub diagnostics: Vec<Diagnostic>,
}

impl ExactProgram {
    pub fn is_empty(&self) -> bool {
        self.solves.is_empty()
            && self.theorems.is_empty()
            && !self.gauge.active
            && !self.tensor.active
            && !self.string_net.active
            && !self.cohomology.active
    }
}

/// The static analysis of the exact-layer statements of an elaborated program.
pub fn analyze(module: &HirModule) -> ExactProgram {
    analyze_module(module, module)
}

/// Resolve implicit quantifiers identically in the compiler and MCP proof sessions.
pub(crate) fn theorem_parameter(module: &HirModule, name: &str) -> Kind {
    for (item, _) in module.statements() {
        if let Item::Given(given) = item
            && let GivenIdentity::Subgroup { of } = &given.identity
            && given.names.iter().any(|n| n == name)
        {
            return Kind::SubgroupOf(of.to_string());
        }
    }
    Kind::FiniteGroup
}

/// The exact-layer statements of `declared`, with the model families `module`, the
/// elaborated program, found in it.
pub(crate) fn analyze_module(declared: &HirModule, module: &HirModule) -> ExactProgram {
    let has_core_work = module.core.has_declared_items();
    use weyl_hir::ModelFamily;
    let mut out = ExactProgram {
        pure: !has_core_work
            && !declared.statements().any(|(item, _)| {
                matches!(
                    item,
                    Item::Expand(_)
                        | Item::Estimate(_)
                        | Item::Infer(_)
                        | Item::Compare(_)
                        | Item::Require(_)
                )
            }),
        ..Default::default()
    };
    match &module.family {
        ModelFamily::Tensor(model) if model.active => {
            out.tensor = crate::tensor_model::analyze(module);
            out.diagnostics = out.tensor.diagnostics.clone();
        }
        ModelFamily::Cohomology(model) if model.active => {
            out.cohomology = (**model).clone();
        }
        ModelFamily::StringNet(model) if model.active => {
            out.string_net = crate::string_net_model::analyze(module);
            out.diagnostics = out.string_net.diagnostics.clone();
        }
        ModelFamily::Gauge(model) => out.gauge = crate::gauge_model::GaugeProgram(model.clone()),
        // Inactive families still permit ordinary theorem and solve statements.
        ModelFamily::Hamiltonian
        | ModelFamily::DoubleCylinder(_)
        | ModelFamily::Tensor(_)
        | ModelFamily::Cohomology(_)
        | ModelFamily::StringNet(_) => {}
    }
    let error = |code: DiagCode, span: Span, message: String| {
        Diagnostic::error(code, message).with_primary_label(span, "here")
    };
    // Every other declared name: a quantity that is not exact-layer data.
    let mut other_names: Vec<String> = Vec::new();
    let mut check_instances: Vec<(String, Vec<String>)> = Vec::new();
    let mut ribbon_spans: Vec<(String, Span)> = Vec::new();

    // Declarations first, so that statements may come in any order.
    for (item, span) in declared.statements() {
        match item {
            Item::Given(decl) => {
                let names = decl.names.iter().map(SmolStr::to_string);
                match &decl.identity {
                    GivenIdentity::FiniteGroup { .. } => out.groups.extend(names),
                    GivenIdentity::Subgroup { of } => {
                        out.subgroups.extend(names.map(|n| (n, of.to_string())));
                    }
                    GivenIdentity::RibbonCoefficients { group, endpoint } => {
                        let product = if *endpoint {
                            RibbonProduct::Endpoint
                        } else {
                            RibbonProduct::Fixed
                        };
                        for name in names {
                            if out.unknowns.iter().any(|(n, _, _)| *n == name) {
                                out.diagnostics.push(error(
                                    DiagCode::E0374,
                                    span,
                                    format!("duplicate ribbon unknown `{name}`"),
                                ));
                            } else {
                                ribbon_spans.push((name.clone(), span));
                                out.unknowns.push((name, group.to_string(), product));
                            }
                        }
                    }
                    _ => other_names.extend(names),
                }
            }
            Item::Define(decl) => other_names.push(decl.name.to_string()),
            Item::Check(check) => {
                for binding in &check.instances {
                    if let Some(names) =
                        out.groups.iter().find_map(|group| binding.groups_of(group))
                    {
                        check_instances.push((binding.name.to_string(), names.to_vec()));
                    }
                }
            }
            Item::Expand(_) | Item::Estimate(_) | Item::Infer(_) | Item::Compare(_) => {
                out.pure = false
            }
            _ => {}
        }
    }
    // `Ribbon(G)` needs a declared group.
    for (name, group, _) in &out.unknowns {
        if !out.groups.contains(group)
            && let Some(&(_, span)) = ribbon_spans.iter().find(|(n, _)| n == name)
        {
            out.diagnostics.push(
                error(
                    DiagCode::E0370,
                    span,
                    format!("`{group}` in `Ribbon({group})` is not a declared finite group"),
                )
                .with_help(format!("write `given {group} : finite group`")),
            );
        }
    }

    let explain = |e: &LowerError, other: &[String], span: Span, what: &str| -> Diagnostic {
        match &e.unbound {
            Some(name) if other.contains(name) => error(
                DiagCode::E0374,
                span,
                format!("`{name}` is not an exact quantity and cannot enter {what}"),
            )
            .with_note(
                "only group elements, subgroups, ribbon elements and unknowns are exact here",
            ),
            _ => error(DiagCode::E0002, span, format!("in {what}: {}", e.message)),
        }
    };

    let mut theorem_count = 0;
    for (item, span) in declared.statements() {
        match item {
            Item::Theorem(decl) => {
                theorem_count += 1;
                // A statement about the lattice operators is the lattice model's.
                if out.gauge.theorems.iter().any(|t| t.span == span) {
                    continue;
                }
                let lowered = lower::theorem(decl, &format!("theorem_{theorem_count}"), |name| {
                    theorem_parameter(declared, name)
                });
                match lowered {
                    Ok(theorem) => {
                        let unknown_instance = theorem
                            .falsify
                            .iter()
                            .find(|n| library::instance(n).is_none());
                        match unknown_instance {
                            Some(name) => out.diagnostics.push(error(
                                DiagCode::E0002,
                                span,
                                format!(
                                    "`{name}` in the `falsify` clause is not a known finite group"
                                ),
                            )),
                            None => out.theorems.push((theorem, span)),
                        }
                    }
                    Err(e) => out
                        .diagnostics
                        .push(explain(&e, &other_names, span, "a theorem")),
                }
            }
            Item::Solve(decl) => {
                let unknown = decl.unknown.to_string();
                let Some((_, group, product)) =
                    out.unknowns.iter().find(|(n, _, _)| *n == unknown).cloned()
                else {
                    out.diagnostics.push(
                        error(
                            DiagCode::E0374,
                            span,
                            format!("`{unknown}` is not declared as an unknown"),
                        )
                        .with_help(format!(
                            "write `given {unknown} : unknown coefficients of Ribbon(G)`"
                        )),
                    );
                    continue;
                };
                if !out.groups.contains(&group) {
                    continue; // already reported as E0370
                }
                let instances = decl
                    .instances
                    .iter()
                    .find_map(|binding| binding.groups_of(&group))
                    .map(<[String]>::to_vec)
                    .or_else(|| {
                        check_instances
                            .iter()
                            .find(|(g, _)| *g == group)
                            .map(|(_, names)| names.clone())
                    })
                    .unwrap_or_default();
                let scope = Scope {
                    group: group.clone(),
                    subgroups: out
                        .subgroups
                        .iter()
                        .filter(|(_, g)| *g == group)
                        .map(|(n, _)| n.clone())
                        .collect(),
                    unknowns: vec![unknown.clone()],
                    ..Scope::default()
                };
                let equations = match decl
                    .equations
                    .iter()
                    .map(|equation| lower::equation(equation, &scope))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(equations) => equations,
                    Err(e) => {
                        out.diagnostics
                            .push(explain(&e, &other_names, span, "a `solve` equation"));
                        continue;
                    }
                };
                if equations.iter().any(|p| matches!(p, Prop::GroupEq(..))) {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        "`solve` equations are between ribbon elements".to_string(),
                    ));
                    continue;
                }
                let modulo = match decl.modulo.as_ref().map(|m| modulo(m, &unknown, &scope)) {
                    None => None,
                    Some(Ok(m)) => Some(m),
                    Some(Err(message)) => {
                        out.diagnostics.push(error(DiagCode::E0375, span, message));
                        continue;
                    }
                };
                if let Some(bad) = instances.iter().find(|n| library::instance(n).is_none()) {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        format!("`{bad}` is not a known finite group"),
                    ));
                    continue;
                }
                let stmt = SolveStmt {
                    unknown,
                    product,
                    group,
                    equations,
                    modulo,
                    instances,
                    span,
                };
                // T-Solve: invariance under the `modulo` group, by bounded exhaustion.
                if stmt.modulo.is_some() {
                    for name in &stmt.instances {
                        let instance = library::instance(name).expect("checked above");
                        if instance.order > 12 {
                            continue;
                        }
                        if let Err(reason) = check_invariance(&stmt, &out.subgroups, &instance) {
                            out.diagnostics.push(
                                error(DiagCode::E0375, span, format!("on {name}: {reason}"))
                                    .with_note("the solution set would not be a union of orbits"),
                            );
                            break;
                        }
                    }
                }
                out.solves.push(stmt);
            }
            _ => {}
        }
    }
    // An unknown may occur in `solve` statements only.
    if !out.gauge.active {
        for (name, span) in &declared.misplaced_unknowns {
            out.diagnostics.push(error(
                DiagCode::E0374,
                *span,
                format!(
                    "the unknown `{name}` may only occur in the equations of a `solve` statement"
                ),
            ));
        }
    }
    out
}

/// Details of a completed execution. Accessed read-only through [`ExactReport`].
#[derive(Debug, Clone, Default)]
pub struct ExactResults {
    checked_symmetry: bool,
    checked_tensor: bool,
    pub checked_gauge: Option<LeanCheck>,
    pub checked_boundaries: Vec<String>,
    pub checked_modular: Vec<String>,
    pub solved: Vec<(usize, Vec<SolveOutcome>)>,
    /// Each theorem's name with the pipeline's verdict, or why it could not run.
    pub theorems: Vec<(String, Result<weyl_lean::TheoremStatus, String>)>,
    /// Each operator theorem with what the pipeline found.
    pub operator_theorems: Vec<(String, OperatorStatus)>,
    pub diagnostics: Vec<Diagnostic>,
}

/// A report is bound to its original program and kernel results. Rendering a
/// report must never substitute an edited program or a different set of claims.
#[derive(Debug, Clone)]
pub struct ExactReport {
    results: ExactResults,
    output: String,
    lean: LeanCheck,
}

impl std::ops::Deref for ExactReport {
    type Target = ExactResults;

    fn deref(&self) -> &Self::Target {
        &self.results
    }
}

/// Compatibility entry point. [`ExactReport::output`] retains the original program's text.
pub fn render(_program: &ExactProgram, report: &ExactReport) -> String {
    report.output.clone()
}

impl ExactReport {
    pub fn output(&self) -> &str {
        &self.output
    }

    pub fn lean(&self) -> &LeanCheck {
        &self.lean
    }

    /// The exit status tracks execution. Assumptions and partial solution
    /// sets can execute successfully without being proofs.
    pub fn verification(&self) -> &'static str {
        if !self.ok() {
            "failed"
        } else if self.lean.is_complete() {
            "pass"
        } else if self.lean.open.is_empty() {
            "not_requested"
        } else {
            "inconclusive"
        }
    }

    /// Whether nothing failed: every solve ran and every theorem is proved or assumed.
    pub fn ok(&self) -> bool {
        !self.diagnostics.iter().any(Diagnostic::is_error)
            && self
                .operator_theorems
                .iter()
                .all(|(_, status)| match status {
                    OperatorStatus::NotSent => true,
                    OperatorStatus::Checked { proof, .. } => {
                        matches!(proof.outcome, weyl_lean::prove::Outcome::Proved { .. })
                    }
                    _ => false,
                })
            && self.theorems.iter().all(|(_, status)| match status {
                Ok(weyl_lean::TheoremStatus::Checked(claims)) => claims
                    .iter()
                    .all(|(_, s)| !matches!(s, weyl_lean::ClaimStatus::Unproved(_))),
                _ => false,
            })
    }
}

/// Run the exact-layer statements. With `lean` false, theorems go through `falsify` only.
pub fn execute(program: &ExactProgram, lean: bool) -> ExactReport {
    let mut results = ExactResults::default();
    certify::run(program, &mut results);
    solve::run(program, &mut results);
    proof::run(program, lean, &mut results);
    let output = report::render(program, &results);
    let lean = report::evidence(program, &results);
    ExactReport {
        results,
        output,
        lean,
    }
}
