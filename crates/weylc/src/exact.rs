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
use weyl_hir::ExactSystemKind;
use weyl_hir::hir::{GivenIdentity, HirModule, Item};
use weyl_lean::ir::{Kind, Prop, Theorem};
use weyl_lean::library;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::RibbonProduct;
/// The exact-layer content of a program.
///
/// Exact model families are composable: any subset of `gauge`, `tensor`,
/// `string_net`, and `cohomology` may be active simultaneously.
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
    pub gauge: Option<crate::gauge_model::GaugeProgram>,
    pub tensor: Option<crate::tensor_model::TensorProgram>,
    pub string_net: Option<crate::string_net_model::StringNetProgram>,
    pub cohomology: Option<weyl_models::cohomology_model::CohomologyProgram>,
    /// Whether the program has no perturbative part (`expand`, `estimate`, `compare`).
    pub pure: bool,
    pub diagnostics: Vec<Diagnostic>,
}

impl ExactProgram {
    pub fn has_models(&self) -> bool {
        self.gauge.is_some()
            || self.tensor.is_some()
            || self.string_net.is_some()
            || self.cohomology.is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.solves.is_empty() && self.theorems.is_empty() && !self.has_models()
    }

    pub fn gauge(&self) -> Option<&crate::gauge_model::GaugeProgram> {
        self.gauge.as_ref()
    }

    pub fn tensor(&self) -> Option<&crate::tensor_model::TensorProgram> {
        self.tensor.as_ref()
    }

    pub fn string_net(&self) -> Option<&crate::string_net_model::StringNetProgram> {
        self.string_net.as_ref()
    }

    pub fn cohomology(&self) -> Option<&weyl_models::cohomology_model::CohomologyProgram> {
        self.cohomology.as_ref()
    }

    fn for_kind(&self, kind: ExactSystemKind) -> Self {
        Self {
            groups: self.groups.clone(),
            subgroups: self.subgroups.clone(),
            unknowns: self.unknowns.clone(),
            solves: Vec::new(),
            theorems: Vec::new(),
            gauge: (kind == ExactSystemKind::Gauge)
                .then(|| self.gauge.clone())
                .flatten(),
            tensor: (kind == ExactSystemKind::Tensor)
                .then(|| self.tensor.clone())
                .flatten(),
            string_net: (kind == ExactSystemKind::StringNet)
                .then(|| self.string_net.clone())
                .flatten(),
            cohomology: (kind == ExactSystemKind::Cohomology)
                .then(|| self.cohomology.clone())
                .flatten(),
            pure: self.pure,
            diagnostics: Vec::new(),
        }
    }

    fn statements_only(&self) -> Self {
        Self {
            groups: self.groups.clone(),
            subgroups: self.subgroups.clone(),
            unknowns: self.unknowns.clone(),
            solves: self.solves.clone(),
            theorems: self.theorems.clone(),
            gauge: None,
            tensor: None,
            string_net: None,
            cohomology: None,
            pure: self.pure,
            diagnostics: Vec::new(),
        }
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
    if let Some(model) = module.tensor()
        && model.active
    {
        let tensor = crate::tensor_model::analyze(module);
        out.diagnostics.extend_from_slice(&tensor.diagnostics);
        out.tensor = Some(tensor);
    }
    if let Some(model) = module.cohomology()
        && model.active
    {
        out.cohomology = Some(model.clone());
    }
    if let Some(model) = module.string_net()
        && model.active
    {
        let net = crate::string_net_model::analyze(module);
        out.diagnostics.extend_from_slice(&net.diagnostics);
        out.string_net = Some(net);
    }
    if let Some(model) = module.gauge()
        && model.active
    {
        out.gauge = Some(crate::gauge_model::GaugeProgram(model.clone()));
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
                if out
                    .gauge()
                    .is_some_and(|gauge| gauge.theorems.iter().any(|t| t.span == span))
                {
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
    if out.gauge().is_none() {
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
    checked_string_net: bool,
    checked_cohomology_cocycles: bool,
    checked_cohomology_torus: bool,
    pub checked_gauge: Option<LeanCheck>,
    pub checked_boundaries: Vec<String>,
    pub checked_modular: Vec<String>,
    pub solved: Vec<(usize, Vec<SolveOutcome>)>,
    /// Each theorem's name with the pipeline's verdict, or why it could not run.
    pub theorems: Vec<(String, Result<weyl_lean::TheoremStatus, String>)>,
    /// Each operator theorem with what the pipeline found.
    pub operator_theorems: Vec<(String, OperatorStatus)>,
    pub budget_exceeded: Vec<(String, String)>,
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
    pub(crate) fn budget_exhausted(
        subject: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let mut results = ExactResults::default();
        results
            .budget_exceeded
            .push((subject.into(), reason.into()));
        Self {
            results,
            output: String::new(),
            lean: LeanCheck::unchecked(std::iter::empty::<String>()),
        }
    }

    pub fn output(&self) -> &str {
        &self.output
    }

    pub fn lean(&self) -> &LeanCheck {
        &self.lean
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.results.checked_symmetry |= other.results.checked_symmetry;
        self.results.checked_tensor |= other.results.checked_tensor;
        self.results.checked_string_net |= other.results.checked_string_net;
        self.results.checked_cohomology_cocycles |= other.results.checked_cohomology_cocycles;
        self.results.checked_cohomology_torus |= other.results.checked_cohomology_torus;
        if other.results.checked_gauge.is_some() {
            self.results.checked_gauge = other.results.checked_gauge;
        }
        self.results
            .checked_boundaries
            .extend(other.results.checked_boundaries);
        self.results
            .checked_modular
            .extend(other.results.checked_modular);
        self.results.solved.extend(other.results.solved);
        self.results.theorems.extend(other.results.theorems);
        self.results
            .operator_theorems
            .extend(other.results.operator_theorems);
        self.results
            .budget_exceeded
            .extend(other.results.budget_exceeded);
        self.results.diagnostics.extend(other.results.diagnostics);
        if self.results.diagnostics.iter().any(Diagnostic::is_error) {
            self.output.clear();
        } else {
            self.output.push_str(&other.output);
        }
        self.lean.proved.extend(other.lean.proved);
        self.lean.open.extend(other.lean.open);
    }

    /// Typed verification records for all exact-layer Lean checks, theorems, and diagnostics.
    pub fn verification_records(&self) -> Vec<weyl_types::verdict::VerificationRecord> {
        use std::collections::BTreeSet;
        use weyl_lean::prove::Outcome;
        use weyl_lean::{ClaimStatus, TheoremStatus};
        use weyl_types::verdict::{
            CounterexampleSummary, FailureKind, InconclusiveCause, VerdictOutcome,
            VerificationRecord, VerifierKind,
        };

        let mut records = Vec::new();
        let mut handled_open: BTreeSet<String> = BTreeSet::new();
        let mut refuted_operator_theorems: BTreeSet<&str> = BTreeSet::new();

        for proved in &self.lean.proved {
            records.push(VerificationRecord::pass(
                proved.clone(),
                VerifierKind::LeanExactCert,
                "lean.exact",
            ));
        }

        for (subject, reason) in &self.results.budget_exceeded {
            records.push(VerificationRecord::inconclusive(
                subject.clone(),
                VerifierKind::LeanExactCert,
                "exact.budget",
                InconclusiveCause::ResourceLimit,
                reason.clone(),
            ));
        }

        for (name, status) in &self.results.theorems {
            match status {
                Ok(TheoremStatus::Refuted(c)) => {
                    handled_open.insert(name.clone());
                    let desc = c.to_string();
                    records.push(
                        VerificationRecord::fail(
                            name.clone(),
                            VerifierKind::LeanTheorem,
                            "lean.theorem",
                            FailureKind::DerivationRefuted,
                            format!("theorem `{name}` refuted: {desc}"),
                        )
                        .with_counterexample(CounterexampleSummary::Summary { description: desc }),
                    );
                }
                Ok(TheoremStatus::TranslationMismatch(c)) => {
                    handled_open.insert(name.clone());
                    records.push(VerificationRecord::fail(
                        name.clone(),
                        VerifierKind::LeanTheorem,
                        "lean.theorem",
                        FailureKind::ContractViolated,
                        format!(
                            "Lean translation mismatch on {} ({}): {}",
                            c.group,
                            c.claim,
                            c.disagreement.as_deref().unwrap_or("")
                        ),
                    ));
                }
                Ok(TheoremStatus::Checked(claims)) => {
                    for (claim, status) in claims {
                        if let ClaimStatus::Unproved(r) = status {
                            let subject = format!("{name}.{claim}");
                            handled_open.insert(subject.clone());
                            match &r.outcome {
                                Outcome::Open { goals } => {
                                    records.push(VerificationRecord::inconclusive(
                                        subject,
                                        VerifierKind::LeanTheorem,
                                        "lean.theorem",
                                        InconclusiveCause::OpenObligation,
                                        format!("open goals: {goals}"),
                                    ));
                                }
                                Outcome::Rejected { reason } => {
                                    records.push(VerificationRecord::fail(
                                        subject,
                                        VerifierKind::LeanTheorem,
                                        "lean.theorem",
                                        FailureKind::LeanRejected,
                                        reason.clone(),
                                    ));
                                }
                                Outcome::Proved { .. } => continue,
                            }
                        }
                    }
                }
                Err(reason) => {
                    handled_open.insert(name.clone());
                    if reason.starts_with("not sent to Lean") {
                        records.push(VerificationRecord::inconclusive(
                            name.clone(),
                            VerifierKind::LeanTheorem,
                            "lean.theorem",
                            InconclusiveCause::OpenObligation,
                            reason.clone(),
                        ));
                    } else {
                        records.push(VerificationRecord::fail(
                            name.clone(),
                            VerifierKind::LeanTheorem,
                            "lean.theorem",
                            FailureKind::LeanRejected,
                            reason.clone(),
                        ));
                    }
                }
            }
        }
        for (name, status) in &self.results.operator_theorems {
            match status {
                OperatorStatus::Refuted(c) => {
                    handled_open.insert(name.clone());
                    refuted_operator_theorems.insert(name.as_str());
                    let desc = c.to_string();
                    records.push(
                        VerificationRecord::fail(
                            name.clone(),
                            VerifierKind::LeanTheorem,
                            "lean.theorem",
                            FailureKind::DerivationRefuted,
                            format!("operator theorem `{name}` refuted: {desc}"),
                        )
                        .with_counterexample(CounterexampleSummary::Summary { description: desc }),
                    );
                }
                OperatorStatus::TranslationMismatch(reason) => {
                    handled_open.insert(name.clone());
                    records.push(VerificationRecord::fail(
                        name.clone(),
                        VerifierKind::LeanTheorem,
                        "lean.theorem",
                        FailureKind::ContractViolated,
                        reason.clone(),
                    ));
                }
                OperatorStatus::Failed(reason) | OperatorStatus::NotTranslated(reason) => {
                    handled_open.insert(name.clone());
                    records.push(VerificationRecord::fail(
                        name.clone(),
                        VerifierKind::LeanTheorem,
                        "lean.theorem",
                        FailureKind::LeanRejected,
                        reason.clone(),
                    ));
                }
                OperatorStatus::Checked { proof, .. }
                    if !matches!(proof.outcome, Outcome::Proved { .. }) =>
                {
                    handled_open.insert(name.clone());
                    match &proof.outcome {
                        Outcome::Open { goals } => {
                            records.push(VerificationRecord::inconclusive(
                                name.clone(),
                                VerifierKind::LeanTheorem,
                                "lean.theorem",
                                InconclusiveCause::OpenObligation,
                                format!("open goals: {goals}"),
                            ));
                        }
                        Outcome::Rejected { reason } => {
                            records.push(VerificationRecord::fail(
                                name.clone(),
                                VerifierKind::LeanTheorem,
                                "lean.theorem",
                                FailureKind::LeanRejected,
                                reason.clone(),
                            ));
                        }
                        Outcome::Proved { .. } => unreachable!(),
                    }
                }
                OperatorStatus::NotSent | OperatorStatus::Checked { .. } => {}
            }
        }
        for open in &self.lean.open {
            if handled_open.contains(open) {
                continue;
            }
            records.push(VerificationRecord::inconclusive(
                open.clone(),
                VerifierKind::LeanExactCert,
                "lean.exact",
                InconclusiveCause::OpenObligation,
                open.clone(),
            ));
        }
        for diag in self.results.diagnostics.iter().filter(|d| d.is_error()) {
            // Avoid synthesizing a duplicate `LeanRejected` record for a finite-instance
            // counterexample or any error already captured by a typed theorem/cert record.
            if diag.code == DiagCode::E0303
                && refuted_operator_theorems
                    .iter()
                    .any(|name| diag.message.starts_with(&format!("theorem `{name}` is false:")))
            {
                continue;
            }
            if records.iter().any(|r| match &r.outcome {
                VerdictOutcome::Fail { message, .. } => message == &diag.message,
                VerdictOutcome::Inconclusive { reason, .. } => reason == &diag.message,
                VerdictOutcome::Pass => false,
            }) {
                continue;
            }
            let kind = match diag.code {
                DiagCode::E0374 | DiagCode::E0375 => FailureKind::ContractViolated,
                _ => FailureKind::LeanRejected,
            };
            records.push(
                VerificationRecord::fail(
                    diag.code.as_str(),
                    VerifierKind::LeanExactCert,
                    "lean.exact",
                    kind,
                    diag.message.clone(),
                )
                .with_hints(diag.notes.clone()),
            );
        }
        records
    }

    /// Overall verification standing summarized authoritatively from [`Self::verification_records`].
    /// Open proof goals (`Inconclusive`) report `"inconclusive"`, never `"failed"`.
    pub fn verification(&self) -> &'static str {
        weyl_types::verdict::VerificationStatus::summarize(&self.verification_records()).as_str()
    }

    /// Whether nothing failed: every solve ran and no theorem was refuted or rejected.
    pub fn ok(&self) -> bool {
        !self.diagnostics.iter().any(Diagnostic::is_error)
            && self
                .operator_theorems
                .iter()
                .all(|(_, status)| match status {
                    OperatorStatus::NotSent => true,
                    OperatorStatus::Checked { proof, .. } => matches!(
                        proof.outcome,
                        weyl_lean::prove::Outcome::Proved { .. }
                            | weyl_lean::prove::Outcome::Open { .. }
                    ),
                    _ => false,
                })
            && self.theorems.iter().all(|(_, status)| match status {
                Ok(weyl_lean::TheoremStatus::Checked(claims)) => claims.iter().all(|(_, s)| {
                    !matches!(
                        s,
                        weyl_lean::ClaimStatus::Unproved(r)
                            if !matches!(r.outcome, weyl_lean::prove::Outcome::Open { .. })
                    )
                }),
                Err(reason) if reason.starts_with("not sent to Lean") => true,
                _ => false,
            })
    }
}

/// Run the exact-layer statements. With `lean` false, theorems go through `falsify` only.
pub fn execute(program: &ExactProgram, lean: bool) -> ExactReport {
    execute_with_deadline(program, lean, None)
}

/// Execute only a single exact model family (`Cohomology`, `Gauge`, `StringNet`, or `Tensor`).
pub fn execute_kind(program: &ExactProgram, kind: ExactSystemKind, verify: bool) -> ExactReport {
    execute_kind_with_deadline(program, kind, verify, None)
}

pub(super) fn deadline_exceeded(deadline: Option<std::time::Instant>) -> bool {
    deadline.is_some_and(|d| std::time::Instant::now() >= d)
}

pub(crate) fn execute_with_deadline(
    program: &ExactProgram,
    lean: bool,
    deadline: Option<std::time::Instant>,
) -> ExactReport {
    let mut results = ExactResults::default();
    certify::run(program, deadline, &mut results);
    if results.budget_exceeded.is_empty() {
        solve::run(program, deadline, &mut results);
    }
    if results.budget_exceeded.is_empty() {
        let has_theorems = !program.theorems.is_empty()
            || program.gauge().is_some_and(|g| !g.theorems.is_empty());
        if has_theorems && deadline_exceeded(deadline) {
            results.budget_exceeded.push((
                "exact.theorems".into(),
                "session budget deadline exceeded before exact proof search".into(),
            ));
        } else {
            proof::run(program, lean, deadline, &mut results);
        }
    }
    let output = report::render(program, &results);
    let mut lean = report::evidence(program, &results);
    if !results.checked_string_net
        && let Some(net) = &program.string_net
    {
        let label = format!("string-net contractions of {}", net.model_name);
        lean.proved.retain(|p| p != &label);
    }
    if !results.checked_cohomology_cocycles {
        lean.proved
            .retain(|p| p != "cocycle equations and supplied cohomology witnesses");
    }
    if !results.checked_cohomology_torus {
        lean.proved
            .retain(|p| p != "twisted string-net contractions");
    }
    ExactReport {
        results,
        output,
        lean,
    }
}

pub(crate) fn execute_kind_with_deadline(
    program: &ExactProgram,
    kind: ExactSystemKind,
    verify: bool,
    deadline: Option<std::time::Instant>,
) -> ExactReport {
    let scoped = program.for_kind(kind);
    execute_with_deadline(&scoped, verify, deadline)
}

pub(crate) fn execute_statements_with_deadline(
    program: &ExactProgram,
    lean: bool,
    deadline: Option<std::time::Instant>,
) -> ExactReport {
    let scoped = program.statements_only();
    execute_with_deadline(&scoped, lean, deadline)
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use weyl_types::verdict::{InconclusiveCause, VerdictOutcome, VerifierKind};

    #[test]
    fn expired_deadline_short_circuits_exact_certify_and_solve_without_false_pass() {
        let sn_src = include_str!("../../../examples/fibonacci_string_net.weyl");
        let sn_checked =
            crate::driver::CompileSession::from_source("fibonacci_string_net.weyl", sn_src).check();
        assert!(!sn_checked.has_errors(), "{:?}", sn_checked.diagnostics);
        assert!(sn_checked.exact.string_net.is_some());

        let expired = Some(std::time::Instant::now());
        let report = execute_with_deadline(&sn_checked.exact, true, expired);
        assert!(
            !report.budget_exceeded.is_empty(),
            "expired deadline must record budget_exceeded"
        );
        assert!(
            report.lean().proved.is_empty(),
            "expired deadline must not falsely certify exact models: {:?}",
            report.lean().proved
        );
        let records = report.verification_records();
        assert!(
            records.iter().any(|r| {
                r.verifier == VerifierKind::LeanExactCert
                    && r.oracle_name == "exact.budget"
                    && matches!(
                        r.outcome,
                        VerdictOutcome::Inconclusive {
                            cause: InconclusiveCause::ResourceLimit,
                            ..
                        }
                    )
            }),
            "expected typed ResourceLimit verification record: {records:?}"
        );
        assert!(
            !records.iter().any(|r| r.outcome.is_pass()),
            "expired deadline must emit zero Pass records: {records:?}"
        );
        assert_eq!(report.verification(), "inconclusive");

        let solve_src = include_str!("../../../examples/ribbon_composition.weyl");
        let solve_checked =
            crate::driver::CompileSession::from_source("ribbon_composition.weyl", solve_src)
                .check();
        assert!(
            !solve_checked.has_errors(),
            "{:?}",
            solve_checked.diagnostics
        );
        assert!(!solve_checked.exact.solves.is_empty());

        let stmt_report = execute_statements_with_deadline(&solve_checked.exact, false, expired);
        assert!(
            !stmt_report.budget_exceeded.is_empty(),
            "expired deadline must record solve budget_exceeded"
        );
        assert!(
            stmt_report.solved.is_empty(),
            "solve must not run once deadline is already exceeded"
        );
        let stmt_records = stmt_report.verification_records();
        assert!(
            stmt_records.iter().any(|r| {
                r.verifier == VerifierKind::LeanExactCert
                    && r.oracle_name == "exact.budget"
                    && matches!(
                        r.outcome,
                        VerdictOutcome::Inconclusive {
                            cause: InconclusiveCause::ResourceLimit,
                            ..
                        }
                    )
            }),
            "expected ResourceLimit record from solve budget check: {stmt_records:?}"
        );
        assert!(
            !stmt_records.iter().any(|r| r.outcome.is_pass()),
            "expired solve deadline must emit zero Pass records: {stmt_records:?}"
        );
        assert_eq!(stmt_report.verification(), "inconclusive");
    }
}
