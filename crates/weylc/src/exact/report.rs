use super::{ExactProgram, ExactResults, OperatorStatus};
use weyl_syntax::Diagnostic;

/// A readable account of a report.
pub(super) fn render(program: &ExactProgram, report: &ExactResults) -> String {
    use std::fmt::Write as _;
    use weyl_lean::prove::Outcome;
    use weyl_lean::{ClaimStatus, TheoremStatus};
    if report.diagnostics.iter().any(Diagnostic::is_error) {
        return String::new();
    }
    let mut out = program
        .gauge()
        .map(|gauge| crate::gauge_model::render(gauge))
        .unwrap_or_default();
    if let Some(checked) = &report.checked_gauge {
        for claim in &checked.proved {
            let _ = writeln!(out, "  Lean checked {claim}");
        }
    }
    for name in &report.checked_modular {
        let _ = writeln!(
            out,
            "  Lean checked modular and fusion relations for {name}"
        );
    }
    for name in &report.checked_boundaries {
        let _ = writeln!(
            out,
            "  Lean checked vacuum multiplicity, dimension, SK = K and TK = K for subgroup boundaries of {name}, including character orthogonality and the fixed-coset formula for each subgroup"
        );
    }
    if let Some(tensor) = &program.tensor {
        out.push_str(&crate::tensor_model::render(tensor));
    }
    if let Some(net) = &program.string_net {
        out.push_str(&crate::string_net_model::render(net));
    }
    if let Some(cohomology) = &program.cohomology {
        out.push_str(&weyl_models::cohomology_model::render(cohomology));
        if report.checked_symmetry {
            for name in cohomology.spts.keys() {
                let _ = writeln!(
                    out,
                    "  {name}: Lean checked commuting Hermitian projectors, GSD = 1, unitary bulk symmetry and [U_g, H] = 0"
                );
            }
            for name in cohomology.edge_actions.keys() {
                let _ = writeln!(out, "  {name}: Lean checked a unitary edge representation");
            }
        }
    }
    if let Some(gauge) = program.gauge() {
        for ((name, found), theorem) in report.operator_theorems.iter().zip(&gauge.theorems) {
            let instances = if theorem.falsify.is_empty() {
                "any instance (none named)".to_string()
            } else {
                theorem.falsify.join(", ")
            };
            let group = &gauge.names.group;
            let _ = writeln!(out, "theorem {name}: `{}`", theorem.text);
            let _ = match found {
                OperatorStatus::Refuted(counterexample) => {
                    writeln!(out, "  REFUTED on {counterexample}")
                }
                OperatorStatus::Failed(reason) => writeln!(out, "  not checked: {reason}"),
                OperatorStatus::NotSent => {
                    writeln!(
                        out,
                        "  no counterexample on {instances}; not sent to Lean; NOT proved for every {group}"
                    )
                }
                OperatorStatus::NotTranslated(reason) => writeln!(
                    out,
                    "  no counterexample on {instances}; NOT proved for every {group}: no Lean translation ({reason})"
                ),
                OperatorStatus::TranslationMismatch(reason) => {
                    writeln!(
                        out,
                        "  the Lean translation disagrees with the kernel {reason}; nothing was proved"
                    )
                }
                OperatorStatus::Checked { compared, proof } => {
                    let _ = writeln!(out, "  no counterexample on {instances}");
                    let _ = writeln!(
                        out,
                        "  Lean agrees with the kernel on: {}",
                        if compared.is_empty() {
                            "(nothing)".to_string()
                        } else {
                            compared.join(", ")
                        }
                    );
                    match &proof.outcome {
                        weyl_lean::prove::Outcome::Proved { axioms, .. } => writeln!(
                            out,
                            "  proved for every {group} by Lean's kernel ({} tactics, policy {}; axioms: {})",
                            proof.tactics.len(),
                            proof.policy,
                            axioms.join(", ")
                        ),
                        weyl_lean::prove::Outcome::Open { goals } => {
                            writeln!(
                                out,
                                "  NOT proved for every {group}; remaining goals:\n{goals}"
                            )
                        }
                        weyl_lean::prove::Outcome::Rejected { reason } => {
                            writeln!(out, "  NOT proved for every {group}; rejected: {reason}")
                        }
                    }
                }
            };
        }
    }
    for (index, outcomes) in &report.solved {
        let stmt = &program.solves[*index];
        for o in outcomes {
            let _ = write!(
                out,
                "solve for {} on {} = {}",
                stmt.unknown, stmt.group, o.instance
            );
            for (name, elements) in &o.subgroups {
                let _ = write!(out, ", {name} = {elements:?}");
            }
            let _ = writeln!(
                out,
                ": Ribbon({}, {}), {} unknowns, {} after linear elimination",
                stmt.group, stmt.product, o.unknowns, o.free_unknowns
            );
            let modulo = stmt
                .modulo
                .as_ref()
                .map_or(String::new(), |k| format!(" modulo {k}"));
            let _ = writeln!(
                out,
                "  {} solution(s) in {} orbit(s){modulo}; {}",
                o.solutions.len(),
                o.orbits.len(),
                if o.lean_exhaustive {
                    "complete for the stated equations".to_string()
                } else if o.complete && o.unresolved == 0 {
                    "Rust reports a complete point set".to_string()
                } else if o.complete && o.irreducible {
                    format!(
                        "Rust reports a complete decomposition with {} further irreducible component(s) beyond the points over Q(ζ)",
                        o.unresolved
                    )
                } else if o.complete {
                    format!(
                        "{} further part(s) are not points over Q(ζ), not all proved irreducible",
                        o.unresolved
                    )
                } else {
                    "the search is NOT complete".to_string()
                }
            );
            if !o.solutions.is_empty() {
                let _ = writeln!(out, "  Lean checked every listed point by substitution.");
            }
            for (orbit, known) in o.orbits.iter().zip(&o.known) {
                let label = match known {
                    Some((subgroup, class)) if class.iter().all(|k| *k == 0) => {
                        format!("matches A_H for H = {subgroup:?}")
                    }
                    Some((subgroup, class)) => {
                        format!("matches A_H^μ for H = {subgroup:?}, [μ] = {class:?}")
                    }
                    None => "no matching boundary identified".to_string(),
                };
                let _ = writeln!(out, "    orbit of {}: {label}", orbit.len());
                if known.is_none() {
                    let element = &o.solutions[orbit[0]];
                    let _ = write!(out, "      representative: {}", stmt.unknown);
                    if element.is_zero() {
                        let _ = write!(out, " = 0");
                    }
                    for (g, h, c) in element.terms() {
                        let _ = write!(out, " [{g},{h}]={c}");
                    }
                    out.push('\n');
                }
            }
            let acting = if stmt.modulo.is_some() {
                "acting elements"
            } else {
                "acting element"
            };
            for family in &o.families {
                let induced = if family.effective == 1 {
                    "each fixing it point by point".to_string()
                } else {
                    let loci: Vec<String> = family
                        .fixed
                        .iter()
                        .map(|d| d.map_or_else(|| "none".to_string(), |d| format!("dim {d}")))
                        .collect();
                    format!(
                        "{} fixing it point by point; the rest act as a group of order {}, \
                         with fixed points {}",
                        family.kernel,
                        family.effective,
                        loci.join(", ")
                    )
                };
                let _ = writeln!(
                    out,
                    "    component (orbit {}): {}; mapped to itself by {} {acting}, {induced}",
                    family.orbit, family.description, family.stabilizer,
                );
            }
            for note in &o.notes {
                let _ = writeln!(out, "  note: {note}");
            }
        }
    }
    for (name, status) in &report.theorems {
        match status {
            Ok(TheoremStatus::Refuted(c)) => {
                let _ = writeln!(out, "theorem {name}: REFUTED: {c}");
            }
            Ok(TheoremStatus::TranslationMismatch(c)) => {
                let _ = writeln!(
                    out,
                    "theorem {name}: the Lean translation disagrees with the kernel on {} (claim {}): {}",
                    c.group,
                    c.claim,
                    c.disagreement.as_deref().unwrap_or("")
                );
            }
            Ok(TheoremStatus::Checked(claims)) => {
                let _ = writeln!(
                    out,
                    "theorem {name}: no counterexample; Lean agrees with the kernel on the instances"
                );
                for (claim, status) in claims {
                    let _ = match status {
                        ClaimStatus::Proved(r) => match &r.outcome {
                            Outcome::Proved { axioms, .. } => {
                                writeln!(
                                    out,
                                    "  {claim}: proved by Lean's kernel (axioms: {})",
                                    axioms.join(", ")
                                )
                            }
                            _ => unreachable!("a proved claim has a proved outcome"),
                        },
                        ClaimStatus::Unproved(r) => match &r.outcome {
                            Outcome::Open { goals } => {
                                writeln!(out, "  {claim}: NOT proved; remaining goals:\n{goals}")
                            }
                            Outcome::Rejected { reason } => {
                                writeln!(out, "  {claim}: NOT proved; rejected: {reason}")
                            }
                            Outcome::Proved { .. } => {
                                unreachable!("an unproved claim has no proof")
                            }
                        },
                        ClaimStatus::Assumed { cite } => {
                            writeln!(
                                out,
                                "  {claim}: ASSUMED by citation \"{cite}\" (an unproved hypothesis)"
                            )
                        }
                    };
                }
            }
            Err(reason) => {
                let _ = writeln!(out, "theorem {name}: not checked: {reason}");
            }
        }
    }
    out
}

/// Collect only checks performed on this execution. Finite counterexample
/// search, a solver's own completeness flag and citations cannot close goals.
pub(super) fn evidence(program: &ExactProgram, results: &ExactResults) -> weyl_core::LeanCheck {
    use weyl_lean::{ClaimStatus, TheoremStatus, prove::Outcome};
    let mut lean = weyl_core::LeanCheck::unchecked(std::iter::empty::<String>());
    for (name, status) in &results.theorems {
        match status {
            Ok(TheoremStatus::Checked(claims)) if !claims.is_empty() => {
                for (claim, found) in claims {
                    let id = format!("{name}.{claim}");
                    match found {
                        ClaimStatus::Proved(_) => lean.proved.push(id),
                        ClaimStatus::Assumed { cite } => {
                            lean.open.push(format!("{id} assumed by citation {cite:?}"))
                        }
                        ClaimStatus::Unproved(_) => lean.open.push(id),
                    }
                }
            }
            _ => lean.open.push(name.clone()),
        }
    }
    for (name, status) in &results.operator_theorems {
        if matches!(status, OperatorStatus::Checked { proof, .. } if matches!(proof.outcome, Outcome::Proved { .. }))
        {
            lean.proved.push(name.clone());
        } else {
            lean.open.push(name.clone());
        }
    }
    for (index, outcomes) in &results.solved {
        let stmt = &program.solves[*index];
        if outcomes.is_empty() {
            lean.open
                .push(format!("instances of solve for {}", stmt.unknown));
        }
        for outcome in outcomes {
            let target = format!(
                "{} on {} {:?}",
                stmt.unknown, outcome.instance, outcome.subgroups
            );
            if !outcome.solutions.is_empty() {
                lean.proved
                    .push(format!("substitution of each listed point for {target}"));
            }
            let completeness = format!("exhaustiveness of solve for {target}");
            if outcome.lean_exhaustive {
                lean.proved.push(completeness);
            } else {
                lean.open.push(completeness);
            }
        }
    }
    for name in &results.checked_modular {
        let is_product = program.cohomology.as_ref().is_some_and(|c| {
            matches!(
                c.orders.get(name),
                Some(weyl_models::modular_order::ModularOrder::Product { .. })
            )
        });
        if is_product {
            lean.proved.push(format!(
                "factor modular/fusion data and Deligne product rank of {name}"
            ));
        } else {
            lean.proved
                .push(format!("modular and fusion relations of {name}"));
        }
    }
    for name in &results.checked_boundaries {
        lean.proved.push(format!(
            "subgroup character and Lagrangian identities of {name}"
        ));
    }
    if let Some(gauge) = &results.checked_gauge {
        lean.proved.extend_from_slice(&gauge.proved);
        lean.open.extend_from_slice(&gauge.open);
    } else if let Some(gauge) = program.gauge() {
        lean.open
            .extend(gauge.claims.iter().map(|(_, c)| c.text.clone()));
    }
    if !results.diagnostics.iter().any(Diagnostic::is_error) {
        if let Some(c) = &program.cohomology {
            if !c.cocycles.is_empty() || !c.witnesses.is_empty() {
                lean.proved
                    .push("cocycle equations and supplied cohomology witnesses".into());
            }
            if !c.torus_equations.is_empty() {
                lean.proved.push("twisted string-net contractions".into());
            }
            if results.checked_symmetry {
                for name in c.spts.keys() {
                    lean.proved.push(format!(
                        "projectors, ground-state dimension and unitary symmetry of {name}"
                    ));
                }
                for name in c.edge_actions.keys() {
                    lean.proved
                        .push(format!("unitary edge representation {name}"));
                }
            }
        }
        if let Some(net) = &program.string_net
            && net.report.is_some()
        {
            lean.proved
                .push(format!("string-net contractions of {}", net.model_name));
        }
        if let Some(tensor) = &program.tensor {
            lean.open.extend_from_slice(&tensor.obligations.open);
            let target = "tensor model contractions and finite invariants".to_owned();
            if results.checked_tensor {
                lean.proved.push(target);
            } else {
                lean.open.push(target);
            }
        }
    }
    lean
}
