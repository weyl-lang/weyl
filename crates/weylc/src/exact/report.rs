use super::{ExactProgram, ExactReport, OperatorStatus};
use weyl_syntax::Diagnostic;

/// A readable account of a report.
pub fn render(program: &ExactProgram, report: &ExactReport) -> String {
    use std::fmt::Write as _;
    use weyl_lean::prove::Outcome;
    use weyl_lean::{ClaimStatus, TheoremStatus};
    if report.diagnostics.iter().any(Diagnostic::is_error) {
        return String::new();
    }
    let mut out = crate::gauge_model::render(&program.gauge);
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
    out.push_str(&crate::tensor_model::render(&program.tensor));
    out.push_str(&crate::string_net_model::render(&program.string_net));
    out.push_str(&weyl_models::cohomology_model::render(&program.cohomology));
    if report.checked_symmetry {
        for name in program.cohomology.spts.keys() {
            let _ = writeln!(
                out,
                "  {name}: Lean checked commuting Hermitian projectors, GSD = 1, unitary bulk symmetry and [U_g, H] = 0"
            );
        }
        for name in program.cohomology.edge_actions.keys() {
            let _ = writeln!(out, "  {name}: Lean checked a unitary edge representation");
        }
    }
    for ((name, found), theorem) in report.operator_theorems.iter().zip(&program.gauge.theorems) {
        let instances = if theorem.falsify.is_empty() {
            "any instance (none named)".to_string()
        } else {
            theorem.falsify.join(", ")
        };
        let group = &program.gauge.names.group;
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
