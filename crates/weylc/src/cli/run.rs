use std::path::PathBuf;
use std::process::ExitCode;

use weylc::{CompileSession, PipelineReport};

use super::expansion_plan;

pub struct RunArgs {
    pub rule_priority: Option<PathBuf>,
    pub file: PathBuf,
    pub hide_effective: bool,
    pub hide_observables: bool,
    pub json: bool,
    pub order: Option<u32>,
    pub wall_minutes: Option<u64>,
}

pub fn execute(args: RunArgs) -> anyhow::Result<ExitCode> {
    let mut session = CompileSession::from_file(&args.file)?;
    if let Some(path) = args.rule_priority {
        session.rule_priority = serde_json::from_slice(&std::fs::read(path)?)?;
    }
    let checked = session.check();
    let diagnostics = |ds: &[weyl_syntax::Diagnostic]| {
        ds.iter()
            .map(|d| d.to_json(&session.sources))
            .collect::<Vec<_>>()
    };
    if !args.json && !checked.has_errors() && !checked.diagnostics.is_empty() {
        eprint!("{}", session.render_diagnostics(&checked.diagnostics));
    }
    let plan = expansion_plan(args.order);
    let mut budget = weyl_mcp::SessionBudget::default();
    if let Some(m) = args.wall_minutes {
        budget.wall_minutes = m;
    }
    let verified = session.run_verified(
        checked,
        weylc::driver::VerifiedRunOptions {
            run_id: "r-000001",
            overrides: &plan,
            budget,
            sir: None,
            targets: &[],
            previous: None,
            verify_lean: true,
        },
    );
    let exact_ok = verified.exact.as_ref().is_none_or(|r| r.ok());
    let exact_verification = verified.exact_verification.as_str();
    let mut exact = None;
    if let Some(report) = &verified.exact {
        let output = report.output();
        if args.json {
            exact = Some(serde_json::json!({
                "ok": exact_ok,
                "verification": exact_verification,
                "lean": report.lean(),
                "output": output,
                "diagnostics": diagnostics(&report.diagnostics),
            }));
        } else {
            print!("{output}");
            if !report.lean().open.is_empty() {
                println!("  {}. Open obligations include", report.lean());
                for obligation in &report.lean().open {
                    println!("    {obligation}");
                }
            }
            if !report.diagnostics.is_empty() {
                eprint!("{}", session.render_diagnostics(&report.diagnostics));
            }
        }
        if verified.exact_pure {
            use weyl_types::verdict::VerificationStatus;
            let (status, ok, exit) = match verified.verification {
                VerificationStatus::Fail => ("failed", false, ExitCode::FAILURE),
                VerificationStatus::Inconclusive => ("inconclusive", false, ExitCode::from(2)),
                VerificationStatus::Pass | VerificationStatus::NotRequested => {
                    ("completed", true, ExitCode::SUCCESS)
                }
            };
            if args.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": ok,
                        "status": status,
                        "verification": verified.verification.as_str(),
                        "verifications": verified.verifications,
                        "pending": [],
                        "exact": exact,
                        "pipeline": null,
                        "diagnostics": diagnostics(&verified.frontend_diagnostics),
                    })
                );
            }
            return Ok(exit);
        }
    }
    match verified.pipeline {
        Ok(report) => {
            let status = if verified.verification == weyl_types::verdict::VerificationStatus::Fail {
                "failed"
            } else {
                report.status()
            };
            let ok = status == "completed";
            if args.json {
                let pipeline = serde_json::to_value(&report)?;
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": ok,
                        "status": status,
                        "verification": verified.verification.as_str(),
                        "verifications": verified.verifications,
                        "pending": report.pending().collect::<Vec<_>>(),
                        "exact": exact,
                        "pipeline": pipeline,
                        "diagnostics": diagnostics(&verified.frontend_diagnostics),
                    })
                );
            } else {
                print_report(
                    &report,
                    args.hide_effective,
                    args.hide_observables,
                    ok,
                    status,
                );
            }
            Ok(if ok {
                ExitCode::SUCCESS
            } else if status != "failed" {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            })
        }
        Err((diags, partial)) => {
            if args.json {
                let mut all = diagnostics(&diags);
                if verified.frontend_ok {
                    all.extend(diagnostics(&verified.frontend_diagnostics));
                }
                let pipeline = match partial {
                    Some(report) => serde_json::to_value(&*report)?,
                    None => serde_json::Value::Null,
                };
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": false,
                        "status": "failed",
                        "verification": verified.verification.as_str(),
                        "verifications": verified.verifications,
                        "pending": [],
                        "exact": exact,
                        "pipeline": pipeline,
                        "diagnostics": all,
                    })
                );
            } else {
                eprint!("{}", session.render_diagnostics(&diags));
            }
            Ok(ExitCode::FAILURE)
        }
    }
}

fn print_report(
    report: &PipelineReport,
    hide_effective: bool,
    hide_observables: bool,
    ok: bool,
    status: &str,
) {
    println!("model: {}", report.sir.name);
    println!(
        "sir: {} term template(s), {} derive node(s)",
        report.sir.terms.len(),
        report.graph.nodes.len()
    );
    // Unresolved branches are absent from the rational series table, so
    // their diagnostics must also be visible in the plain-text report.
    for message in &report.band_diagnostics {
        println!("dispersion: {message}");
    }
    for s in &report.series {
        if let Some(text) = s.kernel.format_series() {
            if let Some(slice) = &s.slice {
                println!("{} @ {} = {text}", s.name, slice.point);
                let orders = slice
                    .coefficient_errors
                    .iter()
                    .enumerate()
                    .map(|(i, e)| format!("{i} → {}", e.trunc))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("  coefficient remainders by degree: {orders}");
            } else if !s.fixed.is_empty()
                && matches!(s.kernel, weyl_tir::TirKernel::SeriesTable { .. })
            {
                let label = s
                    .fixed
                    .iter()
                    .map(|(n, v)| format!("{n} = {v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("{} @ {label} = {text}", s.name);
            } else {
                println!("{} = {text}", s.name);
            }
            for interval in &s.coefficient_coverage {
                println!(
                    "  direct coefficient check [{}..={}], truncated at {}: {:?}",
                    interval.from, interval.through, interval.truncated_at, interval.verdict
                );
            }
        }
    }
    for f in &report.sir.fermi {
        if let Some(lattice) = *f.lattice() {
            let sites = lattice.dims.0 * lattice.dims.1 * lattice.per_cell;
            let per_site = |n: usize| n as u32 / sites.max(1);
            println!(
                "lattice [{}]: {} fermion mode(s), {} boson mode(s), {} spin(s) per site, perturbation in ({}); linked clusters on a periodic box of {}×{} cells",
                f.name(),
                per_site(f.modes().len()),
                per_site(f.bose_modes().len()),
                per_site(f.spins().len()),
                f.vars().join(", "),
                lattice.dims.0,
                lattice.dims.1
            );
            continue;
        }
        println!(
            "cluster [{}]: {} fermion mode(s), {} boson mode(s), {} spin(s), perturbation in ({})",
            f.name(),
            f.modes().len(),
            f.bose_modes().len(),
            f.spins().len(),
            f.vars().join(", ")
        );
    }
    if !hide_observables {
        for (name, model) in &report.spin_manifolds {
            println!(
                "{name} from {} at N={}, order {}: {} states, {} SU(2) matrix units",
                model.source,
                model.particles,
                model.order,
                model.dimension,
                model.invariant_dimension
            );
            for (j, ladders) in &model.basis {
                let norms = model.metric[j]
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("  2S={j}: {} copies, metric diag({norms})", ladders.len());
            }
            if !model.parameters.is_empty() {
                for (p, v) in model.parameters.iter().zip(&model.reference) {
                    println!("  reference {p} = {v}");
                }
                for form in &model.nonzero {
                    println!(
                        "  requires {} ≠ 0",
                        form.format_with_vars(&model.parameters)
                    );
                }
                for gap in &model.gaps {
                    println!("  requires {} > 0", gap.format_with_vars(&model.parameters));
                }
            }
            println!("  powers in ({})", model.variables.join(", "));
            for term in &model.terms {
                if let Some(cs) = &term.dot_powers {
                    let values = cs
                        .iter()
                        .map(|v| v.format_with_vars(&model.parameters))
                        .collect::<Vec<_>>();
                    println!(
                        "  powers {:?}, coefficients of (S₁·S₂)^k: [{}]",
                        term.exponent,
                        values.join(", ")
                    );
                } else {
                    for (j, block) in &term.blocks {
                        for (row, coeffs) in block.iter().enumerate() {
                            let values = coeffs
                                .iter()
                                .map(|v| v.format_with_vars(&model.parameters))
                                .collect::<Vec<_>>();
                            println!(
                                "  powers {:?}, 2S={j}, row {row}: [{}]",
                                term.exponent,
                                values.join(", ")
                            );
                        }
                    }
                }
            }
        }
        for (name, value) in &report.symbolic_observables {
            println!(
                "{name} = {} (exact coefficient)",
                value.data.format_with_vars(&value.h0_params)
            );
        }
    }
    for eff in &report.effective {
        if !hide_observables
            && !report
                .spin_manifolds
                .values()
                .any(|m| &m.source == eff.name())
            && let Some(exchange) = report.spin_exchange.get(eff.name())
        {
            use weylc::sw_exchange::Exchange;
            match exchange {
                Exchange::Resolved { energy, terms } => {
                    println!(
                        "{} at N=4, spin 1 × 1 through order {}: C + J X + B X², X = S₁·S₂",
                        eff.name(),
                        eff.order()
                    );
                    println!("  1: C={energy}, J=0, B=0");
                    for term in terms {
                        println!(
                            "  {}: C={}, J={}, B={}",
                            eff.format_monomial(&term.exponent),
                            term.constant,
                            term.bilinear,
                            term.biquadratic
                        );
                    }
                }
                Exchange::Unavailable { reason } => {
                    println!("{}: spin-1 exchange unavailable: {reason}", eff.name())
                }
            }
        }
        if hide_effective {
            continue;
        }
        if eff.cell().is_some() {
            println!(
                "{} = H₀ + Σ over lattice translations of … through total order {}:",
                eff.name(),
                eff.order()
            );
        } else {
            println!(
                "{} = H₀ + … through total order {}:",
                eff.name(),
                eff.order()
            );
        }
        print!("{}", weylc::sw_pass::format_effective(eff));
    }
    for e in &report.estimates {
        match &e.agreed_rational {
            Some(rational) => println!(
                "{} ≈ {rational} (all {} distinct approximant(s) agree on this rational value; \
                 agreement is not an error bound; {})",
                e.name, e.family_size, e.err
            ),
            None => println!(
                "{} ≈ {:.6}, approximant spread {:.1e} over {} approximants (a diagnostic, not an error bound; {})",
                e.name, e.value, e.spread, e.family_size, e.err
            ),
        }
    }
    for c in &report.critical {
        let family = match &c.outcome {
            Ok(est) => format!(
                "{} approximant(s), {} rejected",
                est.family.len(),
                est.rejected.len()
            ),
            Err(why) => format!("no estimate: {why}"),
        };
        let check = c.stage_a_orders.map_or_else(String::new, |n| {
            format!(
                "; equals the Stage A series exactly through {}^{}",
                c.var,
                n.saturating_sub(1)
            )
        });
        println!(
            "slice of {} at {}: {} coefficient(s) in {}, {family}; slice tag {}{check}",
            c.source,
            c.point_label(),
            c.coeffs.len(),
            c.var,
            c.err
        );
    }
    for (oracle, verdict) in &report.verdicts {
        if oracle == "oracle.free_fermion"
            && verdict.is_pass()
            && report.series.iter().any(|s| s.slice.is_some())
        {
            println!("The free-fermion comparison covers the zero-coupling reference only.");
        }
        if oracle == "oracle.ed" && verdict.is_pass() {
            println!("ED agreement covers finite-size residuals on the sampled parameter rays.");
        }
        if oracle == "oracle.sw_spectrum" && verdict.is_pass() {
            println!(
                "SW checks cover modular trace identities and splitting moments on the sampled parameter rays and H₀ manifolds."
            );
        }
        println!("verdict [{oracle}]: {verdict:?}");
    }
    for (name, value) in report.observables.iter().filter(|_| !hide_observables) {
        println!("{name} = {value} (exact coefficient)");
    }
    for error in &report.spectral_errors {
        println!(
            "ED [{}] at {} = {}: max spectral error {:.6e} ({} low-energy levels), Jacobi residual {:.3e}",
            error.target,
            error.parameter,
            error.value,
            error.max_error,
            error.levels,
            error.solver_residual
        );
        if let Some(order) = error.observed_order {
            println!("  observed remainder order: {order:.3}");
        }
    }
    for comparison in &report.data_comparisons {
        println!("data: {}", comparison.summary());
        for s in &comparison.suspected_assumptions {
            println!("  suspect [{}] {}: {}", s.priority, s.name, s.rationale);
        }
    }
    for comparison in &report.model_comparisons {
        println!("models: {}", comparison.summary());
    }
    for inference in &report.inferences {
        println!("estimate: {}", inference.summary());
    }
    let print_check = |check: &weyl_core::LeanCheck| {
        if !check.proved.is_empty() {
            println!("  Lean checked: {}", check.proved.join("; "));
        }
        if !check.open.is_empty() {
            println!("  open: {}", check.open.join("; "));
        }
    };
    if let Some(check) = &report.realization_lean {
        println!("realize relations and strict diagram maps: {check}");
        print_check(check);
    }
    if let Some(check) = &report.fusion_laws_lean {
        println!("fusion theory laws: {check}");
        print_check(check);
    }
    for trace in &report.core_derivations {
        let grade = if trace.final_grade.is_exact() {
            "exact".to_string()
        } else {
            trace.final_grade.to_string()
        };
        println!(
            "derive {} [{}]: {} => {} ({} step(s), grade: {grade}, {})",
            trace.name,
            trace.theory,
            weyl_core::format_term(&trace.start, weyl_core::FormatStyle::Ascii),
            weyl_core::format_term(&trace.result, weyl_core::FormatStyle::Ascii),
            trace.steps.len(),
            trace.lean
        );
        print_check(&trace.lean);
    }
    for analysis in &report.symtft_analyses {
        let sym_kind = if analysis.non_invertible {
            "non-invertible"
        } else {
            "invertible"
        };
        println!(
            "symtft {} ({} -> {}, {}): {} [{}, {sym_kind}, {}] — {}",
            analysis.transform,
            analysis.bulk_theory,
            analysis.target_theory,
            analysis.kind,
            if analysis.admissible {
                "ADMISSIBLE"
            } else if analysis.undetermined {
                "UNDETERMINED"
            } else {
                "OBSTRUCTED"
            },
            analysis.boundary_category,
            analysis.lean,
            analysis.detail
        );
        if !analysis.boundary_simples.is_empty() {
            println!(
                "  boundary simples: {}",
                analysis.boundary_simples.join(", ")
            );
        }
        if !analysis.branching_map.is_empty() {
            println!("  branching: {}", analysis.branching_map.join("; "));
        }
        print_check(&analysis.lean);
    }
    print!("{}", weylc::budget::format_budget(&report.budget));
    for step in &report.next_steps {
        println!("next: {step}");
    }
    for rec in report.pending() {
        for hint in &rec.hints {
            println!("pending [{}]: {hint}", rec.node);
        }
    }
    if !ok {
        println!("run status: {status}");
    }
}

#[cfg(test)]
mod tests {
    use weylc::driver::combined_verification;

    #[test]
    fn proof_status_requires_all_requested_layers() {
        for a in ["not_requested", "pass", "inconclusive", "failed"] {
            assert_eq!(combined_verification(a, "not_requested"), a);
            assert_eq!(combined_verification("not_requested", a), a);
            assert_eq!(combined_verification(a, "failed"), "failed");
            assert_eq!(combined_verification("failed", a), "failed");
        }
        assert_eq!(
            combined_verification("inconclusive", "pass"),
            "inconclusive"
        );
        assert_eq!(
            combined_verification("pass", "inconclusive"),
            "inconclusive"
        );
        assert_eq!(combined_verification("pass", "pass"), "pass");
    }
}
