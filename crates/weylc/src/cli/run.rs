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
    let mut exact = None;
    let mut exact_ok = true;
    let diagnostics = |ds: &[weyl_syntax::Diagnostic]| {
        ds.iter()
            .map(|d| d.to_json(&session.sources))
            .collect::<Vec<_>>()
    };
    if !args.json && !checked.has_errors() && !checked.diagnostics.is_empty() {
        eprint!("{}", session.render_diagnostics(&checked.diagnostics));
    }
    if !checked.has_errors() && !checked.exact.is_empty() {
        let report = weylc::exact::execute(&checked.exact, true);
        exact_ok = report.ok();
        let output = weylc::exact::render(&checked.exact, &report);
        if args.json {
            exact = Some(serde_json::json!({
                "ok": exact_ok,
                "output": output,
                "diagnostics": diagnostics(&report.diagnostics),
            }));
        } else {
            print!("{output}");
            if !report.diagnostics.is_empty() {
                eprint!("{}", session.render_diagnostics(&report.diagnostics));
            }
        }
        if checked.exact.pure {
            if args.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": exact_ok,
                        "status": if exact_ok { "completed" } else { "failed" },
                        "verification": if exact_ok { "pass" } else { "failed" },
                        "pending": [],
                        "exact": exact,
                        "pipeline": null,
                        "diagnostics": diagnostics(&checked.diagnostics),
                    })
                );
            }
            return Ok(if exact_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            });
        }
    }
    let plan = expansion_plan(args.order);
    let mut budget = weyl_mcp::SessionBudget::default();
    if let Some(m) = args.wall_minutes {
        budget.wall_minutes = m;
    }
    match session.run_pipeline_with(&plan, budget) {
        Ok(report) => {
            let status = if exact_ok { report.status() } else { "failed" };
            let ok = status == "completed";
            if args.json {
                let verification = match (exact_ok, exact.is_some(), report.verification()) {
                    (false, _, _) => "failed",
                    (true, true, "not_requested") => "pass",
                    (_, _, result) => result,
                };
                let pipeline = serde_json::to_value(&report)?;
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": ok,
                        "status": status,
                        "verification": verification,
                        "pending": report.pending().collect::<Vec<_>>(),
                        "exact": exact,
                        "pipeline": pipeline,
                        "diagnostics": diagnostics(&checked.diagnostics),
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
            } else if exact_ok {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            })
        }
        Err(diags) => {
            if args.json {
                let mut all = diagnostics(&diags);
                if !checked.has_errors() {
                    all.extend(diagnostics(&checked.diagnostics));
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": false,
                        "status": "failed",
                        "verification": "failed",
                        "pending": [],
                        "exact": exact,
                        "pipeline": null,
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
        if let Some(lattice) = f.lattice {
            let sites = lattice.dims.0 * lattice.dims.1 * lattice.per_cell;
            let per_site = |n: usize| n as u32 / sites.max(1);
            println!(
                "lattice [{}]: {} fermion mode(s), {} boson mode(s), {} spin(s) per site, perturbation in ({}); linked clusters on a periodic box of {}×{} cells",
                f.name,
                per_site(f.modes.len()),
                per_site(f.bose_modes.len()),
                per_site(f.spins.len()),
                f.perturbations
                    .iter()
                    .map(|(v, _)| v.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                lattice.dims.0,
                lattice.dims.1
            );
            continue;
        }
        println!(
            "cluster [{}]: {} fermion mode(s), {} boson mode(s), {} spin(s), perturbation in ({})",
            f.name,
            f.modes.len(),
            f.bose_modes.len(),
            f.spins.len(),
            f.perturbations
                .iter()
                .map(|(v, _)| v.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    for eff in &report.effective {
        if hide_effective {
            continue;
        }
        if eff.cell.is_some() {
            println!(
                "{} = H₀ + Σ over lattice translations of … through total order {}:",
                eff.name, eff.order
            );
        } else {
            println!("{} = H₀ + … through total order {}:", eff.name, eff.order);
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
    }
    for comparison in &report.model_comparisons {
        println!("models: {}", comparison.summary());
    }
    for inference in &report.inferences {
        println!("estimate: {}", inference.summary());
    }
    for trace in &report.core_derivations {
        let grade = if trace.final_grade.is_exact() {
            "exact".to_string()
        } else {
            trace.final_grade.to_string()
        };
        println!(
            "derive {} [{}]: {} => {} ({} step(s), grade: {grade})",
            trace.name,
            trace.theory,
            weyl_core::format_term(&trace.start, weyl_core::FormatStyle::Ascii),
            weyl_core::format_term(&trace.result, weyl_core::FormatStyle::Ascii),
            trace.steps.len()
        );
    }
    for analysis in &report.symtft_analyses {
        println!(
            "symtft {} ({} -> {}, {}): {} [{}] — {}",
            analysis.transform,
            analysis.bulk_theory,
            analysis.target_theory,
            analysis.kind,
            if analysis.admissible {
                "ADMISSIBLE"
            } else {
                "OBSTRUCTED"
            },
            analysis.boundary_category,
            analysis.detail
        );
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
