pub mod export_ed;
pub mod run;
pub mod tools;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use weyl_hir::dump_sir;
use weylc::CompileSession;

use crate::EmitIr;

pub fn expansion_plan(order: Option<u32>) -> weylc::PlanOverrides {
    let mut plan = weylc::PlanOverrides::new();
    if let Some(order) = order {
        plan.insert(
            "cluster.eval".into(),
            serde_json::json!({ "order_limit": order }),
        );
        plan.insert(
            "pcut.operator".into(),
            serde_json::json!({ "order": order }),
        );
        plan.insert("sw.expand".into(), serde_json::json!({ "order": order }));
    }
    plan
}

pub fn sdp(
    file: PathBuf,
    output: PathBuf,
    solve: Option<PathBuf>,
    csdp: Option<PathBuf>,
    tolerance: f64,
) -> anyhow::Result<ExitCode> {
    let problem: weyl_tir::sdp::SdpProblem = serde_json::from_slice(&std::fs::read(file)?)?;
    let kernel = problem.kernel().map_err(anyhow::Error::msg)?;
    std::fs::write(output, serde_json::to_string_pretty(&vec![&kernel])?)?;
    let Some(path) = solve else {
        return Ok(ExitCode::SUCCESS);
    };
    let solution = match csdp {
        Some(program) => weyl_ffi::sdp::solve_csdp(&kernel, &program, &std::env::temp_dir())?,
        None => weyl_ffi::sdp::solve(
            &kernel,
            weyl_ffi::sdp::SdpOptions {
                tolerance,
                ..Default::default()
            },
        )?,
    };
    std::fs::write(path, serde_json::to_string_pretty(&solution)?)?;
    Ok(if solution.status == weyl_ffi::sdp::SdpStatus::Optimal {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

pub fn check(file: PathBuf, json: bool, watch: bool) -> anyhow::Result<ExitCode> {
    if watch {
        return watch_check(&file, json);
    }
    let session = CompileSession::from_file(&file)?;
    let out = session.check();
    Ok(report_check(&session, &file, &out, json))
}

pub fn fmt(check: bool, ascii: bool, file: PathBuf) -> anyhow::Result<ExitCode> {
    let session = CompileSession::from_file(&file)?;
    let mode = if ascii {
        weyl_syntax::FormatMode::Ascii
    } else {
        weyl_syntax::FormatMode::Unicode
    };
    let formatted = session.format_with_mode(mode);
    if check {
        if formatted == session.source_text() {
            println!("ok: `{}` is canonically formatted", file.display());
            Ok(ExitCode::SUCCESS)
        } else {
            eprintln!("diff: `{}` is not canonically formatted", file.display());
            Ok(ExitCode::FAILURE)
        }
    } else {
        print!("{formatted}");
        Ok(ExitCode::SUCCESS)
    }
}

pub fn dump_ir(emit: EmitIr, order: Option<u32>, file: PathBuf) -> anyhow::Result<ExitCode> {
    let session = CompileSession::from_file(&file)?;
    let plan = expansion_plan(order);
    let run = || session.run_pipeline_with(&plan, weyl_mcp::SessionBudget::default());
    match emit {
        EmitIr::Cst => {
            let parsed = session.parse();
            print!("{}", parsed.syntax().dump_tree());
            Ok(ExitCode::SUCCESS)
        }
        EmitIr::Core => {
            let out = session.check();
            if out.has_errors() {
                eprint!("{}", session.render_diagnostics(&out.diagnostics));
                return Ok(ExitCode::FAILURE);
            }
            for theory in out.hir.core.theories.values() {
                println!(
                    "{}",
                    weyl_core::format_theory(theory, weyl_core::FormatStyle::Ascii)
                );
            }
            for rule in &out.hir.core.global_rules {
                println!(
                    "rule {} : {} ~> {}",
                    rule.name,
                    weyl_core::format_term(&rule.lhs, weyl_core::FormatStyle::Ascii),
                    weyl_core::format_term(&rule.rhs, weyl_core::FormatStyle::Ascii)
                );
            }
            for tr in &out.hir.core.global_transforms {
                println!(
                    "transform {} : {} -> {} = {:?}",
                    tr.name, tr.input_theory, tr.output_theory, tr.kind
                );
            }
            for real in &out.hir.core.global_realizations {
                println!(
                    "realize {} : {} -> {} ({} objs, {} gens)",
                    real.name,
                    real.source_theory,
                    real.target_theory,
                    real.obj_map.len(),
                    real.gen_map.len()
                );
            }
            for d in &out.hir.core.global_derives {
                println!(
                    "derive {} in {} from {} ({} step(s))",
                    d.name,
                    d.theory,
                    weyl_core::format_term(&d.start, weyl_core::FormatStyle::Ascii),
                    d.steps.len()
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        EmitIr::Hir | EmitIr::Lean => {
            let out = session.check();
            if out.has_errors() {
                eprint!("{}", session.render_diagnostics(&out.diagnostics));
                return Ok(ExitCode::FAILURE);
            }
            if matches!(emit, EmitIr::Lean) {
                print!(
                    "{}",
                    weylc::model_data::lean(&out).map_err(std::io::Error::other)?
                );
            } else {
                print!("{}", out.hir.dump());
            }
            Ok(ExitCode::SUCCESS)
        }
        EmitIr::Sir => match session.lower_sir() {
            Ok((sir, graph)) => {
                print!("{}", dump_sir(&sir, &graph));
                Ok(ExitCode::SUCCESS)
            }
            Err(diags) => {
                eprint!("{}", session.render_diagnostics(&diags));
                Ok(ExitCode::FAILURE)
            }
        },
        EmitIr::TirJson => match run() {
            Ok(report) => {
                println!("{}", serde_json::to_string(&report.tir_kernels)?);
                Ok(ExitCode::SUCCESS)
            }
            Err(diags) => {
                eprint!("{}", session.render_diagnostics(&diags));
                Ok(ExitCode::FAILURE)
            }
        },
        EmitIr::Tir => match run() {
            Ok(report) => {
                for k in &report.tir_kernels {
                    print!("{}", k.dump());
                }
                Ok(ExitCode::SUCCESS)
            }
            Err(diags) => {
                eprint!("{}", session.render_diagnostics(&diags));
                Ok(ExitCode::FAILURE)
            }
        },
    }
}

pub fn explain(file: PathBuf, expand: bool) -> anyhow::Result<ExitCode> {
    let session = CompileSession::from_file(&file)?;
    match session.explain_with(expand) {
        Ok(text) => {
            print!("{text}");
            Ok(ExitCode::SUCCESS)
        }
        Err(diags) => {
            eprint!("{}", session.render_diagnostics(&diags));
            Ok(ExitCode::FAILURE)
        }
    }
}

pub fn mcp(
    file: PathBuf,
    additional: Vec<PathBuf>,
    log: Option<PathBuf>,
    cpu_hours: Option<f64>,
    wall_minutes: Option<u64>,
    max_mem_gb: Option<u32>,
    max_actions: Option<u32>,
) -> anyhow::Result<ExitCode> {
    let source = std::fs::read_to_string(&file)?;
    let mut budget = weyl_mcp::SessionBudget::default();
    if let Some(v) = cpu_hours {
        budget.cpu_hours = v;
    }
    if let Some(v) = wall_minutes {
        budget.wall_minutes = v;
    }
    if let Some(v) = max_mem_gb {
        budget.max_mem_gb = v;
    }
    if let Some(v) = max_actions {
        budget.max_actions = v;
    }
    let name = file.to_string_lossy();
    let mut session = match weylc::mcp::McpSession::new(&name, &source, budget) {
        Ok(s) => s,
        Err(diags) => {
            let compile = CompileSession::from_source(name.as_ref(), source.as_str());
            eprint!("{}", compile.render_diagnostics(&diags));
            return Ok(ExitCode::FAILURE);
        }
    };
    session.read_data_from(file.parent().map(PathBuf::from).unwrap_or_default());
    for path in additional {
        session.load_file(&path).map_err(anyhow::Error::msg)?;
    }
    if let Some(path) = log {
        let out = std::fs::OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)
            .map_err(|e| anyhow::anyhow!("replay log {}: {e}", path.display()))?;
        session.log_to(Box::new(out))?;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(weylc::mcp::serve_stdio(session))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(ExitCode::SUCCESS)
}

pub fn replay(
    log: PathBuf,
    evidence: Option<PathBuf>,
    data: Option<PathBuf>,
) -> anyhow::Result<ExitCode> {
    let replayed = if let Some(output) = evidence {
        let bytes = std::fs::read(&log)?;
        let (runs, doc) = match &data {
            Some(directory) => weylc::mcp::replay_evidence_with_data(&bytes, directory),
            None => weylc::mcp::replay_evidence(&bytes, None),
        }
        .map_err(anyhow::Error::msg)?;
        std::fs::write(output, serde_json::to_vec_pretty(&doc)?)?;
        runs
    } else {
        let file = std::io::BufReader::new(std::fs::File::open(&log)?);
        match &data {
            Some(directory) => weylc::mcp::replay_with_data(file, directory),
            None => weylc::mcp::replay(file),
        }
        .map_err(anyhow::Error::msg)?
    };
    let mut ok = true;
    for r in &replayed {
        println!("{}", r.result);
        if !r.matches {
            ok = false;
            eprintln!(
                "error: action {} ({}) did not reproduce the logged result",
                r.seq, r.run_id
            );
        }
    }
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn report_check(
    session: &CompileSession,
    file: &Path,
    out: &weylc::driver::CheckOutput,
    json: bool,
) -> ExitCode {
    if out.diagnostics.is_empty() {
        if json {
            println!("[]");
        } else {
            println!("ok: `{}` passed all static checks", file.display());
        }
        return ExitCode::SUCCESS;
    }
    if json {
        println!("{}", session.render_diagnostics_json(&out.diagnostics));
    } else {
        eprint!("{}", session.render_diagnostics(&out.diagnostics));
    }
    if out.has_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn watch_check(file: &Path, json: bool) -> anyhow::Result<ExitCode> {
    let mut db = weyl_hir::IncrementalDb::new();
    let mut session = CompileSession::from_file(file)?;
    let mut last: Option<String> = None;
    loop {
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("watch: cannot read `{}`: {e}", file.display());
                std::thread::sleep(std::time::Duration::from_millis(500));
                continue;
            }
        };
        if last.as_deref() != Some(text.as_str()) {
            session.set_source_text(text.clone());
            let out = session.check_incremental(&mut db);
            let _ = report_check(&session, file, &out, json);
            if !json {
                let stats = db.stats();
                eprintln!(
                    "watch: rev {} · parses {} · elaborations {} · early cutoffs {} · cache hits {}",
                    db.revision().0,
                    stats.parse_runs,
                    stats.elaborate_runs,
                    stats.early_cutoffs,
                    stats.cache_hits
                );
            }
            last = Some(text);
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}
