use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use weylc::CompileSession;

pub struct ExportEdArgs {
    pub file: PathBuf,
    pub size_l: Option<u32>,
    pub height_w: Option<u32>,
    pub expansion: Option<String>,
    pub cluster: Option<usize>,
    pub particles: Option<usize>,
    pub boson_cutoff: Option<u32>,
    pub levels: Option<usize>,
    pub quspin: bool,
    pub at: Vec<String>,
    pub out: PathBuf,
}

pub fn execute(args: ExportEdArgs) -> anyhow::Result<ExitCode> {
    let session = CompileSession::from_file(&args.file)?;
    let checked = session.check();
    if checked.has_errors() {
        eprint!("{}", session.render_diagnostics(&checked.diagnostics));
        return Ok(ExitCode::FAILURE);
    }
    let mut point = BTreeMap::new();
    for entry in &args.at {
        let (name, value) = entry
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("`{entry}` is not `name=value`"))?;
        let parsed = value.parse::<weyl_num::Rational>()?;
        if point
            .insert(smol_str::SmolStr::new(name.trim()), parsed)
            .is_some()
        {
            anyhow::bail!("duplicate parameter {name}");
        }
    }
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);

    if !sir.fermi.is_empty() {
        return export_sw_cluster(&sir, &point, args);
    }
    if args.expansion.is_some()
        || args.cluster.is_some()
        || args.particles.is_some()
        || args.boson_cutoff.is_some()
        || args.levels.is_some()
        || args.quspin
    {
        anyhow::bail!("SW export options require an SW expansion");
    }
    let (Some(size_l), Some(height_w)) = (args.size_l, args.height_w) else {
        anyhow::bail!("cylinder export requires --size-l and --height-w");
    };
    let model = weyl_oracle::export::export_model(
        &sir,
        &checked.hir.lattice,
        size_l,
        height_w,
        &point,
        None,
        &["W_e^top", "W_e^bottom"]
            .iter()
            .filter_map(|n| weylc::pass::named_loop(n))
            .collect::<Vec<_>>(),
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    std::fs::create_dir_all(&args.out)?;
    let model_path = args.out.join("ed_model.json");
    std::fs::write(&model_path, serde_json::to_string_pretty(&model)? + "\n")?;
    let script_path = args.out.join("solve_ed.py");
    std::fs::write(&script_path, weyl_oracle::export::SOLVER_SCRIPT)?;
    let quspin_path = args.out.join("solve_ed_quspin.py");
    std::fs::write(&quspin_path, weyl_oracle::export::QUSPIN_SCRIPT)?;
    println!(
        "{} effective qubits ({} microscopic); wrote {}, {} and {}",
        model["n_eff"],
        model["qubits"],
        model_path.display(),
        script_path.display(),
        quspin_path.display()
    );
    println!(
        "solve with: python3 {} {}",
        script_path.display(),
        model_path.display()
    );
    println!(
        "or with QuSpin: python3 {} {}",
        quspin_path.display(),
        model_path.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn export_sw_cluster(
    sir: &weyl_hir::SirModel,
    point: &BTreeMap<smol_str::SmolStr, weyl_num::Rational>,
    args: ExportEdArgs,
) -> anyhow::Result<ExitCode> {
    use weyl_oracle::export::{QUSPIN_SCRIPT, SwSector, check_sw_energies, export_sw};
    if args.size_l.is_some() || args.height_w.is_some() {
        anyhow::bail!("SW cluster geometry comes from the model, omit --size-l and --height-w");
    }
    let candidates: Vec<_> = sir
        .fermi
        .iter()
        .filter(|m| {
            args.expansion
                .as_deref()
                .is_none_or(|v| m.name().as_str() == v)
        })
        .collect();
    let [source] = candidates.as_slice() else {
        anyhow::bail!("select one SW expansion with --expansion");
    };
    let (bare, effective) =
        weylc::sw_pass::export_cluster(source, args.cluster).map_err(anyhow::Error::msg)?;
    let sector = SwSector {
        particles: args.particles,
        boson_cutoff: args.boson_cutoff,
        levels: args.levels.unwrap_or(1),
    };
    let doc = export_sw(&bare, &effective, point, sector).map_err(anyhow::Error::msg)?;
    std::fs::create_dir_all(&args.out)?;
    let path = args.out.join("ed_model.json");
    let script = args.out.join("solve_ed_quspin.py");
    std::fs::write(&path, serde_json::to_string_pretty(&doc)?)?;
    std::fs::write(&script, QUSPIN_SCRIPT)?;
    println!(
        "SW {} at order {}, wrote {} and {}",
        bare.name,
        effective.order,
        path.display(),
        script.display()
    );
    if args.quspin {
        let python = std::env::var_os("WEYL_PYTHON").unwrap_or_else(|| "python3".into());
        let output = std::process::Command::new(python)
            .arg(&script)
            .arg(&path)
            .arg("-")
            .output()?;
        if !output.status.success() {
            anyhow::bail!(
                "QuSpin failed: {}{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            );
        }
        let outcomes = check_sw_energies(&doc, &output.stdout).map_err(anyhow::Error::msg)?;
        let mut report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        let mut levels = Vec::new();
        for o in &outcomes {
            let mut level = serde_json::to_value(o)?;
            level["coefficient_coverage"] = serde_json::to_value(o.coefficient_coverage(None))?;
            levels.push(level);
        }
        report["outcomes"] = serde_json::Value::Array(levels);
        std::fs::write(
            args.out.join("energies.json"),
            serde_json::to_string_pretty(&report)?,
        )?;
        for o in &outcomes {
            println!("{}: {:?} ({})", o.observable, o.status, o.note);
        }
        use weyl_oracle::protocol::RayStatus;
        if outcomes.iter().any(|o| o.status == RayStatus::Fail) {
            return Ok(ExitCode::FAILURE);
        }
        if outcomes.iter().any(|o| o.status == RayStatus::Inconclusive) {
            return Ok(ExitCode::from(2));
        }
    }
    Ok(ExitCode::SUCCESS)
}
