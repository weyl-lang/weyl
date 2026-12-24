#[test]
fn sdp_cli_preserves_blocks_and_executes_the_spectral_epigraph() {
    use std::process::Command;
    use weyl_tir::{
        TirKernel,
        sdp::{ObjectiveSense, SdpProblem},
    };
    let source = include_str!("../../../examples/spectral_sdp.json");
    let problem: SdpProblem = serde_json::from_str(source).unwrap();
    let kernel = problem.kernel().unwrap();
    let interpreted = weyl_ffi::Kernels::new(vec![kernel.clone()]);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("weyl-sdp-export-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("problem.json");
    let kernels = dir.join("kernels.json");
    std::fs::write(&input, source).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("sdp")
        .arg(&input)
        .arg("-o")
        .arg(&kernels)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let exported: Vec<TirKernel> =
        serde_json::from_slice(&std::fs::read(kernels).unwrap()).unwrap();
    assert_eq!(exported.as_slice(), std::slice::from_ref(&kernel));
    let TirKernel::AffineMap(map) = &kernel else {
        unreachable!()
    };
    assert_eq!(map.inputs, ["t"]);
    for t in [0.5, 1., 2.] {
        assert_eq!(interpreted.apply(0, &[t]).unwrap(), [t, t, 1., 1., t, t]);
        let result = interpreted.sdp(0, &[t], "jacobi").unwrap();
        assert_eq!(result.objective, t);
        assert_eq!(result.sense, ObjectiveSense::Minimize);
        assert_eq!(result.blocks[0].name, "spectral_bound");
        assert_eq!(result.blocks[0].matrix, [t, 1., 1., t]);
        assert_eq!(result.blocks[1].eigenvalues, [t]);
        for (value, exact) in result.blocks[0].eigenvalues.iter().zip([t - 1., t + 1.]) {
            assert!((value - exact).abs() < 1e-12);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// `weylc sdp --solve` writes the interior-point solution; `--csdp` uses CSDP.
#[test]
fn sdp_cli_solves_the_spectral_epigraph() {
    use std::process::Command;
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("weyl-sdp-solve-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("problem.json");
    std::fs::write(&input, include_str!("../../../examples/spectral_sdp.json")).unwrap();
    let mut solvers = vec![None];
    let csdp = std::env::var_os("WEYL_CSDP").unwrap_or_else(|| "csdp".into());
    if Command::new(&csdp).arg("/nonexistent").output().is_ok() {
        solvers.push(Some(csdp));
    } else {
        println!("skipped CSDP: not found");
    }
    for solver in solvers {
        let solution = dir.join("solution.json");
        let mut command = Command::new(env!("CARGO_BIN_EXE_weylc"));
        command
            .arg("sdp")
            .arg(&input)
            .arg("-o")
            .arg(dir.join("kernels.json"))
            .arg("--solve")
            .arg(&solution);
        if let Some(program) = &solver {
            command.arg("--csdp").arg(program);
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&solution).unwrap()).unwrap();
        assert_eq!(value["status"], "optimal");
        assert_eq!(
            value["solver"],
            if solver.is_some() { "csdp" } else { "clarabel" }
        );
        assert!((value["objective"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(value["blocks"][0]["name"], "spectral_bound");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
