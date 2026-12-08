//! The reduced model as data for an external solver.
//!
//! The export must be a self-contained eigenproblem: its symmetries commute with every
//! term, its translation is a permutation of each sector, and an eigensolver that shares
//! no code with the oracle finds the oracle's energies in it. The last check runs
//! `solve_ed.py` when a Python with numpy and scipy is available (`WEYL_PYTHON`, else
//! `python3`), and `solve_ed_quspin.py` when that Python also has QuSpin, and says so
//! when they are not.

use std::collections::BTreeMap;
use std::process::Command;

use serde_json::Value;
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_oracle::export::{MODEL_SCHEMA, QUSPIN_SCRIPT, SOLVER_SCRIPT, export_model};
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn export(l: u32, at: &[(&str, i64, i64)]) -> Value {
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    let (sir, _) = weyl_hir::lower_to_sir(&hir);
    let at: BTreeMap<SmolStr, Rational> = at
        .iter()
        .map(|(n, p, q)| (SmolStr::new(n), Rational::new_i64(*p, *q).unwrap()))
        .collect();
    let loops: Vec<_> = ["W_e^top", "W_e^bottom"]
        .iter()
        .filter_map(|n| weylc::pass::named_loop(n))
        .collect();
    export_model(&sir, &hir.lattice, l, 2, &at, None, &loops).unwrap()
}

fn mask(v: &Value) -> u64 {
    u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
}

/// A Python interpreter that can import numpy and scipy, if there is one.
fn python() -> Option<String> {
    let candidates = std::env::var("WEYL_PYTHON")
        .into_iter()
        .chain(["python3".to_string()]);
    candidates.into_iter().find(|py| {
        Command::new(py)
            .args(["-c", "import numpy, scipy"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[test]
fn the_export_is_a_consistent_eigenproblem() {
    let model = export(6, &[("J", 2, 1), ("x", 1, 5), ("κ₁", 1, 7), ("κ₂", -1, 9)]);
    assert_eq!(model["schema"], MODEL_SCHEMA);
    assert_eq!(model["qubits"], 36);
    let n = model["n_eff"].as_u64().unwrap();
    // 36 qubits, 24 conserved stars and plaquettes fixed.
    assert_eq!(
        n,
        36 - model["conserved"]["x"].as_u64().unwrap() - model["conserved"]["z"].as_u64().unwrap()
    );
    assert!(n <= 16, "{n}");
    let words = |key: &str| -> Vec<u64> {
        model[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| mask(&t["mask"]))
            .collect()
    };
    let (x, z) = (words("x_terms"), words("z_terms"));
    assert!(!x.is_empty() && !z.is_empty());
    assert!(x.iter().chain(&z).all(|m| *m != 0 && *m >> n == 0));

    let columns: Vec<u64> = model["translation"]["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(mask)
        .collect();
    let constant = mask(&model["translation"]["constant"]);
    let translate = |b: u64| {
        (0..n)
            .filter(|j| b >> j & 1 == 1)
            .fold(constant, |acc, j| acc ^ columns[j as usize])
    };
    let sectors = model["sectors"].as_array().unwrap();
    assert_eq!(sectors.len(), 2);
    assert_eq!(sectors[1]["band"], "P");
    for sector in sectors {
        let symmetries: Vec<(u64, bool)> = sector["symmetries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (mask(&s["mask"]), s["value"].as_i64().unwrap() < 0))
            .collect();
        assert!(!symmetries.is_empty());
        // A symmetry commutes with every X̃ word: even overlap.
        for (w, _) in &symmetries {
            assert!(x.iter().all(|m| (m & w).count_ones() % 2 == 0));
        }
        let inside = |b: u64| {
            symmetries
                .iter()
                .all(|(w, odd)| ((b & w).count_ones() % 2 == 1) == *odd)
        };
        let members: Vec<u64> = (0..1u64 << n).filter(|b| inside(*b)).collect();
        assert_eq!(members.len() as u64, sector["dimension"].as_u64().unwrap());
        // Translation permutes the sector and has the period of the ring.
        for &b in &members {
            assert!(inside(translate(b)));
            assert_eq!((0..6).fold(b, |s, _| translate(s)), b);
        }
    }
    // The two sectors differ in a symmetry eigenvalue, and the particle costs energy.
    assert_ne!(sectors[0]["symmetries"], sectors[1]["symmetries"]);
    let e = |s: &Value, k: &str| s["expected"][k].as_f64().unwrap();
    assert!(e(&sectors[1], "0") > e(&sectors[0], "0") + 0.5);
    assert!(e(&sectors[1], "pi") > e(&sectors[1], "0"));
}

#[test]
fn an_independent_solver_finds_the_oracles_energies() {
    let Some(python) = python() else {
        eprintln!("skipped: no Python with numpy and scipy (set WEYL_PYTHON to one)");
        return;
    };
    let dir = std::env::temp_dir().join(format!("weyl-ed-export-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("solve_ed.py");
    std::fs::write(&script, SOLVER_SCRIPT).unwrap();
    for (l, at) in [
        (4, [("J", 1, 1), ("x", 1, 4), ("κ₁", -3, 10), ("κ₂", 1, 7)]),
        (5, [("J", 1, 1), ("x", 1, 3), ("κ₁", 1, 9), ("κ₂", -1, 4)]),
        (8, [("J", 2, 1), ("x", 3, 10), ("κ₁", 1, 5), ("κ₂", 1, 10)]),
    ] {
        let model = export(l, &at);
        let path = dir.join(format!("ed_model_{l}.json"));
        std::fs::write(&path, model.to_string()).unwrap();
        let out = Command::new(&python)
            .arg(&script)
            .arg(&path)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        eprintln!("L = {l}:\n{stdout}");
        assert!(
            out.status.success(),
            "L = {l}: {stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        // Vacuum and particle at k = 0, and the particle at k = π where the ring has it.
        let expected = if l.is_multiple_of(2) { 3 } else { 2 };
        assert_eq!(stdout.matches("oracle").count(), expected, "{stdout}");
    }

    // The script is a check, not a rubber stamp: an energy the solver does not find fails.
    let mut model = export(4, &[("J", 1, 1), ("x", 1, 4), ("κ₁", 1, 10), ("κ₂", 1, 10)]);
    let e = model["sectors"][0]["expected"]["0"].as_f64().unwrap();
    model["sectors"][0]["expected"]["0"] = serde_json::json!(e + 1e-6);
    let path = dir.join("tampered.json");
    std::fs::write(&path, model.to_string()).unwrap();
    let out = Command::new(&python)
        .arg(&script)
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quspin_finds_the_oracles_energies_in_every_sector() {
    let Some(python) = std::env::var("WEYL_PYTHON")
        .into_iter()
        .chain(["python3".to_string()])
        .find(|py| {
            Command::new(py)
                .args(["-c", "import quspin, numba"])
                .output()
                .is_ok_and(|o| o.status.success())
        })
    else {
        eprintln!("skipped: no Python with QuSpin (set WEYL_PYTHON to one)");
        return;
    };
    let dir = std::env::temp_dir().join(format!("weyl-ed-export-quspin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("solve_ed_quspin.py");
    std::fs::write(&script, QUSPIN_SCRIPT).unwrap();
    for (l, at) in [
        (4, [("J", 1, 1), ("x", 1, 4), ("κ₁", -3, 10), ("κ₂", 1, 7)]),
        (5, [("J", 1, 1), ("x", 1, 3), ("κ₁", 1, 9), ("κ₂", -1, 4)]),
        (8, [("J", 2, 1), ("x", 3, 10), ("κ₁", 1, 5), ("κ₂", 1, 10)]),
    ] {
        let model = export(l, &at);
        // The sectors carry what identifies them: loops, reference state and momenta.
        for sector in model["sectors"].as_array().unwrap() {
            assert!(sector["wilson"]["W_e^top"].is_i64(), "{sector}");
            assert!(
                !sector["reference"]["conditions"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
        }
        let path = dir.join(format!("ed_model_{l}.json"));
        std::fs::write(&path, model.to_string()).unwrap();
        let out = Command::new(&python)
            .arg(&script)
            .arg(&path)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        eprintln!("L = {l}:\n{stdout}");
        assert!(
            out.status.success(),
            "L = {l}: {stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let expected = if l.is_multiple_of(2) { 3 } else { 2 };
        assert_eq!(stdout.matches("oracle").count(), expected + 1, "{stdout}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
