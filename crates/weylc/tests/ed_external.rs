//! Independent ED cross-acceptance: the residual protocol on eigenvalues QuSpin computed.
//!
//! The oracle exports the reduced model of a claim (one `weyl.ed-model` per ray, every `t`
//! of the claim), `solve_ed_quspin.py` diagonalizes every sector and momentum with
//! QuSpin's `user_basis` and returns `weyl.ed-energies`, and the oracle runs its residual
//! protocol on those. What must hold:
//!
//! - the external residuals agree with the oracle's own double-double ones within the
//!   precision both share, and the verdict is the same;
//! - a tampered series is rejected on the external eigenvalues, at its order;
//! - eigenvalues of a block that is not the sector the oracle diagonalizes (another
//!   symmetry eigenvalue, Wilson-loop value, dimension or `t`) are not used;
//! - the script itself rejects an export whose sector or stabilizers are wrong.
//!
//! The same checks run without QuSpin on the oracle's own eigenvalues, which it records
//! in the external schema. The QuSpin part runs when a Python with QuSpin is available (`WEYL_PYTHON`, else
//! `python3`) and says so when it is not.

use std::path::{Path, PathBuf};
use std::process::Command;

use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_oracle::ed::Momentum;
use weyl_oracle::export::QUSPIN_SCRIPT;
use weyl_oracle::protocol::{
    EdObservable, EdQuantity, EdReport, ExternalEnergies, RayStatus, default_t_values,
};
use weyl_oracle::{Budget, Claim, EdOracle, Verdict, protocol::EdClaim};
use weyl_tir::{Precision, TirKernel};
use weylc::{CompileSession, SeriesKind};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

/// A Python interpreter that can import QuSpin, if there is one.
fn quspin_python() -> Option<String> {
    std::env::var("WEYL_PYTHON")
        .into_iter()
        .chain(["python3".to_string()])
        .find(|py| {
            Command::new(py)
                .args(["-c", "import quspin, numba, scipy"])
                .output()
                .is_ok_and(|o| o.status.success())
        })
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("weyl-ed-external-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("solve_ed_quspin.py"), QUSPIN_SCRIPT).unwrap();
    dir
}

/// Run the script on `model`; the exit status, its output, and the energies if written.
fn solve(
    python: &str,
    dir: &Path,
    name: &str,
    model: &serde_json::Value,
) -> (Option<i32>, String, Option<ExternalEnergies>) {
    let model_path = dir.join(format!("{name}.json"));
    let out_path = dir.join(format!("{name}.energies.json"));
    let _ = std::fs::remove_file(&out_path);
    std::fs::write(&model_path, model.to_string()).unwrap();
    let out = Command::new(python)
        .arg(dir.join("solve_ed_quspin.py"))
        .arg(&model_path)
        .arg(&out_path)
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let energies = std::fs::read_to_string(&out_path)
        .ok()
        .map(|s| serde_json::from_str(&s).expect("weyl.ed-energies"));
    (out.status.code(), text, energies)
}

/// One gap series: its momentum, its terms `(exponents, coefficient)` and its error.
type Gap = (Momentum, Vec<(Vec<u32>, Rational)>, weyl_types::Err);

/// The Stage B gaps at `J = 2` on a ring of 8 cells, at `k = 0` and `k = π`, as an ED
/// claim on the ray (1, 1, 1) with the Wilson loops of both edges.
struct Fixture {
    hir: weyl_hir::HirModule,
    vars: Vec<String>,
    gaps: Vec<Gap>,
}

impl Fixture {
    fn new() -> Self {
        let mut plan = weylc::PlanOverrides::new();
        plan.insert(
            "cluster.eval".into(),
            serde_json::json!({ "order": 6, "alt_order": 5 }),
        );
        plan.insert(
            "oracle.ed".into(),
            serde_json::json!({ "size_l": 8, "rays": [["1", "0", "0"]] }),
        );
        let report = CompileSession::from_source("toric_boundary.weyl", TORIC)
            .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
            .unwrap();
        let at_j2 = |s: &&weylc::NamedSeries| s.fixed.get("J").and_then(|v| v.value()) == Some(2);
        let gap = report
            .series
            .iter()
            .filter(at_j2)
            .find(|s| matches!(&s.kind, SeriesKind::DispersionPoint { momentum, .. } if momentum == "0"))
            .expect("Δ at J = 2");
        let TirKernel::MultiSeriesTable { vars, terms, err } = &gap.kernel else {
            panic!("multi-parameter series expected")
        };
        // ω(π) = Σ_δ (−1)^δ t_δ, from the hopping amplitudes, as the pipeline builds it.
        let mut pi: std::collections::BTreeMap<Vec<u32>, Rational> = Default::default();
        for s in report.series.iter().filter(at_j2) {
            let SeriesKind::Hopping { delta, .. } = &s.kind else {
                continue;
            };
            let TirKernel::MultiSeriesTable { terms: t, .. } = &s.kernel else {
                panic!("multi-parameter series expected")
            };
            let weight = Rational::from_i64(
                if *delta == 0 { 1 } else { 2 } * if delta % 2 == 0 { 1 } else { -1 },
            );
            for (exps, c) in t {
                let slot = pi.entry(exps.clone()).or_insert_with(Rational::zero);
                *slot = slot.clone() + c.clone() * weight.clone();
            }
        }
        assert!(!pi.is_empty(), "hopping amplitudes at J = 2");
        let gaps = vec![
            (Momentum::Zero, terms.clone(), err.clone()),
            (Momentum::Pi, pi.into_iter().collect(), err.clone()),
        ];
        let vars = vars.clone();
        Self {
            hir: report.hir,
            vars,
            gaps,
        }
    }

    /// The claim, with the coefficient of `tamper.0` shifted by `tamper.1` in the k = 0 gap.
    fn claim(&self, precision: Precision, tamper: Option<(&[u32], Rational)>) -> Claim {
        let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
        let observables = self
            .gaps
            .iter()
            .map(|(momentum, terms, err)| {
                let mut terms = terms.clone();
                if let (Momentum::Zero, Some((exps, delta))) = (momentum, &tamper) {
                    let slot = terms
                        .iter_mut()
                        .find(|(e, _)| e.as_slice() == *exps)
                        .expect("term present");
                    slot.1 = slot.1.clone() + delta.clone();
                }
                EdObservable {
                    name: format!("Δ(k = {momentum:?})"),
                    quantity: EdQuantity::Gap {
                        momentum: *momentum,
                    },
                    series: TirKernel::multi_series(self.vars.clone(), terms, err.clone()),
                }
            })
            .collect();
        Claim::ExactDiagonalization(Box::new(EdClaim {
            sir: weyl_hir::lower_to_sir(&self.hir).0,
            lattice: self.hir.lattice.clone(),
            z_loops: ["W_e^top", "W_e^bottom"]
                .iter()
                .filter_map(|n| weylc::pass::named_loop(n))
                .collect(),
            size_l: 8,
            height_w: 2,
            vars: self.vars.iter().map(SmolStr::new).collect(),
            fixed: [(SmolStr::new("J"), Rational::from_i64(2))]
                .into_iter()
                .collect(),
            observables,
            band: None,
            rays: vec![vec![q(1, 1), q(1, 1), q(1, 1)]],
            t_values: default_t_values(),
            precision,
        }))
    }
}

fn budget() -> Budget {
    Budget {
        max_wall_ms: 600_000,
        max_mem_bytes: 4 << 30,
        ..Budget::default()
    }
}

fn reason(verdict: &Verdict) -> String {
    match verdict {
        Verdict::Inconclusive { reason, .. } => reason.clone(),
        other => panic!("expected an inconclusive verdict, got {other:?}"),
    }
}

#[test]
fn quspin_eigenvalues_pass_the_residual_protocol_and_catch_what_is_wrong() {
    let Some(python) = quspin_python() else {
        eprintln!("skipped: no Python with QuSpin (set WEYL_PYTHON to one)");
        return;
    };
    let fixture = Fixture::new();
    let claim = fixture.claim(Precision::DoubleDouble, None);
    let dir = scratch("claim");

    // The export: one document per ray, every t, both sectors with what identifies them.
    let docs = EdOracle.export_external(&claim).unwrap();
    assert_eq!(docs.len(), 1);
    let doc = &docs[0];
    assert_eq!(doc["ray"], serde_json::json!(["1", "1", "1"]));
    assert_eq!(
        doc["points"].as_array().unwrap().len(),
        default_t_values().len()
    );
    let sectors = doc["sectors"].as_array().unwrap();
    assert_eq!(sectors.len(), 2);
    assert_eq!(sectors[0]["name"], "vacuum");
    assert_eq!(sectors[1]["band"], "P");
    assert_eq!(sectors[0]["wilson"]["W_e^top"], 1);
    assert_eq!(sectors[1]["wilson"]["W_e^top"], -1);
    assert_eq!(
        sectors[1]["momenta"],
        serde_json::json!([
            { "label": "0", "quantum_number": 0 },
            { "label": "pi", "quantum_number": 4 }
        ])
    );
    assert!(
        !sectors[1]["reference"]["conditions"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let (status, text, energies) = solve(&python, &dir, "ray", doc);
    eprintln!("{text}");
    assert_eq!(status, Some(0), "{text}");
    let energies = energies.expect("energies written");
    assert!(energies.solver.starts_with("QuSpin"), "{}", energies.solver);
    assert_eq!(energies.blocks.len(), 3);

    // The same claim, judged on the oracle's own double-double eigenvalues and on QuSpin's.
    let (internal, internal_report) = EdOracle.check_with_report(&claim, &budget());
    assert_eq!(internal, Verdict::Pass, "{internal_report:?}");
    let (external, external_report) =
        EdOracle.check_external(&claim, std::slice::from_ref(&energies), &budget());
    let external_report: EdReport = external_report.expect("a report");
    assert_eq!(external, Verdict::Pass, "{external_report:?}");
    assert_eq!(external_report.solver, energies.solver);
    assert_eq!(external_report.precision, Precision::F64);
    let internal_report = internal_report.unwrap();
    assert_eq!(internal_report.sectors, external_report.sectors);
    // Block by block, the two solvers' lowest eigenvalues agree within their stated errors.
    assert_eq!(internal_report.energies.len(), 1);
    for (ours, theirs) in internal_report.energies[0]
        .blocks
        .iter()
        .zip(&energies.blocks)
    {
        assert_eq!(
            (
                &ours.sector,
                &ours.momentum,
                &ours.symmetry_values,
                &ours.wilson,
                ours.dimension
            ),
            (
                &theirs.sector,
                &theirs.momentum,
                &theirs.symmetry_values,
                &theirs.wilson,
                theirs.dimension
            )
        );
        for (a, b) in ours.energies.iter().zip(&theirs.energies) {
            assert_eq!(a.t, b.t);
            // Both bound the distance to the same exact eigenvalue.
            let tolerance = a.error + b.error;
            assert!(
                (a.value - b.value).abs() <= tolerance,
                "{} k = {} t = {}: {} vs {}",
                ours.sector,
                ours.momentum,
                a.t,
                a.value,
                b.value
            );
        }
    }
    for (a, b) in internal_report
        .outcomes
        .iter()
        .zip(&external_report.outcomes)
    {
        assert_eq!(a.observable, b.observable);
        assert_eq!(b.status, RayStatus::Pass, "{b:?}");
        for (&(t, ra, ea), &(_, rb, eb)) in a.residuals.iter().zip(&b.residuals) {
            // Common precision: both bound the distance to the same exact residual.
            let tolerance = ea + eb;
            eprintln!(
                "{} t = {t:.4}: internal {ra:+.6e}, QuSpin {rb:+.6e}, |diff| {:.1e}",
                a.observable,
                (ra - rb).abs()
            );
            assert!((ra - rb).abs() <= tolerance, "{}: t = {t}", a.observable);
        }
    }

    // A tampered series fails on QuSpin's eigenvalues, at its order.
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    for (exps, order) in [(vec![1u32, 2, 0], 3u32), (vec![2, 2, 1], 5)] {
        let bad = fixture.claim(Precision::DoubleDouble, Some((&exps, q(1, 64))));
        match EdOracle
            .check_external(&bad, std::slice::from_ref(&energies), &budget())
            .0
        {
            Verdict::Fail(diag) => {
                assert_eq!(diag.first_bad_order, Some(order), "{}", diag.message);
                assert!(diag.hints[0].contains("QuSpin"), "{:?}", diag.hints);
            }
            other => panic!("mutation at order {order} not rejected: {other:?}"),
        }
    }

    // Eigenvalues of a block other than the sector the oracle diagonalizes are not used.
    let check = |energies: ExternalEnergies| {
        reason(&EdOracle.check_external(&claim, &[energies], &budget()).0)
    };
    let mut wrong = energies.clone();
    wrong.blocks[1].symmetry_values[0] *= -1;
    assert!(check(wrong).contains("symmetry eigenvalues"));
    let mut wrong = energies.clone();
    let top = wrong.blocks[1].wilson.get_mut("W_e^top").unwrap();
    *top = top.map(|v| -v);
    assert!(check(wrong).contains("W_e^top"));
    let mut wrong = energies.clone();
    wrong.blocks[2].dimension += 1;
    assert!(check(wrong).contains("dimension"));
    // The vacuum's eigenvalues offered as the particle's: its labels give it away.
    let mut wrong = energies.clone();
    let vacuum = wrong.blocks[0].clone();
    wrong.blocks[1] = weyl_oracle::protocol::ExternalBlock {
        sector: "one-particle".into(),
        band: Some("P".into()),
        ..vacuum
    };
    assert!(check(wrong).contains("symmetry eigenvalues"));
    let mut wrong = energies.clone();
    wrong.blocks.retain(|b| b.momentum != "pi");
    assert!(check(wrong).contains("k = pi"));
    let mut wrong = energies.clone();
    wrong.blocks[0].energies[2].t = "1/41".into();
    assert!(check(wrong).contains("t = 1/41"));
    let mut wrong = energies.clone();
    wrong.blocks[2].energies[0].reference_overlap = Some(0.02);
    assert!(check(wrong).contains("reference-state weight"));
    let mut wrong = energies.clone();
    wrong.ray = vec!["1".into(), "0".into(), "0".into()];
    assert!(check(wrong).contains("the claim does not have"));
    // Eigenvalues are bound to the Hamiltonian they were computed from.
    let mut wrong = energies.clone();
    wrong.model["points"][0]["constant"] = serde_json::json!("12345");
    assert!(check(wrong).contains("`points` is not the exported one"));
    let mut wrong = energies.clone();
    wrong.model = serde_json::Value::Null;
    assert!(check(wrong).contains("is not the exported one"));
    let mut wrong = energies.clone();
    wrong.blocks[0].energies[1].reference_overlap = None;
    assert!(check(wrong).contains("states no reference overlap"));
    // The same signs on other generators are another sector.
    let mut wrong = energies.clone();
    let g = &mut wrong.blocks[1].symmetry_generators[0];
    let mask = u64::from_str_radix(g.trim_start_matches("0x"), 16).unwrap();
    *g = format!("{:#x}", mask ^ 1);
    assert!(check(wrong).contains("symmetry generators"));
    // Nothing is chosen by input order.
    let mut wrong = energies.clone();
    let extra = wrong.blocks[2].clone();
    wrong.blocks.push(extra);
    assert!(check(wrong).contains("twice"));
    assert!(
        reason(
            &EdOracle
                .check_external(&claim, &[energies.clone(), energies.clone()], &budget())
                .0
        )
        .contains("two sets of eigenvalues")
    );

    // The script rejects an export whose sector or stabilizers are wrong.
    let rejected = |name: &str, model: serde_json::Value, why: &str| {
        let (status, text, _) = solve(&python, &dir, name, &model);
        assert_eq!(status, Some(2), "{name}: {text}");
        assert!(text.contains(why), "{name}: {text}");
    };
    let mut model = doc.clone();
    let v = model["sectors"][1]["symmetries"][0]["value"]
        .as_i64()
        .unwrap();
    model["sectors"][1]["symmetries"][0]["value"] = (-v).into();
    rejected("flipped-symmetry", model, "wrong sector");
    let mut model = doc.clone();
    let w = model["sectors"][0]["wilson"]["W_e^top"].as_i64().unwrap();
    model["sectors"][0]["wilson"]["W_e^top"] = (-w).into();
    rejected("flipped-wilson", model, "wrong sector vacuum: W_e^top");
    let mut model = doc.clone();
    let cond = &mut model["sectors"][1]["reference"]["conditions"][0]["eigenvalue"];
    *cond = (-cond.as_i64().unwrap()).into();
    // Another unperturbed state of the same sector: the level found is not its own.
    rejected("flipped-reference", model, "reference state has weight");
    let mut model = doc.clone();
    model["sectors"][0]["symmetries"] = serde_json::json!([]);
    rejected("dropped-symmetry", model, "missing stabilizer");
    // Without its Z conditions the reference no longer says which sector it is in.
    let mut model = doc.clone();
    model["sectors"][1]["reference"]["conditions"]
        .as_array_mut()
        .unwrap()
        .retain(|c| c["type"] != "z");
    rejected("unfixed-reference", model, "do not fix");
    // A repeated word is part of H: doubling one term breaks the translation.
    let mut model = doc.clone();
    let first = model["x_terms"][0].clone();
    model["x_terms"].as_array_mut().unwrap().push(first);
    for p in model["points"].as_array_mut().unwrap() {
        let c = p["x_coeffs"][0].clone();
        p["x_coeffs"].as_array_mut().unwrap().push(c);
    }
    rejected("repeated-word", model, "does not commute");
    let mut model = doc.clone();
    // A further qubit that only an X̃ term touches: an X-type stabilizer left unreduced.
    let n = model["n_eff"].as_u64().unwrap();
    model["n_eff"] = (n + 1).into();
    model["translation"]["columns"]
        .as_array_mut()
        .unwrap()
        .push(format!("{:#x}", 1u64 << n).into());
    model["x_terms"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({ "mask": format!("{:#x}", 1u64 << n), "coeff": "1/3" }));
    for p in model["points"].as_array_mut().unwrap() {
        p["x_coeffs"].as_array_mut().unwrap().push("1/3".into());
    }
    for s in model["sectors"].as_array_mut().unwrap() {
        s["dimension"] = (s["dimension"].as_u64().unwrap() * 2).into();
    }
    rejected("unreduced-x", model, "unreduced X-type stabilizer");
    // Two further qubits with -Z_a - Z_b + X_a X_b/3, in the sector Z_a Z_b = -1: there the
    // two Z terms cancel, and X_a X_b is a stabilizer the sector leaves unreduced.
    let mut model = doc.clone();
    let (a, b) = (1u64 << n, 1u64 << (n + 1));
    let hex = |m: u64| serde_json::Value::from(format!("{m:#x}"));
    model["n_eff"] = (n + 2).into();
    let columns = model["translation"]["columns"].as_array_mut().unwrap();
    columns.push(hex(a));
    columns.push(hex(b));
    for m in [a, b] {
        model["z_terms"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "mask": hex(m), "coeff": "-1" }));
    }
    model["x_terms"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({ "mask": hex(a | b), "coeff": "1/3" }));
    for p in model["points"].as_array_mut().unwrap() {
        let z = p["z_coeffs"].as_array_mut().unwrap();
        z.push("-1".into());
        z.push("-1".into());
        p["x_coeffs"].as_array_mut().unwrap().push("1/3".into());
    }
    for s in model["sectors"].as_array_mut().unwrap() {
        s["dimension"] = (s["dimension"].as_u64().unwrap() * 2).into();
        s["symmetries"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "mask": hex(a | b), "value": -1 }));
        let conditions = s["reference"]["conditions"].as_array_mut().unwrap();
        conditions.push(serde_json::json!({ "type": "z", "mask": hex(a), "eigenvalue": 1 }));
        conditions.push(serde_json::json!({ "type": "z", "mask": hex(b), "eigenvalue": -1 }));
    }
    rejected("cancelled-z", model, "unreduced X-type stabilizer");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Without any external solver: the oracle's own eigenvalues, written in the schema an
/// external solver returns, give the same verdict through the external path, and the
/// same mislabelled or tampered inputs are rejected.
#[test]
fn the_oracles_own_eigenvalues_round_trip_through_the_external_protocol() {
    let fixture = Fixture::new();
    let mut claim = fixture.claim(Precision::DoubleDouble, None);
    // A second ray: each ray's blocks carry that ray's own labels.
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    if let Claim::ExactDiagonalization(request) = &mut claim {
        request.rays.push(vec![q(1, 1), q(0, 1), q(0, 1)]);
    }
    let (internal, report) = EdOracle.check_with_report(&claim, &budget());
    let report = report.expect("a report");
    assert_eq!(internal, Verdict::Pass, "{report:?}");
    assert_eq!(report.energies.len(), claim_rays(&claim));
    assert_eq!(report.energies[1].ray, ["1", "0", "0"]);
    assert_ne!(
        report.energies[0].blocks[0].dimension, report.energies[1].blocks[0].dimension,
        "the rays reduce differently"
    );
    let docs = report.energies.clone();
    let (both, both_report) = EdOracle.check_external(&claim, &docs, &budget());
    assert_eq!(both, Verdict::Pass);
    assert_eq!(both_report.unwrap().sectors, report.sectors);
    // Each ray's document is bound to that ray's model.
    let mut swapped = docs.clone();
    swapped[0].model = docs[1].model.clone();
    swapped[1].model = docs[0].model.clone();
    assert!(
        reason(&EdOracle.check_external(&claim, &swapped, &budget()).0)
            .contains("is not the exported one")
    );
    assert!(
        reason(&EdOracle.check_external(&claim, &docs[1..], &budget()).0)
            .contains("no eigenvalues for ray (1, 1, 1)")
    );
    let mut claim = claim;
    if let Claim::ExactDiagonalization(request) = &mut claim {
        request.rays.truncate(1);
    }
    let energies = report.energies[0].clone();
    assert_eq!(energies.schema, weyl_oracle::protocol::ENERGIES_SCHEMA);
    assert_eq!(energies.blocks.len(), 3);
    for block in &energies.blocks {
        assert_eq!(block.energies.len(), default_t_values().len());
        let sector = report
            .sectors
            .iter()
            .find(|s| s.symmetry_values == block.symmetry_values && block.dimension == s.dimension)
            .expect("block is one of the report's sectors");
        assert_eq!(block.wilson, sector.loops.iter().cloned().collect());
    }
    // The document survives JSON, as an external solver would hand it back.
    let energies: ExternalEnergies =
        serde_json::from_str(&serde_json::to_string(&energies).unwrap()).unwrap();

    let (external, external_report) =
        EdOracle.check_external(&claim, std::slice::from_ref(&energies), &budget());
    let external_report = external_report.expect("a report");
    assert_eq!(external, Verdict::Pass, "{external_report:?}");
    assert_eq!(external_report.solver, report.solver);
    assert_eq!(external_report.sectors[..], report.sectors[..3]);
    for (a, b) in report.outcomes.iter().zip(&external_report.outcomes) {
        for (&(t, ra, ea), &(_, rb, eb)) in a.residuals.iter().zip(&b.residuals) {
            assert!(
                (ra - rb).abs() <= ea + eb + 1e-12,
                "{} t = {t}: {ra} vs {rb}",
                a.observable
            );
        }
    }

    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let bad = fixture.claim(Precision::DoubleDouble, Some((&[1, 2, 0], q(1, 64))));
    match EdOracle
        .check_external(&bad, std::slice::from_ref(&energies), &budget())
        .0
    {
        Verdict::Fail(diag) => assert_eq!(diag.first_bad_order, Some(3), "{}", diag.message),
        other => panic!("mutation at order 3 not rejected: {other:?}"),
    }

    let check = |energies: ExternalEnergies| {
        reason(&EdOracle.check_external(&claim, &[energies], &budget()).0)
    };
    let mut wrong = energies.clone();
    wrong.blocks[1].symmetry_values[0] *= -1;
    assert!(check(wrong).contains("symmetry eigenvalues"));
    let mut wrong = energies.clone();
    let top = wrong.blocks[2].wilson.get_mut("W_e^top").unwrap();
    *top = top.map(|v| -v);
    assert!(check(wrong).contains("W_e^top"));
    let mut wrong = energies.clone();
    wrong.blocks[2].dimension += 1;
    assert!(check(wrong).contains("dimension"));
    let mut wrong = energies.clone();
    wrong.blocks.retain(|b| b.sector != "vacuum");
    assert!(check(wrong).contains("no vacuum sector"));
    let mut wrong = energies.clone();
    wrong.blocks[0].energies[1].value = f64::NAN;
    assert!(check(wrong).contains("eigenvalue NaN"));
    let mut wrong = energies.clone();
    wrong.schema = "weyl.ed-energies/0".into();
    assert!(check(wrong).contains("unsupported schema"));
    // A level crossing after the first t: the branch followed is no longer the reference's.
    let mut wrong = energies.clone();
    wrong.blocks[1].energies[2].reference_overlap = Some(0.1);
    assert!(check(wrong).contains("reference-state weight"));
    // Blocks and loops the oracle does not ask for are not ignored, nor missing loops.
    let mut wrong = energies.clone();
    let extra = weyl_oracle::protocol::ExternalBlock {
        sector: "bogus".into(),
        ..energies.blocks[0].clone()
    };
    wrong.blocks.push(extra);
    assert!(check(wrong).contains("does not diagonalize"));
    let mut wrong = energies.clone();
    wrong.blocks[0].wilson.remove("W_e^top");
    assert!(check(wrong).contains("names loops"));
    let mut wrong = energies.clone();
    let top = wrong.blocks[0].wilson.remove("W_e^top").unwrap();
    wrong.blocks[0].wilson.insert("W_bogus".into(), top);
    assert!(check(wrong).contains("does not give W_e^top"));
    let mut wrong = energies.clone();
    wrong.blocks[1].energies[0].reference_overlap = Some(2.0);
    assert!(check(wrong).contains("outside [0, 1]"));
    let mut wrong = energies.clone();
    wrong.blocks[2].energies[2].reference_overlap = Some(f64::NAN);
    assert!(check(wrong).contains("outside [0, 1]"));
}

fn claim_rays(claim: &Claim) -> usize {
    match claim {
        Claim::ExactDiagonalization(request) => request.rays.len(),
        other => panic!("not an ED claim: {other:?}"),
    }
}

#[test]
fn quspin_compares_sw_clusters_along_the_exported_ray() {
    let Some(python) = quspin_python() else {
        eprintln!("skipped: set WEYL_PYTHON to Python with QuSpin");
        return;
    };
    let dir = scratch("sw");
    for (example, flags, dimension) in [
        (
            "hubbard_dimer_sw",
            vec!["--particles", "2", "--at", "t=1/10"],
            6,
        ),
        ("hubbard_chain", vec!["--particles", "6"], 924),
        ("heisenberg_dimer_sw", vec![], 16),
        ("kondo_dimer_sw", vec!["--particles", "2"], 24),
        ("heisenberg_alternating_sw", vec![], 256),
        (
            "holstein_dimer_sw",
            vec!["--boson-cutoff", "13", "--particles", "2"],
            1176,
        ),
    ] {
        let path = if example == "hubbard_chain" {
            let source = include_str!("../../../examples/hubbard_dimer_sw.weyl")
                .replace("of 2 sites", "of 6 sites")
                .replace("3−i", "7−i")
                .replace("O(t⁵)", "O(t³)");
            let path = dir.join("chain.weyl");
            std::fs::write(&path, source).unwrap();
            path
        } else {
            PathBuf::from(format!("../../examples/{example}.weyl"))
        };
        let run = Command::new(env!("CARGO_BIN_EXE_weylc"))
            .env("WEYL_PYTHON", &python)
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .arg("export-ed")
            .arg(&path)
            .args(flags)
            .arg("--quspin")
            .arg("--out")
            .arg(&dir)
            .output()
            .unwrap();
        assert!(
            run.status.code() == Some(if example == "holstein_dimer_sw" { 2 } else { 0 }),
            "{example}: {} {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("energies.json")).unwrap()).unwrap();
        assert_eq!(report["dimension"], dimension, "{example}");
        for level in report["outcomes"].as_array().unwrap() {
            let coverage = &level["coefficient_coverage"][0];
            assert_eq!(coverage["through"], level["known_order"]);
            assert_eq!(coverage["verdict"], level["status"]);
        }
        if example == "holstein_dimer_sw" {
            assert_eq!(report["outcomes"][0]["status"], "inconclusive");
        }
        let rows = report["spectra"].as_array().unwrap();
        assert_eq!(rows.len(), default_t_values().len());
        if example == "hubbard_dimer_sw" {
            let e = rows.last().unwrap()["bare"][0][0].as_f64().unwrap();
            assert!((e - (1.0 - 1.16_f64.sqrt()) / 2.0).abs() < 1e-12);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
