//! The ED oracle on the Stage B series, at a size the routine
//! test suite affords: total order 5 on a ring of 8 cells in double-double.

use weyl_oracle::Verdict;
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn plan(alt_order: u32, size_l: u32) -> weylc::PlanOverrides {
    let mut plan = weylc::PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 6, "alt_order": alt_order }),
    );
    plan.insert(
        "oracle.ed".into(),
        serde_json::json!({ "size_l": size_l, "order": alt_order }),
    );
    plan
}

#[test]
fn stage_b_series_agree_with_exact_diagonalization() {
    let source = TORIC.replace("define Δ", "define ε(k) ≔ one-particle dispersion of H_eff\ndefine shifted ≔ E_bulk + L\ndefine other ≔ (⟨vac| H_eff |vac⟩ − shifted) / L\ndefine Δ");
    let report = CompileSession::from_source("toric_boundary.weyl", source)
        .run_pipeline_with(&plan(5, 8), weyl_mcp::SessionBudget::default())
        .unwrap();
    let (_, verdict) = report
        .verdicts
        .iter()
        .find(|(name, _)| name == "oracle.ed")
        .expect("the ED oracle ran");
    let rec = report
        .telemetry
        .iter()
        .find(|r| r.node == "oracle.ed")
        .expect("telemetry of the ED oracle");
    let oracle = rec.oracle.as_ref().unwrap();
    eprintln!("{}", serde_json::to_string_pretty(oracle).unwrap());
    assert_eq!(*verdict, Verdict::Pass, "{:?}", rec.hints);
    assert_eq!(oracle.size_l, Some(8));
    assert_eq!(oracle.precision.as_deref(), Some("double-double"));
    let comparisons = oracle.comparisons.as_ref().unwrap().as_array().unwrap();
    assert_eq!(comparisons.len(), 60);
    assert!(comparisons.iter().all(|row| {
        let range = &row["coefficient_coverage"][0];
        range["through"] == row["known_order"] && range["verdict"] == "pass"
    }));
    assert!(
        comparisons
            .iter()
            .any(|c| c["observable"].as_str().unwrap().starts_with("ε(π)"))
    );
    assert!(
        comparisons
            .iter()
            .any(|c| c["observable"].as_str().unwrap().starts_with("other"))
    );
    for c in comparisons {
        assert_eq!(c["status"], "pass", "{c}");
    }
    // The sectors are the ones the program states: W_e^top = +1 for the vacuum, −1 for
    // the particle, whose gap was compared at both momenta.
    let sectors = oracle.sectors.as_ref().unwrap();
    assert_eq!(sectors["vacuum"]["momentum"], "0");
    assert_eq!(sectors["vacuum"]["wilson_top"], 1);
    assert_eq!(sectors["excitation"]["wilson_top"], -1);
    assert_eq!(
        sectors["excitation"]["momentum"],
        serde_json::json!(["0", "pi"])
    );
    assert_eq!(sectors["excitation"]["band"], "P");
    // The reduction was checked against the compiled microscopic Hamiltonian, once per J.
    let controls = oracle
        .unreduced_control
        .as_ref()
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(controls.len(), 2);
    for c in controls {
        assert_eq!(c["agrees"], true, "{c}");
        assert_eq!(c["report"]["qubits"], 18);
        assert_eq!(c["report"]["points"].as_array().unwrap().len(), 2);
    }
}

/// Mutation test: a series with one wrong coefficient must be rejected,
/// and the order of the damage reported.
#[test]
fn mutated_series_is_rejected_with_its_order() {
    use smol_str::SmolStr;
    use weyl_num::Rational;
    use weyl_oracle::ed::Momentum;
    use weyl_oracle::protocol::{EdObservable, EdQuantity, default_t_values};
    use weyl_oracle::{Budget, Claim, EdOracle, protocol::EdClaim};
    use weyl_tir::{Precision, TirKernel};
    use weylc::SeriesKind;

    let mut plan = plan(5, 8);
    // Only the series are needed here; the oracle is called by hand below.
    plan.insert(
        "oracle.ed".into(),
        serde_json::json!({ "size_l": 8, "rays": [["1", "0", "0"]] }),
    );
    let report = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap();
    let gap = report
        .series
        .iter()
        .find(|s| {
            s.fixed.get("J").and_then(|v| v.value()) == Some(2)
                && matches!(&s.kind, SeriesKind::DispersionPoint { momentum, .. } if momentum == "0")
        })
        .expect("Δ at J = 2");
    let TirKernel::MultiSeriesTable { vars, terms, err } = &gap.kernel else {
        panic!("multi-parameter series expected")
    };
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let request = |terms: Vec<(Vec<u32>, Rational)>| {
        Claim::ExactDiagonalization(Box::new(EdClaim {
            sir: weyl_hir::lower_to_sir(&report.hir).0,
            lattice: report.hir.lattice.clone(),
            z_loops: Vec::new(),
            size_l: 8,
            height_w: 2,
            vars: vars.iter().map(SmolStr::new).collect(),
            fixed: [(SmolStr::new("J"), Rational::from_i64(2))]
                .into_iter()
                .collect(),
            observables: vec![EdObservable {
                name: "Δ".to_string(),
                quantity: EdQuantity::Gap {
                    momentum: Momentum::Zero,
                },
                series: TirKernel::multi_series(vars.clone(), terms, err.clone()),
            }],
            band: None,
            rays: vec![vec![q(1, 1), q(1, 1), q(1, 1)]],
            t_values: default_t_values(),
            precision: Precision::DoubleDouble,
        }))
    };
    let budget = Budget {
        max_wall_ms: 600_000,
        max_mem_bytes: 4 << 30,
        ..Budget::default()
    };
    let mut cache = weyl_oracle::protocol::EdEnergyCache::default();
    let mut work = weyl_oracle::protocol::EdWork::default();
    let (verdict, report_ok) =
        EdOracle.check_cached(&request(terms.clone()), &budget, &mut cache, &mut work);
    assert_eq!(verdict, Verdict::Pass, "{report_ok:?}");
    assert_eq!(report_ok.unwrap().band.as_deref(), Some("P"));

    // An additional sample on the same ray needs only its vacuum and particle solves.
    let mut extended = request(terms.clone());
    let Claim::ExactDiagonalization(req) = &mut extended else {
        unreachable!()
    };
    req.t_values.push(q(1, 5));
    let mut extra = weyl_oracle::protocol::EdWork::default();
    let (_, extended_report) = EdOracle.check_cached(&extended, &budget, &mut cache, &mut extra);
    assert!(extended_report.is_some());
    assert_eq!(extra.solves, 2);
    assert_eq!(extra.energy_hits, work.solves);

    // x·κ₁² (order 3) and x²·κ₁²·κ₂ (order 5), each off by a small rational.
    for (exps, order) in [(vec![1u32, 2, 0], 3u32), (vec![2, 2, 1], 5)] {
        let mut bad = terms.clone();
        let slot = bad
            .iter_mut()
            .find(|(e, _)| *e == exps)
            .expect("term present");
        slot.1 = slot.1.clone() + q(1, 64);
        let mut repeated = weyl_oracle::protocol::EdWork::default();
        let (verdict, _) = EdOracle.check_cached(&request(bad), &budget, &mut cache, &mut repeated);
        assert_eq!(repeated.solves, 0);
        assert_eq!(repeated.energy_hits, work.solves);
        match verdict {
            Verdict::Fail(diag) => {
                assert_eq!(diag.first_bad_order, Some(order), "{}", diag.message);
                assert_eq!(diag.expected_slope, Some(6.0));
            }
            other => panic!("mutation at order {order} not rejected: {other:?}"),
        }
    }
}

/// The benchmark exactly as its source states it: Stage A to O(x¹⁵), Stage B to total
/// order 10, exact diagonalization on L = 12, W = 2. Nothing is overridden.
#[test]
#[ignore = "nightly: about 25 minutes and 3 GB"]
fn the_benchmark_as_written_passes_both_oracles() {
    let budget = weyl_mcp::SessionBudget {
        wall_minutes: 90,
        ..weyl_mcp::SessionBudget::default()
    };
    let report = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .run_pipeline_with(&weylc::PlanOverrides::new(), budget)
        .unwrap();
    for oracle in ["oracle.free_fermion", "oracle.ed"] {
        let (_, verdict) = report
            .verdicts
            .iter()
            .find(|(name, _)| name == oracle)
            .unwrap_or_else(|| panic!("{oracle} ran"));
        assert_eq!(*verdict, Verdict::Pass, "{oracle}");
    }
    let rec = report
        .telemetry
        .iter()
        .find(|r| r.node == "oracle.ed")
        .unwrap();
    let oracle = rec.oracle.as_ref().unwrap();
    assert_eq!(oracle.size_l, Some(12));
}

/// The program states its sectors; a statement the oracle's sectors do not satisfy makes
/// the comparison inconclusive, whatever the residuals are.
#[test]
fn a_misstated_sector_is_not_compared() {
    for (from, to, needle) in [
        (
            "vacuum sector (k = 0",
            "vacuum sector (k = π",
            "requested k = π",
        ),
        ("W_e^top = +1", "W_e^top = 0", "requires eigenvalue"),
        (
            "vacuum sector (k = 0, W_e^top = +1)",
            "vacuum sector (k = 0, W_e^top = −1)",
            "has W_e^top = +1",
        ),
        (
            "one-particle sector (k, W_e^top = −1)",
            "one-particle sector (k, W_e^bottom = +1)",
            "W_e^bottom = -1",
        ),
        (
            "vacuum sector (k = 0, W_e^top = +1)",
            "vacuum sector (k = 0, W_m^top = +1)",
            "cannot construct",
        ),
    ] {
        assert!(TORIC.contains(from));
        let source = TORIC.replace(from, to);
        let report = CompileSession::from_source("toric_boundary.weyl", source)
            .run_pipeline_with(&plan(4, 6), weyl_mcp::SessionBudget::default())
            .unwrap();
        let (_, verdict) = report
            .verdicts
            .iter()
            .find(|(n, _)| n == "oracle.ed")
            .unwrap();
        match verdict {
            Verdict::Inconclusive { reason, .. } => assert!(reason.contains(needle), "{reason}"),
            other => panic!("{to}: expected an inconclusive verdict, got {other:?}"),
        }
    }
}
