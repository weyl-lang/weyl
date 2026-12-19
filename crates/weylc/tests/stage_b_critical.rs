//! Stage B critical analysis: `estimate (x_c, zν) from Δ at J = …, κ₁ = …, κ₂ = … by
//! dlog-Padé in x` slices the multi-parameter table of `Δ` at fixed `J` and fixed small
//! parameters, and extrapolates the resulting series in `x`.
//!
//! What must hold whatever the order: at `κ = 0` the slice is the formal substitution and
//! reproduces Stage A exactly, `x_c = zν = 1` included; away from it the truncation of the
//! table in the fixed small parameters stays on every label, beside the extrapolation
//! source; and the spread of the approximant family never satisfies an uncertainty gate.

use weyl_types::Trunc;
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

/// Total order of the Stage B tables in the routine run; `WEYL_TEST_STAGE_B_ORDER` raises it.
fn alt_order() -> u32 {
    std::env::var("WEYL_TEST_STAGE_B_ORDER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5)
}

/// The points, as written in the `at` clauses, for one `J`: the origin (once implicit,
/// once explicit), κ₁ alone, κ₂ alone and both.
fn points(j: u32) -> Vec<String> {
    vec![
        format!("J = {j}"),
        format!("J = {j}, κ₁ = 0, κ₂ = 0"),
        format!("J = {j}, κ₁ = 1/100"),
        format!("J = {j}, κ₂ = 1/200"),
        format!("J = {j}, κ₁ = 1/100, κ₂ = 1/200"),
    ]
}

fn run(extra: &str) -> weylc::PipelineReport {
    let n = alt_order();
    let mut plan = weylc::PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order_limit": n }),
    );
    plan.insert("oracle.ed".into(), serde_json::json!({ "size_l": 6 }));
    CompileSession::from_source("toric_boundary_stage_b.weyl", format!("{TORIC}\n{extra}"))
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap()
}

#[test]
fn primary_point_carries_the_missing_orders_from_energy_to_estimate() {
    let source = TORIC.split("compare H_eff").next().unwrap().replace(
        "at κ₁ = κ₂ = 0,  to total order 10 in (x, κ₁, κ₂) otherwise",
        "at J = 2, κ₁ = 1/100, κ₂ = 0",
    );
    let session = CompileSession::from_source(
        "point.weyl",
        format!("{source}\ncompare H_eff with free fermions at κ₁ = κ₂ = 0\n"),
    );
    let mut plan = weylc::PlanOverrides::new();
    plan.insert("cluster.eval".into(), serde_json::json!({"order_limit": 3}));
    let report = session
        .run_pipeline_with(&plan, Default::default())
        .unwrap();
    assert_eq!(report.status(), "completed", "{:?}", report.telemetry);
    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.free_fermion" && v.is_pass())
    );
    assert!(!report.hir.types.named_types["Δ"].err.epi.is_exact());
    let density = report.series.iter().find(|s| s.name == "e₀").unwrap();
    let weyl_tir::TirKernel::SeriesTable { coeffs, err, .. } = &density.kernel else {
        panic!()
    };
    assert_eq!(
        coeffs[0],
        weyl_num::Rational::new_i64(-40001, 40000).unwrap()
    );
    assert_eq!(err.trunc, Trunc::total_trunc(&["x", "κ₁"], 4));
    let slice = density.slice.as_ref().unwrap();
    assert_eq!(slice.point, "J = 2, κ₁ = 1/100");
    assert_eq!(slice.coefficient_errors.len(), 4);
    for (i, e) in slice.coefficient_errors.iter().enumerate() {
        assert_eq!(e.trunc, Trunc::box_trunc(&[("κ₁", 4 - i as u32)]));
        assert!(!e.epi.is_exact());
    }
    let estimate = report
        .estimates
        .iter()
        .find(|e| e.name == "x_c @ J = 2, κ₁ = 1/100")
        .unwrap();
    assert_eq!(estimate.err.trunc, Trunc::box_trunc(&[("κ₁", 4)]));
    assert!(estimate.err.to_string().contains("TruncationAt(κ₁^4)"));
    assert!(estimate.err.to_string().contains("PadeSpread"));
    assert!(estimate.certified_bound.is_none());
    let required = CompileSession::from_source(
        "uncertainty.weyl",
        format!("{source}\nrequire uncertainty of Δ < 10⁻³\n"),
    );
    let diagnostics = required
        .run_pipeline_with(&plan, Default::default())
        .unwrap_err();
    assert!(
        diagnostics
            .iter()
            .any(|d| d.message.contains("TruncationAt(κ₁^4)")
                && d.message.contains("certified error bound")),
        "{diagnostics:?}"
    );
}

#[test]
fn fixed_kappa_slices_extrapolate_with_their_labels() {
    let n = alt_order();
    let mut extra = String::new();
    for j in [1, 2] {
        for p in points(j) {
            extra.push_str(&format!(
                "estimate (zν, x_c) from Δ at {p} by dlog-Padé in x\n"
            ));
        }
    }
    let report = run(&extra);

    let estimate = |name: &str| {
        report
            .estimates
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| {
                let have: Vec<&str> = report.estimates.iter().map(|e| e.name.as_str()).collect();
                panic!("no estimate `{name}`; have {have:?}")
            })
    };
    let slice = |point: &str| {
        report
            .critical
            .iter()
            .find(|c| c.point == point)
            .unwrap_or_else(|| panic!("no slice at {point}"))
    };
    let stage_a_x_c = estimate("x_c");
    assert_eq!(stage_a_x_c.agreed_rational.as_deref(), Some("1"));

    for j in [1, 2] {
        for p in points(j) {
            let c = slice(&p);
            assert_eq!(c.source, format!("Δ @ J = {j}"));
            assert_eq!(c.coeffs.len(), n as usize + 1, "{p}");
            let origin = c.at.iter().all(|(_, v)| v.is_zero());
            let x_c = estimate(&format!("x_c @ {p}"));
            let z_nu = estimate(&format!("zν @ {p}"));
            for e in [x_c, z_nu] {
                assert_eq!(e.certified_bound, None, "{}", e.name);
                assert!(
                    e.err.to_string().contains("PadeSpread"),
                    "{}: {}",
                    e.name,
                    e.err
                );
            }
            let est = c.outcome.as_ref().expect("an estimate");
            assert_eq!((x_c.value, z_nu.value), (est.x_c, est.z_nu));
            eprintln!(
                "{p}: x_c = {:.6} ± {:.1e}, zν = {:.4} ± {:.1e} ({} approximants, {} rejected); {}",
                est.x_c,
                est.x_c_spread,
                est.z_nu,
                est.z_nu_spread,
                est.family.len(),
                est.rejected.len(),
                c.estimate_err
            );
            if origin {
                // The formal substitution κ = 0: Stage A exactly, through every order the
                // slice has, and its exact critical point.
                assert_eq!(c.stage_a_orders, Some(n as usize + 1), "{p}");
                assert_eq!(c.err.trunc, Trunc::box_trunc(&[("x", n + 1)]), "{p}");
                assert!(!c.estimate_err.to_string().contains("TruncationAt"), "{p}");
                assert_eq!(x_c.agreed_rational.as_deref(), Some("1"), "{p}");
                assert_eq!(z_nu.agreed_rational.as_deref(), Some("1"), "{p}");
            } else {
                assert_eq!(c.stage_a_orders, None, "{p}");
                // The table's total-order remainder in every nonzero κ stays on the slice:
                // it is not a pure `Box{x: N}`.
                assert_ne!(c.err.trunc, Trunc::box_trunc(&[("x", n + 1)]), "{p}");
                for (name, value) in &c.at {
                    let kept = c.err.trunc.vars.index_of(name).is_some();
                    assert_eq!(kept, !value.is_zero(), "{p}: {name} in {}", c.err.trunc);
                    let source = c
                        .estimate_err
                        .to_string()
                        .contains(&format!("TruncationAt({name}"));
                    assert_eq!(source, !value.is_zero(), "{p}: {}", c.estimate_err);
                }
                assert!(
                    est.x_c.is_finite() && est.x_c > 0.0,
                    "{p}: x_c = {}",
                    est.x_c
                );
                // Acceptance is on x_c; zν need only agree with 1 within the family spread.
                eprintln!(
                    "  zν − 1 = {:.2e}, spread {:.2e}",
                    est.z_nu - 1.0,
                    est.z_nu_spread
                );
                assert!(
                    (est.z_nu - 1.0).abs() <= est.z_nu_spread + 1e-12,
                    "{p}: zν = {} ± {}",
                    est.z_nu,
                    est.z_nu_spread
                );
                // A small κ moves the critical point only a little from the Stage A value.
                assert!((est.x_c - 1.0).abs() < 0.2, "{p}: x_c = {}", est.x_c);
            }
        }
    }
}

/// Order of the `J → ∞` run; `WEYL_TEST_J_LIMIT_ORDER` raises it.
fn limit_order() -> u32 {
    std::env::var("WEYL_TEST_J_LIMIT_ORDER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3)
}

#[test]
fn the_j_limit_is_exact_and_is_stage_a() {
    // At `J = ∞` the boundary's κ couplings decouple: every coefficient, reconstructed as
    // an exact rational function of J and taken to infinity, leaves no κ monomial, and the
    // slice is the Stage A series with its exact critical point.
    let n = limit_order();
    let mut plan = weylc::PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": n, "alt_order": n, "integer_values": [1, "∞"] }),
    );
    plan.insert("oracle.ed".into(), serde_json::json!({ "size_l": 6 }));
    let extra = "estimate (x_c, zν) from Δ at J = ∞ by dlog-Padé in x\n\
                 estimate (x_c, zν) from Δ at J = ∞, κ₁ = 1/100 by dlog-Padé in x\n";
    let report =
        CompileSession::from_source("toric_boundary_j_limit.weyl", format!("{TORIC}\n{extra}"))
            .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
            .unwrap();
    let table = report
        .series
        .iter()
        .find(|s| s.name == "Δ @ J = ∞")
        .unwrap_or_else(|| {
            let have: Vec<&str> = report.series.iter().map(|s| s.name.as_str()).collect();
            panic!("no `Δ @ J = ∞`; have {have:?}")
        });
    assert_eq!(table.fixed.get("J"), Some(&weylc::IntegerPoint::INFINITY));
    let weyl_tir::TirKernel::MultiSeriesTable { vars, terms, err } = &table.kernel else {
        panic!("not a table: {:?}", table.kernel)
    };
    assert_eq!(
        *err,
        weyl_types::Err::perturbative(Trunc::total_trunc(
            &vars.iter().map(String::as_str).collect::<Vec<_>>(),
            n + 1
        ))
    );
    let x = vars.iter().position(|v| v == "x").expect("x is a variable");
    // At finite J the κ couplings do enter: the limit is not vacuous.
    let at_one = report
        .series
        .iter()
        .find(|s| s.name == "Δ @ J = 1")
        .expect("Δ @ J = 1");
    let weyl_tir::TirKernel::MultiSeriesTable { terms: finite, .. } = &at_one.kernel else {
        panic!("not a table")
    };
    assert!(
        finite
            .iter()
            .any(|(m, _)| m.iter().enumerate().any(|(i, e)| i != x && *e > 0)),
        "no κ monomial at J = 1"
    );
    let limit = report
        .graph
        .nodes
        .iter()
        .find_map(|(_, node)| node.params.get("integer_limit"))
        .expect("the reconstruction is reported");
    eprintln!("{limit}");
    for (m, c) in terms {
        assert!(
            m.iter().enumerate().all(|(i, e)| i == x || *e == 0),
            "κ monomial {m:?} survives at J = ∞ with {c}"
        );
    }
    for point in ["J = ∞", "J = ∞, κ₁ = 1/100"] {
        let c = report
            .critical
            .iter()
            .find(|c| c.point == point)
            .unwrap_or_else(|| panic!("no slice at {point}"));
        assert_eq!(c.source, "Δ @ J = ∞");
        let x_c = report
            .estimates
            .iter()
            .find(|e| e.name == format!("x_c @ {point}"))
            .expect("x_c");
        assert_eq!(x_c.agreed_rational.as_deref(), Some("1"), "{point}");
    }
    let origin = report.critical.iter().find(|c| c.point == "J = ∞").unwrap();
    assert_eq!(origin.stage_a_orders, Some(n as usize + 1));
}

#[test]
fn the_family_spread_does_not_satisfy_an_uncertainty_gate() {
    // The spread is a diagnostic: it cannot satisfy the gate, however small it is.
    let src = format!(
        "{TORIC}\nestimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100 by dlog-Padé in x\n\
         require uncertainty of x_c at J = 1, κ₁ = 1/100 < 10⁻¹\n"
    );
    let mut plan = weylc::PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 3, "alt_order": 3 }),
    );
    plan.insert("oracle.ed".into(), serde_json::json!({ "size_l": 6 }));
    let err = CompileSession::from_source("gate.weyl", &src)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .expect_err("a spread is not a certified bound");
    let text = format!("{err:?}");
    assert!(
        text.contains("no certified error bound for `x_c @ J = 1, κ₁ = 1/100`"),
        "{text}"
    );
}

#[test]
fn a_point_without_a_table_is_pending() {
    let report = run("estimate (x_c, zν) from Δ at J = 3, κ₁ = 1/100 by dlog-Padé in x\n");
    assert!(!report.estimates.iter().any(|e| e.name.contains("J = 3")));
    let pending = report
        .telemetry
        .iter()
        .filter(|r| r.status == "needs_more")
        .flat_map(|r| r.hints.iter())
        .any(|h| h.contains("J = 3") && h.contains("integer_values"));
    assert!(
        pending,
        "{:?}",
        report
            .telemetry
            .iter()
            .map(|r| &r.hints)
            .collect::<Vec<_>>()
    );
}

#[test]
fn malformed_points_are_rejected() {
    for (clause, why) in [
        ("J = 1, x = 1/2", "extrapolation variable"),
        ("J = 1/2", "positive integer"),
        ("J = 1, κ₁ = 1/100, κ₁ = 0", "fixed twice"),
        ("J = 1, κ₁ = abc", "not a known `estimate` statement"),
        ("J = 1, L = 3", "neither"),
    ] {
        let src = format!("{TORIC}\nestimate (x_c, zν) from Δ at {clause} by dlog-Padé in x\n");
        let err = CompileSession::from_source("bad.weyl", &src)
            .run_pipeline_with(
                &weylc::PlanOverrides::new(),
                weyl_mcp::SessionBudget::default(),
            )
            .expect_err(clause);
        let text = format!("{err:?}");
        assert!(text.contains(why), "{clause}: {text}");
    }
}
