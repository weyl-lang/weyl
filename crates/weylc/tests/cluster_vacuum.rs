//! `cluster.eval` end to end: the strip evaluator must reproduce the Stage A series
//! from the pCUT tables alone, and its error paths must reject models it cannot expand.
//!
//! The free-fermion oracle supplies the reference coefficients *only* inside these tests;
//! the evaluator never sees them.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_hir::{ParamPoly, SirModel};
use weyl_num::Rational;
use weyl_oracle::{FreeFermionOracle, Verdict};
use weyl_series::PcutExpansion;
use weyl_series::cluster::{
    ClusterError, ParamRoles, integer_family, one_particle_series, vacuum_energy_series,
};
use weyl_tir::TirKernel;
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");
const GAUGE: &str = include_str!("../../../examples/toric_gauge_combinators.weyl");

/// Orders checked directly against the evaluator; the pipeline test covers the full O(x¹⁵).
const ORD: u32 = 10;

fn toric_sir() -> (SirModel, weyl_hir::Lattice) {
    let c = CompileSession::from_source("toric_boundary.weyl", TORIC).check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    (sir, c.hir.lattice.clone())
}

fn roles() -> ParamRoles {
    ParamRoles::single("x", &["κ₁", "κ₂"], &["J"])
}

fn mono(vars: &[(&str, u32)], c: i64) -> (BTreeMap<SmolStr, u32>, Rational) {
    (
        vars.iter().map(|(v, e)| (SmolStr::new(v), *e)).collect(),
        Rational::from_i64(c),
    )
}

/// The perturbation template linear in `x`.
fn x_term(sir: &mut SirModel) -> &mut ParamPoly {
    &mut sir
        .terms
        .iter_mut()
        .find(|t| !t.tags.is_unperturbed && t.coeff.terms.iter().any(|(m, _)| m.contains_key("x")))
        .expect("x perturbation")
        .coeff
}

#[test]
fn stage_a_matches_free_fermions_order_by_order() {
    let (sir, lattice) = toric_sir();
    let tables = PcutExpansion::with_order(&[-2, 0, 2], ORD);
    let vs = vacuum_energy_series(&sir, &lattice, &roles(), ORD, &tables, None).unwrap();
    assert_eq!(vs.requested, ORD);
    assert_eq!(vs.reached, ORD);
    assert_eq!(vs.epsilon_0, 2);
    // Order 0 is e_ref/L_c, which still carries the bulk energy; orders ≥ 1 are pure
    // boundary physics and must equal the exact free-fermion coefficients.
    for k in 1..=ORD {
        assert_eq!(
            vs.per_cell[k as usize],
            FreeFermionOracle::exact_e0_coeff(k),
            "order {k}"
        );
    }
    // J-independence was established at two integer assignments.
    assert_eq!(vs.e_ref.len(), 2);
    for (k, &n) in vs.primes_per_order.iter().enumerate().skip(1) {
        assert!(n >= 1, "order {k} had no primes");
    }
}

#[test]
fn stage_a_hopping_matches_free_fermions_order_by_order() {
    let ord: u32 = std::env::var("WEYL_TEST_HOP_ORDER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let (sir, lattice) = toric_sir();
    let tables = PcutExpansion::with_order(&[-2, 0, 2], ord);
    let vs = vacuum_energy_series(&sir, &lattice, &roles(), ord, &tables, None).unwrap();
    let t0 = std::time::Instant::now();
    let hs = one_particle_series(&sir, &lattice, &roles(), ord, &tables, &vs, None).unwrap();
    eprintln!(
        "one-particle order {ord}: {:?}, ring {:?}, per order {:?} ms, ball {} states radius {}, peak {}",
        t0.elapsed(),
        hs.strip,
        hs.stats.wall_ms_per_order,
        hs.stats.ball_states,
        hs.stats.ball_radius,
        hs.stats.states_peak
    );
    assert_eq!(hs.reached, ord);
    assert_eq!(hs.band, "P");
    assert_eq!(hs.band_row, 0);
    assert_eq!(hs.hops.len(), 2 * ord as usize + 1);
    for (&d, series) in &hs.hops {
        for (k, c) in series.iter().enumerate() {
            assert_eq!(
                *c,
                FreeFermionOracle::exact_hopping_coeff(d, k as u32),
                "t_{d} at order {k}"
            );
        }
    }
    // ω(0) = 2(1 − x) exactly: every higher order cancels between the hops.
    for (k, c) in hs.omega_zero().iter().enumerate() {
        assert_eq!(
            *c,
            FreeFermionOracle::exact_gap_coeff(k as u32),
            "gap order {k}"
        );
    }
}

/// Stage B: all three parameters, `J` fixed. The pure-`x` monomials must reproduce Stage A,
/// the ring and chain-segment vacuum energies must agree monomial by monomial (checked
/// inside the evaluator), and the κ couplings must enter at the orders the model fixes.
#[test]
fn stage_b_reduces_to_stage_a_and_has_kappa_corrections() {
    let ord: u32 = std::env::var("WEYL_TEST_STAGE_B_ORDER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let (sir, lattice) = toric_sir();
    for j in [1i64, 2] {
        let roles = ParamRoles {
            vars: vec!["x".into(), "κ₁".into(), "κ₂".into()],
            zeroed: vec![],
            integers: vec!["J".into()],
            fixed: Some([("J".into(), j)].into_iter().collect()),
        };
        let dq = weyl_series::cluster::delta_q_values(&sir, &lattice, &roles).unwrap();
        let expect: Vec<i32> = if j == 1 {
            vec![-2, -1, 0, 1, 2]
        } else {
            vec![-4, -2, 0, 2, 4]
        };
        assert_eq!(dq, expect, "ΔQ rule at J = {j}");
        let tables = PcutExpansion::with_order(&dq, ord);
        let t0 = std::time::Instant::now();
        let vs = vacuum_energy_series(&sir, &lattice, &roles, ord, &tables, None).unwrap();
        let t_vac = t0.elapsed();
        let hs = one_particle_series(&sir, &lattice, &roles, ord, &tables, &vs, None).unwrap();
        eprintln!(
            "stage B J={j} order {ord}: vacuum {t_vac:?} {:?} ms, hopping {:?} ms, strip {:?}/{:?}, peak {}/{}",
            vs.stats.wall_ms_per_order,
            hs.stats.wall_ms_per_order,
            vs.strip,
            hs.strip,
            vs.stats.states_peak,
            hs.stats.states_peak
        );
        assert_eq!(vs.reached, ord);
        assert_eq!(hs.reached, ord);
        assert_eq!(hs.band, "P");
        for k in 1..=ord {
            assert_eq!(
                vs.terms[&vec![k, 0, 0]],
                FreeFermionOracle::exact_e0_coeff(k),
                "e₀ at x^{k}"
            );
        }
        for (&d, terms) in &hs.terms {
            for k in 0..=ord {
                let got = terms
                    .get(&vec![k, 0, 0])
                    .cloned()
                    .unwrap_or_else(Rational::zero);
                assert_eq!(
                    got,
                    FreeFermionOracle::exact_hopping_coeff(d, k),
                    "t_{d} at x^{k}"
                );
            }
        }
        // Each κ acts an even number of times in the vacuum and one-particle blocks: a
        // single Z(d) leaves one e behind, a single Z(h) two.
        for (mono, c) in vs.terms.iter().chain(hs.terms.values().flatten()) {
            if !c.is_zero() {
                assert_eq!(mono[1] % 2, 0, "odd power of κ₁ in {mono:?}");
            }
        }
        // Second order in each κ: one virtual e (cost 2J) or a pair (cost 4J) per cell.
        assert_eq!(
            vs.terms[&vec![0, 2, 0]],
            Rational::new_i64(-1, 2 * j).unwrap()
        );
        assert_eq!(
            vs.terms[&vec![0, 0, 2]],
            Rational::new_i64(-1, 4 * j).unwrap()
        );
        // The boundary coupling changes from order x κ₁² on.
        let hop1 = &hs.terms[&1];
        assert!(
            hop1.get(&vec![1, 2, 0]).is_some_and(|c| !c.is_zero()),
            "{hop1:?}"
        );
        assert!(hop1.get(&vec![1, 1, 0]).is_none());
    }
}

#[test]
fn rejects_unclassified_parameter() {
    let (sir, lattice) = toric_sir();
    let mut r = roles();
    r.integers.clear();
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let e = vacuum_energy_series(&sir, &lattice, &r, 2, &tables, None).unwrap_err();
    assert!(matches!(e, ClusterError::Coefficient { .. }), "{e}");
}

#[test]
fn rejects_nonlinear_perturbation() {
    let (mut sir, lattice) = toric_sir();
    *x_term(&mut sir) = ParamPoly {
        terms: vec![mono(&[("x", 2)], -1)],
    };
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let e = vacuum_energy_series(&sir, &lattice, &roles(), 2, &tables, None).unwrap_err();
    assert!(matches!(e, ClusterError::Coefficient { .. }), "{e}");
}

#[test]
fn rejects_perturbation_depending_on_integer_parameter() {
    let (mut sir, lattice) = toric_sir();
    *x_term(&mut sir) = ParamPoly {
        terms: vec![mono(&[("x", 1), ("J", 1)], -1)],
    };
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let e = vacuum_energy_series(&sir, &lattice, &roles(), 2, &tables, None).unwrap_err();
    assert!(matches!(e, ClusterError::ParameterDependence(_)), "{e}");
}

/// `(J − 1)(J − 2)(J − 3)`: zero at the three sample points, so only the symbolic
/// coefficient tells it from nothing.
fn vanishing_at_samples(extra: &[(&str, u32)]) -> Vec<(BTreeMap<SmolStr, u32>, Rational)> {
    [(3, 1), (2, -6), (1, 11), (0, -6)]
        .iter()
        .map(|&(k, c)| {
            let mut vars = extra.to_vec();
            if k > 0 {
                vars.push(("J", k));
            }
            mono(&vars, c)
        })
        .collect()
}

#[test]
fn integer_family_reads_the_symbolic_coefficients() {
    let (sir, lattice) = toric_sir();
    assert!(integer_family(&sir, &lattice, &roles(), "J").is_ok());
    // An H₀ weight that agrees with the affine one at J = 1, 2, 3 but is cubic.
    let mut cubic = sir.clone();
    let h0 = cubic
        .terms
        .iter_mut()
        .find(|t| t.tags.is_unperturbed && t.coeff.terms.iter().any(|(m, _)| m.contains_key("J")))
        .unwrap();
    h0.coeff.terms.extend(vanishing_at_samples(&[]));
    let e = integer_family(&cubic, &lattice, &roles(), "J").unwrap_err();
    assert!(matches!(e, ClusterError::Coefficient { .. }), "{e}");
    // A perturbation amplitude that depends on J only away from the samples.
    let mut dependent = sir;
    x_term(&mut dependent)
        .terms
        .extend(vanishing_at_samples(&[("x", 1)]));
    let e = integer_family(&dependent, &lattice, &roles(), "J").unwrap_err();
    assert!(matches!(e, ClusterError::ParameterDependence(_)), "{e}");
}

#[test]
fn rejects_unperturbed_term_depending_on_expansion_variable() {
    let (mut sir, lattice) = toric_sir();
    let h0 = sir
        .terms
        .iter_mut()
        .find(|t| t.tags.is_unperturbed)
        .unwrap();
    h0.coeff.terms.push(mono(&[("x", 1)], 1));
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let e = vacuum_energy_series(&sir, &lattice, &roles(), 2, &tables, None).unwrap_err();
    assert!(matches!(e, ClusterError::Coefficient { .. }), "{e}");
}

#[test]
fn expired_deadline_stops_at_last_complete_order() {
    let (sir, lattice) = toric_sir();
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 6);
    let vs = vacuum_energy_series(
        &sir,
        &lattice,
        &roles(),
        6,
        &tables,
        Some(std::time::Instant::now()),
    )
    .unwrap();
    assert_eq!(vs.requested, 6);
    assert!(vs.reached < 6);
    assert_eq!(vs.per_cell.len(), vs.reached as usize + 1);
}

fn series_of(report: &weylc::PipelineReport) -> (&[Rational], String) {
    let Some(TirKernel::SeriesTable { coeffs, err, .. }) = report
        .tir_kernels
        .iter()
        .find(|k| matches!(k, TirKernel::SeriesTable { .. }))
    else {
        panic!("no SeriesTable")
    };
    (coeffs, format!("{err}"))
}

/// Stage A alone through `order`: the multi-parameter expansion and with it the ED
/// comparison are switched off (`tests/ed_oracle.rs` covers them).
fn run_to_order(src_name: &str, src: &str, order: u32) -> weylc::PipelineReport {
    let mut plan = weylc::PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": order, "alt_order": 0 }),
    );
    CompileSession::from_source(src_name, src)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap()
}

/// Everything the Stage A pipeline must deliver through `order`: the vacuum density, every
/// hopping amplitude, the gap, the exact critical point, and a passing closed-form check.
fn assert_stage_a(report: &weylc::PipelineReport, order: u32) {
    let n = order as usize;
    let (coeffs, err) = series_of(report);
    assert_eq!(coeffs.len(), n + 1);
    for (k, c) in coeffs.iter().enumerate() {
        assert_eq!(*c, FreeFermionOracle::exact_e0_coeff(k as u32), "order {k}");
    }
    assert!(err.contains(&format!("{}", n + 1)), "err tag {err}");

    let coeffs_of = |name: &str| -> Vec<Rational> {
        let s = report
            .series
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no series `{name}`"));
        match &s.kernel {
            TirKernel::SeriesTable { coeffs, .. } => coeffs.clone(),
            _ => panic!("`{name}` is not a series"),
        }
    };
    assert_eq!(coeffs_of("e₀").as_slice(), coeffs);
    for delta in 0..=order as i32 {
        let t = coeffs_of(&format!("ω.t[{delta}]"));
        assert_eq!(t.len(), n + 1);
        for (k, c) in t.iter().enumerate() {
            assert_eq!(
                *c,
                FreeFermionOracle::exact_hopping_coeff(delta, k as u32),
                "t_{delta} order {k}"
            );
        }
    }
    let gap = coeffs_of("Δ");
    for (k, c) in gap.iter().enumerate() {
        assert_eq!(
            *c,
            FreeFermionOracle::exact_gap_coeff(k as u32),
            "Δ order {k}"
        );
    }

    let estimate = |name: &str| {
        report
            .estimates
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("no estimate `{name}`"))
    };
    for name in ["x_c", "zν"] {
        let e = estimate(name);
        // The approximants agree on 1; that is not a certified bound.
        assert_eq!(e.agreed_rational.as_deref(), Some("1"), "{name}");
        assert_eq!(e.certified_bound, None, "{name}");
        assert_eq!(e.value, 1.0);
        assert_eq!(e.spread, 0.0);
        // A vanishing spread does not remove the extrapolation source from the tag.
        assert!(format!("{}", e.err).contains("PadeSpread"), "{}", e.err);
    }

    let ff = report
        .verdicts
        .iter()
        .find(|(n, _)| n == "oracle.free_fermion")
        .expect("free-fermion verdict");
    assert!(matches!(ff.1, Verdict::Pass), "{:?}", ff.1);
    let node = |pass: &str| {
        report
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.pass == pass)
            .unwrap()
            .1
    };
    let eval = node("cluster.eval");
    assert_eq!(eval.params["reached_order"], order);
    assert_eq!(eval.params["epsilon_0"], 2);
    assert_eq!(eval.params["one_particle"]["reached_order"], order);
    assert_eq!(eval.params["one_particle"]["band"], "P");
    // The oracle compared the density and every hopping amplitude, not just one series.
    assert_eq!(
        node("oracle.free_fermion").params["compared"]
            .as_array()
            .unwrap()
            .len(),
        n + 2
    );
    assert_eq!(node("series.dlog_pade").state, weyl_hir::NodeState::Done);
}

#[test]
fn pipeline_toric_boundary_stage_a_to_order_8() {
    let source = format!("{TORIC}\nrequire Δ known to O(x¹¹)\n");
    let report = run_to_order("toric_boundary.weyl", &source, 8);
    assert_stage_a(&report, 8);
    assert!(
        report
            .pending()
            .any(|r| r.node == "gate.truncation" && r.hints[0].contains("O(x^9)"))
    );
}

/// Nightly: the full O(x¹⁵) Stage A run, every coefficient of the
/// vacuum density and of all hopping amplitudes compared with the free-fermion solution.
#[test]
#[ignore = "nightly: the order-14 one-particle block takes a few minutes"]
fn pipeline_toric_boundary_to_order_14() {
    assert_stage_a(&run_to_order("toric_boundary.weyl", TORIC, 14), 14);
}

#[test]
fn pipeline_gauge_example_has_independent_series() {
    let source = format!("{GAUGE}\ncompare H_eff with free fermions at κ₁ = κ₂ = 0\n");
    let report = run_to_order("toric_gauge_combinators.weyl", &source, 8);
    assert_eq!(report.verification(), "pass");
    let (coeffs, err) = series_of(&report);
    assert_eq!(coeffs[0], Rational::zero());
    assert!(err.contains('9'), "err tag {err}");
    // The gauge model's boundary is the same transverse-field chain: its connected
    // vacuum series above order 0 coincides with Stage A.
    for (k, c) in coeffs.iter().enumerate().skip(1) {
        assert_eq!(*c, FreeFermionOracle::exact_e0_coeff(k as u32), "order {k}");
    }
}
