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
    ClusterError, EvalOpts, ParamRoles, integer_family, one_particle_series,
    operator_cluster_series, vacuum_energy_series,
};
use weyl_tir::TirKernel;
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");
const GAUGE: &str = include_str!("../../../examples/toric_gauge_combinators.weyl");
const ISING: &str = include_str!("../../../examples/ising_chain_pcut.weyl");
const SQUARE: &str = include_str!("../../../examples/ising_square_pcut.weyl");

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
    for (&[d, _], series) in &hs.hops {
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
        for (&[d, _], terms) in &hs.terms {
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
        let hop1 = &hs.terms[&[1, 0]];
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
    let meta = report
        .cluster_metadata
        .values()
        .next()
        .expect("cluster.eval records metadata in artifacts");
    assert_eq!(meta["reached_order"], order);
    assert_eq!(meta["epsilon_0"], 2);
    assert_eq!(meta["one_particle"]["reached_order"], order);
    assert_eq!(meta["one_particle"]["band"], "P");
    // The oracle compared the density and every hopping amplitude, not just one series.
    let ff_oracle = report
        .telemetry
        .iter()
        .find(|r| r.node == "oracle.free_fermion")
        .and_then(|r| r.oracle.as_ref())
        .expect("free-fermion oracle telemetry");
    assert_eq!(
        ff_oracle
            .comparisons
            .as_ref()
            .and_then(|v| v.as_array())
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
    assert_eq!(series_of(&report).0[4], Rational::new_i64(-1, 64).unwrap());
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

/// Coefficient of `J^k` in `Σ_n binom(1/2, n)² J^{2n}`, the mean over `q` of
/// `√(1 + J² + 2J cos q)`.
fn mean_root_coeff(k: u32) -> Rational {
    if k % 2 == 1 {
        return Rational::zero();
    }
    let mut b = Rational::one();
    for j in 0..i64::from(k / 2) {
        b = &(&b * &Rational::from_i64(1 - 2 * j)) / &Rational::from_i64(2 * (j + 1));
    }
    &b * &b
}

/// The chain `H = −Σ σᶻ − J Σ σˣσˣ` is free fermions with `ω(q) = 2√(1 + J² − 2J cos q)`:
/// the ground energy per site is minus the mean of `ω/2`, the gap is `2(1 − J)` and closes
/// at `J = 1` with `zν = 1`, and `ω(π) = 2(1 + J)`.
#[test]
fn xy_total_order_counts_each_physical_bond() {
    for (geometry, length, coupling, cross, bonds_per_site) in [
        ("periodic", "L", "J", -2, Rational::one()),
        (
            "open",
            "3",
            "(J + 2 g)",
            2,
            Rational::new_i64(2, 3).unwrap(),
        ),
    ] {
        let mut source = format!(
            "given Λ : {geometry} chain of {length} sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − {coupling} Σ_i σˣ_i σˣ_{{i+1}} − g Σ_i σʸ_i σʸ_{{i+1}}
expand K ≔ pCUT of H around H₀ to total order 3 in (J, g)
define e₀ ≔ ⟨vac| K |vac⟩ / {length}
"
        );
        if geometry == "periodic" {
            source.push_str("define ω(k) ≔ one-particle dispersion of K\ndefine Δ ≔ ω(0)\n");
        }
        let report = CompileSession::from_source("xy.weyl", source)
            .run_pipeline_with(
                &weylc::PlanOverrides::new(),
                weyl_mcp::SessionBudget::default(),
            )
            .unwrap();
        let coefficients = |name: &str| {
            let series = report
                .series
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("{geometry} missing {name}: {:?}", report.series));
            let TirKernel::MultiSeriesTable { vars, terms, err } = &series.kernel else {
                panic!("{name}")
            };
            assert_eq!(vars, &["J", "g"]);
            assert_eq!(err.trunc.total_order(), Some(4));
            terms
                .iter()
                .filter(|(_, c)| !c.is_zero())
                .cloned()
                .collect::<BTreeMap<_, _>>()
        };
        let bond = bonds_per_site * Rational::new_i64(-1, 4).unwrap();
        assert_eq!(
            coefficients("e₀"),
            BTreeMap::from([
                (vec![0, 0], -Rational::one()),
                (vec![2, 0], bond.clone()),
                (vec![1, 1], bond.clone() * Rational::from_i64(cross)),
                (vec![0, 2], bond),
            ])
        );
        if geometry == "periodic" {
            assert_eq!(
                coefficients("Δ"),
                BTreeMap::from([
                    (vec![0, 0], Rational::from_i64(2)),
                    (vec![1, 0], Rational::from_i64(-2)),
                    (vec![0, 1], Rational::from_i64(-2)),
                ])
            );
        }
    }
}

#[test]
fn pipeline_ising_chain_matches_free_fermions() {
    let order = 8u32;
    let report = CompileSession::from_source(
        "ising_chain_pcut.weyl",
        format!("{ISING}\nrequire uncertainty of x_c < 10⁻³\n"),
    )
    .run_pipeline_with(
        &weylc::PlanOverrides::new(),
        weyl_mcp::SessionBudget::default(),
    )
    .unwrap();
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
    let e0 = coeffs_of("e₀");
    assert_eq!(e0.len(), order as usize + 1);
    for (k, c) in e0.iter().enumerate() {
        assert_eq!(*c, -mean_root_coeff(k as u32), "e₀ order {k}");
    }
    let hops: Vec<Vec<Rational>> = (0..=order)
        .map(|d| coeffs_of(&format!("ω.t[{d}]")))
        .collect();
    let two = Rational::from_i64(2);
    for k in 0..=order as usize {
        let mut at_zero = hops[0][k].clone();
        let mut at_pi = hops[0][k].clone();
        for (d, t) in hops.iter().enumerate().skip(1) {
            let both = &two * &t[k];
            at_zero = &at_zero + &both;
            at_pi = if d % 2 == 0 {
                &at_pi + &both
            } else {
                &at_pi - &both
            };
        }
        let (gap, top) = match k {
            0 => (2, 2),
            1 => (-2, 2),
            _ => (0, 0),
        };
        assert_eq!(at_zero, Rational::from_i64(gap), "ω(0) order {k}");
        assert_eq!(at_pi, Rational::from_i64(top), "ω(π) order {k}");
        assert_eq!(
            hops[0][k],
            &two * &mean_root_coeff(k as u32),
            "t₀ order {k}"
        );
    }
    assert_eq!(coeffs_of("Δ")[..2], [two.clone(), -two]);
    for name in ["x_c", "zν"] {
        let e = report
            .estimates
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("no estimate `{name}`"));
        assert_eq!(e.agreed_rational.as_deref(), Some("1"), "{name}");
        assert_eq!(
            e.certified_bound.as_ref().map(|b| b.bound),
            Some(0.),
            "{:?}",
            report.sir.terms
        );
    }
}

/// A ring shorter than the clusters of the requested order is not the infinite chain.
#[test]
fn a_ring_shorter_than_the_clusters_is_refused() {
    let source = ISING.replace("chain of L sites", "chain of 8 sites");
    let refusal = CompileSession::from_source("ising_ring.weyl", &source).check();
    assert!(
        refusal
            .diagnostics
            .iter()
            .flat_map(|d| &d.labels)
            .any(|l| l.message.contains("a lattice of 8 cells")),
        "{:?}",
        refusal.diagnostics
    );
    let c = CompileSession::from_source("ising_ring.weyl", source.replace("order 8", "order 3"))
        .check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    let roles = ParamRoles::single("J", &[], &[]);
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 4);
    let short = vacuum_energy_series(&sir, &c.hir.lattice, &roles, 3, &tables, None).unwrap();
    assert_eq!(
        short.per_cell[2],
        &Rational::from_i64(-1) / &Rational::from_i64(4)
    );
    let err = vacuum_energy_series(&sir, &c.hir.lattice, &roles, 4, &tables, None).unwrap_err();
    assert!(
        matches!(&err, ClusterError::Unsupported(why) if why.contains("a lattice of 8 cells")),
        "{err}"
    );
}

fn ratio(n: i64, d: i64) -> Rational {
    &Rational::from_i64(n) / &Rational::from_i64(d)
}

/// Two decompositions of the same chain series: open segments with subtraction of
/// sub-segments, and connected sets of perturbation operators with full-use weights.
#[test]
fn operator_clusters_reproduce_the_chain_series() {
    let c = CompileSession::from_source("ising_chain_pcut.weyl", ISING).check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    let roles = ParamRoles::single("J", &[], &[]);
    let order = 7;
    let tables = PcutExpansion::with_order(&[-2, 0, 2], order);
    let vs = vacuum_energy_series(&sir, &c.hir.lattice, &roles, order, &tables, None).unwrap();
    let hs = one_particle_series(&sir, &c.hir.lattice, &roles, order, &tables, &vs, None).unwrap();
    let (gv, gh) = operator_cluster_series(
        &sir,
        &c.hir.lattice,
        &roles,
        order,
        &tables,
        &EvalOpts::default(),
    )
    .unwrap();
    assert_eq!(gv.reached, order);
    assert_eq!(gv.per_cell, vs.per_cell);
    assert_eq!(gh.reached, order);
    assert_eq!(gh.hops, hs.hops);
}

/// The square lattice at high field. Orders 2 and 1 follow by hand: every bond lowers the
/// vacuum by `J²/4` and there are two bonds per site; a flipped spin hops to four
/// neighbours with amplitude `−J`. The critical coupling of the model is
/// `(J/h)_c = 0.32847` (quantum Monte Carlo), which the dlog-Padé family brackets.
#[test]
fn pipeline_ising_square_lattice() {
    let report = CompileSession::from_source("ising_square_pcut.weyl", SQUARE)
        .run_pipeline_with(
            &weylc::PlanOverrides::new(),
            weyl_mcp::SessionBudget::default(),
        )
        .unwrap();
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
    let zero = Rational::zero();
    assert_eq!(
        coeffs_of("e₀"),
        [
            ratio(-1, 1),
            zero.clone(),
            ratio(-1, 2),
            zero.clone(),
            ratio(-15, 32),
            zero.clone(),
            ratio(-147, 128)
        ]
    );
    assert_eq!(
        coeffs_of("Δ"),
        [
            ratio(2, 1),
            ratio(-4, 1),
            ratio(-2, 1),
            ratio(-3, 1),
            ratio(-9, 2),
            ratio(-11, 1),
            ratio(-2625, 128)
        ]
    );
    // The amplitudes carry the symmetry of the lattice, which the evaluation never uses.
    assert_eq!(coeffs_of("ω.t[1,0]"), coeffs_of("ω.t[0,1]"));
    assert_eq!(coeffs_of("ω.t[1,1]"), coeffs_of("ω.t[-1,1]"));
    assert_eq!(coeffs_of("ω.t[2,0]"), coeffs_of("ω.t[0,2]"));
    let x_c = report
        .estimates
        .iter()
        .find(|e| e.name == "x_c")
        .expect("no estimate `x_c`");
    assert!((x_c.value - 0.32847).abs() < 3e-3, "x_c = {}", x_c.value);
    assert!(x_c.agreed_rational.is_none());
}

/// A declared torus smaller than the clusters is a different model from the plane.
#[test]
fn tori_the_clusters_wrap_around_are_refused() {
    let refusal = |source: String| {
        let c = CompileSession::from_source("ising_square_pcut.weyl", &source).check();
        assert!(c.has_errors());
        c.diagnostics
            .iter()
            .flat_map(|d| &d.labels)
            .map(|l| l.message.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let small = SQUARE
        .replace("torus (L by M)", "torus (6 by 6)")
        .replace("/ (L M)", "/ 36");
    assert!(refusal(small).contains("a lattice of 6 cells"));
    let narrow = SQUARE
        .replace("torus (L by M)", "torus (L by 6)")
        .replace("/ (L M)", "/ L");
    assert!(refusal(narrow).contains("a lattice of 6 rows"));
}

/// Three bonds per unit cell give −3J²/4. Their Bloch sum is
/// −J(1 + exp(ik₁) + exp(ik₂)), with modulus 3J at Γ and J at (π,π).
#[test]
fn honeycomb_bloch_bands() {
    let source = include_str!("../../../examples/ising_honeycomb_pcut.weyl");
    let short = source.replace("Σ_{i ∈ vertices(Λ)}", "Σ_i");
    let abbreviated = CompileSession::from_source("honeycomb.weyl", short).check();
    assert!(!abbreviated.has_errors(), "{:?}", abbreviated.diagnostics);
    let report = CompileSession::from_source("honeycomb.weyl", source)
        .run_pipeline_with(
            &weylc::PlanOverrides::new(),
            weyl_mcp::SessionBudget::default(),
        )
        .unwrap();
    let coeff = |name: &str, order: usize| {
        let s = report
            .series
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing {name}: {:?}", report.series));
        let TirKernel::SeriesTable { coeffs, .. } = &s.kernel else {
            panic!()
        };
        coeffs[order].clone()
    };
    assert_eq!(coeff("e₀", 0), ratio(-2, 1));
    assert_eq!(coeff("e₀", 2), ratio(-3, 4));
    assert_eq!(coeff("Δ", 1), ratio(-3, 1));
    // arXiv:2402.15389, Eq. (37), hx=0, hz=J/2, energies multiplied by two.
    assert_eq!(coeff("Δ", 2), ratio(-3, 4));
    assert_eq!(coeff("Δ", 3), ratio(-3, 4));
    assert_eq!(coeff("Δ", 4), ratio(-81, 64));
    assert_eq!(coeff("Eπ", 1), ratio(-1, 1));
    assert_eq!(coeff("Eπ.upper", 1), ratio(1, 1));
    assert_eq!(coeff("Δ.upper", 1), ratio(3, 1));
    for shift in ["0,0", "-1,0", "0,-1"] {
        assert_eq!(coeff(&format!("ω.t01[{shift}]"), 1), ratio(-1, 1));
    }
}

/// The triangular lattice has three bonds per site and six neighbours: the vacuum energy
/// starts at `−3J²/4` and the gap at `2 − 6J`. Triangles of bonds give the odd orders the
/// bipartite lattices lack.
#[test]
fn operator_clusters_on_the_triangular_lattice() {
    let source = SQUARE.replace("square lattice", "triangular lattice");
    let c = CompileSession::from_source("ising_triangular_pcut.weyl", &source).check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    let roles = ParamRoles::single("J", &[], &[]);
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 4);
    let (vs, hs) = operator_cluster_series(
        &sir,
        &c.hir.lattice,
        &roles,
        4,
        &tables,
        &EvalOpts::default(),
    )
    .unwrap();
    assert_eq!(
        vs.per_cell[1..],
        [Rational::zero(), ratio(-3, 4), ratio(-3, 4), ratio(-87, 64)]
    );
    let gap: Vec<Rational> = (0..=4)
        .map(|k| {
            hs.hops
                .values()
                .fold(Rational::zero(), |acc, t| acc + t[k].clone())
        })
        .collect();
    assert_eq!(
        gap,
        [
            ratio(2, 1),
            ratio(-6, 1),
            ratio(-6, 1),
            ratio(-21, 2),
            ratio(-63, 2)
        ]
    );
    for bond in [[1, 0], [0, 1], [1, 1]] {
        assert_eq!(hs.hops[&bond], hs.hops[&[1, 0]], "{bond:?}");
    }
}

/// Point-group orbit reduction evaluates strictly fewer clusters while matching the
/// unreduced translation-class sum bit-for-bit on isotropic and anisotropic lattices.
#[test]
fn point_group_orbits_match_unreduced_operator_clusters() {
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 4);
    let check_case =
        |name: &str, source: &str, roles: ParamRoles, order: u32, expect_drop: bool| {
            let c = CompileSession::from_source(name, source).check();
            assert!(!c.has_errors(), "{name}: {:?}", c.diagnostics);
            let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
            let (rv, rh) = operator_cluster_series(
                &sir,
                &c.hir.lattice,
                &roles,
                order,
                &tables,
                &EvalOpts::default(),
            )
            .unwrap();
            let (uv, uh) = operator_cluster_series(
                &sir,
                &c.hir.lattice,
                &roles,
                order,
                &tables,
                &EvalOpts {
                    unreduced: true,
                    ..EvalOpts::default()
                },
            )
            .unwrap();
            assert_eq!(rv.terms, uv.terms, "{name}: vacuum mismatch");
            assert_eq!(rh.terms, uh.terms, "{name}: hopping mismatch");
            if expect_drop {
                assert!(
                    rv.stats.segments < uv.stats.segments,
                    "{name}: expected vacuum orbit reduction ({} < {})",
                    rv.stats.segments,
                    uv.stats.segments
                );
                assert!(
                    rh.stats.segments < uh.stats.segments,
                    "{name}: expected hopping orbit reduction ({} < {})",
                    rh.stats.segments,
                    uh.stats.segments
                );
            }
        };

    check_case("square", SQUARE, ParamRoles::single("J", &[], &[]), 4, true);
    check_case(
        "triangular",
        &SQUARE.replace("square lattice", "triangular lattice"),
        ParamRoles::single("J", &[], &[]),
        4,
        true,
    );
    check_case("chain", ISING, ParamRoles::single("J", &[], &[]), 4, false);

    let chain_nnn = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define V  ≔ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σˣ_i σˣ_{i+2}
define H  ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to total order 4 in (J, g)
define e₀   ≔ ⟨vac| H_eff |vac⟩ / L
define ω(k) ≔ one-particle dispersion of H_eff
";
    check_case(
        "chain_nnn",
        chain_nnn,
        ParamRoles {
            vars: vec!["J".into(), "g".into()],
            zeroed: vec![],
            integers: vec![],
            fixed: None,
        },
        4,
        true,
    );

    let anisotropic = "
given Λ : square lattice on a torus (L by M)
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_{i ∈ vertices(Λ)} σᶻ_i
define V  ≔ − J Σ_⟨i,j⟩ σˣ_i σˣ_j − g Σ_i σˣ_i σˣ_{i+1}
define H  ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to total order 4 in (J, g)
define e₀   ≔ ⟨vac| H_eff |vac⟩ / (L M)
define ω(k) ≔ one-particle dispersion of H_eff
";
    let aniso_roles = ParamRoles {
        vars: vec!["J".into(), "g".into()],
        zeroed: vec![],
        integers: vec![],
        fixed: None,
    };
    check_case(
        "anisotropic_square",
        anisotropic,
        aniso_roles.clone(),
        4,
        true,
    );
    let c = CompileSession::from_source("anisotropic_square", anisotropic).check();
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    let (_, rh) = operator_cluster_series(
        &sir,
        &c.hir.lattice,
        &aniso_roles,
        4,
        &tables,
        &EvalOpts::default(),
    )
    .unwrap();
    assert_ne!(rh.terms.get(&[1, 0]), rh.terms.get(&[0, 1]));
}

/// A symbolic-length open chain returns both bulk energy density `e₀` (matching the
/// infinite periodic chain) and total endpoint energy `e₀.end`, such that for every
/// fixed open chain longer than twice the cluster span, `L · e₀ + e₀.end == E_open(L)`.
#[test]
fn symbolic_open_chain_separates_bulk_density_and_endpoint_energy() {
    let symbolic = "
given Λ : open chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand K ≔ pCUT of H around H₀ to O(J⁵)
define e₀ ≔ ⟨vac| K |vac⟩ / L
";
    let report = CompileSession::from_source("open_sym.weyl", symbolic)
        .run_pipeline()
        .unwrap();
    let get = |rep: &weylc::PipelineReport, name: &str| -> Vec<Rational> {
        let s = rep
            .series
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing `{name}` in {:?}", rep.series));
        let TirKernel::SeriesTable { coeffs, .. } = &s.kernel else {
            panic!("{name}")
        };
        coeffs.clone()
    };
    let bulk = get(&report, "e₀");
    let end = get(&report, "e₀.end");
    let zero = Rational::zero();
    assert_eq!(
        bulk,
        [
            ratio(-1, 1),
            zero.clone(),
            ratio(-1, 4),
            zero.clone(),
            ratio(-1, 64)
        ]
    );
    assert_eq!(
        end,
        [zero.clone(), zero.clone(), ratio(1, 4), zero, ratio(3, 64)]
    );

    // Verify L * bulk + end == L * fixed_density for fixed open chains of length L = 6 and L = 7.
    for len in [6i64, 7] {
        let fixed_src = symbolic
            .replace(
                "open chain of L sites",
                &format!("open chain of {len} sites"),
            )
            .replace("/ L", &format!("/ {len}"));
        let fixed = CompileSession::from_source("open_fixed.weyl", fixed_src)
            .run_pipeline()
            .unwrap();
        let fixed_density = get(&fixed, "e₀");
        let len_q = Rational::from_i64(len);
        for k in 0..=4 {
            let predicted = &(&len_q * &bulk[k]) + &end[k];
            let actual = &len_q * &fixed_density[k];
            assert_eq!(predicted, actual, "L={len} order={k}");
        }
    }

    // Multi-variable symbolic open chain (XY chain in (J, g)) also separates e₀ and e₀.end.
    let xy_open = "
given Λ : open chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σʸ_i σʸ_{i+1}
expand K ≔ pCUT of H around H₀ to total order 2 in (J, g)
define e₀ ≔ ⟨vac| K |vac⟩ / L
";
    let xy_rep = CompileSession::from_source("xy_open_sym.weyl", xy_open)
        .run_pipeline()
        .unwrap();
    let end_series = xy_rep
        .series
        .iter()
        .find(|s| s.name == "e₀.end")
        .expect("e₀.end for multi-var symbolic open chain");
    let TirKernel::MultiSeriesTable { terms, .. } = &end_series.kernel else {
        panic!("expected MultiSeriesTable")
    };
    let nonzero: BTreeMap<_, _> = terms
        .iter()
        .filter(|(_, c)| !c.is_zero())
        .cloned()
        .collect();
    assert_eq!(
        nonzero,
        BTreeMap::from([
            (vec![2, 0], ratio(1, 4)),
            (vec![1, 1], ratio(-1, 2)),
            (vec![0, 2], ratio(1, 4)),
        ])
    );

    // Constant offset `(⟨vac| K |vac⟩ − 1) / L` shifts endpoint energy by -1, not bulk density.
    let shifted = symbolic.replace("⟨vac| K |vac⟩ / L", "(⟨vac| K |vac⟩ − 1) / L");
    let shifted_rep = CompileSession::from_source("open_sym_shifted.weyl", shifted)
        .run_pipeline()
        .unwrap();
    let shifted_bulk = get(&shifted_rep, "e₀");
    let shifted_end = get(&shifted_rep, "e₀.end");
    assert_eq!(shifted_bulk, bulk);
    assert_eq!(shifted_end[0], &end[0] - &ratio(1, 1));
    assert_eq!(shifted_end[1..], end[1..]);
}

/// The exact rotation X = (4 X′ + 3 Z′)/5 gives −9/25 per bond at first
/// order. A flipped spin breaks two bonds and hops with amplitude −16/25.
#[test]
fn tilted_field_pcut_rotates_the_perturbation_with_the_number_operator() {
    let program = ISING
        .split("estimate")
        .next()
        .unwrap()
        .replace("− h Σ_i σᶻ_i", "− 3 h Σ_i σˣ_i − 4 h Σ_i σᶻ_i")
        .replace("to total order 8", "to total order 2");
    let session = CompileSession::from_source("tilted.weyl", program);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    for (name, constant, first) in [("e₀", -5, -9), ("ω.t[1]", 0, -16), ("Δ", 10, 4)] {
        let s = report.series.iter().find(|s| s.name == name).unwrap();
        let TirKernel::SeriesTable { coeffs, .. } = &s.kernel else {
            panic!()
        };
        assert_eq!(coeffs[0], ratio(constant, 1));
        assert_eq!(coeffs[1], ratio(first, 25));
    }
}
