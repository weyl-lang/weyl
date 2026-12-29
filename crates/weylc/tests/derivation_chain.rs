use weyl_num::Rational;
use weylc::{CompileSession, PipelineReport};

const CHAIN: &str = include_str!("../../../examples/chained_operator.weyl");

fn run(src: &str) -> PipelineReport {
    let session = CompileSession::from_source("chain.weyl", src);
    session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)))
}

fn series<'a>(report: &'a PipelineReport, name: &str) -> &'a [Rational] {
    let table = report
        .series
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("missing {name}"));
    let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &table.kernel else {
        panic!()
    };
    coeffs
}

#[test]
fn sw_then_pcut_then_fourier() {
    let report = run(CHAIN);
    assert_eq!(report.status(), "completed");
    assert!(report.telemetry.iter().any(|t| t.node == "pcut.operator"));
    assert_eq!(report.effective.len(), 2);
    assert_eq!(
        report.effective[0].numeric().unwrap().terms,
        report.effective[1].numeric().unwrap().terms
    );
    assert_eq!(series(&report, "Δ"), [2, -2, 0].map(Rational::from_i64));
}

#[test]
fn fourier_round_trip_preserves_hoppings_and_error() {
    for method in ["SW", "pCUT"] {
        let src = CHAIN
            .split_once("expand Second")
            .unwrap()
            .0
            .replace("SW of", &format!("{method} of"));
        let report = run(&format!(
            "{src}
define Band ≔ fourier of First
define Back ≔ inverse_fourier of Band
define Again ≔ fourier of Back
define ω(k) ≔ one-particle dispersion of Again
define Δ ≔ ω(0)
define Π ≔ ω(π)
expand Next ≔ SW of Back around H₀ to O(J³)
"
        ));
        assert_eq!(series(&report, "Δ"), [2, -2, 0].map(Rational::from_i64));
        assert_eq!(series(&report, "Π"), [2, 2, 0].map(Rational::from_i64));
        let types = &report.hir.types.named_types;
        for name in ["Band", "Back", "Again", "ω", "Δ"] {
            assert_eq!(types[name].err, types["First"].err, "{method} {name}");
        }
    }
}

#[test]
fn rejected_basis_changes() {
    for src in [
        CHAIN.replace("fourier of Second", "inverse_fourier of Second"),
        format!("{CHAIN}\ndefine Twice ≔ fourier of Band\n"),
    ] {
        assert!(
            CompileSession::from_source("bad.weyl", src)
                .check()
                .has_errors()
        );
    }
}

#[test]
fn all_branches_survive_aliases_without_unrelated_expansions() {
    let src = format!(
        "{}
expand Unrelated ≔ SW of H around H₀ to O(J³)
expand Other ≔ SW of H around H₀ to O(J³)
define ω(k) ≔ one-particle dispersion of First
define ν(k) ≔ one-particle dispersion of Other
define Gap ≔ ω(0) + ν(0)
define Both ≔ Gap + ω(π)
require Both known to O(J³)
",
        CHAIN.split_once("expand Second").unwrap().0
    );
    let report = run(&src);
    let graph = &report.graph;
    let parents = |label: &str| {
        graph
            .edges
            .iter()
            .filter(|(_, to, _)| graph.nodes[*to].label == label)
            .map(|(from, _, _)| graph.nodes[*from].label.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(parents("Gap"), ["First", "Other"]);
    assert_eq!(parents("Both"), ["First", "Gap"]);
    assert_eq!(parents("require_Both"), ["Both"]);
    assert_eq!(series(&report, "Gap"), [4, -4, 0].map(Rational::from_i64));
    assert_eq!(series(&report, "Both"), [6, -2, 0].map(Rational::from_i64));
    assert_eq!(report.status(), "completed");

    // Stage the two source methods at unequal orders. Only their common prefix
    // can enter data comparison and extrapolation, even when high terms cancel.
    let src = include_str!("../../../examples/combined_series.weyl");
    let incompatible = src
        .split_once("given D")
        .unwrap()
        .0
        .replace("given J :", "given J, K :")
        .replace(
            "expand Other ≔ pCUT of H around H₀ to O(J⁶)",
            "define HK ≔ H₀ − K Σ_i σˣ_i σˣ_{i+1}\nexpand Other ≔ pCUT of HK around H₀ to O(K⁶)",
        );
    let pending = run(&incompatible);
    assert_eq!(pending.status(), "pending");
    assert!(!pending.series.iter().any(|s| s.name == "Sum"));

    let mut session = CompileSession::from_source("mixed.weyl", src);
    session.data_files.insert(
        "combined_series.dat".into(),
        include_bytes!("../../../examples/combined_series.dat").to_vec(),
    );
    let mixed = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(
        series(&mixed, "Sum"),
        [2, -4, 0, 0, 0].map(Rational::from_i64)
    );
    assert_eq!(mixed.data_comparisons.len(), 1);
    assert_eq!(mixed.estimates.len(), 2);
    assert_eq!(mixed.estimates[0].value, 0.5);
    assert!(mixed.estimates[0].certified_bound.is_none());
    assert_eq!(mixed.verification(), "pass");
    assert_eq!(
        mixed
            .graph
            .nodes
            .iter()
            .filter(|(_, n)| n.pass == "series.combine")
            .count(),
        1
    );
    assert_eq!(
        mixed
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.label == "Sum")
            .unwrap()
            .1
            .out_err
            .trunc
            .total_order(),
        Some(5)
    );
}

#[test]
fn second_expansion_resolves_a_gap_generated_by_the_first() {
    let report = run(include_str!("../../../examples/multiscale_sw.weyl"));
    let slow = report
        .effective
        .iter()
        .find(|m| m.name() == "Slow")
        .unwrap();
    let weyl_hir::sir::SwEffective::Symbolic(s) = slow else {
        panic!()
    };
    assert_eq!(s.h0_params, ["t"]);
    assert_eq!(s.data.vars, ["h"]);
    let terms = &s.data.terms.iter().find(|(e, _)| e == &[2]).unwrap().1;
    // The dressed hopping is 1 + t²/2 and the gap is t².
    // For t=1/2 the two diagonal shifts are ±81/16. At zero the
    // unperturbed levels coincide and neither inverse exists.
    assert_eq!(terms.len(), 2);
    for term in terms {
        assert!(term.coeff.eval(&[Rational::zero()]).is_none());
        let shift = term
            .coeff
            .eval(&[Rational::new_i64(1, 2).unwrap()])
            .unwrap();
        let sign = if term.create == [1] { -1 } else { 1 };
        assert_eq!(shift.re, Rational::new_i64(sign * 81, 16).unwrap());
    }
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "Slow"))
        .unwrap();
    assert!(budget.entries.iter().any(|e| e.detail.contains("t^3")));
    let err = &report.hir.types.named_types["Slow"].err;
    assert!(!err.epi.is_exact());
    assert_eq!(err.trunc, weyl_types::Trunc::box_trunc(&[("h", 3)]));
}

#[test]
fn core_distinguishes_operators_from_derived_series() {
    let checked = CompileSession::from_source("chain.weyl", CHAIN).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let core = &checked.hir.core.theories["SurfaceModel"];
    for op in ["First", "Second"] {
        assert!(core.generators[op].hermitian);
        assert!(!core.defs.contains_key(op));
    }
    for series in ["ω", "Δ"] {
        assert!(!core.generators.contains_key(series));
    }
}
