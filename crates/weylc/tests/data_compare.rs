//! `compare … with COLUMN of D`: a prediction against the rows of a data set, with the
//! three verdicts and the identity of the file in the report.

use weyl_oracle::{InconclusiveCause, Verdict};
use weyl_types::BudgetSource;
use weylc::CompileSession;
use weylc::budget::Action;

const ISING: &str = include_str!("../../../examples/ising_chain_pcut.weyl");

/// The exact one-particle energy of the chain, `2 √(1 + J² − 2J cos k)`.
fn exact(j: f64, k: f64) -> f64 {
    2.0 * (1.0 + j * j - 2.0 * j * k.cos()).sqrt()
}

fn data_session(
    name: &str,
    source: impl Into<String>,
    files: &[(&str, impl AsRef<str>)],
) -> CompileSession {
    let mut session = CompileSession::from_source(name, source);
    session.data_files = files
        .iter()
        .map(|(name, text)| ((*name).to_owned(), text.as_ref().as_bytes().to_vec()))
        .collect();
    session
}

fn run(case: &str, files: &[(&str, String)], statements: &str) -> weylc::PipelineReport {
    let session = data_session("ising.weyl", format!("{ISING}\n{statements}\n"), files);
    session.run_pipeline().unwrap_or_else(|diagnostics| {
        panic!("{case}: {}", session.render_diagnostics(&diagnostics));
    })
}

fn verdict_of<'a>(report: &'a weylc::PipelineReport, name: &str) -> &'a Verdict {
    let [(_, verdict)] = &report
        .verdicts
        .iter()
        .filter(|(pass, _)| pass == name)
        .collect::<Vec<_>>()[..]
    else {
        panic!("{:?}", report.verdicts)
    };
    verdict
}

fn verdict(report: &weylc::PipelineReport) -> &Verdict {
    verdict_of(report, "compare.data")
}

/// Rows `k E s` of the exact dispersion at `J = 1/5`, each moved by a fixed fraction of
/// the stated uncertainty.
fn dispersion_rows(momenta: &[f64], sigma: f64) -> String {
    let moves = [0.5, -1.0, 0.3, 0.8, -0.6, -0.2];
    momenta
        .iter()
        .zip(moves.iter().cycle())
        .map(|(k, by)| format!("{k} {} {sigma}\n", exact(0.2, *k) + sigma * by))
        .collect()
}

const MOMENTA: [f64; 6] = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0];
const DISPERSION: &str = "given K : data from \"omega.dat\" with columns k, E ± s";

#[test]
fn data_within_their_uncertainty_support_the_gap() {
    let rows: String = [(0.1, 0.001), (0.2, -0.002), (0.3, 0.002)]
        .iter()
        .map(|(j, shift)| format!("{j}, {}, 0.002\n", exact(*j, 0.0) + shift))
        .collect();
    let report = run(
        "supported",
        &[("gap.csv", format!("# measured gap\nJ, Δ, σ\n{rows}"))],
        "given D : data from \"gap.csv\" with columns J, Δ ± σ\ncompare Δ with Δ of D",
    );
    assert!(verdict(&report).is_pass());
    let [comparison] = &report.data_comparisons[..] else {
        panic!()
    };
    assert_eq!((comparison.rows, comparison.sigmas), (3, 2));
    assert!((comparison.chi2_data - 2.25).abs() < 1e-9);
    assert_eq!(comparison.sha256.len(), 64);
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["Δ against Δ of D"])
        .unwrap();
    assert!(
        budget
            .entries
            .iter()
            .any(|e| e.source == BudgetSource::Input)
    );
    assert_eq!(budget.dominant().unwrap().source, BudgetSource::Input);
}

#[test]
fn correlated_rows_are_compared_through_their_covariance() {
    let rows: String = [(0.1, 0.001), (0.2, -0.002), (0.3, 0.002)]
        .iter()
        .map(|(j, shift)| format!("{j}, {}, 0.002\n", exact(*j, 0.0) + shift))
        .collect();
    let source = "given D : data from \"gap.csv\" with columns J, Δ ± σ with correlations from \"gap.corr\"\ncompare Δ with Δ of D";
    let with = |case: &str, matrix: &str| {
        run(
            case,
            &[("gap.csv", rows.clone()), ("gap.corr", matrix.to_string())],
            source,
        )
    };
    let report = with(
        "correlated",
        "# equal correlations\n1 0.5 0.5\n0.5 1 0.5\n0.5 0.5 1\n",
    );
    let [comparison] = &report.data_comparisons[..] else {
        panic!()
    };
    assert!(
        (comparison.chi2_data - 4.375).abs() < 1e-8,
        "{}",
        comparison.chi2_data
    );
    let read = comparison.correlations.as_ref().unwrap();
    assert_eq!((read.file.as_str(), read.sha256.len()), ("gap.corr", 64));
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["Δ against Δ of D"])
        .unwrap();
    assert!(
        budget
            .entries
            .iter()
            .any(|e| e.detail.contains("correlations in gap.corr"))
    );
    let identity = with("correlated-none", "1 0 0\n0 1 0\n0 0 1\n");
    let unit = &identity.data_comparisons[0];
    assert!((unit.chi2_data - 2.25).abs() < 1e-8);
    assert_ne!(unit.correlations.as_ref().unwrap().sha256, read.sha256);
    for (case, matrix, why) in [
        (
            "correlated-short",
            "1 0.5\n0.5 1\n",
            "row(s) of the data set",
        ),
        (
            "correlated-skew",
            "1 0.5 0.5\n0.4 1 0.5\n0.5 0.5 1\n",
            "differ between the two halves",
        ),
        (
            "correlated-diagonal",
            "2 0.5 0.5\n0.5 1 0.5\n0.5 0.5 1\n",
            "with itself",
        ),
        (
            "correlated-singular",
            "1 1 1\n1 1 1\n1 1 1\n",
            "not positive definite",
        ),
    ] {
        let report = with(case, matrix);
        let Verdict::Inconclusive { cause, reason } = verdict(&report) else {
            panic!("{case}: {:?}", verdict(&report))
        };
        assert_eq!(*cause, InconclusiveCause::Unsupported, "{case}");
        assert!(reason.contains(why), "{case}: {reason}");
    }
}

#[test]
fn the_identity_of_the_file_follows_its_bytes() {
    let hash = |case: &str, sigma: &str| {
        let report = run(
            case,
            &[("gap.csv", format!("0.1 1.8 {sigma}\n"))],
            "given D : data from \"gap.csv\" with columns J, Δ ± σ\ncompare Δ with Δ of D",
        );
        report.data_comparisons[0].sha256.clone()
    };
    assert_ne!(hash("bytes-a", "0.002"), hash("bytes-b", "0.003"));
    assert_eq!(hash("bytes-c", "0.002"), hash("bytes-a", "0.002"));
}

#[test]
fn a_dispersion_is_compared_at_the_momenta_of_the_column_k() {
    let rows: String = [0.0, 1.0, 2.0, std::f64::consts::PI]
        .iter()
        .map(|k| format!("{k} {} 0.001\n", exact(0.2, *k)))
        .collect();
    let report = run(
        "dispersion",
        &[("omega.dat", rows.clone())],
        "given K : data from \"omega.dat\" with columns k, E ± s\ncompare ω with E of K at J = 1/5 within 3σ",
    );
    assert!(verdict(&report).is_pass(), "{:?}", report.verdicts);
    assert!(report.data_comparisons[0].chi2_data < 1e-3);
    assert!(report.data_comparisons[0].largest_diagnostic > 0.0);

    let model = ISING
        .replace("units  h = 1", "units h = meV = 1")
        .replace("J : small parameter", "J : small parameter ± δ");
    let session = data_session(
        "ising.weyl",
        format!(
            "{model}\ngiven K : data from \"converted.dat\" with columns k in deg, E ± s in μeV\ncompare ω with E of K at J = 1/5, δ = 1/100\n"
        ),
        &[("converted.dat", "0 1600 1\n180 2400 1\n")],
    );
    let converted = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert!(verdict(&converted).is_pass(), "{:?}", converted.verdicts);
    let result = &converted.data_comparisons[0];
    assert!(result.chi2_data < 1e-10);
    assert!((result.inputs[0].contribution - 0.02).abs() < 1e-8);
    let shifted: String = [0.0, 1.0, 2.0]
        .iter()
        .map(|k| format!("{k} {} 0.001\n", exact(0.2, *k) + 0.05))
        .collect();
    let report = run(
        "excluded",
        &[("omega.dat", shifted)],
        "given K : data from \"omega.dat\" with columns k, E ± s\ncompare ω with E of K at J = 1/5",
    );
    let Verdict::Fail(diag) = verdict(&report) else {
        panic!("{:?}", report.verdicts)
    };
    assert_eq!(report.status(), "failed");
    assert_eq!(report.verification(), "failed");
    assert!(diag.message.contains("exclude"));
    assert!(diag.hints.iter().any(|h| h.contains("not a bound")));
}

#[test]
fn a_residual_within_the_truncation_diagnostic_is_undecided() {
    let report = run(
        "undecided",
        &[("omega.dat", format!("1.0 {} 0.001\n", exact(0.2, 1.0)))],
        "given K : data from \"omega.dat\" with columns k, E ± s\ncompare ω through order 2 with E of K at J = 1/5",
    );
    let Verdict::Inconclusive { cause, reason } = verdict(&report) else {
        panic!("{:?}", report.verdicts)
    };
    assert_eq!(*cause, InconclusiveCause::Comparison);
    assert!(
        reason.contains("the truncation of the series decides"),
        "{reason}"
    );
    let comparison = &report.data_comparisons[0];
    assert!(comparison.p_data < comparison.level && comparison.p_total >= comparison.level);
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets[0].starts_with("ω against"))
        .unwrap();
    assert_eq!(budget.dominant().unwrap().source, BudgetSource::Truncation);
}

#[test]
fn what_cannot_be_compared_is_undecided_with_its_cause() {
    let source = "given D : data from \"gap.csv\" with columns J, Δ ± σ\ncompare Δ with Δ of D";
    let cause = |report: &weylc::PipelineReport| match verdict(report) {
        Verdict::Inconclusive { cause, reason } => (*cause, reason.clone()),
        other => panic!("{other:?}"),
    };
    // Distinguish a missing file under an existing root from a session with no root.
    let mut session = CompileSession::from_source("ising.weyl", format!("{ISING}\n{source}\n"));
    session.data_root =
        Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"));
    let (missing, reason) = cause(&session.run_pipeline().unwrap());
    assert_eq!(missing, InconclusiveCause::MissingInput);
    assert!(reason.contains("gap.csv"), "{reason}");

    let header = run(
        "header",
        &[("gap.csv", "J, σ, Δ\n0.1, 0.002, 1.8\n".into())],
        source,
    );
    assert!(cause(&header).1.contains("header"));

    let negative = run("negative", &[("gap.csv", "0.1, 1.8, 0\n".into())], source);
    assert!(cause(&negative).1.contains("not positive"));

    let free = run(
        "free",
        &[("gap.csv", "1.8, 0.002\n".into())],
        "given D : data from \"gap.csv\" with columns Δ ± σ\ncompare Δ with Δ of D",
    );
    assert!(cause(&free).1.contains("neither a column"));

    session.data_root = None;
    let report = session.run_pipeline().unwrap();
    assert!(cause(&report).1.contains("not read from a file"));
}

#[test]
fn a_comparison_names_a_declared_column_with_an_uncertainty() {
    let rejected = |statements: &str| {
        let session = CompileSession::from_source("ising.weyl", format!("{ISING}\n{statements}\n"));
        let checked = session.check();
        assert!(checked.has_errors(), "{statements}");
        session.render_diagnostics(&checked.diagnostics)
    };
    assert!(rejected("compare Δ with Δ of D").contains("not a declared data set"));
    assert!(
        rejected("given D : data from \"gap.csv\" with columns J, Δ\ncompare Δ with Δ of D")
            .contains("states no uncertainty")
    );
    assert!(
        rejected("given D : data from \"gap.csv\" with columns J, Δ ± σ\ncompare Δ with E of D")
            .contains("no column `E`")
    );
    assert!(
        rejected("given D : data from \"../gap.csv\" with columns J, Δ ± σ")
            .contains("not a path below")
    );
    assert!(rejected("given D : data from \"gap.csv\" with columns J, Δ ± J").contains("twice"));
    assert!(
        rejected(
            "given D : data from \"gap.csv\" with columns J, Δ ± σ\ncompare Δ with Δ of D at J = 1/5"
        )
        .contains("fixed by `at` as well")
    );
}

#[test]
fn a_coupling_is_estimated_from_a_measured_dispersion() {
    let report = run(
        "infer",
        &[("omega.dat", dispersion_rows(&MOMENTA, 0.001))],
        &format!("{DISPERSION}\nestimate J from ω with E of K by least squares"),
    );
    assert!(verdict_of(&report, "infer.least_squares").is_pass());
    let [inference] = &report.inferences[..] else {
        panic!()
    };
    let [j] = &inference.parameters[..] else {
        panic!()
    };
    assert_eq!(j.name, "J @ E of K");
    assert!(j.lower < 0.2 && 0.2 < j.upper, "{j:?}");
    assert!((j.value - 0.2).abs() < 1e-4, "{j:?}");
    let half = (j.upper - j.lower) / 2.0;
    assert!((half - 2.0 * j.standard_error).abs() < 0.05 * half, "{j:?}");
    assert!(
        j.truncation_shift.is_some_and(|shift| shift < 1e-6),
        "{j:?}"
    );
    assert_eq!((inference.rows, inference.degrees_of_freedom), (6, 5));
    assert_eq!(inference.sha256.len(), 64);
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["J @ E of K"])
        .unwrap();
    assert_eq!(budget.dominant().unwrap().source, BudgetSource::Input);
}

#[test]
fn an_estimate_from_a_lower_order_fits_worse_and_says_why() {
    let report = run(
        "infer-low",
        &[("omega.dat", dispersion_rows(&MOMENTA, 0.001))],
        &format!("{DISPERSION}\nestimate J from ω through order 2 with E of K by least squares"),
    );
    let Verdict::Inconclusive { cause, reason } = verdict_of(&report, "infer.least_squares") else {
        panic!("{:?}", report.verdicts)
    };
    assert_eq!(*cause, InconclusiveCause::Comparison);
    assert!(
        reason.contains("the truncation of the series decides"),
        "{reason}"
    );
    let j = &report.inferences[0].parameters[0];
    assert_eq!(j.name, "J @ E of K through order 2");
    assert_eq!(
        report.next_steps[0].action,
        Action::UseRetainedOrders { from: 2, to: 8 }
    );
    assert!(0.2 > j.upper, "{j:?}");

    let report = run(
        "infer-coarse",
        &[("omega.dat", dispersion_rows(&MOMENTA, 0.01))],
        &format!("{DISPERSION}\nestimate J from ω through order 2 with E of K by least squares"),
    );
    assert!(verdict_of(&report, "infer.least_squares").is_pass());
    let j = &report.inferences[0].parameters[0];
    assert!(j.lower < 0.2 && 0.2 < j.upper, "{j:?}");
}

#[test]
fn data_that_do_not_single_out_the_parameters_leave_them_undecided() {
    let half = std::f64::consts::FRAC_PI_2;
    let reason = |case: &str, rows: String, statement: &str| {
        let report = run(
            case,
            &[("omega.dat", rows)],
            &format!("{DISPERSION}\n{statement}"),
        );
        assert!(report.inferences.is_empty());
        match verdict_of(&report, "infer.least_squares") {
            Verdict::Inconclusive { cause, reason } => (*cause, reason.clone()),
            other => panic!("{other:?}"),
        }
    };
    let (cause, why) = reason(
        "infer-sign",
        dispersion_rows(&[half, half, half], 0.001),
        "estimate J from ω with E of K by least squares",
    );
    assert_eq!(cause, InconclusiveCause::Comparison);
    assert!(why.contains("separate values"), "{why}");
    let (cause, why) = reason(
        "infer-one-row",
        dispersion_rows(&[1.0], 0.001),
        "estimate J from ω with E of K by least squares",
    );
    assert_eq!(cause, InconclusiveCause::Unsupported);
    assert!(
        why.contains("1 row(s) do not determine 1 parameter(s)"),
        "{why}"
    );
    let (cause, why) = reason(
        "infer-stranger",
        dispersion_rows(&MOMENTA, 0.001),
        "estimate g from ω with E of K at J = 1/5 by least squares",
    );
    assert_eq!(cause, InconclusiveCause::Unsupported);
    assert!(why.contains("does not depend on `g`"), "{why}");
}

#[test]
fn an_estimate_of_what_the_data_give_or_the_statement_fixes_is_rejected() {
    for (statement, expected) in [
        (
            "estimate k from ω with E of K by least squares",
            "`k` is a column of `K`",
        ),
        (
            "estimate J from ω with E of K at J = 1/5 by least squares",
            "fixed by `at` and estimated as well",
        ),
        (
            "estimate (J, J) from ω with E of K by least squares",
            "`J` is estimated twice",
        ),
        (
            "estimate J from ω with E of Q by least squares",
            "`Q` is not a declared data set",
        ),
    ] {
        let session = CompileSession::from_source(
            "ising.weyl",
            format!("{ISING}\n{DISPERSION}\n{statement}\n"),
        );
        let diagnostics = session.run_pipeline().expect_err(statement);
        let rendered = session.render_diagnostics(&diagnostics);
        assert!(rendered.contains(expected), "{rendered}");
    }
}

#[test]
fn an_omission_follows_what_is_estimated_or_weighed() {
    let omission =
        "given J_perp : omitted interaction \"interchain coupling\" at scale 1/5 on H_eff";
    let carries = |case: &str, statement: &str, target: &str| {
        let report = run(
            case,
            &[("omega.dat", dispersion_rows(&MOMENTA, 0.001))],
            &format!("{DISPERSION}\n{omission}\n{statement}"),
        );
        let mut budgets = report
            .budget
            .iter()
            .filter(|b| b.targets[0].contains(target));
        let budgets: Vec<_> = budgets.by_ref().collect();
        assert!(!budgets.is_empty(), "{:?}", report.budget);
        for budget in budgets {
            let named = |e: &&weyl_types::BudgetEntry| {
                e.source == BudgetSource::ModelAssumption && e.detail.contains("J_perp")
            };
            assert_eq!(budget.entries.iter().filter(named).count(), 1, "{budget:?}");
        }
    };
    carries(
        "omission-infer",
        "estimate J from ω with E of K by least squares",
        "J @ E of K",
    );
    carries(
        "omission-models",
        "compare ω against ω through order 1 with E of K at J = 1/5",
        "against E of K",
    );
}

#[test]
fn data_weigh_two_orders_of_one_prediction() {
    let weigh = |case: &str, sigma: f64, statement: &str| {
        run(
            case,
            &[("omega.dat", dispersion_rows(&MOMENTA, sigma))],
            &format!("{DISPERSION}\n{statement}"),
        )
    };
    let report = weigh(
        "models-sharp",
        0.0001,
        "compare ω against ω through order 1 with E of K at J = 1/5",
    );
    assert!(
        verdict_of(&report, "compare.models").is_pass(),
        "{:?}",
        report.verdicts
    );
    let [comparison] = &report.model_comparisons[..] else {
        panic!()
    };
    assert_eq!(comparison.preferred.as_deref(), Some("ω"));
    assert_eq!(comparison.second.name, "ω through order 1");
    assert!(comparison.support_data > comparison.threshold);
    assert!(comparison.support_total > comparison.threshold);
    assert_eq!(
        comparison.support_data,
        comparison.second.chi2_data - comparison.first.chi2_data
    );
    assert!(comparison.second.widening > comparison.first.widening);

    let swapped = weigh(
        "models-swapped",
        0.0001,
        "compare ω through order 1 against ω with E of K at J = 1/5",
    );
    assert!(verdict_of(&swapped, "compare.models").is_pass());
    let other = &swapped.model_comparisons[0];
    assert_eq!(other.preferred.as_deref(), Some("ω"));
    assert_eq!(other.support_data, -comparison.support_data);

    let coarse = weigh(
        "models-coarse",
        1.0,
        "compare ω against ω through order 1 with E of K at J = 1/5",
    );
    let Verdict::Inconclusive { cause, reason } = verdict_of(&coarse, "compare.models") else {
        panic!("{:?}", coarse.verdicts)
    };
    assert_eq!(*cause, InconclusiveCause::Comparison);
    assert!(
        reason.contains("the uncertainty of the data decides"),
        "{reason}"
    );
    assert!(coarse.model_comparisons[0].preferred.is_none());
    let [step] = &coarse.next_steps[..] else {
        panic!("{:?}", coarse.next_steps)
    };
    assert_eq!(step.dominant, BudgetSource::Input);
    assert_eq!(
        step.action,
        Action::SharpenData {
            dataset: "K".into(),
            column: "E".into()
        }
    );
    assert!(report.next_steps.is_empty());
}

#[test]
fn two_expansions_weighed_together_carry_the_coarser_truncation() {
    let truncation = |case: &str, statement: &str| {
        let report = run(
            case,
            &[("omega.dat", dispersion_rows(&MOMENTA, 0.0001))],
            &format!(
                "expand H_low ≔ pCUT of H around H₀ to total order 4 in (J)\n\
                 define ν(k) ≔ one-particle dispersion of H_low\n{DISPERSION}\n{statement}"
            ),
        );
        let (_, node) = report
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.pass == "compare.models")
            .expect("the comparison is a node of the derive graph");
        format!("{:?}", node.out_err.trunc)
    };
    let forward = truncation(
        "coarser-forward",
        "compare ω against ν with E of K at J = 1/5",
    );
    let backward = truncation(
        "coarser-backward",
        "compare ν against ω with E of K at J = 1/5",
    );
    assert!(forward.contains("ExponentVector([5])"), "{forward}");
    assert_eq!(forward, backward);
}

#[test]
fn a_lead_within_the_neglected_terms_prefers_neither() {
    let (j, k) = (0.2f64, 1.0f64);
    let second_order = 2.0 - 2.0 * j * k.cos() + j * j * k.sin().powi(2);
    let rows = format!("{k} {second_order} 0.0005\n").repeat(3);
    let report = run(
        "models-truncation",
        &[("omega.dat", rows)],
        &format!(
            "{DISPERSION}\ncompare ω through order 3 against ω through order 2 with E of K at J = 1/5"
        ),
    );
    let comparison = &report.model_comparisons[0];
    let Verdict::Inconclusive { reason, .. } = verdict_of(&report, "compare.models") else {
        panic!("{comparison:?}")
    };
    assert!(
        reason.contains("the size of the neglected terms decides"),
        "{reason}"
    );
    assert!(comparison.second.chi2_data < 1e-12, "{comparison:?}");
    assert!(comparison.support_data <= -comparison.threshold);
    assert!(comparison.support_total > -comparison.threshold);
    assert!(comparison.preferred.is_none());
    let [step] = &report.next_steps[..] else {
        panic!("{:?}", report.next_steps)
    };
    assert_eq!(step.dominant, BudgetSource::Truncation);
    assert_eq!(step.action, Action::UseRetainedOrders { from: 2, to: 8 });
}

#[test]
fn a_prediction_is_not_weighed_against_itself() {
    let session = CompileSession::from_source(
        "ising.weyl",
        format!("{ISING}\n{DISPERSION}\ncompare ω against ω with E of K at J = 1/5\n"),
    );
    let diagnostics = session.run_pipeline().expect_err("weighed against itself");
    let rendered = session.render_diagnostics(&diagnostics);
    assert!(rendered.contains("weighed against itself"), "{rendered}");
}

#[test]
fn an_undecided_comparison_at_the_last_order_asks_for_the_next() {
    let (j, k) = (0.3f64, 1.0f64);
    let report = run(
        "next-order",
        &[("omega.dat", format!("{k} {} 0.0000003\n", exact(j, k)))],
        &format!("{DISPERSION}\ncompare ω with E of K at J = 3/10"),
    );
    let comparison = &report.data_comparisons[0];
    assert_eq!(comparison.verdict, "undecided", "{comparison:?}");
    assert_eq!((comparison.order, comparison.available), (8, 8));
    let [step] = &report.next_steps[..] else {
        panic!("{:?}", report.next_steps)
    };
    assert_eq!(step.dominant, BudgetSource::Truncation);
    assert_eq!(
        step.action,
        Action::RaiseOrder {
            expansion: "H_eff".into(),
            from: 8,
            to: 9
        }
    );
    assert!(
        step.to_string()
            .contains("derive `H_eff` to total order 9 instead of 8")
    );
}

#[test]
fn a_dispersion_on_a_plane_is_compared_at_both_components_of_the_momentum() {
    const SQUARE: &str = include_str!("../../../examples/ising_square_pcut.weyl");
    let second = |j: f64, x: f64, y: f64| {
        2.0 + j * j
            - 2.0 * j * (x.cos() + y.cos())
            - 0.5 * j * j * ((2.0 * x).cos() + (2.0 * y).cos())
            - 2.0 * j * j * x.cos() * y.cos()
    };
    let rows: String = [(0.0, 0.0), (0.4, 2.1), (2.9, 0.7), (1.3, 1.9)]
        .iter()
        .map(|(x, y)| format!("{x} {y} {} 0.001\n", second(0.1, *x, *y)))
        .collect();
    let files = [
        ("surface.dat", rows.as_str()),
        ("line.dat", "0.0 1.6 0.001\n"),
    ];
    let run = |statements: &str| {
        let program = SQUARE.replace("to total order 6", "to total order 2");
        let session = data_session("square.weyl", format!("{program}\n{statements}\n"), &files);
        session.run_pipeline().unwrap_or_else(|diagnostics| {
            panic!("{}", session.render_diagnostics(&diagnostics));
        })
    };
    let report = run(
        "given S : data from \"surface.dat\" with columns kx, ky, E ± s\ncompare ω with E of S at J = 1/10",
    );
    let comparison = &report.data_comparisons[0];
    assert!(comparison.chi2_data < 1e-12, "{comparison:?}");
    assert!(verdict(&report).is_pass());

    let report = run(
        "given S : data from \"line.dat\" with columns k, E ± s\ncompare ω with E of S at J = 1/10",
    );
    let Verdict::Inconclusive { reason, .. } = verdict(&report) else {
        panic!("{:?}", verdict(&report))
    };
    assert!(reason.contains("has no column `kx`"), "{reason}");
}

/// The exact gap at `J = 1/5`, `2 (1 − J)`, as one row of a data set `G`.
const GAP: &str = "given G : data from \"gap.dat\" with columns Δ ± σ";

#[test]
fn an_estimated_coupling_carries_its_uncertainty_into_a_later_comparison() {
    let files = |sigma: f64, gap: f64| {
        vec![
            ("omega.dat", dispersion_rows(&MOMENTA, sigma)),
            ("gap.dat", format!("{gap} 0.0001\n")),
        ]
    };
    let program = format!(
        "{DISPERSION}\n{GAP}\nestimate J from ω with E of K by least squares\ncompare Δ with Δ of G using J estimated with E of K"
    );
    let report = run("estimated-input", &files(1e-3, 1.6008), &program);
    let j = &report.inferences[0].parameters[0];
    let comparison = &report.data_comparisons[0];
    let [input] = &comparison.inputs[..] else {
        panic!("{comparison:?}")
    };
    assert_eq!(input.estimate, "J @ E of K");
    assert_eq!(
        (input.value, input.standard_error),
        (j.value, j.standard_error)
    );
    assert!((input.contribution - 2.0 * j.standard_error).abs() < 1e-3 * j.standard_error);
    let residual = 1.6008 - 2.0 * (1.0 - j.value);
    let alone = (residual / 1e-4).powi(2);
    let carried = residual.powi(2) / (1e-8 + input.contribution.powi(2));
    assert!(alone > 4.0, "the gap alone would reject: {alone}");
    assert!((comparison.chi2_data - carried).abs() < 1e-6 * carried.max(1.0));
    assert!(verdict(&report).is_pass(), "{:?}", verdict(&report));
    assert!(comparison.summary().contains("from J @ E of K"));
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["Δ against Δ of G"])
        .unwrap();
    assert!(
        budget
            .entries
            .iter()
            .any(|e| e.detail.starts_with("standard error of J @ E of K"))
    );

    let report = run("estimated-input-far", &files(1e-3, 1.62), &program);
    assert!(matches!(verdict(&report), Verdict::Fail(_)));

    // Two predictions weighed with the estimated coupling list it in both budgets.
    let weighed = format!(
        "{DISPERSION}\n{GAP}\nestimate J from ω with E of K by least squares\ncompare Δ against Δ through order 1 with Δ of G using J estimated with E of K"
    );
    let report = run("estimated-input-weighed", &files(1e-3, 1.6008), &weighed);
    let [comparison] = &report.model_comparisons[..] else {
        panic!("{:?}", report.model_comparisons)
    };
    let [input] = &comparison.inputs[..] else {
        panic!("{comparison:?}")
    };
    assert_eq!(input.estimate, "J @ E of K");
    assert!(input.contribution > 0.0);
    for target in ["Δ against Δ of G", "Δ through order 1 against Δ of G"] {
        let budget = report
            .budget
            .iter()
            .find(|b| b.targets == [target])
            .unwrap();
        assert!(
            budget
                .entries
                .iter()
                .any(|e| e.detail.starts_with("standard error of J @ E of K")),
            "{budget:?}"
        );
    }
}

#[test]
fn a_parameter_is_taken_only_from_an_estimate_made_from_other_data() {
    let rejected = |statements: &str| {
        let session = CompileSession::from_source("ising.weyl", format!("{ISING}\n{statements}\n"));
        let diagnostics = session
            .run_pipeline()
            .expect_err("the statement is rejected");
        session.render_diagnostics(&diagnostics)
    };
    let missing = rejected(&format!(
        "{DISPERSION}\n{GAP}\ncompare Δ with Δ of G using J estimated with E of K"
    ));
    assert!(
        missing.contains("no earlier statement estimates `J` with `E of K`"),
        "{missing}"
    );
    let same = rejected(&format!(
        "{DISPERSION}\nestimate J from ω with E of K by least squares\ncompare ω with E of K using J estimated with E of K"
    ));
    assert!(same.contains("the two are not independent"), "{same}");
    let twice = rejected(&format!(
        "{DISPERSION}\n{GAP}\nestimate J from ω with E of K by least squares\ncompare Δ with Δ of G at J = 1/5 using J estimated with E of K"
    ));
    assert!(
        twice.contains("fixed by `at` and taken from an estimate"),
        "{twice}"
    );
}

#[test]
fn an_undecided_estimate_leaves_the_comparison_that_uses_it_undecided() {
    let report = run(
        "estimated-input-undecided",
        &[
            (
                "omega.dat",
                "1.5707963267948966 2.0 0.001\n1.5707963267948966 2.0 0.001\n".into(),
            ),
            ("gap.dat", "1.6 0.0001\n".into()),
        ],
        &format!(
            "{DISPERSION}\n{GAP}\nestimate J from ω with E of K by least squares\ncompare Δ with Δ of G using J estimated with E of K"
        ),
    );
    let Verdict::Inconclusive { reason, .. } = verdict(&report) else {
        panic!("{:?}", verdict(&report))
    };
    assert!(reason.contains("`J @ E of K` has no value"), "{reason}");
}

#[test]
fn multi_parameter_fit_propagates_covariance_into_a_later_comparison() {
    let model = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σˣ_i σˣ_{i+2}
expand H_eff ≔ pCUT of H around H₀ to total order 3 in (J, g)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given K : data from \"omega_nnn.dat\" with columns k, E ± s
given G : data from \"gap_nnn.dat\" with columns Δ ± σ
estimate (J, g) from ω with E of K by least squares
compare Δ with Δ of G using J estimated with E of K, g estimated with E of K
";
    // Compute exact 3rd-order series values at (J0, g0) = (0.05, 0.02) on clustered momenta
    // so that cos(k) and cos(2k) are strongly correlated and cov(J, g) != 0.
    // First derive the series to evaluate synthetic noiseless data from the same model.
    let base_session =
        CompileSession::from_source("nnn-base.weyl", model.split("given K :").next().unwrap());
    let base = base_session.run_pipeline().unwrap();
    let eval_multi = |name: &str, j: f64, g: f64| -> f64 {
        let s = base.series.iter().find(|s| s.name == name).unwrap();
        let weyl_tir::TirKernel::MultiSeriesTable { terms, .. } = &s.kernel else {
            panic!("{name}")
        };
        terms
            .iter()
            .map(|(e, c)| c.to_f64() * j.powi(e[0] as i32) * g.powi(e[1] as i32))
            .sum()
    };
    let omega_at = |k: f64, j: f64, g: f64| -> f64 {
        base.series
            .iter()
            .filter_map(|s| match &s.kind {
                weylc::pass::SeriesKind::Hopping {
                    dispersion,
                    delta,
                    row: 0,
                    imaginary: false,
                } if dispersion == "ω" => {
                    let v = eval_multi(&s.name, j, g);
                    Some(if *delta == 0 {
                        v
                    } else {
                        2.0 * v * (f64::from(*delta) * k).cos()
                    })
                }
                _ => None,
            })
            .sum()
    };
    let (j0, g0) = (0.05, 0.02);
    let ks = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85];
    let sigma_k = 0.002;
    let shifts = [0.4, -0.3, 0.2, -0.5, 0.3, -0.1];
    let omega_rows: String = ks
        .iter()
        .zip(shifts)
        .map(|(&k, s)| format!("{k} {} {sigma_k}\n", omega_at(k, j0, g0) + s * sigma_k))
        .collect();
    let gap0 = eval_multi("Δ", j0, g0);
    let session = data_session(
        "nnn.weyl",
        model,
        &[
            ("omega_nnn.dat", omega_rows),
            ("gap_nnn.dat", format!("{} 0.0005\n", gap0 + 0.002)),
        ],
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert!(
        verdict_of(&report, "infer.least_squares").is_pass(),
        "{:?}",
        report.verdicts
    );
    let [inference] = &report.inferences[..] else {
        panic!("{:?}", report.inferences)
    };
    assert_eq!(inference.parameters.len(), 2);
    let cov_jg = inference.covariance[0][1];
    assert!(
        cov_jg.abs() > 1e-10,
        "expected non-zero cov(J, g): {cov_jg}"
    );

    let [comparison] = &report.data_comparisons[..] else {
        panic!("{:?}", report.data_comparisons)
    };
    assert_eq!(comparison.inputs.len(), 2);
    let [in_j, in_g] = &comparison.inputs[..] else {
        unreachable!()
    };
    assert!((in_j.covariances[&in_g.estimate] - cov_jg).abs() < 1e-15);
    assert!((in_g.covariances[&in_j.estimate] - cov_jg).abs() < 1e-15);

    // Check chi2_data uses the full 2x2 covariance (including off-diagonal cov(J, g)),
    // not just the diagonal variances.
    let j_hat = in_j.value;
    let g_hat = in_g.value;
    let eps = 1e-7;
    let dj =
        (eval_multi("Δ", j_hat + eps, g_hat) - eval_multi("Δ", j_hat - eps, g_hat)) / (2.0 * eps);
    let dg =
        (eval_multi("Δ", j_hat, g_hat + eps) - eval_multi("Δ", j_hat, g_hat - eps)) / (2.0 * eps);
    let r = (gap0 + 0.002) - eval_multi("Δ", j_hat, g_hat);
    let var_diag =
        0.0005f64.powi(2) + (dj * in_j.standard_error).powi(2) + (dg * in_g.standard_error).powi(2);
    let var_full = var_diag + 2.0 * dj * dg * cov_jg;
    let chi2_full = r * r / var_full;
    let chi2_diag = r * r / var_diag;
    assert!(
        (comparison.chi2_data - chi2_full).abs() < 1e-4 * chi2_full.max(1.0),
        "chi2_data {} != full-covariance {}",
        comparison.chi2_data,
        chi2_full
    );
    assert!(
        (comparison.chi2_data - chi2_diag).abs() > 0.05 * chi2_full,
        "chi2_data {} should differ from diagonal-only {}",
        comparison.chi2_data,
        chi2_diag
    );
}

#[test]
fn a_subsequent_estimate_can_use_an_earlier_estimate_from_other_data() {
    // Stage 1 estimates J from the nearest-neighbor Ising dispersion (g = 0), then Stage 2
    // estimates g on a second dataset of the NNN dispersion using J estimated in Stage 1.
    let model = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σˣ_i σˣ_{i+2}
expand H_eff ≔ pCUT of H around H₀ to total order 3 in (J, g)
define ω(k) ≔ one-particle dispersion of H_eff
given K : data from \"omega_j.dat\" with columns k, E ± s
given M : data from \"omega_g.dat\" with columns k, E ± s
estimate J from ω with E of K at g = 0 by least squares
estimate g from ω with E of M using J estimated with E of K by least squares
";
    let base =
        CompileSession::from_source("seq-base.weyl", model.split("given K :").next().unwrap())
            .run_pipeline()
            .unwrap();
    let omega_at = |k: f64, j: f64, g: f64| -> f64 {
        base.series
            .iter()
            .filter_map(|s| match &s.kind {
                weylc::pass::SeriesKind::Hopping {
                    dispersion,
                    delta,
                    row: 0,
                    imaginary: false,
                } if dispersion == "ω" => {
                    let weyl_tir::TirKernel::MultiSeriesTable { terms, .. } = &s.kernel else {
                        panic!()
                    };
                    let v: f64 = terms
                        .iter()
                        .map(|(e, c)| c.to_f64() * j.powi(e[0] as i32) * g.powi(e[1] as i32))
                        .sum();
                    Some(if *delta == 0 {
                        v
                    } else {
                        2.0 * v * (f64::from(*delta) * k).cos()
                    })
                }
                _ => None,
            })
            .sum()
    };
    let rows_j: String = MOMENTA
        .iter()
        .map(|&k| format!("{k} {} 0.002\n", omega_at(k, 0.05, 0.0)))
        .collect();
    let rows_g: String = MOMENTA
        .iter()
        .map(|&k| format!("{k} {} 0.002\n", omega_at(k, 0.05, 0.03)))
        .collect();
    let mut files = vec![("omega_j.dat", &rows_j), ("omega_g.dat", &rows_g)];
    let session = data_session("seq.weyl", model, &files);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(report.inferences.len(), 2);
    let [first, second] = &report.inferences[..] else {
        unreachable!()
    };
    assert!((first.parameters[0].value - 0.05).abs() < 1e-4);
    assert!((second.parameters[0].value - 0.03).abs() < 1e-4);
    assert_eq!(second.inputs.len(), 1);
    assert_eq!(second.inputs[0].estimate, "J @ E of K");
    assert!(second.inputs[0].contribution > 0.0);
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["g @ E of M"])
        .expect("budget for g @ E of M");
    assert!(
        budget
            .entries
            .iter()
            .any(|e| e.detail.starts_with("standard error of J @ E of K"))
    );
    // The inferred type of g @ E of M inherits the epistemic provenance of J @ E of K.
    let g_ty = report
        .hir
        .types
        .named_types
        .get("g @ E of M")
        .expect("type for g @ E of M");
    let g_err = format!("{:?}", g_ty.err.epi);
    assert!(
        g_err.contains("E of K"),
        "expected transitive epistemic provenance from E of K: {g_err}"
    );

    // Reject self-conflicting target.
    let bad = model.replace(
        "estimate g from ω with E of M using J estimated with E of K by least squares",
        "estimate J from ω with E of M using J estimated with E of K by least squares",
    );
    let errs = CompileSession::from_source("seq-bad.weyl", bad)
        .check()
        .diagnostics;
    assert!(
        errs.iter()
            .any(|d| d.message.contains("estimated and taken from an estimate")),
        "{errs:?}"
    );

    // Reject transitive reuse of K's data through g (which depended on J from K).
    let transitive =
        format!("{model}compare ω with E of K at J = 1/20 using g estimated with E of M\n");
    let errs = CompileSession::from_source("seq-trans.weyl", transitive)
        .check()
        .diagnostics;
    assert!(
        errs.iter().any(|d| d.message.contains("not independent")),
        "{errs:?}"
    );

    // Reject dataset aliases pointing to the same file and column.
    let aliased = format!(
        "{model}given K2 : data from \"./omega_j.dat\" with columns k, E2 ± s2\n\
compare ω with E2 of K2 at g = 0 using J estimated with E of K\n"
    );
    let errs = CompileSession::from_source("seq-alias.weyl", aliased)
        .check()
        .diagnostics;
    assert!(
        errs.iter().any(|d| d.message.contains("not independent")),
        "{errs:?}"
    );

    // Shared J enters twice, once directly and once through fitted g.
    let joint_dep = format!(
        r#"{model}given G : data from "gap.dat" with columns k, E ± s
compare ω with E of G using J estimated with E of K, g estimated with E of M
"#
    );
    let row = format!("0 {} 0.001\n", omega_at(0., 0.05, 0.03) + 0.001);
    let joint = data_session(
        "seq-joint.weyl",
        joint_dep,
        &[
            ("omega_j.dat", &rows_j),
            ("omega_g.dat", &rows_g),
            ("gap.dat", &row),
        ],
    )
    .run_pipeline()
    .unwrap();
    let deriv = |k: f64, j: bool| {
        let h = 1e-6;
        let at = |x| {
            if j {
                omega_at(k, 0.05 + x, 0.03)
            } else {
                omega_at(k, 0.05, 0.03 + x)
            }
        };
        (at(h) - at(-h)) / (2. * h)
    };
    let dot = |i, j| {
        MOMENTA
            .iter()
            .map(|&k| deriv(k, i) * deriv(k, j))
            .sum::<f64>()
    };
    let v = first.covariance[0][0];
    let noise = 0.002f64.powi(2);
    // Sherman-Morrison inverse of σ²I + v G Gᵀ.
    let denom = dot(false, false) - dot(true, false).powi(2) / (noise / v + dot(true, true));
    let sensitivity = -dot(true, false) * noise / (noise + v * dot(true, true)) / denom;
    assert!((second.sensitivities["J @ E of K"][0] - sensitivity).abs() < 1e-7);
    let cov = sensitivity * v;
    assert!((second.cross_covariance["J @ E of K"][0] - cov).abs() < 1e-12);
    let (a, b) = (deriv(0., true), deriv(0., false));
    let expected = 1e-6 / (1e-6 + a * a * v + 2. * a * b * cov + b * b * noise / denom);
    assert!((joint.data_comparisons[0].chi2_data - expected).abs() < 1e-6);

    // A downstream comparison consuming g (fitted from M using J from K) inherits K's
    // data provenance in its runtime error tag as well.
    let chain_cmp = format!(
        "{model}given N : data from \"omega_n.dat\" with columns k, E ± s\n\
compare ω with E of N at J = 1/20 using g estimated with E of M\n"
    );
    // N is an independent input with precisely the same samples as M.
    files.push(("omega_n.dat", &rows_g));
    let session2 = data_session("seq-chain.weyl", chain_cmp, &files);
    let report2 = session2
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session2.render_diagnostics(&d)));
    let (_, cmp_node) = report2
        .graph
        .nodes
        .iter()
        .find(|(_, n)| n.pass == "compare.data")
        .expect("compare.data node");
    let cmp_epi = format!("{:?}", cmp_node.out_err.epi);
    assert!(
        cmp_epi.contains("omega_j.dat") && cmp_epi.contains("omega_g.dat"),
        "expected transitive data provenance in compare.data out_err: {cmp_epi}"
    );
}

#[test]
fn declared_parameter_uncertainty_enters_standalone_series_and_estimate_budgets() {
    let src = "
units h = 1
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given h : energy
given J : small parameter ± δJ
define H₀ ≔ − h Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ pCUT of H around H₀ to O(J⁵)
define e₀   ≔ ⟨vac| H_eff |vac⟩ / L
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
estimate (x_c, zν) from Δ by dlog-Padé in J
";
    let session = CompileSession::from_source("standalone-spread.weyl", src);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let e0_budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "e₀"))
        .expect("budget for e₀");
    assert!(
        e0_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::Input && e.detail.contains("J ± δJ")
        }),
        "expected declared spread of J in e₀ budget: {:?}",
        e0_budget.entries
    );
    let xc_budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "x_c"))
        .expect("budget for x_c");
    assert!(
        xc_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::Input && e.detail.contains("J ± δJ")
        }),
        "expected declared spread of J in x_c budget: {:?}",
        xc_budget.entries
    );
}

#[test]
fn composite_units_dimension_mismatch_certified_exclusion_and_free_param_model_compare() {
    let ising = include_str!("../../../examples/ising_chain_pcut.weyl");

    // 1. Composite unit `meV/atom` (with `units h = 1 meV` -> `e₀` in meV/atom, 1:1 scale).
    // e₀(J=0.2) = -1 - 0.01 - ... ≈ -1.0101.
    let comp_src = format!(
        "{}\ngiven D : data from \"e0_mev.dat\" with columns J, E ± s in meV/atom\ncompare e₀ with E of D\n",
        ising.replace("units  h = 1", "units  h = meV = 1")
    );
    let s1 = data_session(
        "comp-unit.weyl",
        comp_src,
        &[("e0_mev.dat", "0.2 -1.0101 0.005\n")],
    );
    let r1 = s1
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s1.render_diagnostics(&d)));
    assert_eq!(r1.data_comparisons[0].verdict, "consistent");

    // 2. Column-dimension mismatch: comparing energy gap Δ against an angular column `in deg`.
    let bad_dim = format!(
        "{ising}\ngiven D : data from \"bad_dim.dat\" with columns J, E ± s in deg\ncompare Δ with E of D\n"
    );
    let s2 = data_session(
        "bad-dim.weyl",
        bad_dim,
        &[("bad_dim.dat", "0.2 1.6 0.01\n")],
    );
    let r2 = s2.run_pipeline().unwrap();
    assert!(
        r2.verdicts.iter().any(|(_, v)| matches!(
            v,
            weyl_oracle::Verdict::Inconclusive { reason, .. }
                if reason.contains("does not match the dimension")
        )),
        "{:?}",
        r2.verdicts
    );

    // 3. Certified bound-backed exclusion: Ising chain x_c = 1 has a free-fermion certified bound (0.0).
    let cert_src = format!(
        "{ising}\ngiven D : data from \"xc_wrong.dat\" with columns x ± s\ncompare x_c with x of D\n"
    );
    let s3 = data_session(
        "cert-excl.weyl",
        cert_src,
        &[("xc_wrong.dat", "0.5 0.01\n")],
    );
    let r3 = s3.run_pipeline().unwrap();
    assert_eq!(r3.data_comparisons[0].verdict, "excluded");
    assert!(
        r3.data_comparisons[0].bound_backed,
        "expected bound_backed=true: {:?}",
        r3.data_comparisons[0]
    );
    assert!(
        r3.data_comparisons[0]
            .diagnostic
            .contains("certified bound"),
        "{:?}",
        r3.data_comparisons[0]
    );

    // 4. Model comparison with a free parameter: compare ω(k) (with free J fitted by GLS)
    // against fixed-J ω(k) (or wrong fixed J = 0.5) on data generated at J = 0.2.
    let omega_rows: String = [0.0f64, 0.7, 1.4, 2.1, 2.8]
        .iter()
        .map(|&k| format!("{k} {} 0.005\n", 2.0 - 2.0 * 0.2 * k.cos()))
        .collect();
    let free_data = [("free_mc.dat", omega_rows)];
    let mc_src = format!(
        "{ising}\n\
given D : data from \"free_mc.dat\" with columns k, E ± s\n\
compare ω against Δ with E of D\n"
    );
    let s4 = data_session("free-mc.weyl", mc_src, &free_data);
    let r4 = s4
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s4.render_diagnostics(&d)));
    assert_eq!(r4.model_comparisons.len(), 1);
    let mc = &r4.model_comparisons[0];
    assert_eq!(mc.first.free_params, 1);
    assert_eq!(mc.second.free_params, 1);
    assert_eq!(mc.preferred.as_deref(), Some("ω"), "{mc:?}");
    assert!(mc.summary().contains("ΔAIC"), "{}", mc.summary());

    // 5. Unidentifiable free parameter (`e₀ through order 1` has zero J¹ coefficient) is rejected as undecided.
    let unident_src = format!(
        "{ising}\n\
given D : data from \"free_mc.dat\" with columns k, E ± s\n\
compare ω against e₀ through order 1 with E of D\n"
    );
    let s5 = data_session("unident-mc.weyl", unident_src, &free_data);
    let r5 = s5.run_pipeline().unwrap();
    assert!(
        r5.verdicts.iter().any(|(_, v)| matches!(
            v,
            weyl_oracle::Verdict::Inconclusive { reason, .. } if reason.contains("not identifiable")
        )),
        "{:?}",
        r5.verdicts
    );
}

#[test]
fn omitted_model_assumptions_propagate_into_epi_budget_and_exclusion_diagnosis() {
    // Exact transverse-field Ising chain gap at J = 0.05 is ~ 1.90; shift data by 0.15
    // so truncation (~1e-4) and data uncertainty (1e-3) are ruled out and data exclude Δ.
    let files = [("shifted_gap.dat", "0.05 1.75 0.001\n")];

    let with_omissions = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
given J_perp  : omitted interaction \"interchain coupling\" at scale 1/5
given soc     : omitted interaction \"spin-orbit coupling\" at scale 1/1000
given phonons : model assumption \"spin-phonon coupling\"
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J⁴)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given D : data from \"shifted_gap.dat\" with columns J, Δ ± σ
compare Δ with Δ of D
";
    let s = data_session("omissions.weyl", with_omissions, &files);
    let checked = s.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let h_eff_err = &checked.hir.types.named_types["H_eff"].err;
    assert!(
        h_eff_err.epi.sources.iter().any(
            |src| matches!(src, weyl_types::EpiSource::ModelOmission(o) if o.name == "J_perp")
        ),
        "expected ModelOmission in H_eff EpiKind: {:?}",
        h_eff_err.epi
    );

    let report = s
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
    assert_eq!(report.data_comparisons.len(), 1);
    let cmp = &report.data_comparisons[0];
    assert_eq!(cmp.verdict, "excluded");
    assert_eq!(cmp.suspected_assumptions.len(), 3);
    assert_eq!(cmp.suspected_assumptions[0].name, "J_perp");
    assert_eq!(cmp.suspected_assumptions[0].priority, "primary");
    assert_eq!(cmp.suspected_assumptions[1].name, "phonons");
    assert_eq!(cmp.suspected_assumptions[1].priority, "unquantified");
    assert_eq!(cmp.suspected_assumptions[2].name, "soc");
    assert_eq!(cmp.suspected_assumptions[2].priority, "secondary");

    assert!(
        report.budget.iter().any(|b| b
            .entries
            .iter()
            .any(|e| e.source == weyl_types::BudgetSource::ModelAssumption
                && e.detail.contains("J_perp"))),
        "expected ModelAssumption entry in ErrorBudget: {:?}",
        report.budget
    );
    assert!(
        report.next_steps.iter().any(|step| {
            step.dominant == weyl_types::BudgetSource::ModelAssumption
                && matches!(
                    &step.action,
                    weylc::budget::Action::InspectModelAssumption { assumption, .. }
                        if assumption == "J_perp"
                )
        }),
        "expected InspectModelAssumption(J_perp) in next_steps: {:?}",
        report.next_steps
    );

    let without_omissions = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J⁴)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given D : data from \"shifted_gap.dat\" with columns J, Δ ± σ
compare Δ with Δ of D
";
    let s_plain = data_session("no-omissions.weyl", without_omissions, &files);
    let rep_plain = s_plain
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s_plain.render_diagnostics(&d)));
    assert_eq!(rep_plain.data_comparisons[0].verdict, "excluded");
    assert!(
        rep_plain.next_steps.iter().any(|step| {
            step.dominant == weyl_types::BudgetSource::ModelAssumption
                && matches!(
                    step.action,
                    weylc::budget::Action::AuditUndeclaredModelAssumptions
                )
        }),
        "expected AuditUndeclaredModelAssumptions when excluded with no declared omissions: {:?}",
        rep_plain.next_steps
    );

    // Targeted omission `on H_eff` propagates transitively to `Δ`, ranks as primary suspect,
    // and is NOT duplicated in ErrorBudget.
    let targeted = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
given J_perp : omitted interaction \"interchain coupling\" at scale 1/5 on H_eff
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J⁴)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given D : data from \"shifted_gap.dat\" with columns J, Δ ± σ
compare Δ with Δ of D
";
    let s_tgt = data_session("targeted-omission.weyl", targeted, &files);
    let rep_tgt = s_tgt
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s_tgt.render_diagnostics(&d)));
    assert_eq!(rep_tgt.data_comparisons[0].suspected_assumptions.len(), 1);
    assert_eq!(
        rep_tgt.data_comparisons[0].suspected_assumptions[0].name,
        "J_perp"
    );
    let j_perp_entries: usize = rep_tgt
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "Δ"))
        .unwrap()
        .entries
        .iter()
        .filter(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("J_perp")
        })
        .count();
    assert_eq!(
        j_perp_entries, 1,
        "ModelAssumption for J_perp must not be duplicated in budget: {:?}",
        rep_tgt.budget
    );
    // The comparison budget `Δ against Δ of D` must ALSO include the inherited omission `J_perp`.
    let cmp_budget = rep_tgt
        .budget
        .iter()
        .find(|b| b.targets == ["Δ against Δ of D"])
        .expect("comparison budget");
    assert!(
        cmp_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("J_perp")
        }),
        "inherited omission J_perp must appear in comparison budget: {cmp_budget:?}"
    );

    // Unknown `on TARGET` must be rejected with E0101.
    let unknown_target = "
given J_perp : omitted interaction \"interchain coupling\" on MissingTarget
";
    let chk_bad = CompileSession::from_source("bad-target.weyl", unknown_target).check();
    assert!(
        chk_bad
            .diagnostics
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101),
        "unknown omission target must trigger E0101: {:?}",
        chk_bad.diagnostics
    );

    // Omission scoped `on H` propagates transitively to `H_eff` and MUST appear in `H_eff`'s
    // ErrorBudget (not only in downstream comparison budgets).
    let on_h_src = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
given J_perp : omitted interaction \"interchain coupling\" at scale 1/5 on H
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J⁴)
";
    let rep_on_h = CompileSession::from_source("on-h.weyl", on_h_src)
        .run_pipeline()
        .unwrap();
    let heff_budget = rep_on_h
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "H_eff"))
        .expect("H_eff budget");
    assert!(
        heff_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("J_perp")
        }),
        "omission scoped `on H` must appear in `H_eff` budget: {heff_budget:?}"
    );
}

/// An omission travels with the error tag alone: every form of derivation passes it on, and
/// nothing that does not depend on its target receives it.
#[test]
fn an_omission_must_bear_on_something_with_an_error_tag() {
    for (target, reason) in [
        ("σ", "carries no error tag"),
        ("Λ", "carries no error tag"),
        ("nowhere", "unknown symbol"),
    ] {
        let src = format!(
            "
given Λ : dimer
given σ : qubit on vertices(Λ)
given gap : omitted interaction \"interchain coupling\" on {target}
define H ≔ − Σ_i σᶻ_i
"
        );
        let checked = CompileSession::from_source("omission-target.weyl", &src).check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.message.contains(reason)),
            "{target}: {:?}",
            checked.diagnostics
        );
    }
}

#[test]
fn omissions_reach_every_result_through_its_error_tag() {
    let lattice = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
given gap : omitted interaction \"interchain coupling\" at scale 0.0025 on TARGET
define H₀ ≔ − Σ_i σᶻ_i
define V  ≔ − J Σ_i σˣ_i σˣ_{i+1}
define H  ≔ H₀ + V
define M ≔ Σ_i σˣ_i
define free ≔ Σ_i σʸ_i
expand H_eff ≔ SW of H around H₀ to O(J³)
define ω(k) ≔ one-particle dispersion of H_eff
define I(k) ≔ one-particle weight of M in H_eff
define S(k) ≔ structure factor of M in H_eff
define Δ    ≔ ω(0)
estimate (x_c, zν) from Δ by dlog-Padé in J
";
    let dimer = "
given Λ : dimer
given σ : qubit on vertices(Λ)
given g : small parameter
given gap : omitted interaction \"interchain coupling\" at scale 0.0025 on TARGET
define H₀ ≔ − Σ_i σᶻ_i
define V  ≔ − g σˣ_1 σˣ_2
define H  ≔ H₀ + V
define M ≔ σᶻ_1 + σᶻ_2
define free ≔ σʸ_1
expand H_eff ≔ SW of H around H₀ to O(g³)
define M_eff ≔ dress M in H_eff
define twice ≔ 2 H_eff
define c ≔ [M_eff, H_eff]
";
    let omitted = |source: &str, target: &str| -> Vec<String> {
        let source = source.replace("TARGET", target);
        let checked = CompileSession::from_source("omission.weyl", source).check();
        assert!(!checked.has_errors(), "{target}: {:?}", checked.diagnostics);
        let types = &checked.hir.types.named_types;
        types
            .iter()
            .filter(|(_, typed)| {
                typed.err.epi.sources.iter().any(|s| {
                    matches!(s, weyl_types::EpiSource::ModelOmission(o)
                        if o.scale.as_ref().is_some_and(|s| s.to_string() == "1/400"))
                })
            })
            .map(|(name, _)| name.to_string())
            .collect()
    };
    let derived = ["H_eff", "ω", "I", "S", "Δ", "x_c", "zν"];
    let expect = |source, target, names: &[&str]| {
        let found = omitted(source, target);
        let mut missing: Vec<&str> = names.to_vec();
        missing.retain(|n| !found.iter().any(|f| f == n));
        let extra: Vec<&String> = found
            .iter()
            .filter(|f| !names.contains(&f.as_str()))
            .collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "on {target}: missing {missing:?}, unexpected {extra:?}"
        );
    };
    expect(lattice, "H_eff", &derived);
    expect(lattice, "V", &[&["V", "H"][..], &derived].concat());
    expect(lattice, "J", &[&["J", "V", "H"][..], &derived].concat());
    expect(lattice, "H₀", &[&["H₀", "H"][..], &derived].concat());
    expect(lattice, "M", &["M", "I", "S"]);
    expect(lattice, "Δ", &["Δ", "x_c", "zν"]);
    expect(lattice, "x_c", &["x_c"]);
    let derived = ["H_eff", "M_eff", "twice", "c"];
    expect(dimer, "H", &[&["H"][..], &derived].concat());
    expect(dimer, "M", &["M", "M_eff", "c"]);
    expect(dimer, "g", &[&["g", "V", "H"][..], &derived].concat());
}

#[test]
fn pade_omissions_enter_budget_and_block_uncertainty_gate() {
    let ising = include_str!("../../../examples/ising_chain_pcut.weyl");
    let with_omission =
        format!("{ising}\ngiven gap : omitted interaction \"chain\" at scale 1/5 on x_c\n");
    let report = CompileSession::from_source("pade_omission.weyl", &with_omission)
        .run_pipeline()
        .unwrap();
    let est = report
        .estimates
        .iter()
        .find(|e| e.name == "x_c")
        .expect("x_c estimate");
    assert!(
        est.err
            .epi
            .sources
            .iter()
            .any(|s| matches!(s, weyl_types::EpiSource::ModelOmission(o) if o.name == "gap")),
        "expected ModelOmission on runtime Estimate.err: {:?}",
        est.err
    );
    let xc_budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "x_c"))
        .expect("x_c budget");
    assert!(
        xc_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("gap")
        }),
        "expected ModelAssumption entry in x_c budget: {xc_budget:?}"
    );
    assert!(
        xc_budget.certified.is_none(),
        "x_c total must not be certified under unbounded model omission: {xc_budget:?}"
    );

    let gated = format!("{with_omission}require uncertainty of x_c < 10⁻³\n");
    let err = CompileSession::from_source("pade_omission_gate.weyl", &gated)
        .run_pipeline()
        .unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("unbounded model idealization")),
        "expected uncertainty gate rejection under unbounded omission: {err:?}"
    );
}

#[test]
fn targeted_omissions_propagate_to_generated_hopping_series_and_fitted_input_exclusions() {
    let ising = include_str!("../../../examples/ising_chain_pcut.weyl");
    // 1. Omission scoped to H_eff must propagate into generated hopping series such as ω.t[0].
    let scoped = format!(
        "{ising}\ngiven interchain : omitted interaction \"interchain\" at scale 1/5 on H_eff\n"
    );
    let report = CompileSession::from_source("hopping_omission.weyl", &scoped)
        .run_pipeline()
        .unwrap();
    let hopping_budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "ω.t[0]"))
        .expect("ω.t[0] budget");
    assert!(
        hopping_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("interchain")
        }),
        "expected H_eff omission on generated hopping series ω.t[0]: {hopping_budget:?}"
    );

    // 2. Omission scoped to Δ, inherited by fitted J, must appear in suspected_assumptions
    // and next_steps when ω (using fitted J) is excluded by incompatible data.
    let gap_data = "1.90 0.005\n1.90 0.005\n";
    let bad_omega_data = "0.0 1.40 0.005\n1.57 1.40 0.005\n3.14 1.40 0.005\n";
    let src = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
given gap_om : omitted interaction \"gap shift\" at scale 1/5 on Δ
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J⁴)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given D_gap : data from \"gap.dat\" with columns Δ ± s
estimate J from Δ with Δ of D_gap by least squares
given D_w : data from \"omega.dat\" with columns k, E ± s
compare ω with E of D_w using J estimated with Δ of D_gap
";
    let s = data_session(
        "inherited_omission.weyl",
        src,
        &[("gap.dat", gap_data), ("omega.dat", bad_omega_data)],
    );
    let r = s
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
    assert_eq!(r.data_comparisons.len(), 1, "verdicts: {:?}", r.verdicts);
    let cmp = &r.data_comparisons[0];
    assert_eq!(cmp.verdict, "excluded");
    assert!(
        cmp.suspected_assumptions.iter().any(|a| a.name == "gap_om"),
        "expected omission inherited via fitted J_fit in suspected_assumptions: {cmp:?}"
    );
    assert!(
        r.next_steps.iter().any(|step| {
            matches!(
                &step.action,
                weylc::budget::Action::InspectModelAssumption { assumption, .. }
                    if assumption == "gap_om"
            )
        }),
        "expected InspectModelAssumption(gap_om) in next_steps: {:?}",
        r.next_steps
    );
}

#[test]
fn honeycomb_comparison_uses_the_modulus_of_the_complex_bloch_sum() {
    let program = include_str!("../../../examples/ising_honeycomb_pcut.weyl")
        .replace("to total order 4", "to total order 1");
    let rows: String = [(0.0_f64, 0.0_f64), (0.4, 2.1), (2.9, 0.7), (1.3, 1.9)]
        .into_iter()
        .map(|(x, y)| {
            let modulus = (3.0 + 2.0 * (x.cos() + y.cos() + (x - y).cos())).sqrt();
            format!("{x} {y} {} 0.001\n", 2.0 - 0.1 * modulus)
        })
        .collect();
    let session = data_session(
        "honeycomb.weyl",
        format!(
            "{program}\ngiven S : data from \"surface.dat\" with columns kx, ky, E ± s\ncompare ω with E of S at J = 1/10\n"
        ),
        &[("surface.dat", rows)],
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let comparison = &report.data_comparisons[0];
    assert!(comparison.chi2_data < 1e-12, "{comparison:?}");
    assert!(verdict(&report).is_pass());
}

/// XX+YY cancels the pair-creation channel. Build the microscopic Hamiltonian
/// directly in the invariant one-flip sector of a periodic 4×4 lattice.
/// Each bond exchanges the two possible flip locations with amplitude −2J.
#[test]
fn lieb_xy_all_branches_match_finite_volume_ed() {
    let j = 0.1;
    let site = |x: usize, y: usize, a: usize| 3 * (4 * (y % 4) + x % 4) + a;
    let mut h = vec![vec![0.0; 48]; 48];
    let mut expected = Vec::new();
    let mut data = [String::new(), String::new(), String::new()];
    for x in 0..4 {
        for y in 0..4 {
            let a = site(x, y, 0);
            for b in [
                site(x, y, 1),
                site(x + 3, y, 1),
                site(x, y, 2),
                site(x, y + 3, 2),
            ] {
                h[a][b] = -2.0 * j;
                h[b][a] = -2.0 * j;
            }
            let [kx, ky] = [x, y].map(|n| n as f64 * std::f64::consts::FRAC_PI_2);
            let gap = 2.0 * j * (4.0 + 2.0 * (kx.cos() + ky.cos())).sqrt();
            for (rows, energy) in data.iter_mut().zip([2.0 - gap, 2.0, 2.0 + gap]) {
                expected.push(energy);
                rows.push_str(&format!("{kx} {ky} {energy} 0.001\n"));
            }
        }
    }
    for (i, row) in h.iter_mut().enumerate() {
        row[i] = 2.0;
    }
    let (eig, _, _) = weyl_oracle::ed::jacobi(h).unwrap();
    expected.sort_by(f64::total_cmp);
    for (a, b) in eig.iter().zip(expected) {
        assert!((a - b).abs() < 1e-11);
    }
    for (branch, rows) in ["ω", "ω_band1", "ω_upper"].into_iter().zip(data) {
        let program = include_str!("../../../examples/lieb_xy_pcut.weyl");
        let session = data_session(
            "lieb.weyl",
            format!(
                "{program}\ngiven S : data from \"bands.dat\" with columns kx, ky, E ± s\ncompare {branch} with E of S at J = 1/10\n"
            ),
            &[("bands.dat", rows)],
        );
        let report = session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        let cmp = &report.data_comparisons[0];
        assert!(cmp.chi2_data < 1e-12, "{branch}: {cmp:?}");
    }
}

#[test]
fn six_harmonics_have_reproducible_gls_fit() {
    let src = r#"
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given a, b, c, d, f, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − a Σ_i σˣ_i σˣ_{i+1} − b Σ_i σˣ_i σˣ_{i+2} − c Σ_i σˣ_i σˣ_{i+3} − d Σ_i σˣ_i σˣ_{i+4} − f Σ_i σˣ_i σˣ_{i+5} − g Σ_i σˣ_i σˣ_{i+6}
expand H_eff ≔ pCUT of H around H₀ to total order 1 in (a,b,c,d,f,g)
define ω(k) ≔ one-particle dispersion of H_eff
given D : data from "six.dat" with columns k, E ± s
estimate (a,b,c,d,f,g) from ω with E of D by least squares
"#;
    let truth = [0.0001, -0.1, 0.02, 0.07, -0.05, 0.08];
    let rows: String = (0..16)
        .map(|i| {
            let k = i as f64 * std::f64::consts::TAU / 16.;
            let energy = 2.
                - 2. * truth
                    .iter()
                    .enumerate()
                    .map(|(j, x)| x * (k * (j + 1) as f64).cos())
                    .sum::<f64>();
            format!("{k} {energy} 0.01\n")
        })
        .collect();
    let s = data_session("six.weyl", src, &[("six.dat", rows)]);
    let r = s
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
    assert_eq!(r.inferences.len(), 1, "{:?}", r.verdicts);
    for (q, x) in r.inferences[0].parameters.iter().zip(truth) {
        assert!((q.value - x).abs() < 1e-8);
        assert!((q.standard_error - 0.01 / 32f64.sqrt()).abs() < 1e-8);
    }
    assert_eq!(r.inferences, s.run_pipeline().unwrap().inferences);
}

#[test]
fn distant_affine_fit_and_python_provenance() {
    for suffix in ["", " backend python_gls seed 73 samples 1024"] {
        let r = run(
            "far",
            &[("fit.dat", "-82 1\n-81 1\n-83 1\n".into())],
            &format!(
                "given D : data from \"fit.dat\" with columns E ± s\nestimate J from Δ through order 1 with E of D by least squares{suffix}"
            ),
        );
        let fit = &r.inferences[0];
        assert!((fit.parameters[0].value - 42.).abs() < 1e-8);
        if !suffix.is_empty() {
            assert!(
                matches!(&fit.backend,Some(weyl_types::EpiSource::ExternalInference{backend,seed:73,samples:1024}) if backend=="python_gls")
            );
            assert!((fit.sampled_errors[0] - 1. / 12f64.sqrt()).abs() < 0.03);
            assert!(
                r.budget
                    .iter()
                    .flat_map(|b| &b.entries)
                    .any(|e| e.detail.contains("python_gls seed=73 samples=1024"))
            );
        }
    }
}

#[test]
fn certified_offset_is_profiled_once() {
    let r = run(
        "offset",
        &[("offset.dat", "1.2 0.1\n1.2 0.1\n".into())],
        "given D : data from \"offset.dat\" with columns x ± s\nestimate a from x_c plus offset with x of D within 2σ by least squares",
    );
    let i = &r.inferences[0];
    assert!(i.bound_backed);
    let q = &i.parameters[0];
    assert!(q.truncation_shift.is_none());
    assert!((q.upper - 0.2 - 0.2 / 2f64.sqrt() - i.certified_radius.unwrap()).abs() < 1e-9);
}

#[test]
fn three_predictions_need_unanimous_support() {
    for (sigma, decisive) in [(0.00001, true), (1., false)] {
        let rows: String = MOMENTA
            .iter()
            .map(|k| format!("{k} {} {sigma}\n", exact(0.2, *k)))
            .collect();
        for at in [" at J = 1/5", ""] {
            let r = run(
                "three",
                &[("omega.dat", rows.clone())],
                &format!(
                    "{DISPERSION}\ncompare ω through order 1 against ω through order 2 against ω with E of K{at}"
                ),
            );
            let m = &r.model_comparisons[0];
            assert_eq!(m.candidates.len(), 3);
            assert_eq!(m.candidates[2].free_params, usize::from(at.is_empty()));
            assert_eq!(m.preferred.as_deref(), decisive.then_some("ω"), "{m:?}");
            assert!((m.ranking.weights_total.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn scheduler_uses_the_declared_ceiling() {
    for (limit, start, through, verdict) in [
        (2, 1, "", "undecided"),
        (6, 1, "", "consistent"),
        (6, 5, " through order 1", "consistent"),
    ] {
        let src = ISING.split("estimate (").next().unwrap().replace(
            "total order 8 in (J)",
            &format!("total order {limit} in (J) starting at order {start}"),
        );
        let rows = format!("1.0 {} 0.001\n", exact(0.2, 1.));
        let s = data_session(
            "auto.weyl",
            format!("{src}\n{DISPERSION}\ncompare ω{through} with E of K at J = 1/5\n"),
            &[("omega.dat", rows)],
        );
        let r = s
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
        assert_eq!(r.data_comparisons.len(), 1);
        let c = &r.data_comparisons[0];
        assert_eq!(c.order, limit.min(3), "{c:?}");
        assert_eq!(c.available, start.max(c.order));
        assert_eq!(
            r.telemetry
                .iter()
                .filter(|t| t.node == "scheduler.next_steps")
                .count(),
            (c.order - 1) as usize
        );
        assert_eq!(c.verdict, verdict, "{c:?}");
        assert_eq!(r.next_steps.is_empty(), limit == 6);
    }
}

#[test]
fn energy_units_scale_predictions_uncertainties_and_gls() {
    let model = ISING.replace("units  h = 1", "units ℏ = k_B = 1\nunits h = 1 eV");
    for (unit, ev) in [
        ("eV", 1.),
        ("meV", 0.001),
        ("μeV", 1e-6),
        ("K", 8.617333262145179e-5),
        ("THz", 0.004135667696923859),
        ("GHz", 4.135667696923859e-6),
        ("cm⁻¹", 1.2398419843320026e-4),
    ] {
        let src = format!(
            "{model}\ngiven D : data from \"gap.dat\" with columns E ± s in {unit}\ncompare Δ with E of D at J = 1/5\nestimate J from Δ through order 1 with E of D by least squares\ncompare Δ against Δ through order 1 with E of D at J = 1/5\n"
        );
        let rows = format!("{} {}\n{} {}\n", 1.61 / ev, 0.01 / ev, 1.59 / ev, 0.01 / ev);
        let s = data_session("units.weyl", src, &[("gap.dat", rows)]);
        let r = s
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
        assert_eq!(r.data_comparisons.len(), 1, "{unit} {:?}", r.verdicts);
        let c = &r.data_comparisons[0];
        assert!((c.chi2_data - 2.).abs() < 1e-9);
        let i = &r.inferences[0];
        assert!((i.parameters[0].value - 0.2).abs() < 1e-10);
        assert!((i.parameters[0].standard_error - 0.005 / 2f64.sqrt()).abs() < 1e-10);
        for row in [
            &c.measured_rows[0],
            &i.measured_rows[0],
            &r.model_comparisons[0].second.measured_rows[0],
        ] {
            assert!((row.value * ev - 1.6).abs() < 1e-10);
            assert!((row.data_sigma * ev - 0.01).abs() < 1e-10);
        }
        assert!((i.measured_rows[0].diagnostic * ev - 0.4).abs() < 1e-10);
    }
}

#[test]
fn unitless_extrapolation_refuses_an_energy_column() {
    let src = format!(
        "{}\ngiven D : data from \"x.dat\" with columns x ± s in meV\ncompare x_c with x of D\n",
        ISING.replace("units  h = 1", "units h = 1 meV")
    );
    let r = data_session("unitless.weyl", src, &[("x.dat", "1 0.01\n")])
        .run_pipeline()
        .unwrap();
    assert!(matches!(verdict(&r),Verdict::Inconclusive{reason,..} if reason.contains("E0510")));
}

#[test]
fn shared_nonzero_radius_does_not_shrink_with_sample_count() {
    use weylc::{
        Pass, PassCx,
        data_compare::{DataComparePass, LeastSquaresPass},
    };
    let src = format!(
        "{ISING}\ngiven D : data from \"x.dat\" with columns E ± s\nestimate J from x_c plus offset with E of D within 2σ by least squares\ngiven G : data from \"g.dat\" with columns E ± s\ncompare Δ through order 1 with E of G using J estimated with E of D\n"
    );
    let rows = "1.25 0.1\n".repeat(4);
    let r = data_session(
        "profile.weyl",
        src,
        &[("x.dat", rows.as_str()), ("g.dat", "1.6 0.01\n")],
    )
    .run_pipeline()
    .unwrap();
    let mut cx = PassCx::new(r.hir, r.sir, Default::default());
    cx.data_files.insert("x.dat".into(), rows.into_bytes());
    cx.data_files.insert("g.dat".into(), b"1.6 0.01\n".to_vec());
    cx.artifacts.series = r.artifacts.series;
    cx.artifacts.estimates = r.artifacts.estimates;
    // Recenter the exact singleton {1} at 9/8. The triangle inequality
    // independently certifies the enclosing radius 1/8.
    let e = cx
        .artifacts
        .estimates
        .iter_mut()
        .find(|e| e.name == "x_c")
        .unwrap();
    assert_eq!(e.value, 1.);
    e.value += 0.125;
    let cert = e.certified_bound.as_mut().unwrap();
    cert.bound += 0.125;
    cert.source.push_str(", recentered at 9/8");
    let mut node = r
        .graph
        .nodes
        .iter()
        .find(|(_, n)| n.pass == LeastSquaresPass::NAME)
        .unwrap()
        .1
        .clone();
    let params = serde_json::from_value(node.params.clone()).unwrap();
    LeastSquaresPass.run(&mut node, &mut cx, &params);
    let i = &cx.inferences[0];
    let a = &i.parameters[0];
    assert!(i.bound_backed && a.truncation_shift.is_none());
    assert!((a.lower + 0.1).abs() < 1e-10 && (a.upper - 0.35).abs() < 1e-10);
    let mut compare = r
        .graph
        .nodes
        .values()
        .find(|n| n.pass == DataComparePass::NAME)
        .unwrap()
        .clone();
    let params = serde_json::from_value(compare.params.clone()).unwrap();
    DataComparePass.run(&mut compare, &mut cx, &params);
    let c = &cx.data_comparisons[0];
    assert_eq!(c.inputs[0].certified_radius, Some(0.125));
    // Statistical variance is 0.01² + 4 × (0.1² / 4). Only the total
    // comparison can absorb the 0.15 residual in the shared displacement.
    assert!(
        (c.chi2_data - 0.15_f64.powi(2) / 0.0101).abs() < 1e-10,
        "{c:?}"
    );
    assert!(c.chi2_total < 1e-10, "{c:?}");
}

#[test]
fn fitted_and_given_parameters_share_the_same_calibration_error() {
    let source = r#"
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given a : small parameter
given b : small parameter ± δb
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − a Σ_i σˣ_i σˣ_{i+1} − b Σ_i σˣ_i σˣ_{i+2}
expand H_eff ≔ pCUT of H around H₀ to total order 1 in (a,b)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ ≔ ω(0)
given A : data from "a.dat" with columns E ± s
given B : data from "b.dat" with columns E ± s
estimate a from Δ with E of A at b = 1/10, δb = 1/20 by least squares
compare Δ with E of B at b = 1/10, δb = 1/20 using a estimated with E of A
"#;
    let s = data_session(
        "shared.weyl",
        source,
        &[("a.dat", "1.6 0.1\n1.6 0.1\n"), ("b.dat", "1.5 0.1\n")],
    );
    let r = s
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
    let c = &r.data_comparisons[0];
    assert!((c.inputs[0].covariances["given b"] + 0.0025).abs() < 1e-10);
    // a+b is independent of the common calibration of b.
    assert!((c.chi2_data - 2. / 3.).abs() < 1e-8, "{c:?}");
}

#[test]
fn sibling_fits_inherit_only_their_shared_parent_noise() {
    let source = r#"
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given a, b, c : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − a Σ_i σˣ_i σˣ_{i+1} − b Σ_i σˣ_i σˣ_{i+2} − c Σ_i σˣ_i σˣ_{i+3}
expand H_eff ≔ pCUT of H around H₀ to total order 1 in (a,b,c)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ ≔ ω(0)
given A : data from "a.dat" with columns E ± s
given B : data from "b.dat" with columns E ± s
given C : data from "c.dat" with columns E ± s
given D : data from "d.dat" with columns E ± s
estimate a from Δ with E of A at b = 0, c = 0 by least squares
estimate b from Δ with E of B at c = 0 using a estimated with E of A by least squares
estimate c from Δ with E of C at b = 0 using a estimated with E of A by least squares
compare Δ with E of D at a = 0 using b estimated with E of B, c estimated with E of C
"#;
    let files = [
        ("a.dat", "1.8 0.1\n1.8 0.1\n"),
        ("b.dat", "1.6 0.1\n1.6 0.1\n"),
        ("c.dat", "1.4 0.1\n1.4 0.1\n"),
        ("d.dat", "1.5 0.1\n"),
    ];
    let s = data_session("siblings.weyl", source, &files);
    let r = s
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", s.render_diagnostics(&d)));
    // Var(a)=.01/8, Var(b)=Var(c)=2 Var(a), Cov(b,c)=Var(a).
    let c = &r.data_comparisons[0];
    assert!((c.inputs[0].covariances["c @ E of C"] - 0.00125).abs() < 1e-12);
    assert!((c.chi2_data - 0.25).abs() < 1e-10);
    let bad = data_session("reuse.weyl", source.replace("c.dat", "b.dat"), &files);
    assert!(
        bad.check()
            .diagnostics
            .iter()
            .any(|d| d.message.contains("independently twice"))
    );
}
