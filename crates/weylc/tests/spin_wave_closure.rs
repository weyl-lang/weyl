//! Coldea Fig. 3A. Only the SW order or the measured uncertainties change.
use serde_json::json;
use std::fs;
use std::path::Path;
use weyl_oracle::Verdict;
use weyl_types::BudgetSource;
use weylc::{
    CompileSession, PipelineReport,
    budget::Action,
    mcp::{McpSession, replay_evidence_with_data},
};

const SOURCE: &str = include_str!("../../../examples/la2cuo4_spin_wave.weyl");
const COLD: &str = "la2cuo4_spin_wave_10k.dat";
const HOT: &str = "la2cuo4_spin_wave_295k.dat";
const DATA: &str = include_str!("../../../examples/la2cuo4_spin_wave_10k.dat");
const WARM: &str = include_str!("../../../examples/la2cuo4_spin_wave_295k.dat");

fn run(src: &str, data: &str) -> PipelineReport {
    let mut session = CompileSession::from_source("lco.weyl", src);
    for (name, rows) in [(COLD, data), (HOT, WARM)] {
        session
            .data_files
            .insert(name.into(), rows.as_bytes().to_vec());
    }
    session.run_pipeline().unwrap_or_else(|d| panic!("{d:?}"))
}

fn undecided(r: &PipelineReport, order: u32) {
    let c = &r.data_comparisons[0];
    assert_eq!(c.verdict, "undecided");
    assert!(c.p_data < 0.0455 && c.p_total > 0.0455);
    let b = r
        .budget
        .iter()
        .find(|b| b.targets == ["ω against E of LCO_K10"])
        .unwrap();
    assert_eq!(b.dominant().unwrap().source, BudgetSource::Truncation);
    assert!(r.next_steps.iter().any(|s| {
        s.subject.starts_with("compare ω with")
            && s.dominant == BudgetSource::Truncation
            && matches!(&s.action, Action::RaiseOrder {expansion,from,to}
                if expansion == "H_eff" && *from == order && *to > order)
    }));
}

#[test]
fn coldea_closure_and_mutations() {
    let r = run(SOURCE, DATA);
    assert!(
        r.verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && matches!(v, Verdict::Pass))
    );
    let c = &r.data_comparisons[0];
    assert_eq!(c.verdict, "consistent");
    assert!((c.chi2_data - 4.531).abs() < 0.002);
    assert_eq!(c.sha256, weyl_syntax::sha256_hex(DATA.as_bytes()));
    let b = r
        .budget
        .iter()
        .find(|b| b.targets == ["ω against E of LCO_K10"])
        .unwrap();
    for source in [
        BudgetSource::ObservableMapping,
        BudgetSource::Truncation,
        BudgetSource::FiniteCluster,
    ] {
        assert!(b.entries.iter().any(|e| e.source == source));
    }
    assert!(b.entries.iter().any(|e| e.detail.contains(&c.sha256)));
    assert!(b.certified.is_none());
    assert_eq!(r.inferences.len(), 2);
    for (dataset, t, u, chi) in [
        ("LCO_K10", 0.30, 2.2, 3.155),
        ("LCO_K295", 0.33, 2.9, 0.495),
    ] {
        let fit = r.inferences.iter().find(|i| i.dataset == dataset).unwrap();
        assert_eq!(fit.verdict, "consistent");
        assert!((fit.chi2_data - chi).abs() < 0.002);
        assert_eq!(fit.parameters.len(), 2);
        for (q, (expected, width)) in fit.parameters.iter().zip([(t, 0.02), (u, 0.4)]) {
            assert!((q.value - expected).abs() < width && (q.lower..q.upper).contains(&expected));
            assert!(q.standard_error > 0. && q.standard_error.is_finite());
        }
    }
    let models = &r.model_comparisons[0];
    assert_eq!(models.preferred.as_deref(), Some("ω"));
    assert!(models.ranking.delta_data[1] > 30. && models.ranking.delta_total[1] > 10.);
    assert_eq!(models.first.free_params, 1);
    assert_eq!(models.second.free_params, 1);

    let low = run(&SOURCE.replace("O(t⁵)", "O(t³)"), DATA);
    // NN constrains t²/U only. Compare the same fixed-U fits on both sides.
    assert!(low.inferences.is_empty());
    let nn = &low.model_comparisons[0].first;
    assert!((nn.chi2_data - 35.166).abs() < 0.002 && nn.p_data < 1e-5);
    assert!(nn.chi2_data - models.first.chi2_data > 30.);
    assert_eq!(nn.verdict, "undecided");
    undecided(&low, 2);

    let precise: String = DATA
        .lines()
        .map(|line| {
            let (row, s) = line.rsplit_once(' ').unwrap();
            format!("{row} {}\n", s.parse::<f64>().unwrap() / 2.)
        })
        .collect();
    let half = run(SOURCE, &precise);
    let changed = &half.data_comparisons[0];
    assert_eq!(changed.sha256, weyl_syntax::sha256_hex(precise.as_bytes()));
    assert_eq!(changed.largest_uncertainty, c.largest_uncertainty / 2.);
    assert!((changed.chi2_data - 4. * c.chi2_data).abs() < 1e-9);
    let fit = half
        .inferences
        .iter()
        .find(|i| i.dataset == "LCO_K10")
        .unwrap();
    assert_eq!(fit.verdict, "undecided");
    assert!(fit.p_data < 0.0455 && (fit.chi2_data - 4. * 3.155).abs() < 0.005);
    undecided(&half, 4);
}

#[test]
fn replay_binds_both_tables_and_detects_one_changed_byte() {
    let dir = std::env::temp_dir().join(format!("weyl-lco-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut session =
        McpSession::new("la2cuo4_spin_wave.weyl", SOURCE, Default::default()).unwrap();
    session.read_data_from(examples.clone());
    let log = dir.join("lco.jsonl");
    session
        .log_to(Box::new(fs::File::create(&log).unwrap()))
        .unwrap();
    let action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":session.graph_id(),"plan":[{"node":"sw.expand","params":{}}],"budget":{}});
    session.call_tool("weyl.schedule.submit", &action).unwrap();
    drop(session);
    let bytes = fs::read(log).unwrap();
    let (runs, doc) = replay_evidence_with_data(&bytes, &examples).unwrap();
    assert_eq!(runs.len(), 1);
    assert!(runs[0].matches);
    drop(runs);
    let files = &doc["runs"][0]["data_files"];
    for (name, rows) in [(COLD, DATA), (HOT, WARM)] {
        assert_eq!(files[name], weyl_syntax::sha256_hex(rows.as_bytes()));
    }
    fs::write(dir.join(COLD), DATA.replacen("323.5", "323.6", 1)).unwrap();
    fs::write(dir.join(HOT), WARM).unwrap();
    assert!(
        replay_evidence_with_data(&bytes, &dir)
            .unwrap_err()
            .contains("diverged")
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn hopping_rescaling_and_radians_reach_the_projected_operator() {
    let prefix = SOURCE.split_once("estimate (t, U)").unwrap().0;
    let src = format!("{prefix}compare ω with E of LCO_K10 at t = 1/10, U = 2 within 2σ\n")
        .replace("O(t⁵)", "O(t³)")
        .replace("in rlu", "in rad")
        .replace("118/100", "1.18");
    let data = format!("{} 0 47.2 1\n", std::f64::consts::PI);
    let energy = |s: &str| run(s, &data).data_comparisons[0].measured_rows[0].value;
    assert!((energy(&src) - 47.2).abs() < 1e-10);
    let doubled = src.replace("− t Σ", "− 2 t Σ");
    assert!((energy(&doubled) - 188.8).abs() < 1e-10);
    for (bad, reason) in [
        (src.replace("1.18", "0"), "positive numeric"),
        (
            src.replace("square lattice", "triangular lattice"),
            "square lattice",
        ),
    ] {
        let checked = CompileSession::from_source("bad.weyl", bad).check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.message.contains(reason)),
            "{:?}",
            checked.diagnostics
        );
    }
}
