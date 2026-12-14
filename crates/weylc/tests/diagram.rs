//! `weylc diagram` on the example theory, end to end.

use weyl_egraph::diagram::{Guidance, SearchLimits, Strategy};
use weyl_lean::lean::LeanProject;
use weylc::diagrams::{DiagramOptions, Verdict, render, run};

const EXAMPLE: &str = include_str!("../../../examples/lagrangian_algebra.wdiag");

fn options(lean: bool) -> DiagramOptions {
    DiagramOptions {
        limits: SearchLimits::default(),
        lean,
        emit: None,
        egraph: false,
    }
}

#[test]
fn union_find_engine_agrees_and_its_chains_replay() {
    let bfs = run(EXAMPLE, &options(false)).unwrap();
    let uf = run(
        EXAMPLE,
        &DiagramOptions {
            egraph: true,
            ..options(false)
        },
    )
    .unwrap();
    assert_eq!(bfs.models, uf.models);
    assert_eq!(bfs.strategies["four_fold"], Strategy::BinaryMerges);
    assert_eq!(
        bfs.strategies["unit_twice"],
        Strategy::EGraph(Guidance::Position)
    );
    assert!(matches!(uf.strategies["four_fold"], Strategy::EGraph(_)));
    assert!(!bfs.strategies.contains_key("false_unit"));
    assert_eq!(bfs.statements.len(), uf.statements.len());
    for ((name, a, _, _), (_, b, proof, _)) in bfs.statements.iter().zip(&uf.statements) {
        assert_eq!(
            std::mem::discriminant(a),
            std::mem::discriminant(b),
            "{name}: {a:?} vs {b:?}"
        );
        if let Some(proof) = proof {
            let theorem = uf.theory.theorems.iter().find(|t| &t.name == name).unwrap();
            proof
                .proves(&uf.theory.signature, &uf.theory.rules, &theorem.rhs)
                .unwrap();
        }
    }
}

#[test]
fn automatic_derivations_follow_the_declared_equations() {
    let text = "
theory Products
object X
generator times : X X -> X
rule rotate : (X * times) ; times = (times * X) ; times
rule assoc : times = times
theorem forward : (times * X) ; times = (X * times) ; times by rotate
theorem reverse : (X * times) ; times = (times * X) ; times by rotate
theorem blocked : (times * X) ; times = (X * times) ; times by assoc
theorem independent : times * times = (X * X * times) ; (times * X) by assoc
";
    let report = run(text, &options(false)).unwrap();
    for name in ["forward", "reverse", "independent"] {
        assert_eq!(report.strategies[name], Strategy::BinaryMerges);
    }
    assert!(matches!(report.statements[2].1, Verdict::Open { .. }));
    assert!(report.statements[2].2.is_none());
}

#[test]
fn instances_refute_and_derivations_replay() {
    let report = run(EXAMPLE, &options(false)).unwrap();
    // The electric algebra is a model; the fermionic one fails commutativity only.
    assert_eq!(
        report.models,
        [
            ("electric".to_string(), vec![]),
            ("fermionic".to_string(), vec!["comm".to_string()])
        ]
    );
    let verdict = |name: &str| {
        report
            .statements
            .iter()
            .find(|s| s.0 == name)
            .map(|s| s.1.clone())
            .unwrap()
    };
    for name in [
        "unit_twice",
        "four_fold",
        "twisted_product",
        "inner_swap",
        "under_crossing",
    ] {
        assert!(
            matches!(verdict(name), Verdict::Derived { .. }),
            "{name}: {:?}",
            verdict(name)
        );
    }
    assert_eq!(
        verdict("false_unit"),
        Verdict::Refuted {
            instance: "electric".to_string()
        }
    );
    assert!(!report.success());
    // Every derivation was confirmed in the model before it was sought.
    assert!(
        report
            .statements
            .iter()
            .filter(|s| s.2.is_some())
            .all(|s| s.3 == ["electric"])
    );
    let text = render(&report);
    assert!(text.contains("theorem inner_swap: derived in 3 step(s) using assoc, comm; replayed, not checked by Lean; holds in electric"), "{text}");
    assert!(
        text.contains("[← assoc]")
            && text.contains("REFUTED: the two sides differ in the model electric"),
        "{text}"
    );
}

#[test]
fn a_statement_without_a_model_against_it_stays_open() {
    // Without interpretations nothing refutes the false statement; the search ends
    // empty-handed and says so instead of claiming anything.
    let text: String = EXAMPLE
        .lines()
        .take_while(|l| !l.starts_with("instance"))
        .collect::<Vec<_>>()
        .join("\n");
    let report = run(&text, &options(false)).unwrap();
    let (_, verdict, proof, _) = report
        .statements
        .iter()
        .find(|s| s.0 == "false_unit")
        .unwrap();
    assert!(matches!(verdict, Verdict::Open { .. }), "{verdict:?}");
    assert!(proof.is_none());
    // `by` restricts the axioms: associativity alone does not give the swap.
    let restricted = text.replace(
        "theorem inner_swap : (A * braid[A,A]) ; (mu * A) ; mu = (mu * A) ; mu",
        "theorem inner_swap : (A * braid[A,A]) ; (mu * A) ; mu = (mu * A) ; mu by assoc",
    );
    assert_ne!(restricted, text);
    let report = run(&restricted, &options(false)).unwrap();
    assert!(matches!(
        report
            .statements
            .iter()
            .find(|s| s.0 == "inner_swap")
            .unwrap()
            .1,
        Verdict::Open { .. }
    ));
}

#[test]
fn lean_checks_every_derivation() {
    if let Some(why) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {why}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("weyl-diagram-{}", std::process::id()));
    let report = run(
        EXAMPLE,
        &DiagramOptions {
            emit: Some(dir.clone()),
            ..options(true)
        },
    )
    .unwrap();
    let mut proved = 0;
    for (name, verdict, _, _) in &report.statements {
        match verdict {
            Verdict::Proved { axioms, .. } => {
                proved += 1;
                assert!(
                    axioms.iter().all(
                        |a| ["propext", "Classical.choice", "Quot.sound"].contains(&a.as_str())
                    ),
                    "{name}: {axioms:?}"
                );
            }
            Verdict::Refuted { .. } => assert_eq!(name, "false_unit"),
            other => panic!("{name}: {other:?}"),
        }
    }
    assert_eq!(proved, 5);
    assert!(dir.join("diagram_inner_swap.lean").is_file());
    let _ = std::fs::remove_dir_all(dir);
}
