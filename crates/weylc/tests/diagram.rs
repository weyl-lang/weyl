//! `weylc diagram` on the example theory, end to end.

use weyl_lean::lean::{LeanProject, STANDARD_AXIOMS};
use weyl_lean::string_diagram::SearchLimits;
use weylc::diagrams::{DiagramOptions, Verdict, render, run, run_with_exports};

const EXAMPLE: &str = include_str!("../../../examples/lagrangian_algebra.wdiag");

fn options() -> DiagramOptions {
    DiagramOptions {
        limits: SearchLimits::default(),
        emit: None,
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
    let report = run(text, &options()).unwrap();
    for i in [0, 1, 3] {
        assert!(matches!(report.statements[i].1, Verdict::Proved { .. }));
    }
    assert!(matches!(report.statements[2].1, Verdict::Open { .. }));
    assert!(report.statements[2].2.is_none());
}

#[test]
fn instances_refute_and_derivations_replay() {
    let report = run(EXAMPLE, &options()).unwrap();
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
            matches!(verdict(name), Verdict::Proved { .. }),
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
    assert!(text.contains("theorem inner_swap: PROVED"), "{text}");
    assert!(
        text.contains("checked by Lean")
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
    let report = run(&text, &options()).unwrap();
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
    let report = run(&restricted, &options()).unwrap();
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
    let mut modules = std::collections::BTreeMap::new();
    let report = run_with_exports(EXAMPLE, options().limits, |file, source| {
        assert!(modules.insert(file.to_owned(), source.to_owned()).is_none());
        Ok(())
    })
    .unwrap();
    let mut proved = 0;
    for (name, verdict, _, _) in &report.statements {
        match verdict {
            Verdict::Proved { axioms, .. } => {
                proved += 1;
                assert!(
                    axioms.iter().all(|a| STANDARD_AXIOMS.contains(&a.as_str())),
                    "{name}: {axioms:?}"
                );
            }
            Verdict::Refuted { .. } => assert_eq!(name, "false_unit"),
            other => panic!("{name}: {other:?}"),
        }
    }
    assert_eq!(proved, 5);
    assert_eq!(modules.len(), proved);
    let source = &modules["diagram_inner_swap.lean"];
    assert!(source.contains("theorem diagram_inner_swap"));
    assert!(source.contains("#print axioms diagram_inner_swap"));
}
