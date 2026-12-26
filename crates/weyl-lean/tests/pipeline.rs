//! The theorem pipeline end to end (milestones L1 and L2).
//!
//! Tests that need Lean run only where the pinned project is built (`lake exe cache get
//! && lake build` in `lean/`); elsewhere they say so and pass vacuously.

use weyl_lean::eval::{evaluate_claim, falsify};
use weyl_lean::ir::{Claim, GroupTerm, Kind, Param, ProofSource, Prop, Term, Theorem};
use weyl_lean::lean::{LeanProject, STANDARD_AXIOMS};
use weyl_lean::prove::{
    GoalState, Outcome, PortfolioPolicy, ProofBudget, ProofLog, RecordedPolicy, Sandbox,
    TacticPolicy, replay, search,
};
use weyl_lean::translate::{instance_source, translate_claim};
use weyl_lean::{ClaimStatus, TheoremStatus, check_theorem, compare_instances, library};

fn lean() -> Option<LeanProject> {
    let project = LeanProject::discover();
    match project.unavailable() {
        None => Some(project),
        Some(reason) => {
            eprintln!("skipped: {reason}");
            None
        }
    }
}

#[test]
fn electric_and_magnetic_boundaries_are_bound_to_their_subgroups() {
    let Some(_) = lean() else { return };
    let double = weyl_topo::QuantumDouble::new(weyl_group::FinGroup::cyclic(2)).unwrap();
    let group = &double.group;
    let n = group.exponent();
    let solved = weyl_topo::boundary::solve_boundary(group, Default::default()).unwrap();
    let points = solved
        .elements
        .iter()
        .map(|element| {
            (0..group.order)
                .flat_map(|g| (0..group.order).map(move |h| element.coefficient(g, h)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(points.len(), 2);
    weyl_lean::ribbon::check_points(
        n,
        &weyl_topo::boundary::boundary_equations(group, n),
        &points.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )
    .unwrap();
    let absorption =
        |k: &[u32]| double.multiplicities(k, &weyl_topo::Cocycle::trivial(k.len() as u32));
    weyl_lean::modular::check_subgroups(&double, absorption).unwrap();
    let swapped = weyl_lean::modular::check_subgroups(&double, |k| {
        absorption(if k.len() == 1 { &[0, 1] } else { &[0] })
    });
    assert!(swapped.is_err());
    let fermion = vec![1, 0, 0, 1];
    assert!(weyl_lean::modular::check(double.modular(), &[fermion]).is_err());
}

#[test]
fn condensations_and_dualities_are_evaluated_by_the_kernel() {
    let Some(_) = lean() else { return };
    use weyl_group::FinGroup;
    use weyl_lean::modular::{Failure, check_category};
    use weyl_topo::FusionData;
    use weyl_topo::condensation::{ModularCategory, ModularClaim};
    let categories = [
        ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap(),
        ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap(),
        ModularCategory::from_quantum_double(FinGroup::named("S3").unwrap()).unwrap(),
        ModularCategory::from_chiral_double("Fibonacci", FusionData::fibonacci()).unwrap(),
        ModularCategory::from_chiral_double("Ising", FusionData::ising()).unwrap(),
    ];
    for category in &categories {
        let algebras = category.lagrangians.iter().cloned();
        let claims: Vec<_> = algebras
            .map(|a| ModularClaim::Lagrangian(Box::new(a)))
            .collect();
        let started = std::time::Instant::now();
        check_category(category, &claims.iter().collect::<Vec<_>>())
            .unwrap_or_else(|e| panic!("{}: {e:?}", category.name));
        eprintln!("{}: {:?}", category.name, started.elapsed());
    }

    // The kernel evaluates the conditions itself: every false claim is refuted.
    let toric = &categories[0];
    let refuted = |claim: ModularClaim| {
        let result = check_category(toric, &[&claim]);
        assert!(
            matches!(result, Err(Failure::Refuted(_))),
            "{claim:?}: {result:?}"
        );
    };
    let mut wrong_ring = toric.lagrangians[0].clone();
    wrong_ring.boundary.fusion_rules[1][1] = vec![0, 1];
    refuted(ModularClaim::Lagrangian(Box::new(wrong_ring)));
    let mut wrong_image = toric.lagrangians[0].clone();
    let other = wrong_image
        .multiplicities
        .iter()
        .rposition(|&k| k == 0)
        .unwrap();
    wrong_image.boundary.branching[other] = vec![1, 0];
    refuted(ModularClaim::Lagrangian(Box::new(wrong_image)));
    refuted(ModularClaim::NotLagrangian(
        toric.lagrangians[0].multiplicities.clone(),
    ));
    refuted(ModularClaim::NotSymmetry((0..4).collect()));
    let fermion = toric.t.iter().position(|t| !t.is_one()).unwrap();
    let mut swap: Vec<_> = (0..4).collect();
    swap.swap(1, fermion);
    refuted(ModularClaim::Symmetry(swap.clone()));
    let mut condensed = vec![1, 0, 0, 0];
    condensed[fermion] = 1;
    let true_refusals = [
        ModularClaim::NotLagrangian(condensed),
        ModularClaim::NotSymmetry(swap),
    ];
    check_category(toric, &true_refusals.iter().collect::<Vec<_>>()).unwrap();

    // What is not a candidate at all is no evidence against one.
    refuted(ModularClaim::NotLagrangian(vec![]));
    refuted(ModularClaim::NotSymmetry(vec![]));
    refuted(ModularClaim::NotSymmetry(vec![0, 1, 2, 4]));

    // ζ₂₀² − ζ₂₀⁶ has the coefficients of √2 = ζ₁₆² − ζ₁₆⁶, in another field.
    let ising = &categories[4];
    let mut foreign = ising.lagrangians[0].clone();
    let root = |k| weyl_num::Cyclotomic::root(20, k);
    foreign.boundary.simple_dims[1] = &root(2) - &root(6);
    let result = check_category(ising, &[&ModularClaim::Lagrangian(Box::new(foreign))]);
    assert!(matches!(result, Err(Failure::NotRun(_))), "{result:?}");
}

#[test]
fn ribbon_completeness_with_cyclotomic_multiple_roots() {
    let Some(_) = lean() else { return };
    use weyl_num::Cyclotomic;
    use weyl_topo::solve::{GroebnerLimits, Poly, solve};
    let x = Poly::var(3, 1, 0);
    let delta = x.mul(&x).sub(&Poly::constant(3, 1, Cyclotomic::root(3, 2)));
    let system = [delta.mul(&delta)];
    let limits = GroebnerLimits::default();
    let result = solve(3, 1, &system, limits).unwrap();
    assert_eq!(result.points().count(), 2);
    assert!(weyl_lean::completeness::check(3, 1, &system, &result, limits.max_reductions).unwrap());
}

fn recorded(theorem: &'static str) -> impl FnMut(&str) -> Box<dyn TacticPolicy> {
    move |claim| {
        Box::new(RecordedPolicy::new(
            library::recorded_tactics(theorem, claim).unwrap_or_default(),
        ))
    }
}

#[test]
fn declarations_are_validated_and_printed() {
    for theorem in library::all() {
        theorem.validate().unwrap();
    }
    let text = library::ssb_boundary().to_string();
    assert!(
        text.contains("for all G : finite group,  H : subgroup of G"),
        "{text}"
    );
    assert!(text.contains("claim  A[H] A[H] = A[H]"));
    assert!(text.contains("claim  S[A[H]] = A[H]"));
    assert!(text.contains("falsify on G ∈ {S₃, D₄, Q₈, A₄}"));
    let text = library::modular_relations().to_string();
    assert!(
        text.contains(
            "for all g, h ∈ G with g h = h g:  S[T[S[T[S[T[F[g, h]]]]]]] = S[S[F[g, h]]]"
        ),
        "{text}"
    );

    // Unbound names and mixed sorts are refused.
    let mut bad = library::ssb_boundary();
    bad.params.pop();
    assert!(bad.validate().unwrap_err().contains("unbound subgroup `H`"));
    let mut bad = library::modular_relations();
    bad.claims[0].elements.pop();
    assert!(bad.validate().unwrap_err().contains("unbound element `h`"));
    let mut bad = library::modular_relations();
    bad.params.clear();
    assert!(bad.validate().is_err());

    for (name, order) in [
        ("S₃", 6),
        ("S3", 6),
        ("D₄", 8),
        ("Q₈", 8),
        ("A₄", 12),
        ("ℤ₂", 2),
        ("Z2 x Z2", 4),
        ("Z₂×Z₄", 8),
    ] {
        assert_eq!(library::instance(name).unwrap().order, order, "{name}");
    }
    assert!(library::instance("M11").is_none());
}

#[test]
fn falsify_finds_counterexamples_before_any_proof() {
    // True claims survive every listed instance.
    for theorem in [library::modular_relations(), library::ssb_boundary()] {
        let report = falsify(&theorem).unwrap();
        assert_eq!(report.counterexample, None, "{}", theorem.name);
        assert_eq!(
            report.checked.len(),
            theorem.falsify.len() * theorem.claims.len()
        );
    }
    // Every subgroup of S₃ (six of them) is a case of each boundary claim.
    let boundary = library::ssb_boundary();
    let s3 = library::instance("S₃").unwrap();
    assert_eq!(
        evaluate_claim(&boundary, &boundary.claims[0], &s3)
            .unwrap()
            .len(),
        6
    );

    // (ST)³ = S² without the commutation hypothesis: true on Z₂, false on S₃.
    let report = falsify(&library::modular_relations_everywhere()).unwrap();
    let counterexample = report.counterexample.unwrap();
    assert_eq!(counterexample.group, "S₃");
    assert_eq!(
        report.checked,
        [("Z₂".to_string(), "st_cubed".to_string(), 1)]
    );
    let witness = counterexample.case.witness.clone().unwrap();
    let (g, h) = (witness[0].1, witness[1].1);
    assert!(!s3.commute(g, h), "the witness is a non-commuting pair");
    assert!(counterexample.to_string().contains("fails for G = S₃"));

    // A_H = Ω fails already on Z₂ (for the trivial subgroup).
    let counterexample = falsify(&library::boundary_is_the_vacuum())
        .unwrap()
        .counterexample
        .unwrap();
    assert_eq!(counterexample.group, "Z₂");
    assert_eq!(counterexample.case.subgroups, [("H".to_string(), vec![0])]);

    // A refuted theorem never reaches Lean: this works without a Lean project.
    let nowhere = LeanProject::at("/nonexistent");
    let status = check_theorem(
        &nowhere,
        &library::modular_relations_everywhere(),
        ProofBudget::default(),
        None,
        &mut |_| Box::new(PortfolioPolicy::default()),
    )
    .unwrap();
    assert!(matches!(status, TheoremStatus::Refuted(_)));
    assert!(!status.is_proved());
    // An unrefuted theorem without Lean is an error, not a silent pass.
    let err = check_theorem(
        &nowhere,
        &library::modular_relations(),
        ProofBudget::default(),
        None,
        &mut |_| Box::new(PortfolioPolicy::default()),
    )
    .unwrap_err();
    assert!(err.contains("Lean is not available"), "{err}");
}

#[test]
fn translation_comes_with_a_correspondence_table() {
    let theorem = library::modular_relations();
    let t = translate_claim(&theorem, &theorem.claims[1]).unwrap();
    assert_eq!(t.statement.name, "modular_relations_st_cubed");
    assert_eq!(
        t.statement.binders,
        "{G : Type*} [Group G] (g h : G) (hyp0 : (g * h) = (h * g))"
    );
    assert!(
        t.statement
            .prop
            .starts_with("(labelS (labelT (labelS (labelT (labelS (labelT ((g, h) : G × G)))))))")
    );
    assert!(t.table.contains(&(
        "with g h = h g".to_string(),
        "hyp0 : (g * h) = (h * g)".to_string()
    )));

    let theorem = library::ssb_boundary();
    let t = translate_claim(&theorem, &theorem.claims[0]).unwrap();
    assert!(
        t.statement
            .binders
            .contains("[Fintype G] [DecidableEq G] {k : Type*} [Field k] [CharZero k]")
    );
    assert!(
        t.statement
            .binders
            .contains("(H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]")
    );
    assert_eq!(
        t.statement.prop,
        "(Ribbon.mul (Ribbon.boundary (k := k) H) (Ribbon.boundary (k := k) H)) = (Ribbon.boundary (k := k) H)"
    );
    assert!(
        t.table
            .iter()
            .any(|(weyl, lean)| weyl == "H : subgroup of G" && lean == "H : Subgroup G")
    );

    // The instance file carries the kernel's own multiplication table.
    let s3 = library::instance("S₃").unwrap();
    let cases = evaluate_claim(&theorem, &theorem.claims[0], &s3).unwrap();
    let (source, names) = instance_source(&theorem, &theorem.claims[0], &s3, &cases).unwrap();
    assert_eq!(names.len(), 6);
    assert!(source.contains("def mulTable : Fin 6 → Fin 6 → Fin 6"));
    assert!(source.contains("def sub5 : Subgroup Elem"));
    assert!(
        source.contains("def inSub0 : Fin 6 → Bool := ![true, false, false, false, false, false]")
    );
    assert!(source.contains("decide +kernel"));
    assert!(!source.contains("native_decide") && !source.contains("sorry"));
}

#[test]
fn lean_agrees_with_the_kernel_on_instances() {
    let Some(project) = lean() else { return };
    // True claims, label level and algebra level.
    for (theorem, groups) in [
        (library::modular_relations(), vec!["Z₂", "S₃", "Q₈"]),
        (library::ssb_boundary(), vec!["S₃"]),
    ] {
        let comparisons = compare_instances(&project, &theorem, Some(&groups)).unwrap();
        assert_eq!(comparisons.len(), groups.len() * theorem.claims.len());
        for c in &comparisons {
            assert_eq!(
                c.disagreement, None,
                "{} on {}: {:?}",
                c.claim, c.group, c.disagreement
            );
            assert_eq!(c.fails, 0);
        }
    }
    // False claims: Lean proves the negation exactly where the kernel found a failure.
    let theorem = library::modular_relations_everywhere();
    let comparisons = compare_instances(&project, &theorem, None).unwrap();
    assert_eq!(
        comparisons
            .iter()
            .map(|c| (c.holds, c.fails))
            .collect::<Vec<_>>(),
        [(1, 0), (0, 1)]
    );
    assert!(
        comparisons.iter().all(|c| c.disagreement.is_none()),
        "{comparisons:?}"
    );
    let theorem = library::boundary_is_the_vacuum();
    let comparisons = compare_instances(&project, &theorem, Some(&["S₃"])).unwrap();
    // A_H = Ω only for H = G... and not even then: Ω is supported on trivial flux.
    assert_eq!((comparisons[0].holds, comparisons[0].fails), (0, 6));
    assert_eq!(comparisons[0].disagreement, None);

    // A translation that says something else is caught: assert the opposite verdicts.
    let theorem = library::ssb_boundary();
    let s3 = library::instance("S₃").unwrap();
    let mut cases = evaluate_claim(&theorem, &theorem.claims[2], &s3).unwrap();
    cases[1].holds = false;
    let (source, _) = instance_source(&theorem, &theorem.claims[2], &s3, &cases).unwrap();
    let output = project.run(&source).unwrap();
    assert!(!output.success);
    assert!(output.first_error().is_some());
}

#[test]
fn milestone_l1_is_proved_by_the_kernel() {
    let Some(project) = lean() else { return };
    let theorem = library::modular_relations();
    let status = check_theorem(
        &project,
        &theorem,
        ProofBudget::default(),
        Some(&["Z₂", "S₃"]),
        &mut recorded("modular_relations"),
    )
    .unwrap();
    assert!(status.is_proved(), "{status:?}");
    let TheoremStatus::Checked(claims) = &status else {
        unreachable!()
    };
    assert_eq!(claims.len(), 2);
    for (name, claim) in claims {
        let ClaimStatus::Proved(report) = claim else {
            panic!("{name} is not proved")
        };
        let Outcome::Proved { axioms, .. } = &report.outcome else {
            unreachable!()
        };
        assert!(
            axioms.iter().all(|a| STANDARD_AXIOMS.contains(&a.as_str())),
            "{name}: {axioms:?}"
        );
        // The log records every call and ends with the check.
        assert_eq!(report.log.entries.last().unwrap().tool, "lean_check");
        assert_eq!(report.log.header.lean_toolchain, "leanprover/lean4:v4.36.0");
    }

    // Proof search without a recorded script: the portfolio closes S⁴ = 1 by itself.
    let translation = translate_claim(&theorem, &theorem.claims[0]).unwrap();
    let mut sandbox = Sandbox::new(
        &project,
        &theorem.name,
        translation.statement.clone(),
        ProofBudget::default(),
    );
    let report = search(&mut sandbox, &mut PortfolioPolicy::default()).unwrap();
    assert!(
        matches!(report.outcome, Outcome::Proved { .. }),
        "{:?}",
        report.outcome
    );
    assert_eq!(report.policy, "portfolio");

    // The log replays to the same hashes; a tampered one does not.
    let text = report.log.to_jsonl();
    let log = ProofLog::from_jsonl(&text).unwrap();
    assert_eq!(log, report.log);
    let outcome = replay(&project, &log, translation.statement.clone()).unwrap();
    assert_eq!(outcome, report.outcome);
    let mut tampered = log.clone();
    let at = tampered
        .entries
        .iter()
        .position(|e| e.tool == "lean_apply_tactic")
        .unwrap();
    tampered.entries[at].input = "skip".to_string();
    assert!(replay(&project, &tampered, translation.statement.clone()).is_err());
    let other = translate_claim(&theorem, &theorem.claims[1])
        .unwrap()
        .statement;
    assert!(
        replay(&project, &log, other)
            .unwrap_err()
            .contains("different statement")
    );
    assert!(
        ProofLog::from_jsonl(&text.replacen("S⁴", "S⁵", 1).replacen("labelS", "labelT", 1))
            .is_err()
    );
}

#[test]
fn the_sandbox_refuses_what_is_not_a_proof() {
    let Some(project) = lean() else { return };
    let theorem = library::modular_relations();
    let statement = translate_claim(&theorem, &theorem.claims[1])
        .unwrap()
        .statement;
    let mut sandbox = Sandbox::new(
        &project,
        &theorem.name,
        statement.clone(),
        ProofBudget::default(),
    );

    // The goal is shown with its hypothesis.
    let GoalState::Open(goals) = sandbox.goal_state().unwrap() else {
        panic!("the goal is open")
    };
    assert!(goals.contains("hyp0 : g * h = h * g"), "{goals}");
    assert!(goals.contains('⊢'));

    // `sorry`, `native_decide` and new axioms are refused before Lean sees them.
    for cheat in ["sorry", "native_decide", "exact sorry", "admit"] {
        let GoalState::Error(e) = sandbox.apply_tactic(cheat).unwrap() else {
            panic!("{cheat} was accepted")
        };
        assert!(e.contains("not allowed"), "{e}");
    }
    assert!(sandbox.tactics().is_empty());
    // A tactic Lean rejects is not kept either.
    assert!(matches!(
        sandbox.apply_tactic("exact rfl").unwrap(),
        GoalState::Error(_)
    ));
    assert!(sandbox.tactics().is_empty());
    // With nothing proved the verdict hands the goals back.
    let Outcome::Open { goals } = sandbox.check().unwrap() else {
        panic!("nothing was proved")
    };
    assert!(goals.contains('⊢'));

    // A partial proof: progress is kept, the remaining goal is handed back.
    assert!(matches!(
        sandbox
            .apply_tactic("simp only [labelS_mk, labelT_mk]")
            .unwrap(),
        GoalState::Open(_)
    ));
    assert_eq!(sandbox.tactics().len(), 1);
    assert!(matches!(sandbox.check().unwrap(), Outcome::Open { .. }));

    // Lemma search finds the library lemma, and using it closes the goal.
    let hits = sandbox.search_lemma("label_ST cubed", 10).unwrap();
    assert!(
        hits.iter()
            .any(|h| h.starts_with("WeylLib.label_ST_cubed :")),
        "{hits:?}"
    );
    assert_eq!(
        sandbox
            .apply_tactic("exact label_ST_cubed g h hyp0")
            .unwrap(),
        GoalState::Closed
    );
    assert!(matches!(sandbox.check().unwrap(), Outcome::Proved { .. }));

    // The budget is enforced.
    let tight = ProofBudget {
        max_steps: 1,
        max_seconds: 600,
    };
    let mut sandbox = Sandbox::new(&project, &theorem.name, statement, tight);
    assert!(matches!(
        sandbox.apply_tactic("skip").unwrap(),
        GoalState::Open(_)
    ));
    let GoalState::Error(e) = sandbox.apply_tactic("simp").unwrap() else {
        panic!("over budget")
    };
    assert!(e.contains("budget"));
    assert!(sandbox.exhausted());
}

#[test]
fn milestone_l2_theorem_v5_is_proved_for_every_finite_group() {
    let Some(project) = lean() else { return };
    let theorem = library::ssb_boundary();
    let status = check_theorem(
        &project,
        &theorem,
        ProofBudget::default(),
        Some(&["S₃"]),
        &mut recorded("ssb_boundary"),
    )
    .unwrap();
    assert!(status.is_proved(), "{status:?}");
    let TheoremStatus::Checked(claims) = status else {
        unreachable!()
    };
    assert_eq!(
        claims.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["idempotent", "vacuum", "s_invariant", "t_invariant"]
    );
    // Without the library lemmas the portfolio does not prove idempotency; the goal
    // comes back instead of a false success.
    let translation = translate_claim(&theorem, &theorem.claims[0]).unwrap();
    let budget = ProofBudget {
        max_steps: 3,
        max_seconds: 300,
    };
    let mut sandbox = Sandbox::new(&project, &theorem.name, translation.statement, budget);
    let report = search(&mut sandbox, &mut PortfolioPolicy::default()).unwrap();
    assert!(
        matches!(report.outcome, Outcome::Open { .. }),
        "{:?}",
        report.outcome
    );
}

/// Milestone L2, second half: for every abelian subgroup `H` and every 2-cocycle `μ` on
/// it, `A_H^μ` satisfies the four consistency conditions (sufficiency in Theorem V.7).
#[test]
fn milestone_l2_theorem_v7_is_proved_for_every_abelian_subgroup() {
    let theorem = library::twisted_boundary();
    theorem.validate().unwrap();
    // The kernel finds no counterexample, over every abelian subgroup and every class of
    // H²(H, U(1)) of the listed groups. ℤ₂×ℤ₂ has 5 subgroups, and itself two classes.
    assert!(falsify(&theorem).unwrap().counterexample.is_none());
    let klein = library::instance("ℤ₂×ℤ₂").unwrap();
    let cases = evaluate_claim(&theorem, &theorem.claims[0], &klein).unwrap();
    assert_eq!(cases.len(), 6);
    assert_eq!(
        cases
            .iter()
            .filter(|c| c.cocycles[0].1.values.iter().any(|v| *v != 0))
            .count(),
        1
    );
    // The cocycle matters: with the twist in one factor only, the product is not A.
    let mut mixed = theorem.clone();
    let weyl_lean::ir::Prop::Eq(lhs, _) = &theorem.claims[0].conclusion else {
        unreachable!()
    };
    let weyl_lean::ir::Term::Mul(twisted, _) = lhs else {
        unreachable!()
    };
    mixed.claims = vec![weyl_lean::ir::Claim {
        name: "mixed".to_string(),
        elements: Vec::new(),
        hypotheses: Vec::new(),
        conclusion: weyl_lean::ir::Prop::Eq(
            twisted
                .as_ref()
                .clone()
                .times(weyl_lean::ir::Term::boundary("H")),
            twisted.as_ref().clone(),
        ),
    }];
    let found = falsify(&mixed)
        .unwrap()
        .counterexample
        .expect("false for a nontrivial class");
    assert_eq!(found.group, "ℤ₂×ℤ₂");

    // The statement carries the hypotheses: H abelian, μ a cocycle on H.
    let translation = translate_claim(&theorem, &theorem.claims[0]).unwrap();
    let binders = &translation.statement.binders;
    assert!(
        binders.contains("(commH : ∀ a ∈ H, ∀ b ∈ H, a * b = b * a)"),
        "{binders}"
    );
    assert!(binders.contains("(μ : G → G → kˣ)"), "{binders}");
    assert!(
        translation
            .statement
            .prop
            .contains("Ribbon.twisted (k := k) H (fun g h => ((μ g h / μ h g : kˣ) : k))")
    );
    // A subgroup that is not declared abelian cannot carry the cocycle.
    let mut bad = theorem.clone();
    bad.params[1].kind = weyl_lean::ir::Kind::SubgroupOf("G".to_string());
    assert!(
        bad.validate()
            .unwrap_err()
            .contains("not declared as an abelian subgroup")
    );

    let Some(project) = lean() else { return };
    // Lean decides the same cases, with the nontrivial cocycle as a table of signs.
    let comparisons = compare_instances(&project, &theorem, Some(&["ℤ₂×ℤ₂"])).unwrap();
    assert_eq!(comparisons.len(), 4);
    for c in &comparisons {
        assert_eq!((c.holds, c.fails), (6, 0), "{}", c.claim);
        assert_eq!(c.disagreement, None, "{}", c.claim);
    }
    // And refutes what the kernel refutes.
    let comparisons = compare_instances(&project, &mixed, Some(&["ℤ₂×ℤ₂", "ℤ₃×ℤ₃"])).unwrap();
    assert_eq!((comparisons[0].holds, comparisons[0].fails), (5, 1));
    assert_eq!((comparisons[1].holds, comparisons[1].fails), (6, 2));
    for case in comparisons {
        assert_eq!(case.disagreement, None);
    }

    let status = check_theorem(
        &project,
        &theorem,
        ProofBudget::default(),
        Some(&["ℤ₂×ℤ₂"]),
        &mut recorded("twisted_boundary"),
    )
    .unwrap();
    assert!(status.is_proved(), "{status:?}");
}

/// The complete `falsify` lists of the shipped theorems, compared with Lean: D₄, Q₈ and
/// A₄ with all their subgroups.
#[test]
#[ignore = "nightly: several minutes of kernel evaluation"]
fn lean_agrees_with_the_kernel_on_every_listed_instance() {
    let Some(project) = lean() else { return };
    for theorem in [
        library::modular_relations(),
        library::ssb_boundary(),
        library::twisted_boundary(),
    ] {
        for c in compare_instances(&project, &theorem, None).unwrap() {
            eprintln!(
                "{} / {} on {}: {} cases",
                theorem.name,
                c.claim,
                c.group,
                c.holds + c.fails
            );
            assert_eq!(c.disagreement, None, "{} on {}", c.claim, c.group);
        }
    }
}

#[test]
fn general_cohomology_lemmas_have_only_standard_axioms() {
    let Some(project) = lean() else { return };
    let statements = library::cohomology_statements();
    for (statement, proof) in &statements {
        assert_eq!(library::recorded_for(statement).as_ref(), Some(proof));
    }
    for out in weyl_lean::prove::verify_recorded_batch(&project, &statements).unwrap() {
        assert!(out.as_ref().is_some_and(|o| o.success), "{out:?}");
    }
    let names: Vec<_> = library::COHOMOLOGY_LEMMAS
        .iter()
        .map(|n| n.to_string())
        .collect();
    let source = format!(
        "import WeylLib.Twisted\n{}",
        names
            .iter()
            .map(|n| format!("#print axioms {n}\n"))
            .collect::<String>()
    );
    let out = project.verified(&source, &names, &[]).unwrap();
    assert!(out.success, "{out:?}");
    for name in names {
        assert!(
            out.axioms_of(&name)
                .unwrap()
                .iter()
                .all(|a| STANDARD_AXIOMS.contains(&a.as_str()))
        );
    }
}

#[test]
fn batches_independent_files_and_preserves_failure_diagnostics() {
    let Some(project) = lean() else { return };
    let good = |value| {
        (
            format!(
                "import WeylLib.Modular\ntheorem same_name : {value} = {value} := rfl\n#print axioms same_name\n"
            ),
            vec!["same_name".to_string()],
        )
    };
    let outputs = weyl_lean::prove::verify_batch(&project, &[good(1), good(2)]).unwrap();
    assert_eq!(outputs.len(), 2);
    for out in outputs {
        assert!(out.success, "{out:?}");
        assert_eq!(out.axioms_of("same_name"), Some(Vec::new()));
    }
    let bad: (String, Vec<String>) = ("import WeylLib.Modular\ntheorem same_name : (1 : Nat) = 2 := rfl\n#print axioms same_name\n".into(), vec!["same_name".into()]);
    let direct = project.run(&bad.0).unwrap();
    let outputs = weyl_lean::prove::verify_batch(&project, &[good(3), bad]).unwrap();
    assert!(outputs[0].success);
    assert_eq!(outputs[1], direct);
}

#[test]
fn external_tactic_proves_the_parsed_claim_or_reports_its_error() {
    let Some(project) = lean() else { return };
    let check = |file| {
        let path = format!("{}/tests/{file}", env!("CARGO_MANIFEST_DIR"));
        let label = Term::label(GroupTerm::var("g"), GroupTerm::var("h"));
        let theorem = Theorem {
            name: "external".to_string(),
            params: vec![Param {
                name: "G".to_string(),
                kind: Kind::FiniteGroup,
            }],
            claims: vec![Claim {
                name: "external".to_string(),
                elements: vec!["g".to_string(), "h".to_string()],
                hypotheses: Vec::new(),
                conclusion: Prop::Eq(label.clone(), label),
            }],
            proof: ProofSource::LeanFile { path },
            falsify: Vec::new(),
        };
        let TheoremStatus::Checked(mut claims) = check_theorem(
            &project,
            &theorem,
            ProofBudget::default(),
            None,
            &mut |_| panic!("external proof called the proposer"),
        )
        .unwrap() else {
            panic!("claim did not reach Lean")
        };
        assert_eq!(claims.len(), 1);
        claims.pop().unwrap().1
    };
    let ClaimStatus::Proved(report) = check("external_reflexive.lean") else {
        panic!("external proof failed")
    };
    assert!(
        matches!(report.outcome, Outcome::Proved { ref axioms, .. } if axioms.is_empty()),
        "{report:?}"
    );
    assert_eq!(report.log.entries.last().unwrap().tool, "lean_check");
    let ClaimStatus::Unproved(report) = check("external_invalid.lean") else {
        panic!("invalid tactic was accepted")
    };
    assert!(
        matches!(report.outcome, Outcome::Rejected { ref reason } if reason.contains("missing_external_lemma") && reason.contains("external_invalid.lean")),
        "{report:?}"
    );
}

#[test]
fn milestone_l3_kernel_checks_centralizer_duality() {
    let Some(project) = lean() else { return };
    let names = [
        "WeylLib.CharacterTable.ofRepresentations",
        "WeylLib.CentralizerCharacters.col_orth",
        "WeylLib.CentralizerCharacters.φ_col_orth",
        "toric_duality",
    ]
    .map(str::to_owned);
    let mut source = String::from(
        "import WeylLib.Duality\nopen WeylLib\ntheorem toric_duality (a) :\n  Ribbon.S (toricCode.toDouble.M a) = ∑ b, toricCode.toDouble.Smat b a • toricCode.toDouble.M b :=\n  toricCode.toDouble.S_M_eq_sum a\n",
    );
    for name in &names {
        source.push_str(&format!("#print axioms {name}\n"));
    }
    let output = project.verified(&source, &names, &[]).unwrap();
    assert!(output.success, "{output:?}");
    for name in names {
        let axioms = output.axioms_of(&name).unwrap();
        assert!(
            axioms
                .iter()
                .all(|ax| STANDARD_AXIOMS.contains(&ax.as_str())),
            "{name}: {axioms:?}"
        );
    }
}
