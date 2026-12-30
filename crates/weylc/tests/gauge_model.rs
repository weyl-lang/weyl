//! Lattice models over a group parameter and exact statements from source.

use weyl_syntax::DiagCode;
use weylc::CompileSession;
use weylc::gauge_model::Basis;

const DOUBLE: &str = include_str!("../../../examples/quantum_double_boundary.weyl");
const RIBBON: &str = include_str!("../../../examples/ribbon_boundary.weyl");

/// The B.4 program on the smallest non-abelian instance only, to keep the test quick.
fn double() -> String {
    DOUBLE.to_string()
}

fn codes(source: &str) -> Vec<(DiagCode, String)> {
    let session = CompileSession::from_source("test.weyl", source);
    session
        .check()
        .diagnostics
        .into_iter()
        .map(|d| (d.code, d.message))
        .collect()
}

fn variant(from: &str, to: &str) -> String {
    let source = double();
    assert!(source.contains(from), "the example has `{from}`");
    source.replacen(from, to, 1)
}

#[test]
fn the_design_example_checks_as_written() {
    let session = CompileSession::from_source("quantum_double_boundary.weyl", DOUBLE);
    let checked = session.check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let gauge = checked.hir.gauge().expect("elaborated finite-group model");
    assert!(std::sync::Arc::ptr_eq(
        gauge,
        &checked.exact.gauge().unwrap().0
    ));
    assert!(gauge.active);
    assert_eq!(gauge.defs.len(), 9);
    assert_eq!(gauge.instances, ["S₃"]);
    // Nine claims: unitary, representation, four projectors, commuting terms, the
    // condensed algebra, the cylinder.
    assert_eq!(gauge.claims.len(), 9);
    for (_, report) in &gauge.claims {
        assert_eq!(report.verified.len(), 1, "{}", report.text);
        assert!(report.failure.is_none(), "{}", report.text);
    }
    // The four projector claims follow from rules for every group; the rest are only
    // computed on S₃ and say so.
    let by_rule: Vec<&str> = gauge
        .claims
        .iter()
        .filter(|(_, r)| matches!(r.basis, Basis::Rule { .. }))
        .map(|(_, r)| r.text.as_str())
        .collect();
    assert_eq!(
        by_rule,
        [
            "A_v : projector",
            "B_p : projector",
            "A_v^K : projector",
            "T_l^K : projector"
        ]
    );
    // The group average rule rests on the representation claim.
    let Basis::Rule { premises, .. } = &gauge.claims[2].1.basis else {
        unreachable!()
    };
    assert!(premises.contains(&1));
    // The operator theorem is read with the kinds of the declarations.
    assert_eq!(gauge.theorems.len(), 1);
    assert_eq!(gauge.theorems[0].falsify, ["ℤ₂", "S₃", "D₄"]);
    assert_eq!(gauge.falsify(&gauge.theorems[0]), Ok(None));
    assert!(checked.exact.theorems.is_empty());
    // The formatter leaves the program alone.
    assert_eq!(session.format(), DOUBLE);
}

#[test]
fn a_check_over_a_set_of_groups_covers_each_group() {
    let source = variant(
        "for G = S₃, K ∈ subgroups(S₃)",
        "for G ∈ {ℤ₂, S₃}, K ∈ subgroups(G)",
    );
    let checked = CompileSession::from_source("test.weyl", &source).check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let gauge = checked.hir.gauge().expect("finite-group model");
    assert_eq!(gauge.instances, ["ℤ₂", "S₃"]);
    for (_, report) in &gauge.claims {
        assert!(report.failure.is_none(), "{}", report.text);
        let groups: Vec<&str> = report
            .verified
            .iter()
            .map(|instance| instance.split(' ').next().unwrap_or_default())
            .collect();
        assert_eq!(groups, ["ℤ₂", "S₃"], "{}", report.text);
    }
}

#[test]
fn a_check_ranges_over_the_subgroups_of_its_own_group() {
    let checked = CompileSession::from_source(
        "test.weyl",
        variant(
            "for G = S₃, K ∈ subgroups(S₃)",
            "for G = S₃, K ∈ subgroups(G)",
        ),
    )
    .check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    for (written, wrong) in [
        ("for G = S₃, K ∈ subgroups(ℤ₂)", "ℤ₂"),
        ("for G ∈ {ℤ₂, S₃}, K ∈ subgroups(S₃)", "S₃"),
        ("for G = S₃, K ∈ subgroups(H)", "H"),
    ] {
        let checked = CompileSession::from_source(
            "test.weyl",
            variant("for G = S₃, K ∈ subgroups(S₃)", written),
        )
        .check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0370 && d.message.contains(wrong)),
            "{written}: {:?}",
            checked.diagnostics
        );
    }
}

#[test]
fn nonabelian_diagnostics() {
    // E0370: no orientation; an undeclared group in the edge space.
    let found = codes(&variant("oriented square lattice", "square lattice"));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0370 && m.contains("orientation")),
        "{found:?}"
    );
    let found = codes(&variant("basis of ℂ[G]", "basis of ℂ[M]"));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0370 && m.contains("`M`")),
        "{found:?}"
    );
    // E0372: an algebra that is not one of the enumerated ones.
    let found = codes(&variant("condenses 𝒜(K)", "condenses 𝒜(M)"));
    assert!(
        found.iter().any(|(c, _)| *c == DiagCode::E0372),
        "{found:?}"
    );
    // E0373: the edge terms allow all of G while the vertex terms gauge K only.
    let found = codes(&variant(
        "T_l^K ≔ Σ_{k ∈ K} T^k_l",
        "T_l^K ≔ Σ_{k ∈ G} T^k_l",
    ));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0373 && m.contains("do not describe one subgroup")),
        "{found:?}"
    );
    // E0373: both boundary terms use G, so the boundary realizes 𝒜(G), not 𝒜(K).
    let both = variant("T_l^K ≔ Σ_{k ∈ K} T^k_l", "T_l^K ≔ Σ_{k ∈ G} T^k_l").replacen(
        "A_v^K ≔ 1/|K| Σ_{k ∈ K} A_v^k",
        "A_v^K ≔ 1/|G| Σ_{k ∈ G} A_v^k",
        1,
    );
    let found = codes(&both);
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0373 && m.contains("realize the subgroup")),
        "{found:?}"
    );
}

#[test]
fn false_claims_are_caught_on_the_instance() {
    // A ket-bra that is not diagonal is not a projector, and the rule no longer applies.
    let source = variant("define T^h  ≔ |h⟩⟨h|", "define T^h  ≔ |h h⟩⟨h|");
    let session = CompileSession::from_source("test.weyl", source);
    let checked = session.check();
    let failed: Vec<&str> = checked
        .exact
        .gauge()
        .unwrap()
        .claims
        .iter()
        .filter(|(_, r)| r.failure.is_some())
        .map(|(_, r)| r.text.as_str())
        .collect();
    assert!(failed.contains(&"T_l^K : projector"), "{failed:?}");
    let (_, report) = checked
        .exact
        .gauge()
        .unwrap()
        .claims
        .iter()
        .find(|(_, r)| r.text == "T_l^K : projector")
        .unwrap();
    assert_eq!(report.basis, Basis::InstancesOnly);
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0303)
    );

    // A boundary term that does not commute with the rest.
    let found = codes(
        &variant("− Σ_{l ∈ ∂Λ} T_l^K", "− Σ_{l ∈ ∂Λ} T_l^K − Σ_{l ∈ ∂Λ} X_l").replacen(
            "define H ≔",
            "define X_l ≔ Σ_{g ∈ G} L₊^g_l                         for l ∈ edges(∂Λ)\n\ndefine H ≔",
            1,
        ),
    );
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0303 && m.contains("do not commute")),
        "{found:?}"
    );

    // Names that are not bound, cells of the wrong kind, a family used off its domain.
    let found = codes(&variant("Σ_{h ∈ G} |g h⟩⟨h|", "Σ_{h ∈ G} |x h⟩⟨h|"));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0101 && m.contains("`x` is not a group element")),
        "{found:?}"
    );
    let found = codes(&variant(
        "projector onto holonomy(∂p) = 1",
        "projector onto holonomy(∂p) = 1 · ∏_{l out of p} T^1_l",
    ));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0101 && m.contains("plaquette")),
        "{found:?}"
    );
    let found = codes(&variant("− Σ_{v ∈ ∂Λ} A_v^K", "− Σ_{v ∉ ∂Λ} A_v^K"));
    assert!(
        found
            .iter()
            .any(|(_, m)| m.contains("defined on the boundary only")),
        "{found:?}"
    );
}

#[test]
fn a_false_operator_theorem_is_refuted() {
    // Gauge transformations outside K move a boundary edge out of K.
    let source = variant("[A_v^K, T_l^K] = 0", "[A_v^g, T_l^K] = 0");
    let session = CompileSession::from_source("test.weyl", source);
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    let weylc::exact::OperatorStatus::Refuted(counterexample) = &report.operator_theorems[0].1
    else {
        panic!(
            "the statement is false: {:?}",
            report.operator_theorems[0].1
        )
    };
    assert!(
        counterexample.starts_with("ℤ₂, K = [0]"),
        "{counterexample}"
    );
    assert!(report.diagnostics.iter().any(|d| d.code == DiagCode::E0303));
    assert!(!report.ok());
}

#[test]
fn solve_statements_from_source() {
    let session = CompileSession::from_source("ribbon_boundary.weyl", RIBBON);
    let checked = session.check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    assert_eq!(checked.exact.solves.len(), 1);
    assert_eq!(checked.exact.solves[0].instances, ["ℤ₂", "S₃"]);
    assert_eq!(checked.exact.theorems.len(), 1);
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.diagnostics.is_empty(), "{:?}", report.diagnostics);
    let (_, outcomes) = &report.solved[0];
    // 2 boundaries of D(ℤ₂); 4 classes (6 solutions) for D(S₃),
    // each one of the constructed A_H.
    let summary: Vec<(usize, usize)> = outcomes
        .iter()
        .map(|o| (o.solutions.len(), o.orbits.len()))
        .collect();
    assert_eq!(summary, [(2, 2), (6, 4)]);
    for outcome in outcomes {
        assert!(outcome.complete && outcome.unresolved == 0);
        assert!(outcome.lean_exhaustive, "{}", outcome.instance);
        assert!(outcome.known.iter().all(Option::is_some));
    }
    let text = weylc::exact::render(&checked.exact, &report);
    assert!(
        text.contains("6 solution(s) in 4 orbit(s) modulo G; complete for the stated equations"),
        "{text}"
    );
}

#[test]
fn solve_ribbon_products_and_ground_projection() {
    let source = include_str!("../../../examples/ribbon_composition.weyl");
    let session = CompileSession::from_source("ribbon_composition.weyl", source);
    let checked = session.check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    let text = weylc::exact::render(&checked.exact, &report);
    assert!(text.contains("Ribbon(G, endpoint)") && text.contains("representative: q"));
    let group = weyl_group::FinGroup::symmetric(3);
    let fixed = &report.solved[0].1;
    let endpoint = &report.solved[1].1;
    let i = fixed
        .iter()
        .position(|o| o.subgroups[0].1.len() == 2)
        .unwrap();
    let a = &fixed[i].solutions[0];
    let b = &endpoint[i].solutions[0];
    assert_ne!(a, b);
    assert_eq!(a.ground(&group), b.ground(&group));
    let k = &fixed[i].subgroups[0].1;
    let mut all = weyl_topo::RibbonElement::zero(b.order());
    for g in 0..group.order {
        for t in 0..group.order {
            all.add_term(g, t, &weyl_num::Cyclotomic::one(b.order()));
            let source = group.multiply(group.inverse(t), group.multiply(g, t));
            assert_eq!(!b.coefficient(g, t).is_zero(), k.contains(&source));
        }
    }
    let projection = weyl_topo::RibbonElement::boundary(
        b.order(),
        k,
        &weyl_topo::Cocycle::trivial(k.len() as u32),
    )
    .unwrap();
    assert_eq!(
        *b,
        all.compose(&projection, &group, weyl_topo::RibbonProduct::Endpoint)
    );
}

#[test]
fn named_boundary_hamiltonian_selects_the_experiment() {
    let source = variant(
        "claim  A_v^g",
        "define trial ≔ − Σ_{v ∈ ∂Λ} A_v^K − Σ_{l ∈ ∂Λ} T_l^K\nclaim  A_v^g",
    )
    .replace(
        "Lagrangian algebra of 𝒞",
        "Lagrangian algebra of 𝒞 under trial",
    )
    .replace("n_a(K′)", "n_a(K′) under H");
    let found = codes(&source);
    assert!(found.is_empty(), "{found:?}");
    let wrong = source.replace(
        "define trial ≔ − Σ_{v ∈ ∂Λ} A_v^K",
        "define trial ≔ − Σ_{v ∈ ∂Λ} A_v",
    );
    assert!(
        codes(&wrong)
            .iter()
            .any(|(code, _)| *code == DiagCode::E0373)
    );
}

#[test]
fn solve_diagnostics() {
    let base = "given G : finite group\ngiven a : unknown coefficients of Ribbon(G)\n";
    // E0370: the group of the algebra is not declared.
    let found = codes(
        "given a : unknown coefficients of Ribbon(G)\n\nsolve for a such that a a = a for G = ℤ₂\n",
    );
    assert!(
        found.iter().any(|(c, _)| *c == DiagCode::E0370),
        "{found:?}"
    );
    // E0374: a quantity that is not exact in an equation; an unknown outside `solve`.
    let found = codes(&format!(
        "{base}given t : small parameter\n\nsolve for a such that t a = a for G = ℤ₂\n"
    ));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0374 && m.contains("`t` is not an exact quantity")),
        "{found:?}"
    );
    let found = codes(&format!(
        "{base}\nsolve for b such that b b = b for G = ℤ₂\n"
    ));
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0374 && m.contains("not declared as an unknown")),
        "{found:?}"
    );
    // E0375: `modulo` a name that does not act; and equations the action does not preserve.
    let found = codes(&format!(
        "{base}\nsolve for a such that a a = a modulo M for G = ℤ₂\n"
    ));
    assert!(
        found.iter().any(|(c, _)| *c == DiagCode::E0375),
        "{found:?}"
    );
    let found = codes(&format!(
        "{base}given K : subgroup of G\n\nsolve for a such that a A[K] = a modulo G for G = S₃\n"
    ));
    // Conjugation moves a subgroup that is not normal, and with it the equations.
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0375 && m.contains("does not preserve")),
        "{found:?}"
    );
    let found = codes(&format!(
        "{base}given K : subgroup of G\n\nsolve for a such that a A[K] = a modulo G for G = ℤ₄\n"
    ));
    assert!(
        found.is_empty(),
        "every subgroup of an abelian group is normal: {found:?}"
    );
    // W0376: a continuous family of solutions.
    let session = CompileSession::from_source(
        "test.weyl",
        format!("{base}\nsolve for a such that T[a] = a for G = ℤ₂\n"),
    );
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(
        report.diagnostics.iter().any(|d| d.code == DiagCode::W0376),
        "{:?}",
        report.diagnostics
    );
    assert!(report.ok());
    assert_eq!(report.verification(), "inconclusive");
    assert!(
        report
            .lean()
            .open
            .iter()
            .any(|s| s.contains("exhaustiveness"))
    );
    // The family is one irreducible component, a linear space with its parametrization.
    let outcome = &report.solved[0].1[0];
    assert!(
        outcome.complete && outcome.irreducible,
        "{:?}",
        outcome.notes
    );
    assert_eq!(outcome.families.len(), 1);
    let family = &outcome.families[0];
    assert!(
        family.dimension > 0 && family.description.contains("polynomial parametrization"),
        "{}",
        family.description
    );
    assert_eq!((family.orbit, family.stabilizer, family.kernel), (0, 1, 1));
    let text = weylc::exact::render(&checked.exact, &report);
    assert!(
        text.contains("irreducible family of dimension")
            && text.contains("Rust reports a complete decomposition"),
        "{text}"
    );
    // Under `modulo G` both elements of ℤ₂ map it to itself, trivially (conjugation in an
    // abelian group moves nothing).
    let session = CompileSession::from_source(
        "test.weyl",
        format!("{base}\nsolve for a such that T[a] = a modulo G for G = ℤ₂\n"),
    );
    let checked = session.check();
    let report = weylc::exact::execute(&checked.exact, false);
    let family = &report.solved[0].1[0].families[0];
    assert_eq!((family.stabilizer, family.kernel), (2, 2));
    assert!(family.fixed.is_empty());
    // A generated action: conjugation (trivial on ℤ₂) and the phase a ↦ i·a, which the
    // conjugation-only form cannot state. The group has 4 distinct elements, and only the
    // identity fixes the family pointwise.
    let session = CompileSession::from_source(
        "test.weyl",
        format!("{base}\nsolve for a such that T[a] = a modulo ⟨G, a ↦ ζ₄·a⟩ for G = ℤ₂\n"),
    );
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    let family = &report.solved[0].1[0].families[0];
    assert_eq!(
        (family.stabilizer, family.kernel, family.effective),
        (4, 1, 4)
    );
    // Spaces around `·` between scalars read the same as none: ζ₄ · ζ₄ is −1.
    let session = CompileSession::from_source(
        "test.weyl",
        format!("{base}\nsolve for a such that T[a] = a modulo ⟨G, a ↦ ζ₄ · ζ₄ · a⟩ for G = ℤ₂\n"),
    );
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    assert_eq!(report.solved[0].1[0].families[0].effective, 2);
    // Point solutions under a generated action: the idempotents of D(ℤ₂) map to
    // themselves under conjugation.
    let session = CompileSession::from_source(
        "test.weyl",
        format!("{base}\nsolve for a such that a a = a modulo ⟨G⟩ for G = ℤ₂\n"),
    );
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = weylc::exact::execute(&checked.exact, false);
    let outcome = &report.solved[0].1[0];
    assert_eq!(outcome.orbits.len(), outcome.solutions.len());
    // E0375 for generated actions: a phase that does not preserve `a a = a`, an image
    // that is not linear, a generator that names nothing, and roots of unity too large.
    for (clause, reason) in [
        ("⟨a ↦ ζ₄·a⟩", "does not preserve"),
        ("⟨a ↦ a a⟩", "not linear"),
        ("⟨G, M⟩", "neither"),
        // Orders past the field cap are refused before any arithmetic: a single huge
        // root, a product whose lcm overflows `u32`, and an lcm with the group exponent.
        ("⟨a ↦ ζ_4294967291·a⟩", "not supported"),
        ("⟨a ↦ ζ_65536·ζ_65537·a⟩", "not supported"),
        ("⟨a ↦ ζ_683·a⟩", "not supported"),
    ] {
        let found = codes(&format!(
            "{base}\nsolve for a such that a a = a modulo {clause} for G = ℤ₂\n"
        ));
        assert!(
            found
                .iter()
                .any(|(c, m)| *c == DiagCode::E0375 && m.contains(reason)),
            "{clause}: {found:?}"
        );
    }
    // A theorem with a parameter that is not a kind.
    let found = codes("theorem t:\n  for all G = S₃\n  claim A = A\n");
    assert!(
        found.iter().any(|(c, _)| *c == DiagCode::E0002),
        "{found:?}"
    );
}

/// The whole theorem pipeline on the operator theorem of the quantum double: no
/// counterexample, Lean agrees with the kernel on small lattices, and Lean's kernel
/// accepts a proof for every group, subgroup and lattice.
#[test]
fn the_operator_theorem_is_proved_for_every_group() {
    let project = weyl_lean::lean::LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let session = CompileSession::from_source("quantum_double_boundary.weyl", DOUBLE);
    let checked = session.check();
    let gauge = checked.exact.gauge().unwrap();
    // The statement quantifies over the group, the field, the lattice and the subgroup.
    let statement = gauge.lean_statement(&gauge.theorems[0]).unwrap();
    for binder in [
        "[Group G]",
        "(Λ : Gauge.Lattice V E P)",
        "(K : Subgroup G)",
        "(_hv : v ∈ Λ.bdyV)",
        "(_hl : l ∈ Λ.bdyE)",
    ] {
        assert!(statement.binders.contains(binder), "{}", statement.binders);
    }
    assert!(statement.prop.ends_with("= 0"));
    let report = weylc::exact::execute(&checked.exact, true);
    assert_eq!(
        report.checked_boundaries,
        ["S₃"],
        "{:?}",
        report.diagnostics
    );
    let weylc::exact::OperatorStatus::Checked { compared, proof } = &report.operator_theorems[0].1
    else {
        panic!("{:?}", report.operator_theorems[0].1)
    };
    assert_eq!(compared, &["ℤ₂ (8 cases)", "S₃ (6 cases)", "D₄ (10 cases)"]);
    let weyl_lean::prove::Outcome::Proved { axioms, .. } = &proof.outcome else {
        panic!("{:?}", proof.outcome)
    };
    assert!(
        axioms
            .iter()
            .all(|a| weyl_lean::lean::STANDARD_AXIOMS.contains(&a.as_str())),
        "{axioms:?}"
    );
    assert!(report.ok(), "{:?}", report.diagnostics);
    let gauge_check = report.checked_gauge.as_ref().unwrap();
    assert!(gauge_check.is_complete(), "{gauge_check:?}");
    assert_eq!(gauge_check.proved.len(), 9);
    assert_eq!(report.verification(), "pass", "{:?}", report.lean());

    // A wrong translation is caught: the two sides are compared on what the kernel found,
    // so a statement that is false on an instance must be refuted by Lean there too.
    let wrong = variant("[A_v^K, T_l^K] = 0", "[A_v^g, T_l^K] = 0");
    let session = CompileSession::from_source("test.weyl", wrong);
    let checked = session.check();
    let gauge = checked.exact.gauge().unwrap();
    let (source, names) = gauge
        .lean_instance_source(&gauge.theorems[0], &weyl_group::FinGroup::symmetric(3))
        .unwrap();
    assert!(source.contains("¬ ("), "some cases fail on S₃");
    let output = project.run(&source).unwrap();
    assert_eq!(output.first_error(), None);
    assert!(!names.is_empty());
    // Flipping one verdict makes Lean object.
    let flipped = source.replacen("¬ (", "(", 1);
    assert!(project.run(&flipped).unwrap().first_error().is_some());
}

/// One statement about the terms of the quantum-double Hamiltonian through the whole pipeline:
/// no counterexample, Lean agrees with the kernel on small lattices (and confirms they
/// satisfy the lattice hypothesis), and Lean's kernel accepts a proof for every group,
/// subgroup and well-formed lattice.
fn proved_for_every_group(statement: &str, assumes_lattice: bool) {
    let project = weyl_lean::lean::LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let session =
        CompileSession::from_source("test.weyl", variant("[A_v^K, T_l^K] = 0", statement));
    let checked = session.check();
    let gauge = checked.exact.gauge().unwrap();
    assert_eq!(
        gauge.theorems.len(),
        1,
        "{statement}: {:?}",
        checked.exact.diagnostics
    );
    let lean = gauge
        .lean_statement(&gauge.theorems[0])
        .unwrap_or_else(|e| panic!("{statement}: {e}"));
    assert_eq!(
        lean.binders.contains("(hΛ : Λ.WellFormed)"),
        assumes_lattice,
        "{statement}: {}",
        lean.binders
    );
    let report = weylc::exact::execute(&checked.exact, true);
    let weylc::exact::OperatorStatus::Checked { compared, proof } = &report.operator_theorems[0].1
    else {
        panic!("{statement}: {:?}", report.operator_theorems[0].1)
    };
    assert_eq!(compared.len(), 3, "{statement}: {compared:?}");
    let weyl_lean::prove::Outcome::Proved { axioms, .. } = &proof.outcome else {
        panic!("{statement}: {:?}", proof.outcome)
    };
    assert!(
        axioms
            .iter()
            .all(|a| weyl_lean::lean::STANDARD_AXIOMS.contains(&a.as_str())),
        "{statement}: {axioms:?}"
    );
}

macro_rules! hamiltonian_theorems {
    ($($name:ident: $statement:expr, $lattice:expr;)*) => {
        $(#[test] fn $name() { proved_for_every_group($statement, $lattice); })*
    };
}

hamiltonian_theorems! {
    vertex_and_plaquette_terms_commute: "[A_v, B_p] = 0", true;
    plaquette_terms_commute: "[B_p, B_q] = 0", true;
    vertex_terms_commute: "[A_v, A_w] = 0", true;
    plaquette_and_boundary_edge_terms_commute: "[B_p, T_l^K] = 0", true;
    boundary_vertex_and_plaquette_terms_commute: "[A_v^K, B_p] = 0", true;
    boundary_vertex_terms_commute: "[A_v^K, A_w^K] = 0", true;
    boundary_edge_terms_commute: "[T_l^K, T_m^K] = 0", false;
    gauge_transformations_multiply: "A_v^g · A_v^h = A_v^{g h}", true;
}

/// A false statement about the holonomy projector is refuted by the kernel, Lean
/// refutes it on the same instance, and a flipped verdict is rejected.
#[test]
fn a_false_statement_about_the_plaquette_term_is_refuted() {
    let session = CompileSession::from_source(
        "test.weyl",
        variant("[A_v^K, T_l^K] = 0", "[L₊^g_l, B_p] = 0"),
    );
    let checked = session.check();
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(
        matches!(
            report.operator_theorems[0].1,
            weylc::exact::OperatorStatus::Refuted { .. }
        ),
        "{:?}",
        report.operator_theorems[0].1
    );
    let project = weyl_lean::lean::LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let gauge = checked.exact.gauge().unwrap();
    let (source, _) = gauge
        .lean_instance_source(&gauge.theorems[0], &weyl_group::FinGroup::cyclic(2))
        .unwrap();
    assert!(source.contains("¬ (") && source.contains("Gauge.holProj"));
    assert_eq!(project.run(&source).unwrap().first_error(), None);
    let flipped = source.replacen("¬ (", "(", 1);
    assert!(project.run(&flipped).unwrap().first_error().is_some());
}

#[test]
fn inactive_gauge_diagnostics_preserve_hamiltonian() {
    let source = "given G : finite group\ngiven ∂Λ : boundary of Λ at y = 0\ngiven h : energy\n";
    let checked = CompileSession::from_source("test.weyl", source).check();
    assert!(checked.exact.gauge().is_none());
    // Ordinary Hamiltonian elaboration still typed the energy parameter.
    assert!(checked.hir.types.named_types.contains_key("h"));
    assert!(
        checked
            .hir
            .core
            .theories
            .contains_key(weyl_core::SURFACE_THEORY)
    );
    let Some(gauge_probe) = checked.hir.gauge() else {
        panic!("expected inactive gauge probe");
    };
    assert!(!gauge_probe.active);
    let message = "`Λ` is not a declared lattice";
    for diagnostics in [
        &checked.diagnostics,
        &checked.exact.diagnostics,
        &gauge_probe.diagnostics,
    ] {
        assert_eq!(
            diagnostics
                .iter()
                .filter(|d| d.code == DiagCode::E0101 && d.message == message)
                .count(),
            1,
            "{diagnostics:?}"
        );
    }
}
