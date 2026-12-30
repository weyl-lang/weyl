use weyl_syntax::DiagCode;
use weylc::CompileSession;
const MODEL: &str = include_str!("../../../examples/double_semion_czx.weyl");
const INVALID: &str = include_str!("../../../examples/double_semion_invalid_boundary.weyl");
#[test]
fn double_semion_spt_and_czx_boundary_execute() {
    let session = CompileSession::from_source("double_semion.weyl", MODEL);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    assert!(!report.checked_modular.is_empty());
    let text = weylc::exact::render(&checked.exact, &report);
    for expected in [
        "4 anyons",
        "GSD = tr(∏_v Q_v ∏_p B_p) = 4",
        "GSD = 1",
        "[U_g, H] = 0",
        "SPT edge symmetry",
    ] {
        assert!(text.contains(expected), "{text}");
    }

    let mut broken = checked.exact.clone();
    let Some(cohomology) = broken.cohomology.as_mut() else {
        panic!("expected cohomology model");
    };
    let model = std::sync::Arc::make_mut(cohomology.spts.values_mut().next().unwrap());
    model.projectors[0] = weyl_topo::MatrixUnitOp::zero(model.omega.den, model.group.order);
    let rejected = weylc::exact::execute(&broken, false);
    assert!(
        rejected
            .diagnostics
            .iter()
            .any(|d| d.message.contains("SPT contractions"))
    );
    assert!(
        !weylc::exact::render(&broken, &rejected)
            .contains("Lean checked commuting Hermitian projectors")
    );
}
#[test]
fn false_equivalence_and_obstructed_boundary_have_specific_diagnostics() {
    for (src, code, reason) in [
        (INVALID.to_owned(), DiagCode::E0372, "non-trivial"),
        (
            MODEL.replace("claim ω ~ ω", "claim ω ~ 0"),
            DiagCode::E0350,
            "not cohomologous",
        ),
    ] {
        let session = CompileSession::from_source("rejected.weyl", src);
        let checked = session.check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.code == code && d.message.contains(reason)),
            "{}",
            session.render_diagnostics(&checked.diagnostics)
        );
    }
}
#[test]
fn fourth_cohomology_and_zero_classes() {
    let source = "model Fourth cohomology\n\ndefine ω ≔ generator 1 of H⁴(ℤ₂ × ℤ₂, U(1))\ndefine z ≔ 0 of H⁴(ℤ₂, U(1))\nclaim ω ~ ω\nclaim z ~ 0\n";
    let session = CompileSession::from_source("h4.weyl", source);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    let bad = CompileSession::from_source("bad.weyl", source.replace("claim ω ~ ω", "claim ω ~ 0"))
        .check();
    assert!(bad.diagnostics.iter().any(|d| d.code == DiagCode::E0350));
}
#[test]
fn invalid_claims_are_not_silently_accepted() {
    for claim in [
        "claim ∂Λ condenses (K, 0)",
        "claim [U_g, unknown] = 0",
        "claim g ↦ U_g : representation of ℤ₃",
        "claim dim ground space of H_dw = 5",
        "claim arbitrary nonsense",
        "define U_edge ≔ EdgeSymmetry(ω, 4)",
    ] {
        let session =
            CompileSession::from_source("invalid_claim.weyl", format!("{MODEL}\n{claim}\n"));
        assert!(session.check().has_errors(), "accepted {claim}");
    }
}
#[test]
fn edge_symmetry_and_classifier_limits_are_reported() {
    let z3 = "model Z3 edge\n\nω ≔ generator 1 of H³(ℤ₃, U(1))\ndefine U ≔ EdgeSymmetry(ω, 3)\nclaim U² = I\n";
    let checked = CompileSession::from_source("z3.weyl", z3).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.message.contains("does not square to identity"))
    );
    // ℤ₄ × ℤ₄ has explicit Künneth generators, but its Smith classifier exceeds the budget:
    // the declaration succeeds and an equivalence claim reports why it cannot be decided.
    let large = "model Large abelian\n\nω ≔ generator 1 of H³(ℤ₄ × ℤ₄, U(1))\nclaim ω ~ ω\n";
    let checked = CompileSession::from_source("large.weyl", large).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .all(|d| d.code == DiagCode::E0350 && d.message.contains("budget")),
        "{:?}",
        checked.diagnostics
    );
    assert!(checked.has_errors());
}

#[test]
fn gauged_bulk_keeps_the_response_twist_and_edge_obstruction() {
    let source = "model gauged SPT\ndefine ω ≔ generator 1 of H³(ℤ₂, U(1))\ndefine M ≔ SPT(ℤ₂,ω)\ndefine Gauged ≔ gauge ℤ₂ in M\ndefine Pair ≔ stack(Gauged, D(S₃))\n";
    let checked = CompileSession::from_source("twisted.weyl", source).check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let t = &checked.hir.modular_orders["Gauged"];
    assert_eq!(t.rank(), 4);
    assert!((0..t.rank()).any(|a| t.twist(a).den == 4));
    assert_eq!(checked.hir.modular_orders["Pair"].rank(), 32);
    let source = format!("{source}define U ≔ EdgeSymmetry(ω,4)\ndefine bad ≔ gauge ℤ₂ in U\n");
    let rejected = CompileSession::from_source("edge.weyl", source).check();
    assert!(
        rejected
            .diagnostics
            .iter()
            .any(|d| d.message.contains("anomaly"))
    );
}

#[test]
fn subgroup_cocycle_enters_the_microscopic_boundary_action() {
    let src = "model projective boundary\ngiven G : finite group = ℤ₂ × ℤ₂\ngiven Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0\ndefine μ ≔ generator 1 of H²(G,U(1))\ndefine P ≔ paramagnet on vertices(Λ)\ndefine B ≔ gauge G in P\ndefine Bulk ≔ B\ndefine A ≔ 𝒜(G,μ)\ndefine R ≔ boundary terms of Bulk at ∂Λ condensing A\nclaim ∂Λ condenses (G, μ)\n";
    let checked = CompileSession::from_source("boundary.weyl", src).check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    assert_eq!(
        checked.hir.model_title.as_deref(),
        Some("projective boundary")
    );
    assert!(checked.hir.morphisms.contains_key("B"));
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    assert!(report.checked_modular.iter().any(|name| name == "Bulk"));
    let mismatched = CompileSession::from_source(
        "boundary.weyl",
        src.replace("condenses (G, μ)", "condenses (G, 0)"),
    )
    .check();
    assert!(
        mismatched
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0372 && d.message.contains("phases"))
    );
    let Some(data) = checked.hir.cohomology() else {
        panic!("expected cohomology")
    };
    let boundary = &data.boundary_terms["R"];
    let lattice = weyl_topo::GaugeLattice::cylinder(3, 1);
    let g = weyl_group::FinGroup::named("ℤ₂ × ℤ₂").unwrap();
    let a = boundary.vertex_projector(&lattice, 0).unwrap();
    let b = boundary.vertex_projector(&lattice, 1).unwrap();
    assert!(a.is_projector(&g) && a.commutes_with(&g, &b));
    let all: Vec<_> = (0..g.order).collect();
    assert_ne!(
        a,
        lattice.vertex_term(&g, a.order(), 0, &[all.clone(), all])
    );
}

#[test]
fn levin_gu_surface_form_builds_the_double_semion_fixed_point() {
    let src = "model Levin Gu\ngiven Λ : oriented square lattice on a half-plane\ndefine DS ≔ gauge ℤ₂ in (Levin–Gu SPT on vertices(Λ))\n";
    let checked = CompileSession::from_source("levin-gu.weyl", src).check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let t = &checked.hir.modular_orders["DS"];
    assert_eq!(t.rank(), 4);
    assert_eq!((0..4).filter(|&a| t.twist(a).den == 4).count(), 2);
}

#[test]
fn quotient_tensorator_changes_the_local_module_associator() {
    // On ℤ₄, J(a,b)=(-1)^((a mod 2) floor(b/2)) descends to the
    // nontrivial associator on ℤ₄/{0,2}. With J=1 the quotient is untwisted.
    let src = "model quotient condensation\ndefine C ≔ D(ℤ₄)\ndefine F ≔ {0,2}\ndefine J ≔ Cochain(ℤ₄,2,(0,0,0,0,0,0,1,1,0,0,0,0,0,0,1,1))\ndefine A ≔ 𝒜(ℤ₄,F,J)\ndefine DS ≔ condense A in C\ndefine TC ≔ condense 𝒜(ℤ₄,F,0) in C\n";
    let checked = CompileSession::from_source("quotient.weyl", src).check();
    assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
    let ds = &checked.hir.modular_orders["DS"];
    let tc = &checked.hir.modular_orders["TC"];
    assert_eq!((ds.rank(), tc.rank()), (4, 4));
    assert!((0..4).any(|a| ds.twist(a).den == 4));
    assert!((0..4).all(|a| tc.twist(a).den <= 2));
}
