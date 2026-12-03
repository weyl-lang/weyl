//! Symmetry claims from source: irreps of Brillouin-zone functions, nodal loci, and
//! spin-group selection rules for expectation values and response tensors.
//! Every accepted claim has a mutation that must be rejected.

use weyl_syntax::DiagCode;
use weylc::CompileSession;

const ALTERMAGNET: &str = include_str!("../../../examples/altermagnet_selection.weyl");

fn check(src: &str) -> Vec<(DiagCode, String)> {
    CompileSession::from_source("test.weyl", src)
        .check()
        .diagnostics
        .iter()
        .map(|d| (d.code, d.message.clone()))
        .collect()
}

fn rejected(from: &str, to: &str, code: DiagCode, needle: &str) {
    assert!(
        ALTERMAGNET.contains(from),
        "the example no longer contains `{from}`"
    );
    let found = check(&ALTERMAGNET.replace(from, to));
    assert!(
        found.iter().any(|(c, m)| *c == code && m.contains(needle)),
        "`{from}` → `{to}`: expected {code:?} mentioning `{needle}`, got {found:?}"
    );
}

// The spin-preserving vertical mirror of a d_xy magnet is the diagonal one.
// The spin-conductivity anisotropy rotates with the order parameter.
fn dxy_model() -> String {
    ALTERMAGNET
        .replace("[E ‖ mmm]", "[E ‖ mxy], [E ‖ mz]")
        .replace("σˢ_xx − σˢ_yy : allowed", "σˢ_xy + σˢ_yx : allowed")
}

#[test]
fn the_altermagnet_example_is_accepted() {
    assert_eq!(check(ALTERMAGNET), Vec::new());
    let session = CompileSession::from_source("examples/altermagnet_selection.weyl", ALTERMAGNET);
    assert_eq!(session.format(), ALTERMAGNET);
}

#[test]
fn irreps_are_computed_not_trusted() {
    rejected(
        "Δ : B₁g of",
        "Δ : A₁g of",
        DiagCode::E0520,
        "transforms as B1g",
    );
    rejected(
        "claim  Δ : B₁g",
        "claim  ε : B₁g",
        DiagCode::E0520,
        "transforms as A1g",
    );
    rejected(
        "Δ : B₁g of",
        "Δ : B₃g of",
        DiagCode::E0520,
        "not an irreducible representation",
    );
    // d_xy instead of d_{x²−y²}: the same claim now fails, and the nodes move to the axes.
    let dxy = dxy_model().replace(
        "2 t_J (cos(k_x a) − cos(k_y a))",
        "2 t_J sin(k_x a) sin(k_y a)",
    );
    let found = check(&dxy);
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0520 && m.contains("B2g")),
        "{found:?}"
    );
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0530 && m.contains("does not vanish")),
        "{found:?}"
    );
    assert_eq!(
        check(
            &dxy.replace("B₁g", "B₂g")
                .replace("Ag at X", "B1g at X")
                .replace("k_x = ± k_y", "k_x = 0")
        ),
        Vec::new()
    );
}

#[test]
fn little_groups_label_the_function_near_a_momentum() {
    // At M = (½, ½, 0) the little group is all of 4/mmm and Δ(k₀ + q) = −Δ(q): still
    // B₁g, so Δ(M) = 0. At X = (½, 0, 0) it is mmm, where cos q_x − cos q_y is invariant.
    rejected(
        "Δ : B₁g at M",
        "Δ : A₁g at M",
        DiagCode::E0520,
        "`Δ near M` transforms as B1g",
    );
    rejected(
        "Δ : Ag at X",
        "Δ : B₁g at X",
        DiagCode::E0520,
        "`Δ near X` transforms as Ag of mmm",
    );
    rejected(
        "Δ : Ag at X",
        "Δ : Eg at X",
        DiagCode::E0520,
        "not an irreducible representation of the little group mmm at X",
    );
    rejected(
        "Δ : Ag at X",
        "Δ : Ag at (¼, 0, 0)",
        DiagCode::E0520,
        "not a time-reversal-invariant momentum",
    );
    // d_xy near X: sin(k_x a) picks up a sign, sin q_x sin q_y is B₁g of mmm.
    let dxy = dxy_model()
        .replace(
            "2 t_J (cos(k_x a) − cos(k_y a))",
            "2 t_J sin(k_x a) sin(k_y a)",
        )
        .replace("B₁g", "B₂g")
        .replace("k_x = ± k_y", "k_x = 0");
    let found = check(&dxy);
    assert!(
        found
            .iter()
            .any(|(c, m)| *c == DiagCode::E0520 && m.contains("`Δ near X` transforms as B1g")),
        "{found:?}"
    );
    assert_eq!(check(&dxy.replace("Ag at X", "B1g at X")), Vec::new());
}

#[test]
fn nodal_loci_are_checked_by_restriction() {
    rejected(
        "on  k_x = ± k_y",
        "on  k_x = 0",
        DiagCode::E0530,
        "does not vanish",
    );
    rejected(
        "claim  Δ(k) = 0",
        "claim  ε(k) = 0",
        DiagCode::E0530,
        "does not vanish",
    );
}

#[test]
fn selection_rules_follow_from_the_spin_group() {
    rejected(
        "claim  Mᶻ = 0",
        "claim  Mᶻ : allowed",
        DiagCode::E0530,
        "forces it to vanish",
    );
    rejected(
        "σˢ_xx − σˢ_yy : allowed",
        "σˢ_xx − σˢ_yy = 0",
        DiagCode::E0530,
        "not forced to vanish",
    );
    rejected(
        "σˢ_xx − σˢ_yy : allowed",
        "σˢ_xx + σˢ_yy : allowed",
        DiagCode::E0530,
        "forces it to vanish",
    );
    rejected(
        "claim  σ_xy = 0",
        "claim  σ_xx = 0",
        DiagCode::E0530,
        "not forced to vanish",
    );
    // A ferromagnet ([E ‖ C₄z] instead of [C₂⊥ ‖ C₄z]) has a moment and no d-wave
    // spin conductivity: both claims flip.
    let ferro = check(&ALTERMAGNET.replace("[C₂⊥ ‖ C₄z]", "[E ‖ C₄z]"));
    assert!(
        ferro
            .iter()
            .any(|(_, m)| m.contains("`Mᶻ` is not forced to vanish")),
        "{ferro:?}"
    );
    assert!(
        ferro
            .iter()
            .any(|(_, m)| m.contains("`σˢ_xx − σˢ_yy` is claimed allowed")),
        "{ferro:?}"
    );
    // A quantity must live in a state with a declared symmetry.
    rejected(
        "equilibrium state of H invariant under 𝒢",
        "equilibrium state of H invariant under ω",
        DiagCode::E0530,
        "not forced to vanish",
    );
    rejected(
        "claim  σ_xy = 0",
        "claim  σ_x = 0",
        DiagCode::E0530,
        "index",
    );
}
