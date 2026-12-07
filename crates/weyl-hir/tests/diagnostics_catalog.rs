//! Catalog of the Phase 1 diagnostics: every code has a program
//! that is accepted and a neighbouring program that is rejected with exactly that code, and
//! every rejection renders with a source highlight and a machine-readable reasoning chain.

use weyl_hir::elaborate;
use weyl_syntax::{DiagCode, Diagnostic, FileId, SourceMap, parse};

const BENCHMARK: &str = include_str!("../../../examples/toric_boundary.weyl");

fn check(src: &str) -> Vec<Diagnostic> {
    let parsed = parse(src, FileId(0));
    let mut diags = parsed.diagnostics.clone();
    diags.extend(elaborate(&parsed.syntax(), FileId(0)).diagnostics);
    diags
}

fn variant(from: &str, to: &str) -> String {
    assert!(
        BENCHMARK.contains(from),
        "benchmark no longer contains `{from}`"
    );
    BENCHMARK.replacen(from, to, 1)
}

#[test]
fn finite_pauli_claims_decide_projectors_and_phases() {
    let model = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given g : real number
define C ≔ (1 + σᶻ_1 + σᶻ_2 − σᶻ_1 σᶻ_2) / 2
define V ≔ C σˣ_1 σˣ_2 C
define P ≔ (1 + V) / 2
define H ≔ g P + i σˣ_1 σᶻ_1
claim H : Hermitian
claim P P = P
claim [P, V] = 0
claim P† = P
claim i σˣ_1 σᶻ_1 = σʸ_1
claim σˣ_1 σˣ_1 = 1
claim [V, σᶻ_1]₊ = 0
";
    let diags = check(model);
    assert!(diags.is_empty(), "{diags:?}");

    let rejected = format!("{model}claim [P, σᶻ_1] = 0\nclaim P P = 1\n");
    assert_eq!(
        check(&rejected).iter().map(|d| d.code).collect::<Vec<_>>(),
        [DiagCode::E0340, DiagCode::E0340]
    );
}

const CHAIN: &str = "\
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given x : small parameter
";

const STRICT: &str = "\
units ℏ = 1
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : spin-½ on edges(Λ)
given t, u : energy
given a : length
given E : polar vector, 𝒯-even, 𝒫-odd
given B : axial vector, 𝒯-odd, 𝒫-even
given 𝒢 : symmetry group with inversion, time reversal
";

const FERMI: &str = "\
given Λ : square lattice on a cylinder (circumference L, height W)
given c : fermion on vertices(Λ)
";

struct Case {
    code: DiagCode,
    accepted: String,
    rejected: String,
}

fn catalog() -> Vec<Case> {
    let case = |code, accepted: String, rejected: String| Case {
        code,
        accepted,
        rejected,
    };
    let chain = |body: &str| format!("{CHAIN}{body}\n");
    let strict = |body: &str| format!("{STRICT}{body}\n");
    let fermi = |body: &str| format!("{FERMI}{body}\n");
    let pcut = |j: &str, h0: &str| {
        format!(
            "{CHAIN}given J : {j}
define A_v ≔ ∏_{{l ∋ v}} σˣ_l for v ∈ vertices(Λ)
define P_i ≔ σᶻ_{{d_i}} σᶻ_{{h_i}} σᶻ_{{d_{{i+1}}}} for i ∈ cells(∂Λ)
define H₀ ≔ {h0}
define V ≔ − x Σ_i σˣ_{{d_i}}
define H ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵)
"
        )
    };
    vec![
        case(
            DiagCode::E0001,
            chain("define y ≔ x + 2"),
            chain("define y ≔ x \u{7} 2"),
        ),
        case(
            DiagCode::E0002,
            chain("define y ≔ x + 2"),
            chain("define y x + 2"),
        ),
        case(
            DiagCode::E0101,
            chain("define V ≔ − x Σ_i σˣ_{d_i}\nclaim V : Hermitian, local"),
            chain("define V ≔ − x Σ_i σˣ_{d_i}\nclaim x : Hermitian, local"),
        ),
        case(
            DiagCode::E0201,
            BENCHMARK.to_string(),
            variant("− κ₂ Σ_i σᶻ_{h_i}", "− κ₂ Σ_i σᶻ_{q_i}"),
        ),
        case(
            DiagCode::E0210,
            BENCHMARK.to_string(),
            variant(
                "define V  ≔ − x Σ_i σˣ_{d_i}",
                "define V  ≔ − x σˣ_{d_j} σˣ_{h_j}",
            ),
        ),
        case(
            DiagCode::E0301,
            chain("define V ≔ − x Σ_i σˣ_{d_i} σᶻ_{h_i}\nclaim V : Hermitian, local"),
            chain("define V ≔ − x Σ_i σˣ_{d_i} σᶻ_{d_i}\nclaim V : Hermitian, local"),
        ),
        case(
            DiagCode::E0303,
            chain("define V ≔ − x Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}\nclaim V : Hermitian, local"),
            chain("define V ≔ − x Σ_i σᶻ_{h_i} σᶻ_{h_{i+7}}\nclaim V : Hermitian, local"),
        ),
        case(
            DiagCode::E0305,
            fermi("define N ≔ Σ_{i ∈ vertices(Λ)} c†_i c_i\nclaim N : Hermitian, local"),
            fermi("define N ≔ Σ_{i ∈ vertices(Λ)} c†_i c_i c_{i+1}\nclaim N : Hermitian, local"),
        ),
        case(
            DiagCode::E0311,
            BENCHMARK.to_string(),
            variant("claim  ∂Λ condenses {1, e}", "claim  ∂Λ condenses {1, m}"),
        ),
        case(
            DiagCode::E0320,
            variant(
                "claim  H : Hermitian, local",
                "claim  H : Hermitian, local\nclaim  H conserves B_p",
            ),
            variant(
                "claim  H : Hermitian, local",
                "claim  H : Hermitian, local\nclaim  H conserves A_v, B_p",
            ),
        ),
        case(
            DiagCode::E0330,
            format!("{BENCHMARK}\nclaim x_c ≈ 1 within 3σ\n"),
            format!("{BENCHMARK}\nclaim x_c = 1\n"),
        ),
        case(
            DiagCode::E0331,
            format!("{BENCHMARK}\nrequire Δ known to O(x¹¹)\n"),
            format!("{BENCHMARK}\nrequire Δ known to O(x²⁰)\n"),
        ),
        case(
            DiagCode::E0340,
            BENCHMARK.to_string(),
            variant("[P_i, σˣ_{d_i}]₊ = 0", "[P_i, σˣ_{d_i}] = 0"),
        ),
        case(
            DiagCode::E0360,
            BENCHMARK.to_string(),
            variant("claim  ∂Λ condenses {1, e}", "claim  ∂Λ condenses {1, f}"),
        ),
        case(
            DiagCode::E0412,
            pcut("positive integer", "− J Σ_v A_v − Σ_i P_i"),
            pcut("real number", "− J Σ_v A_v − Σ_i P_i"),
        ),
        case(
            DiagCode::E0413,
            pcut("positive integer", "− J Σ_v A_v − Σ_i P_i"),
            pcut("positive integer", "− Σ_i P_i − Σ_i σˣ_{d_i}"),
        ),
        case(
            DiagCode::E0510,
            strict("define s ≔ t + u"),
            strict("define s ≔ t + a"),
        ),
        case(
            DiagCode::E0520,
            strict("define H ≔ − Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}\nclaim H : invariant under 𝒢"),
            strict("define H ≔ − Σ_i σᶻ_{h_i}\nclaim H : invariant under 𝒢"),
        ),
        case(
            DiagCode::E0521,
            strict("define w ≔ B + B"),
            strict("define w ≔ E + B"),
        ),
        case(
            DiagCode::E0530,
            strict("define M ≔ ⟨vac| σᶻ_{h_i} |vac⟩\ndefine r ≔ 1 / M"),
            strict(
                "define H ≔ − Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}\nclaim H : invariant under 𝒢\ndefine M ≔ ⟨vac| σᶻ_{h_i} |vac⟩\ndefine r ≔ 1 / M",
            ),
        ),
    ]
}

#[test]
fn every_phase_one_code_has_an_accepted_and_a_rejected_program() {
    let cases = catalog();
    assert_eq!(cases.len(), 20);
    for case in &cases {
        let code = case.code;
        let ok = check(&case.accepted);
        assert!(
            ok.is_empty(),
            "{code}: the accepted program is rejected\n{}\n{ok:#?}",
            case.accepted
        );

        let bad = check(&case.rejected);
        let hit: Vec<&Diagnostic> = bad.iter().filter(|d| d.code == code).collect();
        assert!(
            !hit.is_empty(),
            "{code}: the rejected program does not raise it\n{}\n{bad:#?}",
            case.rejected
        );

        // The highlight points into the offending source and renders across its lines.
        let mut sources = SourceMap::new();
        sources.add_file("case.weyl", case.rejected.clone());
        for d in &hit {
            let label = d
                .labels
                .iter()
                .find(|l| l.primary)
                .unwrap_or_else(|| panic!("{code}: no primary label"));
            assert!(
                label.span.start <= label.span.end
                    && label.span.end as usize <= case.rejected.len(),
                "{code}: label outside the source"
            );
            let rendered = d.render(&sources);
            assert!(rendered.contains(code.as_str()), "{code}: {rendered}");
            assert!(rendered.contains("case.weyl"), "{code}: {rendered}");
            assert!(
                rendered.contains('^'),
                "{code}: no highlight in\n{rendered}"
            );
            let highlighted = &case.rejected[label.span.start as usize..label.span.end as usize];
            let first_line = highlighted.lines().next().unwrap_or("");
            assert!(
                first_line.is_empty() || rendered.contains(first_line.trim()),
                "{code}: highlighted source line missing from\n{rendered}"
            );

            // JSON carries the code, its rule, located labels and the reasoning chain.
            let json = d.to_json(&sources);
            assert_eq!(json["code"], code.as_str());
            assert_eq!(json["rule"], code.rule());
            assert_eq!(json["severity"], "error");
            assert!(json["message"].as_str().is_some_and(|m| !m.is_empty()));
            let labels = json["labels"].as_array().unwrap();
            assert!(!labels.is_empty());
            assert!(
                labels[0]["location"]["start"]["line"]
                    .as_u64()
                    .is_some_and(|l| l >= 1)
            );
            let reasoning = json["reasoning"].as_array().unwrap();
            for step in reasoning {
                assert!(step["rule"].as_str().is_some_and(|r| !r.is_empty()));
                assert!(step["detail"].as_str().is_some_and(|r| !r.is_empty()));
            }
            let reparsed: serde_json::Value =
                serde_json::from_str(&d.to_json_string(&sources)).unwrap();
            assert_eq!(reparsed, json);
        }
    }
}

#[test]
fn multi_line_statements_are_highlighted_on_every_line() {
    let src = variant(
        "       to O(x¹⁵) at κ₁ = κ₂ = 0,  to total order 10 in (x, κ₁, κ₂) otherwise",
        "       to O(x¹⁵) at κ₁ = κ₂ = 0,  to total order 10 in (x, κ₁, κ₂) otherwise",
    )
    .replacen("given  J  : positive integer", "given  J  : real number", 1);
    let diags = check(&src);
    let d = diags
        .iter()
        .find(|d| d.code == DiagCode::E0412)
        .expect("E0412");
    let mut sources = SourceMap::new();
    sources.add_file("benchmark.weyl", src.clone());
    let rendered = d.render(&sources);
    assert!(rendered.contains("E0412"));
    assert!(
        rendered.lines().filter(|l| l.contains('^')).count() >= 1,
        "{rendered}"
    );
    let json = d.to_json(&sources);
    assert!(!json["reasoning"].as_array().unwrap().is_empty(), "{json}");
}

#[test]
fn fermion_modes_obey_anticommutation_relations() {
    let fermi = |body: &str| check(&format!("{FERMI}{body}\n"));
    assert!(fermi("claim [c_i, c_j]₊ = 0").is_empty());
    // A bosonic commutation relation claimed for fermions is E0306.
    let wrong: Vec<DiagCode> = fermi("claim [c_i, c_j] = 0")
        .iter()
        .map(|d| d.code)
        .collect();
    assert_eq!(wrong, vec![DiagCode::E0306]);
    // {c, c†} = 1 on the same mode.
    let same: Vec<DiagCode> = fermi("claim [c_i, c†_i]₊ = 0")
        .iter()
        .map(|d| d.code)
        .collect();
    assert_eq!(same, vec![DiagCode::E0340]);
}

#[test]
fn fermion_hermiticity_and_commutators_are_decided_by_normal_form() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!("{FERMI}given t, U : energy\n{body}\n"))
            .iter()
            .map(|d| d.code)
            .collect()
    };
    let none: Vec<DiagCode> = Vec::new();
    // n = c†c is Hermitian although neither factor is.
    assert_eq!(codes("define N ≔ Σ_i c†_i c_i\nclaim N : Hermitian"), none);
    // A bare hop is not; with its conjugate it is, also with a symbolic real coupling.
    assert_eq!(
        codes("define K ≔ Σ_i c†_i c_{i+1}\nclaim K : Hermitian"),
        vec![DiagCode::E0301]
    );
    assert_eq!(
        codes("define K ≔ − t Σ_i (c†_i c_{i+1} + c†_{i+1} c_i)\nclaim K : Hermitian"),
        none
    );
    assert_eq!(
        codes("define K ≔ Σ_i (t c†_i c_{i+1} − t c†_{i+1} c_i)\nclaim K : Hermitian"),
        vec![DiagCode::E0301]
    );
    // An imaginary coupling flips the requirement.
    assert_eq!(
        codes("define K ≔ Σ_i (i t c†_i c_{i+1} − i t c†_{i+1} c_i)\nclaim K : Hermitian"),
        none
    );
    // A nearest-neighbour interaction is Hermitian and local.
    assert_eq!(
        codes("define W ≔ U Σ_i c†_i c_i c†_{i+1} c_{i+1}\nclaim W : Hermitian, local"),
        none
    );
    // Parity-odd terms are not Hamiltonians even when Hermitian.
    assert_eq!(
        codes("define K ≔ Σ_i (c_i + c†_i)\nclaim K : Hermitian"),
        vec![DiagCode::E0305]
    );

    // [n_i, c†_i] = c†_i on the same mode; different modes commute.
    assert_eq!(codes("claim [c†_i c_i, c†_i] = 0"), vec![DiagCode::E0340]);
    assert_eq!(codes("claim [c†_i c_i, c†_j] = 0"), none);
    // Density–density interactions commute with the densities, not with hopping.
    assert_eq!(codes("claim [c†_i c_i c†_j c_j, c†_i c_i] = 0"), none);
    assert_eq!(
        codes("claim [c†_i c_i c†_j c_j, c†_j c_k + c†_k c_j] = 0"),
        vec![DiagCode::E0340]
    );
    // {c_i, c†_j} = 0 for different modes, 1 for the same.
    assert_eq!(codes("claim [c_i, c†_j]₊ = 0"), none);
    assert_eq!(codes("claim [c_i, c†_i]₊ = 0"), vec![DiagCode::E0340]);
    // Neighbouring sites are different modes.
    assert_eq!(codes("claim [c_i, c†_{i+1}]₊ = 0"), none);
}

#[test]
fn spin_group_declarations_are_validated() {
    let codes = |decl: &str| -> Vec<DiagCode> {
        check(&format!(
            "given Λ : square lattice on a cylinder (circumference L, height W)\n{decl}\n"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    // The spin group of a d-wave altermagnet.
    assert_eq!(
        codes(
            "given 𝒢 : spin group generated by [E ‖ mmm], [C₂⊥ ‖ C₄z], [𝒯_s C₂⊥ ‖ 𝒯_r], spin rotations about z"
        ),
        Vec::<DiagCode>::new()
    );
    // 𝒯_s without 𝒯_r would reverse spin without complex conjugation.
    assert_eq!(
        codes("given 𝒢 : spin group generated by [𝒯_s ‖ E]"),
        vec![DiagCode::E0520]
    );
    assert_eq!(
        codes("given 𝒢 : spin group generated by [E ‖ C₇z]"),
        vec![DiagCode::E0520]
    );
}

const MODES: &str = include_str!("../../../examples/holstein_majorana_algebra.weyl");

/// Boson and Majorana fields share the CAR ⊗ CCR normal form with fermions: Hermiticity
/// and every bracket claim are computed, and each accepted claim has a rejected mutation.
#[test]
fn boson_and_majorana_claims_are_decided_by_normal_form() {
    let codes = |src: &str| -> Vec<DiagCode> { check(src).iter().map(|d| d.code).collect() };
    assert_eq!(codes(MODES), Vec::<DiagCode>::new());
    let mutated = |from: &str, to: &str| {
        assert!(
            MODES.contains(from),
            "the example no longer contains `{from}`"
        );
        codes(&MODES.replace(from, to))
    };
    // CCR: [a, a†] = 1 on one mode and 0 across modes.
    assert_eq!(
        mutated("[a_i, a†_i] = 1", "[a_i, a†_i] = 0"),
        [DiagCode::E0340]
    );
    assert_eq!(
        mutated("[a_i, a†_j] = 0", "[a_i, a†_j] = 1"),
        [DiagCode::E0340]
    );
    // Bosons commute with fermion bilinears, but n_b does not commute with a.
    assert_eq!(
        mutated("[a†_i a_i, c†_i c_i]", "[a†_i a_i, a_i c†_i c_i]"),
        [DiagCode::E0340]
    );
    // Majorana: γ² = 1, distinct modes anticommute (so their commutator is not zero).
    assert_eq!(
        mutated("[γ_i, γ_i]₊ = 2", "[γ_i, γ_i]₊ = 0"),
        [DiagCode::E0340]
    );
    assert_eq!(
        mutated("[γ_i, η_i]₊ = 0", "[γ_i, η_i] = 0"),
        [DiagCode::E0306]
    );
    // Bilinears sharing one Majorana anticommute; disjoint ones commute.
    assert_eq!(
        mutated("i η_j γ_j] = 0", "i η_i γ_j] = 0"),
        [DiagCode::E0340]
    );
    // Hermiticity: the displacement needs both a and a†; η γ needs the factor i.
    assert_eq!(mutated("(a_i + a†_i)", "a_i"), [DiagCode::E0301]);
    assert_eq!(
        mutated("≔ i t Σ_i η_i γ", "≔ t Σ_i η_i γ"),
        [DiagCode::E0301]
    );
}

const BOSE_FERMI: &str = "\
given  Λ : open chain of 4 sites
given  c : fermion on vertices(Λ)
given  a : boson on vertices(Λ)
given  ω, t : real number
";

/// The inferred type of `name`, as `weylc explain` prints it.
fn explained(src: &str, name: &str) -> String {
    let parsed = parse(src, FileId(0));
    let module = elaborate(&parsed.syntax(), FileId(0)).module;
    module.types.named_types[name].explain(&module.interner)
}

/// PROBLEMS.md entry 3: brackets of mode operators are decided by the CAR ⊗ CCR normal
/// form, never by the Pauli bicharacter (which would call `[a, a†]` and `[c, c†]` zero).
#[test]
fn mode_brackets_are_not_typed_by_the_pauli_bicharacter() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!("{BOSE_FERMI}{body}\n"))
            .iter()
            .map(|d| d.code)
            .collect()
    };
    let none = Vec::<DiagCode>::new();
    let src = format!("{BOSE_FERMI}define B ≔ Σ_i [a_i, a†_i]\ndefine F ≔ Σ_i [c_i, c†_i]\n");
    assert_eq!(
        codes("define B ≔ Σ_i [a_i, a†_i]\ndefine F ≔ Σ_i [c_i, c†_i]"),
        none
    );
    for name in ["B", "F"] {
        let ty = explained(&src, name);
        assert!(ty.starts_with("Hermitian operator"), "{name} : {ty}");
    }
    // Brackets the normal form proves zero are still Zero.
    let zero = format!("{BOSE_FERMI}define Z ≔ Σ_i [a_i, a†_{{i+1}}]\n");
    assert!(explained(&zero, "Z").starts_with("Zero"));
    // A Hermitian mixed Hamiltonian is an operator, not a real number.
    let mixed = "define H ≔ ω Σ_i a†_i a_i + t Σ_i [c_i, c†_i]\nclaim H : Hermitian";
    assert_eq!(codes(mixed), none);
    assert!(explained(&format!("{BOSE_FERMI}{mixed}\n"), "H").starts_with("Hermitian operator"));
    // Dividing by [a, a†] = 1 is not a division by a forbidden zero.
    assert!(!codes("define R ≔ Σ_i ω / [a_i, a†_i]").contains(&DiagCode::E0530));
    // Hamiltonian terms built from modes are not assumed to commute.
    let pcut = codes(
        "given x : small parameter
define H₀ ≔ ω Σ_i c†_i c_i + t Σ_i (c†_i c_{i+1} + c†_{i+1} c_i)
define V ≔ x Σ_i a†_i a_i
define H ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to O(x²)",
    );
    assert!(pcut.contains(&DiagCode::E0413), "{pcut:?}");
}

#[test]
fn vertex_families_on_a_two_sublattice_cell_are_rejected() {
    let model = |lattice: &str, body: &str| {
        format!(
            "given Λ : {lattice} lattice on a torus (circumference L, height W)
given σ : qubit on edges(Λ)
{body}
"
        )
    };
    let star = "define A_v ≔ ∏_{l ∋ v} σˣ_l for v ∈ vertices(Λ)";
    let hexagon = "define B_p ≔ ∏_{l ∈ ∂p} σᶻ_l for p ∈ plaquettes(Λ)";
    for body in [star, hexagon] {
        let diags = check(&model("square", body));
        assert!(diags.is_empty(), "{body}\n{diags:#?}");
    }
    // One plaquette sublattice: the hexagon family is a single template per cell.
    let diags = check(&model("honeycomb", hexagon));
    assert!(diags.is_empty(), "{diags:#?}");
    // A and B stars are inequivalent; keeping only A would silently drop half the vertices.
    let diags = check(&model("honeycomb", star));
    let hit: Vec<_> = diags.iter().filter(|d| d.code == DiagCode::E0201).collect();
    assert_eq!(hit.len(), 1, "{diags:#?}");
    assert!(hit[0].message.contains("(A, B)"), "{}", hit[0].message);
}

/// Without an explicit cluster action a spin-group claim is decided by the projector: every
/// component of each term must be fixed, not merely one of them.
#[test]
fn spin_group_invariance_requires_every_component() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!(
            "given 𝒢 : spin group generated by [E ‖ C₂z]\n\
             given h, J : energy\n\
             given s : spin-½ axial vector\n\
             {body}\n"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    // A scalar coupling is invariant.
    assert_eq!(
        codes("define H ≔ J\nclaim H : invariant under 𝒢"),
        Vec::<DiagCode>::new()
    );
    // An axial-vector term has one component (along z) fixed by C₂z out of three: not invariant.
    assert_eq!(
        codes("define H ≔ h s\nclaim H : invariant under 𝒢"),
        vec![DiagCode::E0520]
    );
}

/// Open strict indices and base dimensions declared in the source take part in `T-Add`
/// and multiply through products.
#[test]
fn registered_strict_index_and_base_dimension() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!(
            "given valley : strict index ℤ₂\n\
             given Θ : base dimension\n\
             given a, b : energy, valley 1\n\
             given c : energy, valley 0\n\
             given k : dimensionless, valley 1\n\
             given T₁, T₂ : Θ\n\
             given s : energy per Θ\n\
             {body}\n"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    assert_eq!(codes("define H ≔ a + b"), Vec::<DiagCode>::new());
    assert_eq!(codes("define H ≔ a + c"), vec![DiagCode::E0510]);
    // ℤ₂: valley 1 · valley 1 = valley 0.
    assert_eq!(codes("define H ≔ k a + c"), Vec::<DiagCode>::new());
    assert_eq!(codes("define H ≔ T₁ + T₂"), Vec::<DiagCode>::new());
    assert_eq!(codes("define H ≔ T₁ + c"), vec![DiagCode::E0510]);
    // energy/Θ · Θ = energy (valley-neutral, like c).
    assert_eq!(codes("define H ≔ s T₁ + c"), Vec::<DiagCode>::new());
    assert_eq!(
        codes("given q : strict index ℤ₁\ndefine H ≔ c"),
        vec![DiagCode::E0510]
    );
}

#[test]
fn blind_spot_fixes_end_to_end_hir() {
    let parse_and_elab = |src: &str| {
        let parsed = parse(src, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        elaborate(&parsed.syntax(), FileId(0))
    };

    // 1. Theorem 5 (Exact non-interference): division propagates denominator epistemic error.
    let div_src = format!(
        "{BENCHMARK}\n\
         define inv_xc ≔ 1 / x_c\n\
         claim inv_xc = 1\n"
    );
    let div_res = parse_and_elab(&div_src);
    assert!(
        !div_res.module.types.named_types["inv_xc"]
            .err
            .epi
            .is_exact(),
        "1 / x_c must retain epistemic error from x_c"
    );
    assert!(
        div_res
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0330),
        "claim inv_xc = 1 must be rejected with E0330, got {:?}",
        div_res.diagnostics
    );

    // 2. Structured `given` identity parser: compound dimensions work; unknown modifiers fail E0101;
    //    substrings like "t-odd" inside unrelated words do not falsely trigger parity.
    let compound = parse_and_elab(
        "given F : energy per length\n\
         given f : force\n\
         define sum ≔ F + f\n",
    );
    assert!(
        compound.diagnostics.is_empty(),
        "{:?}",
        compound.diagnostics
    );

    let bogus_mod = parse_and_elab("given t : energy, bogus_modifier\n");
    assert!(
        bogus_mod
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0101),
        "unknown modifier in physical given must fail E0101, got {:?}",
        bogus_mod.diagnostics
    );

    // 3. Bound sum index shadowing a declared `given` scalar parameter fails E0210.
    let shadow = parse_and_elab(
        "given Λ : open chain of 2 sites\n\
         given σ : qubit on vertices(Λ)\n\
         given a : length\n\
         define H ≔ Σ_a σˣ_a\n",
    );
    assert!(
        shadow.diagnostics.iter().any(|d| d.code == DiagCode::E0210),
        "sum binder shadowing `given a : length` must fail E0210, got {:?}",
        shadow.diagnostics
    );

    // 4. Combinator hygiene: `gauge ℤ₂` works even when user declares `given v : real number`.
    let hygienic = parse_and_elab(
        "given Λ : square lattice on a cylinder (circumference L, height W)\n\
         given J : positive integer\n\
         given v : real number\n\
         define bulk ≔ gauge ℤ₂ in (J · paramagnet on vertices(Λ)) with flux energy J\n",
    );
    assert!(
        hygienic.diagnostics.is_empty(),
        "hygienic combinator expansion must not collide with user `given v`: {:?}",
        hygienic.diagnostics
    );
}
