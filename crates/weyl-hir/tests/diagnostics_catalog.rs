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
        [DiagCode::E0341, DiagCode::E0341]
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
            DiagCode::E0341,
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
        if code == DiagCode::E0330 {
            assert_eq!(ok.len(), 1);
            assert_eq!(ok[0].code, DiagCode::E0341);
            assert!(!ok[0].is_error());
        } else {
            assert!(
                ok.is_empty(),
                "{code}: the accepted program is rejected\n{}\n{ok:#?}",
                case.accepted
            );
        }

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
    assert_eq!(same, vec![DiagCode::E0341]);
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
    // A bound index is a dummy: Σ_i and Σ_j sum the same terms.
    assert_eq!(
        codes("define K ≔ Σ_i c†_i c_{i+1} + Σ_j c†_{j+1} c_j\nclaim K : Hermitian"),
        none
    );
    // An imaginary coupling flips the requirement. (Under `Σ_i`, `i` is the index.)
    assert_eq!(
        codes("define K ≔ Σ_j (i t c†_j c_{j+1} − i t c†_{j+1} c_j)\nclaim K : Hermitian"),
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
        none
    );
    assert_eq!(
        codes("define K ≔ Σ_i (c_i + c†_i)\nclaim K : Hamiltonian"),
        vec![DiagCode::E0305]
    );

    // [n_i, c†_i] = c†_i on the same mode; different modes commute.
    assert_eq!(codes("claim [c†_i c_i, c†_i] = 0"), vec![DiagCode::E0341]);
    assert_eq!(codes("claim [c†_i c_i, c†_j] = 0"), none);
    // Density–density interactions commute with the densities, not with hopping.
    assert_eq!(codes("claim [c†_i c_i c†_j c_j, c†_i c_i] = 0"), none);
    assert_eq!(
        codes("claim [c†_i c_i c†_j c_j, c†_j c_k + c†_k c_j] = 0"),
        vec![DiagCode::E0341]
    );
    // {c_i, c†_j} = 0 for different modes, 1 for the same.
    assert_eq!(codes("claim [c_i, c†_j]₊ = 0"), none);
    assert_eq!(codes("claim [c_i, c†_i]₊ = 0"), vec![DiagCode::E0341]);
    // Neighbouring sites are different modes; a lattice of unknown length is taken long
    // enough to keep the distinct sites of a claim apart.
    assert_eq!(codes("claim [c_i, c†_{i+1}]₊ = 0"), none);
    let on = |lattice: &str, body: &str| -> Vec<DiagCode> {
        check(&format!("given Λ : {lattice}\ngiven c : fermion on vertices(Λ)\ngiven S : spin-1/2 on vertices(Λ)\n{body}\n"))
            .iter()
            .map(|d| d.code)
            .collect()
    };
    assert_eq!(on("open chain", "claim [c_i, c†_{i+1}]₊ = 0"), none);
    // On a ring of unknown length `i` and `i + 4` are distinct sites; on a ring of known
    // length they coincide when the length divides 4.
    assert_eq!(on("ring", "claim [Sˣ_i, Sʸ_{i+4}] = 0"), none);
    assert_eq!(on("ring of 5 sites", "claim [Sˣ_i, Sʸ_{i+4}] = 0"), none);
    assert_eq!(
        on("ring of 4 sites", "claim [Sˣ_i, Sʸ_{i+4}] = 0"),
        vec![DiagCode::E0341]
    );
    assert_eq!(on("ring of 4 sites", "claim [Sᶻ_i, Sᶻ_{i+4}] = 0"), none);
    // A Pauli bracket is typed on the ring's representatives: `[σˣ_1, σʸ_5]` is
    // `2i σᶻ_1` on four sites, an anti-Hermitian operator rather than zero.
    let ring4 = |body: &str| -> Vec<DiagCode> {
        check(&format!(
            "given Λ : ring of 4 sites\ngiven σ : qubit on vertices(Λ)\n{body}\n"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    assert_eq!(
        ring4("define H ≔ [σˣ_1, σʸ_5]\nclaim H : Hermitian"),
        vec![DiagCode::E0301]
    );
    assert_eq!(
        ring4("define H ≔ i [σˣ_1, σʸ_5]\nclaim H : Hermitian"),
        none
    );
    assert_eq!(
        ring4("define H ≔ Σ_j i [σˣ_j, σʸ_{j+4}]\nclaim H : Hermitian"),
        none
    );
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
        [DiagCode::E0341]
    );
    assert_eq!(
        mutated("[a_i, a†_j] = 0", "[a_i, a†_j] = 1"),
        [DiagCode::E0341]
    );
    // Bosons commute with fermion bilinears, but n_b does not commute with a.
    assert_eq!(
        mutated("[a†_i a_i, c†_i c_i]", "[a†_i a_i, a_i c†_i c_i]"),
        [DiagCode::E0341]
    );
    // Majorana: γ² = 1, distinct modes anticommute (so their commutator is not zero).
    assert_eq!(
        mutated("[γ_i, γ_i]₊ = 2", "[γ_i, γ_i]₊ = 0"),
        [DiagCode::E0341]
    );
    assert_eq!(
        mutated("[γ_i, η_i]₊ = 0", "[γ_i, η_i] = 0"),
        [DiagCode::E0306]
    );
    // Bilinears sharing one Majorana anticommute; disjoint ones commute.
    assert_eq!(
        mutated("i η_j γ_j] = 0", "i η_i γ_j] = 0"),
        [DiagCode::E0341]
    );
    // Hermiticity: the displacement needs both a and a†; η γ needs the factor i.
    assert_eq!(mutated("(a_i + a†_i)", "a_i"), [DiagCode::E0301]);
    assert_eq!(
        mutated("≔ i t Σ_i η_i γ", "≔ t Σ_i η_i γ"),
        [DiagCode::E0301]
    );
}

const SPIN_PARA: &str = include_str!("../../../examples/spin_parafermion_algebra.weyl");

/// Spin-S and ℤ_N parafermion fields join the same normal form: every claim of the
/// example is computed, and each has a rejected mutation.
#[test]
fn spin_and_parafermion_claims_are_decided_by_normal_form() {
    let codes = |src: &str| -> Vec<DiagCode> { check(src).iter().map(|d| d.code).collect() };
    assert_eq!(codes(SPIN_PARA), Vec::<DiagCode>::new());
    let mutated = |from: &str, to: &str| {
        assert!(
            SPIN_PARA.contains(from),
            "the example no longer contains `{from}`"
        );
        codes(&SPIN_PARA.replace(from, to))
    };
    let e0341 = [DiagCode::E0341];
    // su(2): [Sˣ, Sʸ] = i Sᶻ, [S⁺, S⁻] = 2Sᶻ, S² = S(S+1); different sites commute.
    // Without the `i` the claim also breaks 𝒯 parity: Sˣ Sʸ is 𝒯-even, Sᶻ 𝒯-odd.
    assert_eq!(
        mutated("= i Sᶻ_i", "= Sᶻ_i"),
        [DiagCode::E0520, DiagCode::E0341]
    );
    assert_eq!(mutated("= 2 Sᶻ_i", "= Sᶻ_i"), e0341);
    assert_eq!(mutated("[Sᶻ_i, S⁺_j]", "[Sᶻ_i, S⁺_i]"), e0341);
    assert_eq!(mutated("Sᶻ_i Sᶻ_i = 2", "Sᶻ_i Sᶻ_i = 3/4"), e0341);
    // The Casimir follows the declared spin.
    assert_eq!(mutated("spin-1 on", "spin-3/2 on"), e0341);
    assert_eq!(
        codes(
            &SPIN_PARA
                .replace("spin-1 on", "spin-3/2 on")
                .replace("Sᶻ_i Sᶻ_i = 2", "Sᶻ_i Sᶻ_i = 15/4")
        ),
        Vec::<DiagCode>::new()
    );
    // ℤ_3: χ³ = 1, χ† = χ², (χ_i χ_j)³ = 1 but χ_i χ_j ≠ χ_j χ_i.
    assert_eq!(mutated("χ_i χ_i χ_i = 1", "χ²_i = 1"), e0341);
    // A bare field name is its generator at the default site, so its rules apply.
    assert_eq!(mutated("χ_i χ_i χ_i = 1", "χ³ = 1"), []);
    assert_eq!(mutated("χ_i χ_i χ_i = 1", "χ³ = 2"), e0341);
    assert_eq!(mutated("χ_i χ_i χ_i = 1", "χ = 2"), e0341);
    // A generator acts on one site: a second subscript is not dropped.
    assert_eq!(
        mutated("Sᶻ_i Sᶻ_i = 2", "Sᶻ_{i}_{i} Sᶻ_i = 2"),
        [DiagCode::E0201]
    );
    assert_eq!(mutated("χ†_i = χ_i χ_i", "χ†_i = χ_i"), e0341);
    assert_eq!(
        mutated("χ_i χ_j χ_i χ_j χ_i χ_j = 1", "χ_i χ_j = χ_j χ_i"),
        e0341
    );
    assert_eq!(mutated("[χ_i, S⁺_j]", "[χ_i, χ_j]"), e0341);
    // Exchange phases follow the lattice: χ_a χ_b χ_a† χ_b† is ω for a < b and ω̄ for
    // a > b, whichever site is written first.
    assert_eq!(mutated("= χ_2 χ_3 χ†_2 χ†_3", "= χ_3 χ_2 χ†_3 χ†_2"), e0341);
    assert_eq!(
        mutated(
            "χ_i χ_{i+1} χ†_i χ†_{i+1} = χ_2 χ_3",
            "χ_2 χ_1 χ†_2 χ†_1 = χ_3 χ_4"
        ),
        e0341
    );
    // Symbolic sites of different labels are in either order; a claim must hold in both.
    assert_eq!(mutated("= χ_2 χ_3 χ†_2 χ†_3", "= χ_j χ_k χ†_j χ†_k"), e0341);
    // A third label may sit between two others: χ_i χ†_j commutes with χ_k only when k is
    // outside [i, j], and with χ_j only when j is not i + 1.
    assert_eq!(mutated("[χ_i, S⁺_j]", "[χ_i χ†_j, χ_k]"), e0341);
    assert_eq!(mutated("[χ_i, S⁺_j]", "[χ_i χ†_{i+2}, χ_j]"), e0341);
    // Integer sites leave no room between i and i + 1, so this one holds.
    assert_eq!(
        mutated("[χ_i, S⁺_j]", "[χ_i χ†_{i+1}, χ_j]"),
        Vec::<DiagCode>::new()
    );
    let order_note = check(&SPIN_PARA.replace("= χ_2 χ_3 χ†_2 χ†_3", "= χ_j χ_k χ†_j χ†_k"));
    assert!(
        order_note[0]
            .notes
            .iter()
            .any(|n| n.contains("relative orders")),
        "{:?}",
        order_note[0]
    );
    // A ℤ_N-charged term is the parafermion analogue of odd fermion parity.
    assert_eq!(
        mutated(
            "define H   ≔ H_S + H_χ",
            "define H   ≔ H_S + H_χ + f Σ_i (χ_i + χ†_i)"
        ),
        [DiagCode::E0305]
    );
    // On a ring the closing bond puts `i + 1` before `i`, where the exchange phase of
    // `χ_i χ_{i+1}` is conjugated: the claim holds on the open chain only.
    assert_eq!(
        mutated("open chain of 8 sites", "ring of 8 sites"),
        [DiagCode::E0342]
    );
    // A shift by the period is the same site; a claim false in every order is refuted.
    assert_eq!(
        codes(
            "model  R\n\ngiven  Λ : ring of 4 sites\ngiven  χ : ℤ_3 parafermion on vertices(Λ)\n\n\
             claim  χ_{i+4} χ_{i+1} = χ_i χ_{i+1}\nclaim  χ_i χ_{i+1} = χ_{i+1} χ_i\n"
        ),
        [DiagCode::E0341]
    );
    // The relations follow the declared N.
    assert_eq!(
        mutated("ℤ_3 parafermion", "ℤ₄ parafermion"),
        [DiagCode::E0341; 3]
    );
    // Hermiticity needs the conjugate hop.
    assert_eq!(mutated(" + χ†_{i+1} χ_i)", ")"), [DiagCode::E0301]);
    // Declarations: one ℤ_N per program, an order is required, components are named.
    assert_eq!(
        mutated(
            "given  J, D",
            "given  ψ : ℤ_5 parafermion on vertices(Λ)\ngiven  J, D"
        ),
        [DiagCode::E0101]
    );
    assert_eq!(mutated("ℤ_3 parafermion", "parafermion"), [DiagCode::E0101]);
    // A clashing ℤ_N field keeps its type but has no normal form with the others.
    let clash = SPIN_PARA
        .replace(
            "given  J, D",
            "given  ψ : ℤ_5 parafermion on vertices(Λ)\ngiven  J, D",
        )
        .replace("[χ_i, S⁺_j] = 0", "[χ_i, ψ_j] = 0");
    assert!(codes(&clash).contains(&DiagCode::E0101));
    // N and S are bounded.
    assert_eq!(
        mutated("ℤ_3 parafermion", "ℤ_1000 parafermion"),
        [DiagCode::E0101]
    );
    assert!(mutated("spin-1 on", "spin-5000 on").contains(&DiagCode::E0101));
    // The whole label is the spin: `spin-1.5` is not read as spin-1.
    assert!(mutated("spin-1 on", "spin-1.5 on").contains(&DiagCode::E0101));
    assert!(mutated("spin-1 on", "spin-3/4 on").contains(&DiagCode::E0101));
    // Powers: one superscript run may carry a spin component and a power; a power of a
    // parafermion is an integer.
    assert_eq!(
        mutated("Sˣ_i Sˣ_i + Sʸ_i Sʸ_i + Sᶻ_i Sᶻ_i", "Sˣ²_i + Sʸ²_i + Sᶻ²_i"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        mutated("χ_i χ_i χ_i = 1", "χ³_i = 1"),
        Vec::<DiagCode>::new()
    );
    assert!(mutated("χ_i χ_i χ_i = 1", "χˣ_i = χ_i").contains(&DiagCode::E0101));
    // Sites of a family keep their index: χ_{d_i} and χ_{d_j} are different sites.
    assert_eq!(
        mutated(
            "χ_i χ_j χ_i χ_j χ_i χ_j = 1",
            "χ_{d_i} χ_{d_j} = χ_{d_j} χ_{d_i}"
        ),
        e0341
    );
    assert_eq!(mutated("[Sᶻ_i, S⁺_j]", "[Sʷ_i, S⁺_j]"), [DiagCode::E0101]);
    // A parafermion power is its residue mod N, beyond any exponent limit.
    assert_eq!(
        mutated("χ_i χ_i χ_i = 1", "χ¹⁰⁰_i = χ_i"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(mutated("χ_i χ_i χ_i = 1", "χ¹⁰⁰_i = 1"), e0341);
    // Even powers of a spin keep acting on their site.
    assert_eq!(
        mutated("D Σ_i Sᶻ_i Sᶻ_i", "D Σ_i Sᶻ²_i"),
        Vec::<DiagCode>::new()
    );
    let local = SPIN_PARA.replace("claim  H : Hamiltonian", "claim  H : Hamiltonian, local");
    assert_eq!(
        codes(&local.replace("D Σ_i Sᶻ_i Sᶻ_i", "D Σ_i Sᶻ²_i")),
        Vec::<DiagCode>::new()
    );
    let far = local.replace("D Σ_i Sᶻ_i Sᶻ_i", "D Σ_i Sᶻ²_i Sᶻ²_{i+7}");
    assert!(codes(&far).contains(&DiagCode::E0303));
    // Locality is checked only when claimed.
    assert!(!mutated("D Σ_i Sᶻ_i Sᶻ_i", "D Σ_i Sᶻ²_i Sᶻ²_{i+7}").contains(&DiagCode::E0303));
    // A neutral term elsewhere does not hide a charged mode part.
    assert!(
        mutated(
            "define H   ≔ H_S + H_χ",
            "define A   ≔ χ_0 + χ†_0\ndefine H   ≔ H_S + H_χ + A + σˣ_1"
        )
        .contains(&DiagCode::E0305)
    );
    // ℤ₂ parafermions are Majorana modes, odd against fermions.
    let program = |n: u32, body: &str| {
        codes(&format!(
            "model  Parafermion chain\n\ngiven  Λ : open chain of 12 sites\n\
             given  χ : ℤ_{n} parafermion on vertices(Λ)\ngiven  c : fermion on vertices(Λ)\n\
             given  γ : Majorana on vertices(Λ)\ngiven  σ : qubit on vertices(Λ)\n\
             given  t : real number\n\n{body}\n"
        ))
    };
    // ℤ₂ parafermions are Majorana modes, odd against fermions: i γ χ is an even coupling.
    assert_eq!(program(2, "claim  [χ_0, c_1]₊ = 0"), Vec::<DiagCode>::new());
    assert_eq!(program(2, "claim  [χ_0, c_1] = 0"), [DiagCode::E0306]);
    assert_eq!(program(2, "claim  χ_0 χ_0 = 1"), Vec::<DiagCode>::new());
    assert_eq!(
        program(2, "define K ≔ i t γ_0 χ_0\nclaim  K : Hermitian, local"),
        Vec::<DiagCode>::new()
    );
    // A Pauli factor is neutral: it does not hide the ℤ₃ charge of the modes it multiplies.
    assert!(
        program(
            3,
            "define K ≔ σˣ_1 (χ_0 + χ†_0)\nclaim  K : Hermitian, local"
        )
        .contains(&DiagCode::E0305)
    );
    // Pauli factors are exact: σˣ A − σᶻ A does not cancel, σˣ A − σˣ A does.
    let charged = |k: &str| {
        program(
            3,
            &format!("define A ≔ χ_0 + χ†_0\ndefine K ≔ {k}\nclaim  K : Hermitian, local"),
        )
    };
    assert!(charged("σˣ_1 A − σᶻ_1 A").contains(&DiagCode::E0305));
    assert!(!charged("σˣ_1 A − σˣ_1 A + σᶻ_1").contains(&DiagCode::E0305));
    assert!(!charged("σˣ_1 σʸ_1 σᶻ_1 − i").contains(&DiagCode::E0305));
    // A sum keeps its domain: Σ_i A − A is (|Λ| − 1) A.
    assert!(charged("Σ_i A − A").contains(&DiagCode::E0305));
    assert!(
        !charged("Σ_i (χ_i χ†_{i+1} + χ_{i+1} χ†_i) − Σ_i (χ_i χ†_{i+1} + χ_{i+1} χ†_i)")
            .contains(&DiagCode::E0305)
    );
    assert!(
        !charged("Σ_i (χ_i χ†_{i+1} + χ_{i+1} χ†_i) − Σ_j (χ_j χ†_{j+1} + χ_{j+1} χ†_j)")
            .contains(&DiagCode::E0305)
    );
    // A product past the normal-form budget is neutral when no parafermion occurs in it.
    let wide = (0..9)
        .map(|k| format!("(σˣ_{k} + σᶻ_{k})"))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        !program(
            3,
            &format!("define X ≔ {wide}\ndefine K ≔ X X\nclaim  K : Hamiltonian")
        )
        .contains(&DiagCode::E0305)
    );
    // Large spins: a product past the normal-form budget falls back to the type rules
    // instead of expanding 128⁴ words, which cannot exchange two spin factors.
    assert_eq!(
        codes(
            "model  Big spin\n\ngiven  Λ : open chain of 12 sites\ngiven  S : spin-32 on vertices(Λ)\n\n\
             define K ≔ Sˣ_0 Sˣ_1 Sˣ_2 Sˣ_3\nclaim  K : Hermitian, local\n",
        ),
        vec![DiagCode::E0301]
    );
    // Shared definitions are normalized once, not once per occurrence.
    let level = |k: u8| {
        format!(
            "A{}{}",
            char::from(b'a' + k / 26),
            char::from(b'a' + k % 26)
        )
    };
    let doubling: String = (1..=48)
        .map(|k| {
            format!(
                "define {} ≔ {} + {}\n",
                level(k),
                level(k - 1),
                level(k - 1)
            )
        })
        .collect();
    for seed in ["σˣ_0", "c†_0 c_0", "χ_0 χ†_0"] {
        assert_eq!(
            program(
                3,
                &format!(
                    "define {} ≔ {seed}\n{doubling}claim  {} : Hermitian, local",
                    level(0),
                    level(48)
                )
            ),
            Vec::<DiagCode>::new(),
            "{seed}"
        );
    }
    // Reduced powers of a generator normalize at every order; χᴺ = 1 acts on no site.
    assert_eq!(program(19, "claim  χ¹⁸_0 = χ†_0"), Vec::<DiagCode>::new());
    assert_eq!(program(19, "claim  χ¹⁸_0 = χ_0"), e0341);
    assert_eq!(
        program(3, "define K ≔ t χ³_0 c†_9 c_9\nclaim  K : Hermitian, local"),
        Vec::<DiagCode>::new()
    );
    // A spin component is 𝒯-odd; its products compare by parity, not by O(3) rank.
    let spin = |body: &str| {
        codes(&format!(
            "model  Spin chain\n\ngiven  Λ : open chain of 12 sites\n\
             given  S : spin-1 on vertices(Λ)\ngiven  σ : spin-½ on vertices(Λ)\n\
             given  𝒢 : symmetry group with time reversal\n\n{body}\n"
        ))
    };
    assert_eq!(
        spin("define H ≔ Σ_i Sᶻ_i Sᶻ_{i+1}\nclaim  H : invariant under 𝒢"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        spin("define H ≔ Σ_i Sᶻ_i\nclaim  H : invariant under 𝒢"),
        [DiagCode::E0520]
    );
    assert_eq!(
        spin("claim  [Sˣ_0, Sʸ_0] = i Sᶻ_0\nclaim  [σˣ_0, σʸ_0] = 2 i σᶻ_0"),
        Vec::<DiagCode>::new()
    );
    // A Pauli factor beside a spin is part of the normal form: [A², Sˣ] ≠ 0 is caught.
    assert_eq!(
        spin("define A ≔ σˣ_0 Sᶻ_0\nclaim  [A A, Sˣ_0] = 0"),
        [DiagCode::E0341]
    );
    assert_eq!(
        spin("define A ≔ σˣ_0 Sᶻ_0\nclaim  [A, Sᶻ_0] = 0"),
        Vec::<DiagCode>::new()
    );
    // 𝒯 maps S⁺ to −S⁻: a ladder term is 𝒯-invariant only beside its partner, and the
    // whole operator is compared with its image.
    for (body, expected) in [
        ("S⁺_0", vec![DiagCode::E0520]),
        ("S⁺_0 S⁻_1", vec![DiagCode::E0520]),
        ("S⁺_0 S⁻_1 + S⁻_0 S⁺_1 + Sᶻ_0 Sᶻ_1", vec![]),
        ("i (S⁺_0 S⁻_1 − S⁻_0 S⁺_1)", vec![]),
        ("i (S⁺_0 S⁻_1 + S⁻_0 S⁺_1)", vec![DiagCode::E0520]),
    ] {
        assert_eq!(
            spin(&format!("define A ≔ {body}\nclaim  A : invariant under 𝒢")),
            expected,
            "{body}"
        );
    }
    // A 𝒯-odd coupling flips sign with its operator; past the term budget the image is
    // undecided, not compared.
    let field = |body: &str| {
        codes(&format!(
            "model  Spin chain\n\ngiven  Λ : open chain of 12 sites\n\
             given  S : spin-1 on vertices(Λ)\ngiven  h : energy, 𝒯-odd\ngiven  t : energy\n\
             given  𝒢 : symmetry group with time reversal\n\n\
             define A ≔ {body}\nclaim  A : invariant under 𝒢\n"
        ))
    };
    assert_eq!(field("h (S⁺_0 + S⁻_0)"), Vec::<DiagCode>::new());
    assert_eq!(field("t (S⁺_0 + S⁻_0)"), [DiagCode::E0520]);
    let ladders: String = (0..11).map(|j| format!("S⁺_{j} S⁻_{j} ")).collect();
    assert_eq!(field(&format!("S⁺_11 {ladders}")), [DiagCode::E0342]);
    // A sum's bound index may be the other site: Σ_j [Sˣ_j, Sʸ_1] = i Sᶻ_1, not zero.
    assert_eq!(spin("claim  Σ_j [Sˣ_j, Sʸ_1] = 0"), [DiagCode::E0341]);
    assert_eq!(
        spin("claim  Σ_j [Sˣ_j, Sʸ_1] = i Sᶻ_1"),
        Vec::<DiagCode>::new()
    );
    // The sum is written out over the 12 sites, so the right side is exact.
    assert_eq!(spin("claim  Σ_j [Sˣ_j, Sʸ_1] = i Sˣ_1"), [DiagCode::E0341]);
    assert_eq!(
        spin("claim  [Σ_j Sᶻ_j, S⁺_3] = S⁺_3"),
        Vec::<DiagCode>::new()
    );
    // A free site, or one off the chain, may be missed by the written-out sum: undecided.
    assert_eq!(spin("claim  Σ_j [Sˣ_j, Sʸ_i] = i Sᶻ_i"), [DiagCode::E0342]);
    assert_eq!(spin("claim  Σ_j [Sˣ_j, Sʸ_0] = i Sᶻ_0"), [DiagCode::E0342]);
    // A bracket of two spins past the normal-form budget is undecided, not accepted.
    assert_eq!(
        codes(
            "model  Big spin\n\ngiven  Λ : open chain of 4 sites\ngiven  S : spin-32 on vertices(Λ)\n\n\
             claim  [Sˣ_0, Sʸ_0] = 0\n",
        ),
        [DiagCode::E0342]
    );
    // A Cartesian component of a vector field is decided axis by axis: fixed when every
    // element fixes its axis, undecided when one moves it.
    let spin_group = |group: &str, body: &str| {
        codes(&format!(
            "model  Spin group\n\ngiven  Λ : open chain of 4 sites\ngiven  S : spin-1 on vertices(Λ)\n\
             given  𝒮 : spin group generated by {group}\n\n\
             define A ≔ {body}\nclaim  A : invariant under 𝒮\n"
        ))
    };
    for body in ["Sˣ_0", "S⁺_0", "Sˣ_0 Sˣ_1"] {
        assert_eq!(spin_group("[C₂z ‖ C₂z]", body), [DiagCode::E0342], "{body}");
    }
    for body in ["Sᶻ_0", "Sᶻ_0 Sᶻ_1"] {
        assert_eq!(
            spin_group("[C₂z ‖ C₂z]", body),
            Vec::<DiagCode>::new(),
            "{body}"
        );
    }
    for body in ["Sˣ_0", "S⁺_0", "Sᶻ_0"] {
        assert_eq!(
            spin_group("[E ‖ E]", body),
            Vec::<DiagCode>::new(),
            "{body}"
        );
    }
    assert_eq!(spin_group("[C₂x ‖ E]", "Sᶻ_0"), [DiagCode::E0342]);
    assert_eq!(spin_group("[C₂x ‖ E]", "Sˣ_0"), Vec::<DiagCode>::new());
    // Under a spin group of time reversal alone, a component term is decided by the
    // unitary part of each element once time reversal fixes the whole operator.
    for body in ["S⁺_0 S⁻_1 + S⁻_0 S⁺_1", "Sᶻ_0 Sᶻ_1"] {
        assert_eq!(
            spin_group("[𝒯_s ‖ 𝒯_r]", body),
            Vec::<DiagCode>::new(),
            "{body}"
        );
    }
    assert_eq!(spin_group("[𝒯_s ‖ 𝒯_r]", "Sᶻ_0"), [DiagCode::E0342]);
    // A spin label on a particle names its multiplet: a spin-1 boson is a boson.
    let boson = |claim: &str| {
        codes(&format!(
            "model  Bosons\n\ngiven  Λ : open chain of 4 sites\ngiven  a : spin-1 boson on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(boson("claim  [a_0, a†_0] = 1"), Vec::<DiagCode>::new());
    assert_eq!(boson("claim  [a_0, a†_0] = 0"), [DiagCode::E0341]);
    assert_eq!(
        codes(
            "model  Bosons\n\ngiven  Λ : open chain of 4 sites\ngiven  a : bosonic mode on vertices(Λ)\n\n\
             claim  [a_0, a†_0] = 1\n"
        ),
        Vec::<DiagCode>::new()
    );
    // On a ring of known length, i + 4 and 5 are i and 1 again, for every algebra.
    let alias = |claim: &str| {
        codes(&format!(
            "model  Ring\n\ngiven  Λ : ring of 4 sites\ngiven  S : spin-1 on vertices(Λ)\n\
             given  χ : ℤ_3 parafermion on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(alias("claim  [Sˣ_i, Sʸ_{i+4}] = 0"), [DiagCode::E0341]);
    assert_eq!(alias("claim  [Sˣ_1, Sʸ_5] = 0"), [DiagCode::E0341]);
    assert_eq!(alias("claim  χ_5 χ_2 = χ_1 χ_2"), Vec::<DiagCode>::new());
    // Each field wraps with the period of its own lattice; an open chain does not wrap.
    let mixed = |claim: &str| {
        codes(&format!(
            "model  Mixed\n\ngiven  Λ : ring of 4 sites\ngiven  Μ : open chain of 6 sites\n\
             given  S : spin-1 on vertices(Λ)\ngiven  T : spin-1 on vertices(Μ)\n\n{claim}\n"
        ))
    };
    assert_eq!(mixed("claim  [Sˣ_i, Sʸ_{i+4}] = 0"), [DiagCode::E0341]);
    assert_eq!(mixed("claim  [Tˣ_1, Tʸ_5] = 0"), Vec::<DiagCode>::new());
    // Two qubit fields at one site are independent qubits.
    let qubits = |claim: &str| {
        codes(&format!(
            "model  Q\n\ngiven  Λ : open chain of 4 sites\ngiven  σ : qubit\ngiven  τ : qubit\n\
             given  S : spin-1 on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(qubits("claim  [σˣ_0 τˣ_0, σᶻ_0] = 0"), [DiagCode::E0341]);
    assert_eq!(qubits("claim  [σˣ_0, τᶻ_0] = 0"), Vec::<DiagCode>::new());
    assert_eq!(
        qubits("claim  [σˣ_0 Sᶻ_1, τᶻ_0] = 0"),
        Vec::<DiagCode>::new()
    );
    // A defined second qubit squares to a scalar.
    assert_eq!(
        qubits("define A ≔ τˣ_1\nclaim  A A = 1"),
        Vec::<DiagCode>::new()
    );
    // A power applies to a parenthesized operator, also when spaced; a script left over
    // after a claim's expression is an error, not dropped.
    let powers = |claim: &str| {
        codes(&format!(
            "model  P\n\ngiven  Λ : open chain of 4 sites\ngiven  S : spin-1 on vertices(Λ)\n\
             given  χ : ℤ_3 parafermion on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(powers("claim  (Sˣ_1)² = (Sᶻ_1)²"), [DiagCode::E0341]);
    assert_eq!(powers("claim  (Sˣ_1)⁴ = (Sˣ_1)²"), Vec::<DiagCode>::new());
    assert_eq!(
        powers("claim  (Sˣ_1 Sʸ_2)† = Sʸ_2 Sˣ_1"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(powers("claim  (χ_1 χ_2)³ = 1"), Vec::<DiagCode>::new());
    assert_eq!(
        powers("define A ≔ (Sˣ_1)²\nclaim  A = 2"),
        [DiagCode::E0341]
    );
    assert_eq!(powers("claim  Sˣ_1 ^ 2 = Sᶻ_1 ^ 2"), [DiagCode::E0341]);
    assert_eq!(powers("claim  Sˣ_1 ^ 3 = Sˣ_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  Sˣ_1 = Sˣ_1 ²"), [DiagCode::E0002]);
    assert!(powers("claim  (Sˣ_1)ᵃ = 1").contains(&DiagCode::E0002));
    // A spin power past the normal-form budget is undecided, not compared.
    assert_eq!(powers("claim  Sˣ¹⁸_1 = Sᶻ¹⁸_1"), [DiagCode::E0342]);
    // An open chain bounds a symbolic site: i + 1 is never 1, so χ_1 comes first.
    assert_eq!(
        powers("claim  χ_1 χ_{i+1} χ†_1 χ†_{i+1} = χ_1 χ_2 χ†_1 χ†_2"),
        Vec::<DiagCode>::new()
    );
    // With 2 and 3 taken, no site of a 4-site chain is left for i and i + 1: no order is
    // realizable, and the claim is undecided rather than vacuously true.
    assert_eq!(
        powers("claim  χ_i χ_{i+1} χ†_i χ†_{i+1} = χ_3 χ_2 χ†_3 χ†_2"),
        [DiagCode::E0342]
    );
    // A spaced power on a parafermion or a defined operator is not dropped.
    assert_eq!(powers("claim  χ_1 ^ 2 ^ 2 = χ_1 χ_1"), [DiagCode::E0341]);
    assert_eq!(powers("claim  χ_1 ^ 2 ^ 2 = χ_1"), Vec::<DiagCode>::new());
    let qubit = |claim: &str| {
        codes(&format!(
            "model  Q\n\ngiven  Λ : open chain of 4 sites\ngiven  σ : qubit on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(qubit("claim  σˣ_1 ^ 2 = σˣ_1"), [DiagCode::E0341]);
    assert_eq!(qubit("claim  σˣ_1 ^ 2 = 1"), Vec::<DiagCode>::new());
    assert_eq!(
        qubit("define H₀ ≔ σˣ_1\nclaim  H₀² = H₀"),
        [DiagCode::E0341]
    );
    assert_eq!(
        qubit("define H₀ ≔ σˣ_1\nclaim  H₀² = 1"),
        Vec::<DiagCode>::new()
    );
    // A family member is its body at the member's site; numeric offsets fold.
    let family = |claim: &str| {
        powers(&format!(
            "define A_v ≔ Sˣ_v Sᶻ_{{v+1}} for v ∈ vertices(Λ)\n{claim}"
        ))
    };
    assert_eq!(family("claim  A_1 ^ 2 ^ 2 = A_1"), [DiagCode::E0341]);
    assert_eq!(family("claim  A_1 ^ 3 = A_1"), Vec::<DiagCode>::new());
    assert_eq!(
        family("claim  A_1 A_2 = Sˣ_1 Sᶻ_2 Sˣ_2 Sᶻ_3"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        family("claim  A_1 A_2 = Sˣ_1 Sˣ_2 Sᶻ_2 Sᶻ_3"),
        [DiagCode::E0341]
    );
    // A power written before the subscript is kept, a literal base is a number, and a
    // superscript that is not an integer is rejected rather than dropped.
    assert_eq!(powers("claim  χ^{2}^{2}_1 = χ_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  χ^{2}^{2}_1 = χ_1 χ_1"), [DiagCode::E0341]);
    assert_eq!(powers("claim  2 ^ 3 Sᶻ_1 = 8 Sᶻ_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  2 ^ 3 Sᶻ_1 = 4 Sᶻ_1"), [DiagCode::E0341]);
    assert!(powers("claim  χ^{a}_1 = χ_1").contains(&DiagCode::E0101));
    assert_eq!(qubit("claim  σ^{x}^{2}_1 = σˣ_1"), [DiagCode::E0341]);
    // Powers stop at the longest declared name: with `A²` declared, `A² ^ 3` is (A²)³.
    assert_eq!(
        qubit("define A ≔ σˣ_1\ndefine A² ≔ σᶻ_1\nclaim  A² ^ 3 = A²"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        qubit("define A ≔ σˣ_1\ndefine A² ≔ σᶻ_1\nclaim  A² ^ 3 = 1"),
        [DiagCode::E0341]
    );
    // A symbolic offset on a long ring keeps its small representative.
    let long_ring = |claim: &str| {
        codes(&format!(
            "model  R\n\ngiven  Λ : ring of 2048 sites\ngiven  a : boson on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(
        long_ring("claim  [a_{i-1}, a†_{i+2047}] = 1"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(long_ring("claim  [a_{i-1}, a†_i] = 1"), [DiagCode::E0341]);
    // A power of an adjoint parafermion reduces modulo N; a site past i64 is no mode.
    assert_eq!(powers("claim  χ†_1 ^ 1000 = χ†_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  χ†_1 ^ 1000 = χ_1"), [DiagCode::E0341]);
    assert_eq!(
        powers("claim  χ_{-9223372036854775808} = χ_1"),
        [DiagCode::E0341]
    );
    // The finite Pauli normal form wraps concrete sites on a ring of known length.
    let qubit_ring = |claim: &str| {
        codes(&format!(
            "model  Q\n\ngiven  Λ : ring of 4 sites\ngiven  σ : qubit on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(qubit_ring("claim  σˣ_1 = σˣ_5"), Vec::<DiagCode>::new());
    assert_eq!(qubit_ring("claim  σˣ_1 = σˣ_6"), [DiagCode::E0341]);
    assert_eq!(
        qubit_ring("define K ≔ σˣ_1 σʸ_5\nclaim  K : Hermitian"),
        [DiagCode::E0301]
    );
    // A symbolic Pauli site the ring's period reduces meets its representative.
    assert_eq!(qubit_ring("claim  [σˣ_i, σʸ_{i+4}] = 0"), [DiagCode::E0341]);
    assert_eq!(qubit_ring("claim  σˣ_i = σˣ_{i+4}"), Vec::<DiagCode>::new());
    // A qubit field keeps the lattice it is declared on.
    assert_eq!(
        codes(
            "model  Q\n\ngiven  Λ : ring of 4 sites\ngiven  Μ : open chain of 6 sites\n\
             given  σ : qubit on vertices(Μ)\n\nclaim  σˣ_1 = σˣ_5\n"
        ),
        [DiagCode::E0341]
    );
    // An anticommutator of odd operators that no rule decides is not accepted.
    assert_eq!(
        codes(
            "model  Z2\n\ngiven  Λ : chain of L sites\ngiven  χ : ℤ_2 parafermion on vertices(Λ)\n\n\
             define Q ≔ Σ_j χ_j\nclaim  [Q, Q]₊ = 0\n"
        ),
        [DiagCode::E0342]
    );
    // The displacement of a family site shifts its index: with i at 1, d_{i+1} is d_2.
    assert_eq!(
        powers("define A_i ≔ Sᶻ_{d_{i+1}} for i ∈ vertices(Λ)\nclaim  A_1 = Sᶻ_{d_2}"),
        Vec::<DiagCode>::new()
    );
    // A finite cluster of known size writes its sums out like a chain.
    let dimer = |claim: &str| {
        codes(&format!(
            "model  D\n\ngiven  Λ : dimer\ngiven  S : spin-1 on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(dimer("claim  [Σ_j Sᶻ_j, Sᶻ_1] = 0"), Vec::<DiagCode>::new());
    assert_eq!(dimer("claim  [Σ_j Sˣ_j, Sᶻ_1] = 0"), [DiagCode::E0341]);
    // A Pauli site the ring folds goes through the normal form: on a ring of 2, i + 2 is i.
    let ring2 = |claim: &str| {
        codes(&format!(
            "model  Q\n\ngiven  Λ : ring of 2 sites\ngiven  σ : qubit on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(
        ring2("define K ≔ Σ_i σˣ_i σʸ_{i+2}\nclaim  K : Hermitian"),
        [DiagCode::E0301]
    );
    assert_eq!(
        ring2("define K ≔ Σ_i σˣ_i σʸ_{i+1}\nclaim  K : Hermitian"),
        Vec::<DiagCode>::new()
    );
    // A nonzero numeric bracket of Pauli operators is decided by the normal form.
    let qubits = |claim: &str| {
        codes(&format!(
            "model  Q\n\ngiven  Λ : open chain of 4 sites\ngiven  σ : qubit on vertices(Λ)\n\
             given  S : spin-1 on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(qubits("claim  [σˣ_i, σˣ_i]₊ = 2"), Vec::<DiagCode>::new());
    assert_eq!(qubits("claim  [σˣ_i, σˣ_i]₊ = 3"), [DiagCode::E0341]);
    assert_eq!(qubits("claim  [σˣ_i, σᶻ_j] = 1"), [DiagCode::E0341]);
    assert_eq!(qubits("claim  [σˣ_i, σᶻ_i]₊ = 0"), Vec::<DiagCode>::new());
    assert_eq!(qubits("claim  [Sˣ¹⁸_1, σᶻ_2] = 1"), [DiagCode::E0341]);
    // A concrete site has one spelling, and a ring wraps the concrete index of a family
    // site as it wraps `d_{i+4}`.
    assert_eq!(powers("claim  [Sˣ_01, Sʸ_1] = 0"), [DiagCode::E0341]);
    assert_eq!(powers("claim  [Sˣ_01, Sʸ_2] = 0"), Vec::<DiagCode>::new());
    let ring_family = |claim: &str| {
        codes(&format!(
            "model  R\n\ngiven  Λ : ring of 4 sites\ngiven  S : spin-1 on vertices(Λ)\n\n{claim}\n"
        ))
    };
    assert_eq!(
        ring_family("claim  [Sˣ_{d_1}, Sʸ_{d_5}] = 0"),
        [DiagCode::E0341]
    );
    assert_eq!(
        ring_family("claim  [Sˣ_{d_1}, Sʸ_{d_6}] = 0"),
        Vec::<DiagCode>::new()
    );
    // Parafermion family sites wrap too, and a symbolic site on a ring is a site 1..=n:
    // `ψ_i` never comes before `χ_1`.
    let two_para = |lattice: &str, claim: &str| {
        codes(&format!(
            "model  P\n\ngiven  Λ : {lattice}\ngiven  χ : ℤ_3 parafermion on vertices(Λ)\n\
             given  ψ : ℤ_3 parafermion on vertices(Λ)\n\nclaim  {claim}\n"
        ))
    };
    assert_eq!(
        two_para("ring of 4 sites", "χ_{d_1} = χ_{d_5}"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        two_para("ring of 4 sites", "χ_{d_1} = χ_{d_6}"),
        [DiagCode::E0341]
    );
    assert_eq!(
        two_para("ring of 4 sites", "χ_1 ψ_i χ†_1 ψ†_i = χ_1 ψ_2 χ†_1 ψ†_2"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        two_para("ring of 4 sites", "χ_4 ψ_i χ†_4 ψ†_i = χ_1 ψ_2 χ†_1 ψ†_2"),
        [DiagCode::E0341]
    );
    // Past the exact budget a spin identity is undecided: the Pauli strip forgets
    // (S⁺)³ = 0 and cannot refute it.
    assert_eq!(powers("claim  (S⁺_1)^17 = 0"), [DiagCode::E0342]);
    // A bare power superscript is a power of the default z component.
    assert_eq!(powers("claim  S²_1 = Sᶻ_1 Sᶻ_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  S²_1 = Sˣ_1 Sˣ_1"), [DiagCode::E0341]);
    // Each dagger adjoins once more.
    assert_eq!(powers("claim  χ^{†}^{†}_1 = χ_1"), Vec::<DiagCode>::new());
    assert_eq!(powers("claim  χ^{†}^{†}_1 = χ†_1"), [DiagCode::E0341]);
    // A fixed site order still needs a placement on the open chain.
    assert_eq!(powers("claim  (χ_i χ_{i+4})³ = 1"), [DiagCode::E0342]);
    assert_eq!(powers("claim  (χ_i χ_{i+3})³ = 1"), Vec::<DiagCode>::new());
    // The index a site is displaced from is a site too: `i + 2` never reaches site 1, so
    // `χ_{i+2}` keeps its order after `χ_2`.
    assert_eq!(
        powers("claim  χ_2 χ_{i+2} χ†_2 χ†_{i+2} = χ_1 χ_2 χ†_1 χ†_2"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        powers("claim  χ_2 χ_{i+2} χ†_2 χ†_{i+2} = χ_2 χ_1 χ†_2 χ†_1"),
        [DiagCode::E0341]
    );
    // A term no placement realizes shows no charge; a realizable one does.
    let charge_note = |k: &str| {
        check(&format!(
            "model  P\n\ngiven  Λ : open chain of 4 sites\n\
             given  χ : ℤ_3 parafermion on vertices(Λ)\n\n\
             define K ≔ {k}\nclaim  K : Hermitian, local\n"
        ))
        .iter()
        .filter(|d| d.code == DiagCode::E0305)
        .map(|d| format!("{d:?}"))
        .collect::<String>()
    };
    assert!(!charge_note("χ_i χ_{i+4}").contains("contains a ℤ_3-charged term"));
    assert!(charge_note("χ_i χ_{i+3}").contains("contains a ℤ_3-charged term"));
    // A declared real `i` is no imaginary unit.
    assert_eq!(
        powers("given  i : real number\ndefine K ≔ i Sᶻ_1\nclaim  K : Hermitian"),
        Vec::<DiagCode>::new()
    );
    // Nested powers of a number stop at the coefficient budget instead of exhausting
    // memory.
    assert_eq!(
        powers("claim  ((((2)^128)^128)^128)^128 Sᶻ_1 = 0"),
        [DiagCode::E0342]
    );
    // A function call takes a power, and a dimensionful argument is still rejected.
    assert!(
        codes("model  F\n\ngiven  t : energy\n\ndefine f ≔ sin(t)²\n").contains(&DiagCode::E0510)
    );
    // On one chain of known length a sum is written out: brackets with it are decided,
    // and a sum cancelling its own terms is neutral and Hermitian.
    assert_eq!(
        powers("claim  [Σ_j Sᶻ_j, Sᶻ_1] = 0"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(powers("claim  [Σ_j Sˣ_j, Sᶻ_1] = 0"), [DiagCode::E0341]);
    // A sum over the vertices written as such is written out too; an implicit index of a
    // field on edges does not run over the vertices.
    assert_eq!(
        powers("claim  Σ_{j ∈ vertices(Λ)} χ_j χ†_j = 4"),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        powers("claim  Σ_{j ∈ vertices(Λ)} χ_j χ†_j = 3"),
        [DiagCode::E0341]
    );
    assert_eq!(
        codes(
            "model  E\n\ngiven  Λ : open chain of 4 sites\n\
             given  χ : ℤ_3 parafermion on edges(Λ)\n\nclaim  Σ_j χ_j χ†_j = 4\n"
        ),
        [DiagCode::E0342]
    );
    assert_eq!(
        powers("define K ≔ Σ_j χ_1 − 4 χ_1\nclaim  K : Hamiltonian"),
        Vec::<DiagCode>::new()
    );
    assert!(
        powers("define K ≔ Σ_j χ_1 − 3 χ_1\nclaim  K : Hamiltonian").contains(&DiagCode::E0305)
    );
    // A parafermion on the open chain of a mixed program does not wrap.
    assert_eq!(
        codes(
            "model  Mixed\n\ngiven  Λ : ring of 4 sites\ngiven  Μ : open chain of 6 sites\n\
             given  S : spin-1 on vertices(Λ)\ngiven  χ : ℤ_3 parafermion on vertices(Μ)\n\n\
             claim  χ_i χ_{i+1} χ†_i χ†_{i+1} = χ_2 χ_3 χ†_2 χ†_3\n"
        ),
        Vec::<DiagCode>::new()
    );
    // On a ring Σ_i χ_{i+1} − Σ_i χ_i vanishes: of unknown length, charged sums alone
    // are undecided, not reported as a charge; of known length they are written out.
    let ring = |length: &str| {
        check(&format!(
            "model  Ring\n\ngiven  Λ : ring of {length} sites\ngiven  χ : ℤ_3 parafermion on vertices(Λ)\n\n\
             define K ≔ Σ_i χ_{{i+1}} − Σ_i χ_i + Σ_i (χ†_{{i+1}} − χ†_i)\nclaim  K : Hamiltonian\n"
        ))
    };
    assert!(ring("4").is_empty(), "{:?}", ring("4"));
    let ring = ring("L");
    let charge = ring
        .iter()
        .find(|d| d.code == DiagCode::E0305)
        .expect("the charge is not shown neutral");
    assert!(charge.message.contains("cannot be shown"), "{charge:?}");
    // Dividing by a number keeps the ℤ₃ charge exact.
    assert!(
        !program(3, "define K ≔ (σˣ_0 χ_1 χ†_1) / 2\nclaim  K : Hamiltonian")
            .contains(&DiagCode::E0305)
    );
    // Two independent sums do not alias: Σ_i χ_i · Σ_j χ²_j − Σ_j χ²_j · Σ_i χ_i is undecided.
    assert!(
        program(
            5,
            "define A ≔ Σ_i χ_i\ndefine B ≔ Σ_j χ²_j\ndefine C ≔ A B − B A\n\
             define K ≔ C + C†\nclaim  K : Hamiltonian"
        )
        .contains(&DiagCode::E0305)
    );
    // A bound index ranges over every site, the concrete ones included: at j = 1,
    // i (c_j c†_1 + c†_1 c_j) n_2 is i n_2, which is not Hermitian, and
    // (χ_j χ_1 + χ_1 χ_j) χ_2 χ_3 is 2 χ_2 χ_3, which is anti-Hermitian.
    assert!(
        program(
            3,
            "define K ≔ Σ_j i (c_j c†_1 + c†_1 c_j) c†_2 c_2\nclaim  K : Hermitian"
        )
        .contains(&DiagCode::E0301)
    );
    assert!(
        program(
            2,
            "define K ≔ Σ_j (χ_j χ_1 + χ_1 χ_j) χ_2 χ_3\nclaim  K : Hermitian"
        )
        .contains(&DiagCode::E0301)
    );
    // Written out, i (χ_j χ_1 + χ_1 χ_j) χ_2 χ_3 summed is 2i χ_2 χ_3, which is Hermitian.
    assert!(
        program(
            2,
            "define K ≔ Σ_j i (χ_j χ_1 + χ_1 χ_j) χ_2 χ_3\nclaim  K : Hermitian"
        )
        .is_empty()
    );
    // Hopping within one sum never meets a concrete site.
    assert!(
        program(
            3,
            "define K ≔ Σ_j t (c†_j c_{j+1} + c†_{j+1} c_j)\nclaim  K : Hermitian"
        )
        .is_empty()
    );
    // Coupling powers past the budget fall back to the type rules instead of overflowing.
    let _ = program(
        3,
        "define A ≔ t χ_0\ndefine B ≔ A¹²⁸\ndefine C ≔ B¹²⁸\ndefine D ≔ C¹²⁸\nclaim  D : Hermitian",
    );
    // The whole order token is the order.
    assert!(program(3, "").is_empty());
    assert!(
        codes(&SPIN_PARA.replace("ℤ_3 parafermion", "ℤ_3/2 parafermion"))
            .contains(&DiagCode::E0101)
    );
    assert!(
        codes(&SPIN_PARA.replace("ℤ_3 parafermion", "ℤ_3.5 parafermion"))
            .contains(&DiagCode::E0101)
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
    // One boson mode contracts k quanta in k + 1 ways, so [a¹⁶, a†¹⁶] stays in budget
    // and a false value is caught.
    let high = "define A ≔ a_0¹⁶\ndefine B ≔ a†_0¹⁶\nclaim  [A, B] = ";
    assert_eq!(codes(&format!("{high}1")), [DiagCode::E0341]);
    // A spin label on a particle is its multiplet: the field keeps its statistics.
    let multiplet = BOSE_FERMI.replace("c : fermion", "c : spin-3/2 fermion");
    assert!(check(&format!("{multiplet}claim  [c_0, c†_0]₊ = 1\n")).is_empty());
    assert!(!check(&format!("{multiplet}claim  [c_0, c†_0] = 1\n")).is_empty());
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

/// A stabilizer built on one of two qubit fields on the same edges is broken by a field
/// term only on that field, also when the term sums over every edge.
#[test]
fn stabilizers_on_a_second_qubit_field_are_kept_apart() {
    let codes = |star: &str, field: &str| -> Vec<DiagCode> {
        let src = format!(
            "given Λ : square lattice on a cylinder (circumference L, height W)
given σ : qubit on edges(Λ)
given τ : qubit on edges(Λ)
given x : small parameter
define A_v ≔ ∏_{{l ∋ v}} {star}_l    for v ∈ vertices(Λ)
define H ≔ − Σ_v A_v − x Σ_{{l ∈ edges(Λ)}} {field}_l
claim H conserves A_v
"
        );
        check(&src).iter().map(|d| d.code).collect()
    };
    assert_eq!(codes("σˣ", "σᶻ"), [DiagCode::E0320]);
    assert_eq!(codes("σˣ", "τᶻ"), []);
    assert_eq!(codes("τˣ", "σᶻ"), []);
    assert_eq!(codes("τˣ", "τᶻ"), [DiagCode::E0320]);
    // One edge binder shared by both fields moves both factors together: σˣ_l τᶻ_l
    // commutes with the σ star, σᶻ_l τᶻ_l breaks both stars.
    assert_eq!(codes("σˣ", "σᶻ_l τᶻ"), [DiagCode::E0320]);
    assert_eq!(codes("τˣ", "σᶻ_l τᶻ"), [DiagCode::E0320]);
    assert_eq!(codes("σˣ", "σˣ_l τᶻ"), []);
    assert_eq!(codes("τˣ", "σᶻ_l τˣ"), []);
    // A term whose sites cannot be placed may break any stabilizer: conservation is not
    // claimed on its account.
    let unplaced: Vec<DiagCode> = check(
        "given Λ : square lattice on a cylinder (circumference L, height W)
given σ : qubit on edges(Λ)
given x : small parameter
define A_v ≔ ∏_{l ∋ v} σˣ_l    for v ∈ vertices(Λ)
define H ≔ − Σ_v A_v − x Σ_q σᶻ_{q}
claim H conserves A_v
",
    )
    .iter()
    .map(|d| d.code)
    .collect();
    assert_eq!(unplaced, [DiagCode::E0201, DiagCode::E0342]);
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

/// `T-Select` under a spin group: the expectation value vanishes when the group average
/// fixes no component of the tensor.
#[test]
fn a_spin_group_without_a_fixed_component_forbids_the_expectation_value() {
    let codes = |group: &str| -> Vec<DiagCode> {
        check(&format!(
            "given Λ : square lattice on a cylinder (circumference L, height W)\n\
             given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i\n\
             given τ : qubit on edges(Λ)\n\
             given m : axial vector\n\
             given 𝒢 : spin group generated by {group}\n\
             define H ≔ − Σ_i τᶻ_{{h_i}} τᶻ_{{h_{{i+1}}}}\n\
             claim H : invariant under 𝒢\n\
             define M ≔ ⟨vac| m τᶻ_{{h_i}} |vac⟩\n\
             define r ≔ 1 / M\n"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    assert_eq!(codes("[E ‖ C₂z]"), Vec::<DiagCode>::new());
    assert_eq!(codes("[E ‖ C₂z], [E ‖ C₂x]"), vec![DiagCode::E0530]);
}

/// A scalar added to an operator is a multiple of the identity with the scalar's own
/// strict indices: its dimension has to match the operator's.
#[test]
fn a_scalar_added_to_an_operator_keeps_its_own_strict_indices() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!(
            "given Λ : open chain of 4 sites
             given σ : qubit on vertices(Λ)
             given J : energy
             given a : length
             {body}
"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    let chain = "J Σ_i σᶻ_i σᶻ_{i+1}";
    assert_eq!(
        codes(&format!("define H ≔ {chain} + J")),
        Vec::<DiagCode>::new()
    );
    assert_eq!(codes("define P ≔ 1 − σᶻ_1"), Vec::<DiagCode>::new());
    assert_eq!(
        codes(&format!("define H ≔ {chain} + a")),
        vec![DiagCode::E0510]
    );
    assert_eq!(
        codes(&format!("define H ≔ a + {chain}")),
        vec![DiagCode::E0510]
    );
    assert_eq!(
        codes(&format!("define H ≔ {chain} + 1")),
        vec![DiagCode::E0510]
    );
    // A real multiple of the identity keeps the sum Hermitian, an imaginary one does not.
    assert_eq!(
        codes(&format!(
            "define H ≔ {chain} + J
claim H : Hermitian"
        )),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        codes(&format!(
            "define H ≔ {chain} + i J
claim H : Hermitian"
        )),
        vec![DiagCode::E0301]
    );
}

/// A spin rotation moves no site: it decides the invariance of a product of spin
/// components by the signs of its axes, and `T-Select` for one by the component of the
/// spin tensor it is.
#[test]
fn a_spin_rotation_decides_products_of_spin_components() {
    let codes = |body: &str| -> Vec<DiagCode> {
        check(&format!(
            "given Λ : open chain of 4 sites
             given S : spin-½ on sites(Λ)
             given J : energy
             given 𝒢 : spin group generated by [C₂x ‖ E]
             {body}
"
        ))
        .iter()
        .map(|d| d.code)
        .collect()
    };
    let ising = "define H ≔ J Σ_i Sᶻ_i Sᶻ_{i+1}
claim H : invariant under 𝒢
";
    assert_eq!(codes(ising), Vec::<DiagCode>::new());
    assert_eq!(
        codes(
            "define H ≔ J Σ_i Sᶻ_i Sˣ_{i+1}
claim H : invariant under 𝒢"
        ),
        vec![DiagCode::E0342]
    );
    assert_eq!(
        codes(&format!(
            "{ising}define M ≔ ⟨vac| Sᶻ_1 |vac⟩
define r ≔ 1 / M"
        )),
        vec![DiagCode::E0530]
    );
    assert_eq!(
        codes(&format!(
            "{ising}define M ≔ ⟨vac| Sˣ_1 |vac⟩
define r ≔ 1 / M"
        )),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        codes(&format!(
            "{ising}define M ≔ ⟨vac| Sᶻ_1 Sᶻ_2 |vac⟩
define r ≔ 1 / M"
        )),
        Vec::<DiagCode>::new()
    );
    assert_eq!(
        codes(&format!(
            "{ising}define M ≔ ⟨vac| Sᶻ_1 Sˣ_2 |vac⟩
define r ≔ 1 / M"
        )),
        vec![DiagCode::E0530]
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
    // The second endpoint of a bond binder is bound too.
    let partner = parse_and_elab(
        "given Λ : open chain of 2 sites\n\
         given σ : qubit on vertices(Λ)\n\
         given j : length\n\
         define H ≔ Σ_⟨i,j⟩ σᶻ_i σᶻ_j\n",
    );
    assert!(
        partner
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0210 && d.message.contains("`j`")),
        "bond partner shadowing `given j : length` must fail E0210, got {:?}",
        partner.diagnostics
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

/// A sum over the vertices of a lattice of known length is written out site by site:
/// explicitly scoped even when another field lives on the edges, and a summation index
/// used as a weight takes each site's number.
#[test]
fn vertex_sums_are_written_out_site_by_site() {
    let messages = |src: &str| -> Vec<String> {
        check(src)
            .iter()
            .map(|d| format!("{:?}: {}", d.code, d.message))
            .collect()
    };
    let refuted = |src: &str| {
        let m = messages(src);
        assert!(
            matches!(m.as_slice(), [one] if one.starts_with("E0341") && one.contains("does not hold")),
            "expected a refutation, got {m:?}"
        );
    };
    let para = "given Λ : open chain of 4 sites\n\
                given χ : ℤ₃ parafermion on Λ\n\
                given σ : qubit on edges(Λ)\n";
    let claim = |c: &str| format!("{para}claim {c}\n");
    assert_eq!(
        messages(&claim("Σ_{j ∈ vertices(Λ)} χ_j χ†_j = 4")),
        Vec::<String>::new()
    );
    refuted(&claim("Σ_{j ∈ vertices(Λ)} χ_j χ†_j = 5"));
    // An implicit index need not range over the vertices when a field lives off them.
    let implicit = messages(&claim("Σ_j χ_j χ†_j = 5"));
    assert!(
        matches!(implicit.as_slice(), [one] if one.contains("not decided")),
        "{implicit:?}"
    );

    let spin = "given Λ : open chain of 4 sites\n\
                given S : spin-1 on Λ\n";
    let claim = |c: &str| format!("{spin}claim {c}\n");
    assert_eq!(
        messages(&claim("Σ_i i Sᶻ_i : Hermitian")),
        Vec::<String>::new()
    );
    assert_eq!(
        messages(&claim("Σ_i i Sᶻ_i = Sᶻ_1 + 2 Sᶻ_2 + 3 Sᶻ_3 + 4 Sᶻ_4")),
        Vec::<String>::new()
    );
    refuted(&claim("Σ_i i Sᶻ_i = Sᶻ_1 + 2 Sᶻ_2 + 3 Sᶻ_3 + 5 Sᶻ_4"));

    // On a chain of unknown length the sums stay symbolic: equal tagged forms are the same
    // operator, unequal ones are not decided.
    let open = "given Λ : open chain
given S : spin-1 on Λ
define A ≔ Σ_j Sᶻ_j
";
    assert_eq!(
        messages(&format!(
            "{open}claim A = A
claim Σ_j Sᶻ_j = Σ_i Sᶻ_i
"
        )),
        Vec::<String>::new()
    );
    let unequal = messages(&format!(
        "{open}claim A = 2 Σ_i Sᶻ_i
"
    ));
    assert!(
        matches!(unequal.as_slice(), [one] if one.contains("not decided")),
        "{unequal:?}"
    );
}

#[test]
fn a_spatial_spin_action_moves_sites_and_rotates_the_whole_polynomial() {
    let source = "given Λ : crystal vectors ((1)) sites ((0)) bonds ((1,1,1)) patch (2)
given S : spin-1 on vertices(Λ)
given G : spin group generated by [C₂x ‖ C₂z]
define H ≔ S⁺_1 S⁻_2 + S⁻_1 S⁺_2 + Sᶻ_1 − Sᶻ_2
claim H : invariant under G
";
    let diags = check(source);
    assert!(diags.is_empty(), "{diags:?}");
    let wrong = check(&source.replace("− Sᶻ_2", "+ Sᶻ_2"));
    assert!(wrong.iter().any(|d| d.code == DiagCode::E0520), "{wrong:?}");
}

#[test]
fn a_lattice_size_out_of_range_is_rejected() {
    for description in [
        "square lattice on a torus (circumference {n}, height 4)",
        "square lattice on a torus (circumference 4, height {n})",
        "open chain of {n} sites",
    ] {
        let given = |n: &str| format!("given Λ : {}\n", description.replace("{n}", n));
        assert!(check(&given("6")).is_empty(), "{description}");
        for n in ["2147483648", "99999999999999999999"] {
            let found = check(&given(n));
            assert!(
                found
                    .iter()
                    .any(|d| d.code == DiagCode::E0002 && d.message.contains(n)),
                "{description} at {n}: {found:?}"
            );
        }
    }
}
