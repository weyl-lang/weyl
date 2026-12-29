//! Frontend dual-layer IR (`HirModule` and `SirModel` / `DeriveGraph`) plus
//! two-pass type-guided `CST → HIR` elaboration and `HIR → SIR` lowering.

pub use weyl_sir::{arena, lattice, sir};
pub mod core_lower;
pub mod elaborate;
pub mod expand_model;
#[cfg(test)]
mod geometry;
pub mod hir;
pub mod lower;
pub mod query;

pub use arena::{Arena, Idx};
pub use elaborate::{
    CondensateVerifier, ElaborateResult, ElaboratedExpansion, ElaborationArtifacts, ExpandOutcome,
    Host, KernelOutcome, ScalingVerifier, elaborate, elaborate_with_host,
};
pub use hir::{
    AnomalyPullback, Arithmetic, BoundaryTermination, CheckDecl, ClaimDecl, ClaimKind, CompIdx,
    CompareDecl, ComparedSector, ConservedSummary, DefineDecl, DiagnosticEvidence, Diagonalization,
    DomainExpr, Equation, EstimateDecl, EstimateMethod, Estimated, ExpandDecl, Expr, ExprId,
    Fallback, FamilyTemplates, FourierDirection, GivenDecl, GivenIdentity, GroupBinding,
    GroupRange, HirModule, InferDecl, IrFieldTerm, Item, ItemId, ModelFamily, ModuloDecl,
    ModuloGenerator, OperatorAnchor, ParamKind, PointValue, ProofSource, Reference, RequireDecl,
    RequireKind, Rival, ScalarExpr, SectorValue, SiteExpr, SolveDecl, SpanMap, StateExpr,
    SupportClass, SymbolInfo, SymbolTable, SymmetryGenKind, SymmetryHom, Term, TheoremClaim,
    TheoremDecl, TheoremParam, TheoremStep, TheoryMorphism, Threshold, TypeTable, UnitsDecl, VarId,
    is_spin_coefficient,
};
pub use lattice::{Extent, IndexError, Lattice, RegionClass, RegionKind, Topology};
pub use lower::{lower_sir_for_expand, lower_to_sir};
pub use query::{DeltaQTable, HamTerm, IncrementalDb, QueryStats, Revision, TypeDb};
pub use sir::{
    BosePower, BoundarySpec, CellModes, ClusterGeometry, ClusterSymmetry,
    CompletedLatticeExpansion, CovariantCouplings, CylinderModel, DeriveGraph,
    EffectiveHamiltonian, FermiSwModel, FermiTerm, Geometry, GroundSpaceCouplings, LocalFactor,
    LocalOp, MixedPoly, MixedWord, NodeId, NodeState, OrbitSpec, ParamPoly, PassNode, ReducedForm,
    SirModel, SpinPower, SpinRotations, SpinSite, SwLattice, SymmetryGenerator, TermTags,
    TermTemplate, TopoData, ValueKind, dump_sir, fermi_poly, fermi_terms, format_fermi_terms,
    mixed_poly, mixed_poly_with_bose_caps, mixed_terms,
};

#[cfg(test)]
mod tests {
    use weyl_syntax::{DiagCode, FileId, parse};

    use super::*;
    use crate::sir::ParamPoly;

    const TORIC_BENCHMARK: &str = include_str!("../../../examples/toric_boundary.weyl");

    #[test]
    fn benchmark_elaborates_and_lowers_to_sir_cleanly() {
        let parsed = parse(TORIC_BENCHMARK, FileId(0));
        assert!(parsed.is_ok());

        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.is_empty(),
            "benchmark should type-check cleanly, got: {:?}",
            elab.diagnostics
        );

        let (sir, graph) = lower_to_sir(&elab.module);
        assert!(
            sir.terms.len() >= 6,
            "expected at least 6 Hamiltonian term templates (A_v, B_p, P_i, X_d, Z_d, Z_h), got {}",
            sir.terms.len()
        );
        assert!(sir.topo.is_some());
        assert!(graph.nodes.len() >= 5);
        assert!(!graph.edges.is_empty());

        let sir_dump = dump_sir(&sir, &graph);
        assert!(sir_dump.contains("SirModel:"));
        assert!(sir_dump.contains("DeriveGraph"));
    }

    #[test]
    fn non_hermitian_anticommuting_product_triggers_e0301() {
        let src = r#"
model bad hermiticity
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given x : small parameter
define V ≔ − x Σ_i σˣ_{d_i} σᶻ_{d_i}
claim V : Hermitian, local
"#;
        let parsed = parse(src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0301),
            "expected E0301, got: {:?}",
            elab.diagnostics
        );
    }

    #[test]
    fn expectation_types_follow_adjoint_parity_and_identity() {
        use weyl_types::{ScalarTy, Ty};
        let src = "given Λ : open chain of 6 sites\ngiven σ : qubit on vertices(Λ)\n\
                 define A ≔ σˣ_1 σᶻ_1\ndefine B ≔ A²\ndefine C ≔ A⁰\n\
                 define P ≔ ⟨B⟩\ndefine Q ≔ ⟨C⟩\ndefine R ≔ ⟨i⟩\n";
        let parsed = parse(src, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let types = &result.module.types.named_types;
        assert_eq!(types["P"].ty, Ty::Scalar(ScalarTy::Real));
        assert_eq!(types["Q"].ty, Ty::Scalar(ScalarTy::Real));
        assert_eq!(types["R"].ty, Ty::Scalar(ScalarTy::Complex));
    }

    #[test]
    fn identity_multiple_does_not_fabricate_parity_on_untyped_qubits() {
        let yang_baxter = "\
given Λ : open chain of 3 sites
given σ : qubit on vertices(Λ)
given u, v : real number
define P ≔ (1 + σˣ_1 σˣ_2 + σʸ_1 σʸ_2 + σᶻ_1 σᶻ_2) / 2
define Q ≔ (1 + σˣ_1 σˣ_3 + σʸ_1 σʸ_3 + σᶻ_1 σᶻ_3) / 2
define R ≔ (1 + σˣ_2 σˣ_3 + σʸ_2 σʸ_3 + σᶻ_2 σᶻ_3) / 2
define A ≔ u + i P
define B ≔ u + v + i Q
define C ≔ v + i R
claim A B C = C B A
";
        assert!(codes(yang_baxter).is_empty(), "{}", messages(yang_baxter));

        let complex_on_untyped = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given 𝒢 : symmetry group with time reversal
define P ≔ (1 + σˣ_1) / 2
define F ≔ (1 + i + (1 − i) σˣ_2) / 2
define B ≔ (P − F P) / 2
claim B = P (1 − F) / 2
claim B : invariant under 𝒢
";
        assert_eq!(codes(complex_on_untyped), [DiagCode::E0520]);

        let declared_even_on_mixed = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given c : dimensionless, 𝒯-even
define F ≔ (1 + i + (1 − i) σˣ_2) / 2
define A ≔ c − F
";
        assert_eq!(codes(declared_even_on_mixed), [DiagCode::E0520]);

        let alias_and_assoc = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given c : dimensionless, 𝒯-odd
define one ≔ 1
define F ≔ (1 + i + (1 − i) σˣ_2) / 2
define A ≔ one − F
define B ≔ (1 + σˣ_1) + c
define C ≔ 1 + (σˣ_1 + c)
";
        assert!(
            codes(alias_and_assoc).is_empty(),
            "{}",
            messages(alias_and_assoc)
        );

        let no_laundering_left = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given e : dimensionless, 𝒯-even
given c : dimensionless, 𝒯-odd
define A ≔ (e + σˣ_1) + c
";
        let no_laundering_right = "\
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given e : dimensionless, 𝒯-even
given c : dimensionless, 𝒯-odd
define A ≔ e + (σˣ_1 + c)
";
        assert_eq!(codes(no_laundering_left), [DiagCode::E0520]);
        assert_eq!(codes(no_laundering_right), [DiagCode::E0520]);

        let spin_breaks_t = "\
given Λ : open chain of 2 sites
given σ : spin-½ on vertices(Λ)
given 𝒢 : symmetry group with time reversal
define two ≔ 2
define A ≔ 1 + σᶻ_1
define B ≔ 2 σᶻ_1
define C ≔ two σᶻ_1
claim A : invariant under 𝒢
claim B : invariant under 𝒢
claim C : invariant under 𝒢
";
        assert_eq!(
            codes(spin_breaks_t),
            [DiagCode::E0520, DiagCode::E0520, DiagCode::E0520]
        );

        let unspecified_coupling = "\
given Λ : open chain of 2 sites
given σ : spin-½ on vertices(Λ)
given h : energy
given J : energy
define H ≔ − h σᶻ_1 − J σˣ_1 σˣ_2
";
        assert!(
            codes(unspecified_coupling).is_empty(),
            "{}",
            messages(unspecified_coupling)
        );

        let cubic = "\
given Λ : cubic lattice (lattice constant a : length)
given t : energy
define ε(k) ≔ − 2 t (cos(k_x a) + cos(k_y a) + cos(k_z a))
claim ε : A₁g of Oh
";
        assert!(codes(cubic).is_empty(), "{}", messages(cubic));
    }

    #[test]
    fn toric_expansion_respects_the_point_and_stabilizer_sector() {
        let shifted = TORIC_BENCHMARK.replacen("at κ₁ = κ₂ = 0", "at κ₁ = 1, κ₂ = 0", 1);
        let parsed = parse(&shifted, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(!result.module.types.named_types["H_eff"].err.epi.is_exact());
        assert!(
            codes(&format!("{shifted}\nrequire H_eff known to O(x²)")).contains(&DiagCode::E0331)
        );
        let excited = TORIC_BENCHMARK.replace("equals +1", "equals −1");
        assert!(codes(&excited).contains(&DiagCode::E0320));
    }

    #[test]
    fn continuous_real_j_in_pcut_triggers_e0412() {
        let src = r#"
model bad pcut coupling
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given J : real number
given x : small parameter
define A_v ≔ ∏_{l ∋ v} σˣ_l for v ∈ vertices(Λ)
define P_i ≔ σᶻ_{d_i} σᶻ_{h_i} σᶻ_{d_{i+1}} for i ∈ cells(∂Λ)
define H₀ ≔ − J Σ_v A_v − Σ_i P_i
define V ≔ − x Σ_i σˣ_{d_i}
define H ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵)
"#;
        let parsed = parse(src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0412),
            "expected E0412, got: {:?}",
            elab.diagnostics
        );
    }

    #[test]
    fn non_commuting_h0_in_pcut_triggers_e0413() {
        let src = r#"
model bad pcut noncommuting
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given J : positive integer
given x : small parameter
define P_i ≔ σᶻ_{d_i} σᶻ_{h_i} σᶻ_{d_{i+1}} for i ∈ cells(∂Λ)
define H₀ ≔ − Σ_i P_i − Σ_i σˣ_{d_i}
define H ≔ H₀
expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵)
"#;
        let parsed = parse(src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0413),
            "expected E0413, got: {:?}",
            elab.diagnostics
        );
    }

    fn codes(src: &str) -> Vec<DiagCode> {
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "variant should parse");
        elaborate(&parsed.syntax(), FileId(0))
            .diagnostics
            .iter()
            .map(|d| d.code)
            .collect()
    }

    const ALTERMAGNET: &str = include_str!("../../../examples/altermagnet_selection.weyl");

    #[test]
    fn diagonal_hamiltonian_gives_both_bands_and_zero_net_spin() {
        let src = format!("{ALTERMAGNET}claim E_↑(k) = ε(k) + J(k)\nclaim E_↓(k) = ε(k) − J(k)\n");
        let parsed = parse(&src, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.module.types.named_types["Mᶻ"].ty.is_scalar_zero());

        let rescaled = src
            .replace("σ J(k)", "3 σ J(k)")
            .replace("= 2 J(k)", "= 6 J(k)")
            .replace("= ε(k) + J(k)", "= ε(k) + 3 J(k)")
            .replace("= ε(k) − J(k)", "= ε(k) − 3 J(k)");
        assert!(codes(&rescaled).is_empty());
    }

    /// The derivation depends on the declarations, not on the names chosen for them.
    #[test]
    fn band_derivation_is_independent_of_identifier_names() {
        let renamed = ALTERMAGNET
            .replace(
                "c_{kσ} : fermion, k ∈ BZ(Λ), σ ∈ {↑, ↓}",
                "d_{qs} : fermion, q ∈ BZ(Λ), s ∈ {↑, ↓}",
            )
            .replace(
                "Σ_k Σ_σ (ε(k) + σ J(k)) c†_{kσ} c_{kσ}",
                "Σ_p Σ_r (ε(p) + r J(p)) d†_{pr} d_{pr}",
            )
            .replace(
                "Σ_k ⟨c†_{k↑} c_{k↑} − c†_{k↓} c_{k↓}⟩",
                "Σ_p ⟨d†_{p↑} d_{p↑} − d†_{p↓} d_{p↓}⟩",
            )
            .replace("E_σ(k) ≔", "ω_τ(k) ≔")
            .replace("E_↑(k) − E_↓(k)", "ω_↑(k) − ω_↓(k)")
            .replace("define H ", "define K ")
            .replace("claim  H :", "claim  K :")
            .replace("dispersion of H", "dispersion of K")
            .replace("state of H", "state of K")
            .replace("(k)", "(q)")
            .replace("k_x", "q_x")
            .replace("k_y", "q_y");
        assert!(
            !renamed.contains("c_{k") && !renamed.contains("E_") && !renamed.contains("(k)"),
            "{renamed}"
        );
        let parsed = parse(&renamed, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.module.types.named_types["Mᶻ"].ty.is_scalar_zero());
        assert!(result.module.band_structures["K"].conserves_spin_z());
    }

    /// A spin-flip term couples ↑ and ↓: `Sᶻ` is broken and the bands are no longer exact.
    #[test]
    fn spin_mixing_breaks_sz_and_exact_bands() {
        let src = ALTERMAGNET.replace(
            "c†_{kσ} c_{kσ}",
            "c†_{kσ} c_{kσ} + Σ_k t (c†_{k↑} c_{k↓} + c†_{k↓} c_{k↑})",
        );
        let found = codes(&src);
        assert!(found.contains(&DiagCode::E0320), "{found:?}");
        assert!(found.contains(&DiagCode::E0101), "{found:?}");
        let parsed = parse(&src, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        let bands = &result.module.band_structures["H"];
        assert!(bands.hermitian() && !bands.conserves_spin_z());
        assert_eq!(bands.block(0), [0, 1]);
    }

    #[test]
    fn incorrect_band_splitting_is_rejected() {
        let src = ALTERMAGNET.replace("claim  Δ(k) = 2 J(k)", "claim  Δ(k) = J(k)");
        assert_eq!(codes(&src), [DiagCode::E0341]);
    }

    #[test]
    fn spin_even_exchange_harmonic_breaks_the_combined_rotation() {
        let (model, _) = ALTERMAGNET.split_once("claim  H").unwrap();
        let src = format!(
            "{}claim H : invariant under 𝒢\n",
            model.replace("cos(k_x a) − cos(k_y a)", "cos(k_x a) + cos(k_y a)")
        );
        assert_eq!(codes(&src), [DiagCode::E0520]);
    }

    #[test]
    fn removing_the_spin_flip_allows_net_magnetization() {
        let src = ALTERMAGNET.replace("[C₂⊥ ‖ C₄z],", "");
        assert_eq!(codes(&src), [DiagCode::E0530]);
    }

    #[test]
    fn band_and_expectation_claims_require_their_physical_premises() {
        assert!(
            codes(&ALTERMAGNET.replace("c†_{kσ} c_{kσ}", "c†_{k↑} c_{k↓}"))
                .contains(&DiagCode::E0320)
        );
        assert!(codes(&ALTERMAGNET.replace(" − c†_{k↓}", " + c†_{k↓}")).contains(&DiagCode::E0530));
        assert!(codes(&ALTERMAGNET.replace("cos(k_x a)", "cos(k_x)")).contains(&DiagCode::E0510));
    }

    /// The altermagnet with extra source lines after it.
    fn altermagnet_with(extra: &str) -> String {
        format!("{ALTERMAGNET}{extra}\n")
    }

    #[test]
    fn tensor_selection_rules_take_braces_rationals_and_a_right_side() {
        for ok in [
            "claim  σ_{[xy]} = 0",
            "claim  1/2 σ_[xy] = 0",
            "claim  σ_xx = σ_yy",
        ] {
            let src = altermagnet_with(ok);
            assert!(codes(&src).is_empty(), "{ok}: {}", messages(&src));
        }
        assert_eq!(
            codes(&altermagnet_with("claim  σ_xx = 2σ_yy")),
            [DiagCode::E0530]
        );
        assert_eq!(
            codes(&altermagnet_with("claim  σˢ_xx = σˢ_yy")),
            [DiagCode::E0530]
        );
        // A rule that names a declared tensor but does not parse is an error, not unhandled.
        let malformed = altermagnet_with("claim  σ_[x] = 0");
        assert_eq!(codes(&malformed), [DiagCode::E0530]);
        assert!(messages(&malformed).contains("not well formed"));
    }

    /// The T-even part of the spin conductivity is forbidden its d-wave component; the
    /// T-odd part carries it.
    #[test]
    fn response_parts_are_selected_separately() {
        assert_eq!(
            codes(&ALTERMAGNET.replace("T-even part", "T-odd part")),
            [DiagCode::E0530]
        );
    }

    #[test]
    fn perpendicular_spin_axis_needs_the_continuous_rotations() {
        let src = ALTERMAGNET
            .replace("[𝒯_s C₂⊥ ‖ 𝒯_r],", "[𝒯_s C₂⊥ ‖ 𝒯_r]")
            .replace("           spin rotations about z\n", "");
        let found = messages(&src);
        assert!(
            found.contains("twofold spin axis perpendicular to z"),
            "{found}"
        );
    }

    #[test]
    fn momentum_weighted_expectations_are_decided_only_inside_the_bracket() {
        // A d-wave weight survives the group average: not the magnetization.
        let inside = altermagnet_with(
            "define Q ≔ Σ_k ⟨(cos(k_x a) − cos(k_y a)) (c†_{k↑} c_{k↑} − c†_{k↓} c_{k↓})⟩\n\
             claim  Q = 0",
        );
        assert_eq!(codes(&inside), [DiagCode::E0530]);
        // An odd weight on the charge density is averaged away by inversion.
        let odd = altermagnet_with(
            "define P ≔ Σ_k ⟨sin(k_x a) (c†_{k↑} c_{k↑} + c†_{k↓} c_{k↓})⟩\nclaim  P = 0",
        );
        assert!(codes(&odd).is_empty(), "{}", messages(&odd));
        // Outside the bracket no form decides it, and it is not accepted.
        let outside =
            altermagnet_with("define Q ≔ Σ_k J(k) ⟨c†_{k↑} c_{k↑} − c†_{k↓} c_{k↓}⟩\nclaim  Q = 0");
        assert_eq!(codes(&outside), [DiagCode::E0342]);
    }

    #[test]
    fn nodes_on_the_zone_boundary() {
        let src = altermagnet_with(
            "define S(k) ≔ sin(k_x a)\n\
             claim  S(k) = 0  on  k_x = π/a\n\
             claim  S(k) = 0  on  k_x = −π",
        );
        assert!(codes(&src).is_empty(), "{}", messages(&src));
        let interior = altermagnet_with("define S(k) ≔ sin(k_x a)\nclaim  S(k) = 0  on  k_x = π/2");
        assert_eq!(codes(&interior), [DiagCode::E0530]);
    }

    #[test]
    fn hexagonal_claims_name_lattice_components() {
        let model = |f: &str| {
            format!(
                "given  Λ : triangular lattice (lattice constant a : length)\n\
                 given  c_{{kσ}} : fermion, k ∈ BZ(Λ), σ ∈ {{↑, ↓}}\n\
                 define f(k) ≔ {f}\n\
                 claim  f : A1g of 6/mmm\n"
            )
        };
        for f in [
            "cos(k_1 a) + cos(k_2 a) + cos(k_1 a + k_2 a)",
            "cos(k₁ a) + cos(k₂ a) + cos(k₁ a + k₂ a)",
        ] {
            let src = model(f);
            assert!(codes(&src).is_empty(), "{f}: {}", messages(&src));
        }
        assert_eq!(
            codes(&model("cos(k_1 a) + cos(k_2 a) + cos(k_1 a − k_2 a)")),
            [DiagCode::E0520]
        );
        // A Cartesian `k_y` is not `k·a₂`: refused rather than read as one.
        let cartesian = model("cos(k_x a) + cos(k_y a) + cos(k_x a + k_y a)");
        assert_eq!(codes(&cartesian), [DiagCode::E0520]);
        assert!(messages(&cartesian).contains("Cartesian `k_y`"));
    }

    const HUBBARD: &str = include_str!("../../../examples/hubbard_dimer_sw.weyl");

    /// The Hubbard dimer's declarations, without its claims, followed by `extra`.
    fn hubbard_with(extra: &str) -> String {
        let (head, _) = HUBBARD.split_once("define H₀").unwrap();
        format!("{head}{extra}\n")
    }

    #[test]
    fn equivalent_hopping_denominators_consume_the_same_orders() {
        let source = format!(
            "{HUBBARD}\ndefine q ≔ t²\ndefine A ≔ H_eff / q\ndefine B ≔ H_eff / (t * t)\ndefine C ≔ H_eff / t²\n"
        );
        let parsed = parse(&source, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        for name in ["A", "B", "C"] {
            let err = &result.module.types.named_types[name].err;
            assert_eq!(err.trunc.total_order(), Some(3), "{name} {err}");
        }
    }

    #[test]
    fn local_claims_use_the_declared_boundary() {
        let source = |geometry: &str| {
            format!(
                "given Λ : {geometry} of 10 sites\ngiven S : spin-1 on vertices(Λ)\nclaim Sᶻ_1 Sᶻ_10 : Hermitian, local\n"
            )
        };
        assert_eq!(codes(&source("open chain")), [DiagCode::E0303]);
        assert!(codes(&source("ring")).is_empty());
    }

    /// An operator the exact cluster check cannot normalize is not decided by the coarse
    /// check that ignores the spin structure.
    #[test]
    fn an_undecided_cluster_invariance_is_not_accepted() {
        let src = hubbard_with("define X ≔ c↑†_1 c↑_1 / t\nclaim X : invariant under 𝒮");
        assert!(codes(&src).contains(&DiagCode::E0342), "{}", messages(&src));
    }

    /// A Hermitian claim that fails does not make its target the model Hamiltonian.
    #[test]
    fn a_failed_hermitian_claim_names_no_hamiltonian() {
        let src = hubbard_with("define H ≔ c↑†_1 c↑_2\nclaim H : Hermitian");
        let parsed = parse(&src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.iter().any(|d| d.code == DiagCode::E0301));
        assert_eq!(elab.module.hamiltonian, None);
    }

    /// A defined subscripted name is claimed by its name, whether or not its type is known.
    #[test]
    fn a_defined_subscripted_name_is_claimed_by_name() {
        let src = hubbard_with("define B₀ ≔ B₀\nclaim B₀ : Hermitian");
        let found = messages(&src);
        assert!(!found.contains("define the operator"), "{found}");
        assert!(!found.contains("is not defined"), "{found}");
    }

    /// Superselection forces a fermion-odd expectation to zero in every state, with or
    /// without a verified symmetry and with or without the bra and ket written out.
    #[test]
    fn superselection_zeroes_odd_expectations_without_a_group() {
        let head = "given Λ : open chain of 2 sites\ngiven c : fermion on vertices(Λ)\n";
        for m in ["⟨c_1⟩", "⟨vac| c_1 |vac⟩"] {
            let src = format!("{head}define M ≔ {m}\ndefine r ≔ 1 / M\n");
            assert_eq!(codes(&src), [DiagCode::E0530], "{m}: {}", messages(&src));
        }
        let even = format!("{head}define M ≔ ⟨c†_1 c_1⟩\ndefine r ≔ 1 / M\n");
        assert!(codes(&even).is_empty(), "{}", messages(&even));
    }

    /// A definition used twice by each next one is expanded once, not `2ⁿ` times.
    #[test]
    fn shared_definitions_are_expanded_once() {
        let mut src = String::from(
            "given Λ : open chain of 4 sites\ngiven σ : qubit on vertices(Λ)\n\
             define A₀ ≔ σᶻ_1 + σˣ_2\n",
        );
        for n in 1..40 {
            src.push_str(&format!("define A{n} ≔ A{} + A{}\n", n - 1, n - 1));
        }
        src.push_str("define H ≔ A39\nclaim H : Hermitian\n");
        let start = std::time::Instant::now();
        let _ = codes(&src);
        assert!(start.elapsed() < std::time::Duration::from_secs(20));
    }

    fn messages(src: &str) -> String {
        let parsed = parse(src, FileId(0));
        format!("{:?}", elaborate(&parsed.syntax(), FileId(0)).diagnostics)
    }

    #[test]
    fn a_scalar_summand_enters_an_operator_sum_as_a_multiple_of_the_identity() {
        let pauli = |body: &str| {
            let src = format!(
                "given Λ : square lattice on a cylinder (circumference L, height W)\n\
                 given σ : qubit on edges(Λ)\n\
                 define T ≔ {body} for v ∈ vertices(Λ)\n"
            );
            let parsed = parse(&src, FileId(0));
            let elab = elaborate(&parsed.syntax(), FileId(0));
            assert_eq!(elab.diagnostics, [], "{body}");
            let module = elab.module;
            let body = module
                .items
                .iter()
                .find_map(|(_, item)| match item {
                    Item::Define(d) if d.name == "T" => Some(d.body),
                    _ => None,
                })
                .unwrap();
            let op = module.types.get_expr(body).unwrap().ty.as_op().unwrap();
            let op = module.interner.get_op(op).clone();
            (op.reps.pauli.elems().count(), op.herm)
        };
        assert_eq!(pauli("∏_{l ∋ v} σˣ_l"), (1, weyl_types::Herm::Herm));
        assert_eq!(pauli("∏_{l ∋ v} σˣ_l + 1"), (2, weyl_types::Herm::Herm));
        assert_eq!(pauli("1 + ∏_{l ∋ v} σˣ_l"), (2, weyl_types::Herm::Herm));
    }

    #[test]
    fn a_property_claim_on_an_expression_is_checked_by_the_expression() {
        let head = "given Λ : open chain of 4 sites\ngiven S : spin-1 on vertices(Λ)\n\
                    given c : fermion on vertices(Λ)\n\
                    given 𝒢 : symmetry group with inversion, time reversal\n\
                    define H ≔ Σ_i Sᶻ_i Sᶻ_{i+1}\nclaim H : Hermitian\n";
        let with = |claim: &str| format!("{head}{claim}\n");
        // Hermitian expressions are accepted, on their normal form.
        assert_eq!(codes(&with("claim Σ_i Sᶻ_i : Hermitian")), []);
        assert_eq!(codes(&with("claim Sᶻ_0 Sᶻ_1 : Hermitian, local")), []);
        // A ladder sum is not Hermitian; a single fermion mode is neither that nor even.
        assert_eq!(
            codes(&with("claim Σ_i S⁺_i : Hermitian")),
            [DiagCode::E0301]
        );
        assert_eq!(
            codes(&with("claim c_0 : Hamiltonian")),
            [DiagCode::E0301, DiagCode::E0305]
        );
        // Subscripted names nothing defines are undefined names, whatever is claimed.
        for claim in [
            "claim Missing₀ : Hermitian",
            "claim Missing_eff : exact",
            "claim Missing : invariant under 𝒢",
            "claim Missing_eff : invariant under 𝒢",
        ] {
            assert_eq!(codes(&with(claim)), [DiagCode::E0101], "{claim}");
        }
        // Neither an expression nor an undefined name displaces the Hamiltonian.
        for claim in ["claim Σ_i Sᶻ_i : Hermitian", "claim Missing₀ : Hermitian"] {
            let src = with(claim);
            let parsed = parse(&src, FileId(0));
            let elab = elaborate(&parsed.syntax(), FileId(0));
            assert_eq!(elab.module.hamiltonian.as_deref(), Some("H"), "{claim}");
        }
    }

    #[test]
    fn a_property_claim_on_an_undefined_name_is_an_error() {
        let src =
            "given Λ : open chain of 4 sites\ngiven σ : qubit on Λ\nclaim Missing : Hermitian\n";
        assert_eq!(codes(src), [DiagCode::E0101]);
        assert!(messages(src).contains("`Missing` is not defined"));
        // Nor does it displace the Hamiltonian already claimed.
        let src = "given Λ : open chain of 4 sites\ngiven σ : qubit on Λ\n\
                   define H ≔ Σ_i σᶻ_i σᶻ_{i+1}\nclaim H : Hermitian\nclaim Missing : Hermitian\n";
        let parsed = parse(src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert_eq!(elab.module.hamiltonian.as_deref(), Some("H"));
    }

    #[test]
    fn a_property_claim_on_a_declared_or_defined_name_is_not_undefined() {
        let head = "given Λ : open chain of 4 sites\ngiven σ : qubit on Λ\n\
                    given g : real number\n";
        // The imaginary unit and a declared parameter are scalars, not undefined names.
        for claim in ["claim i : Hermitian", "claim g : Hermitian, local"] {
            let src = format!("{head}{claim}\n");
            let msgs = messages(&src);
            assert!(!msgs.contains("is not defined"), "{claim}: {msgs}");
            assert!(msgs.contains("is not an operator"), "{claim}: {msgs}");
        }
        // A defined name with errors in its definition is claimed by its name: only the
        // definition is reported.
        let src = format!("{head}define B ≔ σᶻ_{{0}}_{{0}}\nclaim B : Hermitian\n");
        assert_eq!(codes(&src), [DiagCode::E0201], "{}", messages(&src));
    }

    #[test]
    fn an_equation_without_a_right_hand_side_is_not_read_as_zero() {
        let src =
            "given Λ : open chain of 4 sites\ngiven σ : qubit on Λ\ndefine A ≔ σᶻ_0\nclaim A =\n";
        let parsed = parse(src, FileId(0));
        let mut all: Vec<DiagCode> = parsed.diagnostics.iter().map(|d| d.code).collect();
        all.extend(
            elaborate(&parsed.syntax(), FileId(0))
                .diagnostics
                .iter()
                .map(|d| d.code),
        );
        assert_eq!(all, [DiagCode::E0002]);
    }

    /// The benchmark with one piece of source text replaced.
    fn variant(from: &str, to: &str) -> String {
        assert!(
            TORIC_BENCHMARK.contains(from),
            "benchmark no longer contains `{from}`"
        );
        TORIC_BENCHMARK.replacen(from, to, 1)
    }

    #[test]
    fn reject_substitution_of_methods_and_reference_points() {
        let source = TORIC_BENCHMARK
            .replace("pCUT of", "pCTU of")
            .replace("by dlog-Padé", "by Borel")
            .replace(
                "free fermions at κ₁ = κ₂ = 0",
                "free fermions at κ₁ = 1/10, κ₂ = 0",
            );
        let unknown: Vec<String> = parse(&source, FileId(0))
            .diagnostics
            .iter()
            .map(|d| d.message.clone())
            .collect();
        assert_eq!(
            unknown,
            [
                "this is not a known `expand` statement",
                "this is not a known `estimate` statement"
            ]
        );
        let errors = messages(&source);
        assert!(errors.contains("zero auxiliary couplings"), "{errors}");
    }

    #[test]
    fn benchmark_derives_condensates_and_conserved_set() {
        let parsed = parse(TORIC_BENCHMARK, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);

        let names = |b: &str| -> Vec<String> {
            elab.module
                .condensates
                .iter()
                .find(|(name, _)| name == b)
                .map(|(_, anyons)| anyons.iter().map(|a| a.to_string()).collect())
                .unwrap_or_default()
        };
        assert_eq!(names("∂Λ"), ["1", "e"]);
        assert_eq!(names("∂top"), ["1", "m"]);

        // Cons(H): κ terms break A_v on the boundary row only, x breaks P_i, B_p survives.
        let cons = |fam: &str| {
            elab.module
                .conserved
                .iter()
                .find(|c| c.hamiltonian == "H" && c.family == fam)
                .unwrap_or_else(|| panic!("no Cons(H) entry for {fam}"))
        };
        assert_eq!(cons("A_v").broken_rows, [0]);
        assert_eq!(cons("A_v").conserved_rows, [1, 2, 3]);
        assert!(cons("B_p").broken_rows.is_empty());
        assert_eq!(cons("P_i").broken_rows, [0]);
        // Every term has a known grade, so no row is left undecided.
        assert!(
            ["A_v", "B_p", "P_i"]
                .iter()
                .all(|f| cons(f).undecided_rows.is_empty())
        );
    }

    #[test]
    fn generators_carry_synthesized_syndrome_charge() {
        let parsed = parse(TORIC_BENCHMARK, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let m = &elab.module;
        let mut seen_e = false;
        let mut seen_m_pair = false;
        for (id, expr) in m.exprs.iter() {
            let Expr::Gen { .. } = expr else { continue };
            let Some(op) = elaborate::get_op_ty(m, id) else {
                continue;
            };
            let weyl_types::ChargeSet::Single(charge) = &op.reps.anyon else {
                continue;
            };
            let label = &op.supp.sites[0].1;
            let fams: Vec<&str> = charge
                .terms
                .iter()
                .map(|(p, _)| p.split('@').next().unwrap())
                .collect();
            // σᶻ on a dangling edge flips exactly one A_v; σˣ there flips two P_i.
            if label == "d" && fams == ["A_v"] {
                seen_e = true;
            }
            if label == "d" && fams == ["P_i", "P_i"] {
                seen_m_pair = true;
            }
        }
        assert!(
            seen_e && seen_m_pair,
            "generator types should carry syndrome charges"
        );
    }

    #[test]
    fn wrong_boundary_condensation_triggers_e0311() {
        // Each boundary's condensate is derived, so swapping the two claims is rejected.
        let swapped_bottom = variant("claim  ∂Λ condenses {1, e}", "claim  ∂Λ condenses {1, m}");
        assert!(
            codes(&swapped_bottom).contains(&DiagCode::E0311),
            "{}",
            messages(&swapped_bottom)
        );
        let swapped_top = variant(
            "claim  ∂top condenses {1, m}",
            "claim  ∂top condenses {1, e}",
        );
        assert!(
            codes(&swapped_top).contains(&DiagCode::E0311),
            "{}",
            messages(&swapped_top)
        );
        let non_lagrangian = variant("claim  ∂Λ condenses {1, e}", "claim  ∂Λ condenses {1, f}");
        assert!(codes(&non_lagrangian).contains(&DiagCode::E0360));
    }

    #[test]
    fn condensation_follows_the_hamiltonian_not_the_geometry() {
        // Without P_i the same rough geometry has no gapped boundary fixed point.
        let no_p = variant("− J Σ_p B_p − Σ_i P_i", "− J Σ_p B_p");
        assert!(
            codes(&no_p).contains(&DiagCode::E0360),
            "{}",
            messages(&no_p)
        );

        // Replacing P_i by σˣ on the dangling edges makes the same boundary condense m.
        let strong_x = TORIC_BENCHMARK
            .replacen("− J Σ_p B_p − Σ_i P_i", "− J Σ_p B_p − Σ_i σˣ_{d_i}", 1)
            .replacen("define V  ≔ − x Σ_i σˣ_{d_i} − κ₁", "define V  ≔ − κ₁", 1)
            .replacen(
                "claim  ∂Λ condenses {1, e}",
                "claim  ∂Λ condenses {1, m}",
                1,
            );
        let parsed = parse(&strong_x, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.module
                .condensates
                .iter()
                .any(|(b, a)| b == "∂Λ" && a.as_slice() == ["1", "m"]),
            "strong-x boundary should condense m: {:?}",
            elab.diagnostics
        );
        // …and σᶻ_{d_i} now leaves an e that this boundary does not absorb.
        assert!(elab.diagnostics.iter().any(|d| d.code == DiagCode::E0311));
    }

    #[test]
    fn condensation_follows_the_parameter_point() {
        // At x ≠ 0 the σˣ term is present and does not commute with P_i.
        let off_point = variant(
            "claim  ∂Λ condenses {1, e}   at x = 0, κ₁ = 0, κ₂ = 0",
            "claim  ∂Λ condenses {1, e}   at x = 1, κ₁ = 0, κ₂ = 0",
        );
        let msgs = messages(&off_point);
        assert!(codes(&off_point).contains(&DiagCode::E0311), "{msgs}");
        assert!(msgs.contains("do not commute"), "{msgs}");

        // A point that leaves a parameter free does not specify a fixed point.
        let unpinned = variant(
            "claim  ∂Λ condenses {1, e}   at x = 0, κ₁ = 0, κ₂ = 0",
            "claim  ∂Λ condenses {1, e}   at x = 0",
        );
        let msgs = messages(&unpinned);
        assert!(codes(&unpinned).contains(&DiagCode::E0311), "{msgs}");
        assert!(msgs.contains("does not fix"), "{msgs}");
    }

    #[test]
    fn undeclared_boundary_cannot_claim_condensation() {
        let src = variant(
            "claim  ∂top condenses {1, m}",
            "claim  ∂side condenses {1, m}",
        );
        let msgs = messages(&src);
        assert!(codes(&src).contains(&DiagCode::E0311), "{msgs}");
        assert!(msgs.contains("not a declared boundary"), "{msgs}");
    }

    #[test]
    fn boundary_charge_needs_a_proven_condensate() {
        // κ₁ σᶻ_{d_i} leaves a single e; without the ∂Λ claim nothing absorbs it.
        let src = variant(
            "claim  ∂Λ condenses {1, e}   at x = 0, κ₁ = 0, κ₂ = 0\n",
            "",
        );
        let msgs = messages(&src);
        assert!(codes(&src).contains(&DiagCode::E0311), "{msgs}");
        assert!(msgs.contains("no condensation is proven"), "{msgs}");
    }

    #[test]
    fn conserves_claim_is_checked_against_cons_h() {
        let ok = variant(
            "claim  H : Hermitian, local",
            "claim  H : Hermitian, local\nclaim  H conserves B_p",
        );
        assert!(codes(&ok).is_empty(), "{}", messages(&ok));

        let broken = variant(
            "claim  H : Hermitian, local",
            "claim  H : Hermitian, local\nclaim  H conserves A_v, B_p",
        );
        let msgs = messages(&broken);
        assert_eq!(codes(&broken), [DiagCode::E0320], "{msgs}");
        assert!(msgs.contains("A_v"), "{msgs}");
    }

    #[test]
    fn unbound_repeated_index_triggers_e0210() {
        let src = variant(
            "define V  ≔ − x Σ_i σˣ_{d_i} − κ₁ Σ_i σᶻ_{d_i} − κ₂ Σ_i σᶻ_{h_i}",
            "define V  ≔ − x σˣ_{d_j} σˣ_{h_j} − κ₁ Σ_i σᶻ_{d_i} − κ₂ Σ_i σᶻ_{h_i}",
        );
        let msgs = messages(&src);
        assert!(codes(&src).contains(&DiagCode::E0210), "{msgs}");
        assert!(msgs.contains("index `j`"), "{msgs}");
    }

    #[test]
    fn index_and_geometry_violations_trigger_e0201() {
        // A site index that is not a sublattice cannot be placed on the lattice.
        let unplaced = variant("− κ₂ Σ_i σᶻ_{h_i}", "− κ₂ Σ_i σᶻ_{q_i}");
        assert!(
            codes(&unplaced).contains(&DiagCode::E0201),
            "{}",
            messages(&unplaced)
        );

        // Dangling edges exist on the bottom row only: summing them over the top is rejected.
        let crossing = variant(
            "define H₀ ≔",
            "define T_i ≔ σᶻ_{d_i} for i ∈ cells(∂top)\ndefine H₀ ≔",
        )
        .replacen("− κ₁ Σ_i σᶻ_{d_i}", "− κ₁ Σ_i T_i", 1);
        assert!(
            codes(&crossing).contains(&DiagCode::E0201),
            "{}",
            messages(&crossing)
        );

        // A fixed circumference below twice the support radius makes templates self-overlap.
        let tiny = variant("circumference L", "circumference 1");
        let msgs = messages(&tiny);
        assert!(codes(&tiny).contains(&DiagCode::E0201), "{msgs}");
        assert!(msgs.contains("overlaps itself"), "{msgs}");
    }

    const B6_PRELUDE: &str = "model strict indices\n\
units ℏ = 1\n\
given Λ : square lattice on a cylinder (circumference L, height W)\n\
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i\n\
given σ : spin-½ on edges(Λ)\n\
given t, u : energy\n\
given τ : time\n\
given a : length\n\
given E : polar vector, 𝒯-even, 𝒫-odd\n\
given B : axial vector, 𝒯-odd, 𝒫-even\n\
given 𝒢 : symmetry group with inversion, time reversal\n";

    fn b6(body: &str) -> String {
        format!("{B6_PRELUDE}{body}\n")
    }

    #[test]
    fn dimensions_and_units_are_checked_with_e0510() {
        let annotated = b6("define s ≔ t + 1 / τ").replace("ℏ = 1", "ℏ = 1 -- natural units");
        assert!(codes(&annotated).is_empty());
        assert_eq!(
            codes(&annotated.replace("ℏ = 1", "ℏ = 2")),
            [DiagCode::E0101, DiagCode::E0510]
        );
        assert!(codes(&b6("define s ≔ t + u")).is_empty());
        assert!(codes(&b6("define s ≔ t + a")).contains(&DiagCode::E0510));
        // With ℏ = 1 an inverse time is an energy.
        assert!(
            codes(&b6("define s ≔ t + 1 / τ")).is_empty(),
            "{}",
            messages(&b6("define s ≔ t + 1 / τ"))
        );
        // Transcendental arguments must be dimensionless.
        assert!(codes(&b6("define c ≔ cos(a)")).contains(&DiagCode::E0510));
        assert!(
            codes(&b6("define c ≔ cos(t τ)")).is_empty(),
            "{}",
            messages(&b6("define c ≔ cos(t τ)"))
        );
        // Hamiltonian terms of different dimension cannot be added.
        let mixed = b6("define H ≔ − t Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}} − a Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}");
        assert!(
            codes(&mixed).contains(&DiagCode::E0510),
            "{}",
            messages(&mixed)
        );
    }

    #[test]
    fn polar_and_axial_vectors_do_not_mix_e0521() {
        assert!(codes(&b6("define w ≔ E + B")).contains(&DiagCode::E0521));
        assert!(codes(&b6("define w ≔ B + B")).is_empty());
        assert!(codes(&b6("define c ≔ exp(E)")).contains(&DiagCode::E0521));
    }

    #[test]
    fn symmetry_breaking_terms_trigger_e0520_and_selection_gives_zero() {
        // A single spin is 𝒯-odd: a Zeeman term breaks the declared time reversal.
        let zeeman = b6("define H ≔ − Σ_i σᶻ_{h_i}\nclaim H : invariant under 𝒢");
        assert!(
            codes(&zeeman).contains(&DiagCode::E0520),
            "{}",
            messages(&zeeman)
        );

        // An exchange term is invariant; a field coupled to the spin is too (odd × odd).
        let ising = b6("define H ≔ − Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}\nclaim H : invariant under 𝒢");
        assert!(codes(&ising).is_empty(), "{}", messages(&ising));

        // T-Select: ⟨σᶻ⟩ is forbidden in the invariant state, so dividing by it is E0530.
        let select = b6("define H ≔ − Σ_i σᶻ_{h_i} σᶻ_{h_{i+1}}\n\
claim H : invariant under 𝒢\n\
define M ≔ ⟨vac| σᶻ_{h_i} |vac⟩\n\
define r ≔ 1 / M");
        assert_eq!(codes(&select), [DiagCode::E0530], "{}", messages(&select));
        // Without a verified symmetry nothing is forbidden.
        let unverified = b6("define M ≔ ⟨vac| σᶻ_{h_i} |vac⟩\ndefine r ≔ 1 / M");
        assert!(codes(&unverified).is_empty(), "{}", messages(&unverified));
    }

    #[test]
    fn the_derive_graph_does_not_depend_on_the_name_of_an_expansion() {
        let shape = |source: &str| {
            let parsed = parse(source, FileId(0));
            let elab = elaborate(&parsed.syntax(), FileId(0));
            assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
            let (_, graph) = lower_to_sir(&elab.module);
            let passes: Vec<_> = graph
                .nodes
                .iter()
                .map(|(id, n)| (id, n.pass.to_string()))
                .collect();
            (passes, graph.edges)
        };
        let (passes, edges) = shape(TORIC_BENCHMARK);
        let renamed = shape(&TORIC_BENCHMARK.replace("H_eff", "K"));
        assert_eq!(renamed, (passes.clone(), edges.clone()));
        let node = |pass: &str| passes.iter().find(|(_, p)| p == pass).unwrap().0;
        let (evaluation, estimate) = (node("cluster.eval"), node("series.dlog_pade"));
        assert!(edges.contains(&(evaluation, estimate, ValueKind::Series)));
    }

    #[test]
    fn require_gates_are_checked_statically_and_lowered_to_the_derive_graph() {
        let ok = format!(
            "{TORIC_BENCHMARK}\nrequire Δ known to O(x¹¹)\nrequire uncertainty of x_c < 10⁻³ otherwise expand to higher order\n"
        );
        let parsed = parse(&ok, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
        let (_, graph) = lower_to_sir(&elab.module);
        let passes: Vec<&str> = graph.nodes.iter().map(|(_, n)| n.pass.as_str()).collect();
        assert!(passes.contains(&"gate.truncation"));
        assert!(passes.contains(&"gate.uncertainty"));
        assert!(passes.contains(&"gate.fallback"));
        assert!(
            graph
                .edges
                .iter()
                .any(|(_, _, k)| *k == ValueKind::Fallback)
        );

        // Asking for more orders than the expansion keeps fails at compile time.
        let too_far = format!("{TORIC_BENCHMARK}\nrequire Δ known to O(x²⁰)\n");
        assert_eq!(codes(&too_far), [DiagCode::E0331], "{}", messages(&too_far));
        // An exact quantity has no uncertainty to gate on.
        let exact = format!("{TORIC_BENCHMARK}\nrequire uncertainty of E_bulk < 10⁻³\n");
        assert_eq!(codes(&exact), [DiagCode::E0331], "{}", messages(&exact));
        // An extrapolated quantity has no formal truncation order.
        let epi = format!("{TORIC_BENCHMARK}\nrequire x_c known to O(x¹¹)\n");
        assert_eq!(codes(&epi), [DiagCode::E0331], "{}", messages(&epi));
    }

    #[test]
    fn a_point_is_spelled_one_way_whatever_the_order_of_its_assignments() {
        use crate::hir::PointValue;
        let q = |n, d| PointValue::Exact(weyl_num::Rational::new_i64(n, d).unwrap());
        let point = |clause: &str| {
            let parsed = parse(
                &format!("estimate (x_c, zν) from Δ at {clause} by dlog-Padé in x\n"),
                FileId(0),
            );
            let estimation = parsed
                .syntax()
                .descendants()
                .iter()
                .find_map(weyl_syntax::ast::statement::estimation)
                .unwrap();
            crate::elaborate::statement::point(&estimation.point.unwrap()).unwrap()
        };
        let at = point("κ₁ = −1/100, J = 1");
        assert_eq!(at, vec![("J".into(), q(1, 1)), ("κ₁".into(), q(-1, 100))]);
        assert_eq!(crate::hir::estimate_point_label(&at), "J = 1, κ₁ = -1/100");
        let inf = point("J = ∞");
        assert_eq!(inf, vec![("J".into(), PointValue::Infinity)]);
        assert_eq!(crate::hir::estimate_point_label(&inf), "J = ∞");
        // A gate naming the point in the other order finds the estimate.
        let src = format!(
            "{TORIC_BENCHMARK}\nestimate (x_c, zν) from Δ at κ₁ = 1/100, J = 1 by dlog-Padé in x\n\
             require uncertainty of x_c at J = 1, κ₁ = 1/100 < 10⁻³\n"
        );
        assert!(
            !messages(&src).contains("not defined"),
            "{}",
            messages(&src)
        );
    }

    #[test]
    fn an_estimate_at_a_point_binds_qualified_names_with_the_slice_label() {
        let src = format!(
            "{TORIC_BENCHMARK}\nestimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100\n         by dlog-Padé in x\n\
             estimate (x_c, zν) from Δ at J = 2 by dlog-Padé in x\n\
             estimate (x_c, zν) from Δ at J = ∞ by dlog-Padé in x\n\
             require uncertainty of x_c at J = 1, κ₁ = 1/100 < 10⁻³\n"
        );
        let parsed = parse(&src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
        let estimates: Vec<&EstimateDecl> = elab
            .module
            .items
            .iter()
            .filter_map(|(_, i)| match i {
                Item::Estimate(e) => Some(e),
                _ => None,
            })
            .collect();
        assert_eq!(estimates.len(), 4);
        let at = estimates[1];
        assert_eq!(at.source, "Δ");
        assert_eq!(at.var, "x");
        assert_eq!(at.point_label().as_deref(), Some("J = 1, κ₁ = 1/100"));
        assert_eq!(
            at.qualified_targets(),
            ["x_c @ J = 1, κ₁ = 1/100", "zν @ J = 1, κ₁ = 1/100"]
        );
        // The stage A names stay unqualified and keep their own type.
        assert_eq!(estimates[0].qualified_targets(), ["x_c", "zν"]);
        let ty = |n: &str| elab.module.types.named_types.get(n).unwrap().err.clone();
        // κ₁ ≠ 0 keeps its share of the total-order remainder; κ₂ = 0 is substituted.
        let kappa = ty("x_c @ J = 1, κ₁ = 1/100");
        assert_eq!(kappa.trunc.vars.vars, ["κ₁"], "{kappa}");
        assert!(kappa.to_string().contains("TruncationAt(κ₁"), "{kappa}");
        assert!(kappa.to_string().contains("PadeSpread"), "{kappa}");
        // At the origin the slice is the formal substitution: nothing truncated is left.
        let origin = ty("x_c @ J = 2");
        assert!(origin.trunc.is_exact(), "{origin}");
        assert!(!origin.to_string().contains("TruncationAt"), "{origin}");
        // The J → ∞ limit is a slice like any other: κ's are substituted formally.
        assert_eq!(estimates[3].point_label().as_deref(), Some("J = ∞"));
        let limit = ty("x_c @ J = ∞");
        assert!(limit.trunc.is_exact(), "{limit}");

        let (_, graph) = lower_to_sir(&elab.module);
        let node = graph
            .nodes
            .iter()
            .map(|(_, n)| n)
            .find(|n| n.pass == "series.dlog_pade" && n.params.get("point").is_some())
            .unwrap();
        assert_eq!(node.params["point"], "J = 1, κ₁ = 1/100");
        assert_eq!(
            node.params["at"],
            serde_json::json!([["J", "1"], ["κ₁", "1/100"]])
        );
        assert_eq!(node.params["targets"], serde_json::json!(["x_c", "zν"]));
    }

    #[test]
    fn lowering_derives_delta_q_rules_and_per_region_templates() {
        let parsed = parse(TORIC_BENCHMARK, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let (sir, _) = lower_to_sir(&elab.module);

        let dq = |name: &str| -> Vec<String> {
            let t = sir
                .terms
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("no template {name}"));
            t.tags
                .allowed_delta_q_sym
                .iter()
                .map(ParamPoly::format_human)
                .collect()
        };
        // ε₀ = 2: σˣ_d flips two P_i of cost 1; σᶻ_d one A_v of cost J; σᶻ_h two A_v.
        let mut xd = dq("σ^X_{d_i}");
        xd.sort();
        assert_eq!(xd, ["-2", "0", "2"]);
        let mut zd = dq("σ^Z_{d_i}");
        zd.sort();
        assert_eq!(zd, ["-J", "J"]);
        let mut zh = dq("σ^Z_{h_i}");
        zh.sort();
        assert_eq!(zh, ["-2·J", "0", "2·J"]);
        let x_template = sir.terms.iter().find(|t| t.name == "σ^X_{d_i}").unwrap();
        assert_eq!(x_template.tags.allowed_delta_q, [-2, 0, 2]);

        // The star has a different local operator in each region class.
        let stars: Vec<usize> = sir
            .terms
            .iter()
            .filter(|t| t.name == "A")
            .map(|t| t.local.factors.len())
            .collect();
        assert_eq!(stars.len(), 3);
        assert!(stars.contains(&3) && stars.contains(&4));
        // Every template carries a checked operator type for its own region.
        for t in &sir.terms {
            let op = t.tags.op_ty.as_ref().expect("template carries its OpTy");
            assert_eq!(op.supp.region, t.orbit.region_class);
        }
    }

    #[test]
    fn type_db_answers_queries_consistently() {
        let parsed = parse(TORIC_BENCHMARK, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let db = TypeDb::new(&elab.module, &elab.diagnostics);
        let m = &elab.module;

        // type_of agrees with the type table; syndrome is memoized and matches T-Gen.
        let mut checked = 0;
        for (id, expr) in m.exprs.iter() {
            let Expr::Gen { .. } = expr else { continue };
            let typed = db.type_of(id).expect("generator is typed");
            let Some(op_id) = typed.ty.as_op() else {
                panic!("generator is an operator")
            };
            let op = m.interner.get_op(op_id);
            let weyl_types::ChargeSet::Single(expected) = &op.reps.anyon else {
                continue;
            };
            assert_eq!(&db.syndrome(op_id, op.supp.region).unwrap(), expected);
            assert_eq!(&db.syndrome(op_id, op.supp.region).unwrap(), expected);
            checked += 1;
        }
        assert!(checked > 0);

        // conserved(H) reproduces Cons(H); check_item is empty on a clean program.
        let h_item = m
            .items
            .iter()
            .find_map(|(id, item)| matches!(item, Item::Define(d) if d.name == "H").then_some(id))
            .unwrap();
        let cons = db.conserved(h_item);
        assert!(cons.get("B_p").unwrap().conserved_all_layers);
        assert!(!cons.get("A_v").unwrap().conserved_all_layers);
        assert!(db.check_item(h_item).is_empty());

        // On a broken program the diagnostic is attributed to the offending claim.
        let bad = variant("claim  ∂Λ condenses {1, e}", "claim  ∂Λ condenses {1, m}");
        let parsed = parse(&bad, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let db = TypeDb::new(&elab.module, &elab.diagnostics);
        let hits: usize = elab
            .module
            .items
            .iter()
            .filter(|(_, item)| matches!(item, Item::Claim(_)))
            .map(|(id, _)| db.check_item(id).len())
            .sum();
        assert!(hits >= 1);
    }

    #[test]
    fn majorana_projection_identities_are_decided_in_the_physical_subspace() {
        let src = "\
model projected spin algebra
given Λ : open chain of 2 sites
given ξ, η, ζ, γ : Majorana on vertices(Λ)
define f ≔ (ξ_1 + i η_1) / 2
claim [f, f†]₊ = 1
claim f† f = (1 + i ξ_1 η_1) / 2
define sx ≔ i ξ_1 γ_1
define sy ≔ i η_1 γ_1
define sz ≔ i ζ_1 γ_1
define D ≔ ξ_1 η_1 ζ_1 γ_1
define P ≔ (1 + D) / 2
claim D D = 1
claim P P = P
claim sx sy P = i sz P
claim [sx, sy] = 2 i sz D
";
        let check = |source: &str| {
            let parsed = parse(source, FileId(0));
            assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
            let result = elaborate(&parsed.syntax(), FileId(0));
            result.diagnostics
        };
        let diagnostics = check(src);
        assert!(diagnostics.is_empty(), "{diagnostics:?}");
        for broken in [
            src.replace("claim D D = 1", "claim D D = 2"),
            src.replace("claim sx sy P = i sz P", "claim sx sy = i sz"),
            src.replace("claim [sx, sy] = 2 i sz D", "claim [sx, sy] = 2 i sz"),
        ] {
            assert!(
                check(&broken).iter().any(|d| d.code == DiagCode::E0341),
                "a false Majorana identity must be rejected: {broken}"
            );
        }
    }

    #[test]
    fn exact_equality_on_extrapolated_value_triggers_e0330_and_false_comm_triggers_e0341() {
        let src = r#"
model bad claims
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given x : small parameter
define P_i ≔ σᶻ_{d_i} σᶻ_{h_i} σᶻ_{d_{i+1}} for i ∈ cells(∂Λ)
claim [P_i, σˣ_{d_i}] = 0
estimate (x_c, zν) from Δ by dlog-Padé in x
claim x_c = 1
"#;
        let parsed = parse(src, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0341),
            "expected E0341 for false commutator claim, got: {:?}",
            elab.diagnostics
        );
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0330),
            "expected E0330 for exact equality on extrapolated x_c, got: {:?}",
            elab.diagnostics
        );
    }

    #[test]
    fn incremental_db_early_cutoff_and_multi_file_invalidation() {
        let mut db = IncrementalDb::new();
        let f0 = FileId(0);
        let f1 = FileId(1);
        let src0 = r#"
model inc_test
given Λ : square lattice on a cylinder (circumference L, height W)
given σ : qubit on edges(Λ)
define A_v ≔ σˣ_{n_v} σˣ_{s_v} σˣ_{e_v} σˣ_{w_v} for v ∈ vertices(Λ)
"#;
        let src1 = r#"
model other_file
given J : energy
define E ≔ J + J
"#;
        assert!(db.set_source(f0, src0));
        assert!(db.set_source(f1, src1));

        // Initial elaboration of both files.
        let e0 = db.elaborate_file(f0);
        let e1 = db.elaborate_file(f1);
        assert_eq!(db.stats().parse_runs, 2);
        assert_eq!(db.stats().elaborate_runs, 2);

        // Identical text edit is a no-op.
        assert!(!db.set_source(f0, src0));
        let _ = db.elaborate_file(f0);
        assert_eq!(db.stats().elaborate_runs, 2);

        // Trailing trivia moves no significant token: full reuse, no re-elaboration.
        let src0_trailing = format!("{src0}\n-- trailing comment\n   \n");
        assert!(db.set_source(f0, src0_trailing));
        assert!(std::sync::Arc::ptr_eq(&e0, &db.elaborate_file(f0)));
        assert_eq!(db.stats().parse_runs, 3);
        assert_eq!(db.stats().early_cutoffs, 1);
        assert_eq!(db.stats().elaborate_runs, 2);

        // A leading comment shifts every token: structurally unchanged (early cutoff), but
        // f0 is re-elaborated so its spans follow the text; f1 is untouched.
        let first_item = e0.module.items.iter().next().expect("f0 has items").0;
        let conserved_before = db.conserved(f0, first_item);
        let hits_before = db.stats().cache_hits;
        let shift = "-- added comment\n";
        let src0_commented = format!("{shift}{src0}\n   \n");
        assert!(db.set_source(f0, src0_commented.clone()));
        let e0_after = db.elaborate_file(f0);
        let e1_after = db.elaborate_file(f1);
        assert!(!std::sync::Arc::ptr_eq(&e0, &e0_after));
        assert!(std::sync::Arc::ptr_eq(&e1, &e1_after));
        assert_eq!(db.stats().parse_runs, 4);
        assert_eq!(db.stats().early_cutoffs, 2);
        assert_eq!(db.stats().elaborate_runs, 3);
        // Spans moved by exactly the inserted prefix.
        let fresh = elaborate(&parse(&src0_commented, f0).syntax(), f0);
        assert_eq!(
            format!("{:?}", e0_after.module),
            format!("{:?}", fresh.module)
        );
        assert_ne!(format!("{:?}", e0_after.module), format!("{:?}", e0.module));
        // Span-free `Cons(H)` survives the layout change.
        let conserved_after = db.conserved(f0, first_item);
        assert!(std::sync::Arc::ptr_eq(&conserved_before, &conserved_after));
        assert!(db.stats().cache_hits > hits_before);

        // Semantic edit to f0 re-elaborates f0, while f1 stays cached.
        let src0_changed = format!("{src0}define B_v ≔ σᶻ_{{n_v}} for v ∈ vertices(Λ)\n");
        assert!(db.set_source(f0, src0_changed));
        let e0_v2 = db.elaborate_file(f0);
        let e1_v2 = db.elaborate_file(f1);
        assert!(!std::sync::Arc::ptr_eq(&e0_after, &e0_v2));
        assert!(std::sync::Arc::ptr_eq(&e1, &e1_v2));
        assert_eq!(db.stats().elaborate_runs, 4);
    }

    #[test]
    fn incremental_db_drops_removed_ambient_omissions() {
        let mut db = IncrementalDb::new();
        let file = FileId(0);
        let omission = r#"omitted interaction "interchain coupling" on H"#;
        for (kind, exact) in [
            (omission, false),
            ("real number", true),
            ("positive integer", true),
            (omission, false),
        ] {
            let source = format!("given gap : {kind}\ndefine H ≔ 1\ndefine E ≔ H + H\n");
            db.set_source(file, source.clone());
            let warm = db.elaborate_file(file);
            let cold = elaborate(&parse(&source, file).syntax(), file);
            assert_eq!(warm.diagnostics, cold.diagnostics);
            assert!(cold.diagnostics.is_empty(), "{:?}", cold.diagnostics);
            assert_eq!(warm.module.types.named_types, cold.module.types.named_types);
            assert_eq!(warm.module.types.named_types["H"].err.is_exact(), exact);
        }
        // Changing an unused ordinary parameter still allows definition reuse.
        assert!(db.stats().item_hits > 0);
    }

    #[test]
    fn incremental_db_rechecks_scaling_citations_when_the_proof_library_changes() {
        let mut db = IncrementalDb::new();
        let f = FileId(0);
        db.set_source(
            f,
            "given M : lattice model from Critical.Ising\n\
             define C ≔ scaling_limit of M by theorem IsingLimit\n",
        );
        let exact = |db: &IncrementalDb| {
            db.elaborate_file(f).module.types.named_types["C"]
                .err
                .is_exact()
        };

        assert!(db.set_host(Host::default(), "rev-1"));
        assert!(!exact(&db));
        assert!(!db.set_host(Host::default(), "rev-1"));
        assert!(!exact(&db));
        assert_eq!(db.stats().elaborate_runs, 1);

        // The source is unchanged, but the library now proves the cited theorem.
        assert!(db.set_host(
            Host {
                verify_scaling: Some(|data, theorem| {
                    if data == "Critical.Ising" && theorem == "IsingLimit" {
                        crate::KernelOutcome::Proved
                    } else {
                        crate::KernelOutcome::Refuted("wrong citation".into())
                    }
                }),
                ..Host::default()
            },
            "rev-2",
        ));
        assert!(exact(&db));
        assert_eq!(db.stats().elaborate_runs, 2);
    }

    #[test]
    fn unavailable_scaling_proof_is_open_and_retried() {
        let mut db = IncrementalDb::new();
        let f = FileId(0);
        db.set_source(
            f,
            "given M : lattice model from Critical.Ising
define C ≔ scaling_limit of M by theorem IsingLimit
",
        );
        db.set_host(
            Host {
                verify_scaling: Some(|_, _| KernelOutcome::NotRun("no lake".into())),
                ..Host::default()
            },
            "test",
        );
        for _ in 0..2 {
            let result = db.elaborate_file(f);
            assert!(!result.module.types.named_types["C"].err.is_exact());
            assert_eq!(
                result.artifacts.open_lean_obligations,
                vec![("IsingLimit".into(), "no lake".into())]
            );
            assert!(result.has_transient_host_result);
        }
        assert_eq!(db.stats().elaborate_runs, 2);
    }

    #[test]
    fn only_deferred_expansions_bypass_the_memo() {
        use crate::sir::{SwEffective, SwModel};
        use weyl_syntax::Diagnostic;
        let mut db = IncrementalDb::new();
        let f = FileId(0);
        db.set_source(
            f,
            "given Λ : dimer
given c : fermion on vertices(Λ)
given t : small parameter
define H₀ ≔ c†_1 c_1
define H  ≔ H₀ + t (c†_1 c_2 + c†_2 c_1)
expand E ≔ SW of H around H₀ to O(t³)
expand Again ≔ SW of E around H₀ to O(t³)
",
        );
        db.set_host(
            Host {
                expand: |_| {
                    ExpandOutcome::Deferred(
                        Diagnostic::error(DiagCode::E0330, "deadline reached").with_reasoning(
                            "T-SW",
                            None,
                            "deadline reached",
                        ),
                    )
                },
                ..Host::default()
            },
            "deferred",
        );
        for _ in 0..2 {
            let result = db.elaborate_file(f);
            assert!(result.has_transient_host_result, "{:?}", result.diagnostics);
            let d = result
                .diagnostics
                .iter()
                .find(|d| d.code == DiagCode::E0330)
                .unwrap();
            assert!(!d.labels.is_empty());
            assert!(format!("{:?}", d.reasoning).contains("T-SW"));
        }
        assert_eq!(db.stats().elaborate_runs, 2);
        // Recover within the same revision, including through the item diagnostic memo.
        use std::sync::atomic::{AtomicBool, Ordering};
        static RETRIED: AtomicBool = AtomicBool::new(false);
        let item = db.elaborate_file(f).module.symbols.get("E").unwrap().item;
        db.set_host(
            Host {
                expand: |m| {
                    if RETRIED.swap(true, Ordering::Relaxed) {
                        (Host::default().expand)(m)
                    } else {
                        ExpandOutcome::Deferred(Diagnostic::error(DiagCode::E0330, "retry"))
                    }
                },
                ..Host::default()
            },
            "recover",
        );
        assert!(
            db.check_item(f, item)
                .iter()
                .any(|d| d.code == DiagCode::E0330)
        );
        assert!(
            db.check_item(f, item)
                .iter()
                .any(|d| d.code == DiagCode::E0412)
        );
        let runs = db.stats().elaborate_runs;
        db.set_host(
            Host {
                expand: |_| ExpandOutcome::Failed(Diagnostic::error(DiagCode::E0330, "term cap")),
                ..Host::default()
            },
            "failed",
        );
        for _ in 0..2 {
            let result = db.elaborate_file(f);
            assert!(!result.has_transient_host_result);
            assert!(result.diagnostics.iter().any(|d| d.code == DiagCode::E0330));
        }
        assert_eq!(db.stats().elaborate_runs, runs + 1);
        db.set_host(
            Host {
                expand: |m| {
                    let SwModel::Numeric(m) = m else {
                        unreachable!()
                    };
                    ExpandOutcome::Ready(ElaboratedExpansion::Finite(SwEffective::Numeric(
                        EffectiveHamiltonian {
                            name: m.name.clone(),
                            vars: vec!["t".into()],
                            order: m.order,
                            modes: m.modes.clone(),
                            bose_modes: vec![],
                            spins: vec![],
                            terms: vec![],
                            dressed: Default::default(),
                            generator_poles: vec![],
                            transfers: vec![],
                            reduced: None,
                            cell: None,
                        },
                    )))
                },
                ..Host::default()
            },
            "ready",
        );
        for _ in 0..2 {
            let result = db.elaborate_file(f);
            assert!(result.artifacts.expansions.contains_key("E"));
            assert!(!result.has_transient_host_result);
        }
        assert_eq!(db.stats().elaborate_runs, runs + 2);
    }
}
