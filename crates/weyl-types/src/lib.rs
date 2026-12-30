//! Type system core (`λ_Weyl`) and tripartite error lattice `Err = Trunc × EpiKind`.

pub mod algebra;
mod anomaly;
pub use anomaly::AnomalyPullback;
pub mod bdy;
pub mod combinators;
pub mod err;
mod f2;
pub mod fiber;
pub mod fusion_cat;
pub mod irrep;
pub mod prelude;
pub mod reps;
pub mod rules;
pub mod space;
pub mod traits;
pub mod ty;
pub mod verdict;

pub use algebra::{
    AlgebraKind, LocalOp, LocalScalar, Refinements, check_hermitian_normal_form, check_refinement,
    commutator_vanishes, herm_of, refine_by_normal_form, refine_herm_grade,
};
pub use bdy::{
    ActivePatchTerm, BoundaryPatchSpec, CondensationClaim, ConservedFamily, ConservedLayerMask,
    ConservedSet, RowTerm, StabilizerCatalog, StabilizerFamilySpec, StringAnnotation,
    SyndromeCharges, TermCheckEntry, YDomain, check_boundary_charge_absorption,
    check_braid_consistency, check_conserves, check_syndrome_braiding, compute_conserved,
    compute_conserved_rows, diagnose_conserves, syndrome_hits, synth_syndrome,
    synth_syndrome_at_row, verify_boundary_condensation,
};
pub use combinators::{
    AbelianTheory, CondenseError, PauliString, Translations, check_admissible,
    check_bond_isomorphism, check_op_admissible, erase_model_to_op, hermitian_op_skeleton,
    rule_boundary_terms, rule_condense, rule_couple, rule_dual, rule_dual_op, rule_gauge,
    rule_stack,
};
pub use err::{
    BudgetEntry, BudgetSource, BudgetStanding, EpiKind, EpiMethod, EpiSource, Err, ErrLattice,
    ExponentVector, ModelOmission, NegativePowerError, RuntimeUncertainty, ScaleLaw, Trunc,
    Valuation, ValueInfo, VarSet, add_err, compose_trunc_with_substitution, div_err, mul_err,
};
pub use fiber::{
    Quantity, Reciprocity, ResponsePart, Slot, SpinGroup, SpinGroupElem, SpinGroupError, TensorTy,
};
pub use fusion_cat::{FusionCat, FusionCatRef};
pub use irrep::{LatticeHarmonic, RepTy, check_irrep_claim};
pub use reps::{AlgFactors, Exchange, ParitySet, Reps};
pub use rules::{
    OperatorClaim, PcutTermInfo, ScalarClass, SymmetrySpec, UnitContext, check_div_operand,
    check_operator_properties, check_pcut, check_require_epistemic, check_require_trunc,
    check_scalar_add, check_strict_add, check_symmetry_invariance, check_transcendental_arg,
    synth_add, synth_add_in_units, synth_adjoint_in, synth_comm, synth_comm_in, synth_fermion_gen,
    synth_gen, synth_mode_gen, synth_mul, synth_mul_in, synth_scale, synth_select_expectation,
    synth_select_expectation_with_herm,
};
pub use traits::{
    AbelianTopoTheory, AlgebraFamily, ChargeTheory, CyclicCharges, GenSpec, GradingGroup,
    ModularTheory, ParityCharges, PauliGrading, Relation, SiteRef, SpaceKind, TopoTheory,
};
pub use ty::{
    AlgId, AnyonCharge, BoundaryCondensate, CellOffset, ChargeSet, CovTy, DimVec,
    FixedPointCondition, FunctionalTy, GradeSet, HamTy, Herm, IndexKind, IndexMismatch,
    IndexRegistry, IndexVal, Kind, ModelAlgebra, ModelGroup, ModelOrder, ModelSymmetry, ModelTy,
    NonUniqueFusion, OpFrame, OpTy, OpTyId, Parity, PauliGrade, RatExp, RegionClassId, ScalarTy,
    StateTy, StrictIndices, SuppTemplate, SyndromeError, TheoryTy, TopoIndex, Ty, TypeInterner,
    Typed, VectorKind, ZeroOf, fuse_unique,
};
pub use verdict::{
    CounterexampleSummary, FailureKind, InconclusiveCause, VerdictOutcome, VerificationRecord,
    VerificationStatus, VerifierKind,
};

/// Physical dimension before setting the model's reference scales to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantityDim {
    Energy,
    EnergyPerCell,
    Dimensionless,
    Angle,
}

/// Unit value in eV and whether it is stated per cell/site. SI defining constants.
pub fn energy_scale_ev(unit: &str) -> Option<(f64, bool)> {
    let (base, per_cell) = if let Some(b) = unit
        .strip_suffix("/atom")
        .or_else(|| unit.strip_suffix("/site"))
        .or_else(|| unit.strip_suffix("/cell"))
    {
        (b, true)
    } else {
        (unit, false)
    };
    let ev = match base {
        "eV" => 1.0,
        "meV" => 1e-3,
        "μeV" | "µeV" | "ueV" => 1e-6,
        "K" => 1.380_649e-23 / 1.602_176_634e-19,
        "THz" => 6.626_070_15e-34 * 1e12 / 1.602_176_634e-19,
        "GHz" => 6.626_070_15e-34 * 1e9 / 1.602_176_634e-19,
        "cm⁻¹" | "cm^-1" => 6.626_070_15e-34 * 29_979_245_800. / 1.602_176_634e-19,
        _ => return None,
    };
    Some((ev, per_cell))
}

#[cfg(test)]
mod tests {
    use weyl_canonical::PauliAxis;
    use weyl_syntax::{DiagCode, Span};

    use super::*;

    #[test]
    fn parallel_carriers_and_scaling_provenance() {
        let interner = TypeInterner::new();
        for (carrier, description) in [
            (Ty::Cov(CovTy::Amplitude), "covariant amplitude"),
            (Ty::Cov(CovTy::LoopIntegral), "loop integral"),
            (Ty::Cov(CovTy::IbpRelation), "integration-by-parts relation"),
            (Ty::Functional(FunctionalTy::Correlator), "correlator"),
            (
                Ty::States(StateTy {
                    algebra: Some(AlgId(7)),
                    stationary: Some("H".into()),
                    sector: Some("S".into()),
                    ..StateTy::default()
                }),
                "moment cone (states stationary under H in sector S)",
            ),
            (Ty::Theory(TheoryTy::Conformal), "continuum CFT data"),
        ] {
            assert!(carrier.as_op().is_none() && carrier.as_model().is_none());
            assert_eq!(
                Typed::exact(carrier).explain(&interner),
                format!("{description}, exact")
            );
        }
        let grade = Err::epistemic(EpiKind::from_source(
            EpiSource::ScalingLimit,
            EpiMethod::ConservativeBound,
        ));
        let limit = ValueInfo::with_err(grade.clone(), Valuation::constant());
        let exact = ValueInfo::exact_nonzero();
        assert_eq!(add_err(&limit, &exact), grade);
        assert_eq!(mul_err(&exact, &limit), grade);
        assert!(!grade.leq(&Err::exact()));
        assert_eq!(grade.to_string(), "Epi{ScalingLimit}");
    }

    /// An equilibrium state of H lies in the moment cone of H; a stationary state need not
    /// be an equilibrium state, and the cone of another Hamiltonian is unrelated.
    #[test]
    fn state_refinements_are_subtypes() {
        let cone = StateTy {
            stationary: Some("H".into()),
            ..StateTy::default()
        };
        let equilibrium = StateTy {
            invariant: Some("G".into()),
            stationary: Some("H".into()),
            equilibrium: true,
            ..StateTy::default()
        };
        assert!(equilibrium.refines(&cone));
        assert!(equilibrium.refines(&StateTy::default()));
        assert!(!cone.refines(&equilibrium));
        let other = StateTy {
            stationary: Some("K".into()),
            ..StateTy::default()
        };
        assert!(!equilibrium.refines(&other));
        let in_sector = StateTy {
            sector: Some("S".into()),
            ..cone.clone()
        };
        assert!(!equilibrium.refines(&in_sector));
    }

    #[test]
    fn cascade_resolves_shared_parameters_in_both_stages() {
        let first = Trunc::box_trunc(&[("x", 2), ("w", 5)]);
        let second = Trunc::box_trunc(&[("x", 3), ("y", 2)]);
        let scale = |var: &str, base: &str, power| ScaleLaw {
            var: var.into(),
            exponents: [(base.into(), power)].into(),
        };
        let subs = [scale("x", "t", 2), scale("y", "w", 2)];
        let joint = [scale("w", "u", 1)];
        for (a, b) in [(&first, &second), (&second, &first)] {
            assert_eq!(
                compose_trunc_with_substitution(a, b, &subs, &joint).unwrap(),
                Trunc::box_trunc(&[("t", 4), ("u", 4)])
            );
        }
    }

    #[test]
    fn cascade_detects_first_stage_pole_in_second_stage_primitive() {
        let first = Trunc::box_trunc(&[("x", 2)]);
        let second = Trunc::box_trunc(&[("y", 2)]);
        let subs = [
            ScaleLaw {
                var: "x".into(),
                exponents: [("t".into(), 1), ("u".into(), -1)].into(),
            },
            ScaleLaw {
                var: "y".into(),
                exponents: [("u".into(), 2)].into(),
            },
        ];
        assert_eq!(
            compose_trunc_with_substitution(&first, &second, &subs, &[]).unwrap_err(),
            NegativePowerError {
                stage2_param: "x".into(),
                substituted_param: "x".into(),
                singular_var: "u".into(),
                power: -1,
            }
        );
    }

    #[test]
    fn trunc_monomial_ideal_lattice_axioms() {
        let exact = Trunc::exact();
        let a = Trunc::box_trunc(&[("x", 4), ("k", 3)]);
        let b = Trunc::total_trunc(&["x", "k"], 5);
        let c = Trunc::box_trunc(&[("x", 6)]);

        // Bottom element: exact <= anything
        assert!(exact.leq(&a));
        assert!(exact.leq(&b));
        assert!(!a.leq(&exact));

        // Commutativity
        assert_eq!(a.join(&b), b.join(&a));
        assert_eq!(a.meet(&b), b.meet(&a));

        // Associativity
        assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));
        assert_eq!(a.meet(&b).meet(&c), a.meet(&b.meet(&c)));

        // Absorption laws: a ∨ (a ∧ b) = a and a ∧ (a ∨ b) = a
        assert_eq!(a.join(&a.meet(&b)), a);
        assert_eq!(a.meet(&a.join(&b)), a);

        // Distributivity: a ∧ (b ∨ c) = (a ∧ b) ∨ (a ∧ c)
        assert_eq!(a.meet(&b.join(&c)), a.meet(&b).join(&a.meet(&c)));

        let fields = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        let high = Trunc::total_trunc(&fields, 21);
        let low = high.derivative("a");
        assert_eq!(low.minimum_degree(), Some(20));
        assert_eq!(low.join(&high), low);
        assert_eq!(low.meet(&high), high);
        assert_eq!(low.mul_ideal(&high).total_order(), Some(41));
        assert!(high.contains(&ExponentVector::from_slice(&[2; 12])));
        assert_eq!(
            high.substitute_zero("l"),
            Trunc::total_trunc(&fields[..11], 21)
        );
        let stage_b = Trunc::total_trunc(&["x", "κ₁", "κ₂"], 11);
        let projected = stage_b.substitute_zero("κ₁").substitute_zero("κ₂");
        assert_eq!(projected, Trunc::box_trunc(&[("x", 11)]));

        // Derivative drops order by 1 (Box{x: 15} -> Box{x: 14})
        let box15 = Trunc::box_trunc(&[("x", 15)]);
        assert_eq!(box15.derivative("x"), Trunc::box_trunc(&[("x", 14)]));
    }

    #[test]
    fn add_err_and_mul_err_monotonicity_and_valuation() {
        // Univariate rule: n(ab) = min(n(a) + v(b), n(b) + v(a))
        // a = O(1) + O(x^5) (v=0), b = x^2 + O(x^6) (v=2) => ab has remainder O(x^6)
        let a = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
            Valuation::constant(),
        );
        let b = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 6)])),
            Valuation::of_var("x", 2),
        );
        let prod = mul_err(&a, &b);
        assert_eq!(prod.trunc, Trunc::box_trunc(&[("x", 6)]));

        // Monotonicity: larger remainder ideal yields larger or equal output error
        let a_weaker = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 3)])),
            Valuation::constant(),
        );
        assert!(a.err.leq(&a_weaker.err));
        assert!(add_err(&a, &b).leq(&add_err(&a_weaker, &b)));
        assert!(mul_err(&a, &b).leq(&mul_err(&a_weaker, &b)));

        // IJ must be kept when known parts are zero: (0 + O(x^3)) * (0 + O(x^4)) = O(x^7)
        let z1 = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 3)])),
            Valuation::zero(),
        );
        let z2 = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 4)])),
            Valuation::zero(),
        );
        assert_eq!(mul_err(&z1, &z2).trunc, Trunc::box_trunc(&[("x", 7)]));
    }

    #[test]
    fn an_exact_zero_keeps_the_epistemic_sources_of_the_other_operand() {
        let source = EpiKind::from_source(EpiSource::ScalingLimit, EpiMethod::ConservativeBound);
        let mut err = Err::perturbative(Trunc::box_trunc(&[("x", 5)]));
        err.epi = source.clone();
        let approximate = ValueInfo::with_err(err, Valuation::constant());
        let zero = ValueInfo::exact_zero();
        for product in [mul_err(&zero, &approximate), mul_err(&approximate, &zero)] {
            assert_eq!(product.trunc, Trunc::exact());
            assert_eq!(product.epi, source);
        }
        let quotient = div_err(&zero, &approximate);
        assert_eq!(quotient.trunc, Trunc::exact());
        assert_eq!(quotient.epi, source);
        assert!(mul_err(&zero, &ValueInfo::exact_nonzero()).is_exact());
    }

    #[test]
    fn type_rules_hermiticity_and_pcut_diagnostics() {
        let mut interner = TypeInterner::new();
        let x0 = synth_gen(
            &mut interner,
            AlgId(0),
            PauliAxis::X,
            CellOffset::new(0, 0),
            "d_i",
            RegionClassId(0),
            AnyonCharge::trivial(),
        );
        let z0 = synth_gen(
            &mut interner,
            AlgId(0),
            PauliAxis::Z,
            CellOffset::new(0, 0),
            "d_i",
            RegionClassId(0),
            AnyonCharge::trivial(),
        );

        // X * Z on the same site anticommute -> AntiHerm!
        let xz = synth_mul(&mut interner, &x0, &z0, Span::dummy()).unwrap();
        let err_ham = check_operator_properties(
            &interner,
            "V",
            &xz,
            OperatorClaim {
                hamiltonian: true,
                ..Default::default()
            },
            Span::dummy(),
            None,
        )
        .unwrap_err();
        assert_eq!(err_ham[0].code, DiagCode::E0301);

        // Multiplying by pure imaginary i restores Hermiticity!
        let i_xz = synth_scale(
            &mut interner,
            ScalarClass::PureImaginary,
            &ValueInfo::exact_nonzero(),
            &xz,
        );
        assert!(
            check_operator_properties(
                &interner,
                "V",
                &i_xz,
                OperatorClaim {
                    hamiltonian: true,
                    ..Default::default()
                },
                Span::dummy(),
                None
            )
            .is_ok()
        );

        // [X, Z]_+ = 0 (anticommutator is Zero)
        let (_, is_zero) = synth_comm(&mut interner, &x0, &z0, true, Span::dummy()).unwrap();
        assert_eq!(is_zero, Some(true));

        // T-Pcut: non-integer coupling -> E0412; anticommuting H0 terms -> E0413
        let Ty::Ham(HamTy::Op(x0_id)) = x0.ty else {
            unreachable!()
        };
        let Ty::Ham(HamTy::Op(z0_id)) = z0.ty else {
            unreachable!()
        };
        let diags = check_pcut(
            &interner,
            &[
                PcutTermInfo {
                    placements: None,
                    planar: false,
                    operand: (),
                    name: "A_v".into(),
                    op_ty: x0_id,
                    coeff_is_integer: false,
                    coeff_desc: "J (real)".into(),
                    span: Span::dummy(),
                },
                PcutTermInfo {
                    placements: None,
                    planar: false,
                    operand: (),
                    name: "P_i".into(),
                    op_ty: z0_id,
                    coeff_is_integer: true,
                    coeff_desc: "1".into(),
                    span: Span::dummy(),
                },
            ],
            |_, _| None,
            Span::dummy(),
        )
        .unwrap_err();
        assert!(diags.iter().any(|d| d.code == DiagCode::E0412));
        assert!(diags.iter().any(|d| d.code == DiagCode::E0413));
    }

    #[test]
    fn b6_units_parities_vector_kinds_transcendentals_select_and_require() {
        // 1. UnitContext: `units ℏ = 1` equates frequency [0,0,-1,0] with energy [1,0,0,0]
        let mut units = UnitContext::new();
        let energy = StrictIndices::scalar_even([1, 0, 0, 0]);
        let freq = StrictIndices::scalar_even([0, 0, -1, 0]);
        let length = StrictIndices::scalar_even([0, 1, 0, 0]);
        let wavevec = StrictIndices::scalar_even([0, -1, 0, 0]);

        assert_eq!(
            check_scalar_add(&units, &energy, &freq, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0510
        );
        units.add_unit_one("ℏ");
        assert!(check_scalar_add(&units, &energy, &freq, Span::dummy()).is_ok());
        assert_eq!(
            check_scalar_add(&units, &energy, &length, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0510
        );

        // 2. Transcendentals: cos(k * a) ok; cos(k) -> E0510; log(Zero) -> E0530; 1/Zero -> E0530
        let ka = StrictIndices::scalar_even([0, 0, 0, 0]);
        assert!(
            check_transcendental_arg(
                &units,
                "cos",
                &Typed::exact(Ty::Scalar(ScalarTy::Real)),
                &ka,
                Span::dummy()
            )
            .is_ok()
        );
        assert_eq!(
            check_transcendental_arg(
                &units,
                "cos",
                &Typed::exact(Ty::Scalar(ScalarTy::Real)),
                &wavevec,
                Span::dummy()
            )
            .unwrap_err()
            .code,
            DiagCode::E0510
        );
        assert_eq!(
            check_transcendental_arg(
                &units,
                "log",
                &Typed::exact(Ty::scalar_zero(StrictIndices::default())),
                &ka,
                Span::dummy()
            )
            .unwrap_err()
            .code,
            DiagCode::E0530
        );
        assert_eq!(
            check_div_operand(
                &Typed::exact(Ty::scalar_zero(StrictIndices::default())),
                Span::dummy()
            )
            .unwrap_err()
            .code,
            DiagCode::E0530
        );

        // 3. VectorKind multiplication table & T/P parities & T-Scale i-flip
        assert_eq!(
            VectorKind::PseudoScalar.mul(VectorKind::Polar),
            VectorKind::Axial
        );
        assert_eq!(
            VectorKind::PseudoScalar.mul(VectorKind::Axial),
            VectorKind::Polar
        );
        assert_eq!(
            VectorKind::PseudoScalar.mul(VectorKind::PseudoScalar),
            VectorKind::Scalar
        );
        assert_eq!(
            VectorKind::Polar.mul(VectorKind::Axial),
            VectorKind::PseudoScalar
        );

        let polar = StrictIndices::default().with_vector_kind(VectorKind::Polar);
        let axial = StrictIndices::default().with_vector_kind(VectorKind::Axial);
        assert_eq!(
            check_scalar_add(&units, &polar, &axial, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0521
        );

        let mut interner = TypeInterner::new();
        let op_t_even = interner.intern_op(OpTy {
            alg: AlgId(0),
            herm: Herm::Herm,
            supp: SuppTemplate::default(),
            reps: crate::reps::Reps {
                pauli: GradeSet::identity(),
                factors: crate::reps::AlgFactors::PAULI,
                parity: crate::reps::ParitySet::Even,
                anyon: ChargeSet::trivial(),
                spacetime: StrictIndices::scalar_even([0, 0, 0, 0]),
            },
            frame: OpFrame::Bare,
        });
        let scaled_i = synth_scale(
            &mut interner,
            ScalarClass::PureImaginary,
            &ValueInfo::exact_nonzero(),
            &Typed::exact(Ty::op(op_t_even)),
        );
        let Ty::Ham(HamTy::Op(scaled_id)) = scaled_i.ty else {
            unreachable!()
        };
        assert_eq!(
            interner.get_op(scaled_id).reps.spacetime.t_parity,
            Some(Parity::Odd)
        );

        // 4. Symmetry invariance (E0520) and T-Select (Zero)
        let sym = SymmetrySpec {
            name: "𝒢".into(),
            has_inversion: true,
            has_time_reversal: true,
            generators: vec![],
        };
        let t_odd_axial = StrictIndices::default()
            .with_vector_kind(VectorKind::Axial)
            .with_parities(Some(Parity::Odd), Some(Parity::Even));
        assert_eq!(
            check_symmetry_invariance("Mᶻ", &t_odd_axial, true, &sym, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0520
        );
        assert!(synth_select_expectation(&t_odd_axial, true, true, &sym));
        assert!(!synth_select_expectation(
            &StrictIndices::scalar_even([0, 0, 0, 0]),
            true,
            true,
            &sym
        ));

        // 5. Require truncation (E0331) and epistemic checks
        let box15 = Err::perturbative(Trunc::box_trunc(&[("x", 15)]));
        let box11 = Trunc::box_trunc(&[("x", 11)]);
        let box9 = Err::perturbative(Trunc::box_trunc(&[("x", 9)]));
        assert!(check_require_trunc("Δ", &box15, &box11, Span::dummy()).is_ok());
        assert_eq!(
            check_require_trunc("Δ", &box9, &box11, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0331
        );
        assert_eq!(
            check_require_epistemic("Δ", &box15, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0331
        );
        let epi = Err::epistemic(EpiKind::from_source(
            EpiSource::PadeSpread {
                family: "dlog-Padé".into(),
            },
            EpiMethod::JointEnsemble,
        ));
        assert!(check_require_epistemic("x_c", &epi, Span::dummy()).is_ok());
    }

    #[test]
    fn open_index_table_and_generalized_dim_group() {
        let mut reg = IndexRegistry::default();
        let temp_idx = reg.register_dim("temperature");
        assert_eq!(temp_idx, 4);
        reg.register_slot("valley", IndexKind::Mod(2));
        reg.register_slot("baryon", IndexKind::Additive);

        // Generalized dimension in Z^5 + Q*eps: mass^(1 - eps/2)
        let d_a = DimVec::from_arr([1, 0, 0, 0]).with_eps(-1, 2);
        let d_b = DimVec::from_arr([1, 0, 0, 0]).with_eps(-1, 2);
        let d_c = DimVec::from_arr([1, 0, 0, 0]).with_eps(1, 2);
        let units = UnitContext::new();
        assert!(units.dim_eq(&d_a, &d_b));
        assert!(!units.dim_eq(&d_a, &d_c));
        assert_eq!(d_a.add(&d_c).eps, RatExp::ZERO);

        // Open strict indices: matching vs mismatching on addition, combining on multiplication.
        let s1 = StrictIndices::with_dim_vec(d_a)
            .with_index(
                "valley",
                IndexVal::Mod {
                    value: 1,
                    modulus: 2,
                },
            )
            .with_index("baryon", IndexVal::Additive(1));
        let s2 = StrictIndices::with_dim_vec(d_b)
            .with_index(
                "valley",
                IndexVal::Mod {
                    value: 0,
                    modulus: 2,
                },
            )
            .with_index("baryon", IndexVal::Additive(1));
        assert_eq!(
            check_strict_add(&units, &s1, &s2, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0510
        );
        let prod = s1.mul(&s1);
        assert_eq!(
            prod.extra.get("valley"),
            Some(&IndexVal::Mod {
                value: 0,
                modulus: 2
            })
        );
        assert_eq!(prod.extra.get("baryon"), Some(&IndexVal::Additive(2)));
        assert_eq!(prod.dim.eps, RatExp::new(-1, 1));
        assert_eq!(s1.try_mul(&s1).unwrap(), prod);

        // Trailing zero ranks are not a different dimension, for `==` and for hashing.
        let mut padded = DimVec::from_arr([1, -1, 0, 0]);
        padded.set(5, 0);
        assert!(padded.exps.len() > 4);
        assert_eq!(padded, DimVec::from_arr([1, -1, 0, 0]));
        let hash = |d: &DimVec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            d.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash(&padded), hash(&DimVec::from_arr([1, -1, 0, 0])));

        // Incompatible values (ℤ₂ vs ℤ₃) do not multiply: `try_mul` names the index, and the
        // infallible product keeps a conflict that addition rejects instead of dropping it.
        let z3 = StrictIndices::with_dim_vec(DimVec::from_arr([1, 0, 0, 0])).with_index(
            "valley",
            IndexVal::Mod {
                value: 1,
                modulus: 3,
            },
        );
        let err = s1.try_mul(&z3).unwrap_err();
        assert_eq!(err.key, "valley");
        let conflicted = s1.mul(&z3);
        assert!(
            conflicted
                .extra
                .get("valley")
                .is_some_and(IndexVal::is_conflict)
        );
        assert_eq!(
            check_strict_add(&units, &conflicted, &conflicted, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0510
        );

        // Extended-rank unit quotient: setting k_B (energy/temperature) = 1 equates energy and temperature.
        let mut ext_units = UnitContext::new();
        ext_units.add_relation_vec(vec![1, 0, 0, 0, -1]);
        let energy = reg.dim_unit("energy").unwrap();
        let temp = reg.dim_unit("temperature").unwrap();
        assert!(ext_units.dim_eq(&energy, &temp));

        // Row reduction must be order-independent: inserting [0, 1] then [1, 1] spans [1, 0].
        let mut u = UnitContext::new();
        u.add_relation_vec(vec![0, 1]);
        u.add_relation_vec(vec![1, 1]);
        assert!(u.is_in_span_vec(&[1, 0]));

        // Large modular strict index addition must not overflow u32.
        let big = IndexVal::Mod {
            value: 3_000_000_000,
            modulus: 4_000_000_000,
        };
        assert_eq!(
            big.mul(&big),
            Some(IndexVal::Mod {
                value: 2_000_000_000,
                modulus: 4_000_000_000,
            })
        );

        // Dividing O(x^4) by x must decrease precision to O(x^3), never increase to O(x^5).
        let a = ValueInfo::with_err(
            Err::perturbative(Trunc::box_trunc(&[("x", 4)])),
            Valuation::constant(),
        );
        let b = ValueInfo::with_err(Err::exact(), Valuation::of_var("x", 1));
        assert_eq!(div_err(&a, &b).trunc, Trunc::box_trunc(&[("x", 3)]));

        // Odd transcendentals preserve odd parity; antiunitary T selection requires Hermiticity.
        let mut t_odd = StrictIndices::scalar_even([0, 0, 0, 0]);
        t_odd.t_parity = Some(Parity::Odd);
        let sin_res = check_transcendental_arg(
            &UnitContext::new(),
            "sin",
            &Typed::exact(Ty::Scalar(ScalarTy::Real)),
            &t_odd,
            Span::dummy(),
        )
        .unwrap();
        assert_eq!(sin_res.t_parity, Some(Parity::Odd));

        // A ℤ₂ charge survives an odd function and cancels in an even one; under a
        // function with both parities its terms disagree.
        let valley = StrictIndices::scalar_even([0, 0, 0, 0]).with_index(
            "valley",
            IndexVal::Mod {
                value: 1,
                modulus: 2,
            },
        );
        let real = Typed::exact(Ty::Scalar(ScalarTy::Real));
        let apply = |f: &str| {
            check_transcendental_arg(&UnitContext::new(), f, &real, &valley, Span::dummy())
        };
        assert_eq!(
            apply("sin").unwrap().extra.get("valley"),
            valley.extra.get("valley")
        );
        assert!(apply("cosh").unwrap().extra.is_empty());
        assert!(apply("cos").unwrap().extra.is_empty());
        assert_eq!(apply("exp").unwrap_err().code, DiagCode::E0510);

        let tr = SymmetrySpec {
            name: "𝒯".into(),
            has_inversion: false,
            has_time_reversal: true,
            generators: vec!["𝒯".into()],
        };
        assert!(synth_select_expectation_with_herm(
            &t_odd, true, true, true, &tr
        ));
        assert!(!synth_select_expectation_with_herm(
            &t_odd, true, true, false, &tr
        ));
    }
}
