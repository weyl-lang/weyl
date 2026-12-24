//! Mutation tests: known errors are planted in the kernel, and an oracle
//! must reject the result and report the order at which the damage starts. An oracle that
//! lets a mutated kernel through is decoration.
//!
//! The four mutations the design lists are covered: a flipped `C(m)`, dropped clusters of
//! one length, a wrong entry of the Pauli phase table, and a stabilizer transformation that
//! loses a generator. Layer 4 is the free-fermion closed form (Stage A, exact), layer 5 the
//! ED residual protocol (Stage B, finite size). Where the kernel's own consistency checks
//! catch a mutation before any oracle sees it, the tests assert that too, and then switch
//! those checks off to show the oracle alone would have caught it.
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_hir::SirModel;
use weyl_num::Rational;
use weyl_oracle::{Budget, Claim, FreeFermionOracle, Oracle, Verdict};
use weyl_series::PcutExpansion;
use weyl_series::cluster::{ClusterError, ParamRoles, one_particle_series, vacuum_energy_series};
use weyl_series::fault::{Fault, inject};
use weyl_tir::TirKernel;
use weyl_types::{Err, Trunc};
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");
const ORD: u32 = 6;

fn toric_sir() -> (SirModel, weyl_hir::Lattice) {
    let c = CompileSession::from_source("toric_boundary.weyl", TORIC).check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    (sir, c.hir.lattice.clone())
}

/// Stage A through `ORD` from the kernel, judged by the free-fermion oracle (layer 4):
/// `Ok(None)` if every series passes, `Ok(Some(order))` with the lowest rejected order.
fn layer4(
    sir: &SirModel,
    lattice: &weyl_hir::Lattice,
    tables: &PcutExpansion,
) -> Result<Option<u32>, ClusterError> {
    let roles = ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]);
    let vs = vacuum_energy_series(sir, lattice, &roles, ORD, tables, None)?;
    let hs = one_particle_series(sir, lattice, &roles, ORD, tables, &vs, None)?;
    let series = |coeffs: Vec<Rational>| TirKernel::SeriesTable {
        var: "x".to_string(),
        coeffs,
        err: Err::perturbative(Trunc::total_trunc(&["x"], ORD + 1)),
    };
    // Order 0 of the density carries the bulk energy of the strip; the oracle's own
    // order 0 stands in for it, as the pipeline's offset subtraction would.
    let mut e0 = vs.per_cell.clone();
    e0[0] = FreeFermionOracle::exact_e0_coeff(0);
    let mut claims = vec![Claim::FreeFermionGroundEnergy {
        reference_shift: Rational::zero(),
        observable: "e₀".into(),
        series: series(e0),
    }];
    for (delta, coeffs) in hs
        .hops
        .iter()
        .filter_map(|(d, c)| (d[0] >= 0).then_some((d[0], c)))
    {
        claims.push(Claim::FreeFermionHopping {
            observable: format!("t[{delta}]"),
            delta,
            series: series(coeffs.clone()),
        });
    }
    let mut worst: Option<u32> = None;
    for claim in &claims {
        match FreeFermionOracle.check(claim, &Budget::default()) {
            Verdict::Pass => {}
            Verdict::Fail(d) => {
                let order = d
                    .first_bad_order
                    .expect("the closed form localizes every mismatch");
                worst = Some(worst.map_or(order, |w| w.min(order)));
            }
            Verdict::Inconclusive { reason, .. } => panic!("{reason}"),
        }
    }
    Ok(worst)
}

type Terms = std::collections::BTreeMap<Vec<u32>, Rational>;

/// The Stage B series the ED oracle is given: `e₀`, `ω(0)` and `ω(π)` at `J = j` through
/// total order 5.
fn stage_b(
    sir: &SirModel,
    lattice: &weyl_hir::Lattice,
    j: i64,
    mutate: &dyn Fn(&PcutExpansion) -> PcutExpansion,
) -> Result<[Terms; 3], ClusterError> {
    use weyl_series::cluster::delta_q_values;
    let roles = ParamRoles {
        vars: VARS.iter().map(SmolStr::new).collect(),
        zeroed: vec![],
        integers: vec!["J".into()],
        fixed: Some([(SmolStr::new("J"), j)].into_iter().collect()),
    };
    let tables = mutate(&PcutExpansion::with_order(
        &delta_q_values(sir, lattice, &roles)?,
        5,
    ));
    let vs = vacuum_energy_series(sir, lattice, &roles, 5, &tables, None)?;
    let hs = one_particle_series(sir, lattice, &roles, 5, &tables, &vs, None)?;
    // Order 0 of the density is the unperturbed boundary energy per cell, −1.
    let mut e0 = vs.terms.clone();
    e0.insert(vec![0, 0, 0], Rational::from_i64(-1));
    Ok([e0, hs.omega_zero_terms(), hs.omega_pi_terms()])
}

const VARS: [&str; 3] = ["x", "κ₁", "κ₂"];

/// Layer 5: the lowest order the ED oracle rejects on a ring of 8 cells, if any.
fn layer5(hir: &weyl_hir::HirModule, j: i64, series: &[Terms; 3]) -> Option<u32> {
    use weyl_oracle::ed::Momentum;
    use weyl_oracle::protocol::{EdObservable, EdQuantity, default_t_values};
    use weyl_oracle::{EdOracle, protocol::EdClaim};
    let kernel = |terms: &Terms| {
        TirKernel::multi_series(
            VARS.iter().map(ToString::to_string).collect(),
            terms.clone(),
            Err::perturbative(Trunc::total_trunc(&VARS, 6)),
        )
    };
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let gap = |name: &str, momentum, terms| EdObservable {
        name: name.into(),
        quantity: EdQuantity::Gap { momentum },
        series: kernel(terms),
    };
    let claim = Claim::ExactDiagonalization(Box::new(EdClaim {
        sir: weyl_hir::lower_to_sir(hir).0,
        lattice: hir.lattice.clone(),
        z_loops: Vec::new(),
        size_l: 8,
        height_w: 2,
        vars: VARS.iter().map(SmolStr::new).collect(),
        fixed: [(SmolStr::new("J"), Rational::from_i64(j))]
            .into_iter()
            .collect(),
        observables: vec![
            EdObservable {
                name: "e₀".into(),
                quantity: EdQuantity::VacuumDensity {
                    offset: weyl_hir::query::vacuum_densities(hir)[0].offset.clone(),
                },
                series: kernel(&series[0]),
            },
            gap("ω(0)", Momentum::Zero, &series[1]),
            gap("ω(π)", Momentum::Pi, &series[2]),
        ],
        band: None,
        rays: vec![
            vec![q(1, 1), q(1, 1), q(1, 1)],
            vec![q(1, 2), q(1, 1), q(-1, 2)],
        ],
        t_values: default_t_values(),
        precision: weyl_tir::Precision::DoubleDouble,
    }));
    let budget = Budget {
        max_wall_ms: 600_000,
        max_mem_bytes: 4 << 30,
        ..Budget::default()
    };
    match EdOracle.check_with_report(&claim, &budget) {
        (Verdict::Pass, _) => None,
        (Verdict::Fail(d), _) => Some(d.first_bad_order.expect("a localized failure")),
        (Verdict::Inconclusive { reason, .. }, _) => panic!("{reason}"),
    }
}

/// Where a mutation's damage starts: the lowest total order at which the mutated series
/// differ from the clean ones.
fn lowest_difference(clean: &[Terms; 3], mutated: &[Terms; 3]) -> Option<u32> {
    let zero = Rational::zero();
    clean
        .iter()
        .zip(mutated)
        .flat_map(|(a, b)| {
            a.keys()
                .chain(b.keys())
                .filter(|k| a.get(*k).unwrap_or(&zero) != b.get(*k).unwrap_or(&zero))
                .map(|k| k.iter().sum::<u32>())
        })
        .min()
}

fn stage_a_tables() -> PcutExpansion {
    PcutExpansion::with_order(&[-2, 0, 2], ORD)
}

#[test]
fn clean_kernel_passes_both_layers() {
    let (sir, lattice) = toric_sir();
    assert_eq!(layer4(&sir, &lattice, &stage_a_tables()).unwrap(), None);
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    for j in [1, 2] {
        let series = stage_b(&sir, &lattice, j, &|t| t.clone()).unwrap();
        assert_eq!(layer5(&hir, j, &series), None, "J = {j}");
    }
}

#[test]
fn flipped_coefficient_is_rejected_at_its_order_by_the_closed_form() {
    let (sir, lattice) = toric_sir();
    let tables = stage_a_tables();
    // Sequences that act on the vacuum or on one particle: each is rejected at its length.
    for m in [
        vec![0],
        vec![-2, 2],
        vec![-2, 0, 2],
        vec![-2, 2, 0],
        vec![0, -2, 2],
        vec![-2, 0, 0, 2],
        vec![-2, 0, 2, 0],
        vec![0, -2, 0, 2],
        vec![0, 0, -2, 2],
    ] {
        let mutated = tables.with_flipped_sign(&m).expect("an entry of the table");
        assert_eq!(
            layer4(&sir, &lattice, &mutated).unwrap(),
            Some(m.len() as u32),
            "flipped C{m:?}"
        );
    }
    // These two change the vacuum energy on a ring and on chain segments differently, so
    // the kernel's linked-cluster check stops them before any oracle…
    for m in [vec![-2, -2, 2, 2], vec![-2, 2, -2, 2]] {
        let mutated = tables.with_flipped_sign(&m).unwrap();
        assert!(matches!(
            layer4(&sir, &lattice, &mutated),
            Err(ClusterError::Stabilizer(msg)) if msg.contains("order-4")
        ));
        // …and without that check the oracle rejects them at order 4 all the same.
        let _unchecked = weyl_series::fault::past_self_checks();
        assert_eq!(
            layer4(&sir, &lattice, &mutated).unwrap(),
            Some(4),
            "flipped C{m:?}"
        );
    }
    // A sequence that annihilates both the vacuum and a single particle is never
    // consulted in these blocks; flipping it changes no published number.
    let unused = tables.with_flipped_sign(&[2, -2]).unwrap();
    assert_eq!(layer4(&sir, &lattice, &unused).unwrap(), None);
    assert!(tables.with_flipped_sign(&[7]).is_none());
}

#[test]
fn flipped_coefficient_is_rejected_at_its_order_by_exact_diagonalization() {
    let (sir, lattice) = toric_sir();
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    let clean = stage_b(&sir, &lattice, 2, &|t| t.clone()).unwrap();
    for m in [vec![-2, 2], vec![-4, 4], vec![-2, 0, 2], vec![-4, 2, 2]] {
        let mutated = stage_b(&sir, &lattice, 2, &|t| {
            t.with_flipped_sign(&m).expect("an entry")
        })
        .unwrap();
        assert_eq!(lowest_difference(&clean, &mutated), Some(m.len() as u32));
        assert_eq!(
            layer5(&hir, 2, &mutated),
            Some(m.len() as u32),
            "flipped C{m:?}"
        );
    }
}

#[test]
fn dropped_cluster_length_is_rejected_at_that_order() {
    let (sir, lattice) = toric_sir();
    let tables = stage_a_tables();
    // A linked cluster of ℓ cells first contributes at order ℓ.
    for length in 2..=ORD {
        let _fault = inject(Fault::DropClusterLength(length));
        assert_eq!(
            layer4(&sir, &lattice, &tables).unwrap(),
            Some(length),
            "clusters of {length} cells and more dropped"
        );
    }
    // Longer than anything order 6 builds: nothing is dropped.
    let _fault = inject(Fault::DropClusterLength(ORD + 1));
    assert_eq!(layer4(&sir, &lattice, &tables).unwrap(), None);
}

/// The benchmark with every horizontal-edge qubit rotated by the phase gate (`X → Y`, `Z`
/// fixed). It is the same Hamiltonian in another basis, so the closed form applies
/// unchanged; unlike the original it is not a CSS model, and bringing its operators to
/// the stabilizer basis multiplies `X`- and `Z`-type factors on the same qubit.
fn rotated(sir: &SirModel) -> SirModel {
    let mut out = sir.clone();
    for t in &mut out.terms {
        for f in &mut t.local.factors {
            if f.sublattice == "h" && f.axis == PauliAxis::X {
                f.axis = PauliAxis::Y;
            }
        }
    }
    out
}

#[test]
fn wrong_pauli_phase_entry_is_rejected_at_first_order() {
    let (sir, lattice) = toric_sir();
    let tables = stage_a_tables();
    let rotated = rotated(&sir);
    // Basis independence, with a correct phase table.
    assert_eq!(layer4(&rotated, &lattice, &tables).unwrap(), None);
    {
        // The wrong entry gives one perturbation operator the wrong sign, which the
        // hopping amplitude linear in x exposes.
        let _fault = inject(Fault::PauliPhaseEntry);
        assert_eq!(layer4(&rotated, &lattice, &tables).unwrap(), Some(1));
    }
    // In the CSS form of the model the entry is never consulted with an odd count, and a
    // table entry that is not used cannot change a result.
    let _fault = inject(Fault::PauliPhaseEntry);
    assert_eq!(layer4(&sir, &lattice, &tables).unwrap(), None);
}

#[test]
fn missing_stabilizer_generator_is_rejected_where_the_damage_starts() {
    use weyl_series::fault::inject_past_self_checks;
    let (sir, lattice) = toric_sir();
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    // Stage A: an operator that flips one P instead of two changes Q by an odd amount,
    // which the kernel's selection rule refuses outright.
    for nth in 0..3 {
        let _fault = inject(Fault::MissingGenerator(nth));
        assert!(matches!(
            layer4(&sir, &lattice, &stage_a_tables()),
            Err(ClusterError::SelectionRule { .. })
        ));
    }
    // Stage B at J = 1 admits odd ΔQ, so the mutated kernel runs. Its own linked-cluster
    // check notices…
    let clean = stage_b(&sir, &lattice, 1, &|t| t.clone()).unwrap();
    for nth in 0..3 {
        {
            let _fault = inject(Fault::MissingGenerator(nth));
            assert!(matches!(
                stage_b(&sir, &lattice, 1, &|t| t.clone()),
                Err(ClusterError::Stabilizer(_))
            ));
        }
        // …and with that check off, exact diagonalization rejects the series at the
        // order where they first differ from the clean ones.
        let mutated = {
            let _fault = inject_past_self_checks(Fault::MissingGenerator(nth));
            stage_b(&sir, &lattice, 1, &|t| t.clone()).unwrap()
        };
        let start = lowest_difference(&clean, &mutated).expect("the mutation changes the series");
        assert_eq!(
            layer5(&hir, 1, &mutated),
            Some(start),
            "generator {nth} lost"
        );
    }
}
