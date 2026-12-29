use weyl_hir::ParamPoly;
use weyl_num::Rational;
use weyl_series::PcutExpansion;
use weyl_series::cluster::{EvalOpts, ParamRoles, operator_cluster_series};
use weylc::CompileSession;

#[test]
fn honeycomb_with_unequal_site_energies_has_one_lowest_state_per_cell() {
    let source = include_str!("../../../examples/ising_honeycomb_pcut.weyl");
    let checked = CompileSession::from_source("honeycomb.weyl", source).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let (mut sir, _) = weyl_hir::lower_to_sir(&checked.hir);
    // Doubling the field on the second site separates its excitation from
    // the one-quantum subspace. A single bond cannot hop within that subspace.
    let second = sir
        .terms
        .iter_mut()
        .filter(|t| t.tags.is_unperturbed)
        .nth(1)
        .unwrap();
    second.coeff = ParamPoly::constant(Rational::from_i64(-2));
    let (_, band) = operator_cluster_series(
        &sir,
        &checked.hir.lattice,
        &ParamRoles::single("J", &[], &[]),
        2,
        &PcutExpansion::with_order(&[-3, -1, 1, 3], 2),
        &EvalOpts::default(),
    )
    .unwrap();
    assert!(band.off_diagonal.is_none());
    assert_eq!(band.epsilon_0, 2);
    assert!(band.hops.values().all(|h| h[1].is_zero()));
    // At Γ the three incident bonds change the diagonal by 3(-1/2 + 1/6).
    // Six two-bond paths contribute -1/2 - 1/6 each.
    assert_eq!(
        band.band_terms(false, false)[&vec![2]],
        Rational::from_i64(-5)
    );
}

const LIEB: &str = include_str!("../../../examples/lieb_xy_pcut.weyl");

fn xy_band(src: &str) -> weyl_series::cluster::HoppingSeries {
    let checked = CompileSession::from_source("xy.weyl", src).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);
    operator_cluster_series(
        &sir,
        &checked.hir.lattice,
        &ParamRoles::single("J", &[], &[]),
        2,
        &PcutExpansion::with_order(&[-2, 0, 2], 2),
        &EvalOpts::default(),
    )
    .unwrap()
    .1
}

#[test]
fn lieb_matrix_and_partial_rational_spectrum() {
    let band = xy_band(LIEB);
    assert_eq!(band.dimension(), 3);
    let m = band.bloch_matrix();
    for a in 0..3 {
        for b in 0..3 {
            let entry = &m[a][b];
            assert!(entry.imaginary.is_empty());
            assert_eq!(
                entry.real.len(),
                if a == b {
                    1
                } else if a == 0 || b == 0 {
                    2
                } else {
                    0
                }
            );
            for (&[x, y], terms) in &entry.real {
                assert_eq!(terms, &m[b][a].real[&[-x, -y]]);
                assert_eq!(terms.len(), 1);
                if a == b {
                    assert_eq!(terms[&vec![0]], Rational::from_i64(2));
                } else {
                    assert_eq!(terms[&vec![1]], Rational::from_i64(-2));
                }
            }
        }
    }
    let flat = Ok(vec![
        Rational::from_i64(2),
        Rational::zero(),
        Rational::zero(),
    ]);
    assert_eq!(band.branches(true).unwrap(), vec![flat.clone(); 3]);
    let gamma = band.branches(false).unwrap();
    assert!(gamma[0].is_err() && gamma[2].is_err());
    assert_eq!(gamma[1], flat);
    let run = CompileSession::from_source("lieb.weyl", LIEB)
        .run_pipeline()
        .unwrap();
    for name in ["Δ.band1", "Eπ", "Eπ.band1", "Eπ.upper"] {
        assert!(run.series.iter().any(|s| s.name == name), "{name}");
    }
    assert!(
        !run.series
            .iter()
            .any(|s| s.name == "Δ" || s.name == "Δ.upper")
    );
}

#[test]
fn unequal_diagonals_with_rational_splitting() {
    // Four A-B neighbours, three A-A directions. At Γ the first-order
    // matrix is -2 [[6,4],[4,0]] and XX+YY preserves flip number exactly.
    let src = LIEB.replace(",(0,1)) bonds", ") bonds").replace(
        "(1,3,0,0),(1,2,−1,0),(1,3,0,−1)",
        "(1,2,−1,0),(1,2,0,−1),(1,2,−1,−1),(1,1,1,0),(1,1,0,1),(1,1,1,1)",
    );
    let band = xy_band(&src);
    assert_eq!(band.dimension(), 2);
    assert!(band.matrix.is_some());
    for (i, first) in [-16, 4].into_iter().enumerate() {
        assert_eq!(
            band.branches(false).unwrap()[i],
            Ok([2, first, 0].map(Rational::from_i64).to_vec())
        );
    }
}

#[test]
fn lieb_exact_complex_phase_and_invalid_input() {
    use weyl_canonical::CRational as C;
    let band = xy_band(LIEB);
    let branches = band
        .branches_at([C::i(), C::i()], &[Rational::one()])
        .unwrap();
    for (i, first) in [-4, 0, 4].into_iter().enumerate() {
        assert_eq!(
            branches[i],
            Ok([2, first, 0].map(Rational::from_i64).to_vec())
        );
    }
    assert!(
        band.branches_at([C::zero(), C::one()], &[Rational::one()])
            .is_err()
    );
    let mut wrong = band;
    wrong.matrix.as_mut().unwrap()[0][1].real.clear();
    assert!(wrong.branches(false).unwrap_err().contains("non-Hermitian"));
}

#[test]
fn complex_directed_hops_survive_prefix_extension() {
    use weyl_series::cluster::one_particle_series_extending;
    // An oriented spin current is Hermitian. Each link exchanges a flip
    // with amplitude ±2i and never creates a pair.
    let src = include_str!("../../../examples/ising_honeycomb_pcut.weyl")
        .replace("σˣ_i σˣ_j", "σˣ_i σʸ_j + J Σ_⟨i,j⟩ σʸ_i σˣ_j");
    let checked = CompileSession::from_source("current.weyl", src).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);
    let roles = ParamRoles::single("J", &[], &[]);
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let opts = EvalOpts::default();
    let lat = &checked.hir.lattice;
    let (vac, full) = operator_cluster_series(&sir, lat, &roles, 2, &tables, &opts).unwrap();
    let extend = |order, prefix| {
        one_particle_series_extending(&sir, lat, &roles, order, &tables, &vac, &opts, prefix)
            .unwrap()
    };
    let zero = extend(0, None);
    assert!(zero.off_diagonal.is_some());
    let first = extend(1, Some(zero));
    let m = first.matrix.as_ref().unwrap();
    assert_eq!(m[0][1].imaginary.len(), 3);
    for (&[x, y], terms) in &m[0][1].imaginary {
        assert_eq!(
            terms[&vec![1]],
            -m[1][0].imaginary[&[-x, -y]][&vec![1]].clone()
        );
    }
    let second = extend(2, Some(first));
    assert_eq!(second.matrix, full.matrix);
    for (branch, first) in second.branches(false).unwrap().iter().zip([-6, 6]) {
        assert_eq!(
            branch.as_ref().unwrap(),
            &[2, first, 0].map(Rational::from_i64)
        );
    }
}

#[test]
fn cli_explains_each_unresolved_branch() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_weylc"))
        .args([
            "run",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../examples/lieb_xy_pcut.weyl"
            ),
        ])
        .output()
        .unwrap();
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{report}");
    for name in ["Δ", "Δ.upper"] {
        assert!(
            report.contains(&format!(
                "{name}: Bloch eigenvalue at order 1 has no certified rational root"
            )),
            "{report}"
        );
    }
    assert!(report.contains("Δ.band1 = 2"));
}

fn periodic_band(
    fields: &str,
    h0: &str,
    v: &str,
    names: &[&str],
) -> weyl_series::cluster::HoppingSeries {
    use weyl_series::cluster::{one_particle_series_extending, vacuum_energy_series};
    let src = format!(
        "model Periodic hopping
units h = 1
given Λ : periodic chain of L sites
given {fields} : qubit on vertices(Λ)
given h : energy
given J : small parameter
define H₀ ≔ − h Σ_i {h0}
define V ≔ J Σ_i ({v})
define H ≔ H₀ + V
claim H : Hermitian
expand H_eff ≔ pCUT of H around H₀ to total order 2 in (J)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ ≔ ω(0)
define Eπ ≔ ω(π)
"
    );
    let checked = CompileSession::from_source("chain.weyl", &src).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let run = CompileSession::from_source("chain.weyl", &src)
        .run_pipeline()
        .unwrap();
    for name in names {
        assert!(
            run.series.iter().any(|s| s.name == *name),
            "{name}: {:?}",
            run.series.iter().map(|s| &s.name).collect::<Vec<_>>()
        );
    }
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);
    let lat = &checked.hir.lattice;
    let roles = ParamRoles::single("J", &[], &[]);
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let opts = EvalOpts::default();
    let vac = vacuum_energy_series(&sir, lat, &roles, 2, &tables, None).unwrap();
    let extend = |order, prefix| {
        one_particle_series_extending(&sir, lat, &roles, order, &tables, &vac, &opts, prefix)
            .unwrap()
    };
    let full = extend(2, None);
    let resumed = extend(2, Some(extend(1, None)));
    assert_eq!(resumed.reached, 2);
    assert_eq!(resumed.bloch_matrix(), full.bloch_matrix());
    full
}

#[test]
fn periodic_ladder_has_two_dispersive_branches() {
    let band = periodic_band(
        "σ, τ",
        "(σᶻ_i + τᶻ_i)",
        "σˣ_i σˣ_{i+1} + σʸ_i σʸ_{i+1} + τˣ_i τˣ_{i+1} + τʸ_i τʸ_{i+1} + σˣ_i τˣ_i + σʸ_i τʸ_i",
        &["Δ", "Δ.upper", "Eπ", "Eπ.upper"],
    );
    assert_eq!(band.dimension(), 2);
    let matrix = band.bloch_matrix();
    for a in 0..2 {
        assert_eq!(
            matrix[a][1 - a].real[&[0, 0]][&vec![1]],
            Rational::from_i64(2)
        );
        for d in [-1, 1] {
            assert_eq!(matrix[a][a].real[&[d, 0]][&vec![1]], Rational::from_i64(2));
        }
    }
    for (pi, slopes) in [(false, [2, 6]), (true, [-6, -2])] {
        assert_eq!(
            band.branches(pi).unwrap(),
            slopes.map(|s| Ok([2, s, 0].map(Rational::from_i64).to_vec()))
        );
    }
}

#[test]
fn periodic_current_has_conjugate_hops_and_real_dispersion() {
    use weyl_canonical::CRational as C;
    let band = periodic_band(
        "σ",
        "σᶻ_i",
        "σˣ_i σʸ_{i+1} − σʸ_i σˣ_{i+1}",
        &["ω.t[0,0;1,0].im", "ω.t[0,0;-1,0].im"],
    );
    let matrix = band.bloch_matrix();
    let hops = &matrix[0][0].imaginary;
    assert_eq!(hops.len(), 2);
    for d in [-1, 1] {
        assert_eq!(
            hops[&[d, 0]][&vec![1]],
            Rational::from_i64(2 * i64::from(d))
        );
    }
    for (phase, slope) in [(C::i(), -4), (C::i().conj(), 4)] {
        assert_eq!(
            band.branches_at([phase, C::one()], &[Rational::one()])
                .unwrap(),
            vec![Ok([2, slope, 0].map(Rational::from_i64).to_vec())]
        );
    }
}
