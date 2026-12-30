//! End-to-end TIR roundtrip tests: `weylc` → `weyl-oracle` → `TirKernel` JSON → `weyl-ffi`.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_ffi::Kernels;
use weyl_ffi::dense::{Jacobi, SymmetricEigen, dense_matrix};
use weyl_num::Rational;
use weyl_oracle::{EdOracle, SparseKernelError};
use weyl_tir::{BasisKind, Precision, SparseEntries, TirKernel};
use weylc::{CompileSession, PlanOverrides};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");
const HUBBARD: &str = include_str!("../../../examples/hubbard_dimer_sw.weyl");
const HEISENBERG: &str = include_str!("../../../examples/heisenberg_dimer_sw.weyl");
const RABI: &str = include_str!("../../../examples/rabi_sw.weyl");

#[test]
fn pauli_cylinder_matvec_tir_ffi_roundtrip() {
    // Minimal 1-site boundary field model on a 1x1 cylinder: H = -Z_{d_0} - (3/4) X_{d_0}.
    // Every eigenvalue is ±sqrt(1 + (3/4)^2) = ±5/4 = ±1.25 with equal degeneracy.
    let source = "\
model  Boundary single-qubit field

given  Λ  : square lattice on a cylinder (circumference L, height W)
given  ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given  ∂top : smooth termination of Λ at y = W
given  σ  : qubit on edges(Λ)
given  x  : small parameter

define H₀ ≔ − Σ_i σᶻ_{d_i}
define V  ≔ − x Σ_i σˣ_{d_i}
define H  ≔ H₀ + V
";
    let session = CompileSession::from_source("boundary_field.weyl", source);
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);

    let mut point = BTreeMap::new();
    point.insert(SmolStr::new("x"), Rational::new_i64(3, 4).unwrap());
    point.insert(SmolStr::new("L"), Rational::from_i64(1));
    point.insert(SmolStr::new("W"), Rational::from_i64(1));

    let kernel = EdOracle::build_microscopic_matvec(
        &sir,
        &checked.hir.lattice,
        1,
        1,
        &point,
        Precision::F64,
    )
    .expect("microscopic MatVec should build cleanly");
    assert!(matches!(kernel, TirKernel::MatVec { .. }));

    let json = serde_json::to_string(&kernel).unwrap();
    let ffi = Kernels::from_json(&json).unwrap();
    let dim = ffi.size(0).unwrap();
    assert!(dim >= 2 && dim <= 64 && dim.is_power_of_two(), "dim={dim}");

    let (n, mat) = dense_matrix(&ffi, 0).unwrap();
    assert_eq!(n, dim);
    let evals = Jacobi.eigenvalues(n, &mat).unwrap();
    let half = dim / 2;
    for &e in &evals[..half] {
        assert!((e - (-1.25)).abs() < 1e-12, "expected -1.25, got {e}");
    }
    for &e in &evals[half..] {
        assert!((e - 1.25).abs() < 1e-12, "expected +1.25, got {e}");
    }
}

#[test]
fn ed_oracle_pass_publishes_matvec_tir_kernel() {
    let mut plan = PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 4, "alt_order": 3 }),
    );
    plan.insert(
        "oracle.ed".into(),
        serde_json::json!({ "size_l": 8, "order": 3, "rays": [["1", "0", "0"]] }),
    );
    let report = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .expect("toric_boundary pipeline should succeed");

    let matvec = report
        .tir_kernels
        .iter()
        .find(|k| matches!(k, TirKernel::MatVec { .. }))
        .expect("EdOraclePass should publish a TirKernel::MatVec");

    let json = serde_json::to_string(matvec).unwrap();
    let ffi = Kernels::from_json(&json).unwrap();
    let dim = ffi.size(0).unwrap();
    assert!(dim > 0 && dim.is_power_of_two());

    // Apply to a single basis vector e_0 and confirm FFI agrees with the TIR reference.
    let mut unit = vec![0.0f64; dim];
    unit[0] = 1.0;
    let via_ffi = ffi.apply(0, &unit).unwrap();
    let via_tir = matvec.apply_f64(&unit).unwrap();
    assert_eq!(via_ffi.len(), dim);
    for (a, b) in via_ffi.iter().zip(&via_tir) {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(via_ffi.iter().any(|&x| x.abs() > 0.0));
}

#[test]
fn hubbard_dimer_sparse_matrix_tir_ffi_roundtrip() {
    let session = CompileSession::from_source("hubbard_dimer_sw.weyl", HUBBARD);
    let (sir, _) = session.lower_sir().expect("hubbard dimer lowers to SIR");
    let bare = sir.fermi[0]
        .numeric()
        .expect("hubbard dimer has numeric coefficients");

    let mut point = BTreeMap::new();
    point.insert(SmolStr::new("t"), Rational::new_i64(1, 4).unwrap());

    let kernel = EdOracle::build_cluster_sparse_kernel(bare, &point, 0, Precision::F64)
        .expect("hubbard dimer SparseMatrix should build cleanly");
    match &kernel {
        TirKernel::SparseMatrix {
            label,
            basis_kind,
            dim,
            entries,
            ..
        } => {
            assert!(label.contains("t=1/4"), "{label}");
            assert_eq!(*basis_kind, BasisKind::Fock);
            assert_eq!(*dim, 16);
            assert!(matches!(entries, SparseEntries::Exact(_)));
        }
        other => panic!("expected SparseMatrix, got {other:?}"),
    }

    let json = serde_json::to_string(&kernel).unwrap();
    let ffi = Kernels::from_json(&json).unwrap();
    assert_eq!(ffi.size(0).unwrap(), 16);
    assert!(ffi.describe(0).unwrap().contains("Fock"));

    let (n, mat) = dense_matrix(&ffi, 0).unwrap();
    assert_eq!(n, 16);
    let evals = Jacobi.eigenvalues(n, &mat).unwrap();
    let s = 2.0f64.sqrt();
    // Exact 16-state Fock-space spectrum of the Hubbard dimer at U = 1, t = 1/4.
    let expected = [
        -0.25,
        -0.25,
        (1.0 - s) / 2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.25,
        0.25,
        0.75,
        0.75,
        1.0,
        (1.0 + s) / 2.0,
        1.25,
        1.25,
        2.0,
    ];
    for (i, (got, want)) in evals.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "eigenvalue {i}: got {got}, expected {want}"
        );
    }

    // Half-filled 2-particle sector restriction yields the exact 6-state subspace.
    let sector_kernel = EdOracle::build_cluster_sparse_kernel_in_sector(
        bare,
        &point,
        0,
        Some(2),
        Precision::F64,
    )
    .expect("half-filled Hubbard dimer SparseMatrix should build cleanly");
    match &sector_kernel {
        TirKernel::SparseMatrix { label, dim, entries, .. } => {
            assert!(label.contains("particles=2"), "{label}");
            assert_eq!(*dim, 6);
            assert!(matches!(entries, SparseEntries::Exact(_)));
        }
        other => panic!("expected SparseMatrix, got {other:?}"),
    }
    let sector_ffi =
        Kernels::from_json(&serde_json::to_string(&sector_kernel).unwrap()).unwrap();
    let (sn, smat) = dense_matrix(&sector_ffi, 0).unwrap();
    assert_eq!(sn, 6);
    let sevals = Jacobi.eigenvalues(sn, &smat).unwrap();
    let expected_sector = [(1.0 - s) / 2.0, 0.0, 0.0, 0.0, 1.0, (1.0 + s) / 2.0];
    for (i, (got, want)) in sevals.iter().zip(expected_sector).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "half-filled eigenvalue {i}: got {got}, expected {want}"
        );
    }
}

#[test]
fn heisenberg_and_rabi_sparse_matrix_tir_ffi_roundtrip() {
    // 1. Spin-1/2 Heisenberg dimer chain at λ = 0: two decoupled dimers with eigenvalues
    //    {-3/2 (x1), -1/2 (x6), +1/2 (x9)}.
    let heis_session = CompileSession::from_source("heisenberg_dimer_sw.weyl", HEISENBERG);
    let (heis_sir, _) = heis_session
        .lower_sir()
        .expect("heisenberg dimer lowers to SIR");
    let heis_bare = heis_sir.fermi[0]
        .numeric()
        .expect("heisenberg dimer is numeric");
    let mut heis_point = BTreeMap::new();
    heis_point.insert(SmolStr::new("λ"), Rational::zero());
    let heis_kernel =
        EdOracle::build_cluster_sparse_kernel(heis_bare, &heis_point, 0, Precision::F64)
            .expect("heisenberg SparseMatrix should build cleanly");
    let heis_ffi = Kernels::from_json(&serde_json::to_string(&heis_kernel).unwrap()).unwrap();
    let (n, mat) = dense_matrix(&heis_ffi, 0).unwrap();
    assert_eq!(n, 16);
    let evals = Jacobi.eigenvalues(n, &mat).unwrap();
    let expected = [
        -1.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    ];
    for (i, (got, want)) in evals.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "heisenberg eigenvalue {i}: got {got}, expected {want}"
        );
    }

    // 2. Mixed fermion + boson quantum Rabi model at g = 1/4:
    //    - untruncated (max_boson_occ = 0) must be rejected;
    //    - max_boson_occ = 1 has only sqrt(1) = 1 ladder factors and succeeds as Exact;
    //    - max_boson_occ = 2 introduces irrational sqrt(2) ladder factors, so the exact
    //      builder must reject it while build_cluster_sparse_kernel_approx succeeds with
    //      SparseEntries::ApproxF64 on the exact 36-state basis (2^2 fermions x 3^2 bosons).
    let rabi_session = CompileSession::from_source("rabi_sw.weyl", RABI);
    let (rabi_sir, _) = rabi_session.lower_sir().expect("rabi lowers to SIR");
    let rabi_bare = rabi_sir.fermi[0].numeric().expect("rabi is numeric");
    let mut rabi_point = BTreeMap::new();
    rabi_point.insert(SmolStr::new("g"), Rational::new_i64(1, 4).unwrap());

    let untrunc_err =
        EdOracle::build_cluster_sparse_kernel(rabi_bare, &rabi_point, 0, Precision::F64)
            .unwrap_err();
    assert!(
        matches!(untrunc_err, SparseKernelError::UnboundedBosonMode { .. }),
        "{untrunc_err}"
    );

    let rabi_exact_1 =
        EdOracle::build_cluster_sparse_kernel(rabi_bare, &rabi_point, 1, Precision::F64)
            .expect("Rabi at max_boson_occ = 1 has rational ladder factors");
    assert!(matches!(
        rabi_exact_1,
        TirKernel::SparseMatrix {
            dim: 16,
            entries: SparseEntries::Exact(_),
            ..
        }
    ));

    let exact_err =
        EdOracle::build_cluster_sparse_kernel(rabi_bare, &rabi_point, 2, Precision::F64)
            .unwrap_err();
    assert!(
        matches!(
            exact_err,
            SparseKernelError::IrrationalLadderFactor { .. }
        ),
        "expected irrational ladder factor rejection, got: {exact_err}"
    );

    let dd_err = EdOracle::build_cluster_sparse_kernel_approx(
        rabi_bare,
        &rabi_point,
        2,
        Precision::DoubleDouble,
    )
    .unwrap_err();
    assert!(
        matches!(dd_err, SparseKernelError::InvalidPrecision(ref msg) if msg.contains("DoubleDouble")),
        "{dd_err}"
    );

    let rabi_kernel =
        EdOracle::build_cluster_sparse_kernel_approx(rabi_bare, &rabi_point, 2, Precision::F64)
            .expect("approx Rabi SparseMatrix should build cleanly");
    match &rabi_kernel {
        TirKernel::SparseMatrix {
            label,
            basis_kind,
            dim,
            entries,
            ..
        } => {
            assert!(label.contains("g=1/4") && label.contains("boson_cutoff=2"), "{label}");
            assert_eq!(*basis_kind, BasisKind::Fock);
            assert_eq!(*dim, 36);
            assert!(matches!(entries, SparseEntries::ApproxF64(_)));
        }
        other => panic!("expected SparseMatrix, got {other:?}"),
    }

    let rabi_ffi = Kernels::from_json(&serde_json::to_string(&rabi_kernel).unwrap()).unwrap();
    let (rn, rmat) = dense_matrix(&rabi_ffi, 0).unwrap();
    assert_eq!(rn, 36);

    // Direct verification of the irrational off-diagonal sqrt(2) transition amplitude:
    // V = g (c†_2 c_1 + c†_1 c_2)(a_1 + a†_1) maps |c_1; n_1=1, n_2=0> (index 1*9 + 1*3 + 0 = 12)
    // to |c_2; n_1=2, n_2=0> (index 2*9 + 2*3 + 0 = 24) with amplitude g * sqrt(2) = sqrt(2)/4.
    let expected_sqrt2_amp = 2.0f64.sqrt() / 4.0;
    assert!(
        (rmat[24 * 36 + 12] - expected_sqrt2_amp).abs() < 1e-14,
        "expected <c_2;2,0|H|c_1;1,0> = {expected_sqrt2_amp}, got {}",
        rmat[24 * 36 + 12]
    );
    assert!(
        (rmat[12 * 36 + 24] - expected_sqrt2_amp).abs() < 1e-14,
        "expected <c_1;1,0|H|c_2;2,0> = {expected_sqrt2_amp}, got {}",
        rmat[12 * 36 + 24]
    );

    let revals = Jacobi.eigenvalues(rn, &rmat).unwrap();
    // Average eigenvalue of a†_1 a_1 on {0, 1, 2} is 1 and of 2 n_2 - 2 n_1 is 0 => Tr(H) = 36.
    let trace: f64 = revals.iter().sum();
    assert!(
        (trace - 36.0).abs() < 1e-11,
        "expected trace 36, got {trace}"
    );
    let v: Vec<f64> = (0..rn).map(|i| (i as f64 + 1.0) * 0.25).collect();
    let hv = rabi_ffi.apply(0, &v).unwrap();
    for i in 0..rn {
        let dot: f64 = (0..rn).map(|j| rmat[i * rn + j] * v[j]).sum();
        assert!((hv[i] - dot).abs() < 1e-12);
    }
}

#[test]
fn approx_sparse_kernel_rejects_tiny_particle_nonconserving_term() {
    let session = CompileSession::from_source("hubbard_dimer_sw.weyl", HUBBARD);
    let (sir, _) = session.lower_sir().expect("hubbard dimer lowers to SIR");
    let mut perturbed = sir.fermi[0]
        .numeric()
        .expect("hubbard dimer has numeric coefficients")
        .clone();

    // Add a 10^-14 pairing term that violates fermion number conservation.
    let tiny = weyl_canonical::CRational::ratio(1, 100_000_000_000_000);
    perturbed.h0.push(weyl_hir::FermiTerm {
        coeff: tiny.clone(),
        create: vec![0, 1],
        annihilate: vec![],
        bose: vec![],
        spin: vec![],
    });
    perturbed.h0.push(weyl_hir::FermiTerm {
        coeff: tiny,
        create: vec![],
        annihilate: vec![1, 0],
        bose: vec![],
        spin: vec![],
    });

    let mut point = BTreeMap::new();
    point.insert(SmolStr::new("t"), Rational::new_i64(1, 4).unwrap());

    let err = EdOracle::build_cluster_sparse_kernel_approx_in_sector(
        &perturbed,
        &point,
        0,
        Some(2),
        Precision::F64,
    )
    .unwrap_err();
    assert_eq!(
        err,
        SparseKernelError::ParticleNumberNotConserved { particles: 2 }
    );
}
