//! The boundary from both sides: Rust API, the C interface driven by a C program, the
//! foreign eigensolvers, and the Python module — each where its feature and its
//! toolchain are present.

use std::path::{Path, PathBuf};
use std::process::Command;

use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_ffi::dense::{
    DEFAULT_MAX_DENSE_BYTES, Jacobi, SymmetricEigen, backends, cross_check, dense_matrix,
    dense_matrix_with_limit,
};
use weyl_ffi::{FfiError, Kernels};
use weyl_num::Rational;
use weyl_tir::{ApproxF64, BasisKind, PauliTerm, Precision, SectorBasis, SparseEntries, TirKernel};

fn term(num: i64, den: i64, spec: &[(u32, PauliAxis)]) -> PauliTerm {
    let (phase, word) = PauliWord::from_factors(spec.iter().copied());
    assert_eq!(phase, Phase::default());
    PauliTerm {
        coeff: Rational::new_i64(num, den).unwrap(),
        phase,
        word,
    }
}

/// The transverse-field Ising chain on four sites with open ends, h = 1/2, a series
/// table and a two-variable series.
fn fixture() -> Kernels {
    let mut terms = Vec::new();
    for i in 0..3 {
        terms.push(term(-1, 1, &[(i, PauliAxis::Z), (i + 1, PauliAxis::Z)]));
    }
    for i in 0..4 {
        terms.push(term(-1, 2, &[(i, PauliAxis::X)]));
    }
    let matvec = TirKernel::MatVec {
        basis: SectorBasis::full(4),
        terms,
        precision: Precision::F64,
    };
    let q = |n, d| Rational::new_i64(n, d).unwrap();
    let series = TirKernel::SeriesTable {
        var: "x".to_string(),
        coeffs: vec![q(1, 1), q(-1, 2), q(3, 8)],
        err: Default::default(),
    };
    let multi = TirKernel::multi_series(
        vec!["x".to_string(), "y".to_string()],
        [(vec![1, 0], q(2, 1)), (vec![1, 2], q(-1, 3))],
        Default::default(),
    );
    Kernels::new(vec![series, matvec, multi])
}

#[test]
fn operator_evaluation_retains_the_exact_basis_element() {
    let operator = weyl_tir::ClusterOperator {
        source: "H_eff".into(),
        label: "c†".into(),
        modes: vec!["a".into()],
        bose_modes: vec![],
        spins: vec![],
        terms: vec![weyl_tir::ClusterMonomial {
            create: vec![0],
            annihilate: vec![],
            bose: vec![],
            spin: vec![],
            re: Rational::one(),
            im: Rational::zero(),
        }],
    };
    let ks = Kernels::new(vec![TirKernel::OperatorSeries {
        operator: operator.clone(),
        vars: vec!["x".into()],
        terms: vec![(vec![2], Rational::one())],
        err: Default::default(),
    }]);
    assert!(matches!(ks.eval_at(0, &[3.]), Err(FfiError::Kind { .. })));
    let (value, encoded) = ks.eval_operator_at(0, &[3.]).unwrap();
    assert_eq!(value, 9.);
    assert_eq!(
        serde_json::from_str::<weyl_tir::ClusterOperator>(&encoded).unwrap(),
        operator
    );
}

#[test]
fn kernels_round_trip_and_evaluate() {
    let kernels = fixture();
    let again = Kernels::from_json(&kernels.to_json()).unwrap();
    assert_eq!(again, kernels);
    assert_eq!(
        (
            again.len(),
            again.size(0).unwrap(),
            again.size(1).unwrap(),
            again.size(2).unwrap()
        ),
        (3, 3, 16, 2)
    );
    assert_eq!(again.eval(0, 2.0).unwrap(), 1.0 - 1.0 + 1.5);
    assert!((again.eval_at(2, &[3.0, 2.0]).unwrap() - (6.0 - 4.0)).abs() < 1e-12);
    assert!(again.describe(1).unwrap().contains("16 states"));
    // One kernel alone is accepted too; other text is not.
    let single = serde_json::to_string(kernels.get(0).unwrap()).unwrap();
    assert_eq!(Kernels::from_json(&single).unwrap().len(), 1);
    assert!(matches!(
        Kernels::from_json("{\"what\": 1}"),
        Err(FfiError::Json(_))
    ));
    // Errors are values.
    assert!(matches!(again.eval(1, 0.0), Err(FfiError::Kind { .. })));
    assert!(matches!(
        again.apply(1, &[0.0; 3]),
        Err(FfiError::Length {
            expected: 16,
            found: 3
        })
    ));
    assert!(matches!(
        again.get(7),
        Err(FfiError::Index { index: 7, len: 3 })
    ));
    let precise = match kernels.get(1).unwrap().clone() {
        TirKernel::MatVec { basis, terms, .. } => TirKernel::MatVec {
            basis,
            terms,
            precision: Precision::DoubleDouble,
        },
        _ => unreachable!(),
    };
    assert_eq!(
        Kernels::new(vec![precise]).apply(0, &[0.0; 16]),
        Err(FfiError::Precision)
    );
}

#[test]
fn sparse_matrix_roundtrip_apply_dense_and_validation() {
    // Wire backwards compatibility: SectorBasis JSON without `kind` defaults to Qubit.
    let legacy_basis: SectorBasis =
        serde_json::from_str(r#"{"n_qubits":1,"label":"full(1q)","states":[0,1]}"#).unwrap();
    assert_eq!(legacy_basis.kind, BasisKind::Qubit);

    let q = |n, d| Rational::new_i64(n, d).unwrap();
    // [[0, -1], [-1, 1]], exact eigenvalues (1 ± sqrt(5)) / 2.
    let sparse = TirKernel::SparseMatrix {
        label: "hubbard_2x2".into(),
        basis_kind: BasisKind::Fock,
        dim: 2,
        entries: SparseEntries::Exact(vec![(0, 1, q(-1, 1)), (1, 0, q(-1, 1)), (1, 1, q(1, 1))]),
        precision: Precision::F64,
    };
    let ks = Kernels::new(vec![sparse.clone()]);
    let again = Kernels::from_json(&ks.to_json()).unwrap();
    assert_eq!(again, ks);
    assert_eq!(again.size(0).unwrap(), 2);
    let desc = again.describe(0).unwrap();
    assert!(desc.contains("Fock") && desc.contains("2 states"), "{desc}");

    let applied = again.apply(0, &[2.0, 3.0]).unwrap();
    assert!((applied[0] - (-3.0)).abs() < 1e-12);
    assert!((applied[1] - 1.0).abs() < 1e-12);

    let (n, a) = dense_matrix(&again, 0).unwrap();
    assert_eq!(n, 2);
    let evals = Jacobi.eigenvalues(n, &a).unwrap();
    let expected = [(1.0 - 5.0f64.sqrt()) / 2.0, (1.0 + 5.0f64.sqrt()) / 2.0];
    assert!((evals[0] - expected[0]).abs() < 1e-12);
    assert!((evals[1] - expected[1]).abs() < 1e-12);
    let (_, worst) = cross_check(&again, 0).unwrap();
    assert!(worst < 1e-10, "{worst:e}");

    // MPS export rejects SparseMatrix cleanly.
    assert!(matches!(
        again.pauli_hamiltonian(0),
        Err(FfiError::Kind {
            expected: "matvec kernel",
            found: "sparse matrix",
        })
    ));

    // Length, precision, shape, and symmetry rejections.
    assert_eq!(
        again.apply(0, &[1.0, 2.0, 3.0]),
        Err(FfiError::Length {
            expected: 2,
            found: 3
        })
    );
    let dd = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "dd".into(),
        basis_kind: BasisKind::Spin,
        dim: 2,
        entries: SparseEntries::Exact(vec![(0, 0, q(1, 1))]),
        precision: Precision::DoubleDouble,
    }]);
    assert_eq!(dd.apply(0, &[1.0, 0.0]), Err(FfiError::Precision));
    assert_eq!(dense_matrix(&dd, 0), Err(FfiError::Precision));

    let bad_shape = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "oob".into(),
        basis_kind: BasisKind::Qudit,
        dim: 2,
        entries: SparseEntries::Exact(vec![(0, 2, q(1, 1))]),
        precision: Precision::F64,
    }]);
    assert!(matches!(
        bad_shape.apply(0, &[1.0, 0.0]),
        Err(FfiError::Backend { .. })
    ));
    assert!(matches!(
        dense_matrix(&bad_shape, 0),
        Err(FfiError::Backend { .. })
    ));

    let asym = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "asym".into(),
        basis_kind: BasisKind::Fock,
        dim: 2,
        entries: SparseEntries::Exact(vec![(0, 1, q(1, 1)), (1, 0, q(2, 1))]),
        precision: Precision::F64,
    }]);
    assert!(matches!(
        dense_matrix(&asym, 0),
        Err(FfiError::NotSymmetric { .. })
    ));

    // Explicitly approximate f64 entries roundtrip, apply, and diagonalize cleanly.
    let s2 = ApproxF64::new(2.0f64.sqrt()).unwrap();
    let approx = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "rabi_2x2".into(),
        basis_kind: BasisKind::Fock,
        dim: 2,
        entries: SparseEntries::ApproxF64(vec![(0, 1, s2), (1, 0, s2)]),
        precision: Precision::F64,
    }]);
    let approx_rt = Kernels::from_json(&approx.to_json()).unwrap();
    assert_eq!(approx_rt, approx);
    assert!(approx_rt.describe(0).unwrap().contains("approx_f64"));
    let (an, amat) = dense_matrix(&approx_rt, 0).unwrap();
    let aevals = Jacobi.eigenvalues(an, &amat).unwrap();
    assert!((aevals[0] + 2.0f64.sqrt()).abs() < 1e-12);
    assert!((aevals[1] - 2.0f64.sqrt()).abs() < 1e-12);
}

#[test]
fn from_json_rejects_invalid_sparse_matrix_shapes_at_boundary() {
    // ApproxF64 entries claiming DoubleDouble precision must fail immediately on from_json.
    let bad_dd_approx = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "bad_dd_approx".into(),
        basis_kind: BasisKind::Fock,
        dim: 2,
        entries: SparseEntries::ApproxF64(vec![(0, 0, ApproxF64::new(1.0).unwrap())]),
        precision: Precision::DoubleDouble,
    }]);
    let dd_err = Kernels::from_json(&bad_dd_approx.to_json()).unwrap_err();
    assert!(
        matches!(dd_err, FfiError::Backend { backend: "TIR", ref message } if message.contains("DoubleDouble")),
        "{dd_err}"
    );

    // Out-of-bounds sparse indices must also fail immediately on from_json.
    let bad_oob = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "bad_oob".into(),
        basis_kind: BasisKind::Qudit,
        dim: 2,
        entries: SparseEntries::Exact(vec![(0, 2, Rational::one())]),
        precision: Precision::F64,
    }]);
    let oob_err = Kernels::from_json(&bad_oob.to_json()).unwrap_err();
    assert!(
        matches!(oob_err, FfiError::Backend { backend: "TIR", ref message } if message.contains("out of bounds")),
        "{oob_err}"
    );
}

#[test]
fn dense_matrix_rejects_oversized_sparse_and_matvec_allocations() {
    // 100_000 x 100_000 dense f64 matrix would require 80 GB; must be rejected cleanly.
    let huge = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "huge_empty".into(),
        basis_kind: BasisKind::Fock,
        dim: 100_000,
        entries: SparseEntries::Exact(Vec::new()),
        precision: Precision::F64,
    }]);
    assert!(DEFAULT_MAX_DENSE_BYTES < 100_000usize * 100_000 * std::mem::size_of::<f64>());
    let err = dense_matrix(&huge, 0).unwrap_err();
    assert!(
        matches!(err, FfiError::Backend { backend: "dense", ref message } if message.contains("exceeding limit")),
        "{err}"
    );

    // Custom tight byte limits apply to both SparseMatrix and MatVec.
    let small_sparse = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "four_by_four".into(),
        basis_kind: BasisKind::Fock,
        dim: 4,
        entries: SparseEntries::Exact(Vec::new()),
        precision: Precision::F64,
    }]);
    assert!(matches!(
        dense_matrix_with_limit(&small_sparse, 0, 127),
        Err(FfiError::Backend { backend: "dense", .. })
    ));
    assert!(dense_matrix_with_limit(&small_sparse, 0, 128).is_ok());

    let kernels = fixture();
    // Kernel 1 is a 16x16 MatVec (2048 bytes).
    assert!(matches!(
        dense_matrix_with_limit(&kernels, 1, 2047),
        Err(FfiError::Backend { backend: "dense", .. })
    ));
    assert!(dense_matrix_with_limit(&kernels, 1, 2048).is_ok());
}

/// The ground energy of the open chain by its free-fermion solution is not needed
/// here: the solvers only have to agree with one another and with the trace identities.
#[test]
fn dense_solvers_agree() {
    let kernels = fixture();
    let (n, a) = dense_matrix(&kernels, 1).unwrap();
    assert_eq!(n, 16);
    let reference = Jacobi.eigenvalues(n, &a).unwrap();
    // Tr H = 0 and Tr H² = 16 · (3 · 1 + 4 · 1/4).
    assert!(reference.iter().sum::<f64>().abs() < 1e-10);
    assert!((reference.iter().map(|x| x * x).sum::<f64>() - 64.0).abs() < 1e-9);
    assert!(reference.windows(2).all(|w| w[0] <= w[1]));
    let (spectra, worst) = cross_check(&kernels, 1).unwrap();
    assert_eq!(spectra.len(), backends().len());
    assert!(worst < 1e-10, "{worst:e}");
    let expected = 1 + usize::from(cfg!(feature = "eigen")) + usize::from(cfg!(feature = "lapack"));
    assert_eq!(spectra.len(), expected);
    // A matrix that is not symmetric is refused by every solver, as a value.
    for backend in backends() {
        let error = backend.eigenvalues(2, &[0.0, 1.0, 2.0, 0.0]).unwrap_err();
        assert!(
            matches!(
                error,
                FfiError::NotSymmetric { .. } | FfiError::Backend { .. }
            ),
            "{}: {error}",
            backend.name()
        );
        assert!(matches!(
            backend.eigenvalues(2, &[1.0]),
            Err(FfiError::Length { .. } | FfiError::Backend { .. })
        ));
        assert_eq!(backend.eigenvalues(1, &[4.5]).unwrap(), [4.5]);
    }
}

#[cfg(feature = "eigen")]
#[test]
fn cxx_exceptions_arrive_as_errors() {
    use weyl_ffi::eigen::{Decomposition, version};
    assert!(version().starts_with("3."), "{}", version());
    // Thrown in C++ (std::invalid_argument), received in Rust as Err.
    let error = Decomposition::new(2, &[1.0, 2.0, 3.0]).err().unwrap();
    assert!(error.to_string().contains("expected 4 entries"), "{error}");
    let error = Decomposition::new(2, &[0.0, 1.0, 2.0, 0.0]).err().unwrap();
    assert!(error.to_string().contains("not symmetric"), "{error}");
    let error = Decomposition::new(1, &[f64::NAN]).err().unwrap();
    assert!(error.to_string().contains("not finite"), "{error}");
    // The opaque handle answers questions; std::out_of_range is an error too.
    let solved = Decomposition::new(2, &[0.0, 1.0, 1.0, 0.0]).unwrap();
    assert_eq!(solved.dim(), 2);
    let values = solved.eigenvalues().unwrap();
    assert!((values[0] + 1.0).abs() < 1e-14 && (values[1] - 1.0).abs() < 1e-14);
    let vector = solved.eigenvector(1).unwrap();
    assert!(
        (vector[0].abs() - 0.5f64.sqrt()).abs() < 1e-14 && (vector[0] - vector[1]).abs() < 1e-14
    );
    assert!(
        solved
            .eigenvector(2)
            .unwrap_err()
            .to_string()
            .contains("no eigenvector 2")
    );
}

/// The newest `cdylib` cargo built for this package that exports `symbol`. Cargo keeps
/// one per feature set, in directories next to this test's own, and the uplifted
/// `target/debug` copy may come from any of them.
fn shared_library(symbol: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let mut candidates: Vec<PathBuf> = exe
        .ancestors()
        .map(|dir| dir.join("libweyl_ffi.so"))
        .collect();
    for dir in exe.ancestors().skip(2).take(2) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            candidates.extend(entries.flatten().flat_map(|e| {
                [
                    e.path().join("libweyl_ffi.so"),
                    e.path().join("out/libweyl_ffi.so"),
                ]
            }));
        }
    }
    candidates
        .into_iter()
        .filter(|path| {
            std::fs::read(path)
                .is_ok_and(|bytes| bytes.windows(symbol.len()).any(|w| w == symbol.as_bytes()))
        })
        .max_by_key(|path| std::fs::metadata(path).and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| {
            panic!(
                "no libweyl_ffi.so exporting {symbol} near {}",
                exe.display()
            )
        })
}

fn compiler() -> Option<&'static str> {
    ["cc", "clang", "clang-23", "gcc"].into_iter().find(|c| {
        Command::new(c)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[test]
fn header_and_library_agree_on_the_abi_version() {
    let header = include_str!("../include/weyl.h");
    let declared = header
        .lines()
        .find_map(|l| l.strip_prefix("#define WEYL_ABI_VERSION "))
        .and_then(|v| v.trim().trim_end_matches('u').parse::<u32>().ok())
        .expect("weyl.h defines WEYL_ABI_VERSION");
    assert_eq!(declared, weyl_ffi::capi::WEYL_ABI_VERSION);
    assert_eq!(weyl_ffi::capi::weyl_abi_version(), declared);
}

#[test]
fn a_c_program_uses_the_library() {
    // A library built with the `python` feature records libpython as a dynamic
    // dependency, so a plain C program links and loads it like any other build;
    // under `--all-features` it is the only build there is.
    let library = shared_library("weyl_kernel_eval_at");
    let Some(cc) = compiler() else {
        eprintln!("skipped: no C compiler");
        return;
    };
    let dir = std::env::temp_dir().join(format!("weyl-ffi-c-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let json = fixture().to_json();
    let affine_json = Kernels::new(vec![TirKernel::AffineMap(weyl_tir::AffineMap {
        sdp: None,
        name: "rectangular".into(),
        parameters: Default::default(),
        inputs: vec!["x".into()],
        outputs: vec!["a".into(), "b".into()],
        rows: vec![
            [(0, Rational::from_i64(2))].into_iter().collect(),
            Default::default(),
        ],
        offset: vec![Rational::one(), Rational::from_i64(-3)],
        err: Default::default(),
    })])
    .to_json();
    let sparse_json = Kernels::new(vec![TirKernel::SparseMatrix {
        label: "c_sparse".into(),
        basis_kind: BasisKind::Fock,
        dim: 2,
        entries: SparseEntries::Exact(vec![
            (0, 1, Rational::from_i64(-1)),
            (1, 0, Rational::from_i64(-1)),
            (1, 1, Rational::from_i64(1)),
        ]),
        precision: Precision::F64,
    }])
    .to_json();
    let source = format!(
        r#"#include "weyl.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *JSON = {json:?};
static const char *AFFINE = {affine_json:?};
static const char *SPARSE = {sparse_json:?};

int main(void) {{
  if (weyl_abi_version() != WEYL_ABI_VERSION) return 1;
  char *error = NULL;
  if (weyl_kernels_from_json("[1, 2", &error) != NULL || error == NULL) return 2;
  weyl_string_free(error);
  if (weyl_kernels_from_json(NULL, NULL) != NULL) return 3;
  weyl_kernels *ks = weyl_kernels_from_json(JSON, &error);
  if (ks == NULL) {{ fprintf(stderr, "%s\n", error); return 4; }}
  if (weyl_kernels_len(ks) != 3) return 5;
  if (weyl_kernel_kind(ks, 0) != WEYL_KIND_SERIES || weyl_kernel_kind(ks, 1) != WEYL_KIND_MATVEC || weyl_kernel_kind(ks, 2) != WEYL_KIND_MULTI_SERIES) return 6;
  if (weyl_kernel_kind(ks, 9) != WEYL_E_INDEX || weyl_kernel_kind(NULL, 0) != WEYL_E_NULL) return 7;
  double value = 0.0;
  if (weyl_kernel_eval(ks, 0, 2.0, &value) != 0 || fabs(value - 1.5) > 1e-15) return 8;
  if (weyl_kernel_eval(ks, 1, 2.0, &value) != WEYL_E_KIND || weyl_kernel_eval(ks, 0, 2.0, NULL) != WEYL_E_NULL) return 9;
  double point[2] = {{3.0, 2.0}};
  if (weyl_kernel_eval_at(ks, 2, point, 2, &value) != 0 || fabs(value - 2.0) > 1e-12) return 10;
  if (weyl_kernel_eval_at(ks, 2, point, 1, &value) != WEYL_E_LENGTH) return 11;
  /* H on the all-up state |0000>: -3 on the diagonal, -1/2 to each single flip. */
  size_t n = weyl_kernel_size(ks, 1);
  if (n != 16) return 12;
  double in[16] = {{0}}, out[16];
  in[0] = 1.0;
  if (weyl_kernel_apply(ks, 1, in, n, out, n) != 0) return 13;
  if (fabs(out[0] + 3.0) > 1e-15 || fabs(out[1] + 0.5) > 1e-15 || fabs(out[8] + 0.5) > 1e-15 || fabs(out[3]) > 1e-15) return 14;
  if (weyl_kernel_apply(ks, 1, in, 15, out, n) != WEYL_E_LENGTH) return 15;
  char *text = weyl_kernel_describe(ks, 1);
  if (text == NULL || strstr(text, "16 states") == NULL) return 16;
  weyl_string_free(text);
  if (weyl_kernel_describe(ks, 9) != NULL) return 17;
  weyl_kernels_free(ks);
  ks = weyl_kernels_from_json(AFFINE, &error);
  if (ks == NULL) return 18;
  double scalar = 4.0, pair[2];
  if (weyl_kernel_apply(ks, 0, &scalar, 1, pair, 2) != 0 || pair[0] != 9.0 || pair[1] != -3.0) return 19;
  if (weyl_kernel_apply(ks, 0, &scalar, 1, pair, 1) != WEYL_E_LENGTH) return 20;
  weyl_kernels_free(ks);
  ks = weyl_kernels_from_json(SPARSE, &error);
  if (ks == NULL) return 21;
  if (WEYL_KIND_SPARSE_MATRIX != 5 || weyl_kernel_kind(ks, 0) != WEYL_KIND_SPARSE_MATRIX) return 22;
  if (weyl_kernel_size(ks, 0) != 2 || weyl_kernel_input_size(ks, 0) != 2) return 23;
  double sp_in[2] = {{2.0, 3.0}}, sp_out[2];
  if (weyl_kernel_apply(ks, 0, sp_in, 2, sp_out, 2) != 0) return 24;
  if (fabs(sp_out[0] + 3.0) > 1e-15 || fabs(sp_out[1] - 1.0) > 1e-15) return 25;
  weyl_kernels_free(ks);
  weyl_kernels_free(NULL);
  weyl_string_free(NULL);
  puts("ok");
  return 0;
}}
"#
    );
    let (c_file, exe) = (dir.join("use_weyl.c"), dir.join("use_weyl"));
    std::fs::write(&c_file, source).unwrap();
    let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let lib_dir = library.parent().unwrap();
    let built = Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&include)
        .arg(&c_file)
        .arg("-o")
        .arg(&exe)
        .arg("-L")
        .arg(lib_dir)
        .args(["-lweyl_ffi", "-lm"])
        .arg(format!("-Wl,-rpath,{}", lib_dir.display()))
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    // Cargo's LD_LIBRARY_PATH would take precedence over the RUNPATH and could load
    // another feature set's library from the target directory.
    let ran = Command::new(&exe)
        .env_remove("LD_LIBRARY_PATH")
        .output()
        .unwrap();
    assert!(
        ran.status.success(),
        "exit {:?}: {}",
        ran.status.code(),
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ran.stdout).trim(), "ok");
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(feature = "python")]
#[test]
fn python_imports_the_module() {
    let library = shared_library("PyInit_weyl");
    let dir = std::env::temp_dir().join(format!("weyl-ffi-py-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(&library, dir.join("weyl.so")).unwrap();
    std::fs::write(dir.join("kernels.json"), fixture().to_json()).unwrap();
    let sdp: weyl_tir::sdp::SdpProblem =
        serde_json::from_str(include_str!("../../../examples/spectral_sdp.json")).unwrap();
    std::fs::write(
        dir.join("sdp.json"),
        Kernels::new(vec![sdp.kernel().unwrap()]).to_json(),
    )
    .unwrap();
    let script = r#"
import sys, math
import numpy as np
sys.path.insert(0, sys.argv[1])
import weyl
ks = weyl.Kernels.from_json(open(sys.argv[1] + "/kernels.json").read())
assert len(ks) == 3 and ks.size(1) == 16 and weyl.ABI_VERSION == 2
assert ks.eval(0, 2.0) == 1.5
assert abs(ks.eval_at(2, [3.0, 2.0]) - 2.0) < 1e-12
assert abs(ks.eval_at(2, np.array([3.0, 2.0])) - 2.0) < 1e-12
xs = np.linspace(-1.0, 2.0, 7)
assert np.array_equal(ks.eval_many(0, xs), np.array([ks.eval(0, x) for x in xs]))
# Lists, contiguous float64 arrays, int arrays and strided views give the same result.
e0 = np.zeros(16); e0[0] = 1.0
out = ks.apply(1, [1.0] + [0.0] * 15)
assert isinstance(out, np.ndarray) and out.dtype == np.float64 and out.shape == (16,)
assert out[0] == -3.0 and out[1] == -0.5 and out[3] == 0.0
assert np.array_equal(ks.apply(1, e0), out) and np.array_equal(ks.apply(1, e0.astype(np.int64)), out)
assert np.array_equal(ks.apply(1, np.repeat(e0, 2)[::2]), out)
# An unaligned or byte-swapped float64 array is copied into an aligned one by NumPy.
unaligned = np.zeros(16 * 8 + 1, dtype=np.uint8)[1:].view(np.float64)
unaligned[:] = e0
assert not unaligned.flags.aligned
assert np.array_equal(ks.apply(1, unaligned), out)
assert np.array_equal(ks.apply(1, e0.astype(">f8")), out)
assert ks.eval_many(0, unaligned)[0] == ks.eval(0, 1.0)
# The returned array owns no copy of its own: NumPy wraps the buffer Rust computed.
assert not out.flags.owndata and out.base is not None and out.flags.c_contiguous
v = np.random.default_rng(7).standard_normal(16)
m = ks.matrix(1)
assert m.shape == (16, 16) and m.dtype == np.float64 and np.array_equal(m, m.T)
assert np.allclose(m @ v, ks.apply(1, v), atol=1e-12)
names = weyl.backends()
assert names[0].startswith("jacobi")
spectra = [ks.spectrum(1, n.split(" ")[0]) for n in names]
assert all(np.array_equal(ks.spectrum(1, n), s) for n, s in zip(names, spectra))
assert np.array_equal(ks.spectrum(1), spectra[0])
assert all(np.allclose(s, spectra[0], atol=1e-10) for s in spectra)
assert np.allclose(spectra[0], np.linalg.eigvalsh(m), atol=1e-10)
assert abs(float(spectra[0] @ spectra[0]) - 64.0) < 1e-9
assert ks.cross_check(1) < 1e-10
sdp = weyl.Kernels.from_json(open(sys.argv[1] + "/sdp.json").read())
solution = sdp.solve_sdp(0)
assert solution["status"] == "optimal" and abs(solution["objective"] - 1.0) < 1e-7
assert abs(solution["variables"][0] - 1.0) < 1e-7 and solution["sense"] == "minimize"
for bad, kind in [(lambda: ks.eval(1, 0.0), ValueError), (lambda: ks.size(9), IndexError),
                  (lambda: ks.apply(1, [0.0]), ValueError), (lambda: weyl.Kernels.from_json("nope"), ValueError),
                  (lambda: ks.apply(1, np.zeros((4, 4))), TypeError),
                  (lambda: ks.apply(1, ["a"] * 16), (TypeError, ValueError)),
                  (lambda: ks.spectrum(1, "nosuch"), ValueError)]:
    try:
        bad()
    except kind:
        pass
    else:
        raise AssertionError("no exception")
print("ok", len(names))
"#;
    let ran = Command::new("python3")
        .arg("-I")
        .arg("-c")
        .arg(script)
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert!(String::from_utf8_lossy(&ran.stdout).starts_with("ok"));
    let _ = std::fs::remove_dir_all(dir);
}
