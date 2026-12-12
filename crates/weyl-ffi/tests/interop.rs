//! The numerical libraries and codes a kernel is handed to: ARPACK's Lanczos and
//! ITensor's DMRG against the built-in dense reference, HDF5 files read back exactly as
//! they were written, and the generated TeNPy / ITensors.jl scripts, run where their
//! interpreter is installed (`WEYL_TENPY_PYTHON`, default `python3`; `WEYL_JULIA`).

use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_ffi::Kernels;
use weyl_num::Rational;
use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};

fn term(num: i64, den: i64, spec: &[(u32, PauliAxis)]) -> PauliTerm {
    let (phase, word) = PauliWord::from_factors(spec.iter().copied());
    assert_eq!(phase, Phase::default());
    PauliTerm {
        coeff: Rational::new_i64(num, den).unwrap(),
        phase,
        word,
    }
}

/// The open transverse-field Ising chain on `n` sites at h = 3/4.
fn ising(n: u32) -> TirKernel {
    let mut terms = Vec::new();
    for i in 0..n - 1 {
        terms.push(term(-1, 1, &[(i, PauliAxis::Z), (i + 1, PauliAxis::Z)]));
    }
    for i in 0..n {
        terms.push(term(-3, 4, &[(i, PauliAxis::X)]));
    }
    TirKernel::MatVec {
        basis: SectorBasis::full(n),
        terms,
        precision: Precision::F64,
    }
}

#[cfg(feature = "arpack")]
mod arpack {
    use super::*;
    use weyl_ffi::dense::{Jacobi, SymmetricEigen, dense_matrix};

    #[test]
    fn lanczos_matches_the_dense_reference() {
        let kernels = Kernels::new(vec![ising(8)]);
        let (n, a) = dense_matrix(&kernels, 0).unwrap();
        let exact = Jacobi.eigenvalues(n, &a).unwrap();
        let found = kernels.lowest_eigenpairs(0, 3, 0.0).unwrap();
        assert_eq!(found.values.len(), 3);
        for (got, want) in found.values.iter().zip(&exact) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
        // Every vector is a unit eigenvector of the kernel's own action.
        for (value, vector) in found.values.iter().zip(&found.vectors) {
            let norm: f64 = vector.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-10);
            let image = kernels.apply(0, vector).unwrap();
            let residual: f64 = image
                .iter()
                .zip(vector)
                .map(|(y, x)| (y - value * x).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(residual < 1e-8, "residual {residual}");
        }
        assert!(found.applications > 0);
    }

    #[test]
    fn lanczos_reaches_sizes_dense_cannot() {
        // 2^14 states: dense would need 2 GiB; Lanczos needs a few vectors.
        let kernels = Kernels::new(vec![ising(14)]);
        let found = kernels.lowest_eigenpairs(0, 2, 1e-12).unwrap();
        assert!(found.values[0] < found.values[1]);
        // The ground energy lies below that of the all-up product state, −(n − 1).
        assert!(found.values[0] < -13.0);
    }

    #[test]
    fn requests_that_make_no_sense_are_errors() {
        let kernels = Kernels::new(vec![ising(3)]);
        assert!(kernels.lowest_eigenpairs(0, 0, 0.0).is_err());
        assert!(kernels.lowest_eigenpairs(0, 8, 0.0).is_err());
        assert!(kernels.lowest_eigenpairs(0, 1, f64::NAN).is_err());
        // An anti-Hermitian term makes the operator unsymmetric.
        let TirKernel::MatVec {
            basis,
            mut terms,
            precision,
        } = ising(3)
        else {
            unreachable!()
        };
        terms[0].phase = Phase::I;
        let skew = Kernels::new(vec![TirKernel::MatVec {
            basis,
            terms,
            precision,
        }]);
        assert!(skew.lowest_eigenpairs(0, 1, 0.0).is_err());
        let series = Kernels::new(vec![TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: vec![Rational::new_i64(1, 1).unwrap()],
            err: Default::default(),
        }]);
        assert!(series.lowest_eigenpairs(0, 1, 0.0).is_err());
    }
}

static HDF5_AND_SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "hdf5")]
mod hdf5 {
    use super::*;
    use std::path::PathBuf;
    use weyl_ffi::hdf5::{File, write_vectors};

    fn scratch(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}.h5", std::process::id()))
    }

    #[test]
    fn kernels_are_written_as_datasets_and_their_tir() {
        let _guard = HDF5_AND_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        let q = |n, d| Rational::new_i64(n, d).unwrap();
        let kernels = Kernels::new(vec![
            ising(3),
            TirKernel::SeriesTable {
                var: "x".to_string(),
                coeffs: vec![q(1, 1), q(-1, 2), q(3, 8)],
                err: Default::default(),
            },
            TirKernel::multi_series(
                vec!["x".to_string(), "y".to_string()],
                [(vec![1, 0], q(2, 1)), (vec![1, 2], q(-1, 3))],
                Default::default(),
            ),
        ]);
        let path = scratch("kernels");
        kernels.write_hdf5(&path).unwrap();
        let file = File::open(&path).unwrap();
        assert_eq!(file.read_attribute("/", "kernels").unwrap(), "3");
        assert_eq!(
            file.read_attribute("/kernel_0", "kind").unwrap(),
            "matvec kernel"
        );
        // The TIR stored beside the arrays rebuilds the kernel exactly.
        let tir = file.read_text("/kernel_0/tir_json").unwrap();
        let back: TirKernel = serde_json::from_str(&tir).unwrap();
        assert_eq!(&back, kernels.get(0).unwrap());
        let (shape, states) = file.read::<u64>("/kernel_0/basis_states").unwrap();
        assert_eq!((shape, states), (vec![8], (0..8).collect::<Vec<u64>>()));
        let (_, coefficients) = file.read::<f64>("/kernel_0/term_coefficients").unwrap();
        assert_eq!(coefficients, vec![-1.0, -1.0, -0.75, -0.75, -0.75]);
        let (_, offsets) = file.read::<u64>("/kernel_0/term_offsets").unwrap();
        assert_eq!(offsets, vec![0, 2, 4, 5, 6, 7]);
        let (_, axes) = file.read::<u32>("/kernel_0/term_axes").unwrap();
        assert_eq!(axes, vec![3, 3, 3, 3, 1, 1, 1]);
        let (_, series) = file.read::<f64>("/kernel_1/coefficients").unwrap();
        assert_eq!(series, vec![1.0, -0.5, 0.375]);
        let (shape, exponents) = file.read::<u32>("/kernel_2/exponents").unwrap();
        assert_eq!((shape, exponents), (vec![2, 2], vec![1, 0, 1, 2]));
        assert_eq!(
            file.read_attribute("/kernel_2", "variables").unwrap(),
            "x,y"
        );
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn vectors_round_trip_and_mistakes_are_errors() {
        let _guard = HDF5_AND_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        let path = scratch("vectors");
        let spectrum = [-3.5, -1.25, 0.0, 2.0];
        write_vectors(&path, &[("spectrum", &spectrum)], &[("model", "ising")]).unwrap();
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.read::<f64>("/spectrum").unwrap(),
            (vec![4], spectrum.to_vec())
        );
        assert_eq!(file.read_attribute("/", "model").unwrap(), "ising");
        assert!(file.read::<f64>("/missing").is_err());
        assert!(
            file.read::<u64>("/spectrum").is_err(),
            "the element type is checked"
        );
        assert!(file.dataset("/short", &[3], &[1.0f64]).is_err());
        drop(file);
        // Text past the 64 KiB an object header holds as an attribute.
        let long = "τ".repeat(100_000);
        let file = File::create(&path).unwrap();
        file.text("/long", &long).unwrap();
        assert_eq!(file.read_text("/long").unwrap(), long);
        drop(file);
        std::fs::remove_file(path).unwrap();
        assert!(File::open(&scratch("absent")).is_err());
    }
}

mod mps {
    use super::*;
    use std::process::{Command, Stdio};
    use weyl_ffi::dense::{Jacobi, SymmetricEigen, dense_matrix};
    use weyl_ffi::mps::DmrgOptions;

    /// The Heisenberg chain with a field, Y terms included, and an identity offset.
    fn heisenberg(n: u32) -> TirKernel {
        let mut terms = Vec::new();
        for i in 0..n - 1 {
            for axis in [PauliAxis::X, PauliAxis::Y, PauliAxis::Z] {
                terms.push(term(1, 4, &[(i, axis), (i + 1, axis)]));
            }
        }
        for i in 0..n {
            terms.push(term(1, 5, &[(i, PauliAxis::Z)]));
        }
        terms.push(term(3, 2, &[]));
        TirKernel::MatVec {
            basis: SectorBasis::full(n),
            terms,
            precision: Precision::F64,
        }
    }

    fn exact_ground(kernel: TirKernel) -> f64 {
        let kernels = Kernels::new(vec![kernel]);
        let (n, a) = dense_matrix(&kernels, 0).unwrap();
        Jacobi.eigenvalues(n, &a).unwrap()[0]
    }

    fn energy_line(stdout: &[u8]) -> f64 {
        let text = String::from_utf8_lossy(stdout);
        let line = text
            .lines()
            .rev()
            .find(|l| l.starts_with("{\"energy\""))
            .unwrap_or_else(|| panic!("no energy line in {text}"));
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        value["energy"].as_f64().unwrap()
    }

    fn run(program: &str, args: &[&str], script: &str) -> Option<std::process::Output> {
        let guard = HDF5_AND_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        drop(guard);
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(script.as_bytes())
            .unwrap();
        Some(child.wait_with_output().unwrap())
    }

    #[test]
    fn the_operator_is_flattened_merged_and_checked() {
        let mut kernel = heisenberg(3);
        if let TirKernel::MatVec { terms, .. } = &mut kernel {
            // The same string twice merges; a cancelling pair disappears.
            terms.push(term(1, 4, &[(0, PauliAxis::X), (1, PauliAxis::X)]));
            terms.push(term(1, 3, &[(2, PauliAxis::X)]));
            terms.push(term(-1, 3, &[(2, PauliAxis::X)]));
        }
        let h = Kernels::new(vec![kernel]).pauli_hamiltonian(0).unwrap();
        assert_eq!(h.sites, 3);
        assert_eq!(h.shift, (1.5, 0.0));
        assert_eq!(h.terms.len(), 9);
        assert_eq!(
            h.terms[0],
            ((0.5, 0.0), vec![(0, PauliAxis::X), (1, PauliAxis::X)])
        );
        assert!(h.is_hermitian());

        let sector = Kernels::new(vec![TirKernel::MatVec {
            basis: SectorBasis {
                n_qubits: 3,
                label: "even".to_string(),
                states: vec![0, 3, 5, 6],
            },
            terms: vec![term(1, 1, &[(0, PauliAxis::Z)])],
            precision: Precision::F64,
        }]);
        assert!(
            sector.pauli_hamiltonian(0).is_err(),
            "a sector has no MPS export"
        );
        let mut skew = ising(3);
        if let TirKernel::MatVec { terms, .. } = &mut skew {
            terms[0].phase = Phase::MinusI;
        }
        let skew = Kernels::new(vec![skew]);
        assert!(!skew.pauli_hamiltonian(0).unwrap().is_hermitian());
        assert!(skew.tenpy_script(0, DmrgOptions::default()).is_err());
        assert!(skew.itensor_script(0, DmrgOptions::default()).is_err());
        let bad = DmrgOptions {
            max_bond: 0,
            ..DmrgOptions::default()
        };
        assert!(Kernels::new(vec![ising(3)]).tenpy_script(0, bad).is_err());

        // Merging is exact: 2^53 + 1 and −2^53 round to opposite `f64` values, but
        // their sum is 1.
        let big = 1i64 << 53;
        let exact = Kernels::new(vec![TirKernel::MatVec {
            basis: SectorBasis::full(2),
            terms: vec![
                term(big + 1, 1, &[(0, PauliAxis::Z)]),
                term(-big, 1, &[(0, PauliAxis::Z)]),
                term(big + 1, 1, &[]),
                term(-big, 1, &[]),
            ],
            precision: Precision::F64,
        }]);
        let h = exact.pauli_hamiltonian(0).unwrap();
        assert_eq!(h.shift, (1.0, 0.0));
        assert_eq!(h.terms, vec![((1.0, 0.0), vec![(0, PauliAxis::Z)])]);
    }

    #[test]
    fn an_operator_of_identity_terms_only_exports_its_constant_energy() {
        let constant = Kernels::new(vec![TirKernel::MatVec {
            basis: SectorBasis::full(3),
            terms: vec![
                term(5, 4, &[]),
                term(1, 3, &[(1, PauliAxis::X)]),
                term(-1, 3, &[(1, PauliAxis::X)]),
            ],
            precision: Precision::F64,
        }]);
        let h = constant.pauli_hamiltonian(0).unwrap();
        assert!(h.terms.is_empty());
        let julia = constant.itensor_script(0, DmrgOptions::default()).unwrap();
        assert!(!julia.contains("OpSum"), "{julia}");
        assert!(
            julia.contains(r#"println("{\"energy\": ", 1.25, "}")"#),
            "{julia}"
        );
        let script = constant.tenpy_script(0, DmrgOptions::default()).unwrap();
        assert!(!script.contains("dmrg"), "{script}");
        let python = std::env::var("WEYL_TENPY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let Some(output) = run(&python, &["-"], &script) else {
            eprintln!("skipped running: no {python}");
            return;
        };
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(energy_line(&output.stdout), 1.25);
    }

    #[test]
    fn a_single_site_operator_exports_its_exact_ground_energy() {
        // 1/2 + 3Z + 4X: the lowest eigenvalue is 1/2 − 5. Both codes refuse a
        // one-site chain, so neither script runs DMRG.
        let single = Kernels::new(vec![TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![
                term(1, 2, &[]),
                term(3, 1, &[(0, PauliAxis::Z)]),
                term(4, 1, &[(0, PauliAxis::X)]),
            ],
            precision: Precision::F64,
        }]);
        let julia = single.itensor_script(0, DmrgOptions::default()).unwrap();
        assert!(!julia.contains("dmrg"), "{julia}");
        assert!(
            julia.contains(r#"println("{\"energy\": ", -4.5, "}")"#),
            "{julia}"
        );
        let script = single.tenpy_script(0, DmrgOptions::default()).unwrap();
        assert!(!script.contains("dmrg"), "{script}");
        assert!(script.contains(r#"{"energy": -4.5}"#), "{script}");
    }

    /// A directly built operator repeating a string is merged exactly: `2^53 Z + Z −
    /// 2^53 Z` is `Z`, ground energy −1, where `f64` addition would cancel it to zero.
    #[test]
    fn repeated_strings_of_a_direct_operator_cancel_exactly() {
        use weyl_ffi::mps::PauliHamiltonian;
        let big = 2f64.powi(53);
        let single = PauliHamiltonian {
            sites: 1,
            shift: (0.0, 0.0),
            terms: [big, 1.0, -big]
                .map(|c| ((c, 0.0), vec![(0, PauliAxis::Z)]))
                .to_vec(),
        };
        let script = single
            .tenpy_script("cancellation", DmrgOptions::default())
            .unwrap();
        assert!(script.contains(r#"{"energy": -1.0}"#), "{script}");
        let julia = single
            .itensor_script("cancellation", DmrgOptions::default())
            .unwrap();
        assert!(
            julia.contains(r#"println("{\"energy\": ", -1.0, "}")"#),
            "{julia}"
        );
        // On a chain the merged term is what the script hands DMRG.
        let chain = PauliHamiltonian {
            sites: 2,
            terms: [big, 1.0, -big]
                .map(|c| ((c, 0.0), vec![(0, PauliAxis::Z), (1, PauliAxis::Z)]))
                .to_vec(),
            ..single
        };
        let julia = chain
            .itensor_script("cancellation", DmrgOptions::default())
            .unwrap();
        assert!(julia.contains("os += 1.0, \"Z\", 1, \"Z\", 2\n"), "{julia}");
        assert_eq!(julia.matches("os += ").count(), 1, "{julia}");
    }

    #[test]
    fn the_tenpy_script_parses_and_where_tenpy_runs_finds_the_ground_state() {
        let kernels = Kernels::new(vec![heisenberg(8)]);
        let script = kernels.tenpy_script(0, DmrgOptions::default()).unwrap();
        assert!(script.contains("N_SITES = 8"));
        assert!(script.contains("ENERGY_SHIFT = 1.5"));
        assert!(script.contains(r#"(0.25, ((0, "Sigmay"), (1, "Sigmay"),)),"#));
        let python = std::env::var("WEYL_TENPY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let Some(parsed) = run(
            &python,
            &["-c", "import ast, sys; ast.parse(sys.stdin.read())"],
            &script,
        ) else {
            eprintln!("skipped: no {python}");
            return;
        };
        assert!(
            parsed.status.success(),
            "{}",
            String::from_utf8_lossy(&parsed.stderr)
        );
        let has_tenpy =
            run(&python, &["-c", "import tenpy"], "").is_some_and(|o| o.status.success());
        if !has_tenpy {
            eprintln!("skipped running: {python} has no tenpy");
            return;
        }
        let output = run(&python, &["-"], &script).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let energy = energy_line(&output.stdout);
        let exact = exact_ground(heisenberg(8));
        assert!(
            (energy - exact).abs() < 1e-8,
            "TeNPy {energy} vs exact {exact}"
        );
    }

    #[test]
    fn the_itensors_jl_script_is_well_formed_and_where_julia_runs_finds_the_ground_state() {
        let kernels = Kernels::new(vec![heisenberg(8)]);
        let script = kernels.itensor_script(0, DmrgOptions::default()).unwrap();
        assert!(script.contains("const N_SITES = 8"));
        assert!(script.contains(r#"os += 0.25, "Y", 1, "Y", 2"#));
        assert!(script.contains(r#"os += 0.2, "Z", 8"#));
        assert_eq!(script.matches("os += ").count(), 3 * 7 + 8);
        let Ok(julia) = std::env::var("WEYL_JULIA") else {
            eprintln!("skipped running: WEYL_JULIA is not set");
            return;
        };
        let output = run(&julia, &["-"], &script).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let energy = energy_line(&output.stdout);
        let exact = exact_ground(heisenberg(8));
        assert!(
            (energy - exact).abs() < 1e-8,
            "ITensors.jl {energy} vs exact {exact}"
        );
    }

    #[cfg(feature = "itensor")]
    #[test]
    fn itensor_dmrg_matches_exact_diagonalization_and_is_reproducible() {
        let kernels = Kernels::new(vec![heisenberg(8), ising(8)]);
        for (index, kernel) in [heisenberg(8), ising(8)].into_iter().enumerate() {
            let exact = exact_ground(kernel);
            let found = kernels
                .itensor_ground_state(index, DmrgOptions::default(), 7)
                .unwrap();
            assert!(
                (found.energy - exact).abs() < 1e-8,
                "ITensor {} vs exact {exact}",
                found.energy
            );
            assert!(found.variance.abs() < 1e-7, "variance {}", found.variance);
            assert!(found.max_bond >= 2);
            let again = kernels
                .itensor_ground_state(index, DmrgOptions::default(), 7)
                .unwrap();
            assert_eq!(again.energy, found.energy);
        }
        // 40 sites: 2^40 states, beyond any explicit basis, so the operator is built
        // directly. The open TFIM chain at h = 3/4 lies below the all-up product
        // state's −39 and above −(39 + 30), the sum of the terms' norms.
        let mut terms = Vec::new();
        for i in 0..39 {
            terms.push(((-1.0, 0.0), vec![(i, PauliAxis::Z), (i + 1, PauliAxis::Z)]));
        }
        for i in 0..40 {
            terms.push(((-0.75, 0.0), vec![(i, PauliAxis::X)]));
        }
        let chain = weyl_ffi::mps::PauliHamiltonian {
            sites: 40,
            shift: (0.0, 0.0),
            terms,
        };
        let options = DmrgOptions {
            max_bond: 64,
            sweeps: 8,
            cutoff: 1e-10,
        };
        let found = weyl_ffi::itensor::ground_state(&chain, options, 1).unwrap();
        assert!(
            found.energy < -39.0 && found.energy > -69.0,
            "{}",
            found.energy
        );
        assert!(found.variance.abs() < 1e-5, "variance {}", found.variance);
        let script = chain
            .tenpy_script("a 40-site Ising chain", options)
            .unwrap();
        assert!(script.contains("N_SITES = 40"));
        let mut bad = chain.clone();
        bad.terms[0].1 = vec![(3, PauliAxis::Z), (3, PauliAxis::X)];
        assert!(weyl_ffi::itensor::ground_state(&bad, options, 1).is_err());
    }
}
