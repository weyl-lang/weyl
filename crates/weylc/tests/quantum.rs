//! `weylc quantum`: a matvec kernel's Trotter circuit as OpenQASM 3, run on the
//! statevector backend, with an always-epistemic error tag.

use std::process::Command;

use weyl_canonical::{PauliAxis, PauliWord};
use weyl_num::Rational;
use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};

fn term(num: i64, spec: &[(u32, PauliAxis)]) -> PauliTerm {
    let (phase, word) = PauliWord::from_factors(spec.iter().copied());
    PauliTerm {
        coeff: Rational::from_i64(num),
        phase,
        word,
    }
}

#[test]
fn quantum_cli_writes_the_circuit_and_estimate() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("weyl-quantum-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // H = X₀X₁ + Z₀ + Z₁ and the observable Z₀.
    let hamiltonian = TirKernel::MatVec {
        basis: SectorBasis::full(2),
        terms: vec![
            term(1, &[(0, PauliAxis::X), (1, PauliAxis::X)]),
            term(1, &[(0, PauliAxis::Z)]),
            term(1, &[(1, PauliAxis::Z)]),
        ],
        precision: Precision::F64,
    };
    let observable = TirKernel::MatVec {
        basis: SectorBasis::full(2),
        terms: vec![term(1, &[(0, PauliAxis::Z)])],
        precision: Precision::F64,
    };
    let input = dir.join("kernels.json");
    std::fs::write(
        &input,
        serde_json::to_string(&[hamiltonian, observable]).unwrap(),
    )
    .unwrap();
    let (job, qasm, out) = (
        dir.join("job.json"),
        dir.join("circuit.qasm"),
        dir.join("result.json"),
    );
    let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("quantum")
        .arg(&input)
        .args([
            "--observable",
            "1",
            "--time",
            "0.5",
            "--steps",
            "20",
            "--shots",
            "4000",
        ])
        .arg("--job")
        .arg(&job)
        .arg("--qasm")
        .arg(&qasm)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = std::fs::read_to_string(&qasm).unwrap();
    assert!(
        text.contains("OPENQASM 3.0;")
            && text.contains("qubit[2] q;")
            && text.contains("cx q[0], q[1];")
    );
    let job: serde_json::Value = serde_json::from_slice(&std::fs::read(&job).unwrap()).unwrap();
    assert_eq!(job["format"], "weyl.quantum-job/1");
    assert_eq!(job["openqasm"], text);
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    // |00⟩ couples only to |11⟩ through [[2, 1], [1, −2]], so the |11⟩ amplitude is
    // −i sin(√5 t)/√5 and ⟨Z₀⟩ = 1 − 2 sin²(√5 t)/5.
    let s = 5f64.sqrt();
    let amplitude = (s * 0.5).sin() / s;
    let exact = 1.0 - 2.0 * amplitude * amplitude;
    let got = value["expectation"].as_f64().unwrap();
    let slack = value["sampling_half_width"].as_f64().unwrap()
        + value["expectation_trotter_bound"].as_f64().unwrap();
    assert!((got - exact).abs() <= slack, "{got} vs {exact} ± {slack}");
    assert!(value["err"]["epi"]["sources"].as_array().unwrap().len() >= 3);

    let noisy = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("quantum")
        .arg(&input)
        .args(["--time", "0.5", "--single", "0.1"])
        .output()
        .unwrap();
    assert!(
        !noisy.status.success(),
        "noise without trajectories is rejected"
    );
    std::fs::remove_dir_all(dir).unwrap();
}
