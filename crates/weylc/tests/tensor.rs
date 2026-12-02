//! DMRG's effective local Hamiltonian through TIR, native code, and FFI.

#[cfg(feature = "mlir")]
#[test]
fn dmrg_mpo_action_matches_the_full_index_contraction() {
    use std::process::Command;
    use weyl_tir::{TirKernel, tensor::MpoApply};
    let dimensions: MpoApply =
        serde_json::from_str(include_str!("../../../examples/dmrg_mpo.json")).unwrap();
    let program = dimensions.program().unwrap();
    let mut input = Vec::new();
    for (number, tensor) in program.inputs.iter().enumerate() {
        input.extend(
            (0..program.elements(&tensor.axes).unwrap())
                .map(|i| ((i * 7 + number * 3) % 13) as f64 / 8. - 0.75),
        );
    }
    let mut expected = vec![0.; 12];
    let left = &input[0..8];
    let mpo = &input[8..32];
    let right = &input[32..59];
    let state = &input[59..71];
    for l in 0..2 {
        for s in 0..2 {
            for r in 0..3 {
                for w in 0..2 {
                    for k in 0..2 {
                        for t in 0..2 {
                            for v in 0..3 {
                                for q in 0..3 {
                                    expected[(l * 2 + s) * 3 + r] += left[(l * 2 + w) * 2 + k]
                                        * mpo[((w * 2 + s) * 2 + t) * 3 + v]
                                        * right[(r * 3 + v) * 3 + q]
                                        * state[(k * 2 + t) * 3 + q];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(program.evaluate(&input).unwrap(), expected);
    let dir = std::env::temp_dir().join(format!("weyl-mpo-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dimensions_file = dir.join("dimensions.json");
    let kernels = dir.join("kernels.json");
    let binary = dir.join("mpo.so");
    std::fs::write(
        &dimensions_file,
        include_str!("../../../examples/dmrg_mpo.json"),
    )
    .unwrap();
    for args in [
        vec![
            "mpo",
            dimensions_file.to_str().unwrap(),
            "-o",
            kernels.to_str().unwrap(),
        ],
        vec![
            "compile",
            kernels.to_str().unwrap(),
            "--tir-json",
            "-o",
            binary.to_str().unwrap(),
        ],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    // SAFETY: the artifact was generated immediately above by our compiler.
    let native =
        unsafe { weyl_ffi::native::NativeKernels::load(&binary, &dir.join("mpo.so.json")) }
            .unwrap();
    assert_eq!(native.export(0).unwrap().kernel, TirKernel::Tensor(program));
    assert_eq!(native.call(0, &input).unwrap(), expected);
    let interpreted =
        weyl_ffi::Kernels::from_json(&std::fs::read_to_string(kernels).unwrap()).unwrap();
    assert_eq!(interpreted.apply(0, &input).unwrap(), expected);
    drop(native);
    std::fs::remove_dir_all(dir).unwrap();
}
