//! Lower a small series table and a two-qubit `H·v` kernel and print the MLIR; with an
//! LLVM toolchain installed, also print the LLVM IR of the series.
//!
//! `cargo run -p weyl-mlir --example emit`

use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_mlir::aot::Toolchain;
use weyl_mlir::lower::lower_all;
use weyl_num::Rational;
use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};
use weyl_types::Err;

fn main() {
    let q = |n, d| Rational::new_i64(n, d).expect("nonzero denominator");
    let series = TirKernel::SeriesTable {
        var: "x".to_string(),
        coeffs: vec![q(-1, 1), q(0, 1), q(-1, 4)],
        err: Err::exact(),
    };
    let term = |coeff, spec: &[(u32, PauliAxis)]| PauliTerm {
        coeff,
        phase: Phase::One,
        word: PauliWord::from_factors(spec.iter().copied()).1,
    };
    let matvec = TirKernel::MatVec {
        basis: SectorBasis::full(2),
        terms: vec![
            term(q(-1, 1), &[(0, PauliAxis::Z), (1, PauliAxis::Z)]),
            term(q(-1, 2), &[(0, PauliAxis::X)]),
        ],
        precision: Precision::F64,
    };
    let module = lower_all(&[("e0", &series), ("h", &matvec)]).expect("valid names");
    print!("{}", module.print());
    match Toolchain::discover() {
        Ok(tools) => {
            let only_series = lower_all(&[("e0", &series)]).expect("valid name");
            println!(
                "\n; {}\n{}",
                tools.version,
                tools
                    .llvm_ir(&only_series)
                    .expect("the toolchain accepts the module")
            );
        }
        Err(e) => eprintln!("no LLVM toolchain: {e}"),
    }
}
