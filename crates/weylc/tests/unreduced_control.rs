//! The unreduced control of the ED oracle: HIR → TIR `MatVec` →
//! Cranelift, against the oracle's stabilizer reduction, on the benchmark's own height
//! `W = 2`.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_num::Rational;
use weylc::CompileSession;
use weylc::control::{CONTROL_TOLERANCE, unreduced_control};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn point(j: i64, x: (i64, i64), k1: (i64, i64), k2: (i64, i64)) -> BTreeMap<SmolStr, Rational> {
    let q = |(n, d): (i64, i64)| Rational::new_i64(n, d).unwrap();
    [
        ("J", Rational::from_i64(j)),
        ("x", q(x)),
        ("κ₁", q(k1)),
        ("κ₂", q(k2)),
    ]
    .into_iter()
    .map(|(n, v)| (SmolStr::new(n), v))
    .collect()
}

fn control(l: u32, at: &BTreeMap<SmolStr, Rational>) {
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    let band = SmolStr::new("P");
    let report = unreduced_control(&hir, l, 2, at, Some(&band)).unwrap();
    assert_eq!(report.qubits as u32, 6 * l);
    assert_eq!(report.points.len(), 2);
    assert!(
        report.max_difference < CONTROL_TOLERANCE,
        "reduced and unreduced energies differ: {report:?}"
    );
    // The two sectors are different states: the particle costs about its gap.
    let gap = report.points[1].reduced - report.points[0].reduced;
    assert!(gap > 0.5, "{report:?}");
}

#[test]
fn reduction_agrees_with_the_compiled_microscopic_hamiltonian_at_w2_l3() {
    // 18 qubits. Couplings far from small: nothing perturbative is relied on.
    control(3, &point(2, (3, 10), (1, 5), (1, 10)));
    control(3, &point(1, (1, 4), (-3, 10), (1, 7)));
}

#[test]
#[ignore = "nightly: 24 qubits, a 128 MiB vector per Lanczos word"]
fn reduction_agrees_with_the_compiled_microscopic_hamiltonian_at_w2_l4() {
    control(4, &point(2, (1, 5), (1, 4), (-1, 8)));
}
