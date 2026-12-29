//! Test the abelian boundary candidates at the kernel boundary.
use weyl_group::{AbelianDouble, AnyonId, AnyonSubgroup, AnyonTheory, FinGroup};
use weyl_lean::{
    lean::LeanProject,
    modular::{Failure, lagrangian_status},
};

#[test]
fn cyclic_doubles_have_electric_and_magnetic_boundaries_but_no_dyonic_line() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    for p in [2, 3] {
        let theory = AbelianDouble::from_group(FinGroup::cyclic(p));
        // Anyon (g, χ) has index g * p + χ.
        let line = |step| AnyonSubgroup::new((0..p).map(|k| AnyonId(k * step)).collect());
        let candidates = theory.lagrangians();
        assert_eq!(candidates, vec![line(1), line(p)]);
        for group in candidates {
            lagrangian_status(&theory, &group).unwrap();
        }
        // Same order and fusion closure, but nontrivial topological spin.
        assert!(matches!(
            lagrangian_status(&theory, &line(p + 1)),
            Err(Failure::Refuted(_))
        ));
    }
}
