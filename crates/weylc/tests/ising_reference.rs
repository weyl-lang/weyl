//! Square-lattice high-field series from Mühlhauser et al., arXiv:2401.06507,
//! Eqs. (62) and (64). See research_notes/derivation_targets.md for the duality.

use weyl_num::Rational;
use weyl_tir::TirKernel;
use weylc::CompileSession;

#[test]
fn square_ising_through_eighth_order() {
    let source = include_str!("../../../examples/ising_square_pcut.weyl")
        .replace("total order 6", "total order 8");
    let report = CompileSession::from_source("ising_square_pcut.weyl", &source)
        .run_pipeline_with(
            &weylc::PlanOverrides::new(),
            weyl_mcp::SessionBudget::default(),
        )
        .unwrap();

    // h_x = h_y = 0, h_z = J/2. Restore the unit field by doubling the gap.
    // Energy per Ising site also counts two edges and removes the frozen flux term.
    let check = |name: &str, reference: [(i64, i64); 9], scale: i64, offset: i64| {
        let series = report.series.iter().find(|s| s.name == name).unwrap();
        let TirKernel::SeriesTable { coeffs, .. } = &series.kernel else {
            panic!("expected a series for {name}")
        };
        assert_eq!(coeffs.len(), reference.len(), "{name}");
        for (n, (num, den)) in reference.into_iter().enumerate() {
            let shift = if n == 0 { offset } else { 0 };
            let expected =
                Rational::from_i64(scale * num + shift * den) / Rational::from_i64(den << n);
            assert_eq!(coeffs[n], expected, "{name} at order {n}");
        }
    };
    check(
        "Δ",
        [
            (1, 1),
            (-4, 1),
            (-4, 1),
            (-12, 1),
            (-36, 1),
            (-176, 1),
            (-2625, 4),
            (-14771, 4),
            (-940739, 64),
        ],
        2,
        0,
    );
    check(
        "e₀",
        [
            (-1, 2),
            (0, 1),
            (-1, 2),
            (0, 1),
            (-15, 8),
            (0, 1),
            (-147, 8),
            (0, 1),
            (-18003, 64),
        ],
        4,
        1,
    );
}
