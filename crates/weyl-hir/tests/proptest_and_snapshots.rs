//! Property tests (`proptest`) and diagnostic snapshot tests (`insta`) for `weyl-hir`.

use proptest::prelude::*;
use weyl_hir::elaborate;
use weyl_syntax::{SourceMap, parse};
use weyl_types::{DimVec, RatExp};

proptest! {
    #[test]
    fn elaborate_never_panics_on_arbitrary_input(src in "\\PC{0,200}") {
        let mut sources = SourceMap::new();
        let file = sources.add_file("fuzz.weyl", &src);
        let parsed = parse(&src, file);
        let _ = elaborate(&parsed.syntax(), file);
    }

    #[test]
    fn generalized_dim_vec_forms_abelian_group(
        a in prop::array::uniform4(-20i8..20),
        b in prop::array::uniform4(-20i8..20),
        c in prop::array::uniform4(-20i8..20),
        ea_n in -10i32..10,
        ea_d in 1u32..8,
        eb_n in -10i32..10,
        eb_d in 1u32..8,
        ec_n in -10i32..10,
        ec_d in 1u32..8,
    ) {
        let da = DimVec::from_arr(a).with_eps(ea_n, ea_d);
        let db = DimVec::from_arr(b).with_eps(eb_n, eb_d);
        let dc = DimVec::from_arr(c).with_eps(ec_n, ec_d);

        // Commutativity
        prop_assert_eq!(da.add(&db), db.add(&da));
        // Associativity
        prop_assert_eq!(da.add(&db).add(&dc), da.add(&db.add(&dc)));
        // Additive inverse
        let zero = da.add(&da.neg());
        prop_assert!(zero.is_zero());
        prop_assert_eq!(zero.eps, RatExp::ZERO);
    }
}

fn render_all_diagnostics(filename: &str, src: &str) -> String {
    let mut sources = SourceMap::new();
    let file = sources.add_file(filename, src);
    let parsed = parse(src, file);
    let elab = elaborate(&parsed.syntax(), file);
    elab.diagnostics
        .iter()
        .map(|d| d.render(&sources))
        .collect::<Vec<_>>()
        .join("\n---\n")
}

#[test]
fn snapshot_dimension_mismatch_diagnostic() {
    let src = r#"model dim_mismatch
given J : energy
given a : length
define bad ≔ J + a
"#;
    insta::assert_snapshot!(
        "hir_dim_mismatch_e0510",
        render_all_diagnostics("dim_mismatch.weyl", src)
    );
}

#[test]
fn snapshot_false_commutator_and_extrapolated_equality() {
    let src = r#"model bad_claims
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given x : small parameter
define P_i ≔ σᶻ_{d_i} σᶻ_{h_i} σᶻ_{d_{i+1}} for i ∈ cells(∂Λ)
claim [P_i, σˣ_{d_i}] = 0
estimate (x_c, zν) from Δ by dlog-Padé in x
claim x_c = 1
"#;
    insta::assert_snapshot!(
        "hir_false_comm_and_epi_eq",
        render_all_diagnostics("bad_claims.weyl", src)
    );
}
