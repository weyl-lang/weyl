//! Library names must keep the same meaning throughout elaboration and lowering.
use weyl_hir::{ElaborateResult, elaborate, query};
use weyl_syntax::{DiagCode, FileId, parse};
use weyl_types::prelude::{DlogQuantity, dlog_outputs};

const CHAIN: &str = include_str!("../../../examples/ising_chain_pcut.weyl");

fn check(src: &str) -> ElaborateResult {
    let parsed = parse(src, FileId(0));
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    elaborate(&parsed.syntax(), FileId(0))
}

#[test]
fn vacuum_density_requires_a_library_state() {
    for state in ["vac", "0", "GS", "Ω"] {
        let src = CHAIN.replace("vac", state);
        let result = check(&src);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(query::vacuum_densities(&result.module).len(), 1, "{state}");
    }
    for state in ["vac", "GS", "Ω"] {
        let src = CHAIN
            .replace("vac", state)
            .replace("given  J", &format!("given {state} : real\ngiven  J"));
        let result = check(&src);
        assert!(result.module.symbols.get(state).is_some());
        assert!(
            query::vacuum_densities(&result.module).is_empty(),
            "{state}"
        );
    }
}

#[test]
fn a_local_charge_cannot_inherit_the_band_conservation_proof() {
    let src = include_str!("../../../examples/altermagnet_selection.weyl");
    assert!(check(src).diagnostics.is_empty());
    for name in ["N", "Sᶻ"] {
        let local = src.replace("given  t,", &format!("given {name} : real\ngiven  t,"));
        let result = check(&local);
        assert!(result.module.symbols.get(name).is_some());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.message.contains("cannot compute Cons")),
            "{name}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn estimate_targets_are_unique_and_ordered_method_outputs() {
    assert_eq!(
        dlog_outputs(&["zν", "x_c"]).unwrap(),
        [
            ("zν", DlogQuantity::CriticalExponent),
            ("x_c", DlogQuantity::CriticalPoint),
        ]
    );
    for outputs in ["x_c, x_c", "zν, zν", "x_c, bogus"] {
        let result = check(&CHAIN.replace("x_c, zν", outputs));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0101 && d.message.contains("dlog-Padé")),
            "{outputs}: {:?}",
            result.diagnostics
        );
    }
}
