//! Error contracts and lattice domains at the HIR boundary.

use weyl_core::{CoreTerm, IndexDomain};
use weyl_hir::{HirModule, elaborate};
use weyl_syntax::{FileId, parse};
use weyl_types::EpiSource;

fn check(src: &str) -> HirModule {
    let parsed = parse(src, FileId(0));
    assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
    let result = elaborate(&parsed.syntax(), FileId(0));
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    result.module
}

const ISING: &str = include_str!("../../../examples/ising_chain_pcut.weyl");

#[test]
fn model_omissions_reach_direct_integrations_and_inferred_results() {
    let source = ISING.replace(
        "expand H_eff ≔ pCUT of H around H₀ to total order 8 in (J)",
        "define H_eff ≔ integrate out H₀ in H to O(J³)",
    );
    let module = check(&format!(
        r#"{source}
given weak : omitted interaction "weak coupling" at scale 1/5
given bias : omitted interaction "bias" at scale 1/7 on J
given K : data from "omega.dat" with columns k, E ± s
estimate J from ω with E of K by least squares
"#
    ));
    let omitted = |name: &str| {
        module.types.named_types[name]
            .err
            .epi
            .sources
            .iter()
            .filter_map(|s| match s {
                EpiSource::ModelOmission(o) => Some(o.name.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert!(omitted("H_eff").contains(&"weak"));
    let inferred = omitted("J @ E of K");
    assert!(inferred.contains(&"weak") && inferred.contains(&"bias"));
}

#[test]
fn named_subsets_stay_symbolic_while_the_whole_chain_expands() {
    let module = check(
        "given Λ : open chain of 3 sites
given σ : qubit on vertices(Λ)
define A ≔ Σ_{i ∈ S} σˣ_i
define B ≔ Σ_i σˣ_i
",
    );
    let defs = &module.core.theories["SurfaceModel"].defs;
    assert!(matches!(&defs["A"], CoreTerm::Sum {domain: IndexDomain::Named(s), ..} if s == "S"));
    assert!(!matches!(&defs["B"], CoreTerm::Sum { .. }));
}

#[test]
fn a_tilt_on_distinct_subsets_is_not_a_uniform_field() {
    let source = ISING.replace("− h Σ_i σᶻ_i", "− 3 h Σ_{i ∈ A} σˣ_i − 4 h Σ_{i ∈ B} σᶻ_i");
    let parsed = parse(&source, FileId(0));
    assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
    let result = elaborate(&parsed.syntax(), FileId(0));
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn implicit_domains_do_not_pick_the_first_of_two_lattices() {
    let module = check(
        "given Λ : open chain of 2 sites
given Ω : open chain of 3 sites
given σ : qubit on vertices(Ω)
define A ≔ Σ_i σˣ_i
define B ≔ Σ_{i ∈ vertices(Ω)} σˣ_i
",
    );
    let defs = &module.core.theories["SurfaceModel"].defs;
    assert!(matches!(&defs["A"], CoreTerm::Sum { .. }));
    assert!(!matches!(&defs["B"], CoreTerm::Sum { .. }));
}

#[test]
fn projected_moments_read_the_order_of_their_source_expansion() {
    let source = include_str!("../../../examples/spin_manifold_sw.weyl");
    let module = check(source);
    assert!(!module.types.named_types["M"].err.trunc.is_exact());
    for name in ["T2", "T4"] {
        assert!(
            module.types.named_types[name].err.trunc.is_exact(),
            "{name}"
        );
    }
}
