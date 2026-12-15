//! Exact tadpole IBP relations, pivot search, and execution of their native reduction.

use weyl_num::Rational as Q;
use weyl_tir::{TirKernel, ibp::IbpSystem};
use weylc::ibp::{IbpSearch, Objective};

fn tadpole() -> IbpSystem {
    // ∂_k · k/(k²+m²)^a gives (d−2a) I_a + 2a m² I_(a+1) = 0.
    serde_json::from_str(include_str!("../../../examples/tadpole_ibp.json")).unwrap()
}

#[test]
fn pivot_search_preserves_exact_relations_and_stops_at_its_budget() {
    let system = tadpole();
    let request: IbpSearch =
        serde_json::from_str(include_str!("../../../examples/tadpole_ibp_search.json")).unwrap();
    let weights: weylc::ibp::IbpPlan =
        serde_json::from_str(r#"{"pivot_weights":{"incidence":4,"complexity":16}}"#).unwrap();
    let mut renamed = system.clone();
    renamed.integrals = vec!["I(1)".into(), "I(2)".into(), "I(3)".into(), "I(4)".into()];
    let reduced = weights.reduce(&renamed).unwrap();
    assert_eq!(reduced.masters, ["I(1)"]);
    let plans = request.candidates.clone();
    for plan in &plans {
        let reduction = plan.reduce(&system).unwrap();
        assert_eq!(reduction.masters, ["I1"]);
        let TirKernel::AffineMap(map) = &reduction.kernel else {
            panic!("expected linear reduction")
        };
        let expected = [
            Q::one(),
            Q::new_i64(-1, 4).unwrap(),
            Q::new_i64(-1, 32).unwrap(),
            Q::new_i64(-1, 128).unwrap(),
        ];
        for (row, expected) in map.rows.iter().zip(expected) {
            assert_eq!(row[&0], expected);
        }
        for relation in &system.relations {
            let residual = relation
                .iter()
                .fold(Q::zero(), |sum, (column, coefficient)| {
                    sum + coefficient.clone() * map.rows[*column][&0].clone()
                });
            assert!(residual.is_zero());
        }
        assert_eq!(map.evaluate(&[128.]).unwrap(), [128., -32., -4., -1.]);
    }
    let search = weylc::ibp::search(&system, &request).unwrap();
    assert_eq!(search.measurements.len(), 2);
    let cheapest = search
        .measurements
        .iter()
        .map(|m| m.statistics.arithmetic_operations)
        .min()
        .unwrap();
    assert_eq!(search.reduction.statistics.arithmetic_operations, cheapest);
    let exhausted = weylc::ibp::search(
        &system,
        &IbpSearch {
            candidates: plans,
            objective: Objective::Operations,
            operation_budget: 1,
        },
    )
    .unwrap_err();
    assert!(
        exhausted
            .to_string()
            .contains("arithmetic-operation budget")
    );
}

#[test]
fn ibp_cli_generates_the_laporta_system_of_a_family() {
    use std::collections::BTreeMap;
    use std::process::Command;
    use weyl_tir::ibp::{IbpFamily, Propagator};
    let propagator = |momentum: &[(&str, i64)]| Propagator {
        momentum: momentum.iter().map(|(n, c)| (n.to_string(), *c)).collect(),
        mass_term: Q::zero(),
    };
    // The massless bubble: I(2,1) = −(d − 3)/p² · I(1,1).
    let family = IbpFamily {
        name: "massless_bubble".into(),
        point: BTreeMap::from([("d".to_string(), Q::new_i64(37, 10).unwrap())]),
        loops: vec!["k".into()],
        externals: vec!["p".into()],
        kinematics: vec![("p".into(), "p".into(), Q::from_i64(3))],
        propagators: vec![propagator(&[("k", 1)]), propagator(&[("k", 1), ("p", 1)])],
        sectors: vec![vec![0, 1]],
        max_dots: 2,
        max_numerators: 1,
    };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("weyl-ibp-family-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("family.json"), dir.join("reduction.json"));
    std::fs::write(&input, serde_json::to_vec(&family).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("ibp")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let reduction: weyl_tir::ibp::IbpReduction =
        serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let TirKernel::AffineMap(map) = &reduction.kernel else {
        panic!("expected linear reduction")
    };
    let seeds: Vec<&String> = reduction
        .masters
        .iter()
        .filter(|m| family.is_seed(&IbpFamily::exponents(m).unwrap()))
        .collect();
    assert_eq!(seeds, ["I(1,1)"]);
    let row = map.outputs.iter().position(|o| o == "I(2,1)").unwrap();
    let master = map.inputs.iter().position(|i| i == "I(1,1)").unwrap();
    assert_eq!(map.rows[row][&master], Q::new_i64(-7, 30).unwrap());
    assert_eq!(reduction.point["p·p"], Q::from_i64(3));
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "mlir")]
#[test]
fn ibp_cli_exports_a_callable_native_reduction() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("weyl-ibp-native-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let system = dir.join("system.json");
    let plan = dir.join("plan.json");
    let kernels = dir.join("kernels.json");
    let output = dir.join("reduction.json");
    let library = dir.join("reduction.so");
    std::fs::write(&system, serde_json::to_vec(&tadpole()).unwrap()).unwrap();
    std::fs::write(&plan, r#"{"pivot_order":["I4","I3","I2","I1"]}"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("ibp")
        .arg(&system)
        .arg("--plan")
        .arg(&plan)
        .arg("--kernels")
        .arg(&kernels)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("compile")
        .arg("--tir-json")
        .arg(&kernels)
        .arg("-o")
        .arg(&library)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let metadata = dir.join("reduction.so.json");
    // SAFETY: the compiler above produced these files from the exact reduction.
    let native = unsafe { weyl_ffi::native::NativeKernels::load(&library, &metadata) }.unwrap();
    assert_eq!(native.call(0, &[128.]).unwrap(), [128., -32., -4., -1.]);
    let TirKernel::AffineMap(map) = &native.export(0).unwrap().kernel else {
        panic!("expected affine map")
    };
    assert_eq!(map.inputs, ["I1"]);
    assert_eq!(map.outputs, ["I1", "I2", "I3", "I4"]);
    drop(native);
    std::fs::remove_dir_all(dir).unwrap();
}
