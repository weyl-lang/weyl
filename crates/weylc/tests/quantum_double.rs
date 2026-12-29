use weyl_group::FinGroup;
use weyl_oracle::quantum_double::{Cylinder, Prediction, stage_a};
use weyl_series::quantum_double::{Boundary, BoundarySeries};
fn prediction(a: BoundarySeries) -> Prediction {
    let other = a.circumference.map(|_| {
        a.hopping[0]
            .iter()
            .map(|(&key, t)| (key, t.clone() - a.hopping[1][&key].clone()))
            .collect()
    });
    let sign = a.sign.map(|s| {
        let t = prediction(*s);
        (t.gap, t.other.unwrap())
    });
    Prediction {
        sign,
        density: a.density,
        gap: a.gap,
        pinned: a.pinned,
        other,
    }
}
#[test]
fn independent_potts_and_edge_controls() {
    let g = FinGroup::named("S3").unwrap();
    for size in [3, 2, 1] {
        let k = g.subgroups().into_iter().find(|s| s.len() == size).unwrap();
        let model = Boundary::new(&g, &k, 2).unwrap();
        let cylinder = Cylinder {
            order: 6,
            mul: &g.mul,
            inverse: &g.inv,
            subgroup: &k,
            j: 2,
        };
        for l in [2, 3] {
            let a = model.stage_b(6, Some(l)).unwrap();
            let now = std::time::Instant::now();
            if size == 1 {
                assert_ne!(a.gap, a.sign.as_ref().unwrap().gap);
            }
            let mut claim = prediction(a);
            let v = cylinder.verify(l, 6, &claim);
            if l == 2 {
                claim.gap.insert((4, 2), weyl_num::Rational::one());
                assert!(
                    matches!(cylinder.verify(l,6,&claim),weyl_oracle::Verdict::Fail(d) if d.first_bad_order==Some(6))
                );
            }
            assert!(v.is_pass(), "{v:?}");
            println!("{size} L{l} {:?} {v:?}", now.elapsed());
        }
        let n = if size == 1 { 8 } else { 10 };
        let a = model.stage_a(n).unwrap();
        let now = std::time::Instant::now();
        let v = stage_a(6 / size, n, &prediction(a));
        assert!(v.is_pass(), "{v:?}");
        println!("{size} A {:?} {v:?}", now.elapsed());
    }
}
#[test]
fn double_mcp() {
    use serde_json::json;
    use weylc::mcp::McpSession;
    for (stem, src, order) in [
        (
            "ds3",
            include_str!("../../../examples/ds3_boundary_pcut.weyl"),
            10,
        ),
        (
            "ds3_z3",
            include_str!("../../../examples/ds3_z3_boundary_pcut.weyl"),
            10,
        ),
        (
            "ds3_rough",
            include_str!("../../../examples/ds3_rough_boundary_pcut.weyl"),
            8,
        ),
    ] {
        let name = &format!("{stem}_boundary_pcut.weyl");
        let session = weylc::CompileSession::from_source(name, src);
        assert_eq!(session.format(), src);
        let mut s = McpSession::new(name, src, Default::default()).unwrap();
        let dir = std::env::var_os("WEYL_R6_EVIDENCE").map(std::path::PathBuf::from);
        if let Some(path) = &dir {
            s.log_to(Box::new(
                std::fs::File::create(path.join(format!("{stem}.jsonl"))).unwrap(),
            ))
            .unwrap();
        }
        let mut previews = vec![];
        for node in ["pcut.double", "series.dlog_pade", "oracle.double"] {
            if order == 8 && node == "series.dlog_pade" {
                continue;
            }
            previews.push(
                s.call_tool(
                    "weyl.query",
                    &json!({"kind":"plan_preview","node":node,"params":{}}),
                )
                .unwrap(),
            );
        }
        assert_eq!(previews[0]["estimate"]["pure_order"], order);
        let action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":s.graph_id(),"plan":[{"node":"pcut.double","params":{}},{"node":"oracle.double","params":{}}],"budget":{}});
        let result = s.call_tool("weyl.schedule.submit", &action).unwrap();
        let telemetry = s
            .call_tool("weyl.run.telemetry", &json!({"run_id":"r-000001"}))
            .unwrap();
        if let Some(path) = dir {
            std::fs::write(
                path.join(format!("{stem}_telemetry.json")),
                serde_json::to_vec_pretty(
                    &json!({"preview":previews,"telemetry":telemetry,"run":result}),
                )
                .unwrap(),
            )
            .unwrap();
        }
        assert!(
            telemetry["records"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["node"] == "oracle.double" && r["status"] == "pass"),
            "{telemetry}"
        );
    }
}
#[test]
fn toric_dual() {
    use weyl_num::Rational as R;
    use weyl_series::PcutExpansion;
    use weyl_series::cluster::{
        ParamRoles, delta_q_values, one_particle_series, vacuum_energy_series,
    };
    use weylc::CompileSession;
    let src = include_str!("../../../examples/toric_boundary.weyl");
    let checked = CompileSession::from_source("toric_boundary.weyl", src).check();
    assert!(!checked.has_errors());
    let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);
    let lattice = &checked.hir.lattice;
    let g = FinGroup::cyclic(2);
    let pure = ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]);
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 10);
    let density = vacuum_energy_series(&sir, lattice, &pure, 10, &tables, None).unwrap();
    let particle = one_particle_series(&sir, lattice, &pure, 10, &tables, &density, None).unwrap();
    for j in [2, 3] {
        let model = Boundary::new(&g, &[0], j).unwrap();
        let a = model.stage_a(10).unwrap();
        let b = model.stage_b(6, None).unwrap();
        let roles = ParamRoles {
            vars: vec!["x".into(), "κ₁".into(), "κ₂".into()],
            zeroed: vec![],
            integers: vec!["J".into()],
            fixed: Some([("J".into(), i64::from(j))].into_iter().collect()),
        };
        let dq = delta_q_values(&sir, lattice, &roles).unwrap();
        let tables = PcutExpansion::with_order(&dq, 6);
        let vac = vacuum_energy_series(&sir, lattice, &roles, 6, &tables, None).unwrap();
        let hop = one_particle_series(&sir, lattice, &roles, 6, &tables, &vac, None).unwrap();
        assert_eq!(hop.reached, 6);
        let half = R::new_i64(1, 2).unwrap();
        for (&(x, k), value) in &b.density {
            let key = vec![x as u32, k as u32, 0];
            if x + k > 0 {
                let shift = if x + k == 1 { half.clone() } else { R::zero() };
                assert_eq!(
                    *value,
                    vac.terms.get(&key).cloned().unwrap_or_default() * half.clone() - shift
                );
            }
            for (d, t) in b.hopping.iter().enumerate() {
                let expected = hop
                    .terms
                    .get(&[d as i32, 0])
                    .and_then(|p| p.get(&key))
                    .cloned()
                    .unwrap_or_default();
                assert_eq!(t[&(x, k)], expected * half.clone(), "J={j}, {key:?}, d={d}");
            }
        }
        // The h-edge field flips two stars, so it cannot be the single-plaquette dual.
        assert_ne!(
            b.density[&(0, 2)],
            vac.terms[&vec![0, 0, 2]].clone() * half.clone()
        );
        for r in 0..=10 {
            let key = (r as usize, 0);
            use weyl_oracle::FreeFermionOracle as F;
            if r > 0 {
                assert_eq!(density.per_cell[r as usize], F::exact_e0_coeff(r));
            }
            assert_eq!(a.gap[&key], F::exact_gap_coeff(r) * half.clone());
            assert_eq!(
                a.density[&key],
                F::exact_e0_coeff(r) * half.clone() - if r < 2 { half.clone() } else { R::zero() }
            );
            for (d, t) in a.hopping.iter().enumerate() {
                let toric = &particle.hops[&[d as i32, 0]][r as usize];
                assert_eq!(t[&key], toric.clone() * half.clone());
                assert_eq!(*toric, F::exact_hopping_coeff(d as i32, r));
            }
        }
    }
}

#[test]
fn nonnormal_raw_three_cell_control() {
    let g = FinGroup::named("S3").unwrap();
    let k = g.subgroups().into_iter().find(|s| s.len() == 2).unwrap();
    let b = Boundary::new(&g, &k, 3)
        .unwrap()
        .stage_b(6, Some(3))
        .unwrap();
    let cylinder = Cylinder {
        order: 6,
        mul: &g.mul,
        inverse: &g.inv,
        subgroup: &k,
        j: 3,
    };
    let result = cylinder.verify(3, 6, &prediction(b));
    assert!(result.is_pass(), "{result:?}");
}

#[test]
fn cylinder_rejects_large_groups_before_enumerating_subgroups() {
    let source = include_str!("../../../examples/ds3_boundary_pcut.weyl")
        .replace("S₃, 2", "Z2×Z2×Z2×Z2×Z2×Z2×Z2×Z2, 2");
    let checked = weylc::CompileSession::from_source("large.weyl", source).check();
    assert!(
        checked.diagnostics.iter().any(|d| d.is_error()
            && d.code == weyl_syntax::DiagCode::E0412
            && d.message.contains("order at most 32")
            && d.labels
                .iter()
                .any(|l| l.primary && l.span.start < l.span.end)),
        "{:?}",
        checked.diagnostics
    );
}

#[test]
fn cylinder_backend_limits_are_checked_before_execution() {
    let src = include_str!("../../../examples/ds3_boundary_pcut.weyl");
    for (from, to) in [
        ("total order 6", "total order 7"),
        ("L = 3", "L = 4"),
        ("S₃, 2", "S₃, 9"),
        ("x¹¹", "x¹²"),
    ] {
        let source = src.replace(from, to);
        let file = weyl_syntax::FileId(0);
        let parsed = weyl_syntax::parse(&source, file);
        assert!(
            weyl_hir::elaborate(&parsed.syntax(), file)
                .diagnostics
                .is_empty(),
            "{to}"
        );
        let checked = weylc::CompileSession::from_source("limits.weyl", source).check();
        assert!(
            checked.diagnostics.iter().any(|d| d.is_error()
                && d.code == weyl_syntax::DiagCode::E0412
                && d.labels
                    .iter()
                    .any(|l| l.primary && l.span.start < l.span.end)),
            "{to}"
        );
    }
}
