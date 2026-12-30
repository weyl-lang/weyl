//! Exact cylinder series and the independent microscopic comparison.
use super::*;
use serde_json::json;
use weyl_hir::CylinderModel;
use weyl_oracle::quantum_double::{self, DoubleRequest, DoubleRingSubmission, Poly, Prediction};
use weyl_series::quantum_double::{Boundary, BoundarySeries, Polynomial};

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct DoubleExpandParams {
    effective: String,
    density: String,
    dispersion: String,
    gap: String,
    pure_order: u32,
    total_order: u32,
    compare_through: Option<u32>,
}
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct DoubleOracleParams {
    target: String,
    density: String,
    dispersion: String,
    gap: String,
    pure_order: u32,
    total_order: u32,
    circumference: u32,
    directions: u32,
    precision: String,
}
#[derive(Default)]
pub(super) struct DoubleExpandPass;
#[derive(Default)]
pub(super) struct DoubleOraclePass;
fn publish(
    artifacts: &mut Artifacts,
    m: &CylinderModel,
    p: &DoubleExpandParams,
    data: &BoundarySeries,
    pure: bool,
) {
    let mut write = |name: String, kind, poly: &Polynomial| {
        let kernel = if pure {
            TirKernel::SeriesTable {
                var: m.x.to_string(),
                coeffs: poly.values().cloned().collect(),
                err: Err::perturbative(Trunc::box_trunc(&[(&m.x, p.pure_order + 1)])),
            }
        } else {
            let mut terms: Vec<_> = poly
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(&(x, k), v)| (vec![x as u32, k as u32], v.clone()))
                .collect();
            terms.sort_by_key(|(e, _)| (e[0] + e[1], e[1]));
            TirKernel::MultiSeriesTable {
                vars: vec![m.x.to_string(), m.kappa.to_string()],
                terms,
                err: Err::perturbative(Trunc::total_trunc(&[&m.x, &m.kappa], p.total_order + 1)),
            }
        };
        artifacts.push_tir_kernel(kernel.clone());
        artifacts.push_series(NamedSeries {
            name,
            kind,
            kernel,
            source: p.effective.to_string(),
            fixed: BTreeMap::new(),
            slice: None,
            coefficient_coverage: vec![],
        });
    };
    write(
        p.density.to_string(),
        SeriesKind::VacuumDensity {
            density: Some(p.density.to_string()),
            reference_shift: Rational::zero(),
        },
        &data.density,
    );
    let mut band = |label: &str, energy: &str, hops: &[Polynomial], gap: &Polynomial| {
        let dispersion = format!("{}{label}", p.dispersion);
        for (i, poly) in hops.iter().enumerate() {
            write(
                format!("{dispersion}.t[{i}]"),
                SeriesKind::Hopping {
                    dispersion: dispersion.clone(),
                    delta: i as i32,
                    row: 0,
                    imaginary: false,
                },
                poly,
            );
        }
        write(
            format!("{}{energy}", p.gap),
            SeriesKind::DispersionPoint {
                dispersion,
                momentum: "0".into(),
            },
            gap,
        );
    };
    band("", "", &data.hopping, &data.gap);
    if let Some(pin) = &data.pinned {
        band(".pinned", ".pinned", std::slice::from_ref(pin), pin);
    }
    if let Some(sign) = &data.sign {
        band(".sign", ".sign", &sign.hopping, &sign.gap);
    }
}
fn other(b: &BoundarySeries) -> Polynomial {
    // L=2: cos π=-1 with one antipode. L=3: 2cos(2π/3)=-1.
    b.hopping[0]
        .iter()
        .map(|(&key, v)| (key, v.clone() - b.hopping[1][&key].clone()))
        .collect()
}
impl Pass for DoubleExpandPass {
    const NAME: &'static str = "pcut.double";
    type Params = DoubleExpandParams;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t = Instant::now();
        let Some(m) = cx.sir.cylinder() else {
            return cluster::pcut_failure(node, DiagCode::E0412, "missing cylinder".into());
        };
        let compute = || -> Result<_, String> {
            let model = Boundary::new(&m.group, &m.subgroup, m.bulk_gap)?;
            let a = model.stage_a(p.pure_order as usize)?;
            let b = model.stage_b(p.total_order as usize, None)?;
            let mut rings = vec![];
            for circumference in 2..=p.compare_through.unwrap_or_default() {
                let f = model.stage_b(p.total_order as usize, Some(circumference as usize))?;
                let prediction = Prediction {
                    other: Some(other(&f)),
                    density: f.density,
                    gap: f.gap,
                    pinned: f.pinned,
                    sign: f.sign.map(|s| {
                        let momentum = other(&s);
                        (s.gap, momentum)
                    }),
                };
                rings.push(DoubleRingSubmission {
                    circumference,
                    prediction,
                });
            }
            Ok((a, b, rings))
        };
        let (a, b, rings) = match compute() {
            Ok(data) => data,
            Err(e) => return cluster::pcut_failure(node, DiagCode::E0412, e),
        };
        publish(&mut cx.artifacts, m, p, &a, true);
        publish(&mut cx.artifacts, m, p, &b, false);
        if !rings.is_empty() {
            cx.artifacts
                .insert_double_rings(p.effective.as_str().into(), rings);
        }
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t.elapsed().as_millis() as u64,
        );
        rec.ir = IrStats {
            layer: "TIR".into(),
            terms_peak: cx
                .series
                .iter()
                .map(|s| match &s.kernel {
                    TirKernel::SeriesTable { coeffs, .. } => coeffs.len() as u64,
                    TirKernel::MultiSeriesTable { terms, .. } => terms.len() as u64,
                    _ => 0,
                })
                .sum(),
            bytes_peak: serde_json::to_vec(&cx.tir_kernels).map_or(0, |v| v.len() as u64),
            ..Default::default()
        };
        node.state = NodeState::Done;
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}
fn poly(artifacts: &Artifacts, name: &str, pure: bool) -> Option<Poly> {
    artifacts
        .series
        .iter()
        .filter(|s| s.name == name)
        .find_map(|s| match &s.kernel {
            TirKernel::SeriesTable { coeffs, .. } if pure => Some(
                coeffs
                    .iter()
                    .enumerate()
                    .map(|(i, c)| ((i, 0), c.clone()))
                    .collect(),
            ),
            TirKernel::MultiSeriesTable { terms, .. } if !pure => Some(
                terms
                    .iter()
                    .map(|(e, c)| ((e[0] as usize, e[1] as usize), c.clone()))
                    .collect(),
            ),
            _ => None,
        })
}
impl Pass for DoubleOraclePass {
    const NAME: &'static str = "oracle.double";
    type Params = DoubleOracleParams;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t = Instant::now();
        let request = DoubleRequest {
            density: &p.density,
            dispersion: &p.dispersion,
            gap: &p.gap,
            pure_order: p.pure_order,
            total_order: p.total_order,
            circumference: p.circumference,
        };
        let quantum_double::DoubleCheck {
            verdict,
            results,
            coverage,
        } = quantum_double::check(
            cx.original_sir().cylinder(),
            request,
            |name, pure| poly(&cx.artifacts, name, pure),
            cx.artifacts
                .double_rings
                .get(p.target.as_str())
                .map_or(&[], Vec::as_slice),
        );
        cx.artifacts.extend_verdicts(results.clone());
        let mut overall = verdict.to_record(
            p.target.clone(),
            weyl_oracle::VerifierKind::QuantumDouble,
            Self::NAME,
        );
        overall.coverage = Some(format!(
            "quantum double cylinder L={}, pure≤{}, total≤{}",
            p.circumference, p.pure_order, p.total_order
        ));
        cx.artifacts.push_verification(overall);
        for (sub_name, sub_verdict) in &results {
            cx.artifacts.push_verification(sub_verdict.to_record(
                format!("{}:{sub_name}", p.target),
                weyl_oracle::VerifierKind::QuantumDouble,
                Self::NAME,
            ));
        }
        let through = p.circumference - 1;
        let mut comparisons = vec![];
        for s in &mut cx.artifacts.series {
            let pure = matches!(s.kernel, TirKernel::SeriesTable { .. });
            let mobile = matches!(&s.kind,SeriesKind::Hopping{dispersion,..} if !dispersion.ends_with(".pinned"));
            let checked = match (pure, mobile) {
                (true, true) => coverage.pure_hopping,
                (true, false) => coverage.pure,
                (false, true) => coverage.mixed_hopping,
                (false, false) => coverage.mixed,
            };
            s.mark_coverage(checked);
            comparisons.push(json!({"observable":s.name,"stage":if pure{"A"}else{"B"},"coefficient_coverage":s.coefficient_coverage}));
        }
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t.elapsed().as_millis() as u64,
        );
        rec.ir.layer = "TIR".into();
        rec.status = match &verdict {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            _ => "inconclusive",
        }
        .into();
        rec.oracle = Some(OracleTelemetry {
            kind: "quantum double ED".into(),
            verdict: rec.status.clone(),
            observable: p.target.clone(),
            residual_slope: None,
            expected_slope: None,
            first_bad_order: match &verdict {
                Verdict::Fail(d) => d.first_bad_order,
                _ => None,
            },
            sectors: Some(json!(results)),
            precision: Some(p.precision.clone()),
            size_l: Some(p.circumference),
            comparisons: Some(json!(comparisons)),
            unreduced_control: Some(
                json!({"finite_order":p.total_order,"directions":p.directions,"through_before_wrap":through}),
            ),
            ed_work: None,
            counterexample: None,
        });
        node.state = NodeState::Done;
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompileSession;
    use weyl_oracle::InconclusiveCause;

    #[test]
    fn declared_parameters_are_not_tunable() {
        let scheduler = HeuristicScheduler::new();
        for pass in ["pcut.double", "oracle.double"] {
            scheduler.validate_step(pass, &json!({})).unwrap();
            assert!(
                scheduler
                    .validate_step(pass, &json!({"total_order":1}))
                    .is_err()
            );
        }
    }

    #[test]
    fn replay_checks_submissions_without_recomputing_them() {
        let source = include_str!("../../../../examples/ds3_z3_boundary_pcut.weyl")
            .replace("x¹¹", "x³")
            .replace("total order 6", "total order 2")
            .replace("L = 3", "L = 2");
        let session = CompileSession::from_source("submission.weyl", source);
        let run = |previous: Option<&crate::PipelineReport>| {
            session
                .run_targets(
                    "test",
                    &Default::default(),
                    Default::default(),
                    None,
                    &["oracle.double".into()],
                    previous,
                )
                .unwrap()
        };
        let mut initial = run(None);
        assert!(initial.sir.terms.is_empty());
        assert_eq!(initial.sir.cylinder().unwrap().bulk_gap, 2);
        assert_eq!(initial.artifacts.double_rings["H_eff"].len(), 1);
        assert!(
            initial.verdicts.iter().all(|(_, v)| v.is_pass()),
            "{:?}",
            initial.verdicts
        );
        for (name, pure) in ["ω.t[1]", "Δ", "e₀"]
            .into_iter()
            .flat_map(|name| [(name, true), (name, false)])
        {
            let i = initial
                .series
                .iter()
                .position(|s| {
                    s.name == name && pure == matches!(s.kernel, TirKernel::SeriesTable { .. })
                })
                .unwrap();
            let original = initial.series[i].kernel.clone();
            let value = match &mut initial.artifacts.series[i].kernel {
                TirKernel::SeriesTable { coeffs, .. } => &mut coeffs[1],
                TirKernel::MultiSeriesTable { terms, .. } => {
                    &mut terms.iter_mut().find(|(key, _)| key == &[1, 0]).unwrap().1
                }
                _ => unreachable!(),
            };
            *value = value.clone() + Rational::one();
            let report = run(Some(&initial));
            assert!(
                report
                    .graph
                    .nodes
                    .iter()
                    .any(|(_, node)| node.pass == "oracle.double" && node.state == NodeState::Done)
            );
            assert!(
                report
                    .verdicts
                    .iter()
                    .any(|(_, v)| matches!(v,Verdict::Fail(d) if d.first_bad_order==Some(1))),
                "{name}"
            );
            let telemetry = report.telemetry.last().unwrap().oracle.as_ref().unwrap();
            assert_eq!(telemetry.verdict, "fail");
            assert_eq!(telemetry.first_bad_order, Some(1));
            initial.artifacts.series[i].kernel = original;
        }
        initial.artifacts.double_rings.remove("H_eff");
        let report = run(Some(&initial));
        assert!(report.verdicts.iter().any(|(_, v)| matches!(
            v,
            Verdict::Inconclusive {
                cause: InconclusiveCause::MissingInput,
                ..
            }
        )));
    }

    #[test]
    fn oracle_double_reads_original_sir_independently_of_cx_sir_mutation() {
        let source = include_str!("../../../../examples/ds3_z3_boundary_pcut.weyl")
            .replace("x¹¹", "x³")
            .replace("total order 6", "total order 2")
            .replace("L = 3", "L = 2");
        let checked = CompileSession::from_source("iso.weyl", source).check();
        let (sir, mut graph) = weyl_hir::lower_to_sir(&checked.hir);
        let mut cx = PassCx::new(checked.hir, sir, Default::default());
        let scheduler = HeuristicScheduler::new();
        scheduler
            .run_selected(&mut graph, &mut cx, &["pcut.double".into()])
            .unwrap();
        // Mutating `cx.sir` after expansion must not affect `oracle.double`, which
        // reads its reference cylinder strictly from `cx.original_sir`.
        cx.sir.systems.clear();
        assert!(cx.sir.cylinder().is_none());
        assert!(cx.original_sir().cylinder().is_some());
        scheduler
            .run_selected(&mut graph, &mut cx, &["oracle.double".into()])
            .unwrap();
        assert!(
            !cx.verdicts.is_empty() && cx.verdicts.iter().all(|(_, v)| v.is_pass()),
            "{:?}",
            cx.verdicts
        );
    }
}
