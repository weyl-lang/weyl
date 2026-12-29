//! Exact cylinder series and the independent microscopic comparison.
use super::*;
use serde_json::json;
use weyl_hir::elaborate::double::DoubleBoundary;
use weyl_oracle::quantum_double::{Cylinder, Prediction, stage_a};
use weyl_series::quantum_double::{Boundary, BoundarySeries, Polynomial};

#[derive(Default)]
pub(super) struct Expand;
#[derive(Default)]
pub(super) struct Compare;
fn publish(cx: &mut PassCx, m: &DoubleBoundary, data: &BoundarySeries, pure: bool) {
    let mut write = |name: String, kind, poly: &Polynomial| {
        let kernel = if pure {
            TirKernel::SeriesTable {
                var: m.x.to_string(),
                coeffs: poly.values().cloned().collect(),
                err: Err::perturbative(Trunc::box_trunc(&[(&m.x, m.pure + 1)])),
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
                err: Err::perturbative(Trunc::total_trunc(&[&m.x, &m.kappa], m.total + 1)),
            }
        };
        cx.artifacts.push_tir_kernel(kernel.clone());
        cx.artifacts.push_series(NamedSeries {
            name,
            kind,
            kernel,
            source: m.effective.to_string(),
            fixed: BTreeMap::new(),
            slice: None,
            coefficient_coverage: vec![],
        });
    };
    write(
        m.density.to_string(),
        SeriesKind::VacuumDensity {
            density: Some(m.density.to_string()),
            reference_shift: Rational::zero(),
        },
        &data.density,
    );
    let mut band = |label: &str, energy: &str, hops: &[Polynomial], gap: &Polynomial| {
        let dispersion = format!("{}{label}", m.dispersion);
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
            format!("{}{energy}", m.gap),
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
impl Pass for Expand {
    const NAME: &'static str = "pcut.double";
    type Params = scheduler::DeclaredParams;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, _: &Self::Params) -> PassOutcome {
        let t = Instant::now();
        let Some(m) = cx.hir.double_boundary().cloned() else {
            return cluster::pcut_failure(node, DiagCode::E0412, "missing cylinder".into());
        };
        let compute = || -> Result<_, String> {
            let model = Boundary::new(&m.group, &m.subgroup, m.j)?;
            let a = model.stage_a(m.pure as usize)?;
            let b = model.stage_b(m.total as usize, None)?;
            Ok((a, b))
        };
        let (a, b) = match compute() {
            Ok(data) => data,
            Err(e) => return cluster::pcut_failure(node, DiagCode::E0412, e),
        };
        publish(cx, &m, &a, true);
        publish(cx, &m, &b, false);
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
fn other(b: &BoundarySeries) -> Polynomial {
    // L=2: cos π=-1 with one antipode. L=3: 2cos(2π/3)=-1.
    b.hopping[0]
        .iter()
        .map(|(&key, v)| (key, v.clone() - b.hopping[1][&key].clone()))
        .collect()
}
fn poly(cx: &PassCx, name: &str, pure: bool) -> Result<Polynomial, String> {
    cx.series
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
        .ok_or_else(|| format!("missing series {name}"))
}
fn coefficient(p: &Polynomial, key: (usize, usize)) -> Rational {
    p.get(&key).cloned().unwrap_or_default()
}
fn controls(cx: &PassCx, m: &DoubleBoundary) -> Result<Vec<(String, Verdict)>, String> {
    let group = &m.group;
    let model = Boundary::new(group, &m.subgroup, m.j)?;
    let q = group.order as usize / m.subgroup.len();
    let prediction = |pure| -> Result<_, String> {
        Ok(Prediction {
            density: poly(cx, &m.density, pure)?,
            gap: poly(cx, &m.gap, pure)?,
            pinned: if m.subgroup.len() > 1 {
                Some(poly(cx, &format!("{}.pinned", m.gap), pure)?)
            } else {
                None
            },
            other: None,
            sign: None,
        })
    };
    let a = prediction(true)?;
    let mut results = vec![("Potts ED".into(), stage_a(q, m.pure as usize, &a))];
    if q == 2 {
        let half = Rational::new_i64(1, 2).unwrap();
        for i in 0..=m.pure {
            let key = (i as usize, 0);
            let e = FreeFermionOracle::exact_e0_coeff(i) * half.clone()
                - if i < 2 {
                    half.clone()
                } else {
                    Rational::zero()
                };
            if a.density[&key] != e
                || a.gap[&key] != FreeFermionOracle::exact_gap_coeff(i) * half.clone()
            {
                return Err(format!("free-fermion disagreement at order {i}"));
            }
            for d in 0..=m.pure {
                if poly(cx, &format!("{}.t[{d}]", m.dispersion), true)?[&key]
                    != FreeFermionOracle::exact_hopping_coeff(d as i32, i) * half.clone()
                {
                    return Err(format!(
                        "free-fermion hopping discrepancy at {i}, distance {d}"
                    ));
                }
            }
        }
        results.push(("free fermions".into(), Verdict::Pass));
    }
    let b = prediction(false)?;
    let raw = Cylinder {
        order: group.order as usize,
        mul: &group.mul,
        inverse: &group.inv,
        subgroup: &m.subgroup,
        j: m.j as usize,
    };
    for l in 2..=m.compare.unwrap_or_default() as usize {
        let n = m.total as usize;
        let f = model.stage_b(n, Some(l))?;
        let p = Prediction {
            other: Some(other(&f)),
            density: f.density,
            gap: f.gap,
            pinned: f.pinned,
            sign: f.sign.map(|s| (s.gap.clone(), other(&s))),
        };
        for (u, v) in [(&b.density, &p.density), (&b.gap, &p.gap)]
            .into_iter()
            .chain(b.pinned.iter().zip(&p.pinned))
        {
            for (&key, value) in v {
                if key.0 + key.1 < l && coefficient(u, key) != *value {
                    return Err(format!("pre-wrap mismatch on L={l} at {key:?}"));
                }
            }
        }
        // Test the other momentum too. Up to order L-1, fold the
        // thermodynamic hoppings onto the periodic ring before comparing.
        for (suffix, zero, other) in std::iter::once(("", &p.gap, p.other.as_ref().unwrap()))
            .chain(p.sign.iter().map(|(z, h)| (".sign", z, h)))
        {
            let gap = poly(cx, &format!("{}{suffix}", m.gap), false)?;
            let hops = (0..=n)
                .map(|d| poly(cx, &format!("{}{suffix}.t[{d}]", m.dispersion), false))
                .collect::<Result<Vec<_>, _>>()?;
            for (&key, expected) in other {
                if key.0 + key.1 >= l {
                    continue;
                }
                let folded = hops
                    .iter()
                    .enumerate()
                    .fold(Rational::zero(), |acc, (d, t)| {
                        let factor = if d == 0 {
                            1
                        } else if d % l == 0 {
                            2
                        } else if l == 2 {
                            -2
                        } else {
                            -1
                        };
                        acc + coefficient(t, key) * Rational::from_i64(factor)
                    });
                if coefficient(&gap, key) != zero[&key] || folded != *expected {
                    return Err(format!("pre-wrap dispersion mismatch on L={l} at {key:?}"));
                }
            }
        }
        results.push((format!("raw edge ED L={l}"), raw.verify(l, n, &p)));
    }
    Ok(results)
}
impl Pass for Compare {
    const NAME: &'static str = "oracle.double";
    type Params = scheduler::DeclaredParams;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, _: &Self::Params) -> PassOutcome {
        let t = Instant::now();
        let Some(m) = cx.hir.double_boundary().cloned() else {
            return cluster::pcut_failure(node, DiagCode::E0330, "missing cylinder".into());
        };
        let results = match controls(cx, &m) {
            Ok(v) => v,
            Err(e) => return cluster::pcut_failure(node, DiagCode::E0330, e),
        };
        let verdict = results
            .iter()
            .find(|(_, v)| matches!(v, Verdict::Fail(_)))
            .or_else(|| results.iter().find(|(_, v)| !v.is_pass()))
            .map_or(Verdict::Pass, |(_, v)| v.clone());
        cx.artifacts.extend_verdicts(results.clone());
        let through = m.compare.unwrap_or(1) - 1;
        let q = m.group.order as usize / m.subgroup.len();
        let mut comparisons = vec![];
        for s in &mut cx.artifacts.series {
            let pure = matches!(s.kernel, TirKernel::SeriesTable { .. });
            let verified = verdict.is_pass()
                && (!matches!(s.kind, SeriesKind::Hopping { .. })
                    || pure && q == 2
                    || s.name.contains(".pinned"));
            let reached = if pure { m.pure } else { through.min(m.total) };
            // At order 2 the two momenta on L=3 alias t[1] and t[2].
            let checked = if verified {
                Some(reached)
            } else if verdict.is_pass() && !pure {
                Some(reached.min(1))
            } else {
                None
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
            observable: m.effective.to_string(),
            residual_slope: None,
            expected_slope: None,
            first_bad_order: None,
            sectors: Some(json!(results)),
            precision: Some("double-double".into()),
            size_l: m.compare,
            comparisons: Some(json!(comparisons)),
            unreduced_control: Some(
                json!({"finite_order":m.total,"directions":m.total+1,"through_before_wrap":through}),
            ),
            ed_work: None,
            counterexample: None,
        });
        node.state = if verdict.is_pass() {
            NodeState::Done
        } else {
            NodeState::Failed
        };
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}
