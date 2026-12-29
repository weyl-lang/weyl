use weyl_types::prelude::{DlogQuantity, dlog_outputs};

use super::cluster::*;
use super::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DlogPadeParams {
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub var: String,
    /// `estimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100 by dlog-Padé in x`: the bare
    /// targets, the point as written, and its `(name, exact value)` pairs. The integer
    /// names select the Stage B table computed at those values; the others fix its small
    /// parameters, unnamed ones at zero. Without them the estimate is from the Stage A
    /// series `source` itself.
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub point: Option<String>,
    #[serde(default)]
    pub at: Vec<(String, String)>,
}

fn ising_chain_gap(cx: &PassCx, input: &NamedSeries, var: &str) -> bool {
    use weyl_canonical::PauliAxis::{X, Z};
    use weyl_hir::ParamPoly;
    let lattice = &cx.hir.lattice;
    // A nested expansion uses a truncated effective input. The microscopic
    // Ising theorem alone cannot certify its gap.
    if cx.derived_expansions.contains(input.source.as_str())
        || !lattice.chain
        || lattice.open_chain()
        || !matches!(
            lattice.circumference,
            Some(weyl_hir::lattice::Extent::Symbol(_))
        )
        || input.slice.is_some()
        || !matches!(&input.kind,SeriesKind::DispersionPoint{momentum,..} if momentum=="0")
    {
        return false;
    }
    let model = cx
        .expansion_models
        .get(input.source.as_str())
        .unwrap_or(&cx.sir);
    let [a, b] = &model.terms[..] else {
        return false;
    };
    let (field, bond) = if a.tags.is_unperturbed {
        (a, b)
    } else {
        (b, a)
    };
    let [z] = &field.local.factors[..] else {
        return false;
    };
    let [x, y] = &bond.local.factors[..] else {
        return false;
    };
    field.tags.is_unperturbed
        && !bond.tags.is_unperturbed
        && field.orbit == bond.orbit
        && z.axis == Z
        && x.axis == X
        && y.axis == X
        && z.sublattice == x.sublattice
        && x.sublattice == y.sublattice
        && x.offset.0[1] == y.offset.0[1]
        && x.offset.0[0].abs_diff(y.offset.0[0]) == 1
        && field.coeff == ParamPoly::constant(Rational::from_i64(-1))
        && bond.coeff == ParamPoly::linear(var, Rational::from_i64(-1))
}

#[derive(Default)]
pub struct DlogPadePass;

impl Pass for DlogPadePass {
    const NAME: &'static str = "series.dlog_pade";
    type Params = DlogPadeParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let Some(targets) =
            dlog_outputs(&p.targets).filter(|_| p.method.is_empty() || p.method == "dlog-Padé")
        else {
            return pcut_failure(
                node,
                DiagCode::E0101,
                "expected a dlog-Padé estimate of x_c or zν".into(),
            );
        };
        let source = if p.source.is_empty() {
            node.label.to_string()
        } else {
            p.source.clone()
        };
        let pending = |node: &mut PassNode, why: String| {
            node.state = NodeState::Pending;
            PassOutcome::NeedsMore {
                hint: format!("dlog-Padé estimate from `{source}` not produced: {why}"),
            }
        };
        let stage_a = cx
            .series
            .iter()
            .find(|s| {
                s.name == source
                    && s.slice.is_none()
                    && matches!(s.kernel, TirKernel::SeriesTable { .. })
            })
            .cloned();
        // The extrapolation source is always kept, spread or no spread.
        let pade = EpiKind::from_source(
            EpiSource::PadeSpread {
                family: "dlog-Padé".into(),
            },
            EpiMethod::JointEnsemble,
        );
        let finish = |node: &mut PassNode, cx: &PassCx, hints: Vec<String>| {
            let out_err = node.out_err.clone();
            node.state = NodeState::Done;
            let mut rec = TelemetryRecord::done(
                &cx.run_id,
                Self::NAME,
                &out_err,
                t0.elapsed().as_millis() as u64,
            );
            rec.ir.layer = "TIR".to_string();
            rec.hints = hints;
            PassOutcome::Done {
                telemetry: Box::new(rec),
            }
        };

        let Some(point) = p.point.clone().filter(|_| !p.at.is_empty()) else {
            let inputs: Vec<_> = cx
                .series
                .iter()
                .filter(|s| s.name == source && matches!(s.kernel, TirKernel::SeriesTable { .. }))
                .cloned()
                .collect();
            if inputs.is_empty() {
                return pending(node, "no series of that name was computed (it must be a dispersion at a fixed momentum, such as ω(0))".into());
            }
            let mut hints = Vec::new();
            let mut failures = Vec::new();
            let mut combined = Err::exact();
            for input in inputs {
                let TirKernel::SeriesTable { var, coeffs, err } = &input.kernel else {
                    unreachable!()
                };
                if !p.var.is_empty() && p.var != *var {
                    return pending(
                        node,
                        format!("the series is in `{var}`, not in `{}`", p.var),
                    );
                }
                let point = input.slice.as_ref().map(|s| s.point.as_str());
                let out_err = Err {
                    trunc: err.trunc.extrapolate_var(var),
                    epi: err.epi.join(&pade),
                };
                combined.trunc = combined.trunc.join(&out_err.trunc);
                combined.epi = combined.epi.join(&out_err.epi);
                let est = match dlog_pade(coeffs) {
                    Ok(est) => est,
                    Err(e) if point.is_some() || matches!(e, PadeError::TooShort { .. }) => {
                        failures.push(format!("{} {e}", point.unwrap_or_default()));
                        continue;
                    }
                    Err(e) => {
                        return slice_failure(
                            node,
                            format!("dlog-Padé estimate from `{source}` failed: {e}"),
                        );
                    }
                };
                let first = cx.estimates.len();
                push_estimate(cx, &targets, point, &est, (var, coeffs.len()), &out_err);
                for e in &cx.estimates[first..] {
                    combined.epi = combined.epi.join(&e.err.epi);
                }
                if ising_chain_gap(cx, &input, var) {
                    for e in &mut cx.artifacts.estimates[first..] {
                        if e.value == 1.0 {
                            e.certified_bound = Some(CertifiedBound {
                                bound: 0.,
                                source: format!(
                                    "exact free-fermion gap 2|1−{var}| of the infinite transverse-field Ising chain at k=0"
                                ),
                            });
                        }
                    }
                }
                hints.extend(
                    est.rejected
                        .iter()
                        .take(4)
                        .map(|r| format!("[{}/{}] rejected: {}", r.l, r.m, r.reason)),
                );
                if let Some(label) = point {
                    node.params["points"][label] = serde_json::json!(family_summary(&est));
                } else if let Some(obj) = node.params.as_object_mut() {
                    obj.extend(family_summary(&est));
                }
            }
            node.out_err = combined;
            if !failures.is_empty() {
                return pending(node, failures.join(", "));
            }
            return finish(node, cx, hints);
        };

        // Stage B at a point: the table at the written integer values, sliced at the
        // written small-parameter values.
        use weyl_hir::hir::PointValue;
        let mut values = Vec::new();
        for (name, text) in &p.at {
            let value = if text.trim() == "∞" {
                PointValue::Infinity
            } else if let Ok(q) = text.parse::<Rational>() {
                PointValue::Exact(q)
            } else {
                return slice_failure(
                    node,
                    format!("`{name} = {text}` is neither an exact rational value nor `∞`"),
                );
            };
            values.push((name.clone(), value));
        }
        let prefix = format!("{source} @ ");
        let tables: Vec<&NamedSeries> = cx
            .series
            .iter()
            .filter(|s| {
                (s.name.starts_with(&prefix) || s.name == source)
                    && matches!(s.kernel, TirKernel::MultiSeriesTable { .. })
            })
            .collect();
        if tables.is_empty() {
            return pending(
                node,
                format!(
                    "no multi-parameter table of `{source}` was computed (Stage B needs `cluster.eval` with a nonzero `alt_order`)"
                ),
            );
        }
        // The integer parameters are those the tables are fixed at; every one must be named.
        let integer_names: BTreeSet<&String> = tables.iter().flat_map(|s| s.fixed.keys()).collect();
        if let Some(missing) = integer_names
            .iter()
            .find(|n| !values.iter().any(|(m, _)| m == **n))
        {
            return slice_failure(
                node,
                format!(
                    "`{missing}` must be fixed: the tables of `{source}` are computed at fixed {missing}"
                ),
            );
        }
        let selected = tables.iter().find(|s| {
            s.fixed
                .iter()
                .all(|(k, v)| values.iter().any(|(m, x)| m == k && v.matches(x)))
        });
        let Some(input) = selected.map(|s| (*s).clone()) else {
            let computed: Vec<&str> = tables.iter().map(|s| s.name.as_str()).collect();
            return pending(
                node,
                format!(
                    "no table at {point} was computed (have {}); add the value to `cluster.eval` `integer_values`",
                    computed.join(", ")
                ),
            );
        };
        let TirKernel::MultiSeriesTable { vars, terms, err } = &input.kernel else {
            unreachable!("filtered on the kernel");
        };
        let var = if p.var.is_empty() {
            "x".to_string()
        } else {
            p.var.clone()
        };
        let mut small: Vec<(String, Rational)> = Vec::new();
        for (n, v) in values.iter().filter(|(n, _)| !integer_names.contains(n)) {
            let Some(v) = v.exact() else {
                return slice_failure(
                    node,
                    format!(
                        "`{n}` is not an integer parameter of `{}`; it cannot be `∞`",
                        input.name
                    ),
                );
            };
            small.push((n.clone(), v.clone()));
        }
        if let Some((n, _)) = small.iter().find(|(n, _)| *n == var || !vars.contains(n)) {
            return slice_failure(
                node,
                format!(
                    "`{n}` is not a variable of `{}` other than `{var}`",
                    input.name
                ),
            );
        }
        let Some(first_unknown) = total_order(&err.trunc)
            .filter(|(tv, _)| {
                tv.iter()
                    .map(SmolStr::as_str)
                    .eq(vars.iter().map(String::as_str))
            })
            .map(|(_, reached)| reached + 1)
        else {
            return slice_failure(
                node,
                format!(
                    "`{}` is not truncated at a total order in ({}): its tag is {}",
                    input.name,
                    vars.join(", "),
                    err.trunc
                ),
            );
        };
        // Every other variable in the series' order, unnamed ones at zero.
        let at: Vec<(String, Rational)> = vars
            .iter()
            .filter(|v| **v != var)
            .map(|o| {
                let value = small
                    .iter()
                    .find(|(n, _)| n == o)
                    .map_or_else(Rational::zero, |(_, v)| v.clone());
                (o.clone(), value)
            })
            .collect();
        let coeffs = match total_order_slice(vars, terms, &var, &at, first_unknown) {
            Ok(c) => c,
            Err(e) => return slice_failure(node, format!("slice of `{}`: {e}", input.name)),
        };
        let (slice_err, coefficient_errors) = slice_errors(&var, &at, first_unknown, &err.epi);
        // Built from the table actually computed: the static tag of the node assumed the
        // order declared in the program, which a schedule may lower.
        let mut estimate_err = Err {
            trunc: slice_err.trunc.extrapolate_var(&var),
            epi: slice_err.epi.join(&pade),
        };
        // At the origin the slice is the formal substitution κ = 0 and must be the Stage A
        // series, order by order and exactly: the boundary decouples from the bulk there
        // whatever J is.
        let mut stage_a_orders = None;
        if at.iter().all(|(_, v)| v.is_zero())
            && let Some(TirKernel::SeriesTable { coeffs: a, .. }) =
                stage_a.as_ref().map(|s| &s.kernel)
        {
            let n = a.len().min(coeffs.len());
            if let Some(k) = (0..n).find(|&k| a[k] != coeffs[k]) {
                node.state = NodeState::Failed;
                return PassOutcome::Failed(Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "`{}` at {point} differs from the Stage A series `{source}` at {var}^{k}: {} ≠ {}",
                        input.name, coeffs[k], a[k]
                    ),
                ));
            }
            stage_a_orders = Some(n);
        }
        let outcome = dlog_pade(&coeffs);
        let mut slice = CriticalSlice {
            point: point.clone(),
            source: input.name.clone(),
            fixed: input.fixed.clone(),
            var: var.clone(),
            at,
            coeffs,
            err: slice_err,
            coefficient_errors,
            estimate_err: estimate_err.clone(),
            stage_a_orders,
            outcome: Err(String::new()),
        };
        let est = match outcome {
            Ok(est) => est,
            Err(e @ PadeError::TooShort { .. }) => {
                return pending(node, format!("at {point}: {e}"));
            }
            Err(e) => {
                slice.outcome = Err(e.to_string());
                cx.artifacts.push_critical(slice);
                node.state = NodeState::Failed;
                return PassOutcome::Failed(Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "dlog-Padé estimate from `{}` at {point} failed: {e}",
                        input.name
                    ),
                ));
            }
        };
        let first = cx.estimates.len();
        push_estimate(
            cx,
            &targets,
            Some(&point),
            &est,
            (&var, first_unknown as usize),
            &estimate_err,
        );
        for e in &cx.estimates[first..] {
            estimate_err.epi = estimate_err.epi.join(&e.err.epi);
        }
        slice.estimate_err = estimate_err.clone();
        let hints = est
            .rejected
            .iter()
            .take(4)
            .map(|r| format!("[{}/{}] rejected at {point}: {}", r.l, r.m, r.reason))
            .collect();
        if let Some(obj) = node.params.as_object_mut() {
            obj.extend(family_summary(&est));
            obj.insert("slice_source".to_string(), serde_json::json!(input.name));
            obj.insert(
                "slice_err".to_string(),
                serde_json::json!(slice.err.to_string()),
            );
            obj.insert(
                "stage_a_orders".to_string(),
                serde_json::json!(stage_a_orders),
            );
        }
        slice.outcome = Ok(est);
        cx.artifacts.push_critical(slice);
        node.out_err = estimate_err;
        finish(node, cx, hints)
    }
}

fn slice_failure(node: &mut PassNode, why: String) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(Diagnostic::error(
        DiagCode::E0330,
        format!("fixed-parameter dlog-Padé analysis not possible: {why}"),
    ))
}

fn push_estimate(
    cx: &mut PassCx,
    targets: &[(&str, DlogQuantity)],
    point: Option<&str>,
    est: &DlogPade,
    input: (&str, usize),
    err: &Err,
) {
    for &(target, quantity) in targets {
        let (value, spread, agreed_rational) = match quantity {
            DlogQuantity::CriticalPoint => (
                est.x_c,
                est.x_c_spread,
                est.agreed_rational.as_ref().map(|e| e.0.to_string()),
            ),
            DlogQuantity::CriticalExponent => (
                est.z_nu,
                est.z_nu_spread,
                est.agreed_rational.as_ref().map(|e| e.1.to_string()),
            ),
        };
        let mut target_err = err.clone();
        for source in cx.hir.idealizations_of(target) {
            if !target_err.epi.sources.contains(&source) {
                target_err.epi.sources.push(source);
            }
        }
        cx.artifacts.push_estimate(Estimate {
            name: point.map_or_else(|| target.to_owned(), |p| format!("{target} @ {p}")),
            value,
            spread,
            agreed_rational,
            family_size: est.family.len(),
            method: "dlog-Padé".to_string(),
            input: (input.0.to_string(), input.1 as u32),
            err: target_err,
            // The spread of approximants from one finite series bounds nothing.
            certified_bound: None,
        });
    }
}

/// The family diagnostics of an estimate, for the node parameters.
fn family_summary(est: &DlogPade) -> serde_json::Map<String, serde_json::Value> {
    let serde_json::Value::Object(map) = serde_json::json!({
        "known_order": est.known_order,
        "x_c": est.x_c,
        "z_nu": est.z_nu,
        "x_c_spread": est.x_c_spread,
        "z_nu_spread": est.z_nu_spread,
        "family": est
            .family
            .iter()
            .map(|a| serde_json::json!({
                "requested": a.requested.len(),
                "degrees": [a.numerator.len().saturating_sub(1), a.denominator.len() - 1],
                "pole": a.pole,
                "residue": a.residue,
            }))
            .collect::<Vec<_>>(),
        "rejected": est.rejected.len(),
    }) else {
        unreachable!()
    };
    map
}
