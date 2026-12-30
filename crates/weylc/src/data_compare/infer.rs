use super::*;
mod external;

/// One estimated parameter of a prediction.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InferredParameter {
    /// The name the estimate is bound to: `J @ gap of D`.
    pub name: String,
    pub parameter: String,
    pub value: f64,
    /// The ends of the interval at the stated number of standard deviations: where χ²,
    /// minimized over the other parameters, stays within that number squared of its
    /// minimum.
    pub lower: f64,
    pub upper: f64,
    /// The standard error from the curvature of χ² at the minimum.
    pub standard_error: f64,
    /// A common bounded displacement, kept separate from statistical error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub certified_radius: Option<f64>,
    /// How far the estimate moves when the terms of the last retained order are dropped: a
    /// diagnostic of the truncation, not a bound. Absent when the prediction without those
    /// terms no longer determines the parameters.
    pub truncation_shift: Option<f64>,
}

/// The parameters of a prediction estimated from a data set by least squares.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Inference {
    pub measured_rows: Vec<MeasuredRow>,
    pub unit: Option<String>,
    pub bound_backed: bool,
    pub certified_radius: Option<f64>,
    pub backend: Option<EpiSource>,
    pub sampled_errors: Vec<f64>,
    pub inputs: Vec<EstimatedInput>,
    /// Columns indexed by earlier estimate name, rows in parameter order.
    pub sensitivities: BTreeMap<String, Vec<f64>>,
    pub cross_covariance: BTreeMap<String, Vec<f64>>,
    pub source: String,
    pub dataset: String,
    pub column: String,
    pub file: String,
    /// SHA-256 of the bytes of the file the estimate read.
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlations: Option<CorrelationSource>,
    pub rows: usize,
    pub sigmas: u32,
    pub parameters: Vec<InferredParameter>,
    /// The covariance of the estimates, in the order of `parameters`: the inverse of the
    /// curvature of χ² at the minimum.
    #[serde(skip_serializing_if = "single")]
    pub covariance: Vec<Vec<f64>>,
    /// The total order of the last terms the fit used, and of the last terms the
    /// prediction holds.
    pub order: u32,
    pub available: u32,
    /// `Σ r²/σ²` at the minimum, with the uncertainty of the data alone.
    pub chi2_data: f64,
    /// `Σ r²/(σ² + δ²)` at the same parameters, with the size `δ` of the last retained
    /// order added in quadrature.
    pub chi2_total: f64,
    /// Rows less estimated parameters.
    pub degrees_of_freedom: usize,
    pub p_data: f64,
    pub p_total: f64,
    pub level: f64,
    pub largest_uncertainty: f64,
    pub largest_diagnostic: f64,
    /// Whether the prediction at its best parameters is consistent with the data.
    pub verdict: String,
}

pub(super) fn single(covariance: &[Vec<f64>]) -> bool {
    covariance.len() <= 1
}

/// The starting values of each parameter: the origin of the expansion and points on both
/// sides of it.
pub(super) const STARTS: [f64; 9] = [0.0, 0.1, -0.1, 0.3, -0.3, 1.0, -1.0, 3.0, -3.0];

pub(super) fn joint(cx: &PassCx, a: &str, b: &str) -> f64 {
    for fit in cx.inferences.iter().rev() {
        let pos = |name: &str| fit.parameters.iter().position(|q| q.name == name);
        match (pos(a), pos(b)) {
            (Some(i), Some(j)) => return fit.covariance[i][j],
            (Some(i), None) => return fit.cross_covariance.get(b).map_or(0., |c| c[i]),
            (None, Some(i)) => return fit.cross_covariance.get(a).map_or(0., |c| c[i]),
            _ => {}
        }
    }
    0.
}
pub(super) fn infer(cx: &PassCx, p: &CompareParams) -> Result<(Inference, Err), Undecided> {
    check_column_dim(cx, &p.target, p)?;
    let undetermined = |why: String| (InconclusiveCause::Comparison, why);
    let (mut prediction, theory_err) = prediction(cx, &p.target).map_err(missing)?;
    // Profiling an additive calibration over a common certified shift
    // translates the whole statistical interval by every shift in [-r,r].
    let radius = if p.offset {
        let Prediction::Number {
            value,
            bound: Some(r),
            ..
        } = prediction
        else {
            return Err(unsupported(
                "plus offset requires an independently certified number".into(),
            ));
        };
        if p.targets.len() != 1 || p.order.is_some() || !r.is_finite() || r < 0. {
            return Err(unsupported(
                "plus offset requires one parameter and a finite certificate".into(),
            ));
        }
        prediction = Prediction::Series {
            vars: p.targets.clone(),
            terms: vec![(vec![0], value), (vec![1], 1.)],
        };
        Some(r)
    } else {
        None
    };
    let available = prediction.top();
    if let Some(order) = p.order {
        prediction.truncate(order);
    }
    let table = load(cx, p)?;
    let mut given = inputs(cx, p)?;
    let bound = bind(&prediction, &table, p, &p.targets, &given)?;
    let n = p.targets.len();
    if table.rows.len() <= n {
        return Err(unsupported(format!(
            "{} row(s) do not determine {n} parameter(s) and leave a test of the fit",
            table.rows.len()
        )));
    }
    let minima = bound.minima(&prediction, n);
    let (mut best, mut chi2) = minima
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .cloned()
        .ok_or((
            InconclusiveCause::Arithmetic,
            format!("`{}` is not finite at any starting value", p.target),
        ))?;
    let listed = |theta: &[f64]| {
        p.targets
            .iter()
            .zip(theta)
            .map(|(name, value)| format!("{name} = {value:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let matrix = bound.information(&prediction, &best);
    let spread = covariance(&matrix);
    let errors = standard_errors(&matrix).ok_or_else(|| {
        undetermined(format!(
            "the data do not determine the parameters: χ² is flat in a direction at {}",
            listed(&best)
        ))
    })?;
    let mut sampled_errors = vec![];
    let mut backend = None;
    if let Some((name, seed, samples)) = &p.backend {
        let result = external::fit(&bound, &prediction, p, &best, &errors)?;
        best = result.values;
        sampled_errors = result.sampled_errors;
        chi2 = bound.chi2(&prediction, &best);
        backend = Some(EpiSource::ExternalInference {
            backend: name.clone(),
            seed: *seed,
            samples: *samples,
        });
    }
    let allowed = chi2 + f64::from(p.sigmas).powi(2);
    let profile = |j: usize, value: f64| {
        let mut start = best.clone();
        start[j] = value;
        bound
            .minimize(&prediction, &start, Some(j))
            .map(|(_, chi2)| chi2 <= allowed)
            .ok_or_else(|| {
                (
                    InconclusiveCause::Arithmetic,
                    format!(
                        "the minimization of χ² did not converge with `{}` held at {value:e}",
                        p.targets[j]
                    ),
                )
            })
    };
    let mut ends = Vec::new();
    for j in 0..n {
        let mut pair = [best[j]; 2];
        for (side, end) in [-1.0, 1.0].into_iter().zip(&mut pair) {
            let step = side * errors[j] * f64::from(p.sigmas) / 2.0;
            let mut inside = best[j];
            let mut outside = None;
            for m in 0..60 {
                let value = best[j] + step * 2f64.powi(m);
                if profile(j, value)? {
                    inside = value;
                } else {
                    outside = Some(value);
                    break;
                }
            }
            let mut outside = outside.ok_or_else(|| {
                undetermined(format!(
                    "the data do not bound `{}` {} at {}σ",
                    p.targets[j],
                    if side < 0.0 {
                        "from below"
                    } else {
                        "from above"
                    },
                    p.sigmas
                ))
            })?;
            for _ in 0..60 {
                let middle = (inside + outside) / 2.0;
                if profile(j, middle)? {
                    inside = middle;
                } else {
                    outside = middle;
                }
            }
            *end = inside;
        }
        ends.push(pair);
    }
    if let Some((other, value)) = minima.iter().find(|(theta, value)| {
        *value <= allowed
            && theta
                .iter()
                .zip(&ends)
                .any(|(v, [lower, upper])| v < lower || v > upper)
    }) {
        return Err(undetermined(format!(
            "the data allow separate values of the parameters at {}σ: {} (χ² = {chi2:.3}) and {} (χ² = {value:.3})",
            p.sigmas,
            listed(&best),
            listed(other)
        )));
    }
    let top = prediction.top();
    let shifts: Option<Vec<f64>> = (top > 0 && radius.is_none())
        .then(|| {
            let mut lower = prediction.clone();
            lower.truncate(top - 1);
            let (theta, _) = bound.minimize(&lower, &best, None)?;
            standard_errors(&bound.normal(&lower, &theta).0)?;
            Some(
                theta
                    .iter()
                    .zip(&best)
                    .map(|(a, b)| (a - b).abs())
                    .collect(),
            )
        })
        .flatten();
    let mut found = bound.residuals(&prediction, &best)?;
    if let Some(r) = radius {
        found.chi2_total = found.chi2_data;
        found.largest_diagnostic = r;
    }
    let freedom = table.rows.len() - n;
    let level = tail(p.sigmas);
    let p_data = upper_gamma(freedom as f64 / 2.0, found.chi2_data / 2.0);
    let p_total = upper_gamma(freedom as f64 / 2.0, found.chi2_total / 2.0);
    let parameters = (0..n)
        .map(|j| InferredParameter {
            name: format!("{} @ {}", p.targets[j], p.label),
            parameter: p.targets[j].clone(),
            value: best[j],
            lower: ends[j][0] - radius.unwrap_or_default(),
            upper: ends[j][1] + radius.unwrap_or_default(),
            standard_error: errors[j],
            certified_radius: radius,
            truncation_shift: shifts.as_ref().map(|shifts| shifts[j]),
        })
        .collect();
    for (input, &change) in given.iter_mut().zip(&found.contributions) {
        input.contribution = change;
    }
    let derivatives = bound
        .sensitivities(&prediction, &best, &matrix)
        .ok_or_else(|| undetermined("singular sensitivity matrix".into()))?;
    let propagated = given
        .iter()
        .zip(&derivatives)
        .filter_map(|(i, column)| Some((i.certified_radius?, column)))
        .fold(vec![0.; n], |mut total, (r, column)| {
            for (slot, slope) in total.iter_mut().zip(column) {
                *slot += r * slope.abs();
            }
            total
        });
    let mut parameters: Vec<InferredParameter> = parameters;
    let bounded = given.iter().any(|i| i.certified_radius.is_some());
    for (q, &r) in parameters.iter_mut().zip(&propagated) {
        let total = r + radius.unwrap_or_default();
        if !total.is_finite() {
            return Err(undetermined(
                "nonfinite propagated systematic radius".into(),
            ));
        }
        q.lower -= r;
        q.upper += r;
        if bounded {
            q.certified_radius = Some(total);
        }
    }
    let parameter_radius = parameters
        .iter()
        .filter_map(|q| q.certified_radius)
        .reduce(f64::max);
    let sensitivities: BTreeMap<_, _> = given
        .iter()
        .zip(derivatives)
        .map(|(i, v)| (i.estimate.clone(), v))
        .collect();
    let mut cross_covariance = BTreeMap::new();
    let sources: std::collections::BTreeSet<_> = cx
        .inferences
        .iter()
        .flat_map(|fit| {
            fit.parameters
                .iter()
                .map(|q| &q.name)
                .chain(fit.cross_covariance.keys())
        })
        .chain(sensitivities.keys())
        .collect();
    for q in sources {
        let column: Vec<f64> = (0..n)
            .map(|j| {
                sensitivities
                    .iter()
                    .map(|(a, s)| {
                        let covariance = if a == q {
                            given
                                .iter()
                                .find(|i| &i.estimate == a)
                                .map_or(0., |i| i.standard_error.powi(2))
                        } else {
                            joint(cx, a, q)
                        };
                        s[j] * covariance
                    })
                    .sum()
            })
            .collect();
        if column.iter().any(|&v| v != 0.) {
            cross_covariance.insert(q.clone(), column);
        }
    }
    let mut err = data_err(&theory_err, &table, &p.file, &given);
    if let Some(source) = &backend {
        err.epi = err.epi.join(&EpiKind::from_source(
            source.clone(),
            EpiMethod::JointEnsemble,
        ));
    }
    Ok((
        Inference {
            measured_rows: bound.measured_rows(p, &prediction, &best, radius)?,
            unit: p
                .columns
                .iter()
                .find(|c| c.name == p.column)
                .and_then(|c| c.unit.clone()),
            backend,
            sampled_errors,
            certified_radius: parameter_radius,
            bound_backed: radius.is_some(),
            inputs: given,
            sensitivities,
            cross_covariance,
            source: p.target.clone(),
            dataset: p.dataset.clone(),
            column: p.column.clone(),
            file: p.file.clone(),
            correlations: table.correlation_source(),
            sha256: table.sha256,
            rows: table.rows.len(),
            sigmas: p.sigmas,
            parameters,
            covariance: spread.unwrap_or_default(),
            order: top,
            available,
            chi2_data: found.chi2_data,
            chi2_total: found.chi2_total,
            degrees_of_freedom: freedom,
            p_data,
            p_total,
            level,
            largest_uncertainty: found.largest_uncertainty,
            largest_diagnostic: found.largest_diagnostic,
            verdict: judge(p_data, p_total, level).to_string(),
        },
        err,
    ))
}

impl Inference {
    /// One line for a person: the estimates and how well the prediction fits.
    pub fn summary(&self) -> String {
        let parameters: Vec<String> = self
            .parameters
            .iter()
            .map(|q| {
                format!(
                    "{} = {:.6} in [{:.6}, {:.6}] at {}σ{}",
                    q.parameter,
                    q.value,
                    q.lower,
                    q.upper,
                    self.sigmas,
                    match q.truncation_shift {
                        Some(shift) => format!(
                            ", moved by {shift:.1e} when the terms of order {} are dropped",
                            self.order
                        ),
                        None => String::new(),
                    }
                )
            })
            .collect();
        format!(
            "{} from {} against {} of {} ({} row(s) of {}, sha256 {}): χ² = {:.3} over {} degree(s) of freedom (p = {:.3e}), {:.3} with the theory diagnostic added (p = {:.3e}); the fit is {} at {}σ",
            format_args!(
                "{}{}{}",
                parameters.join("; "),
                self.backend
                    .as_ref()
                    .map(|s| format!(" via {s:?}"))
                    .unwrap_or_default(),
                self.certified_radius
                    .map(|r| format!(" shared certified radius {r}"))
                    .unwrap_or_default()
            ),
            self.source,
            self.column,
            self.dataset,
            self.rows,
            self.file,
            &self.sha256[..12],
            self.chi2_data,
            self.degrees_of_freedom,
            self.p_data,
            self.chi2_total,
            self.p_total,
            self.verdict,
            self.sigmas
        )
    }

    pub(super) fn verdict(&self) -> Verdict {
        match self.verdict.as_str() {
            "consistent" => Verdict::Pass,
            "excluded" => Verdict::Fail(OracleDiag {
                kind: weyl_oracle::FailureKind::DataExcluded,
                oracle: LeastSquaresPass::NAME.to_string(),
                observable: self.source.clone(),
                message: format!(
                    "no value of the parameters reconciles the prediction with the data at {}σ: at the best fit χ² = {:.3} over {} degree(s) of freedom with the theory diagnostic added to the uncertainty of the data (p = {:.3e})",
                    self.sigmas, self.chi2_total, self.degrees_of_freedom, self.p_total
                ),
                residual_slope: None,
                expected_slope: None,
                first_bad_order: None,
                precision: weyl_tir::Precision::F64,
                hints: vec![format!(
                    "the theory diagnostic is the size of the terms of total order {}, the last retained; it is not a bound on the error of the prediction",
                    self.order
                )],
                counterexample: None,
            }),
            _ => Verdict::Inconclusive {
                cause: InconclusiveCause::Comparison,
                reason: format!(
                    "at the best fit the residuals exceed the uncertainty of the data (χ² = {:.3} over {} degree(s) of freedom, p = {:.3e}) and are within the size of the terms of total order {} (at most {:.1e}); the truncation of the series decides",
                    self.chi2_data,
                    self.degrees_of_freedom,
                    self.p_data,
                    self.order,
                    self.largest_diagnostic
                ),
            },
        }
    }
}
