use super::*;

/// One of the two predictions a data set weighs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WeighedPrediction {
    /// The prediction as written: `Δ` or `Δ through order 4`.
    pub name: String,
    /// The series, dispersion or extrapolated number behind the prediction.
    pub target: String,
    pub extrapolated: bool,
    /// The total order of the last terms used, and of the last terms the prediction
    /// holds; zero for an extrapolated number.
    pub order: u32,
    pub available: u32,
    pub chi2_data: f64,
    pub chi2_total: f64,
    /// `Σ ln(1 + δ²/σ²)` over the rows, with `δ` the theory diagnostic.
    pub widening: f64,
    /// What the uncertainty of the estimated parameters, common to all rows, adds to
    /// minus twice the logarithm of the likelihood with the uncertainty of the data alone.
    pub spread: f64,
    pub p_data: f64,
    pub p_total: f64,
    pub largest_diagnostic: f64,
    /// Number of free parameters fitted by generalized least squares before weighing.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub free_params: usize,
    /// The verdict of the data on this prediction alone.
    pub verdict: String,
}

fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

/// Two predictions without free parameters weighed by one data set. The support for the
/// first over the second is minus twice the logarithm of the ratio of their Gaussian
/// likelihoods: the difference of χ² with the uncertainty of the data alone, and the
/// difference of `χ² + Σ ln(1 + δ²/σ²)` with the theory diagnostic of each prediction
/// added in quadrature. The data prefer a prediction when both are at least the square of
/// the stated number of standard deviations in its favour; that is a likelihood ratio of
/// `exp(N²/2)`, not a tail probability.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelComparison {
    pub first: WeighedPrediction,
    pub second: WeighedPrediction,
    pub dataset: String,
    pub column: String,
    pub file: String,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlations: Option<CorrelationSource>,
    pub rows: usize,
    /// The largest stated uncertainty over the rows.
    pub largest_uncertainty: f64,
    /// The parameters taken from estimates, each with the larger of its contributions to
    /// the two predictions.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<EstimatedInput>,
    pub sigmas: u32,
    pub support_data: f64,
    pub support_total: f64,
    pub threshold: f64,
    /// The name of the prediction the data prefer, when they prefer one.
    pub preferred: Option<String>,
}

impl ModelComparison {
    pub fn summary(&self) -> String {
        let side = |w: &WeighedPrediction| {
            format!(
                "{}: χ² = {:.3} (p = {:.3e}), {:.3} with its theory diagnostic (p = {:.3e}), {} on its own",
                w.name, w.chi2_data, w.p_data, w.chi2_total, w.p_total, w.verdict
            )
        };
        let aic = self.first.free_params > 0 || self.second.free_params > 0;
        let metric = if aic {
            format!(
                "ΔAIC (second minus first, with 2k parameter penalty) is {:.3} with the uncertainty of the data and {:.3} with the theory diagnostics added; {} (threshold ΔAIC ≥ {:.0})",
                self.support_data,
                self.support_total,
                match &self.preferred {
                    Some(name) => format!("AIC prefers {name}"),
                    None => "AIC prefers neither".to_string(),
                },
                self.threshold
            )
        } else {
            format!(
                "support for the first, −2 ln of the likelihood ratio, is {:.3} with the uncertainty of the data and {:.3} with the theory diagnostics added; {} at {}σ (a difference of {:.0})",
                self.support_data,
                self.support_total,
                match &self.preferred {
                    Some(name) => format!("the data prefer {name}"),
                    None => "the data prefer neither".to_string(),
                },
                self.sigmas,
                self.threshold
            )
        };
        format!(
            "{} against {} with {} of {} ({} row(s) of {}, sha256 {}): {}; {}; {metric}",
            self.first.name,
            self.second.name,
            self.column,
            self.dataset,
            self.rows,
            self.file,
            &self.sha256[..12],
            side(&self.first),
            side(&self.second),
        )
    }

    pub(super) fn verdict(&self) -> Verdict {
        if self.preferred.is_some() {
            return Verdict::Pass;
        }
        let reason = if self.support_data.abs() >= self.threshold {
            let (ahead, behind) = if self.support_data > 0.0 {
                (&self.first, &self.second)
            } else {
                (&self.second, &self.first)
            };
            format!(
                "with the uncertainty of the data alone {} is ahead of {} by {:.3}, and by {:.3} once the theory diagnostics (at most {:.1e} and {:.1e}) are added, short of the {:.0} that {}σ asks for; the size of the neglected terms decides",
                ahead.name,
                behind.name,
                self.support_data.abs(),
                self.support_total * self.support_data.signum(),
                self.first.largest_diagnostic,
                self.second.largest_diagnostic,
                self.threshold,
                self.sigmas
            )
        } else {
            format!(
                "the data do not separate {} from {}: their χ² differ by {:.3}, short of the {:.0} that {}σ asks for; the uncertainty of the data decides",
                self.first.name,
                self.second.name,
                self.support_data.abs(),
                self.threshold,
                self.sigmas
            )
        };
        Verdict::Inconclusive {
            cause: InconclusiveCause::Comparison,
            reason,
        }
    }
}

pub(super) fn weigh(cx: &PassCx, p: &Params) -> Result<(ModelComparison, Err), Undecided> {
    let rival = p
        .rival
        .as_deref()
        .ok_or_else(|| missing("the comparison names no second prediction".to_string()))?;
    let table = load(cx, p)?;
    let mut given = inputs(cx, p)?;
    let half = table.rows.len() as f64 / 2.0;
    let level = tail(p.sigmas);
    let mut sides = Vec::new();
    let mut epi: Option<EpiKind> = None;
    let mut trunc: Option<weyl_types::Trunc> = None;
    let mut largest_uncertainty = 0.0_f64;
    for (name, order) in [(p.target.as_str(), p.order), (rival, p.rival_order)] {
        check_column_dim(cx, name, p)?;
        let (mut prediction, theory) = prediction(cx, name).map_err(missing)?;
        let available = prediction.top();
        if let Some(order) = order {
            prediction.truncate(order);
        }
        let free: Vec<String> = prediction
            .vars()
            .iter()
            .filter(|v| {
                !table.names.iter().any(|c| c == *v)
                    && !p.at.iter().any(|(k, _)| k == *v)
                    && !given.iter().any(|g| g.parameter == **v)
            })
            .cloned()
            .collect();
        if free.len() > 5 {
            return Err(unsupported(format!(
                "`{name}` has {} free parameters (at most 5 supported in model comparison)",
                free.len()
            )));
        }
        if !free.is_empty() && table.rows.len() <= free.len() {
            return Err(unsupported(format!(
                "{} row(s) do not determine {} free parameter(s) of `{name}`",
                table.rows.len(),
                free.len()
            )));
        }
        let bound = bind(&prediction, &table, p, &free, &given)?;
        let (found_data, found_total) = if free.is_empty() {
            let r = bound.residuals(&prediction, &[])?;
            (r, None)
        } else {
            let minima = bound.minima(&prediction, free.len());
            let starts: Vec<Vec<f64>> = minima.iter().map(|(x, _)| x.clone()).collect();
            if starts.is_empty() {
                return Err((
                    InconclusiveCause::Arithmetic,
                    format!("`{name}` is not finite at any starting value"),
                ));
            }
            let (best_data, _) = bound
                .minimize_objective(&starts, |x| {
                    bound
                        .residuals(&prediction, x)
                        .ok()
                        .map(|r| r.chi2_data + r.spread)
                })
                .ok_or((
                    InconclusiveCause::Arithmetic,
                    format!("`{name}` has no finite data likelihood optimum"),
                ))?;
            if !bound.identifiable(&prediction, &best_data) {
                return Err((
                    InconclusiveCause::Comparison,
                    format!(
                        "free parameter(s) {} of `{name}` are not identifiable from `{}` of `{}`",
                        free.join(", "),
                        p.column,
                        p.dataset
                    ),
                ));
            }
            let r_data = bound.residuals(&prediction, &best_data)?;
            let (best_total, _) = bound
                .minimize_objective(&starts, |x| {
                    bound
                        .residuals(&prediction, x)
                        .ok()
                        .map(|r| r.chi2_total + r.widening)
                })
                .ok_or((
                    InconclusiveCause::Arithmetic,
                    format!("`{name}` has no finite widened likelihood optimum"),
                ))?;
            let r_total = bound.residuals(&prediction, &best_total)?;
            (r_data, Some(r_total))
        };
        let (chi2_total, widening, largest_diagnostic, side_uncertainty) = match &found_total {
            Some(rt) => (
                rt.chi2_total,
                rt.widening,
                found_data.largest_diagnostic.max(rt.largest_diagnostic),
                found_data.largest_uncertainty.max(rt.largest_uncertainty),
            ),
            None => (
                found_data.chi2_total,
                found_data.widening,
                found_data.largest_diagnostic,
                found_data.largest_uncertainty,
            ),
        };
        for (input, contribution) in given.iter_mut().zip(&found_data.contributions) {
            input.contribution = input.contribution.max(*contribution);
        }
        let dof_half = (table.rows.len() - free.len()) as f64 / 2.0;
        let p_data = upper_gamma(dof_half, found_data.chi2_data / 2.0);
        let p_total = upper_gamma(dof_half, chi2_total / 2.0);
        sides.push(WeighedPrediction {
            spread: found_data.spread,
            name: match order {
                Some(order) => format!("{name} through order {order}"),
                None => name.to_string(),
            },
            target: name.to_string(),
            extrapolated: matches!(prediction, Prediction::Number { .. }),
            order: prediction.top(),
            available,
            chi2_data: found_data.chi2_data,
            chi2_total,
            widening,
            p_data,
            p_total,
            largest_diagnostic,
            free_params: free.len(),
            verdict: judge(p_data, p_total, level).to_string(),
        });
        epi = Some(match epi {
            Some(seen) => seen.join(&theory.epi),
            None => theory.epi.clone(),
        });
        trunc = Some(match trunc {
            Some(seen) => theory.trunc.join(&seen),
            None => theory.trunc,
        });
        largest_uncertainty = largest_uncertainty.max(side_uncertainty);
    }
    let [first, second] = <[WeighedPrediction; 2]>::try_from(sides)
        .unwrap_or_else(|_| unreachable!("two predictions are weighed"));
    let _ = half;
    let penalty = |w: &WeighedPrediction| 2.0 * w.free_params as f64;
    let support_data = (second.chi2_data + second.spread + penalty(&second))
        - (first.chi2_data + first.spread + penalty(&first));
    let support_total = (second.chi2_total + second.widening + penalty(&second))
        - (first.chi2_total + first.widening + penalty(&first));
    let threshold = f64::from(p.sigmas).powi(2);
    let preferred = if support_data >= threshold && support_total >= threshold {
        Some(first.name.clone())
    } else if support_data <= -threshold && support_total <= -threshold {
        Some(second.name.clone())
    } else {
        None
    };
    let theory = Err {
        trunc: trunc.unwrap_or_else(|| Err::exact().trunc),
        epi: epi.unwrap_or_else(|| Err::exact().epi),
    };
    let err = data_err(&theory, &table, &p.file, &given);
    Ok((
        ModelComparison {
            inputs: given,
            first,
            second,
            dataset: p.dataset.clone(),
            column: p.column.clone(),
            file: p.file.clone(),
            correlations: table.correlation_source(),
            sha256: table.sha256,
            rows: table.rows.len(),
            largest_uncertainty,
            sigmas: p.sigmas,
            support_data,
            support_total,
            threshold,
            preferred,
        },
        err,
    ))
}
