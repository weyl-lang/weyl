//! Comparison of a prediction with measured values: `compare Δ with gap of D`.
//!
//! The prediction is a truncated series, a dispersion or a weight at the momenta of a
//! column `k` (of the columns `kx` and `ky` where particles move along both translations
//! of the lattice), or an extrapolated number. Each row of the data set gives the parameters
//! the prediction depends on and a measured value with its standard uncertainty. The
//! verdict has three values. The data exclude the prediction when the residuals are too
//! large even with the theory diagnostic added to the uncertainty of the data; the two are
//! consistent when the residuals are compatible with the uncertainty of the data alone;
//! between the two the comparison is undecided, and the report names what to improve.
//!
//! The theory diagnostic is the size of the last retained order of a series, or the
//! spread of the approximants behind an extrapolated number. It is not a bound on the
//! error of the prediction, and a verdict of exclusion is relative to it.
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_hir::{NodeState, PassNode};
use weyl_oracle::{InconclusiveCause, OracleDiag, Verdict};
use weyl_tir::TirKernel;
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, ErrLattice};

use crate::pass::{Pass, PassCx, PassOutcome, SeriesKind};
use weyl_mcp::{OracleTelemetry, TelemetryRecord};

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct Column {
    #[serde(default)]
    pub unit: Option<String>,
    pub name: String,
    #[serde(default)]
    pub uncertainty: Option<String>,
    /// The file of the correlation matrix of the column over the rows.
    #[serde(default)]
    pub correlations: Option<String>,
}

/// The file of the correlations between the rows of a measured column, and the SHA-256
/// of its bytes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CorrelationSource {
    pub file: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompareParams {
    #[serde(default)]
    pub backend: Option<(String, u64, u64)>,
    #[serde(default)]
    pub offset: bool,
    #[serde(default)]
    pub units: Vec<String>,
    #[serde(default)]
    pub spreads: BTreeMap<String, String>,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    /// The total order the prediction is truncated at; the whole series when absent.
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub dataset: String,
    /// The file of the data set, relative to the directory of the source.
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub columns: Vec<Column>,
    /// The measured column.
    #[serde(default)]
    pub column: String,
    /// Parameters fixed for every row, as written.
    #[serde(default)]
    pub at: Vec<(String, String)>,
    #[serde(default = "default_sigmas")]
    pub sigmas: u32,
    /// The parameters of the prediction to estimate; none for a comparison.
    #[serde(default)]
    pub targets: Vec<String>,
    /// What the estimates are named after: `gap of D`.
    #[serde(default)]
    pub label: String,
    /// The second prediction the data weigh the target against, and the total order it is
    /// truncated at.
    #[serde(default)]
    pub rival: Option<String>,
    /// Parameters taken from estimates: the parameter and the name its estimate is bound
    /// to.
    #[serde(default)]
    pub estimated: Vec<(String, String)>,
    #[serde(default)]
    pub extra: Vec<(String, Option<u32>)>,
    #[serde(default)]
    pub rival_order: Option<u32>,
}

fn default_sigmas() -> u32 {
    2
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InputData {
    pub dataset: String,
    pub column: String,
    pub file: String,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlations: Option<CorrelationSource>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EstimatedInput {
    pub parameter: String,
    /// The name the estimate is bound to: `J @ E of K`.
    pub estimate: String,
    pub value: f64,
    pub standard_error: f64,
    /// How far the estimate moves when the last retained order of its own prediction is
    /// dropped; it enters the theory diagnostic of the statement that uses the estimate.
    pub truncation_shift: Option<f64>,
    /// A shared bounded displacement, independent of statistical error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub certified_radius: Option<f64>,
    #[serde(flatten)]
    pub data: Option<InputData>,
    /// Transitive upstream data sources from earlier fits that produced this estimate.
    #[serde(skip)]
    pub upstream: Vec<InputData>,
    /// The covariance of the estimate with the other estimates across fits that the
    /// statement takes, by the names they are bound to.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub covariances: BTreeMap<String, f64>,
    /// The largest change of the prediction over the rows when the parameter moves by its
    /// standard error.
    pub contribution: f64,
}

/// The estimates a statement takes parameters from.
fn inputs(cx: &PassCx, p: &CompareParams) -> Result<Vec<EstimatedInput>, Undecided> {
    let mut given = p
        .estimated
        .iter()
        .map(|(parameter, estimate)| {
            let found = cx.inferences.iter().find_map(|inference| {
                inference
                    .parameters
                    .iter()
                    .position(|q| q.name == *estimate)
                    .map(|at| (inference, at))
            });
            let Some((inference, at)) = found else {
                return Err((
                    InconclusiveCause::Comparison,
                    format!("`{estimate}` has no value: its estimate was left undecided"),
                ));
            };
            if inference.verdict == "excluded" {
                return Err((
                    InconclusiveCause::Comparison,
                    format!(
                        "`{estimate}` comes from a fit its own data exclude at {}σ",
                        inference.sigmas
                    ),
                ));
            }
            let q = &inference.parameters[at];
            let upstream: Vec<InputData> = inference
                .inputs
                .iter()
                .flat_map(|i| i.data.iter().chain(&i.upstream))
                .cloned()
                .collect();
            Ok(EstimatedInput {
                covariances: BTreeMap::new(),
                parameter: parameter.clone(),
                estimate: estimate.clone(),
                value: q.value,
                standard_error: q.standard_error,
                truncation_shift: q.truncation_shift,
                certified_radius: q.certified_radius,
                data: Some(InputData {
                    dataset: inference.dataset.clone(),
                    column: inference.column.clone(),
                    file: inference.file.clone(),
                    sha256: inference.sha256.clone(),
                    correlations: inference.correlations.clone(),
                }),
                upstream,
                contribution: 0.0,
            })
        })
        .collect::<Result<Vec<_>, Undecided>>()?;
    // The HIR recognizes normalized paths. Also catch filesystem aliases
    // here, without treating identical samples in distinct files as shared.
    if let Some(root) = cx.data_root.as_deref()
        && !given.is_empty()
    {
        let mut files = BTreeMap::new();
        for file in std::iter::once(&p.file).chain(
            given
                .iter()
                .flat_map(|i| i.data.iter().chain(&i.upstream))
                .map(|d| &d.file),
        ) {
            let normalized = normalize_data_path(file).map_err(missing)?;
            if cx.data_files.contains_key(&normalized) {
                continue;
            }
            let path = resolve(root, &normalized).map_err(missing)?;
            if let Some(other) = files.insert(path, normalized.clone())
                && other != normalized
            {
                return Err(unsupported(format!(
                    "data files `{other}` and `{normalized}` are aliases and not independent"
                )));
            }
        }
    }
    for (name, written) in &p.at {
        let Some(spread) = p.spreads.get(name) else {
            continue;
        };
        let sigma = number(spread)
            .or_else(|| {
                p.at.iter()
                    .find(|(n, _)| n == spread)
                    .and_then(|(_, v)| number(v))
            })
            .filter(|v| *v > 0.)
            .ok_or_else(|| {
                unsupported(format!(
                    "expected a positive numeric standard uncertainty for {name}, got {spread}"
                ))
            })?;
        let value =
            number(written).ok_or_else(|| unsupported(format!("invalid value {written}")))?;
        given.push(EstimatedInput {
            parameter: name.clone(),
            estimate: format!("given {name}"),
            value,
            standard_error: sigma,
            truncation_shift: None,
            certified_radius: None,
            data: None,
            upstream: Vec::new(),
            covariances: BTreeMap::new(),
            contribution: 0.,
        });
    }
    for i in 0..given.len() {
        let (left, right) = given.split_at_mut(i);
        let a = &mut right[0];
        for b in left {
            let covariance = infer::joint(cx, &a.estimate, &b.estimate);
            if covariance != 0. {
                a.covariances.insert(b.estimate.clone(), covariance);
                b.covariances.insert(a.estimate.clone(), covariance);
            }
        }
    }
    Ok(given)
}

/// The sums that turn `Σ r²/v` into `rᵀC⁻¹r` for `C = diag(v) + GGᵀ`, where the columns
/// of `G` are the changes of the prediction when each estimated parameter moves by its
/// standard error: those changes are common to all rows.
struct WoodburyAccumulator {
    matrix: Vec<Vec<f64>>,
    vector: Vec<f64>,
}

impl WoodburyAccumulator {
    fn new(n: usize) -> Self {
        Self {
            matrix: vec![vec![0.0; n]; n],
            vector: vec![0.0; n],
        }
    }

    fn add(&mut self, changes: &[f64], residual: f64, variance: f64) {
        for (i, a) in changes.iter().enumerate() {
            self.vector[i] += a * residual / variance;
            for (j, b) in changes.iter().enumerate() {
                self.matrix[i][j] += a * b / variance;
            }
        }
    }

    /// What to take from `Σ r²/v`, and `ln det(1 + GᵀG/v)`, which the common changes add
    /// to minus twice the logarithm of the likelihood.
    fn close(mut self) -> Option<(f64, f64)> {
        let n = self.vector.len();
        let (mut less, mut spread) = (0.0, 0.0);
        for (i, row) in self.matrix.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.matrix[i][j];
                for k in 0..j {
                    sum -= self.matrix[i][k] * self.matrix[j][k];
                }
                if i == j {
                    if sum.is_nan() || sum <= 0.0 {
                        return None;
                    }
                    self.matrix[i][i] = sum.sqrt();
                } else {
                    self.matrix[i][j] = sum / self.matrix[j][j];
                }
            }
            let mut y = self.vector[i];
            for k in 0..i {
                y -= self.matrix[i][k] * self.vector[k];
            }
            self.vector[i] = y / self.matrix[i][i];
            less += self.vector[i] * self.vector[i];
            spread += 2.0 * self.matrix[i][i].ln();
        }
        (less.is_finite() && spread.is_finite()).then_some((less, spread))
    }
}

/// One declared model omission/idealization implicated when experimental or reference data
/// exclude a prediction beyond data and theory-truncation uncertainties.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SuspectedAssumption {
    pub name: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    pub priority: String,
    pub rationale: String,
}

/// Observable and one-sigma uncertainties in the measured column unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasuredRow {
    pub value: f64,
    pub input_sigma: f64,
    pub data_sigma: f64,
    pub diagnostic: f64,
    pub bound: Option<f64>,
}
/// The outcome of a comparison with data, with what identifies the data.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DataComparison {
    pub measured_rows: Vec<MeasuredRow>,
    pub columns: Vec<(String, Option<String>, Option<String>)>,
    pub spread: f64,
    pub widening: f64,
    pub target: String,
    pub dataset: String,
    pub column: String,
    pub file: String,
    /// SHA-256 of the bytes of the file the comparison read.
    pub sha256: String,
    /// The correlations between the rows; with them `Σ r²/σ²` becomes `rᵀC⁻¹r` for the
    /// covariance `C` of the rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlations: Option<CorrelationSource>,
    pub rows: usize,
    pub sigmas: u32,
    /// `Σ r²/σ²` with the uncertainty of the data alone.
    pub chi2_data: f64,
    /// `Σ r²/(σ² + δ²)` with the theory diagnostic `δ` added in quadrature.
    pub chi2_total: f64,
    pub p_data: f64,
    pub p_total: f64,
    /// The probability below which the stated number of standard deviations rejects.
    pub level: f64,
    pub largest_uncertainty: f64,
    pub largest_diagnostic: f64,
    #[serde(default)]
    pub largest_residual: f64,
    /// The parameters taken from estimates. Their standard errors enter both values of χ²
    /// as an uncertainty common to all rows, and the truncation shifts of the estimates
    /// enter the theory diagnostic.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<EstimatedInput>,
    /// What the theory diagnostic is the size of.
    pub diagnostic: String,
    /// Whether the comparison's theory error is backed by a certified bound rather than a
    /// heuristic diagnostic.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bound_backed: bool,
    /// Whether the diagnostic comes from an extrapolation rather than a truncation.
    pub extrapolated: bool,
    /// The total order of the last terms the comparison used, and of the last terms the
    /// prediction holds.
    pub order: u32,
    pub available: u32,
    /// The row with the largest residual in units of its own uncertainty; correlations
    /// between rows do not enter it.
    pub worst_row: usize,
    pub worst_pull: f64,
    pub verdict: String,
    /// Declared model assumptions/omitted interactions ranked by relevance when `verdict == "excluded"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suspected_assumptions: Vec<SuspectedAssumption>,
}

mod bloch;
mod infer;
pub(crate) mod model_compare;
mod predict;
pub(crate) use predict::{column_scale as uncertainty_scale, target_dim, unit_dim};
mod spin_wave;
mod stats;

pub use infer::{Inference, InferredParameter};
use infer::{STARTS, infer};
use model_compare::weigh;
pub use model_compare::{ModelComparison, Ranking, RunComparison, WeighedPrediction, compare_runs};
pub(crate) use predict::normalize_data_path;
use predict::*;
use stats::*;
pub use stats::{parse_rows, tail, upper_gamma};

fn data_err(theory: &Err, table: &Table, file: &str, inputs: &[EstimatedInput]) -> Err {
    let sha256 = &table.sha256;
    let read = |epi: &EpiKind, file: &str, sha256: &str| {
        epi.join(&EpiKind::from_source(
            EpiSource::External(format!("data {file} sha256:{sha256}")),
            EpiMethod::JointEnsemble,
        ))
    };
    let epi = inputs
        .iter()
        .flat_map(|i| i.data.iter().chain(&i.upstream))
        .flat_map(|input| {
            std::iter::once((&input.file, &input.sha256))
                .chain(input.correlations.as_ref().map(|c| (&c.file, &c.sha256)))
        })
        .chain(
            table
                .correlations
                .as_ref()
                .map(|c| (&c.source.file, &c.source.sha256)),
        )
        .fold(theory.epi.clone(), |epi, (file, sha256)| {
            read(&epi, file, sha256)
        });
    Err {
        trunc: theory.trunc.clone(),
        epi: epi
            .join(&EpiKind::from_source(
                EpiSource::FloatingPoint {
                    input: "f64".into(),
                    accumulation: "f64".into(),
                },
                EpiMethod::JointEnsemble,
            ))
            .join(&EpiKind::from_source(
                EpiSource::External(format!("data {file} sha256:{sha256}")),
                EpiMethod::JointEnsemble,
            )),
    }
}

/// The verdict of a test at `level` from the tail probabilities with the uncertainty of
/// the data alone and with the theory diagnostic added.
fn judge(p_data: f64, p_total: f64, level: f64) -> &'static str {
    if p_total < level {
        "excluded"
    } else if p_data >= level {
        "consistent"
    } else {
        "undecided"
    }
}

fn compare(cx: &PassCx, p: &CompareParams) -> Result<(DataComparison, Err), Undecided> {
    check_column_dim(cx, &p.target, p)?;
    let (mut prediction, theory_err) = prediction(cx, &p.target).map_err(missing)?;
    let available = prediction.top();
    if let Some(order) = p.order {
        prediction.truncate(order);
    }
    let table = load(cx, p)?;
    let mut inputs = inputs(cx, p)?;
    let bound = bind(&prediction, &table, p, &[], &inputs)?;
    let found = bound.residuals(&prediction, &[])?;
    for (input, contribution) in inputs.iter_mut().zip(&found.contributions) {
        input.contribution = *contribution;
    }
    let half = table.rows.len() as f64 / 2.0;
    let level = tail(p.sigmas);
    let p_data = upper_gamma(half, found.chi2_data / 2.0);
    let p_total = upper_gamma(half, found.chi2_total / 2.0);
    let extrapolated = matches!(
        prediction,
        Prediction::Number {
            extrapolated: true,
            ..
        }
    );
    let certified_note = cx
        .estimates
        .iter()
        .find(|e| e.name == p.target)
        .and_then(|e| e.certified_bound.as_ref().map(|b| b.source.clone()));
    let bound_backed = certified_note.is_some();
    let diagnostic = if let Some(source) = certified_note {
        format!("certified bound ({source})")
    } else if extrapolated {
        "spread of the approximants".to_string()
    } else if matches!(prediction, Prediction::Number { .. }) {
        "scalar observable".to_string()
    } else if matches!(prediction, Prediction::SpinWave(_)) {
        format!(
            "absolute change in spin-wave energy after dropping order {} couplings",
            prediction.top()
        )
    } else {
        format!(
            "size of the terms of total order {}, the last retained",
            prediction.top()
        )
    };
    let err = data_err(&theory_err, &table, &p.file, &inputs);
    let verdict = judge(p_data, p_total, level).to_string();
    let suspected_assumptions = if verdict == "excluded" {
        rank_suspected_assumptions(cx, &p.target, &inputs, found.largest_residual)
    } else {
        Vec::new()
    };
    Ok((
        DataComparison {
            measured_rows: bound.measured_rows(p, &prediction, &[], None)?,
            columns: p
                .columns
                .iter()
                .map(|c| (c.name.clone(), c.unit.clone(), c.uncertainty.clone()))
                .collect(),
            spread: found.spread,
            widening: found.widening,
            inputs,
            target: p.target.clone(),
            dataset: p.dataset.clone(),
            column: p.column.clone(),
            file: p.file.clone(),
            correlations: table.correlation_source(),
            sha256: table.sha256,
            rows: table.rows.len(),
            sigmas: p.sigmas,
            chi2_data: found.chi2_data,
            chi2_total: found.chi2_total,
            p_data,
            p_total,
            level,
            largest_uncertainty: found.largest_uncertainty,
            largest_diagnostic: found.largest_diagnostic,
            largest_residual: found.largest_residual,
            diagnostic,
            bound_backed,
            extrapolated,
            order: prediction.top(),
            available,
            worst_row: found.worst_row,
            worst_pull: found.worst_pull,
            verdict,
            suspected_assumptions,
        },
        err,
    ))
}

pub(crate) fn rank_suspected_assumptions(
    cx: &PassCx,
    target: &str,
    inputs: &[EstimatedInput],
    largest_residual: f64,
) -> Vec<SuspectedAssumption> {
    let mut omissions = Vec::new();
    for name in std::iter::once(target).chain(inputs.iter().map(|i| i.estimate.as_str())) {
        for source in cx.hir().idealizations_of(name) {
            let weyl_types::EpiSource::ModelOmission(omission) = source else {
                continue;
            };
            if !omissions.contains(&omission) {
                omissions.push(omission);
            }
        }
    }
    let mut out = Vec::new();
    for omission in omissions {
        let (name, detail) = (omission.name, omission.detail);
        let parsed_scale = omission.scale.map(|s| s.to_f64());
        let (priority, rationale) = match parsed_scale {
            Some(s) if s.abs() >= 0.1 * largest_residual => (
                "primary".to_string(),
                format!(
                    "nominal scale {s:.2e} of omitted `{name}` ({detail}) is comparable to the observed residual ({largest_residual:.2e})"
                ),
            ),
            Some(s) => (
                "secondary".to_string(),
                format!(
                    "nominal scale {s:.2e} of omitted `{name}` ({detail}) is smaller than the observed residual ({largest_residual:.2e})"
                ),
            ),
            None => (
                "unquantified".to_string(),
                format!(
                    "omitted `{name}` ({detail}) has no declared scale and may contribute to the residual ({largest_residual:.2e})"
                ),
            ),
        };
        out.push(SuspectedAssumption {
            name: name.to_string(),
            detail,
            scale: parsed_scale,
            priority,
            rationale,
        });
    }
    let rank_key = |a: &SuspectedAssumption| -> (u8, std::cmp::Reverse<u64>) {
        let bucket = match a.priority.as_str() {
            "primary" => 0,
            "unquantified" => 1,
            _ => 2,
        };
        let mag = a.scale.unwrap_or(0.0).abs().to_bits();
        (bucket, std::cmp::Reverse(mag))
    };
    out.sort_by(|a, b| {
        rank_key(a)
            .cmp(&rank_key(b))
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

impl DataComparison {
    /// The source of error that decides an undecided comparison: what to improve first.
    pub fn dominant(&self) -> &'static str {
        if self.largest_diagnostic >= self.largest_uncertainty.max(self.largest_input()) {
            if self.extrapolated {
                "the extrapolation"
            } else {
                "the truncation of the series"
            }
        } else if self.largest_input() > self.largest_uncertainty {
            "the uncertainty of the estimated parameters"
        } else {
            "the uncertainty of the data"
        }
    }

    /// The largest change of the prediction when an estimated parameter moves by its
    /// standard error.
    pub fn largest_input(&self) -> f64 {
        self.inputs
            .iter()
            .map(|input| input.contribution)
            .fold(0.0, f64::max)
    }

    /// One line for a person: what was compared and how it came out.
    pub fn summary(&self) -> String {
        format!(
            "{} against {} of {} ({} row(s) of {}, sha256 {}){}: χ² = {:.3} with the uncertainty of the data (p = {:.3e}), {:.3} with the theory diagnostic added (p = {:.3e}); {} at {}σ",
            self.target,
            self.column,
            self.dataset,
            self.rows,
            self.file,
            &self.sha256[..12],
            self.inputs
                .iter()
                .map(|input| format!(
                    ", {} = {:.6} ± {:.1e} from {}",
                    input.parameter, input.value, input.standard_error, input.estimate
                ))
                .collect::<String>(),
            self.chi2_data,
            self.p_data,
            self.chi2_total,
            self.p_total,
            self.verdict,
            self.sigmas
        )
    }

    fn verdict(&self) -> Verdict {
        match self.verdict.as_str() {
            "consistent" => Verdict::Pass,
            "excluded" => Verdict::Fail(OracleDiag {
                kind: weyl_oracle::FailureKind::DataExcluded,
                oracle: DataComparePass::NAME.to_string(),
                observable: self.target.clone(),
                message: format!(
                    "the data exclude the prediction at {}σ: χ² = {:.3} over {} row(s) with the theory diagnostic added to the uncertainty of the data (p = {:.3e})",
                    self.sigmas, self.chi2_total, self.rows, self.p_total
                ),
                residual_slope: None,
                expected_slope: None,
                first_bad_order: None,
                precision: weyl_tir::Precision::F64,
                hints: {
                    let mut h = vec![
                        format!(
                            "the theory diagnostic is the {}; it is not a bound on the error of the prediction",
                            self.diagnostic
                        ),
                        format!(
                            "largest residual: row {}, {:+.2} standard deviations of the data",
                            self.worst_row, self.worst_pull
                        ),
                    ];
                    if self.suspected_assumptions.is_empty() {
                        h.push(
                            "no omitted physical interactions were declared; audit neglected model assumptions (e.g. interchain coupling, phonons, spin-orbit coupling)".to_string(),
                        );
                    } else {
                        let summary: Vec<String> = self
                            .suspected_assumptions
                            .iter()
                            .map(|a| format!("`{}` [{}]: {}", a.name, a.priority, a.rationale))
                            .collect();
                        h.push(format!(
                            "suspected model assumptions: {}",
                            summary.join("; ")
                        ));
                    }
                    h
                },
                counterexample: None,
            }),
            _ => Verdict::Inconclusive {
                cause: InconclusiveCause::Comparison,
                reason: format!(
                    "the residuals exceed the uncertainty of the data (χ² = {:.3} over {} row(s), p = {:.3e}) and are within the theory diagnostic ({}, at most {:.1e}); {} decides",
                    self.chi2_data,
                    self.rows,
                    self.p_data,
                    self.diagnostic,
                    self.largest_diagnostic,
                    self.dominant()
                ),
            },
        }
    }
}

/// What a pass over data adds to the telemetry record of its node.
fn record(
    name: &str,
    node: &mut PassNode,
    cx: &mut PassCx,
    target: &str,
    verdict: Verdict,
    hints: Vec<String>,
    document: Option<serde_json::Value>,
) -> PassOutcome {
    let status = match &verdict {
        Verdict::Pass => "pass",
        Verdict::Fail(_) => "data_excluded",
        Verdict::Inconclusive { .. } => "inconclusive",
    };
    cx.artifacts
        .push_verdict((name.to_string(), verdict.clone()));
    let verifier = match name {
        DataComparePass::NAME => weyl_oracle::VerifierKind::DataCompare,
        ModelComparePass::NAME => weyl_oracle::VerifierKind::ModelCompare,
        LeastSquaresPass::NAME => weyl_oracle::VerifierKind::LeastSquares,
        _ => weyl_oracle::VerifierKind::DataCompare,
    };
    let mut vrec = verdict.to_record(target, verifier, name);
    vrec.notes = hints.clone();
    cx.artifacts.push_verification(vrec);
    node.state = NodeState::Done;
    let mut rec = TelemetryRecord::done(&cx.run_id, name, &node.out_err, 0);
    rec.status = status.to_string();
    rec.oracle = Some(OracleTelemetry {
        kind: "data".to_string(),
        verdict: status.to_string(),
        observable: target.to_string(),
        residual_slope: None,
        expected_slope: None,
        first_bad_order: None,
        sectors: None,
        precision: Some("f64".to_string()),
        size_l: None,
        comparisons: document,
        unreduced_control: None,
        ed_work: None,
        counterexample: None,
    });
    rec.hints = match verdict {
        Verdict::Fail(diag) => hints
            .into_iter()
            .chain([diag.message])
            .chain(diag.hints)
            .collect(),
        Verdict::Inconclusive { reason, .. } if !hints.contains(&reason) => {
            hints.into_iter().chain([reason]).collect()
        }
        _ => hints,
    };
    PassOutcome::Done {
        telemetry: Box::new(rec),
    }
}

fn undecided((cause, reason): Undecided) -> (Verdict, Vec<String>, Option<serde_json::Value>) {
    (
        Verdict::Inconclusive {
            cause,
            reason: reason.clone(),
        },
        vec![reason],
        None,
    )
}

#[derive(Default)]
pub struct DataComparePass;

impl Pass for DataComparePass {
    const NAME: &'static str = "compare.data";
    type Params = CompareParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &CompareParams) -> PassOutcome {
        let (verdict, hints, document) = match compare(cx, p) {
            Ok((comparison, err)) => {
                node.out_err = err;
                let found = (
                    comparison.verdict(),
                    vec![comparison.summary()],
                    serde_json::to_value(&comparison).ok(),
                );
                cx.artifacts.push_data_comparison(comparison);
                found
            }
            std::result::Result::Err(why) => undecided(why),
        };
        record(Self::NAME, node, cx, &p.target, verdict, hints, document)
    }
}

/// `compare Δ against Δ' with gap of D`: which of two predictions without free parameters
/// a data set supports, by the ratio of their likelihoods.
#[derive(Default)]
pub struct ModelComparePass;

impl Pass for ModelComparePass {
    const NAME: &'static str = "compare.models";
    type Params = CompareParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &CompareParams) -> PassOutcome {
        let (verdict, hints, document) = match weigh(cx, p) {
            Ok((comparison, err)) => {
                node.out_err = err;
                let mut hints = vec![comparison.summary()];
                let chosen = comparison
                    .candidates
                    .iter()
                    .find(|w| Some(&w.name) == comparison.preferred.as_ref());
                if let Some(chosen) = chosen.filter(|w| w.verdict == "excluded") {
                    hints.push(format!(
                        "{} is preferred and is itself excluded by the data at {}σ (p = {:.3e} with its theory diagnostic added)",
                        chosen.name, comparison.sigmas, chosen.p_total
                    ));
                }
                let found = (
                    comparison.verdict(),
                    hints,
                    serde_json::to_value(&comparison).ok(),
                );
                cx.artifacts.push_model_comparison(comparison);
                found
            }
            std::result::Result::Err(why) => undecided(why),
        };
        record(Self::NAME, node, cx, &p.target, verdict, hints, document)
    }
}

/// `estimate (J, h) from Δ with gap of D by least squares`: the parameters at which a
/// prediction fits a measured column best, their intervals from the profile of χ², and
/// whether the prediction at those parameters is consistent with the data.
#[derive(Default)]
pub struct LeastSquaresPass;

impl Pass for LeastSquaresPass {
    const NAME: &'static str = "infer.least_squares";
    type Params = CompareParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &CompareParams) -> PassOutcome {
        let (verdict, hints, document) = match infer(cx, p) {
            Ok((inference, err)) => {
                node.out_err = Err {
                    trunc: node.out_err.trunc.clone(),
                    epi: node.out_err.epi.join(&err.epi),
                };

                let found = (
                    inference.verdict(),
                    vec![inference.summary()],
                    serde_json::to_value(&inference).ok(),
                );
                cx.artifacts.push_inference(inference);
                found
            }
            std::result::Result::Err(why) => undecided(why),
        };
        record(Self::NAME, node, cx, &p.target, verdict, hints, document)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tail_of_a_normal_variable_and_of_chi_squared() {
        assert!((tail(1) - 0.317_310_507_862_914_1).abs() < 1e-12);
        assert!((tail(2) - 0.045_500_263_896_358_42).abs() < 1e-12);
        assert!((tail(5) - 5.733_031_437_583_869e-7).abs() < 1e-15);
        for x in [0.1, 1.0, 3.0, 20.0] {
            assert!((upper_gamma(1.0, x) - (-x).exp()).abs() < 1e-13);
            assert!((upper_gamma(2.0, x) - (1.0 + x) * (-x).exp()).abs() < 1e-13);
        }
        assert!((upper_gamma(5.0, 9.153_519_026_922_34) - 0.05).abs() < 1e-9);
        assert_eq!(upper_gamma(1.5, f64::INFINITY), 0.0);
    }

    #[test]
    fn a_harmonic_pairs_each_component_of_the_momentum_with_its_translation() {
        let amplitude = |delta, imaginary| Harmonic {
            basis: None,
            delta,
            imaginary,
            terms: vec![(vec![0], 1.0)],
        };
        let k = [0.3, 1.1];
        assert!((amplitude([2, -1], false).factor(k) - 2.0 * (0.6f64 - 1.1).cos()).abs() < 1e-15);
        assert!((amplitude([1, 3], true).factor(k) - 2.0 * (0.3f64 + 3.3).sin()).abs() < 1e-15);
        assert_eq!(amplitude([0, 0], false).factor(k), 1.0);
        let surface = Prediction::Fourier {
            vars: vec!["J".into()],
            harmonics: vec![amplitude([0, 0], false), amplitude([0, 1], false)],
            planar: true,
            dim: 1,
            band: 0,
        };
        let (value, _) = surface.eval(&[0.5], k, 0);
        assert!((value - (1.0 + 2.0 * 1.1f64.cos())).abs() < 1e-15);
    }

    #[test]
    fn a_common_uncertainty_gives_the_chi_squared_of_the_full_covariance() {
        let rows = vec![vec![0.0, 1.3, 0.5], vec![1.0, 2.4, 0.5]];
        let line = Prediction::Series {
            vars: vec!["a".into(), "x".into()],
            terms: vec![(vec![1, 0], 1.0), (vec![1, 1], 1.0)],
        };
        let bound = Bound {
            rows: &rows,
            sources: vec![Source::Fixed(1.0), Source::Column(0)],
            free: Vec::new(),
            momentum: Momentum::None,
            measured: 1,
            uncertainty: 2,
            given: vec![(0, 0.2, 0.0)],
            mixing: vec![vec![0.2]],
            correlations: None,
        };
        let found = bound.residuals(&line, &[]).unwrap();
        let (r, g) = ([0.3, 0.4], [0.2, 0.4]);
        let c = [
            [0.25 + g[0] * g[0], g[0] * g[1]],
            [g[0] * g[1], 0.25 + g[1] * g[1]],
        ];
        let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
        let chi2 =
            (r[0] * r[0] * c[1][1] - 2.0 * r[0] * r[1] * c[0][1] + r[1] * r[1] * c[0][0]) / det;
        assert!(
            (found.chi2_data - chi2).abs() < 1e-12,
            "{}",
            found.chi2_data
        );
        assert!((found.spread - (det / 0.0625).ln()).abs() < 1e-12);
        assert!((found.contributions[0] - 0.4).abs() < 1e-15);
    }

    fn correlated_rows(matrix: Vec<Vec<f64>>) -> Correlated {
        Correlated {
            source: CorrelationSource {
                file: String::new(),
                sha256: String::new(),
            },
            factor: cholesky(&matrix).unwrap(),
            matrix,
        }
    }

    #[test]
    fn estimates_of_one_fit_enter_with_their_covariance() {
        let rows = vec![vec![0.0, 1.3, 0.5], vec![1.0, 2.4, 0.5]];
        let line = Prediction::Series {
            vars: vec!["a".into(), "b".into(), "x".into()],
            terms: vec![(vec![1, 0, 0], 1.0), (vec![0, 1, 1], 1.0)],
        };
        let spread = vec![vec![0.04, -0.03], vec![-0.03, 0.09]];
        let bound = Bound {
            rows: &rows,
            sources: vec![Source::Fixed(1.0), Source::Fixed(1.0), Source::Column(0)],
            free: Vec::new(),
            momentum: Momentum::None,
            measured: 1,
            uncertainty: 2,
            given: vec![(0, 0.2, 0.0), (1, 0.3, 0.0)],
            mixing: cholesky(&spread).unwrap(),
            correlations: None,
        };
        let found = bound.residuals(&line, &[]).unwrap();
        let r = [0.3, 0.4];
        let c = [
            [0.25 + 0.04, 0.04 - 0.03],
            [0.04 - 0.03, 0.25 + 0.04 - 0.06 + 0.09],
        ];
        let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
        let chi2 =
            (r[0] * r[0] * c[1][1] - 2.0 * r[0] * r[1] * c[0][1] + r[1] * r[1] * c[0][0]) / det;
        assert!(
            (found.chi2_data - chi2).abs() < 1e-12,
            "{}",
            found.chi2_data
        );
        assert!((found.spread - (det / 0.0625).ln()).abs() < 1e-12);
        assert_eq!(found.contributions, [0.2, 0.3]);
        let inverse = covariance(&[vec![4.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let expected = [[2.0 / 7.0, -1.0 / 7.0], [-1.0 / 7.0, 4.0 / 7.0]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((inverse[i][j] - expected[i][j]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn correlated_rows_give_the_chi_squared_of_their_covariance() {
        let rows = vec![vec![0.0, 1.3, 0.5], vec![1.0, 2.4, 0.5]];
        let line = Prediction::Series {
            vars: vec!["a".into(), "x".into()],
            terms: vec![(vec![1, 0], 1.0), (vec![1, 1], 1.0)],
        };
        let correlations = correlated_rows(vec![vec![1.0, 0.6], vec![0.6, 1.0]]);
        let bound = |given: Vec<(usize, f64, f64)>| Bound {
            rows: &rows,
            sources: vec![Source::Fixed(1.0), Source::Column(0)],
            free: Vec::new(),
            momentum: Momentum::None,
            measured: 1,
            uncertainty: 2,
            mixing: given.iter().map(|(_, error, _)| vec![*error]).collect(),
            given,
            correlations: Some(&correlations),
        };
        let (r, g) = ([0.3, 0.4], [0.2, 0.4]);
        let chi2 = |c: [[f64; 2]; 2]| {
            let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
            let value =
                (r[0] * r[0] * c[1][1] - 2.0 * r[0] * r[1] * c[0][1] + r[1] * r[1] * c[0][0]) / det;
            (value, det)
        };
        let alone = [[0.25, 0.15], [0.15, 0.25]];
        let found = bound(Vec::new()).residuals(&line, &[]).unwrap();
        assert!((found.chi2_data - chi2(alone).0).abs() < 1e-12);
        assert!(found.spread.abs() < 1e-12);
        let widened = [[0.25, 0.15], [0.15, 1.25]];
        assert!((found.chi2_total - chi2(widened).0).abs() < 1e-12);
        assert!((found.widening - (chi2(widened).1 / chi2(alone).1).ln()).abs() < 1e-12);
        assert!((bound(Vec::new()).chi2(&line, &[]) - chi2(alone).0).abs() < 1e-12);
        let shared = [
            [0.25 + g[0] * g[0], 0.15 + g[0] * g[1]],
            [0.15 + g[0] * g[1], 0.25 + g[1] * g[1]],
        ];
        let found = bound(vec![(0, 0.2, 0.0)]).residuals(&line, &[]).unwrap();
        assert!((found.chi2_data - chi2(shared).0).abs() < 1e-12);
        assert!((found.spread - (chi2(shared).1 / chi2(alone).1).ln()).abs() < 1e-12);
    }

    #[test]
    fn a_constant_fitted_to_correlated_rows_is_their_generalized_mean() {
        let rows = vec![vec![1.0, 1.0], vec![2.5, 2.0]];
        let constant = Prediction::Series {
            vars: vec!["a".into()],
            terms: vec![(vec![1], 1.0)],
        };
        let correlations = correlated_rows(vec![vec![1.0, 0.5], vec![0.5, 1.0]]);
        let bound = Bound {
            rows: &rows,
            sources: vec![Source::Free(0)],
            free: vec![0],
            momentum: Momentum::None,
            given: Vec::new(),
            mixing: Vec::new(),
            measured: 0,
            uncertainty: 1,
            correlations: Some(&correlations),
        };
        let (theta, chi2) = bound.minimize(&constant, &[0.0], None).unwrap();
        assert!((theta[0] - 1.0).abs() < 1e-9, "{theta:?}");
        assert!((chi2 - 0.75).abs() < 1e-9, "{chi2}");
        let errors = standard_errors(&bound.normal(&constant, &theta).0).unwrap();
        assert!((errors[0] - 1.0).abs() < 1e-12, "{errors:?}");
    }

    #[test]
    fn a_straight_line_is_fitted_with_the_errors_of_linear_regression() {
        let rows: Vec<Vec<f64>> = [(0.0, 1.1), (1.0, 2.9), (2.0, 5.2), (3.0, 6.8)]
            .iter()
            .map(|(x, y)| vec![*x, *y, 0.5])
            .collect();
        let line = Prediction::Series {
            vars: vec!["a".into(), "b".into(), "x".into()],
            terms: vec![(vec![1, 0, 0], 1.0), (vec![0, 1, 1], 1.0)],
        };
        let bound = Bound {
            rows: &rows,
            sources: vec![Source::Free(0), Source::Free(1), Source::Column(0)],
            free: vec![0, 1],
            momentum: Momentum::None,
            given: Vec::new(),
            mixing: Vec::new(),
            measured: 1,
            uncertainty: 2,
            correlations: None,
        };
        let (theta, chi2) = bound.minimize(&line, &[3.0, -3.0], None).unwrap();
        assert!(
            (theta[0] - 1.09).abs() < 1e-9 && (theta[1] - 1.94).abs() < 1e-9,
            "{theta:?}"
        );
        assert!((chi2 - 0.328).abs() < 1e-9, "{chi2}");
        let errors = standard_errors(&bound.normal(&line, &theta).0).unwrap();
        assert!(
            (errors[0] - 0.5 * 0.7f64.sqrt()).abs() < 1e-12,
            "{errors:?}"
        );
        assert!(
            (errors[1] - 0.5 * 0.2f64.sqrt()).abs() < 1e-12,
            "{errors:?}"
        );
        let (held, raised) = bound
            .minimize(&line, &[1.09 + errors[0], 0.0], Some(0))
            .unwrap();
        assert_eq!(held[0], 1.09 + errors[0]);
        assert!((raised - chi2 - 1.0).abs() < 1e-9, "{raised}");
        let shared = Bound {
            sources: vec![Source::Fixed(1.09), Source::Free(0), Source::Column(0)],
            free: vec![1],
            given: vec![(0, 0.5, 0.)],
            mixing: vec![vec![0.5]],
            ..bound
        };
        let (fit, score) = shared.minimize(&line, &[0.], None).unwrap();
        assert!((fit[0] - 1.94).abs() < 1e-8);
        let residual = shared.residuals(&line, &[1.5]).unwrap();
        assert!((shared.chi2(&line, &[1.5]) - residual.chi2_data).abs() < 1e-9);
        assert!((score - chi2).abs() < 1e-9);
        assert!(standard_errors(&[vec![1.0, 1.0], vec![1.0, 1.0]]).is_none());
    }

    #[test]
    fn four_parameters_of_a_cubic_have_one_minimum_on_the_grid_of_starts() {
        let cubic = |x: f64| 0.5 - 1.5 * x + 0.25 * x * x + 2.0 * x * x * x;
        let rows: Vec<Vec<f64>> = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
            .iter()
            .map(|x| vec![*x, cubic(*x), 0.1])
            .collect();
        let vars = ["a", "b", "c", "d", "x"].map(String::from).to_vec();
        let prediction = Prediction::Series {
            vars,
            terms: (0..4u32)
                .map(|j| {
                    let mut exponents = vec![0; 5];
                    exponents[j as usize] = 1;
                    exponents[4] = j;
                    (exponents, 1.0)
                })
                .collect(),
        };
        let bound = Bound {
            rows: &rows,
            sources: (0..4)
                .map(Source::Free)
                .chain([Source::Column(0)])
                .collect(),
            free: vec![0, 1, 2, 3],
            momentum: Momentum::None,
            given: Vec::new(),
            mixing: Vec::new(),
            measured: 1,
            uncertainty: 2,
            correlations: None,
        };
        let minima = bound.minima(&prediction, 4);
        assert_eq!(minima.len(), 1, "{minima:?}");
        let (theta, chi2) = &minima[0];
        for (found, expected) in theta.iter().zip([0.5, -1.5, 0.25, 2.0]) {
            assert!((found - expected).abs() < 1e-8, "{theta:?}");
        }
        assert!(*chi2 < 1e-12, "{chi2}");
    }

    #[test]
    fn a_data_file_is_rows_of_numbers_under_an_optional_header() {
        let names = ["J".to_string(), "Δ".to_string(), "σ".to_string()];
        let rows = parse_rows("# gap\nJ, Δ, σ\n0.1, 1.8, 0.01\n\n0.2\t1.6 0.02\n", &names).unwrap();
        assert_eq!(rows, [[0.1, 1.8, 0.01], [0.2, 1.6, 0.02]]);
        assert!(parse_rows("J, σ, Δ\n0.1, 1.8, 0.01\n", &names).is_err());
        assert!(parse_rows("0.1, 1.8\n", &names).is_err());
        assert!(parse_rows("0.1, 1.8, nan\n", &names).is_err());
        let first = parse_rows("NaN, inf, NaN\n0.1, 1.8, 0.01\n", &names).unwrap_err();
        assert!(
            first.contains("line 1: not a row of finite numbers"),
            "{first}"
        );
        assert!(parse_rows("# nothing\n", &names).is_err());
    }

    #[test]
    fn suspected_assumptions_rank_negative_scales_by_magnitude() {
        let mut hir = weyl_hir::HirModule::default();
        let mut add_omission = |name: &str, scale: Option<(i64, i64)>| {
            hir.items.alloc(weyl_hir::Item::Given(weyl_hir::GivenDecl {
                names: vec![smol_str::SmolStr::new(name)],
                kind: weyl_types::Kind::Real,
                identity: weyl_hir::GivenIdentity::ModelOmission {
                    description: Some(smol_str::SmolStr::new(name)),
                    scale: scale.map(|(n, d)| weyl_num::Rational::new_i64(n, d).unwrap()),
                    targets: Vec::new(),
                },
            }));
        };
        add_omission("neg_big", Some((-1, 2)));
        add_omission("pos_mid", Some((1, 4)));
        add_omission("neg_edge", Some((-1, 10)));
        add_omission("unquantified_term", None);
        add_omission("neg_small", Some((-1, 50)));
        add_omission("pos_tiny", Some((1, 100)));

        let (sir, _) = weyl_hir::lower_to_sir(&hir);
        let cx = PassCx::new(hir, sir, Default::default());
        let ranked = rank_suspected_assumptions(&cx, "Δ", &[], 1.0);
        let order: Vec<(&str, &str)> = ranked
            .iter()
            .map(|a| (a.name.as_str(), a.priority.as_str()))
            .collect();
        assert_eq!(
            order,
            vec![
                ("neg_big", "primary"),
                ("pos_mid", "primary"),
                ("neg_edge", "primary"),
                ("unquantified_term", "unquantified"),
                ("neg_small", "secondary"),
                ("pos_tiny", "secondary"),
            ]
        );
    }
}
