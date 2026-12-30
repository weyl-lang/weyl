//! The error budget of a run: for every result, the sources of error the derivation
//! registered in its error tag, with the numbers the run measured for them.
//!
//! A number enters as a bound only where a pass justified it independently of the
//! quantity it bounds ([`Estimate::certified_bound`]). The spread of an approximant family
//! and the discrepancy from a reference on a finite cluster are diagnostics.
use serde::Serialize;
use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_hir::{EffectiveHamiltonian, FermiSwModel};
use weyl_oracle::sw::SpectralError;
use weyl_tir::TirKernel;
use weyl_types::{BudgetEntry, BudgetSource, BudgetStanding, EpiSource, Err, ModelOmission, Trunc};

use crate::data_compare::{CorrelationSource, DataComparison, Inference, ModelComparison};
use crate::pass::{CertifiedBound, Estimate, NamedSeries, SeriesKind};

/// The contributions to the error of the results named in `targets`, which share them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorBudget {
    pub targets: Vec<String>,
    pub entries: Vec<BudgetEntry>,
    /// A bound on the total error, where a pass certified one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub certified: Option<CertifiedBound>,
}

impl ErrorBudget {
    /// The entry that decides what to improve: the largest measured contribution, or the
    /// first whose size is unknown when nothing was measured.
    pub fn dominant(&self) -> Option<&BudgetEntry> {
        let size = |e: &BudgetEntry| match e.standing {
            BudgetStanding::Bound(v) | BudgetStanding::Diagnostic(v) => Some(v),
            BudgetStanding::Formal => None,
        };
        self.entries
            .iter()
            .filter(|e| size(e).is_some_and(|v| v > 0.0))
            .max_by(|a, b| size(a).unwrap_or(0.0).total_cmp(&size(b).unwrap_or(0.0)))
            .or_else(|| self.entries.iter().find(|e| size(e).is_none()))
    }
}

/// What a scheduler does about a verdict the data left undecided.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Action {
    /// The prediction holds more orders than the statement used: use them.
    UseRetainedOrders {
        from: u32,
        to: u32,
    },
    /// Every retained order was used: derive the expansion one total order further.
    RaiseOrder {
        expansion: String,
        from: u32,
        to: u32,
    },
    /// The spread of the approximants decides: extrapolate by another method or from a
    /// longer series.
    ChangeExtrapolation {
        method: String,
    },
    /// No derivation decides: the column needs a smaller uncertainty or more rows.
    SharpenData {
        dataset: String,
        column: String,
    },
    RefineParameter {
        parameter: String,
    },
    /// Data exclude the prediction beyond data and truncation error: inspect a declared
    /// omitted interaction / model idealization.
    InspectModelAssumption {
        assumption: String,
        detail: String,
        rationale: String,
    },
    /// Data exclude the prediction and no model omissions were declared.
    AuditUndeclaredModelAssumptions,
}

/// The next step for one undecided verdict, chosen by the source of error that decides it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NextStep {
    /// The statement the verdict belongs to, as the report names it.
    pub subject: String,
    pub dominant: BudgetSource,
    #[serde(flatten)]
    pub action: Action,
}

impl std::fmt::Display for NextStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} decides; ", self.subject, self.dominant)?;
        match &self.action {
            Action::UseRetainedOrders { from, to } => write!(
                f,
                "the prediction holds total order {to} and the statement stops at {from}: use the retained orders"
            ),
            Action::RaiseOrder {
                expansion,
                from,
                to,
            } => write!(
                f,
                "derive `{expansion}` to total order {to} instead of {from}"
            ),
            Action::ChangeExtrapolation { method } => write!(
                f,
                "extrapolate by a method other than {method}, or from a longer series"
            ),
            Action::RefineParameter { parameter } => {
                write!(f, "reduce the standard uncertainty of {parameter}")
            }
            Action::SharpenData { dataset, column } => write!(
                f,
                "no derivation decides: `{column}` of `{dataset}` needs a smaller uncertainty or more rows"
            ),
            Action::InspectModelAssumption {
                assumption,
                detail,
                rationale,
            } => write!(
                f,
                "data exclude the idealized model: suspect omitted `{assumption}` ({detail}) — {rationale}"
            ),
            Action::AuditUndeclaredModelAssumptions => write!(
                f,
                "data exclude the idealized model beyond truncation and data uncertainties, and no omitted interactions were declared; audit neglected model assumptions"
            ),
        }
    }
}

/// The step against the theory diagnostic of a prediction named `target`.
fn against_theory(
    series: &[NamedSeries],
    estimates: &[Estimate],
    target: &str,
    extrapolated: bool,
    order: u32,
    available: u32,
) -> Option<(BudgetSource, Action)> {
    if extrapolated {
        let estimate = estimates.iter().find(|e| e.name == target)?;
        return Some((
            BudgetSource::Extrapolation,
            Action::ChangeExtrapolation {
                method: estimate.method.clone(),
            },
        ));
    }
    if order < available {
        return Some((
            BudgetSource::Truncation,
            Action::UseRetainedOrders {
                from: order,
                to: available,
            },
        ));
    }
    let component = format!("{target}.");
    let mut source = series
        .iter()
        .find(|s| s.name == target || s.name.starts_with(&component))
        .or_else(|| {
            let (base, _) = weyl_hir::query::band_selector(target)?;
            series.iter().find(|s| match &s.kind {
                SeriesKind::Hopping { dispersion, .. }
                | SeriesKind::MatrixHopping { dispersion, .. }
                | SeriesKind::InterbandHopping { dispersion, .. } => dispersion == base,
                SeriesKind::Weight { weight, .. } | SeriesKind::WeightPoint { weight, .. } => {
                    weight == base
                }
                _ => false,
            })
        })?;
    // A combination has no adjustable order. Follow the shortest known
    // input through nested definitions to its producing expansion.
    let mut remaining = series.len();
    while let SeriesKind::Combination { inputs, .. } = &source.kind {
        remaining = remaining.checked_sub(1)?;
        source = series
            .iter()
            .filter(|s| s.slice.is_none() && inputs.contains_key(&s.name))
            .filter_map(|s| match &s.kernel {
                TirKernel::SeriesTable { coeffs, err, .. } => {
                    let known = err
                        .trunc
                        .total_order()
                        .map_or(coeffs.len(), |n| coeffs.len().min(n as usize));
                    Some((known, s))
                }
                _ => None,
            })
            .min_by_key(|(known, _)| *known)?
            .1;
    }
    Some((
        BudgetSource::Truncation,
        Action::RaiseOrder {
            expansion: source.source.clone(),
            from: available,
            to: available + 1,
        },
    ))
}

/// One step for every verdict of a run that the data left undecided or excluded.
#[allow(clippy::too_many_arguments)]
pub fn next_steps(
    series: &[NamedSeries],
    estimates: &[Estimate],
    data_comparisons: &[DataComparison],
    inferences: &[Inference],
    model_comparisons: &[ModelComparison],
    idealizations: &Idealizations,
) -> Vec<NextStep> {
    let theory = |target: &str, extrapolated, order, available| {
        against_theory(series, estimates, target, extrapolated, order, available).or_else(|| {
            let (expansion, _) = idealizations.waves.get(target)?;
            Some((
                BudgetSource::Truncation,
                Action::RaiseOrder {
                    expansion: expansion.clone(),
                    from: available,
                    to: available + 1,
                },
            ))
        })
    };
    let sharpen = |dataset: &str, column: &str| {
        (
            BudgetSource::Input,
            Action::SharpenData {
                dataset: dataset.to_string(),
                column: column.to_string(),
            },
        )
    };
    let mut steps = Vec::new();
    let mut push = |subject: String, step: Option<(BudgetSource, Action)>| {
        if let Some((dominant, action)) = step {
            steps.push(NextStep {
                subject,
                dominant,
                action,
            });
        }
    };
    for c in data_comparisons.iter().filter(|c| c.verdict == "undecided") {
        let leading = c
            .inputs
            .iter()
            .max_by(|a, b| a.contribution.total_cmp(&b.contribution))
            .filter(|input| input.contribution > c.largest_uncertainty);
        let step = if c.largest_diagnostic >= c.largest_uncertainty.max(c.largest_input()) {
            theory(&c.target, c.extrapolated, c.order, c.available)
        } else if let Some(input) = leading {
            Some(match &input.data {
                Some(d) => sharpen(&d.dataset, &d.column),
                None => (
                    BudgetSource::Input,
                    Action::RefineParameter {
                        parameter: input.parameter.clone(),
                    },
                ),
            })
        } else {
            Some(sharpen(&c.dataset, &c.column))
        };
        push(
            format!("compare {} with {} of {}", c.target, c.column, c.dataset),
            step,
        );
    }
    for c in data_comparisons.iter().filter(|c| c.verdict == "excluded") {
        let step = if let Some(top) = c.suspected_assumptions.first() {
            Some((
                BudgetSource::ModelAssumption,
                Action::InspectModelAssumption {
                    assumption: top.name.clone(),
                    detail: top.detail.clone(),
                    rationale: top.rationale.clone(),
                },
            ))
        } else {
            Some((
                BudgetSource::ModelAssumption,
                Action::AuditUndeclaredModelAssumptions,
            ))
        };
        push(
            format!("compare {} with {} of {}", c.target, c.column, c.dataset),
            step,
        );
    }
    for i in inferences.iter().filter(|i| i.verdict == "undecided") {
        let names: Vec<&str> = i.parameters.iter().map(|q| q.name.as_str()).collect();
        push(
            format!("estimate {}", names.join(", ")),
            theory(&i.source, false, i.order, i.available),
        );
    }
    let exclusion_assumption_step = |targets: &[&str]| -> (BudgetSource, Action) {
        let mut applicable: Vec<&ModelOmission> = targets
            .iter()
            .flat_map(|t| idealizations.omissions(t))
            .collect();
        // The largest quantified nominal scale first, then the unquantified omissions.
        applicable.sort_by(|a, b| {
            b.scale
                .as_ref()
                .map(|v| v.abs())
                .cmp(&a.scale.as_ref().map(|v| v.abs()))
                .then_with(|| a.name.cmp(&b.name))
        });
        if let Some(top) = applicable.first() {
            let rationale = match &top.scale {
                Some(s) => format!(
                    "declared omitted assumption on `{}` (nominal scale {s})",
                    targets.join(", ")
                ),
                None => format!(
                    "declared unquantified model assumption on `{}`",
                    targets.join(", ")
                ),
            };
            (
                BudgetSource::ModelAssumption,
                Action::InspectModelAssumption {
                    assumption: top.name.to_string(),
                    detail: top.detail.clone(),
                    rationale,
                },
            )
        } else {
            (
                BudgetSource::ModelAssumption,
                Action::AuditUndeclaredModelAssumptions,
            )
        }
    };
    for i in inferences.iter().filter(|i| i.verdict == "excluded") {
        let names: Vec<&str> = i.parameters.iter().map(|q| q.name.as_str()).collect();
        let mut targets = vec![i.source.as_str()];
        targets.extend(i.inputs.iter().map(|input| input.estimate.as_str()));
        push(
            format!("estimate {}", names.join(", ")),
            Some(exclusion_assumption_step(&targets)),
        );
    }
    for m in model_comparisons.iter().filter(|m| m.preferred.is_none()) {
        let step = if m.candidates.iter().all(|s| s.verdict == "excluded") {
            let mut targets = m
                .candidates
                .iter()
                .map(|s| s.target.as_str())
                .collect::<Vec<_>>();
            targets.extend(m.inputs.iter().map(|input| input.estimate.as_str()));
            Some(exclusion_assumption_step(&targets))
        } else if m.ranking.delta_data[m.ranking.closest] >= m.threshold {
            let a = &m.candidates[m.ranking.leader];
            let b = &m.candidates[m.ranking.closest];
            let wider = if a.largest_diagnostic >= b.largest_diagnostic {
                a
            } else {
                b
            };
            theory(
                &wider.target,
                wider.extrapolated,
                wider.order,
                wider.available,
            )
        } else {
            Some(sharpen(&m.dataset, &m.column))
        };
        push(
            format!(
                "compare {} with {} of {}",
                m.candidates
                    .iter()
                    .map(|w| w.name.as_str())
                    .collect::<Vec<_>>()
                    .join(" against "),
                m.column,
                m.dataset
            ),
            step,
        );
    }
    steps
}

/// The clause of a budget entry that names the file of the correlations between rows.
fn correlated(source: Option<&CorrelationSource>) -> String {
    source.map_or(String::new(), |c| {
        format!(
            ", correlations in {} (sha256 {})",
            c.file,
            &c.sha256[..12.min(c.sha256.len())]
        )
    })
}

/// The budget entry of a parameter taken from an estimate.
fn estimated(input: &crate::data_compare::EstimatedInput) -> BudgetEntry {
    BudgetEntry {
        source: BudgetSource::Input,
        detail: if let Some(d) = &input.data {
            format!(
                "standard error of {} = {:.6}, estimated from {} in {} (sha256 {}){}",
                input.estimate,
                input.value,
                d.column,
                d.file,
                &d.sha256[..12.min(d.sha256.len())],
                correlated(d.correlations.as_ref())
            )
        } else {
            format!(
                "{} = {} ± {}",
                input.estimate, input.value, input.standard_error
            )
        },
        standing: BudgetStanding::Diagnostic(input.contribution),
    }
}

fn kernel_err(kernel: &TirKernel) -> Option<&Err> {
    match kernel {
        TirKernel::SeriesTable { err, .. }
        | TirKernel::MultiSeriesTable { err, .. }
        | TirKernel::OperatorSeries { err, .. } => Some(err),
        _ => None,
    }
}

fn push(budgets: &mut Vec<ErrorBudget>, target: String, entries: Vec<BudgetEntry>) {
    if entries.is_empty() {
        return;
    }
    match budgets
        .iter_mut()
        .find(|b| b.certified.is_none() && b.entries == entries)
    {
        Some(b) => b.targets.push(target),
        None => budgets.push(ErrorBudget {
            targets: vec![target],
            entries,
            certified: None,
        }),
    }
}

/// The idealizations of the model each result of a run is subject to.
#[derive(Debug, Clone, Default)]
pub struct Idealizations {
    waves: BTreeMap<String, (String, Vec<BudgetEntry>)>,
    of_model: Vec<EpiSource>,
    of_result: BTreeMap<SmolStr, Vec<EpiSource>>,
}

impl Idealizations {
    pub fn of(hir: &weyl_hir::HirModule) -> Self {
        let omissions = hir.omissions();
        Self {
            waves: BTreeMap::new(),
            of_model: omissions
                .filter(|(_, targets, _)| targets.is_empty())
                .map(|(_, _, omission)| EpiSource::ModelOmission(omission))
                .collect(),
            of_result: hir
                .types
                .named_types
                .keys()
                .map(|name| (name.clone(), hir.idealizations_of(name)))
                .collect(),
        }
    }

    pub(crate) fn with_spin_waves(mut self, cx: &crate::pass::PassCx) -> Self {
        for (name, wave) in &cx.spin_waves {
            let mut entries = wave.error().budget();
            if let Some(used) = cx.sw_clusters.get(wave.source.as_str()) {
                entries.push(cluster_entry(used, wave.coefficients.len() as u32 - 1));
            }
            self.waves
                .insert(name.clone(), (wave.source.clone(), entries));
        }
        self
    }

    // Keep the complete input digest in the spin-wave evidence while
    // preserving the representation of existing recorded comparisons.
    fn digest<'a>(&self, target: &str, sha: &'a str) -> &'a str {
        if self.waves.contains_key(target) {
            sha
        } else {
            &sha[..12.min(sha.len())]
        }
    }

    fn on(&self, result: &str) -> &[EpiSource] {
        self.of_result.get(result).unwrap_or(&self.of_model)
    }

    /// Add the entries of `result` that `entries` does not have yet.
    pub(crate) fn enter(&self, result: &str, entries: &mut Vec<BudgetEntry>) {
        if let Some((_, mapped)) = self.waves.get(result) {
            for entry in mapped {
                if !entries.contains(entry) {
                    entries.push(entry.clone())
                }
            }
        }
        for entry in self.on(result).iter().map(EpiSource::budget_entry) {
            if !entries.contains(&entry) {
                entries.push(entry);
            }
        }
    }

    fn omissions(&self, result: &str) -> impl Iterator<Item = &ModelOmission> {
        self.on(result).iter().filter_map(|source| match source {
            EpiSource::ModelOmission(omission) => Some(omission),
            _ => None,
        })
    }
}

/// The results of a run a budget is drawn up for.
#[derive(Debug, Clone, Copy)]
pub struct BudgetInputs<'a> {
    /// Runtime error contracts, including uncertainty inherited from earlier passes.
    pub graph: &'a weyl_hir::DeriveGraph,
    pub effective: &'a [weyl_hir::sir::SwEffective],
    pub series: &'a [NamedSeries],
    pub estimates: &'a [Estimate],
    pub spectral_errors: &'a [SpectralError],
    pub data_comparisons: &'a [DataComparison],
    pub inferences: &'a [Inference],
    pub model_comparisons: &'a [ModelComparison],
    pub clusters: &'a BTreeMap<SmolStr, Vec<(FermiSwModel, EffectiveHamiltonian)>>,
    /// Declared parameter uncertainties (`given J : small parameter ± δ`), propagated to
    /// standalone series and estimates even when no `compare` statement runs.
    pub declared_spreads: &'a BTreeMap<SmolStr, SmolStr>,
    /// The idealizations of the model, by the results they bear on.
    pub idealizations: &'a Idealizations,
}

fn kernel_vars(kernel: &TirKernel) -> Vec<&str> {
    match kernel {
        TirKernel::SeriesTable { var, .. } => vec![var.as_str()],
        TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
            vars.iter().map(String::as_str).collect()
        }
        _ => Vec::new(),
    }
}

/// The declared uncertainties of the parameters `vars`, one entry each.
fn input_entries<'a>(
    spreads: &BTreeMap<SmolStr, SmolStr>,
    vars: impl IntoIterator<Item = &'a str>,
) -> impl Iterator<Item = BudgetEntry> {
    vars.into_iter().filter_map(|var| {
        Some(BudgetEntry {
            source: BudgetSource::Input,
            detail: format!("declared uncertainty {var} ± {}", spreads.get(var)?),
            standing: BudgetStanding::Formal,
        })
    })
}

fn cluster_entry(used: &[(FermiSwModel, EffectiveHamiltonian)], order: u32) -> BudgetEntry {
    let largest = used
        .iter()
        .map(|(model, _)| model.geometry.sites)
        .max()
        .unwrap_or(0);
    BudgetEntry {
        source: BudgetSource::FiniteCluster,
        detail: format!(
            "linked clusters: {} expanded, one for each class under the translations and the point group, the largest of {largest} site(s); every cluster with a perturbation inside that at most {} perturbation term(s) connect is among them, so none is missing through the retained order",
            used.len(),
            order
        ),
        standing: BudgetStanding::Bound(0.0),
    }
}

/// The budget of every result of a run that is not exact.
pub fn error_budget(inputs: &BudgetInputs) -> Vec<ErrorBudget> {
    let BudgetInputs {
        graph,
        effective,
        series,
        estimates,
        spectral_errors,
        data_comparisons,
        inferences,
        model_comparisons,
        clusters,
        declared_spreads,
        idealizations,
    } = *inputs;
    let mut budgets = Vec::new();
    for eff in effective {
        let vars: Vec<&str> = eff.vars().iter().map(|v| v.as_str()).collect();
        let runtime = graph.nodes.iter().find_map(|(_, node)| {
            (node.label == *eff.name()
                && matches!(node.pass.as_str(), "sw.expand" | "pcut.operator"))
            .then_some(&node.out_err)
        });
        let mut entries = runtime.map_or_else(
            || Err::perturbative(Trunc::total_trunc(&vars, eff.order() + 1)).budget(),
            Err::budget,
        );
        entries.extend(input_entries(declared_spreads, vars));
        idealizations.enter(eff.name(), &mut entries);
        if let Some(used) = clusters.get(eff.name()) {
            entries.push(cluster_entry(used, *eff.order()));
        }
        let mut scoped_spectral = Vec::new();
        for e in spectral_errors.iter().filter(|e| e.target == *eff.name()) {
            let at_point = if e.h0_at.is_empty() {
                format!("{} = {}", e.parameter, e.value)
            } else {
                let h0_str = e
                    .h0_at
                    .iter()
                    .map(|(k, v)| format!("{k} = {v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{h0_str}, {} = {}", e.parameter, e.value)
            };
            let diag_entry = BudgetEntry {
                source: BudgetSource::FiniteCluster,
                detail: format!(
                    "spectrum of {} low-energy levels against diagonalization at {at_point}",
                    e.levels
                ),
                standing: BudgetStanding::Diagnostic(e.max_error),
            };
            let res_entry = BudgetEntry {
                source: BudgetSource::Backend,
                detail: format!("residual of the diagonalization at {at_point}"),
                standing: BudgetStanding::Diagnostic(e.solver_residual),
            };
            entries.push(diag_entry.clone());
            entries.push(res_entry.clone());
            if let Some(b) = &e.certified_bound {
                let source = format!(
                    "certified SW remainder bound through order {} at {at_point} (Δ = {}, ‖V‖₁ ≤ {}, C = {}; WeylLib.SchriefferWolff.low_spectrum)",
                    e.order, b.gap, b.perturbation_norm, b.resolvent
                );
                let bound_entry = BudgetEntry {
                    source: BudgetSource::Truncation,
                    detail: source.clone(),
                    standing: BudgetStanding::Bound(b.bound),
                };
                let mut scoped = vec![bound_entry, diag_entry, res_entry];
                idealizations.enter(eff.name(), &mut scoped);
                // A bound for this diagonalization cannot certify an earlier
                // truncation folded into its reference Hamiltonian.
                if let Some(err) = runtime {
                    for entry in err.epi.sources.iter().map(EpiSource::budget_entry) {
                        if !scoped.contains(&entry) {
                            scoped.push(entry);
                        }
                    }
                }
                let unbounded_model = !idealizations.on(eff.name()).is_empty()
                    || runtime.is_some_and(|err| !err.epi.is_exact());
                scoped_spectral.push(ErrorBudget {
                    targets: vec![format!(
                        "{} spectrum ({} levels) at {at_point}",
                        e.target, e.levels
                    )],
                    entries: scoped,
                    certified: (!unbounded_model).then_some(CertifiedBound {
                        bound: b.bound,
                        source,
                    }),
                });
            }
        }
        push(&mut budgets, eff.name().to_string(), entries);
        budgets.extend(scoped_spectral);
    }
    for s in series {
        let Some(err) = kernel_err(&s.kernel) else {
            continue;
        };
        let target = match &s.slice {
            Some(slice) => format!("{} @ {}", s.name, slice.point),
            None => s.name.clone(),
        };
        let mut entries = err.budget();
        idealizations.enter(&s.name, &mut entries);
        let origin = match &s.kind {
            SeriesKind::StaticStructureFactor { .. } => {
                if let Some(op) = effective.iter().find(|op| op.name().as_str() == s.source) {
                    entries.push(BudgetEntry {
                        source: BudgetSource::FiniteCluster,
                        detail: format!(
                            "{} sites in {}, no thermodynamic extrapolation",
                            op.modes().len() / 2,
                            s.source
                        ),
                        standing: BudgetStanding::Formal,
                    });
                }
                None
            }
            SeriesKind::Combination { inputs, .. } => {
                for name in inputs.keys() {
                    idealizations.enter(name, &mut entries);
                }
                None
            }
            SeriesKind::Hopping { dispersion, .. }
            | SeriesKind::InterbandHopping { dispersion, .. }
            | SeriesKind::MatrixHopping { dispersion, .. }
            | SeriesKind::DispersionPoint { dispersion, .. } => Some(dispersion.as_str()),
            SeriesKind::Weight { weight, .. } | SeriesKind::WeightPoint { weight, .. } => {
                Some(weight.as_str())
            }
            SeriesKind::VacuumDensity { density, .. } | SeriesKind::EndpointEnergy { density } => {
                density.as_deref()
            }
        };
        if let Some(name) = origin {
            idealizations.enter(name, &mut entries);
        }
        idealizations.enter(&s.source, &mut entries);
        let fixed = s.fixed.keys().map(|var| var.as_str());
        let vars = kernel_vars(&s.kernel).into_iter().chain(fixed);
        entries.extend(input_entries(declared_spreads, vars));
        push(&mut budgets, target, entries);
    }
    for e in estimates {
        let mut entries = Vec::new();
        if e.extrapolated() {
            entries.push(BudgetEntry {
                source: BudgetSource::Truncation,
                detail: format!("of the extrapolated series at {}^{}", e.input.0, e.input.1),
                standing: BudgetStanding::Formal,
            });
        }
        entries.extend(e.err.budget());
        for entry in &mut entries {
            if e.extrapolated() && entry.source == BudgetSource::Extrapolation {
                entry.detail = format!(
                    "{}, spread of {} approximant(s)",
                    entry.detail, e.family_size
                );
                entry.standing = BudgetStanding::Diagnostic(e.spread);
            }
        }
        let base = e.name.split_once(" @ ").map_or(e.name.as_str(), |(n, _)| n);
        idealizations.enter(base, &mut entries);
        entries.extend(input_entries(declared_spreads, [e.input.0.as_str()]));
        let unbounded_model = !idealizations.on(base).is_empty()
            || e.err.epi.sources.iter().any(EpiSource::idealizes_model);
        if let Some(b) = &e.certified_bound {
            if unbounded_model {
                entries.push(BudgetEntry {
                    source: BudgetSource::Extrapolation,
                    detail: format!("idealized-model bound: {}", b.source),
                    standing: BudgetStanding::Bound(b.bound),
                });
                push(&mut budgets, e.name.clone(), entries);
            } else {
                budgets.push(ErrorBudget {
                    targets: vec![e.name.clone()],
                    entries,
                    certified: Some(b.clone()),
                });
            }
        } else {
            push(&mut budgets, e.name.clone(), entries);
        }
    }
    for c in data_comparisons {
        let mut entries = vec![
            BudgetEntry {
                source: if c.extrapolated {
                    BudgetSource::Extrapolation
                } else {
                    BudgetSource::Truncation
                },
                detail: c.diagnostic.clone(),
                standing: BudgetStanding::Diagnostic(c.largest_diagnostic),
            },
            BudgetEntry {
                source: BudgetSource::Input,
                detail: format!(
                    "stated uncertainty of {} in {} (sha256 {}){}",
                    c.column,
                    c.file,
                    idealizations.digest(&c.target, &c.sha256),
                    correlated(c.correlations.as_ref())
                ),
                standing: BudgetStanding::Diagnostic(c.largest_uncertainty),
            },
        ];
        entries.extend(c.inputs.iter().map(estimated));
        idealizations.enter(&c.target, &mut entries);
        for input in &c.inputs {
            idealizations.enter(&input.estimate, &mut entries);
        }
        budgets.push(ErrorBudget {
            targets: vec![format!(
                "{} against {} of {}",
                c.target, c.column, c.dataset
            )],
            entries,
            certified: None,
        });
    }
    for i in inferences {
        for q in &i.parameters {
            let mut entries = vec![BudgetEntry {
                source: BudgetSource::Input,
                detail: format!(
                    "half the {}σ interval from the stated uncertainty of {} in {} (sha256 {}){}",
                    i.sigmas,
                    i.column,
                    i.file,
                    idealizations.digest(&i.source, &i.sha256),
                    correlated(i.correlations.as_ref())
                ),
                standing: BudgetStanding::Diagnostic((q.upper - q.lower) / 2.0),
            }];
            if let Some(source) = &i.backend {
                entries.push(source.budget_entry());
            }
            if let Some(r) = q.certified_radius {
                entries.push(BudgetEntry {
                    source: BudgetSource::Truncation,
                    detail: format!("shared certified radius of {}", i.source),
                    standing: BudgetStanding::Bound(r),
                });
            }
            if !i.bound_backed {
                entries.push(BudgetEntry {
                    source: BudgetSource::Truncation,
                    detail: format!(
                        "shift of the estimate when the terms of total order {} of {} are dropped",
                        i.order, i.source
                    ),
                    standing: match q.truncation_shift {
                        Some(shift) => BudgetStanding::Diagnostic(shift),
                        None => BudgetStanding::Formal,
                    },
                });
            }
            entries.extend(i.inputs.iter().map(estimated));
            idealizations.enter(&i.source, &mut entries);
            for input in &i.inputs {
                idealizations.enter(&input.estimate, &mut entries);
            }
            budgets.push(ErrorBudget {
                targets: vec![q.name.clone()],
                entries,
                certified: None,
            });
        }
    }
    for m in model_comparisons {
        for side in &m.candidates {
            let mut entries = vec![
                BudgetEntry {
                    source: if side.extrapolated {
                        BudgetSource::Extrapolation
                    } else {
                        BudgetSource::Truncation
                    },
                    detail: format!("theory diagnostic of {}", side.target),
                    standing: BudgetStanding::Diagnostic(side.largest_diagnostic),
                },
                BudgetEntry {
                    source: BudgetSource::Input,
                    detail: format!(
                        "stated uncertainty of {} in {} (sha256 {}){}",
                        m.column,
                        m.file,
                        idealizations.digest(&side.target, &m.sha256),
                        correlated(m.correlations.as_ref())
                    ),
                    standing: BudgetStanding::Diagnostic(m.largest_uncertainty),
                },
            ];
            entries.extend(m.inputs.iter().map(estimated));
            idealizations.enter(&side.target, &mut entries);
            for input in &m.inputs {
                idealizations.enter(&input.estimate, &mut entries);
            }
            budgets.push(ErrorBudget {
                targets: vec![format!(
                    "{} against {} of {}",
                    side.name, m.column, m.dataset
                )],
                entries,
                certified: None,
            });
        }
    }
    budgets
}

/// The budget as the lines `weylc run` prints.
pub fn format_budget(budgets: &[ErrorBudget]) -> String {
    let mut out = String::new();
    for b in budgets {
        out.push_str(&format!("error budget of {}:\n", b.targets.join(", ")));
        for e in &b.entries {
            out.push_str(&format!("  {e}\n"));
        }
        match &b.certified {
            Some(c) => out.push_str(&format!(
                "  total ≤ {:.1e} (bound: {})\n",
                c.bound, c.source
            )),
            None => out.push_str("  no bound on the total\n"),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_series_raises_the_shortest_input_expansion() {
        let src = include_str!("../../../examples/combined_series.weyl")
            .split_once("given D")
            .unwrap()
            .0;
        for (text, expected) in [
            (src.to_owned(), "First"),
            (src.replace("O(J⁶)", "O(J⁴)"), "Other"),
        ] {
            let report = crate::CompileSession::from_source("combined.weyl", text)
                .run_pipeline()
                .unwrap();
            let (_, action) = against_theory(&report.series, &[], "Sum", false, 3, 3).unwrap();
            assert!(
                matches!(action, Action::RaiseOrder { expansion, .. } if expansion == expected)
            );
        }
    }

    fn estimate(spread: f64, certified: Option<CertifiedBound>) -> Estimate {
        let mut err = Err::perturbative(Trunc::total_trunc(&["κ"], 3));
        err.epi.sources.push(weyl_types::EpiSource::PadeSpread {
            family: "dlog-Padé".to_string(),
        });
        Estimate {
            name: "x_c".to_string(),
            value: 1.0,
            spread,
            agreed_rational: None,
            family_size: 4,
            method: "dlog-Padé".to_string(),
            input: ("x".to_string(), 9),
            err,
            certified_bound: certified,
        }
    }

    #[test]
    fn a_spread_enters_as_a_diagnostic_and_leaves_the_total_unbounded() {
        let budgets = error_budget(&BudgetInputs {
            graph: &Default::default(),
            effective: &[],
            series: &[],
            estimates: &[estimate(1e-3, None)],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            idealizations: &Idealizations::default(),
        });
        assert_eq!(budgets.len(), 1);
        let b = &budgets[0];
        assert!(b.certified.is_none());
        assert_eq!(b.entries.len(), 3);
        assert_eq!(b.entries[0].standing, BudgetStanding::Formal);
        assert_eq!(b.entries[2].standing, BudgetStanding::Diagnostic(1e-3));
        assert_eq!(b.dominant().unwrap().source, BudgetSource::Extrapolation);
        assert!(format_budget(&budgets).contains("no bound on the total"));
    }

    #[test]
    fn a_vanishing_spread_does_not_hide_the_unmeasured_truncation() {
        let budgets = error_budget(&BudgetInputs {
            graph: &Default::default(),
            effective: &[],
            series: &[],
            estimates: &[estimate(0.0, None)],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            idealizations: &Idealizations::default(),
        });
        assert_eq!(
            budgets[0].dominant().unwrap().source,
            BudgetSource::Truncation
        );
    }

    #[test]
    fn both_sides_of_a_model_comparison_enter_the_budget() {
        let side = |name: &str, diagnostic: f64| crate::data_compare::WeighedPrediction {
            measured_rows: vec![],
            name: name.to_string(),
            target: name.to_string(),
            extrapolated: false,
            order: 4,
            available: 4,
            chi2_data: 1.0,
            chi2_total: 1.0,
            widening: 0.0,
            spread: 0.0,
            p_data: 0.5,
            p_total: 0.5,
            largest_diagnostic: diagnostic,
            free_params: 0,
            verdict: "consistent".to_string(),
        };
        let candidates = vec![side("Δ", 1e-3), side("Γ", 1e-5)];
        let comparison = ModelComparison {
            columns: vec![],
            ranking: crate::data_compare::model_compare::rank(&candidates, 4.),
            candidates,
            first: side("Δ", 1e-3),
            second: side("Γ", 1e-5),
            dataset: "D".to_string(),
            column: "Δ".to_string(),
            file: "gap.dat".to_string(),
            sha256: "0".repeat(64),
            correlations: None,
            rows: 3,
            largest_uncertainty: 1e-4,
            inputs: Vec::new(),
            sigmas: 2,
            support_data: 0.0,
            support_total: 0.0,
            threshold: 4.0,
            preferred: None,
        };
        let budgets = error_budget(&BudgetInputs {
            graph: &Default::default(),
            effective: &[],
            series: &[],
            estimates: &[],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[comparison],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            idealizations: &Idealizations::default(),
        });
        assert_eq!(budgets.len(), 2);
        assert_eq!(budgets[0].targets, ["Δ against Δ of D"]);
        assert_eq!(
            budgets[0].dominant().unwrap().source,
            BudgetSource::Truncation
        );
        assert_eq!(budgets[1].dominant().unwrap().source, BudgetSource::Input);
    }

    #[test]
    fn an_undefined_size_does_not_decide_which_entry_dominates() {
        let entry = |source, size| BudgetEntry {
            source,
            detail: String::new(),
            standing: BudgetStanding::Diagnostic(size),
        };
        let budget = ErrorBudget {
            targets: vec!["x_c".to_string()],
            entries: vec![
                entry(BudgetSource::Truncation, 1e-3),
                entry(BudgetSource::Input, f64::NAN),
                entry(BudgetSource::Extrapolation, 2e-3),
            ],
            certified: None,
        };
        assert_eq!(
            budget.dominant().unwrap().source,
            BudgetSource::Extrapolation
        );
    }

    #[test]
    fn a_certified_bound_is_the_total() {
        let bound = CertifiedBound {
            bound: 1e-6,
            source: "remainder estimate".to_string(),
        };
        let budgets = error_budget(&BudgetInputs {
            graph: &Default::default(),
            effective: &[],
            series: &[],
            estimates: &[estimate(1e-3, Some(bound.clone()))],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            idealizations: &Idealizations::default(),
        });
        assert_eq!(budgets[0].certified, Some(bound));
        assert!(format_budget(&budgets).contains("total ≤ 1.0e-6"));
    }
}
