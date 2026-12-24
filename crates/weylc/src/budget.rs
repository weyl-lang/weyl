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
use weyl_types::{BudgetEntry, BudgetSource, BudgetStanding, Err, Trunc};

use crate::data_compare::{CorrelationSource, DataComparison, Inference, ModelComparison};
use crate::pass::{CertifiedBound, Estimate, NamedSeries};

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
    let source = series
        .iter()
        .find(|s| s.name == target || s.name.starts_with(&component))?;
    Some((
        BudgetSource::Truncation,
        Action::RaiseOrder {
            expansion: source.source.clone(),
            from: available,
            to: available + 1,
        },
    ))
}

/// One step for every verdict of a run that the data left undecided.
pub fn next_steps(
    series: &[NamedSeries],
    estimates: &[Estimate],
    data_comparisons: &[DataComparison],
    inferences: &[Inference],
    model_comparisons: &[ModelComparison],
) -> Vec<NextStep> {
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
            against_theory(
                series,
                estimates,
                &c.target,
                c.extrapolated,
                c.order,
                c.available,
            )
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
    for i in inferences.iter().filter(|i| i.verdict == "undecided") {
        let names: Vec<&str> = i.parameters.iter().map(|q| q.name.as_str()).collect();
        push(
            format!("estimate {}", names.join(", ")),
            against_theory(series, estimates, &i.source, false, i.order, i.available),
        );
    }
    for m in model_comparisons.iter().filter(|m| m.preferred.is_none()) {
        let step = if m.support_data.abs() >= m.threshold {
            let wider = if m.first.largest_diagnostic >= m.second.largest_diagnostic {
                &m.first
            } else {
                &m.second
            };
            against_theory(
                series,
                estimates,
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
                "compare {} against {} with {} of {}",
                m.first.name, m.second.name, m.column, m.dataset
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

/// The results of a run a budget is drawn up for.
#[derive(Debug, Clone, Copy)]
pub struct BudgetInputs<'a> {
    pub effective: &'a [EffectiveHamiltonian],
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
    /// Explicit boson occupation cutoffs attached to SW expansions (`expansion_name -> [(field, max_occ)]`).
    pub boson_truncations: &'a BTreeMap<SmolStr, Vec<(String, u16)>>,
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

/// The budget of every result of a run that is not exact.
pub fn error_budget(inputs: &BudgetInputs) -> Vec<ErrorBudget> {
    let BudgetInputs {
        effective,
        series,
        estimates,
        spectral_errors,
        data_comparisons,
        inferences,
        model_comparisons,
        clusters,
        declared_spreads,
        boson_truncations,
    } = *inputs;
    let mut budgets = Vec::new();
    for eff in effective {
        let vars: Vec<&str> = eff.vars.iter().map(|v| v.as_str()).collect();
        let mut entries = Err::perturbative(Trunc::total_trunc(&vars, eff.order + 1)).budget();
        if let Some(caps) = boson_truncations.get(&eff.name) {
            for (field, cap) in caps {
                entries.push(BudgetEntry {
                    source: BudgetSource::Truncation,
                    detail: format!("boson occupation truncation {field} ≤ {cap}"),
                    standing: BudgetStanding::Formal,
                });
            }
        }
        for var in &eff.vars {
            if let Some(spread) = declared_spreads.get(var.as_str()) {
                entries.push(BudgetEntry {
                    source: BudgetSource::Input,
                    detail: format!("declared uncertainty {var} ± {spread}"),
                    standing: BudgetStanding::Formal,
                });
            }
        }
        if let Some(used) = clusters.get(&eff.name) {
            let largest = used
                .iter()
                .map(|(model, _)| model.geometry.sites)
                .max()
                .unwrap_or(0);
            entries.push(BudgetEntry {
                source: BudgetSource::FiniteCluster,
                detail: format!(
                    "linked clusters: {} expanded, one for each class under the translations and the point group, the largest of {largest} site(s); every cluster with a perturbation inside that at most {} perturbation term(s) connect is among them, so none is missing through the retained order",
                    used.len(),
                    eff.order
                ),
                standing: BudgetStanding::Bound(0.0),
            });
        }
        let mut scoped_spectral = Vec::new();
        for e in spectral_errors.iter().filter(|e| e.target == eff.name) {
            let diag_entry = BudgetEntry {
                source: BudgetSource::FiniteCluster,
                detail: format!(
                    "spectrum of {} low-energy levels against diagonalization at {} = {}",
                    e.levels, e.parameter, e.value
                ),
                standing: BudgetStanding::Diagnostic(e.max_error),
            };
            let res_entry = BudgetEntry {
                source: BudgetSource::Backend,
                detail: format!(
                    "residual of the diagonalization at {} = {}",
                    e.parameter, e.value
                ),
                standing: BudgetStanding::Diagnostic(e.solver_residual),
            };
            entries.push(diag_entry.clone());
            entries.push(res_entry.clone());
            if let Some(b) = &e.certified_bound {
                let source = format!(
                    "certified SW remainder bound through order {} at {} = {} (Δ = {}, ‖V‖₁ ≤ {}, C = {}; WeylLib.SchriefferWolff.low_spectrum)",
                    e.order, e.parameter, e.value, b.gap, b.perturbation_norm, b.resolvent
                );
                let bound_entry = BudgetEntry {
                    source: BudgetSource::Truncation,
                    detail: source.clone(),
                    standing: BudgetStanding::Bound(b.bound),
                };
                scoped_spectral.push(ErrorBudget {
                    targets: vec![format!(
                        "{} spectrum ({} levels) at {} = {}",
                        e.target, e.levels, e.parameter, e.value
                    )],
                    entries: vec![bound_entry, diag_entry, res_entry],
                    certified: Some(CertifiedBound {
                        bound: b.bound,
                        source,
                    }),
                });
            }
        }
        push(&mut budgets, eff.name.to_string(), entries);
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
        for var in kernel_vars(&s.kernel) {
            if let Some(spread) = declared_spreads.get(var) {
                entries.push(BudgetEntry {
                    source: BudgetSource::Input,
                    detail: format!("declared uncertainty {var} ± {spread}"),
                    standing: BudgetStanding::Formal,
                });
            }
        }
        for fixed_var in s.fixed.keys() {
            if let Some(spread) = declared_spreads.get(fixed_var.as_str()) {
                entries.push(BudgetEntry {
                    source: BudgetSource::Input,
                    detail: format!("declared uncertainty {fixed_var} ± {spread}"),
                    standing: BudgetStanding::Formal,
                });
            }
        }
        push(&mut budgets, target, entries);
    }
    for e in estimates {
        let mut entries = vec![BudgetEntry {
            source: BudgetSource::Truncation,
            detail: format!("of the extrapolated series at {}^{}", e.input.0, e.input.1),
            standing: BudgetStanding::Formal,
        }];
        entries.extend(e.err.budget());
        for entry in &mut entries {
            if entry.source == BudgetSource::Extrapolation {
                entry.detail = format!(
                    "{}, spread of {} approximant(s)",
                    entry.detail, e.family_size
                );
                entry.standing = BudgetStanding::Diagnostic(e.spread);
            }
        }
        if let Some(spread) = declared_spreads.get(e.input.0.as_str()) {
            entries.push(BudgetEntry {
                source: BudgetSource::Input,
                detail: format!("declared uncertainty {} ± {spread}", e.input.0),
                standing: BudgetStanding::Formal,
            });
        }
        if e.certified_bound.is_some() {
            budgets.push(ErrorBudget {
                targets: vec![e.name.clone()],
                entries,
                certified: e.certified_bound.clone(),
            });
        } else {
            push(&mut budgets, e.name.clone(), entries);
        }
    }
    for c in data_comparisons {
        budgets.push(ErrorBudget {
            targets: vec![format!(
                "{} against {} of {}",
                c.target, c.column, c.dataset
            )],
            entries: vec![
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
                        &c.sha256[..12.min(c.sha256.len())],
                        correlated(c.correlations.as_ref())
                    ),
                    standing: BudgetStanding::Diagnostic(c.largest_uncertainty),
                },
            ]
            .into_iter()
            .chain(c.inputs.iter().map(estimated))
            .collect(),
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
                    &i.sha256[..12.min(i.sha256.len())],
                    correlated(i.correlations.as_ref())
                ),
                standing: BudgetStanding::Diagnostic((q.upper - q.lower) / 2.0),
            }];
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
            entries.extend(i.inputs.iter().map(estimated));
            budgets.push(ErrorBudget {
                targets: vec![q.name.clone()],
                entries,
                certified: None,
            });
        }
    }
    for m in model_comparisons {
        for side in [&m.first, &m.second] {
            budgets.push(ErrorBudget {
                targets: vec![format!(
                    "{} against {} of {}",
                    side.name, m.column, m.dataset
                )],
                entries: vec![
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
                            &m.sha256[..12.min(m.sha256.len())],
                            correlated(m.correlations.as_ref())
                        ),
                        standing: BudgetStanding::Diagnostic(m.largest_uncertainty),
                    },
                ]
                .into_iter()
                .chain(m.inputs.iter().map(estimated))
                .collect(),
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
            effective: &[],
            series: &[],
            estimates: &[estimate(1e-3, None)],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            boson_truncations: &BTreeMap::new(),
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
            effective: &[],
            series: &[],
            estimates: &[estimate(0.0, None)],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            boson_truncations: &BTreeMap::new(),
        });
        assert_eq!(
            budgets[0].dominant().unwrap().source,
            BudgetSource::Truncation
        );
    }

    #[test]
    fn both_sides_of_a_model_comparison_enter_the_budget() {
        let side = |name: &str, diagnostic: f64| crate::data_compare::WeighedPrediction {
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
        let comparison = ModelComparison {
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
            effective: &[],
            series: &[],
            estimates: &[],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[comparison],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            boson_truncations: &BTreeMap::new(),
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
            effective: &[],
            series: &[],
            estimates: &[estimate(1e-3, Some(bound.clone()))],
            spectral_errors: &[],
            data_comparisons: &[],
            inferences: &[],
            model_comparisons: &[],
            clusters: &BTreeMap::new(),
            declared_spreads: &BTreeMap::new(),
            boson_truncations: &BTreeMap::new(),
        });
        assert_eq!(budgets[0].certified, Some(bound));
        assert!(format_budget(&budgets).contains("total ≤ 1.0e-6"));
    }
}
