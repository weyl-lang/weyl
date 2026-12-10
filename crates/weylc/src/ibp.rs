//! User and scheduler control over exact IBP elimination.

use anyhow::{Context, Result, bail, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_num::linear::Limits;
use weyl_tir::ibp::{IbpFamily, IbpReduction, IbpSystem};

/// An IBP input document: an integral family (it has `propagators`), whose Laporta
/// system is generated, or explicit relations.
pub fn system_from_json(value: serde_json::Value) -> Result<IbpSystem> {
    if value.get("propagators").is_some() {
        let family: IbpFamily = serde_json::from_value(value).context("IBP family")?;
        family.generate().map_err(anyhow::Error::msg)
    } else {
        let system: IbpSystem = serde_json::from_value(value).context("IBP relations")?;
        system.validate().map_err(anyhow::Error::msg)?;
        Ok(system)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct IbpPlan {
    /// Every integral, in elimination priority order. Empty means input order.
    pub pivot_order: Vec<String>,
    pub minimum_fill: bool,
    pub max_operations: u64,
    pub max_nonzeros: usize,
    pub max_coefficient_bits: u64,
}

impl Default for IbpPlan {
    fn default() -> Self {
        let limits = Limits::default();
        Self {
            pivot_order: Vec::new(),
            minimum_fill: true,
            max_operations: limits.arithmetic_operations,
            max_nonzeros: limits.nonzeros,
            max_coefficient_bits: limits.coefficient_bits,
        }
    }
}

impl IbpPlan {
    pub fn reduce(&self, system: &IbpSystem) -> Result<IbpReduction> {
        self.reduce_controlled(system, &mut || Ok(()))
    }

    pub fn reduce_controlled(
        &self,
        system: &IbpSystem,
        control: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<IbpReduction> {
        system
            .reduce_controlled(
                &self.pivot_order,
                self.minimum_fill,
                Limits {
                    arithmetic_operations: self.max_operations,
                    nonzeros: self.max_nonzeros,
                    coefficient_bits: self.max_coefficient_bits,
                },
                control,
            )
            .map_err(anyhow::Error::msg)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Operations,
    Fill,
    CoefficientBits,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IbpSearch {
    pub candidates: Vec<IbpPlan>,
    pub objective: Objective,
    pub operation_budget: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub index: usize,
    pub statistics: weyl_num::linear::Statistics,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchResult {
    pub selected: IbpPlan,
    pub selected_candidate: usize,
    pub reduction: IbpReduction,
    pub measurements: Vec<Candidate>,
    pub failures: Vec<String>,
    pub charged_operations: u64,
}

pub fn search(system: &IbpSystem, request: &IbpSearch) -> Result<SearchResult> {
    search_controlled(system, request, &mut || Ok(()))
}

pub fn search_controlled(
    system: &IbpSystem,
    request: &IbpSearch,
    control: &mut dyn FnMut() -> Result<(), String>,
) -> Result<SearchResult> {
    ensure!(
        (1..=32).contains(&request.candidates.len()),
        "provide between 1 and 32 IBP pivot plans"
    );
    let mut remaining = request.operation_budget;
    let mut best = None;
    let mut measurements = Vec::new();
    let mut failures = Vec::new();
    for (index, candidate) in request.candidates.iter().enumerate() {
        if remaining == 0 {
            break;
        }
        let mut plan = candidate.clone();
        plan.max_operations = plan.max_operations.min(remaining);
        match plan.reduce_controlled(system, control) {
            Ok(reduction) => {
                let stats = &reduction.statistics;
                remaining = remaining.saturating_sub(stats.arithmetic_operations);
                let score = match request.objective {
                    Objective::Operations => stats.arithmetic_operations,
                    Objective::Fill => stats.fill_created,
                    Objective::CoefficientBits => stats.peak_coefficient_bits,
                };
                measurements.push(Candidate {
                    index,
                    statistics: stats.clone(),
                });
                if best.as_ref().is_none_or(|(cost, _, _, _)| score < *cost) {
                    best = Some((score, index, plan, reduction));
                }
            }
            Err(error) => {
                // A failed attempt is charged its entire assigned allowance.
                remaining = remaining.saturating_sub(plan.max_operations);
                failures.push(format!("candidate {index}: {error}"));
            }
        }
    }
    let Some((_, selected_candidate, selected, reduction)) = best else {
        bail!("no IBP pivot plan completed: {}", failures.join("; "));
    };
    Ok(SearchResult {
        selected,
        selected_candidate,
        reduction,
        measurements,
        failures,
        charged_operations: request.operation_budget - remaining,
    })
}
