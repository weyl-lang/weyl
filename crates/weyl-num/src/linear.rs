//! Exact sparse elimination with caller-selected pivot priorities.

use crate::Rational;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub type SparseRow = BTreeMap<usize, Rational>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Limits {
    pub arithmetic_operations: u64,
    pub nonzeros: usize,
    pub coefficient_bits: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            arithmetic_operations: 10_000_000,
            nonzeros: 1_000_000,
            coefficient_bits: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Statistics {
    pub arithmetic_operations: u64,
    pub fill_created: u64,
    pub peak_nonzeros: usize,
    pub peak_coefficient_bits: u64,
    /// Original input row and column selected at each elimination step.
    pub pivots: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reduction {
    pub pivots: Vec<usize>,
    pub free_columns: Vec<usize>,
    /// Each original variable as a linear combination of the free variables,
    /// indexed in `free_columns` order.
    pub expressions: Vec<SparseRow>,
    pub statistics: Statistics,
}

fn bits(value: &Rational) -> u64 {
    value.numer().bits().max(value.denom().bits())
}

fn charge(
    stats: &mut Statistics,
    limits: Limits,
    operations: u64,
    value: &Rational,
) -> Result<(), String> {
    stats.arithmetic_operations = stats.arithmetic_operations.saturating_add(operations);
    stats.peak_coefficient_bits = stats.peak_coefficient_bits.max(bits(value));
    if stats.arithmetic_operations > limits.arithmetic_operations {
        return Err("exact elimination exhausted its arithmetic-operation budget".into());
    }
    if stats.peak_coefficient_bits > limits.coefficient_bits {
        return Err("exact elimination exceeded its coefficient-bit budget".into());
    }
    Ok(())
}

/// Reduce homogeneous relations `rows * x = 0`. Columns are eliminated in
/// `column_order`; it must be a permutation of all columns. Remaining columns
/// are free variables. A minimum-fill row choice minimizes the number of new
/// nonzeros in the current elimination step, with input-row order breaking ties.
pub fn reduce(
    rows: &[SparseRow],
    columns: usize,
    column_order: &[usize],
    minimum_fill: bool,
    limits: Limits,
) -> Result<Reduction, String> {
    reduce_controlled(
        rows,
        columns,
        column_order,
        minimum_fill,
        limits,
        &mut || Ok(()),
    )
}

/// Elimination with a cancellation/resource callback between scalar operations.
pub fn reduce_controlled(
    rows: &[SparseRow],
    columns: usize,
    column_order: &[usize],
    minimum_fill: bool,
    limits: Limits,
    control: &mut dyn FnMut() -> Result<(), String>,
) -> Result<Reduction, String> {
    control()?;
    if column_order.len() != columns
        || column_order.iter().copied().collect::<BTreeSet<_>>() != (0..columns).collect()
    {
        return Err("pivot order must contain each column exactly once".into());
    }
    let mut stats = Statistics::default();
    let mut matrix = rows.to_vec();
    for row in &mut matrix {
        control()?;
        if row.keys().any(|i| *i >= columns) {
            return Err("linear relation column is out of range".into());
        }
        for value in row.values() {
            if value.denom().bits() == 0 {
                return Err("zero coefficient denominator".into());
            }
            charge(&mut stats, limits, 0, value)?;
        }
        row.retain(|_, value| !value.is_zero());
    }
    let mut nonzeros: usize = matrix.iter().map(SparseRow::len).sum();
    stats.peak_nonzeros = nonzeros;
    if nonzeros > limits.nonzeros {
        return Err("linear input exceeds the nonzero budget".into());
    }
    let mut selected = BTreeSet::new();
    let mut pivots = Vec::new();
    for &column in column_order {
        let eligible: Vec<_> = matrix
            .iter()
            .enumerate()
            .filter(|(row, values)| !selected.contains(row) && values.contains_key(&column))
            .map(|(row, _)| row)
            .collect();
        let mut best = None;
        for row in eligible {
            let mut score = 0usize;
            if minimum_fill {
                for (other, values) in matrix.iter().enumerate() {
                    control()?;
                    if other != row && values.contains_key(&column) {
                        score += matrix[row]
                            .keys()
                            .filter(|key| !values.contains_key(key))
                            .count();
                    }
                }
            }
            if best.is_none_or(|previous| (score, row) < previous) {
                best = Some((score, row));
            }
            if !minimum_fill {
                break;
            }
        }
        let Some((_, row)) = best else {
            continue;
        };
        let divisor = matrix[row][&column].clone();
        for value in matrix[row].values_mut() {
            control()?;
            *value = value.clone() / divisor.clone();
            charge(&mut stats, limits, 1, value)?;
        }
        let pivot = matrix[row].clone();
        for (other, values) in matrix.iter_mut().enumerate() {
            if other == row {
                continue;
            }
            let Some(factor) = values.get(&column).cloned() else {
                continue;
            };
            for (&index, coefficient) in &pivot {
                control()?;
                let old = values.get(&index);
                let existed = old.is_some();
                let value = old.cloned().unwrap_or_else(Rational::zero)
                    - factor.clone() * coefficient.clone();
                charge(&mut stats, limits, 2, &value)?;
                if value.is_zero() {
                    if values.remove(&index).is_some() {
                        nonzeros -= 1;
                    }
                } else {
                    if !existed {
                        nonzeros += 1;
                        stats.fill_created += 1;
                        stats.peak_nonzeros = stats.peak_nonzeros.max(nonzeros);
                        if nonzeros > limits.nonzeros {
                            return Err("exact elimination exceeded its nonzero budget".into());
                        }
                    }
                    values.insert(index, value);
                }
            }
        }
        selected.insert(row);
        pivots.push(column);
        stats.pivots.push((row, column));
    }
    let pivot_set: BTreeSet<_> = pivots.iter().copied().collect();
    let free_columns: Vec<_> = (0..columns).filter(|i| !pivot_set.contains(i)).collect();
    let free_index: BTreeMap<_, _> = free_columns
        .iter()
        .enumerate()
        .map(|(i, c)| (*c, i))
        .collect();
    let mut expressions = vec![SparseRow::new(); columns];
    for (&column, &index) in &free_index {
        expressions[column].insert(index, Rational::one());
    }
    for &(row, column) in &stats.pivots {
        for (&index, coefficient) in &matrix[row] {
            if index != column {
                let Some(&free) = free_index.get(&index) else {
                    return Err("uneliminated pivot in reduced relation".into());
                };
                expressions[column].insert(free, -coefficient.clone());
            }
        }
    }
    Ok(Reduction {
        pivots,
        free_columns,
        expressions,
        statistics: stats,
    })
}
