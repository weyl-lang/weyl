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
    if column_order.len() != columns {
        return Err("pivot order must contain each column exactly once".into());
    }
    let mut seen_col = vec![false; columns];
    for &c in column_order {
        if c >= columns || seen_col[c] {
            return Err("pivot order must contain each column exactly once".into());
        }
        seen_col[c] = true;
    }
    let mut stats = Statistics::default();
    let mut matrix = rows.to_vec();
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); columns];
    for (row_idx, row) in matrix.iter_mut().enumerate() {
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
        for &c in row.keys() {
            col_rows[c].push(row_idx);
        }
    }
    let mut nonzeros: usize = matrix.iter().map(SparseRow::len).sum();
    stats.peak_nonzeros = nonzeros;
    if nonzeros > limits.nonzeros {
        return Err("linear input exceeds the nonzero budget".into());
    }
    let mut selected = vec![false; matrix.len()];
    let mut pivots = Vec::new();
    for &column in column_order {
        // Deduplicate & keep only active rows currently containing `column`.
        let mut col_list = std::mem::take(&mut col_rows[column]);
        col_list.sort_unstable();
        col_list.dedup();
        col_list.retain(|&r| matrix[r].contains_key(&column));
        let eligible: Vec<usize> = col_list
            .iter()
            .copied()
            .filter(|&r| !selected[r])
            .collect();
        let mut best = None;
        for row in eligible {
            let mut score = 0usize;
            if minimum_fill {
                for &other in &col_list {
                    control()?;
                    if other != row {
                        let values = &matrix[other];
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
            col_rows[column] = col_list;
            continue;
        };
        let inv_divisor = matrix[row][&column]
            .inv()
            .map_err(|e| e.to_string())?;
        for value in matrix[row].values_mut() {
            control()?;
            *value = &*value * &inv_divisor;
            charge(&mut stats, limits, 1, value)?;
        }
        let pivot = matrix[row].clone();
        for &other in &col_list {
            if other == row {
                continue;
            }
            let values = &mut matrix[other];
            let Some(factor) = values.get(&column).cloned() else {
                continue;
            };
            for (&index, coefficient) in &pivot {
                control()?;
                let prod = &factor * coefficient;
                match values.entry(index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        let value = occ.get() - &prod;
                        charge(&mut stats, limits, 2, &value)?;
                        if value.is_zero() {
                            occ.remove();
                            nonzeros -= 1;
                        } else {
                            *occ.get_mut() = value;
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        let value = -prod;
                        charge(&mut stats, limits, 2, &value)?;
                        if !value.is_zero() {
                            nonzeros += 1;
                            stats.fill_created += 1;
                            stats.peak_nonzeros = stats.peak_nonzeros.max(nonzeros);
                            if nonzeros > limits.nonzeros {
                                return Err("exact elimination exceeded its nonzero budget".into());
                            }
                            vac.insert(value);
                            col_rows[index].push(other);
                        }
                    }
                }
            }
        }
        selected[row] = true;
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
