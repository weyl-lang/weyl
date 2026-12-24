//! Sparse real affine maps with explicit coordinate identities.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use weyl_num::Rational;
pub type SparseRow = BTreeMap<usize, Rational>;
use weyl_types::Err;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffineMap {
    pub name: String,
    /// Rational specialization values retained by domain reductions.
    #[serde(default)]
    pub parameters: BTreeMap<String, Rational>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub rows: Vec<SparseRow>,
    pub offset: Vec<Rational>,
    pub err: Err,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdp: Option<crate::sdp::SdpLayout>,
}

impl AffineMap {
    pub fn validate(&self) -> Result<(), String> {
        if self.rows.len() != self.outputs.len() || self.offset.len() != self.outputs.len() {
            return Err("affine rows, offsets, and output labels must have equal lengths".into());
        }
        for labels in [&self.inputs, &self.outputs] {
            if labels.iter().any(String::is_empty)
                || labels.iter().collect::<BTreeSet<_>>().len() != labels.len()
            {
                return Err("affine coordinate labels must be nonempty and distinct".into());
            }
        }
        if self
            .rows
            .iter()
            .any(|row| row.keys().any(|i| *i >= self.inputs.len()))
        {
            return Err("affine coefficient column is out of range".into());
        }
        if self
            .rows
            .iter()
            .flat_map(|row| row.values())
            .chain(&self.offset)
            .any(|value| value.denom().bits() == 0 || !value.to_f64().is_finite())
        {
            return Err("affine coefficient is not finite in f64".into());
        }
        if let Some(layout) = &self.sdp {
            layout.validate(self)?;
        }
        Ok(())
    }

    /// Ordered multiply/add evaluation, also used by native lowering.
    pub fn evaluate(&self, input: &[f64]) -> Result<Vec<f64>, String> {
        self.validate()?;
        if input.len() != self.inputs.len() {
            return Err("wrong affine input length".into());
        }
        Ok(self
            .rows
            .iter()
            .zip(&self.offset)
            .map(|(row, offset)| {
                row.iter().fold(offset.to_f64(), |sum, (column, value)| {
                    sum + value.to_f64() * input[*column]
                })
            })
            .collect())
    }
}
