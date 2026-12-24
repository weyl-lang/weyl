//! Exact affine semidefinite programs and their solver-facing numerical layout.

use crate::affine::SparseRow;
use crate::{AffineMap, TirKernel};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use weyl_num::Rational;
use weyl_types::Err;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveSense {
    Minimize,
    Maximize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffineExpression {
    pub constant: Rational,
    pub coefficients: SparseRow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixEntry {
    pub row: usize,
    pub column: usize,
    pub value: AffineExpression,
}

/// Only upper-triangle entries are stored; omitted entries are exactly zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SdpBlock {
    pub name: String,
    pub dimension: usize,
    pub entries: Vec<MatrixEntry>,
}

/// Optimize the affine objective subject to every affine block being PSD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SdpProblem {
    pub name: String,
    pub variables: Vec<String>,
    pub sense: ObjectiveSense,
    pub objective: AffineExpression,
    pub blocks: Vec<SdpBlock>,
    #[serde(default)]
    pub err: Err,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockLayout {
    pub name: String,
    pub dimension: usize,
    /// Index of the first row-major matrix entry in the output buffer.
    pub offset: usize,
}

/// Output zero is the objective; contiguous full symmetric blocks follow it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdpLayout {
    pub sense: ObjectiveSense,
    pub blocks: Vec<BlockLayout>,
}

impl SdpLayout {
    pub fn validate(&self, map: &AffineMap) -> Result<(), String> {
        if map.rows.len() != map.outputs.len() || map.offset.len() != map.outputs.len() {
            return Err("affine map rows/offset length does not match outputs".into());
        }
        let mut end = 1usize;
        let mut names = BTreeSet::new();
        if self.blocks.is_empty() {
            return Err("an SDP needs at least one PSD block".into());
        }
        for block in &self.blocks {
            if block.name.is_empty()
                || !names.insert(&block.name)
                || block.dimension == 0
                || block.offset != end
            {
                return Err(
                    "SDP blocks need distinct names, positive dimensions, and contiguous offsets"
                        .into(),
                );
            }
            let size = block
                .dimension
                .checked_mul(block.dimension)
                .ok_or("SDP block size overflow")?;
            end = end.checked_add(size).ok_or("SDP output size overflow")?;
            if end > map.outputs.len() {
                return Err("SDP block exceeds the output buffer".into());
            }
            for i in 0..block.dimension {
                for j in 0..i {
                    let a = block.offset + i * block.dimension + j;
                    let b = block.offset + j * block.dimension + i;
                    if map.rows[a] != map.rows[b] || map.offset[a] != map.offset[b] {
                        return Err("SDP block coefficients must be exactly symmetric".into());
                    }
                }
            }
        }
        if end != map.outputs.len() {
            return Err("SDP layout does not cover the output buffer".into());
        }
        Ok(())
    }
}

impl SdpProblem {
    pub fn kernel(&self) -> Result<TirKernel, String> {
        let mut map = AffineMap {
            name: self.name.clone(),
            parameters: Default::default(),
            inputs: self.variables.clone(),
            outputs: vec!["objective".into()],
            rows: vec![self.objective.coefficients.clone()],
            offset: vec![self.objective.constant.clone()],
            err: self.err.clone(),
            sdp: None,
        };
        let mut layout = SdpLayout {
            sense: self.sense,
            blocks: Vec::new(),
        };
        for (number, block) in self.blocks.iter().enumerate() {
            let size = block
                .dimension
                .checked_mul(block.dimension)
                .ok_or("SDP block size overflow")?;
            let start = map.outputs.len();
            start.checked_add(size).ok_or("SDP output size overflow")?;
            let mut seen = BTreeSet::new();
            for entry in &block.entries {
                if entry.row > entry.column
                    || entry.column >= block.dimension
                    || !seen.insert((entry.row, entry.column))
                {
                    return Err("SDP entries must be distinct and in the upper triangle".into());
                }
            }
            map.outputs.extend((0..size).map(|i| {
                format!(
                    "block[{number}][{},{}]",
                    i / block.dimension,
                    i % block.dimension
                )
            }));
            map.rows.resize(start + size, SparseRow::new());
            map.offset.resize(start + size, Rational::zero());
            for entry in &block.entries {
                for (i, j) in [(entry.row, entry.column), (entry.column, entry.row)] {
                    let index = start + i * block.dimension + j;
                    map.rows[index] = entry.value.coefficients.clone();
                    map.offset[index] = entry.value.constant.clone();
                }
            }
            layout.blocks.push(BlockLayout {
                name: block.name.clone(),
                dimension: block.dimension,
                offset: start,
            });
        }
        map.sdp = Some(layout);
        map.validate()?;
        Ok(TirKernel::AffineMap(map))
    }
}
