//! Integration-by-parts relations at an explicitly recorded rational kinematic point.
//! Integral generation belongs to the physics frontend; this representation owns
//! the exact homogeneous linear relations and their reduction to master integrals.

use crate::{AffineMap, TirKernel};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use weyl_num::{
    Rational,
    linear::{self, Limits, SparseRow, Statistics},
};
use weyl_types::Err;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IbpSystem {
    pub name: String,
    /// Includes dimension and mass/invariant values used to specialize the relations.
    pub point: BTreeMap<String, Rational>,
    pub integrals: Vec<String>,
    pub relations: Vec<SparseRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IbpReduction {
    pub system: String,
    pub point: BTreeMap<String, Rational>,
    pub masters: Vec<String>,
    pub statistics: Statistics,
    /// Maps master-integral values to all original integral values.
    pub kernel: TirKernel,
}

impl IbpSystem {
    pub fn reduce(
        &self,
        order: &[String],
        minimum_fill: bool,
        limits: Limits,
    ) -> Result<IbpReduction, String> {
        self.reduce_controlled(order, minimum_fill, limits, &mut || Ok(()))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.integrals.is_empty()
            || self.integrals.iter().any(String::is_empty)
            || self.integrals.iter().collect::<BTreeSet<_>>().len() != self.integrals.len()
        {
            return Err("IBP integral labels must be nonempty and distinct".into());
        }
        if self.point.values().any(|value| value.denom().bits() == 0) {
            return Err("IBP kinematic point contains a zero denominator".into());
        }
        if self.relations.iter().any(|row| {
            row.iter()
                .any(|(column, value)| *column >= self.integrals.len() || value.denom().bits() == 0)
        }) {
            return Err("invalid IBP relation column or denominator".into());
        }
        Ok(())
    }

    pub fn reduce_controlled(
        &self,
        order: &[String],
        minimum_fill: bool,
        limits: Limits,
        control: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<IbpReduction, String> {
        self.validate()?;
        let order: Vec<usize> = if order.is_empty() {
            (0..self.integrals.len()).collect()
        } else {
            order
                .iter()
                .map(|name| {
                    self.integrals
                        .iter()
                        .position(|i| i == name)
                        .ok_or_else(|| format!("unknown IBP integral `{name}`"))
                })
                .collect::<Result<_, _>>()?
        };
        let reduced = linear::reduce_controlled(
            &self.relations,
            self.integrals.len(),
            &order,
            minimum_fill,
            limits,
            control,
        )?;
        let masters: Vec<_> = reduced
            .free_columns
            .iter()
            .map(|i| self.integrals[*i].clone())
            .collect();
        let map = AffineMap {
            name: self.name.clone(),
            sdp: None,
            parameters: self.point.clone(),
            inputs: masters.clone(),
            outputs: self.integrals.clone(),
            rows: reduced.expressions,
            offset: vec![Rational::zero(); self.integrals.len()],
            err: Err::exact(),
        };
        Ok(IbpReduction {
            system: self.name.clone(),
            point: self.point.clone(),
            masters,
            statistics: reduced.statistics,
            kernel: TirKernel::AffineMap(map),
        })
    }
}
