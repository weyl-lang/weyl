use crate::tensor::TensorProgram;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Sector {
    pub charge: i64,
    pub extent: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Symmetry {
    pub rows: Vec<Sector>,
    pub inner: Vec<Sector>,
    pub columns: Vec<Sector>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Block {
    pub charge: i64,
    pub origin: [usize; 3],
    pub extent: [usize; 3],
}

fn partitions(axis: &[Sector], dimension: usize) -> Result<BTreeMap<i64, (usize, usize)>, String> {
    let mut starts = BTreeMap::new();
    let mut offset = 0usize;
    for s in axis {
        if s.extent == 0 || starts.insert(s.charge, (offset, s.extent)).is_some() {
            return Err("each axis needs distinct charges with positive extents".into());
        }
        offset = offset.checked_add(s.extent).ok_or("sector size overflow")?;
    }
    if offset != dimension {
        return Err("sector extents must cover the full axis".into());
    }
    Ok(starts)
}

impl Symmetry {
    pub fn blocks(&self, p: &TensorProgram) -> Result<Vec<Block>, String> {
        let message = "charge sectors require A[i,k] × B[k,j] → C[i,j]";
        let ([a, b], [step]) = (p.inputs.as_slice(), p.steps.as_slice()) else {
            return Err(message.into());
        };
        let ([i, k], [l, j]) = (a.axes.as_slice(), b.axes.as_slice()) else {
            return Err(message.into());
        };
        if k != l || (step.left, step.right) != (0, 1) || step.output.axes != [*i, *j] {
            return Err(message.into());
        }
        let rows = partitions(&self.rows, p.axes[*i].dimension)?;
        let inner = partitions(&self.inner, p.axes[*k].dimension)?;
        let columns = partitions(&self.columns, p.axes[*j].dimension)?;
        let mut blocks = Vec::new();
        for (charge, (i, m)) in rows {
            if let (Some(&(k, r)), Some(&(j, n))) = (inner.get(&charge), columns.get(&charge)) {
                blocks.push(Block {
                    charge,
                    origin: [i, k, j],
                    extent: [m, r, n],
                });
            }
        }
        Ok(blocks)
    }

    fn forbidden(
        &self,
        index: usize,
        len: usize,
        mut visit: impl FnMut(usize) -> Result<(), String>,
    ) -> Result<(), String> {
        let (rows, columns) = match index {
            0 => (&self.rows, &self.inner),
            1 => (&self.inner, &self.columns),
            _ => return Err("unknown symmetry operand".into()),
        };
        let labels: Vec<_> = columns
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.charge, s.extent))
            .collect();
        let mut offset = 0;
        for row in rows {
            for _ in 0..row.extent {
                for &q in &labels {
                    if row.charge != q {
                        visit(offset)?;
                    }
                    offset += 1;
                }
            }
        }
        if offset != len {
            return Err("wrong symmetry operand size".into());
        }
        Ok(())
    }
    pub fn check_input(&self, index: usize, values: &[f64]) -> Result<(), String> {
        self.forbidden(index, values.len(), |i| {
            if values.get(i).copied() != Some(0.) {
                return Err(format!(
                    "operand {index} contains a nonzero entry outside its charge sector at {i}"
                ));
            }
            Ok(())
        })
    }
    pub fn project_inputs(&self, p: &TensorProgram, values: &mut [f64]) -> Result<(), String> {
        self.blocks(p)?;
        let mut offset = 0;
        for (i, t) in p.inputs.iter().enumerate() {
            let len = p.elements(&t.axes)?;
            self.forbidden(i, len, |j| {
                *values.get_mut(offset + j).ok_or("missing input")? = 0.;
                Ok(())
            })?;
            offset += len;
        }
        Ok(())
    }
}
