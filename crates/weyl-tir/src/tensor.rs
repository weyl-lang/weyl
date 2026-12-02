//! Real tensor contractions with explicit axes and a staged execution order.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use weyl_types::Err;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Axis {
    pub name: String,
    pub dimension: usize,
}

/// Row-major storage, with the last listed axis varying fastest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    pub axes: Vec<usize>,
}

/// Operand indices address inputs followed by preceding step outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contraction {
    pub left: usize,
    pub right: usize,
    pub output: Tensor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorProgram {
    pub name: String,
    pub axes: Vec<Axis>,
    pub inputs: Vec<Tensor>,
    pub steps: Vec<Contraction>,
    #[serde(default)]
    pub err: Err,
}

#[derive(Debug, Clone)]
pub struct StepShape {
    pub left: Tensor,
    pub right: Tensor,
    pub output: Tensor,
    /// Summation axes, in the axis table's order.
    pub reduction: Vec<usize>,
    pub output_len: usize,
    pub reduction_len: usize,
}

impl TensorProgram {
    pub fn elements(&self, axes: &[usize]) -> Result<usize, String> {
        axes.iter().try_fold(1usize, |n, axis| {
            let dim = self
                .axes
                .get(*axis)
                .ok_or("tensor axis is out of range")?
                .dimension;
            if dim == 0 {
                return Err("tensor dimensions must be positive".into());
            }
            n.checked_mul(dim)
                .filter(|n| *n <= i64::MAX as usize / 8)
                .ok_or_else(|| "tensor size overflow".into())
        })
    }

    pub fn shapes(&self) -> Result<Vec<StepShape>, String> {
        if self.inputs.is_empty() || self.steps.is_empty() {
            return Err("tensor programs need inputs and contractions".into());
        }
        let mut names = BTreeSet::new();
        for axis in &self.axes {
            if axis.name.is_empty() || axis.dimension == 0 || !names.insert(&axis.name) {
                return Err("tensor axes need distinct names and positive dimensions".into());
            }
        }
        let mut tensors = self.inputs.clone();
        let mut tensor_names = BTreeSet::new();
        for tensor in self
            .inputs
            .iter()
            .chain(self.steps.iter().map(|s| &s.output))
        {
            self.elements(&tensor.axes)?;
            if tensor.name.is_empty()
                || !tensor_names.insert(&tensor.name)
                || tensor.axes.iter().collect::<BTreeSet<_>>().len() != tensor.axes.len()
            {
                return Err("tensors need distinct names and nonrepeating axes".into());
            }
        }
        let mut shapes = Vec::new();
        for step in &self.steps {
            let left = tensors
                .get(step.left)
                .ok_or("contraction left operand is unavailable")?;
            let right = tensors
                .get(step.right)
                .ok_or("contraction right operand is unavailable")?;
            let union: BTreeSet<_> = left.axes.iter().chain(&right.axes).copied().collect();
            if step.output.axes.iter().any(|a| !union.contains(a)) {
                return Err("contraction output contains an axis absent from its operands".into());
            }
            let reduction: Vec<_> = union
                .into_iter()
                .filter(|a| !step.output.axes.contains(a))
                .collect();
            if reduction
                .iter()
                .any(|a| !left.axes.contains(a) || !right.axes.contains(a))
            {
                return Err("only axes shared by both operands can be contracted".into());
            }
            shapes.push(StepShape {
                left: left.clone(),
                right: right.clone(),
                output: step.output.clone(),
                output_len: self.elements(&step.output.axes)?,
                reduction_len: self.elements(&reduction)?,
                reduction,
            });
            tensors.push(step.output.clone());
        }
        self.input_len()?;
        self.scratch_len()?;
        Ok(shapes)
    }

    pub fn input_len(&self) -> Result<usize, String> {
        self.inputs.iter().try_fold(0usize, |n, t| {
            n.checked_add(self.elements(&t.axes)?)
                .filter(|n| *n <= i64::MAX as usize / 8)
                .ok_or_else(|| "tensor input size overflow".into())
        })
    }
    pub fn output_len(&self) -> Result<usize, String> {
        self.elements(
            &self
                .steps
                .last()
                .ok_or("tensor program has no result")?
                .output
                .axes,
        )
    }
    /// Elements of every intermediate result, laid out back to back: all of them
    /// remain live until the generated function returns.
    pub fn scratch_len(&self) -> Result<usize, String> {
        self.steps
            .iter()
            .take(self.steps.len().saturating_sub(1))
            .try_fold(0usize, |n, s| {
                n.checked_add(self.elements(&s.output.axes)?)
                    .filter(|n| *n <= i64::MAX as usize / 8)
                    .ok_or_else(|| "tensor scratch size overflow".into())
            })
    }
    fn coordinates(&self, mut flat: usize, axes: &[usize], coordinates: &mut [usize]) {
        for a in axes.iter().rev() {
            coordinates[*a] = flat % self.axes[*a].dimension;
            flat /= self.axes[*a].dimension;
        }
    }
    fn index(&self, axes: &[usize], coordinates: &[usize]) -> usize {
        axes.iter()
            .fold(0, |n, a| n * self.axes[*a].dimension + coordinates[*a])
    }
    pub fn evaluate(&self, input: &[f64]) -> Result<Vec<f64>, String> {
        let shapes = self.shapes()?;
        if input.len() != self.input_len()? {
            return Err("wrong tensor input length".into());
        }
        let mut offset = 0;
        let mut buffers = Vec::new();
        for tensor in &self.inputs {
            let end = offset + self.elements(&tensor.axes)?;
            buffers.push(input[offset..end].to_vec());
            offset = end;
        }
        let mut coordinates = vec![0; self.axes.len()];
        for (step, shape) in self.steps.iter().zip(shapes) {
            let mut output = vec![0.; shape.output_len];
            for (index, value) in output.iter_mut().enumerate() {
                self.coordinates(index, &shape.output.axes, &mut coordinates);
                for reduced in 0..shape.reduction_len {
                    self.coordinates(reduced, &shape.reduction, &mut coordinates);
                    *value += buffers[step.left][self.index(&shape.left.axes, &coordinates)]
                        * buffers[step.right][self.index(&shape.right.axes, &coordinates)];
                }
            }
            buffers.push(output);
        }
        Ok(buffers.pop().expect("validated steps"))
    }
}

/// Dimensions of the one-site DMRG effective Hamiltonian action.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MpoApply {
    pub left_bond: usize,
    pub right_bond: usize,
    pub physical: usize,
    pub mpo_left: usize,
    pub mpo_right: usize,
}
impl MpoApply {
    /// y[l,s,r] = L[l,w,k] W[w,s,t,v] R[r,v,q] x[k,t,q].
    pub fn program(&self) -> Result<TensorProgram, String> {
        let axes = [
            ("l", self.left_bond),
            ("s", self.physical),
            ("r", self.right_bond),
            ("w", self.mpo_left),
            ("k", self.left_bond),
            ("t", self.physical),
            ("v", self.mpo_right),
            ("q", self.right_bond),
        ]
        .into_iter()
        .map(|(name, dimension)| Axis {
            name: name.into(),
            dimension,
        })
        .collect();
        let tensor = |name: &str, axes: Vec<usize>| Tensor {
            name: name.into(),
            axes,
        };
        let program = TensorProgram {
            name: "dmrg_one_site_apply".into(),
            axes,
            inputs: vec![
                tensor("left", vec![0, 3, 4]),
                tensor("mpo", vec![3, 1, 5, 6]),
                tensor("right", vec![2, 6, 7]),
                tensor("state", vec![4, 5, 7]),
            ],
            steps: vec![
                Contraction {
                    left: 0,
                    right: 3,
                    output: tensor("left_state", vec![0, 3, 5, 7]),
                },
                Contraction {
                    left: 4,
                    right: 1,
                    output: tensor("left_state_mpo", vec![0, 1, 6, 7]),
                },
                Contraction {
                    left: 5,
                    right: 2,
                    output: tensor("result", vec![0, 1, 2]),
                },
            ],
            err: Err::exact(),
        };
        program.shapes()?;
        program.scratch_len()?;
        Ok(program)
    }
}
