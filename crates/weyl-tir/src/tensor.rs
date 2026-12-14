//! Real tensor contractions with explicit axes and a staged execution order.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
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
        TensorProgram::plan(
            "dmrg_one_site_apply",
            axes,
            vec![
                tensor("left", vec![0, 3, 4]),
                tensor("mpo", vec![3, 1, 5, 6]),
                tensor("right", vec![2, 6, 7]),
                tensor("state", vec![4, 5, 7]),
            ],
            tensor("result", vec![0, 1, 2]),
            Err::exact(),
        )
    }
}

/// One output axis blocked into tiles of `size` consecutive coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub axis: usize,
    pub size: usize,
}

/// Register-tiled loop nest of one contraction: `outer` output axes, then a block of
/// `row` coordinates, then a block of `lane` coordinates whose sums are held together,
/// then the reduction axes in the axis table's order. Every output element is summed
/// in the order [`TensorProgram::evaluate`] uses, so any schedule is bit-exact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepSchedule {
    pub outer: Vec<usize>,
    pub row: Option<Tile>,
    pub lane: Option<Tile>,
    /// Modeled issue slots, four per cycle, of the whole step.
    pub cost: u128,
}

const LANE_TILES: [usize; 5] = [1, 2, 4, 6, 8];
const ROW_TILES: [usize; 4] = [1, 2, 3, 4];
const ACCUMULATORS: usize = 12;
const ADD_LATENCY: u128 = 16;
const PLANNED_INPUTS: usize = 6;
const PERMUTED_AXES: usize = 6;

type StepKey = (Vec<usize>, Vec<usize>, Vec<usize>);

impl TensorProgram {
    /// Row-major element strides of `axes`, indexed by axis id and zero for axes the
    /// tensor lacks.
    pub fn strides(&self, axes: &[usize]) -> Vec<usize> {
        let mut strides = vec![0; self.axes.len()];
        let mut stride = 1;
        for &a in axes.iter().rev() {
            strides[a] = stride;
            stride *= self.axes[a].dimension;
        }
        strides
    }

    pub fn schedules(&self) -> Result<Vec<StepSchedule>, String> {
        Ok(self.shapes()?.iter().map(|s| self.schedule(s)).collect())
    }

    /// The cheapest register tiling of one step under a two-wide vector machine model:
    /// an operand constant along the lane axis is loaded once and broadcast, a unit
    /// stride is loaded two lanes at a time, any other stride lane by lane, and an
    /// operand without the row axis is shared by every row. An iteration issues at
    /// least one dependent add latency.
    pub fn schedule(&self, shape: &StepShape) -> StepSchedule {
        let strides = [
            self.strides(&shape.left.axes),
            self.strides(&shape.right.axes),
            self.strides(&shape.output.axes),
        ];
        let output = &shape.output.axes;
        let dim = |a: usize| self.axes[a].dimension;
        let lanes: Vec<Option<usize>> = if output.is_empty() {
            vec![None]
        } else {
            output.iter().copied().map(Some).collect()
        };
        let mut best: Option<StepSchedule> = None;
        for &lane_axis in &lanes {
            for n in LANE_TILES {
                if n > lane_axis.map_or(1, dim) {
                    continue;
                }
                let rows = std::iter::once(None).chain(
                    output
                        .iter()
                        .copied()
                        .filter(|a| Some(*a) != lane_axis)
                        .map(Some),
                );
                for row_axis in rows {
                    for m in ROW_TILES {
                        if m > row_axis.map_or(1, dim)
                            || (row_axis.is_some() && m == 1)
                            || m * n.div_ceil(2) > ACCUMULATORS
                        {
                            continue;
                        }
                        let lane = lane_axis.map(|axis| Tile { axis, size: n });
                        let row = row_axis.map(|axis| Tile { axis, size: m });
                        let cost = self.schedule_cost(shape, &strides, row, lane);
                        if best.as_ref().is_none_or(|b| cost < b.cost) {
                            best = Some(StepSchedule {
                                outer: output
                                    .iter()
                                    .copied()
                                    .filter(|a| Some(*a) != lane_axis && Some(*a) != row_axis)
                                    .collect(),
                                row,
                                lane,
                                cost,
                            });
                        }
                    }
                }
            }
        }
        best.expect("a one-element tile always fits")
    }

    fn schedule_cost(
        &self,
        shape: &StepShape,
        strides: &[Vec<usize>; 3],
        row: Option<Tile>,
        lane: Option<Tile>,
    ) -> u128 {
        let blocks = |tile: Option<Tile>| {
            let (dim, size) = tile.map_or((1, 1), |t| (self.axes[t.axis].dimension, t.size));
            [(size, dim / size), (dim % size, usize::from(dim % size > 0))]
        };
        let along = |stride: &[usize], tile: Option<Tile>| tile.map_or(0, |t| stride[t.axis]);
        let inner = shape.reduction.last().copied();
        let reduction = shape.reduction_len as u128;
        let outer = shape.output_len
            / [row, lane]
                .iter()
                .flatten()
                .map(|t| self.axes[t.axis].dimension)
                .product::<usize>();
        let mut total = 0u128;
        for (m, row_blocks) in blocks(row) {
            for (n, lane_blocks) in blocks(lane) {
                if m * n * row_blocks * lane_blocks == 0 {
                    continue;
                }
                let groups = n.div_ceil(2);
                let mut ops = 2 * m * groups + 3;
                for stride in &strides[..2] {
                    let rows = if along(stride, row) == 0 { 1 } else { m };
                    let per_row = match along(stride, lane) {
                        0 => 1,
                        1 => groups,
                        _ => n + n / 2,
                    };
                    let strided = inner.is_some_and(|a| stride[a] > 1);
                    ops += rows * (per_row + usize::from(strided));
                }
                let stores = match along(&strides[2], lane) {
                    1 => m * groups,
                    _ => m * (n + n / 2),
                };
                let iteration = (ops as u128).max(ADD_LATENCY);
                let tile = reduction * iteration + (m * groups + stores + 8) as u128;
                total += (row_blocks * lane_blocks) as u128 * tile;
            }
        }
        total * outer as u128
    }

    /// The cheapest contraction order and intermediate layouts for `inputs` into
    /// `output`: every pairwise merge sequence is tried, each intermediate keeps the axes
    /// still needed later, its axis order is improved by coordinate descent, and plans
    /// compare by the summed [`StepSchedule::cost`], then scratch, then enumeration
    /// order.
    pub fn plan(
        name: &str,
        axes: Vec<Axis>,
        inputs: Vec<Tensor>,
        output: Tensor,
        err: Err,
    ) -> Result<Self, String> {
        if !(2..=PLANNED_INPUTS).contains(&inputs.len()) || axes.len() > 64 {
            return Err("tensor planning needs two to six inputs over at most 64 axes".into());
        }
        let mut program = TensorProgram {
            name: name.into(),
            axes,
            inputs,
            steps: Vec::new(),
            err,
        };
        program.input_len()?;
        program.elements(&output.axes)?;
        let mask = |axes: &[usize]| axes.iter().fold(0u64, |m, a| m | 1 << a);
        if output.axes.iter().any(|a| *a >= program.axes.len()) {
            return Err("tensor axis is out of range".into());
        }
        let goal = mask(&output.axes);
        let masks: Vec<u64> = program.inputs.iter().map(|t| mask(&t.axes)).collect();
        let mut sequences = Vec::new();
        merges(&masks, goal, &mut Vec::new(), &mut sequences);
        let mut cache = HashMap::new();
        let mut best: Option<(u128, usize, Vec<Contraction>)> = None;
        for sequence in sequences {
            let Some(planned) = program.layout(&sequence, &output, &mut cache) else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|b| (planned.0, planned.1) < (b.0, b.1))
            {
                best = Some(planned);
            }
        }
        program.steps = best.ok_or("no contraction order reaches the output")?.2;
        let mut names: BTreeSet<String> = program.inputs.iter().map(|t| t.name.clone()).collect();
        names.insert(output.name.clone());
        for i in 0..program.steps.len() - 1 {
            let name = |id: usize, steps: &[Contraction]| match program.inputs.get(id) {
                Some(t) => t.name.clone(),
                None => steps[id - program.inputs.len()].output.name.clone(),
            };
            let step = &program.steps[i];
            let stem = format!(
                "{}_{}",
                name(step.left, &program.steps),
                name(step.right, &program.steps)
            );
            let mut unique = stem.clone();
            let mut k = 1;
            while !names.insert(unique.clone()) {
                unique = format!("{stem}_{k}");
                k += 1;
            }
            program.steps[i].output.name = unique;
        }
        program.shapes()?;
        Ok(program)
    }

    fn step_cost(&self, key: StepKey, cache: &mut HashMap<StepKey, u128>) -> u128 {
        if let Some(cost) = cache.get(&key) {
            return *cost;
        }
        let (left, right, output) = &key;
        let reduction: Vec<usize> = left
            .iter()
            .chain(right)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter(|a| !output.contains(a))
            .collect();
        let product = |axes: &[usize]| axes.iter().map(|a| self.axes[*a].dimension).product();
        let shape = StepShape {
            left: Tensor {
                name: String::new(),
                axes: left.clone(),
            },
            right: Tensor {
                name: String::new(),
                axes: right.clone(),
            },
            output: Tensor {
                name: String::new(),
                axes: output.clone(),
            },
            output_len: product(output),
            reduction_len: product(&reduction),
            reduction,
        };
        let cost = self.schedule(&shape).cost;
        cache.insert(key, cost);
        cost
    }

    fn layout(
        &self,
        sequence: &[(usize, usize, u64)],
        output: &Tensor,
        cache: &mut HashMap<StepKey, u128>,
    ) -> Option<(u128, usize, Vec<Contraction>)> {
        let n = self.inputs.len();
        let mut layouts: Vec<Vec<usize>> = sequence
            .iter()
            .map(|&(_, _, keep)| (0..self.axes.len()).filter(|a| keep & 1 << a != 0).collect())
            .collect();
        *layouts.last_mut()? = output.axes.clone();
        let mut scratch = 0usize;
        for axes in &layouts[..layouts.len() - 1] {
            scratch = scratch.checked_add(self.elements(axes).ok()?)?;
        }
        if scratch > i64::MAX as usize / 8 {
            return None;
        }
        let total = |layouts: &[Vec<usize>], cache: &mut HashMap<StepKey, u128>| {
            let axes = |id: usize| {
                if id < n {
                    self.inputs[id].axes.clone()
                } else {
                    layouts[id - n].clone()
                }
            };
            sequence
                .iter()
                .zip(layouts)
                .map(|(&(l, r, _), out)| self.step_cost((axes(l), axes(r), out.clone()), cache))
                .sum::<u128>()
        };
        let mut cost = total(&layouts, cache);
        for _ in 0..2 {
            for k in 0..layouts.len() - 1 {
                if layouts[k].len() > PERMUTED_AXES {
                    continue;
                }
                for candidate in permutations(&layouts[k]) {
                    let previous = std::mem::replace(&mut layouts[k], candidate);
                    let trial = total(&layouts, cache);
                    if trial < cost {
                        cost = trial;
                    } else {
                        layouts[k] = previous;
                    }
                }
            }
        }
        let steps = sequence
            .iter()
            .zip(layouts)
            .map(|(&(left, right, _), axes)| Contraction {
                left,
                right,
                output: Tensor {
                    name: output.name.clone(),
                    axes,
                },
            })
            .collect();
        Some((cost, scratch, steps))
    }
}

/// Every pairwise merge order of `live` tensor axis masks ending in `goal`, as
/// `(left, right, kept axes)` with merged results numbered after the inputs. A merge
/// keeps the axes still needed by another tensor or by the output and may only sum
/// axes both operands carry.
fn merges(
    live: &[u64],
    goal: u64,
    prefix: &mut Vec<(usize, usize, u64)>,
    out: &mut Vec<Vec<(usize, usize, u64)>>,
) {
    let ids: Vec<usize> = (0..live.len())
        .filter(|id| !prefix.iter().any(|&(l, r, _)| l == *id || r == *id))
        .collect();
    if ids.len() == 1 {
        if live[ids[0]] == goal && !prefix.is_empty() {
            out.push(prefix.clone());
        }
        return;
    }
    for (i, &left) in ids.iter().enumerate() {
        for &right in &ids[i + 1..] {
            let union = live[left] | live[right];
            let rest = ids
                .iter()
                .filter(|id| **id != left && **id != right)
                .fold(goal, |m, id| m | live[*id]);
            let keep = union & rest;
            if (union & !keep) & !(live[left] & live[right]) != 0 {
                continue;
            }
            let mut next = live.to_vec();
            next.push(keep);
            prefix.push((left, right, keep));
            merges(&next, goal, prefix, out);
            prefix.pop();
        }
    }
}

fn permutations(axes: &[usize]) -> Vec<Vec<usize>> {
    if axes.len() <= 1 {
        return vec![axes.to_vec()];
    }
    let mut all = Vec::new();
    for i in 0..axes.len() {
        let mut rest = axes.to_vec();
        let head = rest.remove(i);
        for mut tail in permutations(&rest) {
            tail.insert(0, head);
            all.push(tail);
        }
    }
    all
}
