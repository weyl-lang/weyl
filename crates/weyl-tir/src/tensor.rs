//! Real tensor contractions with explicit axes and a staged execution order.

pub use crate::machine::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use weyl_types::Err;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Axis {
    pub name: String,
    pub dimension: usize,
}

/// Row-major storage, with the last listed axis varying fastest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Tensor {
    pub name: String,
    pub axes: Vec<usize>,
}

/// Operand indices address inputs followed by preceding step outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PepsPlaquette {
    pub horizontal: usize,
    pub vertical: usize,
    pub physical: usize,
}

impl PepsPlaquette {
    pub fn program(&self) -> Result<TensorProgram, String> {
        let axes = ["nw", "ne", "sw", "se", "north", "south", "west", "east"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| Axis {
                name: name.into(),
                dimension: match i {
                    0..=3 => self.physical,
                    4 | 5 => self.horizontal,
                    _ => self.vertical,
                },
            })
            .collect();
        let inputs = [
            ("northwest", vec![0, 4, 6]),
            ("northeast", vec![1, 4, 7]),
            ("southwest", vec![2, 5, 6]),
            ("southeast", vec![3, 5, 7]),
        ]
        .into_iter()
        .map(|(name, axes)| Tensor {
            name: name.into(),
            axes,
        })
        .collect();
        TensorProgram::plan(
            "peps_plaquette",
            axes,
            inputs,
            Tensor {
                name: "wavefunction".into(),
                axes: vec![0, 1, 2, 3],
            },
            Err::exact(),
        )
    }
}

/// One output axis blocked into tiles of `size` consecutive coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Tile {
    pub axis: usize,
    pub size: usize,
}

/// Register-tiled loop nest of one contraction: `outer` output axes, then a block of
/// `row` coordinates, then a block of `lane` coordinates whose sums are held together,
/// then the reduction axes in the axis table's order. Every output element is summed
/// in the order [`TensorProgram::evaluate`] uses, so any schedule is bit-exact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StepSchedule {
    pub outer: Vec<usize>,
    pub row: Option<Tile>,
    pub lane: Option<Tile>,
    /// Modeled issue slots, four per cycle, of the whole step.
    #[serde(default)]
    pub cost: u128,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScheduleCandidate {
    pub schedule: StepSchedule,
    pub features: ScheduleFeatures,
    pub breakdown: ScheduleFeatures,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct TensorPlan {
    pub machine_profile: MachineProfile,
    pub tensor_steps: Option<Vec<Contraction>>,
    pub step_schedules: Option<Vec<StepSchedule>>,
}
impl TensorPlan {
    pub fn resolve(
        &self,
        source: &TensorProgram,
    ) -> Result<(TensorProgram, Vec<StepSchedule>), String> {
        self.machine_profile.validate()?;
        let mut p = source.clone();
        if let Some(steps) = &self.tensor_steps {
            p.steps = steps.clone();
            if p.steps != source.steps {
                source.validate_equivalent(&p)?;
            }
        }
        let mut schedules = match &self.step_schedules {
            Some(s) => s.clone(),
            None => p.schedules_with_profile(&self.machine_profile)?,
        };
        p.validate_schedules(&schedules)?;
        for (i, s) in schedules.iter_mut().enumerate() {
            let f = p.features_at(i, s, &self.machine_profile)?;
            s.cost = f.predict(&self.machine_profile).round() as u128;
        }
        Ok((p, schedules))
    }
}

const PLANNED_INPUTS: usize = 6;
const PERMUTED_AXES: usize = 6;

type RankedLayout = (u128, usize, Vec<Contraction>);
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
        self.schedules_with_profile(&MachineProfile::default())
    }
    pub fn validate_schedules(&self, schedules: &[StepSchedule]) -> Result<(), String> {
        if schedules.len() != self.steps.len() {
            return Err("one schedule required per contraction".into());
        }
        for (s, shape) in schedules.iter().zip(self.shapes()?) {
            let mut axes = s.outer.clone();
            for t in [s.row, s.lane].into_iter().flatten() {
                if t.size == 0
                    || t.size > 64
                    || self.axes.get(t.axis).is_none_or(|a| a.dimension < t.size)
                {
                    return Err("invalid tensor tile".into());
                }
                axes.push(t.axis);
            }
            axes.sort_unstable();
            let mut output = shape.output.axes;
            output.sort_unstable();
            if axes != output {
                return Err("schedule must partition the output axes".into());
            }
        }
        Ok(())
    }
    pub fn validate_equivalent(&self, other: &Self) -> Result<(), String> {
        if self.axes != other.axes
            || self.inputs != other.inputs
            || self.err != other.err
            || self.steps.last().map(|s| &s.output) != other.steps.last().map(|s| &s.output)
        {
            return Err("tensor interface changed".into());
        }
        for p in [self, other] {
            let shapes = p.shapes()?;
            let mut live: Vec<_> = p.inputs.iter().map(|t| Some(&t.axes)).collect();
            for (step, shape) in p.steps.iter().zip(shapes) {
                if live[step.left].take().is_none() || live[step.right].take().is_none() {
                    return Err("reused tensor operand".into());
                }
                if shape.reduction.iter().any(|a| {
                    live.iter().flatten().any(|axes| axes.contains(a))
                        || p.steps.last().unwrap().output.axes.contains(a)
                }) {
                    return Err("premature tensor reduction".into());
                }
                live.push(Some(&step.output.axes));
            }
            if live.iter().flatten().count() != 1 {
                return Err("unused tensor input".into());
            }
        }
        let reference = |p: &Self| {
            let mut q = p.clone();
            for (i, a) in q.axes.iter_mut().enumerate() {
                a.dimension = if i < 10 { a.dimension.min(2) } else { 1 };
            }
            let input = (0..q.input_len()?)
                .map(|i| ((i * 7 % 5) as f64 - 2.) / 4.)
                .collect::<Vec<_>>();
            q.evaluate(&input)
        };
        if reference(self)? != reference(other)? {
            return Err("dyadic tensor reference mismatch".into());
        }
        Ok(())
    }
    pub fn schedules_with_profile(&self, p: &MachineProfile) -> Result<Vec<StepSchedule>, String> {
        p.validate()?;
        Ok(self
            .shapes()?
            .iter()
            .enumerate()
            .map(|(i, s)| self.rank(s, p, 1, self.spill(i, p)).remove(0).schedule)
            .collect())
    }
    fn spill(&self, i: usize, p: &MachineProfile) -> f64 {
        if i + 1 == self.steps.len() {
            self.scratch_len()
                .unwrap()
                .saturating_sub(p.scratch_spill_threshold) as f64
        } else {
            0.
        }
    }
    pub fn explain_schedule(
        &self,
        p: &MachineProfile,
        k: usize,
    ) -> Result<Vec<Vec<ScheduleCandidate>>, String> {
        p.validate()?;
        Ok(self
            .shapes()?
            .iter()
            .enumerate()
            .map(|(i, s)| self.rank(s, p, k, self.spill(i, p)))
            .collect())
    }
    fn features_at(
        &self,
        i: usize,
        s: &StepSchedule,
        p: &MachineProfile,
    ) -> Result<ScheduleFeatures, String> {
        let shape = &self.shapes()?[i];
        let strides = [
            self.strides(&shape.left.axes),
            self.strides(&shape.right.axes),
            self.strides(&shape.output.axes),
        ];
        Ok(self.schedule_features(shape, &strides, s.row, s.lane, p, self.spill(i, p)))
    }
    pub fn features(
        &self,
        schedules: &[StepSchedule],
        p: &MachineProfile,
    ) -> Result<ScheduleFeatures, String> {
        p.validate()?;
        self.validate_schedules(schedules)?;
        let mut total = ScheduleFeatures::default();
        for (i, s) in schedules.iter().enumerate() {
            total.accumulate(&self.features_at(i, s, p)?)
        }
        Ok(total)
    }
    pub fn schedule(&self, shape: &StepShape) -> StepSchedule {
        self.rank(shape, &MachineProfile::default(), 1, 0.)
            .remove(0)
            .schedule
    }
    fn rank(
        &self,
        shape: &StepShape,
        p: &MachineProfile,
        k: usize,
        spill: f64,
    ) -> Vec<ScheduleCandidate> {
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
        let mut best: Vec<ScheduleCandidate> = Vec::new();
        for &lane_axis in &lanes {
            for &n in &p.lane_tiles {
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
                    for &m in &p.row_tiles {
                        if m > row_axis.map_or(1, dim)
                            || (row_axis.is_some() && m == 1)
                            || m * n.div_ceil(p.vector_width) > p.accumulators
                        {
                            continue;
                        }
                        let lane = lane_axis.map(|axis| Tile { axis, size: n });
                        let row = row_axis.map(|axis| Tile { axis, size: m });
                        let features = self.schedule_features(shape, &strides, row, lane, p, spill);
                        let cost = features.predict(p).round() as u128;
                        let at = best.partition_point(|b| b.schedule.cost <= cost);
                        if at < k {
                            best.insert(
                                at,
                                ScheduleCandidate {
                                    breakdown: features.weighted(p),
                                    features,
                                    schedule: StepSchedule {
                                        outer: output
                                            .iter()
                                            .copied()
                                            .filter(|a| {
                                                Some(*a) != lane_axis && Some(*a) != row_axis
                                            })
                                            .collect(),
                                        row,
                                        lane,
                                        cost,
                                    },
                                },
                            );
                            best.truncate(k);
                        }
                    }
                }
            }
        }
        best
    }

    fn schedule_features(
        &self,
        shape: &StepShape,
        strides: &[Vec<usize>; 3],
        row: Option<Tile>,
        lane: Option<Tile>,
        p: &MachineProfile,
        spill: f64,
    ) -> ScheduleFeatures {
        let blocks = |tile: Option<Tile>| {
            let (dim, size) = tile.map_or((1, 1), |t| (self.axes[t.axis].dimension, t.size));
            [
                (size, dim / size),
                (dim % size, usize::from(dim % size > 0)),
            ]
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
        let mut f = ScheduleFeatures {
            scratch_penalty: spill,
            ..Default::default()
        };
        for (m, row_blocks) in blocks(row) {
            for (n, lane_blocks) in blocks(lane) {
                if m * n * row_blocks * lane_blocks == 0 {
                    continue;
                }
                let groups = n.div_ceil(p.vector_width);
                let tiles = (outer * row_blocks * lane_blocks) as f64;
                let iterations = tiles * reduction as f64;
                let mut ops = MachineProfile::FMA_SLOTS * (m * groups) as f64 + 3.;
                f.fma += iterations * (m * groups) as f64;
                f.tile_overhead += tiles + iterations * 3. / MachineProfile::TILE_SLOTS;
                for stride in &strides[..2] {
                    let rows = if along(stride, row) == 0 { 1 } else { m };
                    let (bucket, loads) = match along(stride, lane) {
                        0 => (&mut f.broadcast, 1),
                        1 => (&mut f.contiguous_load, groups),
                        _ => (&mut f.strided_load, n + n / p.vector_width),
                    };
                    *bucket += iterations * (rows * loads) as f64;
                    let penalty = rows * usize::from(inner.is_some_and(|a| stride[a] > 1));
                    f.strided_load += iterations * penalty as f64;
                    ops += (rows * loads + penalty) as f64;
                }
                let stores = if along(&strides[2], lane) == 1 {
                    m * groups
                } else {
                    m * (n + n / p.vector_width)
                };
                f.stores += tiles * (m * groups + stores) as f64;
                f.add_latency += iterations * (1. - ops / MachineProfile::LATENCY_SLOTS).max(0.);
            }
        }
        f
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
        Self::plan_with_profile(name, axes, inputs, output, err, &MachineProfile::default())
    }
    pub fn plan_with_profile(
        name: &str,
        axes: Vec<Axis>,
        inputs: Vec<Tensor>,
        output: Tensor,
        err: Err,
        p: &MachineProfile,
    ) -> Result<Self, String> {
        Ok(Self::plan_top_k(name, axes, inputs, output, err, p, 1)?.remove(0))
    }
    pub fn plan_top_k(
        name: &str,
        axes: Vec<Axis>,
        inputs: Vec<Tensor>,
        output: Tensor,
        err: Err,
        p: &MachineProfile,
        k: usize,
    ) -> Result<Vec<Self>, String> {
        p.validate()?;
        if k == 0 {
            return Err("positive k required".into());
        }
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
        let mut best = Vec::new();
        for sequence in sequences {
            let Some(planned) = program.layout(&sequence, &output, &mut cache, p, k) else {
                continue;
            };
            best.extend(planned);
        }
        best.sort_by_key(|v| (v.0, v.1));
        if best.is_empty() {
            return Err("no contraction order reaches the output".into());
        }
        let mut plans = Vec::new();
        for (_, _, steps) in best.into_iter().take(k) {
            program.steps = steps;
            let mut names: BTreeSet<String> =
                program.inputs.iter().map(|t| t.name.clone()).collect();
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
            plans.push(program.clone());
        }
        Ok(plans)
    }

    fn step_cost(
        &self,
        key: StepKey,
        p: &MachineProfile,
        cache: &mut HashMap<StepKey, u128>,
    ) -> u128 {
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
        let cost = self.rank(&shape, p, 1, 0.).remove(0).schedule.cost;
        cache.insert(key, cost);
        cost
    }

    fn layout(
        &self,
        sequence: &[(usize, usize, u64)],
        output: &Tensor,
        cache: &mut HashMap<StepKey, u128>,
        p: &MachineProfile,
        limit: usize,
    ) -> Option<Vec<RankedLayout>> {
        let n = self.inputs.len();
        let mut layouts: Vec<Vec<usize>> = sequence
            .iter()
            .map(|&(_, _, keep)| {
                (0..self.axes.len())
                    .filter(|a| keep & 1 << a != 0)
                    .collect()
            })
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
                .map(|(&(l, r, _), out)| self.step_cost((axes(l), axes(r), out.clone()), p, cache))
                .fold(0u128, u128::saturating_add)
        };
        let mut cost = total(&layouts, cache);
        let mut ranked = vec![(cost, layouts.clone())];
        for _ in 0..2 {
            for k in 0..layouts.len() - 1 {
                if layouts[k].len() > PERMUTED_AXES {
                    continue;
                }
                for candidate in permutations(&layouts[k]) {
                    let previous = std::mem::replace(&mut layouts[k], candidate);
                    let trial = total(&layouts, cache);
                    let pos = ranked.partition_point(|(c, _)| *c <= trial);
                    if pos < limit && !ranked.iter().any(|(_, seen)| seen == &layouts) {
                        ranked.insert(pos, (trial, layouts.clone()));
                        ranked.truncate(limit);
                    }
                    if trial < cost {
                        cost = trial;
                    } else {
                        layouts[k] = previous;
                    }
                }
            }
        }
        Some(
            ranked
                .into_iter()
                .map(|(cost, layouts)| {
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
                    (
                        cost.saturating_add(
                            (scratch.saturating_sub(p.scratch_spill_threshold) as f64
                                * p.scratch_spill_weight)
                                .round() as u128,
                        ),
                        scratch,
                        steps,
                    )
                })
                .collect(),
        )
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
