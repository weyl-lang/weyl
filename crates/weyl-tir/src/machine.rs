use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct MachineProfile {
    pub target: String,
    pub vector_width: usize,
    pub accumulators: usize,
    pub lane_tiles: Vec<usize>,
    pub row_tiles: Vec<usize>,
    pub fma: f64,
    pub contiguous_load: f64,
    pub strided_load: f64,
    pub broadcast: f64,
    pub store: f64,
    pub add_latency: f64,
    pub tile_overhead: f64,
    pub scratch_spill_threshold: usize,
    pub scratch_spill_weight: f64,
}

impl Default for MachineProfile {
    fn default() -> Self {
        Self {
            target: std::env::consts::ARCH.into(),
            vector_width: 2,
            accumulators: 12,
            lane_tiles: vec![1, 2, 4, 6, 8],
            row_tiles: vec![1, 2, 3, 4],
            fma: Self::FMA_SLOTS,
            contiguous_load: 1.,
            strided_load: 1.,
            broadcast: 1.,
            store: 1.,
            add_latency: Self::LATENCY_SLOTS,
            tile_overhead: Self::TILE_SLOTS,
            scratch_spill_threshold: 32768,
            scratch_spill_weight: 0.,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ScheduleFeatures {
    pub fma: f64,
    pub contiguous_load: f64,
    pub strided_load: f64,
    pub broadcast: f64,
    pub stores: f64,
    pub add_latency: f64,
    pub tile_overhead: f64,
    pub scratch_penalty: f64,
}
impl ScheduleFeatures {
    fn values(&self) -> [f64; 8] {
        [
            self.fma,
            self.contiguous_load,
            self.strided_load,
            self.broadcast,
            self.stores,
            self.add_latency,
            self.tile_overhead,
            self.scratch_penalty,
        ]
    }
    pub fn accumulate(&mut self, other: &Self) {
        self.fma += other.fma;
        self.contiguous_load += other.contiguous_load;
        self.strided_load += other.strided_load;
        self.broadcast += other.broadcast;
        self.stores += other.stores;
        self.add_latency += other.add_latency;
        self.tile_overhead += other.tile_overhead;
        self.scratch_penalty += other.scratch_penalty;
    }
    pub fn weighted(&self, p: &MachineProfile) -> Self {
        Self {
            fma: self.fma * p.fma,
            contiguous_load: self.contiguous_load * p.contiguous_load,
            strided_load: self.strided_load * p.strided_load,
            broadcast: self.broadcast * p.broadcast,
            stores: self.stores * p.store,
            add_latency: self.add_latency * p.add_latency,
            tile_overhead: self.tile_overhead * p.tile_overhead,
            scratch_penalty: self.scratch_penalty * p.scratch_spill_weight,
        }
    }
    pub fn predict(&self, p: &MachineProfile) -> f64 {
        self.weighted(p).values().iter().sum()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationSample {
    pub features: ScheduleFeatures,
    pub execution_ns: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub profile: MachineProfile,
    pub before_mape: f64,
    pub after_mape: f64,
    pub residuals: Vec<f64>,
}
impl MachineProfile {
    pub(crate) const FMA_SLOTS: f64 = 2.;
    pub(crate) const LATENCY_SLOTS: f64 = 16.;
    pub(crate) const TILE_SLOTS: f64 = 8.;
    fn weights(&self) -> [f64; 8] {
        [
            self.fma,
            self.contiguous_load,
            self.strided_load,
            self.broadcast,
            self.store,
            self.add_latency,
            self.tile_overhead,
            self.scratch_spill_weight,
        ]
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.target.is_empty()
            || self.vector_width == 0
            || self.accumulators == 0
            || [&self.lane_tiles, &self.row_tiles]
                .iter()
                .any(|v| v.len() > 64 || !v.contains(&1) || v.iter().any(|n| !(1..=64).contains(n)))
            || self.weights().iter().any(|w| !w.is_finite() || *w < 0.)
        {
            return Err("invalid machine profile".into());
        }
        Ok(())
    }
    pub fn calibrate(&self, samples: &[CalibrationSample]) -> Result<CalibrationReport, String> {
        self.validate()?;
        if samples.is_empty()
            || samples
                .iter()
                .any(|s| !s.execution_ns.is_finite() || s.execution_ns <= 0.)
        {
            return Err("positive timings required".into());
        }
        let rows: Vec<_> = samples
            .iter()
            .map(|s| s.features.values().map(|v| v / s.execution_ns))
            .collect();
        let mut weights = self.weights();
        let mut residuals: Vec<f64> = rows
            .iter()
            .map(|x| x.iter().zip(weights).map(|(a, b)| a * b).sum::<f64>() - 1.)
            .collect();
        let mape = |r: &[f64]| r.iter().map(|x| x.abs()).sum::<f64>() / r.len() as f64;
        let before_mape = mape(&residuals);
        let mut best = (before_mape, weights, residuals.clone());
        for _ in 0..128 {
            for j in 0..8 {
                let norm = rows.iter().map(|x| x[j] * x[j]).sum::<f64>();
                if norm == 0. {
                    continue;
                }
                let gradient = rows
                    .iter()
                    .zip(&residuals)
                    .map(|(x, r)| x[j] * r)
                    .sum::<f64>();
                let delta = (gradient / norm).min(weights[j]);
                weights[j] -= delta;
                for (r, x) in residuals.iter_mut().zip(&rows) {
                    *r -= delta * x[j]
                }
            }
            let error = mape(&residuals);
            if error < best.0 {
                best = (error, weights, residuals.clone())
            }
        }
        let (
            after_mape,
            [
                fma,
                contiguous_load,
                strided_load,
                broadcast,
                store,
                add_latency,
                tile_overhead,
                scratch_spill_weight,
            ],
            residuals,
        ) = best;
        Ok(CalibrationReport {
            profile: Self {
                fma,
                contiguous_load,
                strided_load,
                broadcast,
                store,
                add_latency,
                tile_overhead,
                scratch_spill_weight,
                ..self.clone()
            },
            before_mape,
            after_mape,
            residuals,
        })
    }
}
