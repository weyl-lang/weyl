use crate::tensor::{TensorPlan, TensorProgram};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "lowercase")]
pub enum GpuTarget {
    #[default]
    Cuda,
    Rocm,
}
impl GpuTarget {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Cuda => "ptx",
            Self::Rocm => "hsaco",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct GpuProfile {
    pub target: GpuTarget,
    pub memory_bytes: usize,
    pub device: i32,
    pub architecture: String,
    pub warp_size: u32,
    pub max_threads: u32,
    pub shared_bytes: u32,
    pub registers: u32,
    pub multiprocessors: u32,
    pub bandwidth_gb_s: f64,
}

mod sectors;
pub use sectors::{Block, Sector, Symmetry};
mod precision;
pub use precision::{Compute, LowPrecision, PrecisionPolicy};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
pub enum Reduction {
    #[default]
    Serial,
    TensorCore,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
pub enum SharedLayout {
    #[default]
    None,
    Swizzled,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct GpuSchedule {
    pub fuse_next: bool,
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub threads: u32,
    pub pipeline_stages: u32,
    pub vector_width: u32,
    pub shared_layout: SharedLayout,
    pub reduction: Reduction,
}
impl Default for GpuSchedule {
    fn default() -> Self {
        Self {
            fuse_next: false,
            block_m: 4,
            block_n: 32,
            block_k: 8,
            threads: 128,
            pipeline_stages: 1,
            vector_width: 1,
            shared_layout: SharedLayout::None,
            reduction: Reduction::Serial,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Default)]
#[serde(default, deny_unknown_fields)]
pub struct GpuRequest {
    pub step_devices: Vec<Option<i32>>,
    pub peers: Vec<i32>,
    pub transfer_gb_s: Option<f64>,
    pub target: GpuTarget,
    pub symmetry: Option<Symmetry>,
    pub device: i32,
    pub precision: PrecisionPolicy,
    pub tensor_plan: TensorPlan,
    pub schedules: Vec<GpuSchedule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPlan {
    pub step_devices: Vec<Option<i32>>,
    pub reference: Option<TensorProgram>,
    pub peers: Vec<GpuProfile>,
    pub transfer_gb_s: Option<f64>,
    pub symmetry: Option<Symmetry>,
    pub profile: GpuProfile,
    pub precision: PrecisionPolicy,
    pub program: TensorProgram,
    pub schedules: Vec<GpuSchedule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transfer {
    pub operand: usize,
    pub from: usize,
    pub elements: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Launch {
    pub worker: usize,
    pub transfers: Vec<Transfer>,
    pub sector: Option<Block>,
    pub entry: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
    pub step: usize,
    pub fused_input: Option<usize>,
    pub arguments: Vec<usize>,
    pub batch: Vec<usize>,
    pub left_free: Vec<usize>,
    pub right_free: Vec<usize>,
    pub reduction: Vec<usize>,
    pub left_strides: Vec<usize>,
    pub right_strides: Vec<usize>,
    pub tile_utilization: f64,
    pub arithmetic_intensity: f64,
    pub contiguous: [bool; 2],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arena {
    pub device: i32,
    pub offsets: Vec<Option<usize>>,
    pub elements: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layout {
    pub arenas: Vec<Arena>,
    pub input_len: usize,
    pub output_len: usize,
    pub elements: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuArtifact {
    pub plan: GpuPlan,
    pub launches: Vec<Launch>,
    pub layout: Layout,
}
