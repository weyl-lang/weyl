use crate::Err;
use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

/// Pulled-back 't Hooft anomaly `φ*ω ∈ H^{d+1}(G_UV, U(1))` transported along a
/// theory morphism.
///
/// The obstruction status depends on `uv_pullback_class` (which may trivialize even when
/// `ir_class` is nontrivial) and on whether the IR symmetry is emergent; the conclusion's
/// error grade strictly follows `premise_grade` and is never auto-promoted to `Exact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnomalyPullback {
    pub uv_group: SmolStr,
    pub ir_group: SmolStr,
    pub degree: usize,
    pub ir_class: Vec<u32>,
    pub uv_pullback_class: Vec<u32>,
    pub emergent_in_ir: bool,
    pub premise_grade: Err,
}

impl AnomalyPullback {
    /// Whether the pulled-back anomaly obstructs a symmetric gapped unique UV ground state.
    pub fn obstructs_uv_gapped_unique_gs(&self) -> bool {
        !self.emergent_in_ir && self.uv_pullback_class.iter().any(|&c| c != 0)
    }

    /// The grade of the transported obstruction conclusion is determined by its premise.
    pub fn conclusion_grade(&self) -> Err {
        self.premise_grade.clone()
    }
}
