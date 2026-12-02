//! Solver-facing affine SDP evaluation with numerical PSD diagnostics.

use crate::{FfiError, Kernels};
use serde::Serialize;
use weyl_tir::{TirKernel, sdp::ObjectiveSense};

#[derive(Debug, Serialize)]
pub struct EvaluatedBlock {
    pub name: String,
    pub dimension: usize,
    pub matrix: Vec<f64>,
    pub eigenvalues: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct SdpEvaluation {
    pub objective: f64,
    pub sense: ObjectiveSense,
    pub blocks: Vec<EvaluatedBlock>,
    /// The source program's error tag, retained through numerical evaluation.
    pub source_error: weyl_types::Err,
}

fn error(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "sdp",
        message: message.into(),
    }
}

pub(crate) fn evaluate_output(
    kernel: &TirKernel,
    output: Vec<f64>,
    backend: &str,
) -> Result<SdpEvaluation, FfiError> {
    let TirKernel::AffineMap(map) = kernel else {
        return Err(error("an SDP affine kernel is required"));
    };
    map.validate().map_err(error)?;
    let layout = map
        .sdp
        .as_ref()
        .ok_or_else(|| error("kernel has no SDP block layout"))?;
    if output.len() != map.outputs.len() || output.iter().any(|x| !x.is_finite()) {
        return Err(error("SDP output has the wrong length or nonfinite values"));
    }
    let solver = crate::dense::solver(backend)?;
    let blocks = layout
        .blocks
        .iter()
        .map(|block| {
            let matrix =
                output[block.offset..block.offset + block.dimension * block.dimension].to_vec();
            let eigenvalues = solver.eigenvalues(block.dimension, &matrix)?;
            Ok(EvaluatedBlock {
                name: block.name.clone(),
                dimension: block.dimension,
                matrix,
                eigenvalues,
            })
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    Ok(SdpEvaluation {
        objective: output[0],
        sense: layout.sense,
        blocks,
        source_error: map.err.clone(),
    })
}

impl Kernels {
    pub fn sdp(
        &self,
        index: usize,
        input: &[f64],
        backend: &str,
    ) -> Result<SdpEvaluation, FfiError> {
        if input.iter().any(|x| !x.is_finite()) {
            return Err(error("SDP variables must be finite"));
        }
        evaluate_output(self.get(index)?, self.apply(index, input)?, backend)
    }
}

#[cfg(feature = "native")]
impl crate::native::NativeKernels {
    pub fn sdp(
        &self,
        index: usize,
        input: &[f64],
        backend: &str,
    ) -> Result<SdpEvaluation, FfiError> {
        if input.iter().any(|x| !x.is_finite()) {
            return Err(error("SDP variables must be finite"));
        }
        evaluate_output(
            &self.export(index)?.kernel,
            self.call(index, input)?,
            backend,
        )
    }
}
