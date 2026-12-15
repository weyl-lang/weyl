use anyhow::Result;
use std::{fs, path::Path};
use weyl_tir::gpu::GpuArtifact;

pub fn publish(output: &Path, artifact: &GpuArtifact, image: &[u8]) -> Result<()> {
    let mut metadata = output.as_os_str().to_owned();
    metadata.push(".json");
    let mut plan = output.as_os_str().to_owned();
    plan.push(".plan.json");
    fs::write(
        metadata,
        serde_json::to_vec_pretty(
            &serde_json::json!({"err":artifact.plan.output_error(),"profile":artifact.plan.profile,"precision":artifact.plan.precision,"layout":artifact.layout,"launches":artifact.launches}),
        )?,
    )?;
    fs::write(plan, serde_json::to_vec_pretty(artifact)?)?;
    fs::write(output, image)?;
    Ok(())
}
