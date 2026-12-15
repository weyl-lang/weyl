use anyhow::{Result, ensure};
use weyl_tir::gpu::{GpuArtifact, GpuPlan, Launch};
pub fn lower(plan: GpuPlan) -> Result<GpuArtifact> {
    build(plan, None)
}
pub fn replay(saved: &GpuArtifact) -> Result<GpuArtifact> {
    build(saved.plan.clone(), Some(saved))
}
fn build(plan: GpuPlan, saved: Option<&GpuArtifact>) -> Result<GpuArtifact> {
    crate::schedule::validate(&plan)?;
    let p = &plan.program;
    let shapes = p.shapes().map_err(anyhow::Error::msg)?;
    let mut launches = Vec::new();
    for (i, (shape, s)) in shapes.iter().zip(&plan.schedules).enumerate() {
        let step = &p.steps[i];
        let mut batch = vec![];
        let mut left_free = vec![];
        let mut right_free = vec![];
        for &a in &shape.output.axes {
            match (shape.left.axes.contains(&a), shape.right.axes.contains(&a)) {
                (true, true) => batch.push(a),
                (true, false) => left_free.push(a),
                _ => right_free.push(a),
            }
        }
        let left_strides = p.strides(&shape.left.axes);
        let right_strides = p.strides(&shape.right.axes);
        let cols = shape.output.axes.last().map_or(1, |&a| p.axes[a].dimension);
        let rows = shape.output_len / cols;
        let blocks = rows.div_ceil(s.block_m as usize) * cols.div_ceil(s.block_n as usize);
        let left = p.elements(&shape.left.axes).map_err(anyhow::Error::msg)?;
        let right = p.elements(&shape.right.axes).map_err(anyhow::Error::msg)?;
        ensure!(
            [left, right, shape.output_len, shape.reduction_len, blocks]
                .into_iter()
                .all(|v| v <= i32::MAX as usize - 1024),
            "TileLang indexing exceeds signed 32-bit range"
        );
        if s.fuse_next {
            continue;
        }
        let mut arguments = vec![step.left, step.right, p.inputs.len() + i];
        let mut operations = 2. * shape.output_len as f64 * shape.reduction_len as f64;
        let mut traffic = left + right + shape.output_len;
        let fused_input = if i > 0 && plan.schedules[i - 1].fuse_next {
            let producer = &p.steps[i - 1];
            let side = usize::from(step.right == p.inputs.len() + i - 1);
            arguments.splice(side..=side, [producer.left, producer.right]);
            let source = &shapes[i - 1];
            traffic -= source.output_len;
            traffic += p.elements(&source.left.axes).map_err(anyhow::Error::msg)?
                + p.elements(&source.right.axes).map_err(anyhow::Error::msg)?;
            operations *= 1. + source.reduction_len as f64;
            Some(side)
        } else {
            None
        };
        let contiguous = shape.output.axes.last().map_or([true, true], |&a| {
            [left_strides[a] == 1, right_strides[a] == 1]
        });
        let launch = Launch {
            worker: 0,
            transfers: vec![],
            sector: None,
            entry: format!("weyl_step_{i}_kernel"),
            grid: [blocks as u32, 1, 1],
            block: [s.threads, 1, 1],
            dynamic_shared_bytes: if s.reduction == weyl_tir::gpu::Reduction::TensorCore {
                2 * (s.block_m + s.block_n) * s.block_k
            } else {
                0
            },
            step: i,
            fused_input,
            arguments,
            batch,
            left_free,
            right_free,
            reduction: shape.reduction.clone(),
            left_strides,
            right_strides,
            tile_utilization: shape.output_len as f64
                / (blocks as f64 * s.block_m as f64 * s.block_n as f64),
            arithmetic_intensity: operations / (8. * traffic as f64),
            contiguous,
        };
        if let Some(symmetry) = &plan.symmetry {
            let sectors = symmetry.blocks(p).map_err(anyhow::Error::msg)?;
            ensure!(!sectors.is_empty(), "no common charge sector to contract");
            for (j, sector) in sectors.into_iter().enumerate() {
                let [m, k, n] = sector.extent;
                let count = m.div_ceil(s.block_m as usize) * n.div_ceil(s.block_n as usize);
                launches.push(Launch {
                    entry: format!("weyl_step_{j}_kernel"),
                    grid: [count as u32, 1, 1],
                    tile_utilization: (m * n) as f64
                        / (count as f64 * s.block_m as f64 * s.block_n as f64),
                    arithmetic_intensity: 2. * m as f64 * k as f64 * n as f64
                        / (8. * (m * k + k * n + m * n) as f64),
                    sector: Some(sector),
                    ..launch.clone()
                });
            }
        } else {
            launches.push(launch);
        }
    }
    let layout = crate::placement::assign(&plan, &shapes, &mut launches, saved)?;
    Ok(GpuArtifact {
        plan,
        launches,
        layout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_tir::{
        gpu::{GpuProfile, GpuRequest},
        tensor::TensorProgram,
    };

    #[test]
    fn batched_contraction_plan_preserves_strides_and_reuses_dead_storage() -> Result<()> {
        let program: TensorProgram = serde_json::from_value(serde_json::json!({
            "name":"batched",
            "axes":[{"name":"b","dimension":2},{"name":"i","dimension":3},
                    {"name":"k","dimension":5},{"name":"l","dimension":7},{"name":"j","dimension":11}],
            "inputs":[{"name":"A","axes":[2,0,1,3]},{"name":"B","axes":[0,3,4,2]},
                      {"name":"x","axes":[1]},{"name":"y","axes":[4]}],
            "steps":[{"left":0,"right":1,"output":{"name":"C","axes":[4,0,1]}},
                     {"left":4,"right":2,"output":{"name":"D","axes":[4,0]}},
                     {"left":5,"right":3,"output":{"name":"E","axes":[0]}}]
        }))?;
        let profile = GpuProfile {
            target: Default::default(),
            memory_bytes: 1 << 30,
            device: 0,
            architecture: "sm_80".into(),
            warp_size: 32,
            max_threads: 1024,
            shared_bytes: 49152,
            registers: 65536,
            multiprocessors: 1,
            bandwidth_gb_s: 0.,
        };
        let mut request = GpuRequest::default();
        request.tensor_plan.tensor_steps = Some(serde_json::from_value(serde_json::json!([
            {"left":0,"right":2,"output":{"name":"Ax","axes":[0,2,3]}},
            {"left":1,"right":3,"output":{"name":"By","axes":[0,2,3]}},
            {"left":4,"right":5,"output":{"name":"E","axes":[0]}}
        ]))?);
        assert!(crate::schedule::resolve(&program, &request, profile.clone(), vec![]).is_err());
        request.precision = weyl_tir::gpu::PrecisionPolicy::Bounded {
            compute: weyl_tir::gpu::Compute::FP64,
            max_abs_error: 1e-6,
        };
        let changed = lower(crate::schedule::resolve(
            &program,
            &request,
            profile.clone(),
            vec![],
        )?)?;
        let restored = replay(&changed)?;
        assert_eq!(restored.plan.source(), &program);
        assert!(
            restored
                .plan
                .error_bound(&[1.; 4])
                .map_err(anyhow::Error::msg)?
                > 0.
        );
        let plan = crate::schedule::resolve(&program, &GpuRequest::default(), profile, vec![])?;
        let a = lower(plan)?;
        let first = &a.launches[0];
        assert_eq!(first.batch, [0]);
        assert_eq!(first.reduction, [2, 3]);
        assert_eq!(first.left_strides, [21, 7, 42, 1, 0]);
        assert_eq!(first.right_strides, [385, 0, 1, 55, 5]);
        assert_eq!(first.grid, [6, 1, 1]);
        assert_eq!(a.layout.arenas[0].offsets[4], a.layout.arenas[0].offsets[6]);
        assert_eq!(a.layout.elements, a.layout.input_len + 66 + 22);
        let decoded: GpuArtifact = serde_json::from_slice(&serde_json::to_vec(&a)?)?;
        assert_eq!(
            crate::codegen::generate(&a)?,
            crate::codegen::generate(&lower(decoded.plan)?)?
        );
        Ok(())
    }

    #[test]
    fn plaquette_placement_accounts_for_link_cost_and_device_capacity() -> Result<()> {
        let p = weyl_tir::tensor::PepsPlaquette {
            horizontal: 3,
            vertical: 5,
            physical: 2,
        }
        .program()
        .map_err(anyhow::Error::msg)?;
        let device = |device, memory_bytes| GpuProfile {
            device,
            memory_bytes,
            target: weyl_tir::gpu::GpuTarget::Rocm,
            architecture: "gfx942".into(),
            warp_size: 64,
            max_threads: 1024,
            shared_bytes: 65536,
            registers: 65536,
            multiprocessors: 40,
            bandwidth_gb_s: 100.,
        };
        let place = |bytes, rate, step_devices| {
            let request = GpuRequest {
                target: weyl_tir::gpu::GpuTarget::Rocm,
                step_devices,
                peers: vec![1],
                transfer_gb_s: Some(rate),
                ..Default::default()
            };
            lower(crate::schedule::resolve(
                &p,
                &request,
                device(0, bytes),
                vec![device(1, bytes)],
            )?)
        };
        let distributed = place(170 * 8, 1., vec![])?;
        assert_eq!(distributed.layout.arenas.len(), 2);
        assert!(distributed.layout.arenas.iter().all(|a| a.elements <= 170));
        let restored = replay(&distributed)?;
        assert_eq!(
            serde_json::to_value(&restored)?,
            serde_json::to_value(&distributed)?
        );
        let join = &distributed.launches[2];
        assert_eq!(join.transfers.len(), 1);
        let transfer = &join.transfers[0];
        assert_ne!(transfer.from, join.worker);
        assert_eq!(transfer.elements, 36);
        assert_eq!(place(4096, 1., vec![])?.layout.arenas.len(), 1);
        assert_eq!(place(4096, 32., vec![])?.layout.arenas.len(), 2);
        let pinned = replay(&place(170 * 8, 1., vec![None, Some(0), Some(0)])?)?;
        let devices: Vec<_> = pinned
            .launches
            .iter()
            .map(|l| pinned.layout.arenas[l.worker].device)
            .collect();
        assert_eq!(devices, [1, 0, 0]);
        assert_eq!(pinned.launches[2].transfers.len(), 1);
        Ok(())
    }
}
