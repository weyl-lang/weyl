//! Batched extraction for roots whose alternatives are fully evaluated Pauli words.
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use super::*;
use weyl_num::device::{
    ComputeDevice, PersistentBuffer, ReadbackBuffer, compute_device, create_compute_pipeline,
    scoped,
};

type Candidate<'a> = (u8, Vec<&'a Factor>);

struct SelectWorkspace {
    data: Vec<u32>,
    input: PersistentBuffer,
    output: PersistentBuffer,
    readback: ReadbackBuffer,
    bind_group: Option<wgpu::BindGroup>,
    generations: [u64; 2],
}

impl Default for SelectWorkspace {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            input: PersistentBuffer::storage_read(Some("Pauli word selection input")),
            output: PersistentBuffer::storage_rw(Some("Pauli word selection output")),
            readback: ReadbackBuffer::new(Some("Pauli word selection readback")),
            bind_group: None,
            generations: [0; 2],
        }
    }
}

fn candidates(g: &EGraph, id: Id) -> Option<Vec<Candidate<'_>>> {
    g.graph[id]
        .nodes
        .iter()
        .map(|node| {
            let (phase, word) = match scale_of(node) {
                Some((k, child)) => {
                    let [word] = g.graph[child].nodes.as_slice() else {
                        return None;
                    };
                    (k, word)
                }
                None => (0, node),
            };
            let ENode::Word(ids) = word else { return None };
            let factors = ids
                .iter()
                .map(|id| match g.graph[*id].nodes.as_slice() {
                    [ENode::Factor(f)] => Some(f),
                    _ => None,
                })
                .collect::<Option<_>>()?;
            Some((phase, factors))
        })
        .collect()
}

pub(super) fn extract(roots: &[(&EGraph, Id)]) -> Option<Vec<Option<Extracted>>> {
    // Amortize dispatch and readback across a batch or a wide root.
    const MIN_ALTERNATIVES: usize = 64;
    let width = |(g, id): &(&EGraph, Id)| g.graph[*id].nodes.len();
    if roots.iter().map(width).filter(|&n| n > 1).sum::<usize>() < MIN_ALTERNATIVES {
        return None;
    }
    let ComputeDevice::Gpu { device, queue, .. } = compute_device() else {
        return None;
    };
    let mut groups = Vec::new();
    let mut slots = Vec::with_capacity(roots.len());
    for &(g, id) in roots {
        slots.push(if g.graph[id].nodes.len() > 1 {
            candidates(g, id).map(|group| {
                groups.push(group);
                groups.len() - 1
            })
        } else {
            None
        });
    }
    if groups.iter().map(Vec::len).sum::<usize>() < MIN_ALTERNATIVES {
        return None;
    }
    static PIPELINE: OnceLock<Option<wgpu::ComputePipeline>> = OnceLock::new();
    static WORKSPACE: OnceLock<Mutex<SelectWorkspace>> = OnceLock::new();
    let pipeline = PIPELINE.get_or_init(|| pipeline(device)).as_ref()?;
    let mut workspace = WORKSPACE
        .get_or_init(|| Mutex::new(SelectWorkspace::default()))
        .lock()
        .ok()?;
    let winners = select(device, queue, pipeline, &mut workspace, &groups)?;
    roots
        .iter()
        .zip(slots)
        .map(|(&(g, id), slot)| {
            let Some(slot) = slot else {
                return Some(g.extract_cpu(id));
            };
            let (phase, word) = groups[slot].get(winners[slot])?;
            Some(Some(Extracted::Word(
                Phase::from_quarter_turns(*phase),
                word.iter().map(|f| (*f).clone()).collect(),
            )))
        })
        .collect()
}

fn pipeline(device: &wgpu::Device) -> Option<wgpu::ComputePipeline> {
    create_compute_pipeline(
        device,
        Some("Pauli word selection"),
        include_str!("select.wgsl"),
    )
}

fn select(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    workspace: &mut SelectWorkspace,
    groups: &[Vec<Candidate<'_>>],
) -> Option<Vec<usize>> {
    if groups.is_empty() {
        return Some(Vec::new());
    }
    // Root offset table, candidate offset tables, then (length, phase, factor ranks).
    let data = &mut workspace.data;
    data.clear();
    data.resize(groups.len() + 1, 0);
    for (i, group) in groups.iter().enumerate() {
        data[i] = u32::try_from(data.len()).ok()?;
        data.resize(data.len() + group.len(), 0);
    }
    data[groups.len()] = u32::try_from(data.len()).ok()?;
    for (i, group) in groups.iter().enumerate() {
        let mut ranks = BTreeMap::new();
        for (_, word) in group {
            for &factor in word {
                ranks.insert(factor, 0u32);
            }
        }
        for (rank, value) in ranks.values_mut().enumerate() {
            *value = rank.try_into().ok()?;
        }
        let start = data[i] as usize;
        for (j, (phase, word)) in group.iter().enumerate() {
            data[start + j] = data.len().try_into().ok()?;
            data.push(word.len().try_into().ok()?);
            data.push(u32::from(*phase));
            data.extend(word.iter().map(|f| ranks[f]));
        }
    }
    let bytes: &[u8] = bytemuck::cast_slice(data);
    workspace.input.write(device, queue, bytes)?;
    let size = (groups.len() * 4) as u64;
    workspace.output.ensure_capacity(device, size)?;

    let generations = [workspace.input.generation(), workspace.output.generation()];
    if workspace.bind_group.is_none() || workspace.generations != generations {
        let input = workspace.input.buffer()?;
        let output = workspace.output.buffer()?;
        let bind = scoped(device, || {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Pauli word selection"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                ],
            }))
        })?;
        workspace.bind_group = Some(bind);
        workspace.generations = generations;
    }

    let bind = workspace.bind_group.as_ref()?;
    let output = workspace.output.buffer()?;
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(groups.len().try_into().ok()?, 1, 1);
    }
    workspace
        .readback
        .copy_and_read(device, queue, encoder, output, size, |mapped| {
            mapped
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&v| u32::from_le_bytes(v).checked_sub(1).map(|n| n as usize))
                .collect()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_matches_cpu_extraction_for_batched_roots() {
        // Software Vulkan can execute the same shader on CPU-only build machines.
        if wgpu::Instance::enabled_backend_features().is_empty() {
            return;
        }
        let instance = weyl_num::device::compute_instance();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No compute adapter available for shader execution");
            return;
        };
        let (device, queue, _) =
            pollster::block_on(weyl_num::device::request_compute_device(&adapter)).unwrap();
        let factor = |site, axis| Factor {
            site: (CellOffset::new(site, 0), SmolStr::new("h")),
            axis,
        };
        let mut g = EGraph::new();
        let xy = g.add_word(&[factor(0, PauliAxis::X), factor(0, PauliAxis::Y)]);
        let identity = g.add_word(&[factor(4, PauliAxis::X), factor(4, PauliAxis::X)]);
        // A root wider than one workgroup, with equal-length distinct permutations.
        let factors: Vec<_> = (0..67).map(|i| factor(i, PauliAxis::Z)).collect();
        let wide = g.add_word(&factors);
        g.saturate(Limits::default());
        let mut rotated = factors;
        for _ in 1..rotated.len() {
            rotated.rotate_left(1);
            let alternative = g.add_word(&rotated);
            g.graph.union(wide, alternative);
        }
        g.graph.rebuild();
        let roots = [xy, wide, identity];
        let groups: Vec<_> = roots
            .iter()
            .map(|&id| candidates(&g, id).unwrap())
            .collect();
        let pipeline = pipeline(&device).expect("compile word selection shader");
        let mut workspace = SelectWorkspace::default();
        let winners =
            select(&device, &queue, &pipeline, &mut workspace, &groups).expect("read GPU winners");
        for ((group, winner), id) in groups.iter().zip(winners).zip(roots) {
            let (phase, factors) = &group[winner];
            let selected = Extracted::Word(
                Phase::from_quarter_turns(*phase),
                factors.iter().map(|f| (*f).clone()).collect(),
            );
            assert_eq!(Some(selected), g.extract_cpu(id));
        }
        let gens_after_first = workspace.generations;
        // Smaller second dispatch reuses persistent buffers and bind group.
        let second = select(&device, &queue, &pipeline, &mut workspace, &groups[..2])
            .expect("read second GPU winners");
        assert_eq!(second.len(), 2);
        assert_eq!(workspace.generations, gens_after_first);
        eprintln!("Shader executed on {}", device.adapter_info().name);
    }
}
