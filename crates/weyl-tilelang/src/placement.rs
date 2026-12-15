use anyhow::{Context, Result, ensure};
use weyl_tir::{
    gpu::{Arena, GpuPlan, Launch, Layout, Transfer},
    tensor::StepShape,
};

#[derive(Clone)]
struct Worker {
    arena: Arena,
    slots: Vec<(usize, usize, usize)>,
    ready: f64,
}
impl Worker {
    fn reserve(&mut self, operand: usize, size: usize, start: usize, end: usize) -> Result<()> {
        if self.arena.offsets[operand].is_some() {
            return Ok(());
        }
        let offset = if let Some((offset, _, until)) = self
            .slots
            .iter_mut()
            .filter(|(_, cap, until)| *cap >= size && *until < start)
            .min_by_key(|(_, cap, _)| *cap)
        {
            *until = end;
            *offset
        } else {
            let offset = self.arena.elements;
            self.arena.elements = offset
                .checked_add(size)
                .context("device workspace overflow")?;
            self.slots.push((offset, size, end));
            offset
        };
        self.arena.offsets[operand] = Some(offset);
        Ok(())
    }
}

#[derive(Clone)]
struct Placement {
    workers: Vec<Worker>,
    owner: Vec<Option<usize>>,
    assignments: Vec<(usize, Vec<Transfer>)>,
    host_ready: f64,
    finish: f64,
}

pub fn assign(
    plan: &GpuPlan,
    shapes: &[StepShape],
    launches: &mut [Launch],
    saved: Option<&weyl_tir::gpu::GpuArtifact>,
) -> Result<Layout> {
    if let Some(saved) = saved {
        ensure!(
            saved.launches.len() == launches.len(),
            "saved placement has a different launch count"
        );
    }
    let p = &plan.program;
    let inputs = p.inputs.len();
    let input_len = p.input_len().map_err(anyhow::Error::msg)?;
    let mut sizes = p
        .inputs
        .iter()
        .map(|t| p.elements(&t.axes))
        .collect::<Result<Vec<_>, _>>()
        .map_err(anyhow::Error::msg)?;
    sizes.extend(shapes.iter().map(|s| s.output_len));
    let profiles: Vec<_> = std::iter::once(&plan.profile).chain(&plan.peers).collect();
    let mut workers: Vec<_> = profiles
        .iter()
        .map(|profile| Worker {
            arena: Arena {
                device: profile.device,
                elements: 0,
                offsets: vec![None; sizes.len()],
            },
            slots: vec![],
            ready: 0.,
        })
        .collect();
    let mut last = vec![0; sizes.len()];
    for (index, launch) in launches.iter().enumerate() {
        for &id in &launch.arguments {
            last[id] = index;
        }
    }
    if workers.len() == 1 {
        for (i, &size) in sizes[..inputs].iter().enumerate() {
            workers[0].reserve(i, size, 0, usize::MAX)?;
        }
    }
    let mut frontier = vec![Placement {
        workers,
        owner: vec![None; sizes.len()],
        assignments: Vec::with_capacity(launches.len()),
        host_ready: 0.,
        finish: 0.,
    }];
    for (index, launch) in launches.iter().enumerate() {
        let (&out, args) = launch
            .arguments
            .split_last()
            .context("kernel lacks output")?;
        let pin = |i| plan.step_devices.get(i).copied().flatten();
        let required =
            pin(launch.step).or_else(|| launch.fused_input.and_then(|_| pin(launch.step - 1)));
        let replay_device = saved
            .map(|artifact| {
                artifact
                    .layout
                    .arenas
                    .get(artifact.launches[index].worker)
                    .context("missing device in saved placement")
                    .map(|a| a.device)
            })
            .transpose()?;
        let shape = &shapes[launch.step];
        let products = launch
            .sector
            .as_ref()
            .map_or(shape.output_len as f64 * shape.reduction_len as f64, |b| {
                b.extent.iter().map(|&v| v as f64).product()
            });
        let mut next = Vec::new();
        for state in frontier {
            let owner = state.owner[out];
            let mut choices = profiles
                .iter()
                .enumerate()
                .filter(|(id, profile)| {
                    required.is_none_or(|d| d == profile.device)
                        && replay_device.is_none_or(|d| d == profile.device)
                        && owner.is_none_or(|worker| worker == *id)
                        && launch.block[0] <= profile.max_threads
                        && launch.dynamic_shared_bytes <= profile.shared_bytes
                })
                .peekable();
            let mut parent = Some(state);
            while let Some((id, profile)) = choices.next() {
                let mut candidate = if choices.peek().is_some() {
                    parent.as_ref().unwrap().clone()
                } else {
                    parent.take().unwrap()
                };
                let mut transfers = Vec::new();
                for &operand in args {
                    if candidate.workers[id].arena.offsets[operand].is_some() {
                        continue;
                    }
                    if operand < inputs {
                        candidate.workers[id].reserve(operand, sizes[operand], 0, usize::MAX)?;
                    } else {
                        let from = candidate.owner[operand].context("input has no producer")?;
                        transfers.push(Transfer {
                            operand,
                            from,
                            elements: sizes[operand],
                        });
                        let link_ns = 8. * sizes[operand] as f64
                            / plan.transfer_gb_s.context("missing link bandwidth")?;
                        candidate.host_ready = candidate
                            .host_ready
                            .max(candidate.workers[from].ready)
                            .max(candidate.workers[id].ready)
                            + link_ns;
                        candidate.workers[id].reserve(
                            operand,
                            sizes[operand],
                            index,
                            last[operand],
                        )?;
                    }
                }
                let worker = &mut candidate.workers[id];
                worker.reserve(out, sizes[out], index, last[out])?;
                if worker.arena.elements > profile.memory_bytes / 8 {
                    continue;
                }
                worker.ready = worker.ready.max(candidate.host_ready)
                    + 16. * products / profile.bandwidth_gb_s.max(1.);
                candidate.finish = candidate.finish.max(worker.ready);
                candidate.owner[out] = Some(id);
                candidate.assignments.push((id, transfers));
                next.push(candidate);
            }
        }
        ensure!(
            !next.is_empty(),
            "no feasible device placement for contraction {}",
            launch.step
        );
        next.sort_by(|a, b| a.finish.total_cmp(&b.finish));
        const BEAM_WIDTH: usize = 32;
        if next.len() > BEAM_WIDTH {
            let mut rank = 0;
            next.retain(|path| {
                rank += 1;
                rank <= BEAM_WIDTH
                    || path.workers.iter().filter(|w| w.arena.elements > 0).count() == 1
            });
        }
        frontier = next;
    }
    let Placement {
        workers,
        assignments,
        ..
    } = frontier.into_iter().next().unwrap();
    for (launch, (worker, transfers)) in launches.iter_mut().zip(assignments) {
        launch.worker = worker;
        launch.transfers = transfers;
    }
    let mut remap = vec![0; workers.len()];
    let mut arenas = vec![];
    let mut elements = 0usize;
    for (id, worker) in workers.into_iter().enumerate() {
        if worker.arena.elements == 0 {
            continue;
        }
        remap[id] = arenas.len();
        elements = elements
            .checked_add(worker.arena.elements)
            .context("device workspace overflow")?;
        arenas.push(worker.arena);
    }
    for launch in launches {
        launch.worker = remap[launch.worker];
        for transfer in &mut launch.transfers {
            transfer.from = remap[transfer.from];
        }
    }
    ensure!(
        elements <= isize::MAX as usize / 8,
        "device storage exceeds addressable memory"
    );
    Ok(Layout {
        arenas,
        input_len,
        output_len: *sizes.last().unwrap(),
        elements,
    })
}
