//! The footprint criterion: a check of `H_eff` independent of the trace identities.
//!
//! Every coefficient of `H_eff` at `x^e` is a sum of nested commutators of `e_j` terms
//! of each `V_j` and of `H₀`, interleaved with `ad_{H₀}^{-1}` and the projection onto
//! the block-diagonal part. Parity-even operators on disjoint modes commute, so a nested
//! commutator vanishes unless its pieces chain by overlapping supports; `ad_{H₀}^{-1}`
//! and the projection grow a support only by the `H₀` terms that touch it (a diagonal
//! `H₀` multiplies by a function of the occupations it reads; any other `H₀` stays in the
//! algebra of the `H₀`-connected modes). Hence every monomial of the coefficient acts
//! inside some *footprint*: one of the sets
//!
//! ```text
//! F(e_j = 1) = { N²(supp T) : T a term of V_j },
//! F(e)       = { N²(A ∪ B) : A ∈ F(e′), B ∈ F(e − e′), A ∩ B ≠ ∅ },
//! ```
//!
//! where `N` adds the support of every `H₀` term meeting its argument (closed under
//! repetition when `H₀` is not diagonal). A monomial outside every footprint of its order
//! cannot arise from the expansion, whatever its coefficient: this catches long-range or
//! wrong-order terms that the trace identities, being sums over a block, can miss. Only
//! inclusion-maximal footprints are kept; past [`MAX_FOOTPRINTS`] per order the check is
//! inconclusive rather than approximate.
//!
//! Supports are sets of modes: fermion mode `m` is bit `m`, boson mode `b` bit `64 + b`.

use std::collections::BTreeMap;

use weyl_hir::{EffectiveHamiltonian, FermiSwModel, FermiTerm};

use super::fail;
use crate::{OracleCounterexample, Verdict};

type Mask = u128;

/// Inclusion-maximal footprints kept per parameter exponent.
const MAX_FOOTPRINTS: usize = 4096;

/// What the footprint check covered, for telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FootprintReport {
    /// Monomials of `H_eff` tested against their order's footprints.
    pub monomials: usize,
    /// Inclusion-maximal footprints over all exponents.
    pub footprints: usize,
    /// Modes in the largest footprint.
    pub largest: u32,
}

fn support(t: &FermiTerm) -> Option<Mask> {
    let mut m: Mask = 0;
    for &k in t.create.iter().chain(&t.annihilate) {
        (k < 64).then_some(())?;
        m |= 1 << k;
    }
    for bp in &t.bose {
        (bp.mode < 64).then_some(())?;
        if bp.create != 0 || bp.annihilate != 0 {
            m |= 1 << (64 + bp.mode);
        }
    }
    Some(m)
}

fn describe(mask: Mask, model: &FermiSwModel) -> String {
    let mut names = Vec::new();
    for bit in 0..128u32 {
        if mask >> bit & 1 == 0 {
            continue;
        }
        let (list, k, site) = if bit < 64 {
            (
                &model.modes,
                bit,
                model.geometry.fermion_site.get(bit as usize),
            )
        } else {
            (
                &model.bose_modes,
                bit - 64,
                model.geometry.boson_site.get(bit as usize - 64),
            )
        };
        let name = list
            .get(k as usize)
            .map_or_else(|| format!("#{bit}"), ToString::to_string);
        names.push(match site {
            Some(s) => format!("{name}@{}", s + 1),
            None => name,
        });
    }
    format!("{{{}}}", names.join(", "))
}

/// Keep only inclusion-maximal masks.
fn maximal(mut masks: Vec<Mask>) -> Vec<Mask> {
    masks.sort_unstable();
    masks.dedup();
    if masks.len() >= 512
        && let Some(maxima) = gpu_maximal(&masks)
    {
        return maxima;
    }
    masks.sort_unstable_by_key(|m| std::cmp::Reverse(m.count_ones()));
    let mut out: Vec<Mask> = Vec::new();
    for m in masks {
        if !out.iter().any(|&k| m & k == m) {
            out.push(m);
        }
    }
    out
}

struct FootprintWorkspace {
    lanes: Vec<[u32; 4]>,
    input: weyl_num::device::PersistentBuffer,
    output: weyl_num::device::PersistentBuffer,
    params: weyl_num::device::PersistentBuffer,
    readback: weyl_num::device::ReadbackBuffer,
    bind_group: Option<wgpu::BindGroup>,
    generations: [u64; 3],
}

impl Default for FootprintWorkspace {
    fn default() -> Self {
        use weyl_num::device::{PersistentBuffer, ReadbackBuffer};
        Self {
            lanes: Vec::new(),
            input: PersistentBuffer::storage_read(Some("SW footprint masks")),
            output: PersistentBuffer::storage_rw(Some("SW footprint keep")),
            params: PersistentBuffer::uniform(Some("SW footprint params")),
            readback: ReadbackBuffer::new(Some("SW footprint readback")),
            bind_group: None,
            generations: [0; 3],
        }
    }
}

/// Four 32-bit lanes cover the entire fermion/boson mask on every adapter.
fn gpu_maximal(masks: &[Mask]) -> Option<Vec<Mask>> {
    use std::sync::{Mutex, OnceLock};
    use weyl_num::device::{ComputeDevice, compute_device};
    let ComputeDevice::Gpu { device, queue, .. } = compute_device() else {
        return None;
    };
    static PIPELINE: OnceLock<Option<wgpu::ComputePipeline>> = OnceLock::new();
    static WORKSPACE: OnceLock<Mutex<FootprintWorkspace>> = OnceLock::new();
    let mut workspace = WORKSPACE
        .get_or_init(|| Mutex::new(FootprintWorkspace::default()))
        .lock()
        .ok()?;
    maximal_on(device, queue, &PIPELINE, &mut workspace, masks)
}

fn maximal_on(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cache: &std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    workspace: &mut FootprintWorkspace,
    masks: &[Mask],
) -> Option<Vec<Mask>> {
    use weyl_num::device::{create_compute_pipeline, scoped};
    if masks.is_empty() {
        return Some(Vec::new());
    }
    let count = u32::try_from(masks.len()).ok()?;
    let pipeline = cache
        .get_or_init(|| {
            create_compute_pipeline(
                device,
                Some("SW maximal footprints"),
                include_str!("footprint.wgsl"),
            )
        })
        .as_ref()?;
    workspace.lanes.clear();
    workspace.lanes.extend(
        masks
            .iter()
            .map(|m| std::array::from_fn(|i| (m >> (32 * i)) as u32)),
    );
    workspace
        .input
        .write(device, queue, bytemuck::cast_slice(&workspace.lanes))?;
    let size = (4 * masks.len()) as u64;
    workspace.output.ensure_capacity(device, size)?;
    let params = [count, 0, 0, 0];
    workspace
        .params
        .write(device, queue, bytemuck::bytes_of(&params))?;

    let generations = [
        workspace.input.generation(),
        workspace.output.generation(),
        workspace.params.generation(),
    ];
    if workspace.bind_group.is_none() || workspace.generations != generations {
        let input = workspace.input.buffer()?;
        let output = workspace.output.buffer()?;
        let params = workspace.params.buffer()?;
        let bind = scoped(device, || {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SW maximal footprints"),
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
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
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
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    workspace
        .readback
        .copy_and_read(device, queue, encoder, output, size, |bytes| {
            Some(
                masks
                    .iter()
                    .zip(bytes.as_chunks::<4>().0.iter())
                    .filter_map(|(&m, &v)| (v != [0; 4]).then_some(m))
                    .collect(),
            )
        })
}

/// Exponent vectors `≤ e` componentwise, excluding `0` and `e`.
fn proper_parts(e: &[u8]) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new()];
    for &k in e {
        out = out
            .into_iter()
            .flat_map(|prefix| {
                (0..=k).map(move |j| {
                    let mut p = prefix.clone();
                    p.push(j);
                    p
                })
            })
            .collect();
    }
    out.retain(|p| p.iter().any(|&j| j > 0) && p.as_slice() != e);
    out
}

/// Check every monomial of `effective` against the footprints of its order.
pub fn check_sw_footprint(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> (Verdict, FootprintReport) {
    let mut report = FootprintReport::default();
    let name = effective.name.as_str();
    let inconclusive = |reason: String| Verdict::Inconclusive {
        cause: crate::InconclusiveCause::Unsupported,
        reason,
    };
    let mut h0 = Vec::new();
    for t in &model.h0 {
        let Some(s) = support(t) else {
            return (inconclusive("a mode index beyond 64".into()), report);
        };
        if s != 0 {
            h0.push((s, t));
        }
    }
    let diagonal = h0.iter().all(|(_, t)| {
        let (mut c, mut a) = (t.create.clone(), t.annihilate.clone());
        c.sort_unstable();
        a.sort_unstable();
        c == a && t.bose.iter().all(|bp| bp.create == bp.annihilate)
    });
    let step = |mut s: Mask| -> Mask {
        loop {
            let grown = h0
                .iter()
                .filter(|(m, _)| m & s != 0)
                .fold(s, |acc, (m, _)| acc | m);
            if grown == s || diagonal {
                return grown;
            }
            s = grown;
        }
    };
    let dress = |s: Mask| step(step(s));
    let n_vars = model.perturbations.len();
    let mut base: Vec<Vec<Mask>> = Vec::with_capacity(n_vars);
    for (_, terms) in &model.perturbations {
        let mut masks = Vec::new();
        for t in terms {
            if (t.create.len() + t.annihilate.len()) % 2 == 1 {
                return (
                    inconclusive(
                        "a perturbation term is fermion-odd, so disjoint pieces need not commute"
                            .into(),
                    ),
                    report,
                );
            }
            match support(t) {
                Some(0) => {}
                Some(s) => masks.push(dress(s)),
                None => return (inconclusive("a mode index beyond 64".into()), report),
            }
        }
        base.push(maximal(masks));
    }
    // Exponents in the model's parameter order, as `H_eff` uses them.
    let mut perm = Vec::with_capacity(effective.vars.len());
    for v in &effective.vars {
        let Some(pos) = model.perturbations.iter().position(|(n, _)| n == v) else {
            return (inconclusive(format!("unknown parameter `{v}`")), report);
        };
        perm.push(pos);
    }
    let order = effective.order as usize;
    let mut footprints: BTreeMap<Vec<u8>, Vec<Mask>> = BTreeMap::new();
    // Every exponent of total degree `1..=order`, grouped by degree.
    let mut by_degree: Vec<Vec<Vec<u8>>> = vec![Vec::new(); order + 1];
    let mut all: Vec<Vec<u8>> = vec![Vec::new()];
    for _ in 0..n_vars {
        all = all
            .into_iter()
            .flat_map(|p| {
                let used: usize = p.iter().map(|&k| usize::from(k)).sum();
                (0..=order - used).map(move |k| {
                    let mut q = p.clone();
                    q.push(k as u8);
                    q
                })
            })
            .collect();
    }
    for e in all {
        let d: usize = e.iter().map(|&k| usize::from(k)).sum();
        if d > 0 {
            by_degree[d].push(e);
        }
    }
    for (d, exponents) in by_degree.into_iter().enumerate().skip(1) {
        for e in exponents {
            let masks = if d == 1 {
                let j = e.iter().position(|&k| k == 1).expect("degree one");
                base[j].clone()
            } else {
                let parts = proper_parts(&e);
                let generate = |accept: &mut dyn FnMut(Mask) -> bool| {
                    for part in &parts {
                        let rest: Vec<u8> = e.iter().zip(part).map(|(a, b)| a - b).collect();
                        if part > &rest {
                            continue;
                        }
                        let (Some(a), Some(b)) = (footprints.get(part), footprints.get(&rest))
                        else {
                            continue;
                        };
                        for (i, &x) in a.iter().enumerate() {
                            let start = if part == &rest { i } else { 0 };
                            for &y in &b[start..] {
                                if x & y != 0 && !accept(dress(x | y)) {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                };
                let mut acc = Vec::new();
                let mut sizes = [false; 129];
                let mut replay = false;
                generate(&mut |mask| {
                    sizes[mask.count_ones() as usize] = true;
                    if !replay {
                        acc.push(mask);
                        if acc.len() == 2 * MAX_FOOTPRINTS {
                            acc = maximal(std::mem::take(&mut acc));
                            replay = acc.len() > MAX_FOOTPRINTS;
                        }
                    }
                    true
                });
                if !replay {
                    maximal(acc)
                } else {
                    // A later superset could remove provisional maxima. Revisit in
                    // descending cardinality so every retained mask is final.
                    acc.clear();
                    for bits in (1..=128).rev().filter(|&k| sizes[k as usize]) {
                        if !generate(&mut |m| {
                            if m.count_ones() == bits && !acc.iter().any(|s| s & m == m) {
                                acc.push(m);
                            }
                            acc.len() <= MAX_FOOTPRINTS
                        }) {
                            break;
                        }
                    }
                    acc
                }
            };
            if masks.len() > MAX_FOOTPRINTS {
                let reason = format!(
                    "more than {MAX_FOOTPRINTS} maximal footprints at order {d}; the footprint criterion was not applied"
                );
                return (
                    Verdict::Inconclusive {
                        cause: crate::InconclusiveCause::FootprintLimit,
                        reason,
                    },
                    report,
                );
            }
            report.footprints += masks.len();
            report.largest = report
                .largest
                .max(masks.iter().map(|m| m.count_ones()).max().unwrap_or(0));
            footprints.insert(e, masks);
        }
    }
    let h0_supports: Vec<Mask> = h0.iter().map(|(m, _)| dress(*m)).collect();
    for (exponent, terms) in &effective.terms {
        let degree: usize = exponent.iter().map(|&k| usize::from(k)).sum();
        if degree > order {
            continue;
        }
        let mut e = vec![0u8; n_vars];
        for (k, &pos) in exponent.iter().zip(&perm) {
            e[pos] += k;
        }
        let allowed: &[Mask] = if degree == 0 {
            &h0_supports
        } else {
            footprints.get(&e).map_or(&[], Vec::as_slice)
        };
        for t in terms {
            report.monomials += 1;
            let Some(s) = support(t) else {
                return (inconclusive("a mode index beyond 64".into()), report);
            };
            if s == 0 || allowed.iter().any(|&m| s & m == s) {
                continue;
            }
            let monomial = effective.format_monomial(exponent);
            let operator = t.format_operator(&effective.modes, &effective.bose_modes);
            let message = format!(
                "the term {operator} of the {monomial} coefficient acts on {}, which no chain of {degree} overlapping perturbation terms (with their H₀ dressing) covers: nested commutators of parity-even operators on disjoint modes vanish, so the expansion cannot produce it",
                describe(s, model)
            );
            return (
                fail(
                    name,
                    message,
                    Some(degree as u32),
                    OracleCounterexample::SwBlockViolation {
                        violation: "footprint".to_string(),
                        monomial: Some(monomial),
                        order: Some(degree as u32),
                        block_dim: 0,
                        state_bits: Some(describe(s, model)),
                        prime: 0,
                    },
                ),
                report,
            );
        }
    }
    (Verdict::Pass, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_maxima_matches_mode_containment() {
        let instance = weyl_num::device::compute_instance();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no compute adapter available");
            return;
        };
        let (device, queue, _) =
            pollster::block_on(weyl_num::device::request_compute_device(&adapter)).unwrap();
        let mut masks: Vec<u128> = (0..128).map(|i| 1u128 << i).collect();
        masks.extend([1 | (1 << 63), (1 << 65) | (1 << 127)]);
        masks.sort_unstable();
        let expected: Vec<_> = masks
            .iter()
            .copied()
            .filter(|m| !masks.iter().any(|n| m != n && m & n == *m))
            .collect();
        let cache = Default::default();
        let mut workspace = FootprintWorkspace::default();
        assert_eq!(
            maximal_on(&device, &queue, &cache, &mut workspace, &masks).unwrap(),
            expected
        );
        let gens_after_first = workspace.generations;
        // Smaller second dispatch reuses every buffer and the bind group.
        let smaller = &masks[..64];
        let expected_smaller: Vec<_> = smaller
            .iter()
            .copied()
            .filter(|m| !smaller.iter().any(|n| m != n && m & n == *m))
            .collect();
        assert_eq!(
            maximal_on(&device, &queue, &cache, &mut workspace, smaller).unwrap(),
            expected_smaller
        );
        assert_eq!(workspace.generations, gens_after_first);
        eprintln!(
            "SW footprint shader executed on {}",
            adapter.get_info().name
        );
    }
}
