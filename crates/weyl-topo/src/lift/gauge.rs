use super::{Monomial, Presentation, Search, SkipReason, automorphisms};
use crate::{GroupCohomology, NCocycle, twisted_double::TwistedCharacters};
use std::collections::VecDeque;
use weyl_group::FinGroup;

const MAX_AUTOMORPHISMS: usize = 512;
const MAX_H2_CLASSES: usize = 4096;

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

pub struct GaugeWitness<P: Presentation> {
    pub e: Vec<u32>,
    pub step: u64,
    pub eta: Vec<u64>,
    pub action: P::GaugeAction,
}
pub struct GaugeSearch<'a> {
    d: &'a TwistedCharacters,
    h2: Vec<NCocycle>,
    h3: GroupCohomology,
}

/// Representatives of `H²(G, U(1))` in mixed-radix order, the trivial class first.
/// At most `MAX_H2_CLASSES` of them are tried, so for a larger group a lift that needs
/// one of the others is not found and the claim stays open.
fn h2_representatives(group: &FinGroup) -> Result<Vec<NCocycle>, String> {
    let h2 = GroupCohomology::compute(group, 2)?;
    let inv = h2.invariants();
    let mut class = vec![0u32; inv.len()];
    let mut out = Vec::new();
    loop {
        out.push(h2.cocycle(&class));
        if out.len() > MAX_H2_CLASSES {
            break;
        }
        let Some(at) = (0..inv.len()).find(|&k| class[k] + 1 < inv[k]) else {
            break;
        };
        class[..at].fill(0);
        class[at] += 1;
    }
    Ok(out)
}

fn check_coboundary(d: &TwistedCharacters, e: &[u32], eta: &[u64], n: u64, step: u64) -> bool {
    let size = d.group.order as usize;
    let modulus = n * step;
    let omega_scale = n / u64::from(d.omega.den);
    let phase = |a: usize, b: usize, c: usize| -> u64 {
        u64::from(d.omega.values[(a * size + b) * size + c]) * omega_scale
    };
    for g in 0..size {
        if !eta[g].is_multiple_of(modulus) || !eta[g * size].is_multiple_of(modulus) {
            return false;
        }
    }
    for a in 0..size {
        for b in 0..size {
            let ab = d.group.multiply(a as u32, b as u32) as usize;
            for c in 0..size {
                let bc = d.group.multiply(b as u32, c as u32) as usize;
                let lhs =
                    (eta[a * size + b] + eta[ab * size + c] + step * phase(a, b, c)) % modulus;
                let rhs = (step * phase(e[a] as usize, e[b] as usize, e[c] as usize)
                    + eta[b * size + c]
                    + eta[a * size + bc])
                    % modulus;
                if lhs != rhs {
                    return false;
                }
            }
        }
    }
    true
}

/// `η = base + class` over the common denominator, as exponents of a root of unity of
/// order `n · step`.
fn combine_eta(size: usize, base: &NCocycle, class: &NCocycle, n: u64) -> Option<(u64, Vec<u64>)> {
    let den = lcm(u64::from(base.den), u64::from(class.den));
    let step = den / gcd(n, den);
    let modulus = n * step;
    if modulus == 0 || !modulus.is_multiple_of(den) {
        return None;
    }
    let scale_b = modulus / u64::from(base.den);
    let scale_c = modulus / u64::from(class.den);
    let eta = (0..size * size)
        .map(|at| {
            (u64::from(base.values[at]) * scale_b + u64::from(class.values[at]) * scale_c) % modulus
        })
        .collect();
    Some((step, eta))
}

pub(super) fn solve_monomial_action(
    d: &TwistedCharacters,
    table: &Monomial,
    p: &[usize],
    e: &[u32],
    eta: &[u64],
    n: u64,
    step: u64,
) -> Option<(Vec<usize>, Vec<usize>, Vec<u64>)> {
    let size = d.group.order as usize;
    let modulus = n * step;
    let m_i128 = i128::from(modulus);
    let total = table.fluxes.len();
    let mut all_perm = vec![0usize; total];
    let mut all_inv = vec![0usize; total];
    let mut all_scale = vec![0u64; total];

    for (i, &j) in p.iter().enumerate() {
        let dim = table.dims[i] as usize;
        if table.dims[j] as usize != dim {
            return None;
        }
        let off_i = table.offsets[i];
        let off_j = table.offsets[j];
        let target_flux0 = e[table.fluxes[off_i] as usize];
        let mut solved = None;

        'candidate: for m0 in 0..dim {
            if table.fluxes[off_j + m0] != target_flux0 {
                continue;
            }
            let mut perm = vec![usize::MAX; dim];
            let mut inv = vec![usize::MAX; dim];
            let mut scale = vec![0u64; dim];
            let mut queue = VecDeque::new();
            perm[0] = m0;
            inv[m0] = 0;
            scale[0] = 0;
            queue.push_back(0usize);

            while let Some(k) = queue.pop_front() {
                let mk = perm[k];
                let fk = table.fluxes[off_i + k] as usize;
                for t in 0..size {
                    let et = e[t] as usize;
                    let k_next = table.targets[(off_i + k) * size + t];
                    let m_next = table.targets[(off_j + mk) * size + et];
                    let fk_next = table.fluxes[off_i + k_next] as usize;
                    if e[fk_next] != table.fluxes[off_j + m_next] {
                        continue 'candidate;
                    }
                    let chi_j = u64::from(table.chars[(off_j + mk) * size + et]);
                    let chi_i = u64::from(table.chars[(off_i + k) * size + t]);
                    let req = (i128::from(scale[k])
                        + i128::from(step * chi_j)
                        + i128::from(eta[t * size + fk_next])
                        - i128::from(eta[fk * size + t])
                        - i128::from(step * chi_i))
                    .rem_euclid(m_i128) as u64;
                    if perm[k_next] == usize::MAX {
                        if inv[m_next] != usize::MAX {
                            continue 'candidate;
                        }
                        perm[k_next] = m_next;
                        inv[m_next] = k_next;
                        scale[k_next] = req;
                        queue.push_back(k_next);
                    } else if perm[k_next] != m_next || scale[k_next] != req {
                        continue 'candidate;
                    }
                }
            }
            if perm.iter().all(|&x| x != usize::MAX) && inv.iter().all(|&x| x != usize::MAX) {
                solved = Some((perm, inv, scale));
                break;
            }
        }
        let (perm, inv, scale) = solved?;
        all_perm[off_i..off_i + dim].copy_from_slice(&perm);
        all_inv[off_j..off_j + dim].copy_from_slice(&inv);
        all_scale[off_i..off_i + dim].copy_from_slice(&scale);
    }
    Some((all_perm, all_inv, all_scale))
}

impl<'a> GaugeSearch<'a> {
    pub fn new(d: &'a TwistedCharacters) -> Result<Self, String> {
        Ok(Self {
            d,
            h2: h2_representatives(&d.group)?,
            h3: GroupCohomology::compute(&d.group, 3)?,
        })
    }
    pub fn find<P: Presentation>(
        &self,
        table: &P,
        p: &[usize],
    ) -> Result<Search<GaugeWitness<P>>, String> {
        let d = self.d;
        let h3 = &self.h3;
        let h2_cocycles = &self.h2;
        if !super::is_permutation(p, d.n_anyons()) {
            return Ok(Search::Exhausted);
        }
        let rank = d.n_anyons();
        let size = d.group.order as usize;
        let n = u64::from(d.n);
        if p.iter()
            .enumerate()
            .any(|(i, &j)| table.fluxes(i).len() != table.fluxes(j).len())
        {
            return Ok(Search::Exhausted);
        }
        let mut flux_class = vec![vec![false; size]; rank];
        for (i, row) in flux_class.iter_mut().enumerate() {
            for &flux in table.fluxes(i) {
                row[flux as usize] = true;
            }
        }
        let matches = |x: u32, y: u32| -> bool {
            p.iter()
                .enumerate()
                .all(|(i, &j)| flux_class[i][x as usize] == flux_class[j][y as usize])
        };

        let auts = match automorphisms(&d.group, MAX_AUTOMORPHISMS, |x, y, _, _| matches(x, y)) {
            Search::Found(a) => a,
            Search::Exhausted => return Ok(Search::Exhausted),
            Search::Skipped(reason) => return Ok(Search::Skipped(reason)),
        };
        let mut skipped = (h2_cocycles.len() > MAX_H2_CLASSES)
            .then_some(SkipReason::CocycleLimit(MAX_H2_CLASSES));
        for e in auts {
            let is_id = e.iter().enumerate().all(|(i, &x)| x as usize == i);
            // `dη = ω − e^*ω` with the coboundary of `NCocycle::coboundary`, which is the
            // convention of the witness returned by the cohomology solver.
            let base = if is_id {
                NCocycle::trivial(d.group.order, 2)
            } else {
                let pulled = d.omega.pullback(&d.group, &d.group, &e)?;
                if pulled.same_phases(&d.omega) {
                    NCocycle::trivial(d.group.order, 2)
                } else if let Some(w) = h3.equivalence_witness(&d.omega, &pulled)? {
                    w
                } else {
                    continue;
                }
            };
            for (k, c) in h2_cocycles.iter().take(MAX_H2_CLASSES).enumerate() {
                // Adding a 2-cocycle keeps `dη = ω − e^*ω`, so a failure here is an error
                // in the witness or the representative and not a candidate to pass over.
                let (step, eta) = combine_eta(size, &base, c, n)
                    .ok_or_else(|| format!("H² representative {k} has no common root order"))?;
                if !check_coboundary(d, &e, &eta, n, step) {
                    return Err(format!(
                        "automorphism {e:?} with H² representative {k} does not bound ω − e^*ω"
                    ));
                }
                match table.gauge_action(d, p, &e, &eta, step) {
                    Search::Exhausted => {}
                    Search::Skipped(reason) => skipped = Some(reason),
                    Search::Found(action) => {
                        return Ok(Search::Found(GaugeWitness {
                            e,
                            step,
                            eta,
                            action,
                        }));
                    }
                }
            }
        }
        Ok(Search::missing(skipped))
    }
}
