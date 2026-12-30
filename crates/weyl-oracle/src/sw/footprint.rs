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
//! Supports are sets of modes: fermion mode `m` is bit `m`, boson mode `b` bit `64 + b`,
//! and the spins take the bits after the fermion modes, or after the boson modes when
//! they do not fit there.

use std::collections::BTreeMap;

use weyl_sir::{EffectiveHamiltonian, FermiSwModel, FermiTerm};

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

/// The bit of spin 0, or `None` when the spins fit neither half of a mask.
fn spin_base(model: &FermiSwModel) -> Option<u32> {
    let (nf, nb, ns) = (model.modes.len(), model.bose_modes.len(), model.spins.len());
    if nf + ns <= 64 {
        Some(nf as u32)
    } else if nb + ns <= 64 {
        Some(64 + nb as u32)
    } else {
        None
    }
}

fn support(t: &FermiTerm, model: &FermiSwModel) -> Option<Mask> {
    let mut m: Mask = 0;
    for f in &t.spin {
        ((f.spin as usize) < model.spins.len()).then_some(())?;
        m |= 1 << (spin_base(model)? + f.spin);
    }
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
    let spins = spin_base(model).map(|base| base..base + model.spins.len() as u32);
    for bit in 0..128u32 {
        if mask >> bit & 1 == 0 {
            continue;
        }
        if let Some(range) = spins.as_ref().filter(|r| r.contains(&bit)) {
            let k = (bit - range.start) as usize;
            let name = model.spins[k].name.to_string();
            names.push(match model.geometry.spin_site.get(k) {
                Some(s) => format!("{name}@{}", s + 1),
                None => name,
            });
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
    masks.sort_unstable_by_key(|m| std::cmp::Reverse(m.count_ones()));
    let mut out: Vec<Mask> = Vec::new();
    for m in masks {
        if !out.iter().any(|&k| m & k == m) {
            out.push(m);
        }
    }
    out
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
    check_sw_footprint_with_budget(model, effective, None)
}

/// Check every monomial of `effective` against the footprints of its order, aborting
/// with [`crate::InconclusiveCause::ResourceLimit`] if `deadline` is reached.
pub fn check_sw_footprint_with_budget(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
    deadline: Option<std::time::Instant>,
) -> (Verdict, FootprintReport) {
    let mut report = FootprintReport::default();
    let budget_exceeded = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let budget_verdict = || Verdict::Inconclusive {
        cause: crate::InconclusiveCause::ResourceLimit,
        reason: "session budget deadline exceeded".into(),
    };
    if budget_exceeded() {
        return (budget_verdict(), report);
    }
    let name = effective.name.as_str();
    let inconclusive = |reason: String| Verdict::Inconclusive {
        cause: crate::InconclusiveCause::Unsupported,
        reason,
    };
    let mut h0 = Vec::new();
    for t in &model.h0 {
        let Some(s) = support(t, model) else {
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
        c == a
            && t.bose.iter().all(|bp| bp.create == bp.annihilate)
            && t.spin.iter().all(|f| f.shift == 0)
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
    let mut base = BTreeMap::<Vec<u8>, Vec<Mask>>::new();
    for (exponent, terms) in super::perturbation_terms(model) {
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
            match support(t, model) {
                Some(0) => {}
                Some(s) => masks.push(dress(s)),
                None => return (inconclusive("a mode index beyond 64".into()), report),
            }
        }
        base.entry(exponent).or_default().extend(masks);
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
            if budget_exceeded() {
                return (budget_verdict(), report);
            }
            let masks = if d == 1 {
                maximal(base.remove(&e).unwrap_or_default())
            } else {
                let parts = proper_parts(&e);
                let generate = |accept: &mut dyn FnMut(Mask) -> bool| -> Option<bool> {
                    if let Some(seeds) = base.get(&e) {
                        for &mask in seeds {
                            if !accept(mask) {
                                return Some(false);
                            }
                        }
                    }
                    for part in &parts {
                        if budget_exceeded() {
                            return None;
                        }
                        let rest: Vec<u8> = e.iter().zip(part).map(|(a, b)| a - b).collect();
                        if part > &rest {
                            continue;
                        }
                        let (Some(a), Some(b)) = (footprints.get(part), footprints.get(&rest))
                        else {
                            continue;
                        };
                        for (i, &x) in a.iter().enumerate() {
                            if i & 63 == 0 && budget_exceeded() {
                                return None;
                            }
                            let start = if part == &rest { i } else { 0 };
                            for &y in &b[start..] {
                                if x & y != 0 && !accept(dress(x | y)) {
                                    return Some(false);
                                }
                            }
                        }
                    }
                    Some(true)
                };
                let mut acc = Vec::new();
                let mut sizes = [false; 129];
                let mut replay = false;
                if generate(&mut |mask| {
                    sizes[mask.count_ones() as usize] = true;
                    if !replay {
                        acc.push(mask);
                        if acc.len() == 2 * MAX_FOOTPRINTS {
                            acc = maximal(std::mem::take(&mut acc));
                            replay = acc.len() > MAX_FOOTPRINTS;
                        }
                    }
                    true
                })
                .is_none()
                {
                    return (budget_verdict(), report);
                }
                if !replay {
                    maximal(acc)
                } else {
                    // A later superset could remove provisional maxima. Revisit in
                    // descending cardinality so every retained mask is final.
                    acc.clear();
                    for bits in (1..=128).rev().filter(|&k| sizes[k as usize]) {
                        match generate(&mut |m| {
                            if m.count_ones() == bits && !acc.iter().any(|s| s & m == m) {
                                acc.push(m);
                            }
                            acc.len() <= MAX_FOOTPRINTS
                        }) {
                            None => return (budget_verdict(), report),
                            Some(false) => break,
                            Some(true) => {}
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
        if budget_exceeded() {
            return (budget_verdict(), report);
        }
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
        for (term_idx, t) in terms.iter().enumerate() {
            if term_idx & 255 == 0 && budget_exceeded() {
                return (budget_verdict(), report);
            }
            report.monomials += 1;
            let Some(s) = support(t, model) else {
                return (inconclusive("a mode index beyond 64".into()), report);
            };
            if s == 0 || allowed.iter().any(|&m| s & m == s) {
                continue;
            }
            let monomial = effective.format_monomial(exponent);
            let operator =
                t.format_operator(&effective.modes, &effective.bose_modes, &effective.spins);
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
