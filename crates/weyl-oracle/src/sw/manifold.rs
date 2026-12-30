//! The manifold-local form of the check, for clusters the dense reference cannot hold:
//! more than 20 bits of fermion occupations and spin weights, or boson modes (an
//! infinite Fock space).
//!
//! `H₀` must be diagonal in the occupation basis. For a seed state `s` of energy `E`,
//! let `D` be the `H₀ = E` states that `V` connects to `s` within `order` steps, closed
//! under the same rule, and `W` the states within `order − 1` steps of `D`. Through
//! `t^order` the spectrum of `H` continuing `D` is the spectrum of Bloch's effective
//! operator `H_B = E + Σ_m t^m P₀ V Ω_{m−1}` on `D`, with the wave operator
//! `Ω₀ = P₀`, `Ω_n = Q₀/(E − H₀) (V Ω_{n−1} − Σ_{a=1}^{n−1} Ω_a P₀ V Ω_{n−1−a})`, which
//! lives in `W`: no truncation enters. `H_eff` must map `D` to itself and satisfy
//! `Tr H_eff|_D^k = Tr H_B^k` through `t^order`.
//!
//! Bosons use the unnormalised basis `|n) = (a†)^n |0⟩`, in which `a† |n) = |n+1)` and
//! `a |n) = n |n−1)`: every matrix element is rational, and the similarity to the
//! normalised basis leaves traces unchanged. Spins use `|j) = (S⁻)^j |S⟩` likewise.
//!
//! Seeds are the vacuum (no fermion or boson, every spin at its top weight) and, for every term of `H₀`, `V` and `H_eff`, the state holding
//! exactly the quanta the term removes, in order of total occupation. Coverage is the
//! set of manifolds checked; a manifold above the size caps is reported, not guessed.

use std::collections::{BTreeSet, HashMap};

use weyl_num::Rational;
use weyl_sir::{EffectiveHamiltonian, FermiSwModel, FermiTerm};

use super::{
    MAX_POWER, Matrix, SwSpectrumReport, act, add, fail, matmul, mod_inv_u64, mul, pow, residue,
    spin_step,
};
use crate::{OracleCounterexample, Verdict};

/// Largest degenerate manifold `D` multiplied out.
const MAX_MANIFOLD: usize = 256;
/// Largest working space `W` of the wave operator.
const MAX_WORK: usize = 1 << 13;
/// Manifolds checked per call.
const MAX_MANIFOLDS: usize = 48;

/// A basis state: fermion occupations as bits, boson occupation numbers, and for every
/// spin the number `j = S − m` of lowerings from its top weight.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct State {
    f: u64,
    b: Box<[u16]>,
    s: Box<[u16]>,
}

impl State {
    fn occupation(&self) -> u32 {
        self.f.count_ones()
            + self
                .b
                .iter()
                .chain(self.s.iter())
                .map(|&n| u32::from(n))
                .sum::<u32>()
    }

    fn describe(&self, model: &FermiSwModel) -> String {
        let mut parts: Vec<String> = (0..64)
            .filter(|m| self.f >> m & 1 == 1)
            .map(|m| {
                model
                    .modes
                    .get(m)
                    .map_or_else(|| format!("#{m}"), ToString::to_string)
            })
            .collect();
        for (m, &n) in self.b.iter().enumerate().filter(|(_, n)| **n > 0) {
            let name = model
                .bose_modes
                .get(m)
                .map_or_else(|| format!("b{m}"), ToString::to_string);
            parts.push(format!("{name}^{n}"));
        }
        for (k, &j) in self.s.iter().enumerate().filter(|(_, j)| **j > 0) {
            let name = model
                .spins
                .get(k)
                .map_or_else(|| format!("s{k}"), |s| s.name.to_string());
            parts.push(format!("{name}↓{j}"));
        }
        if parts.is_empty() {
            "|0⟩".into()
        } else {
            format!("|{}⟩", parts.join(" "))
        }
    }
}

/// The boson multiplicity `Π n (n−1) … (n−a+1)` times the spin ladder elements, kept as
/// its factors so it never overflows.
struct Multiplicity(Vec<u16>);

impl Multiplicity {
    fn residue(&self, p: u64) -> u64 {
        self.0
            .iter()
            .fold(1 % p, |k, &n| mul(k, u64::from(n) % p, p))
    }

    fn rational(&self) -> Rational {
        self.0.iter().fold(Rational::one(), |k, &n| {
            &k * &Rational::from_u64(u64::from(n))
        })
    }
}

/// A term whose image lies outside the representable states: a boson mode or a spin the
/// model does not declare, or an occupation past `u16::MAX`.
#[derive(Debug)]
struct Unrepresentable;

const UNREPRESENTABLE: &str = "a boson occupation past 65535, or an undeclared boson mode or spin";

/// `term |s) = ± k |image)` with `k` the multiplicity; `Ok(None)` if it annihilates `s`
/// or exceeds an explicit boson occupation cutoff in `bose_max_occ`.
fn act_mixed(
    term: &FermiTerm,
    s: &State,
    two_s: &[u16],
    bose_max_occ: &[u16],
) -> Result<Option<(State, bool, Multiplicity)>, Unrepresentable> {
    let mut b = s.b.clone();
    let mut spins = s.s.clone();
    let mut k = Vec::new();
    for f in term.spin.iter().rev() {
        let (j, &spin) = spins
            .get_mut(f.spin as usize)
            .zip(two_s.get(f.spin as usize))
            .ok_or(Unrepresentable)?;
        let Some((image, factors)) = spin_step(f, spin, *j) else {
            return Ok(None);
        };
        *j = image;
        k.extend(factors);
    }
    for bp in &term.bose {
        let n = b.get_mut(bp.mode as usize).ok_or(Unrepresentable)?;
        let cap = bose_max_occ.get(bp.mode as usize).copied().unwrap_or(0);
        if *n < bp.annihilate || (cap > 0 && *n > cap) {
            return Ok(None);
        }
        k.extend((0..bp.annihilate).map(|j| *n - j));
        *n = (*n - bp.annihilate)
            .checked_add(bp.create)
            .ok_or(Unrepresentable)?;
        if cap > 0 && *n > cap {
            return Ok(None);
        }
    }
    let Some((f, negative)) = act(term, s.f) else {
        return Ok(None);
    };
    Ok(Some((State { f, b, s: spins }, negative, Multiplicity(k))))
}

/// The energy of a basis state under a diagonal `H₀`; `None` when `H₀` is not diagonal or
/// names an undeclared boson mode or spin. A diagonal term leaves every occupation
/// unchanged, so it never leaves the representable states.
fn energy_fn<'a>(
    h0: &'a [FermiTerm],
    bose_modes: usize,
    two_s: &'a [u16],
    bose_max_occ: &'a [u16],
) -> Option<impl Fn(&State) -> Rational + 'a> {
    let diagonal = |t: &FermiTerm| {
        let mut c = t.create.clone();
        let mut a = t.annihilate.clone();
        c.sort_unstable();
        a.sort_unstable();
        t.coeff.im.is_zero()
            && c == a
            && t.bose
                .iter()
                .all(|bp| bp.create == bp.annihilate && (bp.mode as usize) < bose_modes)
            && t.spin
                .iter()
                .all(|f| f.shift == 0 && (f.spin as usize) < two_s.len())
    };
    h0.iter().all(diagonal).then_some(move |s: &State| {
        let mut e = Rational::zero();
        for t in h0 {
            if let Ok(Some((_, negative, k))) = act_mixed(t, s, two_s, bose_max_occ) {
                let x = &t.coeff.re * &k.rational();
                e = if negative { &e - &x } else { &e + &x };
            }
        }
        e
    })
}

/// The states within `depth` steps of `from` under `terms`; `Ok(None)` above `cap`.
fn reach(
    model: &FermiSwModel,
    terms: &[&FermiTerm],
    two_s: &[u16],
    from: &BTreeSet<State>,
    depth: usize,
    cap: usize,
) -> Result<Option<BTreeSet<State>>, Unrepresentable> {
    let mut seen = from.clone();
    let mut frontier: Vec<State> = from.iter().cloned().collect();
    for _ in 0..depth {
        let mut next = Vec::new();
        for s in &frontier {
            for t in terms {
                let Some((image, _, _)) = act_mixed(t, s, two_s, &model.bose_max_occ)? else {
                    continue;
                };
                if model.is_physical(|k| image.s[k] == 0) && seen.insert(image.clone()) {
                    if seen.len() > cap {
                        return Ok(None);
                    }
                    next.push(image);
                }
            }
        }
        frontier = next;
    }
    Ok(Some(seen))
}

/// `D` and `W` for a seed, or the reason the manifold is too large.
fn manifold(
    model: &FermiSwModel,
    v: &[&FermiTerm],
    two_s: &[u16],
    energy: &dyn Fn(&State) -> Rational,
    seed: &State,
    order: usize,
) -> Result<(Vec<State>, Vec<State>), String> {
    let e = energy(seed);
    let mut d: BTreeSet<State> = std::iter::once(seed.clone()).collect();
    loop {
        let around = reach(model, v, two_s, &d, order, MAX_WORK * 4)
            .map_err(|_| UNREPRESENTABLE.to_string())?
            .ok_or_else(|| format!("more than {} states within {order} steps", MAX_WORK * 4))?;
        let grown: BTreeSet<State> = around.into_iter().filter(|s| energy(s) == e).collect();
        if grown.len() > MAX_MANIFOLD {
            return Err(format!("degenerate manifold above {MAX_MANIFOLD} states"));
        }
        if grown.len() == d.len() {
            break;
        }
        d = grown;
    }
    let w = reach(model, v, two_s, &d, order.saturating_sub(1), MAX_WORK)
        .map_err(|_| UNREPRESENTABLE.to_string())?
        .ok_or_else(|| format!("wave-operator space above {MAX_WORK} states"))?;
    let rest: Vec<State> = w.into_iter().filter(|s| !d.contains(s)).collect();
    Ok((d.into_iter().collect(), rest))
}

fn coefficient(t: &FermiTerm, p: u64, i_unit: u64) -> Option<u64> {
    Some(add(
        residue(&t.coeff.re, p)?,
        mul(residue(&t.coeff.im, p)?, i_unit, p),
        p,
    ))
}

pub(super) fn series_mul(
    a: &[Matrix],
    b: &[Matrix],
    n: usize,
    order: usize,
    p: u64,
) -> Vec<Matrix> {
    let mut out = vec![vec![0u64; n * n]; order + 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate().take(order + 1 - i) {
            let prod = matmul(x, y, n, p);
            for (slot, z) in out[i + j].iter_mut().zip(&prod) {
                *slot = add(*slot, *z, p);
            }
        }
    }
    out
}

pub(super) fn bloch_series(
    nd: usize,
    identity_e: Matrix,
    inv: &[u64],
    order: usize,
    p: u64,
    max_degree: usize,
    apply_v: impl Fn(usize, &[Vec<u64>]) -> Vec<Vec<u64>>,
) -> Vec<Matrix> {
    let n_w = nd + inv.len();
    let mut omegas: Vec<Vec<Vec<u64>>> = vec![
        (0..nd)
            .map(|c| (0..n_w).map(|r| u64::from(r == c)).collect())
            .collect(),
    ];
    let mut bloch: Vec<Matrix> = vec![identity_e];
    for n in 1..=order {
        let mut x = vec![vec![0; n_w]; nd];
        for degree in 1..=n.min(max_degree) {
            let contribution = apply_v(degree, &omegas[n - degree]);
            for (slot, y) in x
                .iter_mut()
                .flatten()
                .zip(contribution.into_iter().flatten())
            {
                *slot = add(*slot, y, p);
            }
        }
        let h: Matrix = (0..nd * nd).map(|i| x[i % nd][i / nd]).collect();
        bloch.push(h);
        if n == order {
            break;
        }
        for a in 1..n {
            let hb = &bloch[n - a];
            for (col, xc) in x.iter_mut().enumerate() {
                for k in 0..nd {
                    let coeff = hb[k * nd + col];
                    if coeff == 0 {
                        continue;
                    }
                    for (slot, &o) in xc.iter_mut().zip(&omegas[a][k]) {
                        if o != 0 {
                            *slot = add(*slot, p - mul(o, coeff, p), p);
                        }
                    }
                }
            }
        }
        for xc in &mut x {
            xc[..nd].fill(0);
            for (slot, y) in xc[nd..].iter_mut().zip(inv) {
                *slot = mul(*slot, *y, p);
            }
        }
        omegas.push(x);
    }

    bloch
}

pub(super) fn trace(m: &Matrix, n: usize, p: u64) -> u64 {
    (0..n).fold(0, |t, i| add(t, m[i * n + i], p))
}

/// What one manifold check found.
enum Outcome {
    Agree,
    Fail(Verdict),
    BadPrime,
    /// A term maps a state of the manifold outside the representable Fock states.
    Unrepresentable,
}

struct Context<'a> {
    two_s: &'a [u16],
    model: &'a FermiSwModel,
    effective: &'a EffectiveHamiltonian,
    var_perm: &'a [usize],
    rays: &'a [Vec<u64>],
    order: usize,
}

#[allow(clippy::too_many_lines)]
fn check_one(
    cx: &Context<'_>,
    energy: &dyn Fn(&State) -> Rational,
    d: &[State],
    rest: &[State],
    p: u64,
    i_unit: u64,
    report: &mut SwSpectrumReport,
) -> Outcome {
    let name = cx.effective.name.as_str();
    let order = cx.order;
    let nd = d.len();
    let all: Vec<&State> = d.iter().chain(rest).collect();
    let index: HashMap<&State, usize> = all.iter().enumerate().map(|(i, s)| (*s, i)).collect();
    let e = energy(&d[0]);
    let Some(e_p) = residue(&e, p) else {
        return Outcome::BadPrime;
    };
    // 1/(E − E_w) on Q₀.
    let mut inv = Vec::with_capacity(rest.len());
    for s in rest {
        let Some(x) = residue(&(&e - &energy(s)), p) else {
            return Outcome::BadPrime;
        };
        let Some(y) = mod_inv_u64(x, p) else {
            return Outcome::BadPrime;
        };
        inv.push(y);
    }
    // Sparse matrices of each V_j on W, columns by source.
    let mut v_cols: Vec<Vec<Vec<(usize, u64)>>> = Vec::new();
    let mut exponents = Vec::new();
    for (exponent, terms) in super::perturbation_terms(cx.model) {
        exponents.push(exponent);
        let mut cols = vec![Vec::new(); all.len()];
        let mut leaked = HashMap::new();
        for t in terms {
            let Some(c) = coefficient(t, p, i_unit) else {
                return Outcome::BadPrime;
            };
            for (col, s) in all.iter().enumerate() {
                let Ok(image) = act_mixed(t, s, cx.two_s, &cx.model.bose_max_occ) else {
                    return Outcome::Unrepresentable;
                };
                let Some((image, negative, k)) = image else {
                    continue;
                };
                let Some(&row) = index.get(&image) else {
                    if !cx.model.is_physical(|k| image.s[k] == 0) {
                        let x = mul(c, k.residue(p), p);
                        let slot = leaked.entry((col, image)).or_insert(0);
                        *slot = add(*slot, if negative { (p - x) % p } else { x }, p);
                    }
                    continue;
                };
                let x = mul(c, k.residue(p), p);
                cols[col].push((row, if negative { (p - x) % p } else { x }));
            }
        }
        if let Some(((col, _), _)) = leaked.into_iter().filter(|(_, x)| *x != 0).min() {
            return Outcome::Fail(fail(
                name,
                "a perturbation leaves the physical encoding".into(),
                None,
                OracleCounterexample::SwBlockViolation {
                    violation: "perturbation_leaves_block".into(),
                    monomial: None,
                    order: None,
                    block_dim: nd,
                    state_bits: Some(all[col].describe(cx.model)),
                    prime: p,
                },
            ));
        }
        v_cols.push(cols);
    }
    // Each coefficient of H_eff on D.
    let mut eff: Vec<(usize, Vec<u8>, Matrix)> = Vec::new();
    for (exponent, terms) in &cx.effective.terms {
        let degree: usize = exponent.iter().map(|k| usize::from(*k)).sum();
        let mut m = vec![0u64; nd * nd];
        // Amplitudes leaving D, summed over the terms of the coefficient before judging.
        let mut outside: HashMap<(usize, State), u64> = HashMap::new();
        for t in terms {
            let Some(c) = coefficient(t, p, i_unit) else {
                return Outcome::BadPrime;
            };
            for (col, s) in d.iter().enumerate() {
                let Ok(image) = act_mixed(t, s, cx.two_s, &cx.model.bose_max_occ) else {
                    return Outcome::Unrepresentable;
                };
                let Some((image, negative, k)) = image else {
                    continue;
                };
                let x = mul(c, k.residue(p), p);
                let x = if negative { (p - x) % p } else { x };
                match index.get(&image) {
                    Some(&row) if row < nd => m[row * nd + col] = add(m[row * nd + col], x, p),
                    _ => {
                        let slot = outside.entry((col, image)).or_insert(0);
                        *slot = add(*slot, x, p);
                    }
                }
            }
        }
        if let Some(((col, image), _)) = outside.into_iter().filter(|(_, x)| *x != 0).min() {
            let s = &d[col];
            let monomial = cx.effective.format_monomial(exponent);
            let (violation, why) = if !cx.model.is_physical(|k| image.s[k] == 0) {
                ("effective_leaves_block", "leaves the physical encoding")
            } else if energy(&image) == e {
                (
                    "effective_leaves_block",
                    "couples states that H does not connect at this order",
                )
            } else {
                ("non_commuting_h0", "does not commute with H₀")
            };
            return Outcome::Fail(fail(
                name,
                format!(
                    "the coefficient of {monomial} {why}: it maps {} to {}",
                    s.describe(cx.model),
                    image.describe(cx.model)
                ),
                Some(degree as u32),
                OracleCounterexample::SwBlockViolation {
                    violation: violation.to_string(),
                    monomial: Some(monomial),
                    order: Some(degree as u32),
                    block_dim: nd,
                    state_bits: Some(s.describe(cx.model)),
                    prime: p,
                },
            ));
        }
        report.comparisons += 1;
        eff.push((degree, exponent.clone(), m));
    }
    let n_w = all.len();
    let identity_e: Matrix = (0..nd * nd)
        .map(|i| if i % (nd + 1) == 0 { e_p } else { 0 })
        .collect();
    for ray in cx.rays {
        // V Ω for Ω stored column-major: omega[col][row], rows over W.
        let weights: Vec<_> = exponents
            .iter()
            .map(|e| super::ray_term(e, ray, p))
            .collect();
        let max_degree = weights.iter().map(|w| w.0).max().unwrap_or(0);
        let apply_v = |degree: usize, omega: &[Vec<u64>]| -> Vec<Vec<u64>> {
            omega
                .iter()
                .map(|column| {
                    let mut out = vec![0u64; n_w];
                    for (src, &x) in column.iter().enumerate().filter(|(_, x)| **x != 0) {
                        for (j, cols) in v_cols.iter().enumerate() {
                            let (k, r) = weights[j];
                            if k != degree || r == 0 {
                                continue;
                            }
                            let xr = mul(x, r, p);
                            for &(row, c) in &cols[src] {
                                out[row] = add(out[row], mul(xr, c, p), p);
                            }
                        }
                    }
                    out
                })
                .collect()
        };
        let bloch = bloch_series(nd, identity_e.clone(), &inv, order, p, max_degree, apply_v);
        let mut dressed = vec![vec![0u64; nd * nd]; order + 1];
        dressed[0] = identity_e.clone();
        for (degree, exponent, m) in &eff {
            if *degree > order {
                continue;
            }
            let weight = exponent
                .iter()
                .zip(cx.var_perm)
                .fold(1u64, |acc, (k, &pos)| {
                    mul(acc, pow(ray[pos] % p, u64::from(*k), p), p)
                });
            for (slot, x) in dressed[*degree].iter_mut().zip(m) {
                *slot = add(*slot, mul(*x, weight, p), p);
            }
        }
        if let Some(verdict) =
            (super::SplittingCheck { name, ray, p }).compare(&bloch, &dressed, nd, report)
        {
            return Outcome::Fail(verdict);
        }
        let (mut pb, mut pd) = (bloch.clone(), dressed.clone());
        for power in 1..=MAX_POWER.min(nd as u32 + 1) {
            for deg in 0..=order {
                report.comparisons += 1;
                let (lhs, rhs) = (trace(&pb[deg], nd, p), trace(&pd[deg], nd, p));
                if lhs != rhs {
                    return Outcome::Fail(fail(
                        name,
                        format!(
                            "Tr H^{power} and Tr H_eff^{power} differ at order {deg} on the H₀ manifold of dimension {nd} at energy {e} through {}: the effective Hamiltonian is not unitarily equivalent to H at that order",
                            d[0].describe(cx.model)
                        ),
                        Some(deg as u32),
                        OracleCounterexample::SwTraceMismatch {
                            weight_word: "1".into(),
                            power,
                            order: deg as u32,
                            block_dim: nd,
                            ray: ray.clone(),
                            prime: p,
                            bare_trace_mod_p: lhs,
                            dressed_trace_mod_p: rhs,
                        },
                    ));
                }
            }
            pb = series_mul(&pb, &bloch, nd, order, p);
            pd = series_mul(&pd, &dressed, nd, order, p);
        }
    }
    Outcome::Agree
}

/// The manifold-local check; the caller has validated the parameters and chosen rays and
/// primes.
pub(super) fn check_manifolds(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
    var_perm: &[usize],
    rays: &[Vec<u64>],
    primes: &[(u64, u64)],
    report: &mut SwSpectrumReport,
) -> Verdict {
    let nb = model.bose_modes.len();
    let two_s: Vec<u16> = model.spins.iter().map(|s| s.two_s).collect();
    let two_s = two_s.as_slice();
    let Some(energy) = energy_fn(&model.h0, nb, two_s, &model.bose_max_occ) else {
        return Verdict::Inconclusive {cause:crate::InconclusiveCause::ManifoldDimension,
            reason: "H₀ is not diagonal in the occupation basis, so the manifold-local check does not apply".into(),
        };
    };
    let order = (effective.order as usize).max(1);
    let v: Vec<&FermiTerm> = super::perturbation_terms(model)
        .flat_map(|(_, terms)| terms)
        .collect();
    let mut initial = vec![0u16; two_s.len()];
    for (&first, &d) in &model.physical {
        let bits = d.next_power_of_two().trailing_zeros().max(1);
        initial[first as usize..(first + bits) as usize].fill(1);
    }
    let removed = |t: &FermiTerm| -> Option<State> {
        let mut b = vec![0u16; nb];
        for bp in &t.bose {
            *b.get_mut(bp.mode as usize)? = bp.annihilate;
        }
        let f = t
            .annihilate
            .iter()
            .try_fold(0u64, |f, &m| (m < 64).then(|| f | 1 << m))?;
        let mut s = initial.clone();
        for sp in &t.spin {
            let top = i32::from(*two_s.get(sp.spin as usize)?);
            *s.get_mut(sp.spin as usize)? = u16::try_from((top - i32::from(sp.m2)) / 2).ok()?;
        }
        Some(State {
            f,
            b: b.into(),
            s: s.into(),
        })
    };
    let mut seeds: BTreeSet<(u32, State)> = BTreeSet::new();
    let vacuum = State {
        f: 0,
        b: vec![0u16; nb].into(),
        s: initial.clone().into(),
    };
    seeds.insert((0, vacuum));
    let effective_terms = effective.terms.iter().flat_map(|(_, terms)| terms);
    for t in model
        .h0
        .iter()
        .chain(v.iter().copied())
        .chain(effective_terms)
    {
        if let Some(s) = removed(t).filter(|s| {
            model.is_physical(|k| s.s[k] == 0)
                && s.b.iter().enumerate().all(|(m, &occ)| {
                    let cap = model.bose_max_occ.get(m).copied().unwrap_or(0);
                    cap == 0 || occ <= cap
                })
        }) {
            seeds.insert((s.occupation(), s));
        }
    }
    let cx = Context {
        two_s,
        model,
        effective,
        var_perm,
        rays,
        order,
    };
    let energy: &dyn Fn(&State) -> Rational = &energy;
    let mut covered: BTreeSet<State> = BTreeSet::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut checked = 0usize;
    let mut unseeded = 0usize;
    for (_, seed) in &seeds {
        if covered.contains(seed) {
            continue;
        }
        if checked >= MAX_MANIFOLDS {
            unseeded += 1;
            continue;
        }
        let (d, rest) = match manifold(model, &v, two_s, energy, seed, order) {
            Ok(x) => x,
            Err(why) => {
                skipped.push(format!("{}: {why}", seed.describe(model)));
                continue;
            }
        };
        let mut agreed = false;
        let mut unrepresentable = false;
        for &(p, i_unit) in primes {
            match check_one(&cx, energy, &d, &rest, p, i_unit, report) {
                Outcome::Agree => agreed = true,
                Outcome::BadPrime => {}
                Outcome::Unrepresentable => {
                    unrepresentable = true;
                    break;
                }
                Outcome::Fail(verdict) => return verdict,
            }
        }
        if unrepresentable {
            skipped.push(format!("{}: {UNREPRESENTABLE}", seed.describe(model)));
            continue;
        }
        if !agreed {
            skipped.push(format!(
                "{}: an energy denominator vanishes at every prime",
                seed.describe(model)
            ));
            continue;
        }
        checked += 1;
        report.blocks += 1;
        report.largest_block = report.largest_block.max(d.len());
        covered.extend(d);
    }
    report.manifolds_skipped = skipped.len() + unseeded;
    if checked == 0 {
        return Verdict::Inconclusive {
            cause: crate::InconclusiveCause::ManifoldDimension,
            reason: format!(
                "no seeded H₀ manifold fits the manifold-local check ({}{})",
                skipped
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; "),
                if skipped.len() > 3 {
                    format!("; {} more", skipped.len() - 3)
                } else {
                    String::new()
                }
            ),
        };
    }
    if !skipped.is_empty() || unseeded > 0 {
        let more = skipped.len().saturating_sub(3);
        let mut why: Vec<String> = skipped.into_iter().take(3).collect();
        if more > 0 {
            why.push(format!("{more} more"));
        }
        if unseeded > 0 {
            why.push(format!(
                "{unseeded} seed(s) beyond the first {MAX_MANIFOLDS} manifolds"
            ));
        }
        return Verdict::Inconclusive {
            cause: crate::InconclusiveCause::ManifoldDimension,
            reason: format!(
                "{checked} seeded H₀ manifold(s) agree; not checked: {}",
                why.join("; ")
            ),
        };
    }
    Verdict::Pass
}

#[cfg(test)]
mod tests {
    use weyl_sir::BosePower;

    use super::*;

    fn boson_term(mode: u32, create: u16, annihilate: u16) -> FermiTerm {
        FermiTerm {
            coeff: weyl_canonical::CRational::new(Rational::one(), Rational::zero()),
            create: Vec::new(),
            annihilate: Vec::new(),
            bose: vec![BosePower {
                mode,
                create,
                annihilate,
            }],
            spin: Vec::new(),
        }
    }

    #[test]
    fn multiplicities_past_u64_stay_exact_and_overflow_is_not_annihilation() {
        // a^25 |30) = 30!/5! |5), about 2·10³⁰.
        let s = State {
            f: 0,
            b: vec![30u16].into(),
            s: Box::default(),
        };
        let (image, negative, k) = act_mixed(&boson_term(0, 0, 25), &s, &[], &[])
            .unwrap()
            .unwrap();
        assert_eq!((image.b[0], negative), (5, false));
        let exact = (6..=30u64).fold(Rational::one(), |acc, n| &acc * &Rational::from_u64(n));
        assert_eq!(k.rational(), exact);
        let p = 1_000_000_007u64;
        let by_hand = (6..=30u64).fold(1u64, |acc, n| acc * n % p);
        assert_eq!(k.residue(p), by_hand);
        // Too few quanta annihilate; an occupation past u16 or an undeclared mode is an
        // error, never a silent zero.
        assert!(
            act_mixed(&boson_term(0, 0, 31), &s, &[], &[])
                .unwrap()
                .is_none()
        );
        assert!(act_mixed(&boson_term(0, u16::MAX, 0), &s, &[], &[]).is_err());
        assert!(act_mixed(&boson_term(1, 1, 0), &s, &[], &[]).is_err());
    }
}
