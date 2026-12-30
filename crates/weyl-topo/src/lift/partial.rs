//! Partial Fourier duality of an untwisted double along a split abelian normal subgroup
//! with an invariant nondegenerate symmetric pairing.
use super::{Search, SkipReason};
use crate::{Cocycle, RibbonElement, double::DoubleCharacters};
use weyl_group::FinGroup;
use weyl_num::{Cyclotomic, Rational};

/// The most symmetric matrices tried for the pairing of one subgroup.
const MAX_PAIRINGS: u64 = 1 << 16;

/// The projection of `G = A ⋊ L` onto `L`, and the exponents of the pairing of `A` over the
/// `n`-th roots of unity (zero outside `A × A`).
#[derive(Clone)]
pub struct Splitting {
    pub proj: Vec<u32>,
    pub exponents: Vec<u32>,
    pub n: u32,
    pub kernel: Vec<u32>,
}

impl Splitting {
    fn in_kernel(&self, x: u32) -> bool {
        self.proj[x as usize] == 0
    }

    fn pair(&self, a: u32, b: u32) -> u32 {
        self.exponents[a as usize * self.proj.len() + b as usize]
    }

    fn key(&self, g: &FinGroup, x: u32) -> u32 {
        g.multiply(g.inverse(self.proj[x as usize]), x)
    }

    fn left(&self, g: &FinGroup, x: u32) -> u32 {
        g.multiply(x, g.inverse(self.proj[x as usize]))
    }

    /// The permutation of the simple objects. The character transform has `|A|²` terms for
    /// each occupied cell. `None` if an image is not a listed row.
    pub fn image(&self, d: &DoubleCharacters, chars: &[RibbonElement]) -> Option<Vec<usize>> {
        let g = &d.group;
        let weight = Rational::new_i64(1, self.kernel.len() as i64).ok()?;
        let roots = powers(self.n, &weight);
        chars
            .iter()
            .map(|row| {
                let mut out = RibbonElement::zero(d.n);
                for (x, a, value) in row.terms() {
                    let u = self.left(g, x);
                    let key = self.key(g, source(g, a, u));
                    for &b in &self.kernel {
                        let phase = self.pair(b, g.inverse(u));
                        let grade = g.multiply(b, self.proj[a as usize]);
                        for &t in &self.kernel {
                            let e = (phase + self.pair(key, t)) % self.n;
                            let t = g.multiply(t, self.proj[x as usize]);
                            out.add_term(t, grade, &(value * &roots[e as usize]));
                        }
                    }
                }
                chars.iter().position(|r| *r == out)
            })
            .collect()
    }
}

/// `x` in the presentation of a coset translated by `t`.
fn source(g: &FinGroup, x: u32, t: u32) -> u32 {
    g.conjugate(x, g.inverse(t))
}

fn powers(n: u32, scale: &Rational) -> Vec<Cyclotomic> {
    (0..n)
        .map(|k| Cyclotomic::root(n, i64::from(k)).scale(scale))
        .collect()
}

/// One pairing for every proper abelian normal subgroup that has a complement. Another
/// complement, or another pairing of the same subgroup and complement, differs by an
/// automorphism of the group, which the word search supplies.
pub fn splittings(g: &FinGroup, n: u32) -> (Vec<Splitting>, Option<SkipReason>) {
    let subgroups = g.subgroups();
    let mut skipped = None;
    let found = subgroups
        .iter()
        .filter(|a| {
            a.len() > 1
                && a.len() < g.order as usize
                && a.iter().all(|&x| a.iter().all(|&y| g.commute(x, y)))
                && a.iter()
                    .all(|&x| (0..g.order).all(|t| a.contains(&g.conjugate(x, t))))
        })
        .filter_map(|a| {
            let l = subgroups.iter().find(|l| {
                l.len() * a.len() == g.order as usize
                    && l.iter().all(|&x| x == 0 || !a.contains(&x))
            })?;
            let mut proj = vec![0; g.order as usize];
            for &x in a {
                for &y in l {
                    proj[g.multiply(x, y) as usize] = y;
                }
            }
            Some(Splitting {
                exponents: pairing(g, a, n, &mut skipped)?,
                proj,
                n,
                kernel: a.clone(),
            })
        })
        .collect();
    (found, skipped)
}

/// A nondegenerate symmetric bicharacter of `a` that conjugation by `g` preserves, found
/// among its values on generators.
fn pairing(g: &FinGroup, a: &[u32], n: u32, skipped: &mut Option<SkipReason>) -> Option<Vec<u32>> {
    let size = g.order as usize;
    let mut generators: Vec<u32> = Vec::new();
    while let Some(x) = a
        .iter()
        .copied()
        .filter(|x| !g.subgroup_generated_by(&generators).contains(x))
        .max_by_key(|&x| (g.element_order(x), std::cmp::Reverse(x)))
    {
        generators.push(x);
    }
    let rank = generators.len();
    // Every element as a word in the generators.
    let mut words = vec![None; size];
    words[0] = Some(vec![0u32; rank]);
    let mut queue = vec![0];
    while let Some(x) = queue.pop() {
        for (i, &y) in generators.iter().enumerate() {
            let z = g.multiply(x, y);
            if words[z as usize].is_none() {
                let mut word = words[x as usize].clone()?;
                word[i] += 1;
                words[z as usize] = Some(word);
                queue.push(z);
            }
        }
    }
    let entries: Vec<(usize, usize, u32)> = (0..rank)
        .flat_map(|i| (i..rank).map(move |j| (i, j)))
        .map(|(i, j)| {
            let order = num_order(g, generators[i], generators[j]);
            (i, j, order)
        })
        .collect();
    let count = entries
        .iter()
        .fold(1u64, |c, e| c.saturating_mul(u64::from(e.2)));
    let found = (0..count.min(MAX_PAIRINGS)).find_map(|mut code| {
        let mut matrix = vec![0u32; rank * rank];
        for &(i, j, order) in &entries {
            let value = (code % u64::from(order)) as u32 * (n / order);
            code /= u64::from(order);
            matrix[i * rank + j] = value;
            matrix[j * rank + i] = value;
        }
        let mut table = vec![0u32; size * size];
        for &x in a {
            for &y in a {
                let (u, v) = (words[x as usize].as_ref()?, words[y as usize].as_ref()?);
                let sum = (0..rank * rank)
                    .map(|k| u64::from(u[k / rank]) * u64::from(v[k % rank]) * u64::from(matrix[k]))
                    .sum::<u64>();
                table[x as usize * size + y as usize] = (sum % u64::from(n)) as u32;
            }
        }
        let at = |x: u32, y: u32| table[x as usize * size + y as usize];
        let valid = a
            .iter()
            .all(|&x| x == 0 || a.iter().any(|&y| at(x, y) != 0))
            && a.iter().all(|&x| {
                a.iter().all(|&y| {
                    a.iter()
                        .all(|&z| at(g.multiply(x, y), z) == (at(x, z) + at(y, z)) % n)
                        && (0..g.order)
                            .all(|t| at(g.conjugate(x, t), g.conjugate(y, t)) == at(x, y))
                })
            });
        valid.then_some(table)
    });
    if found.is_none() && count > MAX_PAIRINGS {
        *skipped = Some(SkipReason::PairingLimit(MAX_PAIRINGS));
    }
    found
}

/// The number of values a bicharacter can take on two elements.
fn num_order(g: &FinGroup, x: u32, y: u32) -> u32 {
    let (mut a, mut b) = (g.element_order(x), g.element_order(y));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A boundary algebra in its channel basis. Every structure constant is a power of the
/// `n`-th root of unity.
struct Channels<'a> {
    group: &'a FinGroup,
    n: u32,
    cells: Basis,
    /// Exponents of the cocycle, indexed by group elements.
    cocycle: Vec<u32>,
    code: Vec<usize>,
}

type Vector = Vec<Cyclotomic>;

impl<'a> Channels<'a> {
    /// `None` if the cocycle needs roots of unity outside `ℚ(ζ_n)`.
    fn new(group: &'a FinGroup, n: u32, h: &[u32], psi: &Cocycle) -> Option<Self> {
        let size = group.order as usize;
        let mut cocycle = vec![0; size * size];
        for (i, &x) in h.iter().enumerate() {
            for (j, &y) in h.iter().enumerate() {
                let e = u64::from(n) * u64::from(psi.value(i as u32, j as u32));
                if !e.is_multiple_of(u64::from(psi.den)) {
                    return None;
                }
                cocycle[x as usize * size + y as usize] =
                    (e / u64::from(psi.den) % u64::from(n)) as u32;
            }
        }
        let cells = basis(group, h);
        let mut code = vec![0; size * size];
        for (i, &(a, t)) in cells.iter().enumerate() {
            for &u in h {
                let b = group.conjugate(a, u);
                code[b as usize * size + group.multiply(u, t) as usize] = i;
            }
        }
        Some(Self {
            group,
            n,
            cells,
            cocycle,
            code,
        })
    }

    fn omega(&self, x: u32, y: u32) -> u32 {
        self.cocycle[x as usize * self.group.order as usize + y as usize]
    }

    fn degree(&self, i: usize) -> u32 {
        let (x, g) = self.cells[i];
        source(self.group, x, g)
    }

    /// The channel at a subgroup element and a group element, with its phase.
    fn reduce(&self, x: u32, t: u32) -> (usize, u32) {
        let g = self.group;
        let i = self.code[x as usize * g.order as usize + t as usize];
        let u = g.multiply(t, g.inverse(self.cells[i].1));
        let phase = self.omega(x, u) + self.n - self.omega(u, source(g, x, u));
        (i, phase % self.n)
    }

    fn translate(&self, i: usize, t: u32) -> (usize, u32) {
        let (x, g) = self.cells[i];
        self.reduce(x, self.group.multiply(g, t))
    }

    fn zero(&self) -> Vector {
        vec![Cyclotomic::zero(self.n); self.cells.len()]
    }
}

/// The transform of a boundary algebra: its operations on the vectors of `channels`.
struct Dual<'a> {
    split: &'a Splitting,
    channels: &'a Channels<'a>,
    roots: Vec<Cyclotomic>,
    weighted: Vec<Cyclotomic>,
}

impl Dual<'_> {
    fn act(&self, t: u32, v: &Vector) -> Vector {
        let (s, c) = (self.split, self.channels);
        let mut out = c.zero();
        for (i, value) in v.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
            let (j, phase) = c.translate(i, s.proj[t as usize]);
            let e = s.pair(s.key(c.group, c.degree(i)), s.left(c.group, t));
            out[j] = &out[j] + &(value * &self.roots[((phase + e) % c.n) as usize]);
        }
        out
    }

    fn grade(&self, b: u32, v: &Vector) -> Vector {
        let (s, c) = (self.split, self.channels);
        let mut out = c.zero();
        for (i, value) in v.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
            if s.proj[c.degree(i) as usize] != s.proj[b as usize] {
                continue;
            }
            for &t in &s.kernel {
                let (j, phase) = c.translate(i, t);
                let e = s.pair(s.left(c.group, b), c.group.inverse(t));
                out[j] = &out[j] + &(value * &self.weighted[((phase + e) % c.n) as usize]);
            }
        }
        out
    }

    fn multiply(&self, v: &Vector, w: &Vector) -> Vector {
        let (s, c) = (self.split, self.channels);
        let mut out = c.zero();
        for (i, a) in v.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
            let key = s.key(c.group, c.degree(i));
            for (j, b) in w.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
                let (k, phase) = c.translate(j, key);
                let ((x, g), (y, h)) = (c.cells[i], c.cells[k]);
                if g != h {
                    continue;
                }
                let l =
                    c.code[c.group.multiply(x, y) as usize * c.group.order as usize + g as usize];
                let e = (phase + c.omega(x, y)) % c.n;
                out[l] = &out[l] + &(&(a * b) * &self.roots[e as usize]);
            }
        }
        out
    }

    /// The minimal idempotents of the new degree-one functions. They are supported on one
    /// coset of `HA`, and are given there by a trivialization of the cocycle on the radical
    /// of `H ∩ A`. `visit` returns `true` to stop.
    fn idempotents(&self, h: &[u32], visit: &mut impl FnMut(Vector) -> bool) -> Option<()> {
        let (s, c) = (self.split, self.channels);
        let g = c.group;
        let common: Vec<u32> = h.iter().copied().filter(|&x| s.in_kernel(x)).collect();
        let radical: Vec<u32> = common
            .iter()
            .copied()
            .filter(|&x| common.iter().all(|&y| c.omega(x, y) == c.omega(y, x)))
            .collect();
        let weight = Rational::new_i64(1, radical.len() as i64).ok()?;
        let roots = powers(c.n, &weight);
        let delta: Vec<u64> = c.cocycle.iter().map(|&e| u64::from(e)).collect();
        let mut seen = vec![false; g.order as usize];
        for t in 0..g.order {
            if seen[t as usize] {
                continue;
            }
            for &x in h {
                for &a in &s.kernel {
                    seen[g.multiply(g.multiply(x, t), a) as usize] = true;
                }
            }
            let done = gauges(g, &radical, u64::from(c.n), &delta, &mut |rho| {
                let mut e = c.zero();
                for &x in &radical {
                    for &a in &s.kernel {
                        let (i, phase) = c.reduce(x, g.multiply(t, a));
                        let k = (rho[x as usize] + u64::from(phase)) % u64::from(c.n);
                        // The translates repeat; each channel keeps its one value.
                        e[i] = roots[k as usize].clone();
                    }
                }
                visit(e)
            });
            if done {
                return Some(());
            }
        }
        None
    }
}

/// The roots of unity tried for an isomorphism: up to this multiple of the order that the
/// characters need. The transform of `ℂ[D₄]` along a Klein four-group needs twice the order.
const MAX_LEVEL: u32 = 4;

/// An isomorphism from the boundary algebra of the target to the transform of the source, in
/// channel bases and over the roots of unity of order `n · level`: `forward[a][i]` and
/// `backward[i][a]`.
pub struct Intertwiner {
    pub level: u32,
    pub forward: Vec<Vector>,
    pub backward: Vec<Vector>,
}

/// The isomorphism over the fewest roots of unity, for boundaries given by a subgroup with a
/// cocycle.
pub fn intertwiner(
    group: &FinGroup,
    split: &Splitting,
    (h, psi): (&[u32], &Cocycle),
    (k, theta): (&[u32], &Cocycle),
) -> Search<Intertwiner> {
    let found = (1..=MAX_LEVEL).find_map(|level| {
        let n = split.n.checked_mul(level)?;
        let fine = Splitting {
            exponents: split.exponents.iter().map(|e| e * level).collect(),
            n,
            ..split.clone()
        };
        let src = Channels::new(group, n, h, psi)?;
        let dst = Channels::new(group, n, k, theta)?;
        let (forward, backward) = matrices(&fine, &src, h, &dst, k)?;
        Some(Intertwiner {
            level,
            forward,
            backward,
        })
    });
    found.map_or(
        Search::Skipped(SkipReason::IntertwinerLevelLimit(MAX_LEVEL)),
        Search::Found,
    )
}

fn matrices(
    split: &Splitting,
    src: &Channels,
    h: &[u32],
    dst: &Channels,
    k: &[u32],
) -> Option<(Vec<Vector>, Vec<Vector>)> {
    let n = src.n;
    let one = Rational::new_i64(1, 1).ok()?;
    let dual = Dual {
        split,
        channels: src,
        roots: powers(n, &one),
        weighted: powers(n, &Rational::new_i64(1, split.kernel.len() as i64).ok()?),
    };
    let mut columns = None;
    dual.idempotents(h, &mut |e| {
        if k.iter().any(|&t| dual.act(t, &e) != e) {
            return false;
        }
        columns = group_algebra(&dual, dst, k, &e).map(|units| {
            dst.cells
                .iter()
                .map(|&(x, t)| dual.act(t, &units[x as usize]))
                .collect::<Vec<_>>()
        });
        columns.is_some()
    })?;
    let columns = columns?;
    let size = columns.len();
    let backward: Vec<Vector> = columns
        .iter()
        .map(|column| {
            let norm = square_norm(n, column).inv()?;
            Some(column.iter().map(|x| &x.conj() * &norm).collect())
        })
        .collect::<Option<_>>()?;
    let inverse = backward.iter().enumerate().all(|(i, row)| {
        columns.iter().enumerate().all(|(j, column)| {
            let sum = row
                .iter()
                .zip(column)
                .fold(Cyclotomic::zero(n), |s, (x, y)| &s + &(x * y));
            sum == if i == j {
                Cyclotomic::one(n)
            } else {
                Cyclotomic::zero(n)
            }
        })
    });
    let forward = (0..size)
        .map(|a| columns.iter().map(|column| column[a].clone()).collect())
        .collect();
    inverse.then_some((forward, backward))
}

fn square_norm(n: u32, v: &Vector) -> Cyclotomic {
    v.iter()
        .fold(Cyclotomic::zero(n), |s, x| &s + &(x * &x.conj()))
}

/// Elements of `ℚ(ζ_n)` with their squared moduli `|c|²`: rational multiples of the quadratic
/// Gauss sums and of their products with the one of order four. These reach `|c|² = 1/m` for
/// every `m` that a norm on a group of this order can need and the field contains.
fn moduli(order: u32, n: u32) -> Vec<(Cyclotomic, Cyclotomic)> {
    let gauss = |m: u32| {
        (0..m).fold(Cyclotomic::zero(n), |s, j| {
            &s + &Cyclotomic::root(n, i64::from(j * j % m * (n / m)))
        })
    };
    let mut sums: Vec<Cyclotomic> = (1..=n)
        .filter(|&m| n.is_multiple_of(m) && m % 4 != 2)
        .map(gauss)
        .collect();
    if n.is_multiple_of(4) {
        let four = gauss(4);
        sums.extend(sums.clone().iter().map(|s| s * &four));
    }
    let mut out: Vec<(Cyclotomic, Cyclotomic)> = Vec::new();
    for sum in &sums {
        for m in 1..=2 * order * n {
            let Ok(q) = Rational::new_i64(1, i64::from(m)) else {
                continue;
            };
            let c = sum.scale(&q);
            out.push((&c * &c.conj(), c));
        }
    }
    out
}

/// A vector of each degree in `k` on the idempotent `e`, whose products are those of the
/// twisted group algebra of `dst`.
fn group_algebra(dual: &Dual, dst: &Channels, k: &[u32], e: &Vector) -> Option<Vec<Vector>> {
    let g = dst.group;
    let n = dst.n;
    let size = g.order as usize;
    let mut units = vec![Vec::new(); size];
    let mut leads = vec![0; size];
    // The products are roots of unity once every unit has the norm of `e`.
    let norm = square_norm(n, e);
    let candidates: Vec<Cyclotomic> = powers(n, &Rational::new_i64(1, 1).ok()?);
    let moduli = moduli(g.order, n);
    for &x in k {
        let v = if x == 0 {
            e.clone()
        } else {
            let found = (0..size).find_map(|i| {
                let mut unit = dst.zero();
                unit[i] = Cyclotomic::one(n);
                let v = dual.grade(x, &dual.multiply(e, &unit));
                v.iter().any(|c| !c.is_zero()).then_some(v)
            })?;
            let lead = found.iter().find(|c| !c.is_zero())?.inv()?;
            let monic: Vector = found.iter().map(|c| c * &lead).collect();
            let ratio = &norm * &square_norm(n, &monic).inv()?;
            let (_, factor) = moduli.iter().find(|(square, _)| *square == ratio)?;
            monic.iter().map(|c| c * factor).collect()
        };
        leads[x as usize] = v.iter().position(|c| !c.is_zero())?;
        units[x as usize] = v;
    }
    let mut delta = vec![0u64; size * size];
    for &x in k {
        for &y in k {
            let z = g.multiply(x, y) as usize;
            let product = dual.multiply(&units[x as usize], &units[y as usize]);
            let ratio = &product[leads[z]] * &units[z][leads[z]].inv()?;
            let phase = candidates.iter().position(|r| *r == ratio)? as u64;
            delta[x as usize * size + y as usize] =
                (phase + u64::from(n - dst.omega(x, y))) % u64::from(n);
        }
    }
    let mut solution = None;
    gauges(g, k, u64::from(n), &delta, &mut |rho| {
        solution = Some(rho.to_vec());
        true
    });
    let rho = solution?;
    for &x in k {
        let root = &candidates[rho[x as usize] as usize];
        units[x as usize] = units[x as usize].iter().map(|c| c * root).collect();
    }
    Some(units)
}

/// Channel coordinates x ∈ H, g ∈ G.
pub type Basis = Vec<(u32, u32)>;

pub fn basis(group: &FinGroup, h: &[u32]) -> Basis {
    let mut result = Vec::new();
    let mut seen = vec![false; group.order as usize];
    for t in 0..group.order {
        if !seen[t as usize] {
            for &a in h {
                seen[group.multiply(a, t) as usize] = true;
                result.push((a, t));
            }
        }
    }
    result
}

/// Find a diagonal gauge by adjoining a generator of H and propagating
/// ρ(xy) = ρ(x) ρ(y) ψ(x,y) ω(x,y) / θ(x,y) on the subgroup it generates.
/// The period includes the exponent of G, to allow roots of the original
/// scalar group. `visit` sees every
/// solution until it returns `true`, which is also what the search then returns.
pub fn gauges(
    group: &FinGroup,
    h: &[u32],
    period: u64,
    delta: &[u64],
    visit: &mut impl FnMut(&[u64]) -> bool,
) -> bool {
    let mut rho = vec![period; group.order as usize];
    rho[0] = 0;
    extend(group, h, period, delta, rho, visit)
}

fn extend(
    group: &FinGroup,
    h: &[u32],
    period: u64,
    delta: &[u64],
    rho: Vec<u64>,
    visit: &mut impl FnMut(&[u64]) -> bool,
) -> bool {
    let Some(&x) = h.iter().find(|&&x| rho[x as usize] == period) else {
        return visit(&rho);
    };
    // ρ(x)^ord(x) is fixed by δ on the cyclic subgroup. Enumerate at
    // most ord(x) roots even when the supplied denominator is large.
    let order = u64::from(group.element_order(x));
    let mut y = 0;
    let mut rhs = 0;
    for _ in 0..order {
        let phase = delta[y as usize * group.order as usize + x as usize];
        rhs = (rhs + period - phase) % period;
        y = group.multiply(y, x);
    }
    if !period.is_multiple_of(order) || !rhs.is_multiple_of(order) {
        return false;
    }
    'candidate: for j in 0..order {
        let e = rhs / order + j * (period / order);
        let mut next = rho.clone();
        let mut queue = vec![(x, e)];
        while let Some((a, v)) = queue.pop() {
            let old = next[a as usize];
            if old == v {
                continue;
            }
            if old != period {
                continue 'candidate;
            }
            next[a as usize] = v;
            for &b in h.iter().filter(|&&b| next[b as usize] != period) {
                let sum = v + next[b as usize];
                for (s, t) in [(a, b), (b, a)] {
                    let k = s as usize * group.order as usize + t as usize;
                    queue.push((group.multiply(s, t), (sum + delta[k]) % period));
                }
            }
        }
        if extend(group, h, period, delta, next, visit) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `A₄ = V₄ ⋊ C₃` and `S₄ = V₄ ⋊ S₃` carry an invariant pairing; `Q₈` has no split
    /// subgroup.
    #[test]
    fn splittings_have_invariant_pairings() {
        for (group, expected) in [
            (FinGroup::symmetric(3), vec![3]),
            (FinGroup::alternating(4), vec![4]),
            (FinGroup::symmetric(4), vec![4]),
            (FinGroup::dihedral(4), vec![4, 4, 4]),
            (FinGroup::quaternion(), vec![]),
        ] {
            let (found, skipped) = splittings(&group, group.exponent());
            assert_eq!(skipped, None);
            let mut sizes: Vec<_> = found.iter().map(|s| s.kernel.len()).collect();
            sizes.sort_unstable();
            assert_eq!(sizes, expected, "{}", group.name);
        }
    }
}
