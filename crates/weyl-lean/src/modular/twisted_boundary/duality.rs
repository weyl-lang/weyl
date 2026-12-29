//! Search for lifts beyond the monomial gauge lifts. An invertible bimodule category
//! of `Vec_G^ω` has a torsor `K` of simple objects with surjections `p, q : G → K`
//! with abelian kernels, and constraints given by a 2-cochain on
//! `{(g, h) : p(g) q(h) = 1} ⊂ G × G^op`. `WeylLib.TwistedDoubleDuality` turns such data
//! into a braided equivalence, and Lean checks the constraints and one transformation
//! per simple object.
use super::super::residue::System;
use super::monomial::MonomialTable;
use super::monomial_lift::root;
use super::{Fact, ModularCategory, ModularClaim, packed};
use super::{Presentation, intertwiner, matrix::InducedObject};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic as C;
use weyl_topo::twisted_double::TwistedCharacters;

/// Larger class groups are enumerated only in part, so a lift may be missed.
const MAX_CLASSES: usize = 4096;
/// Largest stabilizer in `G × G^op` for which the constraints are solved.
const MAX_STABILIZER: usize = 64;

/// Exponents modulo `modulus` of the constraints of the bimodule category.
struct Bimodule<'a> {
    group: &'a FinGroup,
    base: &'a FinGroup,
    p: &'a [u32],
    q: &'a [u32],
    modulus: u64,
    left: Vec<u64>,
    middle: Vec<u64>,
    right: Vec<u64>,
}

/// `p`, `q` and the group with their common image.
struct Span {
    base: FinGroup,
    p: Vec<u32>,
    q: Vec<u32>,
}

/// For an element other than the identity, a shorter element and the position of the
/// generator which leads from it.
type Parent = Option<(u32, usize)>;

/// A generating set, the elements in order of word length, and their parents.
fn tree(g: &FinGroup) -> (Vec<u32>, Vec<u32>, Vec<Parent>) {
    let mut gens: Vec<u32> = Vec::new();
    loop {
        let mut parent = vec![None; g.order as usize];
        let mut order = vec![0u32];
        let mut at = 0;
        while at < order.len() {
            let x = order[at];
            for (i, &s) in gens.iter().enumerate() {
                let y = g.multiply(x, s);
                if y != 0 && parent[y as usize].is_none() {
                    parent[y as usize] = Some((x, i));
                    order.push(y);
                }
            }
            at += 1;
        }
        match (1..g.order).find(|&x| parent[x as usize].is_none()) {
            Some(x) => gens.push(x),
            None => return (gens, order, parent),
        }
    }
}

fn isomorphisms(a: &FinGroup, b: &FinGroup) -> Vec<Vec<u32>> {
    let (gens, order, parent) = tree(a);
    let mut out = Vec::new();
    let mut images = vec![0u32; gens.len()];
    let total = (b.order as usize).pow(gens.len() as u32);
    for code in 0..total {
        let mut rest = code;
        for (image, &s) in images.iter_mut().zip(&gens) {
            *image = (rest % b.order as usize) as u32;
            rest /= b.order as usize;
            if a.element_order(s) != b.element_order(*image) {
                rest = usize::MAX;
                break;
            }
        }
        if rest == usize::MAX {
            continue;
        }
        let mut f = vec![0u32; a.order as usize];
        for &x in &order[1..] {
            let (y, i) = parent[x as usize].unwrap();
            f[x as usize] = b.multiply(f[y as usize], images[i]);
        }
        let mut seen = vec![false; b.order as usize];
        if f.iter()
            .all(|&y| !std::mem::replace(&mut seen[y as usize], true))
            && (0..a.order).all(|x| {
                (0..a.order).all(|y| {
                    f[a.multiply(x, y) as usize] == b.multiply(f[x as usize], f[y as usize])
                })
            })
        {
            out.push(f);
        }
    }
    out
}

/// All pairs of surjections with abelian kernels, up to automorphisms of the base. Trivial
/// kernels give the gauge automorphisms.
fn spans(g: &FinGroup) -> Result<Vec<Span>, String> {
    let mut quotients = Vec::new();
    for kernel in g.subgroups() {
        if g.is_normal_subgroup(&kernel)
            && kernel
                .iter()
                .all(|&a| kernel.iter().all(|&b| g.commute(a, b)))
        {
            quotients.push(
                g.quotient(&kernel, "K")
                    .map_err(|e| format!("invalid quotient: {e:?}"))?,
            );
        }
    }
    let mut out = Vec::new();
    for a in &quotients {
        for b in quotients.iter().filter(|b| b.group.order == a.group.order) {
            for f in isomorphisms(&b.group, &a.group) {
                out.push(Span {
                    base: a.group.clone(),
                    p: a.projection.clone(),
                    q: b.projection.iter().map(|&x| f[x as usize]).collect(),
                });
            }
        }
    }
    out.sort_by_key(|s| s.base.order);
    Ok(out)
}

/// An affine expression in the unknowns: coefficients and a constant.
type Affine = (BTreeMap<usize, i64>, i64);

fn accumulate(out: &mut Affine, sign: i64, other: &Affine) {
    for (&k, &v) in &other.0 {
        let e = out.0.entry(k).or_insert(0);
        *e += sign * v;
        if *e == 0 {
            out.0.remove(&k);
        }
    }
    out.1 += sign * other.1;
}

/// Visit the constraints of every class of bimodule categories over a span, with values in
/// the roots of unity of the given order, until `visit` returns true.
fn bimodules(
    d: &TwistedCharacters,
    span: &Span,
    modulus: u64,
    visit: &mut impl FnMut(&Bimodule) -> bool,
) -> Result<bool, String> {
    let g = &d.group;
    let size = g.order;
    let base = &span.base;
    let scale = modulus / u64::from(d.omega.den);
    let omega = |a: u32, b: u32, c: u32| -> i64 {
        (u64::from(d.omega.values[((a * size + b) * size + c) as usize]) * scale) as i64
    };
    // The associator of `G × G^op`, normalized since both factors are. Reversing the tensor
    // product inverts the associator.
    let total =
        |a: (u32, u32), b: (u32, u32), c: (u32, u32)| omega(a.0, b.0, c.0) - omega(c.1, b.1, a.1);
    let times = |a: (u32, u32), b: (u32, u32)| (g.multiply(a.0, b.0), g.multiply(b.1, a.1));
    let inverse = |a: (u32, u32)| (g.inverse(a.0), g.inverse(a.1));
    let elements: Vec<(u32, u32)> = (0..size)
        .flat_map(|x| (0..size).map(move |y| (x, y)))
        .filter(|&(x, y)| base.multiply(span.p[x as usize], span.q[y as usize]) == 0)
        .collect();
    if elements.len() > MAX_STABILIZER {
        return Ok(false);
    }
    let position = |a: (u32, u32)| elements.binary_search(&a).expect("a closed subgroup") as u32;
    let table: Vec<Vec<u32>> = elements
        .iter()
        .map(|&a| elements.iter().map(|&b| position(times(a, b))).collect())
        .collect();
    let s = FinGroup::from_table("stabilizer", &table).ok_or("invalid stabilizer")?;
    let count = elements.len();

    // Solve ψ(b,c) − ψ(ab,c) + ψ(a,bc) − ψ(a,b) = −Ω(a,b,c). The equations with c a
    // generator imply the others, and they express ψ through its values ψ(x,c).
    let (gens, order, parent) = tree(&s);
    let vars = count * gens.len();
    let atom = |x: u32, i: usize| -> Affine {
        if x == 0 {
            Affine::default()
        } else {
            (BTreeMap::from([(x as usize * gens.len() + i, 1)]), 0)
        }
    };
    let step = |expr: &[Vec<Affine>], a: u32, b: u32, i: usize| -> Affine {
        let mut out = expr[a as usize][b as usize].clone();
        accumulate(&mut out, 1, &atom(s.multiply(a, b), i));
        accumulate(&mut out, -1, &atom(b, i));
        out.1 -= total(
            elements[a as usize],
            elements[b as usize],
            elements[gens[i] as usize],
        );
        out
    };
    let mut expr = vec![vec![Affine::default(); count]; count];
    for &x in &order[1..] {
        let (y, i) = parent[x as usize].unwrap();
        for a in 0..count as u32 {
            expr[a as usize][x as usize] = step(&expr, a, y, i);
        }
    }
    let small = u32::try_from(modulus).map_err(|_| "root order exceeds u32")?;
    let mut system = System::new(small, vars);
    let mut homogeneous = System::new(small, vars);
    for i in 0..gens.len() {
        system.add(&[(i, 1)], 0);
        homogeneous.add(&[(i, 1)], 0);
    }
    for b in 0..count as u32 {
        for (i, &c) in gens.iter().enumerate() {
            let target = s.multiply(b, c);
            if parent[target as usize] == Some((b, i)) {
                continue;
            }
            for a in 0..count as u32 {
                let mut e = step(&expr, a, b, i);
                accumulate(&mut e, -1, &expr[a as usize][target as usize]);
                let terms: Vec<_> = e.0.into_iter().collect();
                system.add(&terms, (-e.1).rem_euclid(modulus as i64) as u64);
                homogeneous.add(&terms, 0);
            }
        }
    }
    let Some(particular) = system.solve() else {
        return Ok(false);
    };
    let mut exact = System::new(small, vars);
    for x in 1..count as u32 {
        let mut terms = Vec::new();
        for (i, &c) in gens.iter().enumerate() {
            for y in 1..count as u32 {
                let value =
                    i64::from(c == x) - i64::from(s.multiply(y, c) == x) + i64::from(y == x);
                if value != 0 {
                    terms.push((y as usize * gens.len() + i, value));
                }
            }
        }
        exact.add(&terms, 0);
    }
    // A character χ : S → ℤ/m with integer lift χ' gives the cochain dχ'/m, which is a
    // coboundary in U(1) although not one with values in the m-th roots of unity.
    let mut characters = System::new(small, gens.len());
    let mut words = vec![vec![0i64; gens.len()]; count];
    for &x in &order[1..] {
        let (y, i) = parent[x as usize].unwrap();
        words[x as usize] = words[y as usize].clone();
        words[x as usize][i] += 1;
    }
    for b in 0..count {
        for (i, &c) in gens.iter().enumerate() {
            let target = &words[s.multiply(b as u32, c) as usize];
            let terms: Vec<_> = (0..gens.len())
                .map(|j| (j, words[b][j] + i64::from(i == j) - target[j]))
                .collect();
            characters.add(&terms, 0);
        }
    }
    for chi in characters.kernel() {
        let value: Vec<i64> = words
            .iter()
            .map(|w| {
                let sum: i64 = w.iter().zip(&chi).map(|(a, b)| a * *b as i64).sum();
                sum.rem_euclid(modulus as i64)
            })
            .collect();
        let mut terms = Vec::new();
        for y in 1..count {
            for (i, &c) in gens.iter().enumerate() {
                let carry = value[c as usize] + value[y] - value[s.multiply(y as u32, c) as usize];
                if carry != 0 {
                    terms.push((y * gens.len() + i, carry / modulus as i64));
                }
            }
        }
        exact.add(&terms, 0);
    }
    let kernel = homogeneous.kernel();

    // Transport the cochain from the stabilizer to `K`, along the section `lift`.
    let k_order = base.order;
    let lift: Vec<(u32, u32)> = (0..k_order)
        .map(|k| {
            let x = (0..size).find(|&x| span.p[x as usize] == k).unwrap();
            (x, 0)
        })
        .collect();
    let move_by = |a: (u32, u32), k: u32| {
        base.multiply(base.multiply(span.p[a.0 as usize], k), span.q[a.1 as usize])
    };
    let local = |a: (u32, u32), k: u32| {
        times(
            times(inverse(lift[move_by(a, k) as usize]), a),
            lift[k as usize],
        )
    };
    let m = modulus as i64;
    let mut seen = HashSet::from([vec![0u64; vars]]);
    let mut queue = VecDeque::from([vec![0u64; vars]]);
    while let Some(class) = queue.pop_front() {
        for v in &kernel {
            if seen.len() >= MAX_CLASSES {
                break;
            }
            let mut next: Vec<u64> = class
                .iter()
                .zip(v)
                .map(|(a, b)| (a + b) % modulus)
                .collect();
            exact.reduce(&mut next);
            if seen.insert(next.clone()) {
                queue.push_back(next);
            }
        }
        let solution: Vec<i64> = particular
            .iter()
            .zip(&class)
            .map(|(a, b)| ((a + b) % modulus) as i64)
            .collect();
        let psi: Vec<Vec<i64>> = expr
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(terms, constant)| {
                        terms
                            .iter()
                            .fold(*constant, |t, (&v, &c)| (t + c * solution[v]) % m)
                    })
                    .collect()
            })
            .collect();
        let module = |a: (u32, u32), b: (u32, u32), k: u32| -> i64 {
            let bk = move_by(b, k);
            let (x, y) = (local(a, bk), local(b, k));
            psi[position(x) as usize][position(y) as usize] + total(a, b, lift[k as usize])
                - total(a, lift[bk as usize], y)
                + total(lift[move_by(a, bk) as usize], x, y)
        };
        let range = || (0..size).flat_map(|a| (0..size).map(move |b| (a, b)));
        let middle = (0..size)
            .flat_map(|a| (0..k_order).flat_map(move |k| (0..size).map(move |h| (a, k, h))))
            .map(|(a, k, h)| {
                (module((a, 0), (0, h), k) - module((0, h), (a, 0), k)).rem_euclid(m) as u64
            })
            .collect();
        let mut candidate = Bimodule {
            group: g,
            base,
            p: &span.p,
            q: &span.q,
            modulus,
            left: vec![],
            middle,
            right: vec![],
        };
        if !candidate.perfect() {
            continue;
        }
        candidate.left = range()
            .flat_map(|(a, b)| (0..k_order).map(move |k| (a, b, k)))
            .map(|(a, b, k)| module((a, 0), (b, 0), k).rem_euclid(m) as u64)
            .collect();
        candidate.right = (0..k_order)
            .flat_map(|k| range().map(move |(a, b)| (k, a, b)))
            .map(|(k, a, b)| (-module((0, b), (0, a), k)).rem_euclid(m) as u64)
            .collect();
        if visit(&candidate) {
            return Ok(true);
        }
    }
    Ok(false)
}

impl Bimodule<'_> {
    fn l(&self, a: u32, b: u32, k: u32) -> u64 {
        self.left[((a * self.group.order + b) * self.base.order + k) as usize]
    }
    fn m(&self, a: u32, k: u32, h: u32) -> u64 {
        self.middle[((a * self.base.order + k) * self.group.order + h) as usize]
    }
    fn r(&self, k: u32, a: u32, b: u32) -> u64 {
        self.right[((k * self.group.order + a) * self.group.order + b) as usize]
    }

    /// Normalization and the four mixed pentagons, as Lean checks them.
    fn coherent(&self, d: &TwistedCharacters) -> bool {
        let (g, base, n) = (self.group, self.base, self.modulus);
        let size = g.order;
        let scale = n / u64::from(d.omega.den);
        let omega = |a: u32, b: u32, c: u32| {
            u64::from(d.omega.values[((a * size + b) * size + c) as usize]) * scale
        };
        let (p, q) = (|x: u32| self.p[x as usize], |x: u32| self.q[x as usize]);
        let elements = || 0..size;
        (0..base.order).all(|k| {
            elements().all(|a| self.l(a, 0, k) == 0 && self.r(k, 0, a) == 0)
                && elements().all(|a| {
                    elements().all(|b| {
                        let ab = g.multiply(a, b);
                        elements().all(|c| {
                            let bc = g.multiply(b, c);
                            (self.l(b, c, k) + self.l(a, bc, k) + omega(a, b, c)) % n
                                == (self.l(ab, c, k) + self.l(a, b, base.multiply(p(c), k))) % n
                                && (self.m(b, k, c)
                                    + self.m(a, base.multiply(p(b), k), c)
                                    + self.l(a, b, k))
                                    % n
                                    == (self.m(ab, k, c) + self.l(a, b, base.multiply(k, q(c)))) % n
                                && (self.r(k, b, c)
                                    + self.m(a, base.multiply(k, q(b)), c)
                                    + self.m(a, k, b))
                                    % n
                                    == (self.r(base.multiply(p(a), k), b, c) + self.m(a, k, bc)) % n
                                && (omega(a, b, c) + self.r(k, ab, c) + self.r(k, a, b)) % n
                                    == (self.r(base.multiply(k, q(a)), b, c) + self.r(k, a, bc)) % n
                        })
                    })
                })
        })
    }

    /// The middle phase pairs the two kernels perfectly.
    fn perfect(&self) -> bool {
        let kernel = |f: &[u32]| -> Vec<u32> {
            (1..self.group.order)
                .filter(|&x| f[x as usize] == 0)
                .collect()
        };
        let (a, b) = (kernel(self.p), kernel(self.q));
        (0..self.base.order).all(|k| {
            a.iter().all(|&g| b.iter().any(|&h| self.m(g, k, h) != 0))
                && b.iter().all(|&h| a.iter().any(|&g| self.m(g, k, h) != 0))
        })
    }

    /// A transformation from the left action of simple object `i` to the right action of `j`,
    /// supported on one orbit. Code `0` is a zero entry and `e + 1` a root of unity.
    fn transformation(
        &self,
        d: &TwistedCharacters,
        table: &MonomialTable,
        i: usize,
        j: usize,
    ) -> Option<Vec<u64>> {
        let (di, dj) = (table.dims[i] as usize, table.dims[j] as usize);
        if di != dj {
            return None;
        }
        let size = self.group.order;
        let n = self.modulus;
        let scale = n / u64::from(d.n);
        let flux = |x: usize, a: usize| table.fluxes[table.offsets[x] + a];
        let cell = |x: usize, a: usize, g: u32| (table.offsets[x] + a) * size as usize + g as usize;
        let step = |x, a, g| table.targets[cell(x, a, g)];
        let phase = |x, a, g| u64::from(table.chars[cell(x, a, g)]) * scale;
        let at = |k: u32, a: usize, b: usize| (k as usize * di + a) * dj + b;
        'start: for start in 0..di * dj {
            let (a, b) = (start / dj, start % dj);
            if self.p[flux(i, a) as usize] != self.q[flux(j, b) as usize] {
                continue;
            }
            let mut out = vec![0u64; self.base.order as usize * di * dj];
            out[at(0, a, b)] = 1;
            let mut queue = vec![(0u32, a, b)];
            while let Some((k, a, b)) = queue.pop() {
                let value = out[at(k, a, b)] - 1;
                let y = flux(j, b);
                for g in 0..size {
                    let back = step(i, a, self.group.inverse(g));
                    let x = flux(i, back);
                    let moved = value + phase(i, back, g) + self.l(g, flux(i, a), k) + 2 * n
                        - self.l(x, g, k)
                        - self.m(g, k, y);
                    let x = flux(i, a);
                    let c = step(j, b, g);
                    let slid = value + self.r(k, y, g) + phase(j, b, g) + 2 * n
                        - self.m(x, k, g)
                        - self.r(k, g, flux(j, c));
                    for (node, value) in [
                        (
                            (self.base.multiply(self.p[g as usize], k), back, b),
                            moved % n,
                        ),
                        ((self.base.multiply(k, self.q[g as usize]), a, c), slid % n),
                    ] {
                        let slot = &mut out[at(node.0, node.1, node.2)];
                        if *slot == 0 {
                            *slot = value + 1;
                            queue.push(node);
                        } else if *slot != value + 1 {
                            continue 'start;
                        }
                    }
                }
            }
            return Some(out);
        }
        None
    }

    fn transformations(
        &self,
        d: &TwistedCharacters,
        table: &MonomialTable,
        p: &[usize],
    ) -> Option<Vec<Vec<u64>>> {
        p.iter()
            .enumerate()
            .map(|(i, &j)| self.transformation(d, table, i, j))
            .collect()
    }

    fn matrix_transformation(
        &self,
        n: u32,
        x: &InducedObject,
        y: &InducedObject,
    ) -> Option<Vec<C>> {
        if x.dim != y.dim || u64::from(n) != self.modulus {
            return None;
        }
        let at = |k: u32, a: usize, b: usize| (k as usize * x.dim + a) * y.dim + b;
        let root = |e: u64| C::root(n, e as i64);
        let mut system = intertwiner::System::new(n, self.base.order as usize * x.dim * y.dim);
        for k in 0..self.base.order {
            for (a, &c) in x.fluxes.iter().enumerate() {
                for (b, &d) in y.fluxes.iter().enumerate() {
                    if self.base.multiply(self.p[c as usize], k)
                        != self.base.multiply(k, self.q[d as usize])
                    {
                        system.constrain([(at(k, a, b), C::one(n))]);
                    }
                    for g in 0..self.group.order {
                        let left = self.base.multiply(self.p[g as usize], k);
                        let right = self.base.multiply(k, self.q[g as usize]);
                        let lhs = (at(left, a, b), -root(self.l(c, g, k) + self.m(g, k, d)));
                        system.constrain(std::iter::once(lhs).chain(
                            x.fluxes.iter().enumerate().map(|(r, &f)| {
                                (
                                    at(k, r, b),
                                    &x.act[g as usize][a][r] * &root(self.l(g, f, k)),
                                )
                            }),
                        ));
                        let rhs = (at(right, a, b), -root(self.m(c, k, g) + self.r(k, g, d)));
                        system.constrain(std::iter::once(rhs).chain(
                            y.fluxes.iter().enumerate().map(|(r, &f)| {
                                (
                                    at(k, a, r),
                                    &y.act[g as usize][r][b] * &root(self.r(k, f, g)),
                                )
                            }),
                        ));
                    }
                }
            }
        }
        system.solution(x.dim * y.dim)
    }

    fn write(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        table: Presentation<'_>,
        claim: usize,
        source: &mut String,
    ) -> Option<()> {
        let (entries, lookup, kind, args, constructor) = match table {
            Presentation::Monomial(t) => {
                let transformations = self.transformations(d, t, p)?;
                let mut offsets = Vec::new();
                let mut entries: Vec<u64> = Vec::new();
                for block in transformations {
                    offsets.push(entries.len());
                    entries.extend(block);
                }
                (
                    format!(
                        "def entryOffsets := {}\ndef entryTable := {}",
                        packed(&offsets),
                        packed(&entries)
                    ),
                    "entryTable (entryOffsets i.val + (k.id.val * dims i.val + a) * dims (image i).val + b)",
                    "MonomialData",
                    "prim extension",
                    format!("{} {}", d.n, self.modulus / u64::from(d.n)),
                )
            }
            Presentation::Matrix(t) => {
                let blocks = p
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| self.matrix_transformation(d.n, &t[i], &t[j]))
                    .collect::<Option<Vec<_>>>()?;
                (
                    intertwiner::encode(&blocks),
                    "entryTable[entryOffsets i.val + (k.id.val * dims i.val + a.val) * dims (image i).val + b.val]!",
                    "MatrixData",
                    "",
                    d.n.to_string(),
                )
            }
        };
        let extra = if matches!(table, Presentation::Matrix(_)) {
            "relation pos "
        } else {
            ""
        };
        let mut base = String::new();
        super::super::double_trace::group_label(&mut base, self.base);
        let base = base.replace("local instance", "instance");
        writeln!(
            source,
            r#"
namespace Duality{claim}
namespace Base
{base}end Base
def pTable := {}
def qTable := {}
def leftTable := {}
def middleTable := {}
def rightTable := {}
{entries}
def image (i : I) := (#{p:?} : Array I)[i.val]!
def table : data.Duality Base.Label {constructor} where
  p := MonoidHom.mk' (fun g => ⟨Fin.ofNat {k} (pTable g.id.val)⟩) (by decide +kernel)
  q := MonoidHom.mk' (fun g => ⟨Fin.ofNat {k} (qTable g.id.val)⟩) (by decide +kernel)
  L a b k := leftTable ((a.id.val * {size} + b.id.val) * {k} + k.id.val)
  M a k b := middleTable ((a.id.val * {k} + k.id.val) * {size} + b.id.val)
  R k a b := rightTable ((k.id.val * {size} + a.id.val) * {size} + b.id.val)
  image := image
  φ i k a b := {lookup}
theorem coherent : table.Coherent := by
  constructor <;> decide +kernel
{action_checks}
{root}
def lift := {kind}.Duality.bimodule valid primitive {args} coherent
theorem braidedLift : Nonempty lift.functor.Braided ∧ lift.functor.IsEquivalence ∧
    lift.functor.Linear ℂ := lift.braidedLift
theorem onSimples (i : I) : Nonempty (lift.functor.obj (X i) ≅ X (image i)) :=
  {kind}.Duality.onSimples valid primitive {extra}{args} coherent i (acts i)
#print axioms braidedLift
#print axioms onSimples"#,
            packed(self.p),
            packed(self.q),
            packed(&self.left),
            packed(&self.middle),
            packed(&self.right),
            k = self.base.order,
            size = self.group.order,
            action_checks = if matches!(table, Presentation::Monomial(_)) {
                "theorem acts : ∀ i, table.Acts i := by decide +kernel".to_string()
            } else {
                intertwiner::acts("table", p.len())
            },
            root = root(d.n, self.modulus / u64::from(d.n)),
        )
        .unwrap();
        Some(())
    }
}

/// The orbit of the electric boundary vector under a permutation, if it contains every
/// listed boundary.
fn orbit(category: &ModularCategory, electric: &[u32], p: &[usize]) -> Option<Vec<Vec<u32>>> {
    let mut out = vec![electric.to_vec()];
    loop {
        let mut next = vec![0; p.len()];
        for (&j, &v) in p.iter().zip(&out[out.len() - 1]) {
            next[j] = v;
        }
        if next == electric {
            break;
        }
        out.push(next);
    }
    category
        .lagrangians
        .iter()
        .all(|a| out.contains(&a.multiplicities))
        .then_some(out)
}

pub(super) fn append(
    d: &TwistedCharacters,
    category: &ModularCategory,
    table: Presentation<'_>,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let rank = d.n_anyons();
    let electric: Vec<u32> = d
        .anyons
        .iter()
        .map(|a| if a.class == 0 { a.dim } else { 0 })
        .collect();
    let fixes = |p: &[usize]| p.iter().zip(&electric).all(|(&j, &v)| electric[j] == v);
    let mut open: Vec<(usize, &Vec<usize>)> = claims
        .iter()
        .enumerate()
        .filter_map(|(i, claim)| match claim {
            ModularClaim::Symmetry(p) => Some((i, p)),
            _ => None,
        })
        .filter(|(i, p)| {
            super::is_permutation(p, rank)
                && !p.iter().copied().eq(0..rank)
                && !facts.contains(&(*i, Fact::Lift))
                && !facts.contains(&(*i, Fact::Restriction))
        })
        .collect();
    if open.is_empty() {
        return Ok(());
    }
    let n = u64::from(d.n);
    let mut found = Vec::new();
    let mut broken = false;
    'search: for span in spans(&d.group)? {
        let kernel = u64::from(d.group.order / span.base.order);
        // An equivalence fixes the electric boundary exactly when it comes from a gauge
        // automorphism, that is from trivial kernels.
        if !open.iter().any(|(_, p)| fixes(p) == (kernel == 1)) {
            continue;
        }
        for step in [1, kernel * u64::from(d.group.order)] {
            if step != 1 && matches!(table, Presentation::Matrix(_)) {
                continue;
            }
            bimodules(d, &span, n * step, &mut |b| {
                open.retain(|&(i, p)| {
                    if fixes(p) != (kernel == 1) {
                        return true;
                    }
                    let mut text = String::new();
                    let Some(()) = b.write(d, p, table, i, &mut text) else {
                        return true;
                    };
                    if !b.coherent(d) {
                        broken = true;
                        return true;
                    }

                    found.push((i, p, text));
                    false
                });
                broken || !open.iter().any(|(_, p)| fixes(p) == (kernel == 1))
            })?;
            if broken {
                return Err("induced bimodule constraints failed a pentagon".into());
            }
            if open.is_empty() {
                break 'search;
            }
        }
    }
    if found.is_empty() {
        return Ok(());
    }
    let extra = match table {
        Presentation::Monomial(_) => {
            source.insert_str(0, "import WeylLib.TwistedDoubleDualityCertificate\n");
            ""
        }
        Presentation::Matrix(_) => {
            source.insert_str(0, "import WeylLib.TwistedMatrixDuality\n");
            " relation pos"
        }
    };
    for (i, p, text) in found {
        source.push_str(&text);
        names.push(format!("Duality{i}.braidedLift"));
        names.push(format!("Duality{i}.onSimples"));
        facts.lift(i, &format!("Duality{i}"));
        if let Some(vectors) = orbit(category, &electric, p) {
            // Position 0 is the electric boundary. The image of a listed boundary that is not
            // listed itself is part of the orbit and gets its algebra from the same theorem.
            let count = vectors.len();
            let targets: Vec<_> = (0..count).map(|k| (k + 1) % count).collect();
            let total = category.lagrangians.len();
            let requested: Vec<_> = category
                .lagrangians
                .iter()
                .map(|a| &a.multiplicities)
                .collect();
            let listed: Vec<_> = category
                .lagrangians
                .iter()
                .map(|a| vectors.iter().position(|v| *v == a.multiplicities).unwrap())
                .collect();
            writeln!(
                source,
                r#"def electricMult (j : I) := (#{electric:?} : Array Nat)[j.val]!
def boundaryMult (b : Fin {count}) (j : I) := ((#{vectors:?} : Array (List Nat))[b.val]!)[j.val]!
def target (b : Fin {count}) := (#{targets:?} : Array (Fin {count}))[b.val]!
def listedPosition (a : Fin {total}) := (#{listed:?} : Array (Fin {count}))[a.val]!
def listedMult (a : Fin {total}) (j : I) := ((#{requested:?} : Array (List Nat))[a.val]!)[j.val]!
theorem listed : ∀ a j, boundaryMult (listedPosition a) j = listedMult a j := by decide +kernel
theorem transport : ∃ A : Fin {count} → WeylLib.Topo.LagrangianAlgebra (TwistedDouble w),
    (∀ b i, Module.finrank ℂ (X i ⟶ (A b).X) = boundaryMult b i) ∧
    ∀ b, Nonempty (lift.functor.mapMon.obj (Mon.mk (A b).X) ≅ Mon.mk (A (target b)).X) :=
  Electric.boundaries lift.functor X image onSimples realized.complete electricMult
    (valid.electric primitive{extra} electricMult (by decide +kernel)) boundaryMult target Fin.val {count}
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
#print axioms listed
#print axioms transport"#
            )
            .unwrap();
            names.push(format!("Duality{i}.listed"));
            names.push(format!("Duality{i}.transport"));
            facts.bind(i, Fact::Transport, format!("Duality{i}.transport"));
        }
        writeln!(source, "end Duality{i}").unwrap();
    }
    Ok(())
}
