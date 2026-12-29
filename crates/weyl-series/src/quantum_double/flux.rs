//! Half-word contraction in the coset × holonomy basis. The fixed top
//! trivializes the flat interior. A bottom edge reads g_i f_i g_{i+1}^-1.
//! Never replace K by a quotient group: f permutes the right cosets.
use super::*;
use crate::PcutExpansion;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

fn helmert(a: usize, c: usize) -> i64 {
    if a == 0 || c < a {
        1
    } else if c == a {
        -(a as i64)
    } else {
        0
    }
}
fn norm(a: usize, q: usize) -> i64 {
    if a == 0 {
        q as i64
    } else {
        (a * (a + 1)) as i64
    }
}
type Word = SmallVec<[i32; 6]>;
type Paths = FxHashMap<u64, SmallVec<[(Word, usize, Fp); 2]>>;
fn add(paths: &mut Paths, state: u64, word: &Word, dk: usize, amp: Fp) {
    let row = paths.entry(state).or_default();
    if let Some((_, _, v)) = row.iter_mut().find(|(w, k, _)| w == word && *k == dk) {
        *v = *v + amp;
    } else {
        row.push((word.clone(), dk, amp));
    }
}

struct Ring<'a> {
    model: &'a Boundary<'a>,
    l: usize,
    id: PrimeId,
    sector: Sector,
    // For each orientation, flux and incoming colour pair: outgoing
    // pair, change in boundary particle count, and exact amplitude.
    action: Vec<Vec<(usize, usize, i32, Fp)>>,
}
impl<'a> Ring<'a> {
    fn new(model: &'a Boundary<'a>, l: usize, id: PrimeId, sector: Sector, contrast: u32) -> Self {
        let g = model.group;
        let q = model.q;
        let k = model.subgroup;
        let mut reps = vec![];
        for c in 0..g.order {
            if !reps
                .iter()
                .any(|&a| k.contains(&g.multiply(c, g.inverse(a))))
            {
                reps.push(c);
            }
        }
        if contrast != 0 {
            reps.swap(1, contrast as usize);
        }
        let mut action = vec![];
        for pin in 0..if sector == Sector::Pinned { 3 } else { 1 } {
            let basis = |a, c, p| {
                if pin == p {
                    i64::from(c == 0 && a == 0)
                } else {
                    helmert(a, c)
                }
            };
            for f in 0..g.order {
                let pairs: Vec<_> = reps
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| {
                        let j = reps
                            .iter()
                            .position(|&b| k.contains(&g.multiply(g.multiply(a, f), g.inverse(b))))
                            .unwrap();
                        (i, j)
                    })
                    .collect();
                for a in 0..q {
                    for b in 0..q {
                        let mut row = vec![];
                        for c in 0..q {
                            for d in 0..q {
                                let num: i64 = pairs
                                    .iter()
                                    .map(|&(i, j)| {
                                        basis(a, i, 1)
                                            * basis(b, j, 2)
                                            * basis(c, i, 1)
                                            * basis(d, j, 2)
                                    })
                                    .sum();
                                if num != 0 {
                                    let den = if pin == 1 { 1 } else { norm(c, q) }
                                        * if pin == 2 { 1 } else { norm(d, q) };
                                    let amp = Fp::from_i64(-num, id)
                                        * Fp::from_i64(den, id).inv().unwrap();
                                    let dq = i32::from(c != 0) + i32::from(d != 0)
                                        - i32::from(a != 0)
                                        - i32::from(b != 0);
                                    row.push((c, d, dq, amp));
                                }
                            }
                        }
                        action.push(row);
                    }
                }
            }
        }
        Self {
            model,
            l,
            id,
            sector,
            action,
        }
    }
    // One byte per cell: 3 colour bits and 5 flux bits.
    fn advance(&self, paths: &Paths) -> Paths {
        let n = self.model.group.order as usize;
        let q = self.model.q;
        let shift = -Fp::new(n as u64, self.id).inv().unwrap();
        let mut next = Paths::default();
        for (&s, row) in paths {
            for i in 0..self.l {
                let j = (i + 1) % self.l;
                let a = ((s >> (8 * i)) & 7) as usize;
                let b = ((s >> (8 * j)) & 7) as usize;
                let f = ((s >> (8 * i + 3)) & 31) as usize;
                let pin = if self.sector != Sector::Pinned {
                    0
                } else if i == 0 {
                    1
                } else if j == 0 {
                    2
                } else {
                    0
                };
                let mut emit = |t, dq, k, amp| {
                    for (w, r, v) in row {
                        let mut u = w.clone();
                        u.push(dq);
                        add(&mut next, t, &u, r + k, *v * amp);
                    }
                };
                for &(c, d, dq, amp) in &self.action[(((pin * n + f) * q + a) * q) + b] {
                    emit(
                        s ^ (((a ^ c) as u64) << (8 * i)) ^ (((b ^ d) as u64) << (8 * j)),
                        dq,
                        0,
                        amp,
                    );
                }
                for h in 0..n {
                    let dq = self.model.j * (i32::from(h != 0) - i32::from(f != 0));
                    emit(s ^ (((f ^ h) as u64) << (8 * i + 3)), dq, 1, shift);
                }
            }
        }
        next
    }
    fn contract(&self, n: usize, pcut: &PcutExpansion, bra: usize, ket: usize) -> Vec<Fp> {
        let id = self.id;
        let one = Fp::one_in(id);
        let q = self.model.q;
        let propagate = |colour, steps| {
            let mut start = Paths::default();
            add(&mut start, colour as u64, &Word::new(), 0, one);
            let mut layers = vec![start];
            for i in 0..steps {
                layers.push(self.advance(&layers[i]));
            }
            layers
        };
        let layers = propagate(ket, n.div_ceil(2));
        let extra = (bra != ket).then(|| propagate(bra, n / 2));
        let width = if bra == 0 { 1 } else { self.l };
        let mut out = vec![Fp::zero_in(id); (n + 1) * (n + 1) * width];
        let metric: Vec<_> = (0..q)
            .map(|a| Fp::from_i64(norm(a, q), id) * Fp::new(q as u64, id).inv().unwrap())
            .collect();
        let inv = metric[bra & 7].inv().unwrap();
        for order in 1..=n {
            let table: FxHashMap<_, _> = pcut.tables()[order]
                .entries
                .iter()
                .map(|(word, c)| {
                    let a = (c.numer() % id.modulus()).to_i64().unwrap();
                    let b = (c.denom() % id.modulus()).to_u64().unwrap();
                    (
                        word.as_slice(),
                        Fp::from_i64(a, id) * Fp::new(b, id).inv().unwrap(),
                    )
                })
                .collect();
            let left = &extra.as_ref().unwrap_or(&layers)[order / 2];
            let right = &layers[order.div_ceil(2)];
            for (&s, paths) in left {
                let mut weight = inv;
                for i in 0..self.l {
                    weight = weight * metric[((s >> (8 * i)) & 7) as usize];
                }
                for d in 0..width {
                    let t = if d == 0 {
                        s
                    } else {
                        (s >> (8 * d)) | ((s & ((1 << (8 * d)) - 1)) << (8 * (self.l - d)))
                    };
                    let Some(others) = right.get(&t) else {
                        continue;
                    };
                    for (a, r, v) in paths {
                        for (b, k, u) in others {
                            let word: Word = a
                                .iter()
                                .map(|x| -x)
                                .chain(b.iter().rev().copied())
                                .collect();
                            if let Some(&c) = table.get(word.as_slice()) {
                                let idx = (order * (n + 1) + r + k) * width;
                                out[idx + d] = out[idx + d] + weight * c * *v * *u;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
fn bounds(model: &Boundary<'_>, n: usize, l: usize, pcut: &PcutExpansion) -> (BigUint, BigUint) {
    // In a full forward path T divides by two Helmert norms, L by
    // |G|. Contracting two halves with the metric gives that same
    // matrix entry. Each fixed sequence of local projectors and Q
    // projections has norm ≤1, with ≤(2L)^n choices of local terms.
    let norms = (0..model.q).fold(1usize, |a, i| a.lcm(&(norm(i, model.q) as usize)));
    let local = (norms * norms).lcm(&(model.group.order as usize));
    let mut common = BigUint::from(1u32);
    let mut sum = BigUint::from(1u32);
    for table in pcut.tables() {
        for (_, c) in &table.entries {
            common = common.lcm(c.denom());
            sum += c.numer().magnitude();
        }
    }
    let den = common * BigUint::from(local).pow(n as u32);
    let height = sum * BigUint::from(2 * (l + 1)).pow(n as u32);
    // A non-normalized Helmert column divided by a different row
    // norm may additionally cost a factor up to q².
    (den, height * BigUint::from(model.q * model.q))
}
pub(super) fn supports(model: &Boundary<'_>, n: usize, l: usize) -> Result<(), String> {
    if !(1..=6).contains(&n) || !(2..=8).contains(&l) || model.q > 8 || model.group.order > 32 {
        return Err("flux expansion exceeds the packed ring budget".into());
    }
    Ok(())
}
pub(super) fn series(
    model: &Boundary<'_>,
    n: usize,
    circumference: Option<usize>,
) -> Result<BoundarySeries, String> {
    let l = circumference.unwrap_or(n + 1);
    supports(model, n, l)?;
    let j = model.j;
    let pcut = PcutExpansion::with_order(&[-j, -2, -1, 0, 1, 2, j], n as u32);
    let regular = model.q == 6 && model.group.order == 6 && !model.group.is_abelian();
    let contrast = |order| {
        if regular {
            (1..6)
                .find(|&a| model.group.element_order(a) == order)
                .unwrap()
        } else {
            0
        }
    };
    let (den, height) = bounds(model, n, l, &pcut);
    let ring = |sector, len, colour, second| {
        lift(&den, &height, |id| {
            Ring::new(model, len, id, sector, second).contract(n, &pcut, colour, colour)
        })
    };
    let vac = ring(Sector::Vacuum, l, 0, 0)?;
    let pin = if model.subgroup.len() > 1 {
        Some(ring(Sector::Pinned, l, 0, 0)?)
    } else {
        None
    };
    let band = |second| -> Result<BoundarySeries, String> {
        let a = ring(Sector::Mobile, l, 1, second)?;
        let b = if circumference.is_none() {
            Some(ring(Sector::Mobile, l + 1, 1, second)?)
        } else {
            None
        };
        let width = if b.is_some() { l } else { l / 2 + 1 };
        let mut out = BoundarySeries {
            hopping: vec![Polynomial::new(); width],
            circumference,
            ..Default::default()
        };
        for order in 0..=n {
            for k in 0..=order {
                let key = (order - k, k);
                let i = order * (n + 1) + k;
                let offset = R::from_i64(i64::from(order == 0));
                out.density
                    .insert(key, vac[i].clone() / R::from_u64(l as u64) - offset.clone());
                let row = &a[i * l..][..l];
                let mut t = if let Some(ref other) = b {
                    unfold(row, &other[i * (l + 1)..][..l + 1])
                } else {
                    row[..width].to_vec()
                };
                t[0] = t[0].clone() - vac[i].clone() + offset.clone();
                for (p, c) in out.hopping.iter_mut().zip(t) {
                    p.insert(key, c);
                }
                if let Some(ref f) = pin {
                    out.pinned
                        .get_or_insert_default()
                        .insert(key, f[i].clone() - vac[i].clone() + offset);
                }
            }
        }
        out.finish();
        Ok(out)
    };
    let mut out = band(contrast(3))?;
    if regular {
        // G_left × G_right fixes two irreducible blocks (dimensions 4,1).
        // A contrast inside A3 is purely standard. Across the two parity
        // classes the squared overlap with the sign vector is 1/3.
        let mut sign = band(contrast(2))?;
        for (t, u) in sign.hopping.iter_mut().zip(&out.hopping) {
            for (key, v) in t {
                *v = R::from_i64(3) * v.clone() - R::from_i64(2) * u[key].clone();
            }
        }
        sign.finish();
        out.sign = Some(Box::new(sign));
    }
    Ok(out)
}

impl Boundary<'_> {
    /// Directed Q=1 matrix, indexed by (row, column, translation of the
    /// column). Basis: q-1 Helmert contrasts, |G|-q pinned contrasts,
    /// then for J=1 one state per nonidentity flux. The Gram metric is
    /// a(a+1)/q for contrast a=1..q-1 and unit for the other states.
    /// This representation avoids adjoining square roots. At resonance
    /// diagonalize along a specified ray before interpreting the gap.
    pub fn bloch_matrix(
        &self,
        n: usize,
    ) -> Result<BTreeMap<(usize, usize, i32), Polynomial>, String> {
        let data = self.stage_b(n, None)?;
        let g = self.group.order as usize;
        let mut states: Vec<_> = (1..self.q).enumerate().collect();
        if self.j == 1 {
            states.extend((1..g).map(|f| (g - 2 + f, f << 3)));
        }
        let mut out = BTreeMap::new();
        if let Some(pin) = data.pinned {
            for i in self.q - 1..g - 1 {
                out.insert((i, i, 0), pin.clone());
            }
        }
        let j = self.j;
        let pcut = PcutExpansion::with_order(&[-j, -2, -1, 0, 1, 2, j], n as u32);
        let l = n + 1;
        let (den, height) = bounds(self, n, l, &pcut);
        for &(i, bra) in &states {
            for &(h, ket) in &states {
                let run = |len| {
                    lift(&den, &height, |id| {
                        Ring::new(self, len, id, Sector::Mobile, 0).contract(n, &pcut, bra, ket)
                    })
                };
                let a = run(l)?;
                let b = run(l + 1)?;
                for (&key, vac) in &data.density {
                    let m = (key.0 + key.1) * l + key.1;
                    let mut onsite = a[m * l].clone();
                    if i == h {
                        onsite = if key == (0, 0) {
                            R::one()
                        } else {
                            onsite - vac.clone() * R::from_u64(l as u64)
                        };
                    }
                    out.entry((i, h, 0)).or_default().insert(key, onsite);
                    for sign in [-1, 1] {
                        let mut value = R::zero();
                        for r in (1..l).rev() {
                            let offset = |len| if sign > 0 { r + len - l } else { l - r };
                            value = value.clone() + a[m * l + offset(l)].clone()
                                - b[m * (l + 1) + offset(l + 1)].clone();
                            if !value.is_zero() {
                                out.entry((i, h, sign * r as i32))
                                    .or_default()
                                    .insert(key, value.clone());
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
