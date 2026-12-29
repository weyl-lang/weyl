//! On each momentum fibre the Potts particle has a single copy of the
//! standard representation. Its pCUT eigenvalue is invariant under the
//! block-diagonal gauge of the CUT. Factor the word sum by solving the
//! projected eigenvector equation in intermediate normalization. A wave
//! operator through m suffices for the Rayleigh quotient through 2m.
use super::*;
use rustc_hash::FxHashMap;
type Wave = FxHashMap<u64, Fp>;

struct Chain {
    l: usize,
    q: u64,
    sector: Sector,
    unit: Vec<u64>,
}
impl Chain {
    fn rotate(&self, s: u64, d: usize) -> u64 {
        let cut = self.unit[self.l - d];
        s % cut * self.unit[d] + s / cut
    }
    fn cost(&self, mut s: u64) -> i64 {
        let mut cost = -i64::from(self.sector == Sector::Mobile);
        while s != 0 {
            cost += i64::from(!s.is_multiple_of(self.q));
            s /= self.q;
        }
        cost
    }
    // Fourier charges. Equality transfers r on a bond, with weight 1/q.
    // The pinned site has a fixed coset, hence absorbs arbitrary charge.
    fn apply(&self, w: &Wave, id: PrimeId) -> Wave {
        let mut out = Wave::default();
        let scale = -Fp::new(self.q, id).inv().unwrap();
        for (&s, &v) in w {
            for i in 0..self.l {
                let j = (i + 1) % self.l;
                let a = self.unit[i];
                let b = self.unit[j];
                let mut t = s;
                for _ in 1..self.q {
                    if i != 0 || self.sector != Sector::Pinned {
                        t = if t / a % self.q == self.q - 1 {
                            t - (self.q - 1) * a
                        } else {
                            t + a
                        };
                    }
                    if j != 0 || self.sector != Sector::Pinned {
                        t = if (t / b).is_multiple_of(self.q) {
                            t + (self.q - 1) * b
                        } else {
                            t - b
                        };
                    }
                    let entry = out.entry(t).or_insert(Fp::zero_in(id));
                    *entry = *entry + scale * v;
                }
            }
        }
        out
    }
    fn ring(&self, id: PrimeId, n: usize) -> Vec<Fp> {
        let z = Fp::zero_in(id);
        let one = Fp::one_in(id);
        let m = n.div_ceil(2);
        let l = if self.sector == Sector::Mobile {
            self.l
        } else {
            1
        };
        let mut w = vec![Wave::from_iter([(u64::from(l > 1), one)])];
        let mut v = vec![];
        let mut e = vec![vec![z; l]; n + 1];
        let inverse: Vec<_> = (0..=self.l)
            .map(|a| Fp::new(a as u64, id).inv().unwrap_or(z))
            .collect();
        for r in 1..=m {
            let y = self.apply(&w[r - 1], id);
            for d in 0..l {
                e[r][d] = y
                    .get(&(if l == 1 { 0 } else { self.unit[d] }))
                    .copied()
                    .unwrap_or(z);
            }
            let mut next = y.clone();
            for b in 1..r {
                for (d, &shift) in e[b].iter().enumerate() {
                    if shift == z {
                        continue;
                    }
                    for (&s, &a) in &w[r - b] {
                        let slot = next.entry(self.rotate(s, d)).or_insert(z);
                        *slot = *slot - shift * a;
                    }
                }
            }
            next.retain(|&s, a| {
                let cost = self.cost(s);
                if cost == 0 || *a == z {
                    return false;
                }
                *a = -*a * inverse[cost as usize];
                true
            });
            w.push(next);
            v.push(y);
        }
        // W†(H-E)W=0 modulo x^(2m+1); products are cyclic convolutions.
        let mut norm = vec![vec![z; l]; n + 1];
        for i in 1..=m {
            for j in i..=m {
                let r = i + j;
                if r > n {
                    continue;
                }
                for d in 0..=l / 2 {
                    let mut overlap = z;
                    let mut cost = z;
                    for (&s, &a) in &w[i] {
                        if let Some(&b) = w[j].get(&self.rotate(s, d)) {
                            overlap = overlap + a * b;
                            if r > m {
                                cost = cost + a * b * Fp::from_i64(self.cost(s), id);
                            }
                        }
                    }
                    let factor = if i == j { one } else { one + one };
                    norm[r][d] = norm[r][d] + factor * overlap;
                    if r > m {
                        e[r][d] = e[r][d] + factor * cost;
                    }
                }
            }
        }
        for r in m + 1..=n {
            for d in 0..=l / 2 {
                // <w_i|V|w_j>, i+j=r-1. Apply V on the smaller side.
                for (i, applied) in v.iter().enumerate().take(r.div_ceil(2)).skip(r - 1 - m) {
                    let j = r - 1 - i;
                    let mut term = z;
                    for (&s, &a) in applied {
                        if let Some(&b) = w[j].get(&self.rotate(s, d)) {
                            term = term + a * b;
                        }
                    }
                    e[r][d] = e[r][d] + if i == j { term } else { term + term };
                }
                for b in 2..r {
                    for h in 0..l {
                        e[r][d] = e[r][d] - norm[b][h.min(l - h)] * e[r - b][(l + d - h) % l];
                    }
                }
                e[r][(l - d) % l] = e[r][d];
            }
        }
        e[1][0] = e[1][0] - Fp::new(self.l as u64, id) * Fp::new(self.q, id).inv().unwrap();
        e.into_iter().flatten().collect()
    }
}
pub(super) fn supports(q: usize, n: usize) -> Result<(), String> {
    if !(2..=10).contains(&n) || q > 6 || q > 3 && n > 8 {
        return Err("Potts order outside the sparse basis budget".into());
    }
    Ok(())
}
pub(super) fn series(q: usize, pinned: bool, n: usize) -> Result<BoundarySeries, String> {
    supports(q, n)?;
    let ring = |sector, l| {
        let chain = Chain {
            l,
            q: q as u64,
            sector,
            unit: (0..=l).map(|i| (q as u64).pow(i as u32)).collect(),
        };
        // Each order contributes 1/q and at most one reduced resolvent
        // with denominator dividing lcm(1..L). In a momentum and charge
        // fibre the selected level is simple and isolated by one. On
        // |x|=1/(3L), ||xV||≤1/3, hence Cauchy bounds every nonconstant
        // eigenvalue coefficient, and its inverse Fourier transform.
        let common = (1..=l).fold(q, |a, b| a.lcm(&b));
        let den = BigUint::from(q * common).pow(n as u32);
        let height = BigUint::from(3 * l).pow(n as u32);
        lift(&den, &height, |id| chain.ring(id, n))
    };
    let l = n + 1;
    let vac = ring(Sector::Vacuum, l)?;
    let a = ring(Sector::Mobile, l)?;
    let b = ring(Sector::Mobile, l + 1)?;
    let pin = if pinned {
        Some(ring(Sector::Pinned, l)?)
    } else {
        None
    };
    let mut out = BoundarySeries {
        hopping: vec![Polynomial::new(); l],
        ..Default::default()
    };
    for r in 0..=n {
        let zero = R::from_i64(i64::from(r == 0));
        out.density.insert(
            (r, 0),
            vac[r].clone() / R::from_u64(l as u64) - zero.clone(),
        );
        let mut t = unfold(&a[r * l..][..l], &b[r * (l + 1)..][..l + 1]);
        t[0] = t[0].clone() - vac[r].clone() + zero.clone();
        for (p, c) in out.hopping.iter_mut().zip(t) {
            p.insert((r, 0), c);
        }
        if let Some(ref f) = pin {
            out.pinned
                .get_or_insert_default()
                .insert((r, 0), f[r].clone() - vac[r].clone() + zero);
        }
    }
    out.finish();
    Ok(out)
}
