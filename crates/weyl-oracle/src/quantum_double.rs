//! Independent spin and raw edge diagonalization. No gauge fixing and no
//! coset/flux coordinates. A partition is usable only when every row in
//! a cell has identical transition counts into every other cell.
use crate::{
    InconclusiveCause, OracleDiag, Verdict,
    ed::{LanczosOpts, LinOp, lowest_eigenvalue},
};
use std::collections::{BTreeMap, HashMap};
use weyl_num::{Rational, dd::Dd as D};
use weyl_tir::Precision;

pub type Poly = BTreeMap<(usize, usize), Rational>;
#[derive(Debug, Clone)]
pub struct Prediction {
    pub density: Poly,
    pub gap: Poly,
    pub pinned: Option<Poly>,
    /// Nonzero momentum 2π/L for the microscopic cylinder.
    pub other: Option<Poly>,
    pub sign: Option<(Poly, Poly)>,
}
pub struct Cylinder<'a> {
    pub order: usize,
    pub mul: &'a [u32],
    pub inverse: &'a [u32],
    pub subgroup: &'a [u32],
    pub j: usize,
}

fn d(n: usize) -> D {
    D::from_f64(n as f64)
}
struct Block {
    // Diagonal cost, equality count, star and horizontal averaging rows.
    diag: Vec<(usize, usize)>,
    star: Vec<Vec<u32>>,
    horizontal: Vec<Vec<u32>>,
    size: Vec<usize>,
    seed: Vec<D>,
    q: usize,
}
fn sum(row: &[u32], v: &[D]) -> D {
    row.iter().fold(D::ZERO, |s, &i| s + v[i as usize])
}
impl Block {
    fn action(&self, v: &[D], x: D, k: D, unperturbed: bool) -> Vec<D> {
        let inv = D::ONE / d(self.q);
        self.diag
            .iter()
            .enumerate()
            .map(|(i, &(cost, t))| {
                let mut y = -v[i] * d(t) * x;
                if unperturbed {
                    y = y + v[i] * d(cost) - sum(&self.star[i], v) * inv;
                }
                if k != D::ZERO {
                    y = y - sum(&self.horizontal[i], v) * inv * k;
                }
                y
            })
            .collect()
    }
    fn dot(&self, v: &[D]) -> D {
        v.iter()
            .enumerate()
            .fold(D::ZERO, |a, (i, &b)| a + b * self.seed[i] * d(self.size[i]))
    }
    // Taylor coefficients of the finite ED eigenpair. Invert Q-p on the
    // complement by interpolation over its integer spectrum. Orthogonality
    // to the whole resonant level is checked by the residual.
    fn expansion(&self, n: usize, max: usize, p: usize, x: D, k: D) -> Result<Vec<D>, String> {
        let mut w = vec![self.seed.clone()];
        let mut e = vec![d(p)];
        let norm = self.dot(&self.seed);
        for r in 1..=n {
            let mut rhs = self.action(&w[r - 1], x, k, false);
            e.push(self.dot(&rhs) / norm);
            if r == n {
                break;
            }
            for s in 1..=r {
                for (y, &a) in rhs.iter_mut().zip(&w[r - s]) {
                    *y = *y - e[s] * a;
                }
            }
            let mut a = vec![D::ZERO; rhs.len()];
            // Richardson iteration, one exact root for each nonzero level.
            for level in (0..=max).rev().filter(|&s| s != p) {
                let qa = self.action(&a, D::ZERO, D::ZERO, true);
                let inv = D::ONE / (d(level) - d(p));
                for i in 0..a.len() {
                    a[i] = a[i] - (qa[i] - d(p) * a[i] + rhs[i]) * inv;
                }
            }
            let qa = self.action(&a, D::ZERO, D::ZERO, true);
            if qa
                .iter()
                .enumerate()
                .any(|(i, &b)| (b - d(p) * a[i] + rhs[i]).abs().to_f64() > 1e-15)
            {
                return Err(format!("unresolved degenerate ED sector at order {r}"));
            }
            w.push(a);
        }
        Ok(e)
    }
    fn energy(&self, x: D, k: D) -> Result<D, String> {
        let op = Hamiltonian {
            block: self,
            weights: self.size.iter().map(|&n| d(n).sqrt()).collect(),
            x,
            k,
        };
        let start = self
            .seed
            .iter()
            .zip(&op.weights)
            .map(|(&a, &b)| a * b)
            .collect();
        let eigen = lowest_eigenvalue(
            &op,
            start,
            None,
            &LanczosOpts {
                max_vectors: if x.to_f64() < 0.1 { 24 } else { 64 },
                ..Default::default()
            },
        )?;
        if eigen.error > 1e-21 || (x.to_f64() < 0.1 && eigen.start_overlap < 0.9) {
            return Err(format!(
                "unresolved Lanczos level (error {}, overlap {})",
                eigen.error, eigen.start_overlap
            ));
        }
        Ok(eigen.value)
    }
}
struct Hamiltonian<'a> {
    block: &'a Block,
    weights: Vec<D>,
    x: D,
    k: D,
}
impl LinOp<D> for Hamiltonian<'_> {
    fn dim(&self) -> usize {
        self.weights.len()
    }
    fn apply(&self, v: &[D]) -> Vec<D> {
        let a: Vec<_> = v.iter().zip(&self.weights).map(|(&a, &b)| a / b).collect();
        self.block
            .action(&a, self.x, self.k, true)
            .iter()
            .zip(&self.weights)
            .map(|(&a, &b)| a * b)
            .collect()
    }
}

// Potts spin basis modulo translations and permutations fixing colour 0.
// Distinguishing one colour retains the full k=0 standard-representation
// eigenvalue. For a charged defect fix spin 0 and omit its star.
fn canonical(spins: &[u8], pin: bool) -> u64 {
    let l = spins.len();
    (0..if pin { 1 } else { l })
        .map(|offset| {
            let mut labels = [0u64; 8];
            let mut next = 0;
            let mut key = 0;
            for i in 0..l {
                let c = spins[(offset + i) % l] as usize;
                if c != 0 && labels[c] == 0 {
                    next += 1;
                    labels[c] = next;
                }
                key = key * 8 + labels[c];
            }
            key
        })
        .min()
        .unwrap()
}
fn potts(q: usize, l: usize, pin: bool) -> Block {
    let mut ids = HashMap::new();
    let mut states = vec![vec![0u8; l]];
    ids.insert(0, 0);
    let mut b = Block {
        diag: vec![],
        star: vec![],
        horizontal: vec![],
        size: vec![],
        seed: vec![],
        q,
    };
    let mut i = 0;
    while i < states.len() {
        let mut s = states[i].clone();
        let count = (0..l).filter(|&j| s[j] == s[(j + 1) % l]).count();
        b.diag.push((l, count));
        b.seed.push(D::ONE);
        let mut row = vec![];
        for j in usize::from(pin)..l {
            let old = s[j];
            for c in 0..q {
                s[j] = c as u8;
                let id = *ids.entry(canonical(&s, pin)).or_insert_with(|| {
                    states.push(s.clone());
                    states.len() as u32 - 1
                });
                row.push(id);
            }
            s[j] = old;
        }
        b.star.push(row);
        i += 1;
    }
    // Detailed balance of the undirected single-spin graph fixes the
    // multiplicities, including shorter translation orbits.
    b.size = vec![1; states.len()];
    for i in 0..states.len() {
        for &j in &b.star[i] {
            let j = j as usize;
            if j > i {
                let m = b.star[i].iter().filter(|&&a| a as usize == j).count();
                let n = b.star[j].iter().filter(|&&a| a as usize == i).count();
                b.size[j] = b.size[i] * m / n;
            }
        }
    }
    b
}

#[derive(Clone, Copy)]
enum Mode {
    Vacuum,
    Mobile,
    Other,
    Pinned,
    Sign,
    SignOther,
}
impl Cylinder<'_> {
    fn block(&self, l: usize, mode: Mode) -> Block {
        let q = self.order;
        let dim = q.pow(2 * l as u32);
        let mul = |a: usize, b: usize| self.mul[a * q + b] as usize;
        let inv = |a: usize| self.inverse[a] as usize;
        let even = |a| a == 0 || mul(a, a) != 0;
        let regular_s3 = q == 6
            && self.subgroup.len() == 1
            && (1..q).any(|a| (1..q).any(|b| mul(a, b) != mul(b, a)));
        let cycle = (1..q).find(|&a| even(a));
        let mut diag = vec![];
        let mut seed = vec![];
        let mut stars = Vec::with_capacity(dim * l * q);
        let mut shifts = Vec::with_capacity(dim * l * q);
        let mut classes = vec![];
        let mut labels = HashMap::new();
        for s in 0..dim {
            let pow = |j: usize| q.pow(j as u32);
            let edge = |j: usize| s / pow(j) % q;
            let mut flux = 0;
            let mut count = 0;
            let mut a = 0i32;
            for i in 0..l {
                let prev = (i + l - 1) % l;
                let h = edge(i);
                let u = edge(l + i);
                // Oriented bottom, right vertical, fixed top, left vertical.
                flux += usize::from(mul(mul(h, edge(l + (i + 1) % l)), inv(u)) != 0);
                count += usize::from(self.subgroup.contains(&(h as u32)));
                let c = if self.subgroup.contains(&(u as u32)) {
                    q / self.subgroup.len()
                } else {
                    0
                };
                let sign = if even(u) { 1 } else { -1 };
                let colour = if regular_s3 {
                    i32::from(u == 0) - i32::from(Some(u) == cycle)
                } else {
                    c as i32 - 1
                };
                a += match mode {
                    Mode::Vacuum => 1,
                    Mode::Mobile => colour,
                    Mode::Sign => sign,
                    Mode::SignOther => sign * if i == 0 { l as i32 - 1 } else { -1 },
                    Mode::Other => colour * if i == 0 { l as i32 - 1 } else { -1 },
                    Mode::Pinned => {
                        i32::from(i == 0)
                            * (i32::from(u == 0) - i32::from(u == self.subgroup[1] as usize))
                    }
                };
                for r in 0..q {
                    let shifted = s - h * pow(i) + mul(r, h) * pow(i);
                    shifts.push(shifted as u32);
                    let star = shifted - u * pow(l + i) - edge(prev) * pow(prev)
                        + mul(r, u) * pow(l + i)
                        + mul(edge(prev), inv(r)) * pow(prev);
                    stars.push(star as u32);
                }
            }
            diag.push((l + self.j * flux, count));
            seed.push(if flux == 0 { a } else { 0 });
            let id = labels.len() as u32;
            classes.push(*labels.entry((diag[s], seed[s])).or_insert(id));
        }
        // Equitable refinement of the raw |G|^(2L) graph. Retain one row
        // per final class. Neither the labels nor the graph assume flatness.
        let mut n = labels.len();
        let row = |s: usize, edges: &[u32], ids: &[u32]| {
            let mut v = [0u32; 18];
            for (a, &t) in v.iter_mut().zip(&edges[s * l * q..][..l * q]) {
                *a = ids[t as usize];
            }
            v[..l * q].sort_unstable();
            v
        };
        loop {
            let mut ids = HashMap::new();
            let next: Vec<_> = (0..dim)
                .map(|s| {
                    let key = (
                        classes[s],
                        row(s, &stars, &classes),
                        row(s, &shifts, &classes),
                    );
                    let index = ids.len() as u32;
                    *ids.entry(key).or_insert(index)
                })
                .collect();
            classes = next;
            if n == ids.len() {
                break;
            }
            n = ids.len();
        }
        let mut b = Block {
            diag: vec![],
            star: vec![],
            horizontal: vec![],
            size: vec![0; n],
            seed: vec![],
            q,
        };
        for (s, &i) in classes.iter().enumerate() {
            if b.size[i as usize] == 0 {
                b.diag.push(diag[s]);
                b.seed.push(D::from_f64(seed[s] as f64));
                b.star.push(row(s, &stars, &classes)[..q * l].to_vec());
                b.horizontal
                    .push(row(s, &shifts, &classes)[..q * l].to_vec());
            }
            b.size[i as usize] += 1;
        }
        b
    }
}

fn failure(name: &str, r: usize, message: String) -> Verdict {
    Verdict::Fail(OracleDiag {
        kind: crate::FailureKind::DerivationRefuted,
        oracle: "quantum double ED".into(),
        observable: name.into(),
        message,
        residual_slope: None,
        expected_slope: None,
        first_bad_order: Some(r as u32),
        precision: Precision::DoubleDouble,
        hints: vec![],
        counterexample: None,
    })
}
fn undecided(reason: String) -> Verdict {
    Verdict::Inconclusive {
        cause: InconclusiveCause::Arithmetic,
        reason,
    }
}
fn ray(poly: &Poly, r: usize, x: D, k: D) -> D {
    let mut sum = D::ZERO;
    for (&(a, b), v) in poly {
        if a + b == r {
            let mut c = D::from_rational(v);
            for _ in 0..a {
                c = c * x;
            }
            for _ in 0..b {
                c = c * k;
            }
            sum = sum + c;
        }
    }
    sum
}
fn check_ray(name: &str, values: &[D], poly: &Poly, x: D, k: D) -> Result<(), Box<Verdict>> {
    for (r, &v) in values.iter().enumerate() {
        let diff = (v - ray(poly, r, x, k)).abs().to_f64();
        if !diff.is_finite() || diff > 1e-15 {
            return Err(Box::new(failure(
                name,
                r,
                format!(
                    "ED discrepancy {diff:e} on ray ({},{})",
                    x.to_f64(),
                    k.to_f64()
                ),
            )));
        }
    }
    Ok(())
}
fn difference(e: &[D], vac: &[D]) -> Vec<D> {
    e.iter().zip(vac).map(|(&a, &b)| a - b).collect()
}
fn density(vac: &[D], l: usize) -> Vec<D> {
    let mut e: Vec<_> = vac.iter().map(|&a| a / d(l)).collect();
    e[0] = e[0] - D::ONE;
    e
}

fn potts_supported(q: usize, n: usize) -> bool {
    (2..=6).contains(&q) && (2..=10).contains(&n) && (q <= 3 || n <= 8)
}
fn edge_supported(q: usize, j: usize, n: usize, l: usize) -> bool {
    (2..=3).contains(&l) && (2..=6).contains(&q) && (1..=8).contains(&j) && (1..=6).contains(&n)
}
pub fn supports(
    group: &weyl_group::FinGroup,
    subgroup: &[u32],
    j: u32,
    pure: u32,
    total: u32,
    compare: u32,
) -> Result<(), String> {
    if subgroup.is_empty() || !potts_supported(group.order as usize / subgroup.len(), pure as usize)
    {
        return Err("Potts basis exceeds budget".into());
    }
    if !edge_supported(
        group.order as usize,
        j as usize,
        total as usize,
        compare as usize,
    ) {
        return Err("raw double-double ED supports L=2,3, |G|≤6, J=1–8 and total order 1–6".into());
    }
    Ok(())
}

pub fn stage_a(q: usize, n: usize, p: &Prediction) -> Verdict {
    if !potts_supported(q, n) {
        return undecided("Potts basis exceeds budget".into());
    }
    let run = || -> Result<(), Box<Verdict>> {
        let l = n + 1;
        let mut b = potts(q, l, false);
        let vac = b.expansion(n, l, 0, D::ONE, D::ZERO).map_err(undecided)?;
        check_ray(
            "Potts density",
            &density(&vac, l),
            &p.density,
            D::ONE,
            D::ZERO,
        )?;
        // The graph is stored in BFS order from the all-zero string.
        // Distance counts nonzero spins even after taking the quotient.
        let mut distance = vec![usize::MAX; b.star.len()];
        distance[0] = 0;
        for i in 0..b.star.len() {
            for &j in &b.star[i] {
                distance[j as usize] = distance[j as usize].min(distance[i] + 1);
            }
        }
        for (a, s) in b.seed.iter_mut().zip(distance) {
            *a = d((l - s) * q) - d(l);
        }
        let e = b.expansion(n, l, 1, D::ONE, D::ZERO).map_err(undecided)?;
        check_ray("Potts gap", &difference(&e, &vac), &p.gap, D::ONE, D::ZERO)?;
        if let Some(pin) = &p.pinned {
            let e = potts(q, l, true)
                .expansion(n, l, 1, D::ONE, D::ZERO)
                .map_err(undecided)?;
            check_ray("pinned gap", &difference(&e, &vac), pin, D::ONE, D::ZERO)?;
        }
        Ok(())
    };
    run().map_or_else(|v| *v, |()| Verdict::Pass)
}
impl Cylinder<'_> {
    pub fn verify(&self, l: usize, n: usize, p: &Prediction) -> Verdict {
        let q = self.order;
        if !edge_supported(q, self.j, n, l)
            || self.mul.len() != q * q
            || self.inverse.len() != q
            || self
                .mul
                .iter()
                .chain(self.inverse)
                .chain(self.subgroup)
                .any(|&a| a as usize >= q)
            || self.subgroup.first() != Some(&0)
            || self.subgroup.len() >= q
            || !self.subgroup.windows(2).all(|pair| pair[0] < pair[1])
            || p.pinned.is_some() != (self.subgroup.len() > 1)
        {
            return undecided("unsupported cylinder dimensions or group data".into());
        }
        let mul = |a: usize, b: usize| self.mul[a * q + b] as usize;
        if (0..q).any(|a| {
            mul(a, 0) != a
                || mul(0, a) != a
                || mul(a, self.inverse[a] as usize) != 0
                || (0..q).any(|b| (0..q).any(|c| mul(a, mul(b, c)) != mul(mul(a, b), c)))
        }) || self.subgroup.iter().any(|&a| {
            self.subgroup.iter().any(|&b| {
                !self
                    .subgroup
                    .contains(&(mul(a as usize, b as usize) as u32))
            })
        }) {
            return undecided("invalid group or subgroup".into());
        }
        let run = || -> Result<(), Box<Verdict>> {
            let mut modes = vec![
                (Mode::Vacuum, "density", &p.density),
                (Mode::Mobile, "gap", &p.gap),
            ];
            if let Some(other) = &p.other {
                modes.push((Mode::Other, "nonzero momentum", other));
            }
            if let Some(pin) = &p.pinned {
                modes.push((Mode::Pinned, "pinned", pin));
            }
            if let Some((zero, other)) = &p.sign {
                modes.push((Mode::Sign, "sign gap", zero));
                modes.push((Mode::SignOther, "sign nonzero momentum", other));
            }
            let mut vacuum = vec![];
            for (mode, name, poly) in modes {
                let b = self.block(l, mode);
                let particle = usize::from(!matches!(mode, Mode::Vacuum));
                // n+1 distinct directions determine every homogeneous piece.
                for i in 0..=n {
                    let x = D::ONE;
                    let k = (d(i) * d(2) - d(n)) / d(n);
                    let values = b
                        .expansion(n, l * (self.j + 1), particle, x, k)
                        .map_err(undecided)?;
                    let prediction = if particle == 0 {
                        vacuum.push(values.clone());
                        density(&values, l)
                    } else {
                        difference(&values, &vacuum[i])
                    };
                    check_ray(name, &prediction, poly, x, k)?;
                    // Independent nonzero-coupling Lanczos residual test.
                    if i == 0 || i == n {
                        let mut prev = None;
                        for scale in [128, 256, 512] {
                            let t = D::ONE / d(scale);
                            let ed = b.energy(x * t, k * t).map_err(undecided)?;
                            let series = values.iter().rev().fold(D::ZERO, |a, &v| a * t + v);
                            let residual = (ed - series).abs().to_f64();
                            if let Some(last) = prev
                                && residual > 1e-20
                                && residual * 2f64.powf(n as f64 + 0.5) > last
                            {
                                return Err(Box::new(undecided(format!(
                                    "{name} Lanczos residual {residual:e} has no stable order-{} window",
                                    n + 1
                                ))));
                            }
                            prev = Some(residual);
                        }
                    }
                }
            }
            Ok(())
        };
        run().map_or_else(|v| *v, |()| Verdict::Pass)
    }
}

/// Submitted values at the two inequivalent momenta of a two- or three-cell ring.
#[derive(Debug, Clone)]
pub struct DoubleRingSubmission {
    pub circumference: u32,
    pub prediction: Prediction,
}

pub struct DoubleRequest<'a> {
    pub density: &'a str,
    pub dispersion: &'a str,
    pub gap: &'a str,
    pub pure_order: u32,
    pub total_order: u32,
    pub circumference: u32,
}

pub struct DoubleCoverage {
    pub pure: Option<u32>,
    pub pure_hopping: Option<u32>,
    pub mixed: Option<u32>,
    pub mixed_hopping: Option<u32>,
}

pub struct DoubleCheck {
    pub verdict: Verdict,
    pub results: Vec<(String, Verdict)>,
    pub coverage: DoubleCoverage,
}

fn coeff(poly: &Poly, key: (usize, usize)) -> Rational {
    poly.get(&key).cloned().unwrap_or_default()
}

struct Band {
    gap: Poly,
    hops: Vec<Poly>,
}

impl Band {
    fn zero(&self, key: (usize, usize)) -> Rational {
        self.hops
            .iter()
            .enumerate()
            .fold(Rational::zero(), |sum, (d, t)| {
                sum + coeff(t, key) * Rational::from_i64(if d == 0 { 1 } else { 2 })
            })
    }
    fn folded(&self, key: (usize, usize), l: usize) -> Rational {
        self.hops
            .iter()
            .enumerate()
            .fold(Rational::zero(), |sum, (d, t)| {
                // 2 cos(2πd/L), with only one on-site term.
                let factor = if d == 0 {
                    1
                } else if d % l == 0 {
                    2
                } else if l == 2 {
                    -2
                } else {
                    -1
                };
                sum + coeff(t, key) * Rational::from_i64(factor)
            })
    }
}

fn fermions(n: u32, density: &Poly, band: &Band) -> Verdict {
    use crate::FreeFermionOracle as F;
    let half = Rational::new_i64(1, 2).unwrap();
    for i in 0..=n {
        let key = (i as usize, 0);
        let e = F::exact_e0_coeff(i) * half.clone()
            - if i < 2 {
                half.clone()
            } else {
                Rational::zero()
            };
        if coeff(density, key) != e || coeff(&band.gap, key) != F::exact_gap_coeff(i) * half.clone()
        {
            return failure(
                "density or gap",
                key.0,
                format!("free-fermion disagreement at order {i}"),
            );
        }
        for (d, t) in band.hops.iter().enumerate() {
            if coeff(t, key) != F::exact_hopping_coeff(d as i32, i) * half.clone() {
                return failure(
                    "hopping",
                    key.0,
                    format!("free-fermion disagreement at order {i}, distance {d}"),
                );
            }
        }
    }
    Verdict::Pass
}

struct Thermodynamic {
    density: Poly,
    pinned: Option<Poly>,
    mobile: Band,
    sign: Option<Band>,
}

impl Thermodynamic {
    fn compare_ring(&self, l: usize, n: usize, f: &Prediction) -> Result<Verdict, String> {
        let missing = || format!("incomplete ring submission for L={l}");
        let mut bands = vec![(&self.mobile, &f.gap, f.other.as_ref().ok_or_else(missing)?)];
        if let Some(s) = &self.sign {
            let (zero, other) = f.sign.as_ref().ok_or_else(missing)?;
            bands.push((s, zero, other));
        }
        if self.pinned.is_some() && f.pinned.is_none() {
            return Err(missing());
        }

        for r in 0..=n {
            for k in 0..=r {
                let key = (r - k, k);
                if r < l
                    && (coeff(&self.density, key) != coeff(&f.density, key)
                        || self
                            .pinned
                            .as_ref()
                            .zip(f.pinned.as_ref())
                            .is_some_and(|(u, v)| coeff(u, key) != coeff(v, key)))
                {
                    return Ok(failure(
                        "density or pinned gap",
                        r,
                        format!("pre-wrap mismatch on L={l} at {key:?}"),
                    ));
                }
                for (band, zero, other) in &bands {
                    if band.zero(key) != coeff(&band.gap, key)
                        || r < l
                            && (coeff(&band.gap, key) != coeff(zero, key)
                                || band.folded(key, l) != coeff(other, key))
                    {
                        return Ok(failure(
                            "dispersion",
                            r,
                            format!("dispersion mismatch on L={l} at {key:?}"),
                        ));
                    }
                }
            }
        }
        Ok(Verdict::Pass)
    }
}

/// Read the submitted thermodynamic series and finite rings. A missing table
/// differs from a zero coefficient in a sparse table.
pub fn check(
    model: Option<&weyl_sir::CylinderModel>,
    p: DoubleRequest<'_>,
    series: impl Fn(&str, bool) -> Option<Poly>,
    rings: &[DoubleRingSubmission],
) -> DoubleCheck {
    let mut results = vec![];
    let q = model.and_then(|m| (m.group.order as usize).checked_div(m.subgroup.len()));
    let mut run = || -> Result<(), String> {
        if p.circumference < 2 {
            return Err("edge ED requires at least one ring of circumference >= 2".into());
        }
        let m = model.ok_or("missing cylinder")?;
        let q = q.ok_or("missing subgroup")?;
        let pinned = m.subgroup.len() > 1;
        let sign = q == 6 && m.group.order == 6 && !m.group.is_abelian();
        let read =
            |name: &str, pure| series(name, pure).ok_or_else(|| format!("missing series {name}"));
        let band = |suffix: &str, pure: bool| -> Result<Band, String> {
            let n = if pure { p.pure_order } else { p.total_order };
            Ok(Band {
                gap: read(&format!("{}{suffix}", p.gap), pure)?,
                hops: (0..=n)
                    .map(|d| read(&format!("{}{suffix}.t[{d}]", p.dispersion), pure))
                    .collect::<Result<_, _>>()?,
            })
        };
        let pin = |pure, results: &mut Vec<(String, Verdict)>| -> Result<Option<Poly>, String> {
            if !pinned {
                return Ok(None);
            }
            let gap = read(&format!("{}.pinned", p.gap), pure)?;
            let hop = read(&format!("{}.pinned.t[0]", p.dispersion), pure)?;
            if let Some(order) = gap
                .keys()
                .chain(hop.keys())
                .filter(|&&k| coeff(&gap, k) != coeff(&hop, k))
                .map(|k| k.0 + k.1)
                .min()
            {
                // The pinned band has only an on-site amplitude.
                results.push((
                    "pinned".into(),
                    failure(
                        "pinned hopping",
                        order,
                        "pinned amplitude differs from gap".into(),
                    ),
                ));
            }
            Ok(Some(gap))
        };
        let a = band("", true)?;
        let potts = Prediction {
            density: read(p.density, true)?,
            gap: a.gap.clone(),
            pinned: pin(true, &mut results)?,
            other: None,
            sign: None,
        };
        results.push(("Potts ED".into(), stage_a(q, p.pure_order as usize, &potts)));
        if let Some(r) =
            (0..=p.pure_order as usize).find(|&r| a.zero((r, 0)) != coeff(&a.gap, (r, 0)))
        {
            results.push((
                "dispersion".into(),
                failure(
                    "Potts dispersion",
                    r,
                    "zero-momentum hopping sum differs from gap".into(),
                ),
            ));
        }
        if q == 2 {
            results.push((
                "free fermions".into(),
                fermions(p.pure_order, &potts.density, &a),
            ));
        }
        let bulk = Thermodynamic {
            density: read(p.density, false)?,
            mobile: band("", false)?,
            pinned: pin(false, &mut results)?,
            sign: sign.then(|| band(".sign", false)).transpose()?,
        };
        let raw = Cylinder {
            order: m.group.order as usize,
            mul: &m.group.mul,
            inverse: &m.group.inv,
            subgroup: &m.subgroup,
            j: m.bulk_gap as usize,
        };
        for l in 2..=p.circumference {
            let missing = || format!("missing ring submission for L={l}");
            let f = &rings
                .iter()
                .find(|r| r.circumference == l)
                .ok_or_else(missing)?
                .prediction;
            let l = l as usize;
            let n = p.total_order as usize;
            let comparison = bulk.compare_ring(l, n, f)?;
            if !comparison.is_pass() {
                results.push((format!("dispersion and pre-wrap L={l}"), comparison));
                return Ok(());
            }
            results.push((format!("raw edge ED L={l}"), raw.verify(l, n, f)));
        }
        Ok(())
    };
    if let Err(reason) = run() {
        results.push((
            "cylinder inputs".into(),
            Verdict::Inconclusive {
                cause: InconclusiveCause::MissingInput,
                reason,
            },
        ));
    }
    let verdict = results
        .iter()
        .map(|(_, v)| v)
        .min_by_key(|v| match v {
            Verdict::Fail(d) => (0, d.first_bad_order),
            Verdict::Pass => (2, None),
            _ => (1, None),
        })
        .cloned()
        .unwrap_or(Verdict::Pass);
    let pure = verdict.is_pass().then_some(p.pure_order);
    let mixed = verdict
        .is_pass()
        .then_some(p.total_order.min(p.circumference.saturating_sub(1)));
    DoubleCheck {
        verdict,
        results,
        coverage: DoubleCoverage {
            pure,
            pure_hopping: pure.filter(|_| q == Some(2)),
            mixed,
            // At order two the L=3 momenta alias t[1] and t[2].
            mixed_hopping: mixed.map(|r| r.min(1)),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_cylinder_range_has_no_coverage() {
        for circumference in [0, 1] {
            let report = check(
                None,
                DoubleRequest {
                    density: "e",
                    dispersion: "w",
                    gap: "gap",
                    pure_order: 2,
                    total_order: 2,
                    circumference,
                },
                |_, _| unreachable!(),
                &[],
            );
            assert!(
                matches!(report.verdict, Verdict::Inconclusive {ref reason, ..} if reason.contains("circumference"))
            );
            assert!(report.coverage.mixed.is_none());
        }
    }
    #[test]
    fn potts_self_duality() {
        for q in [2, 3, 6] {
            let b = potts(q, 8, false);
            let a = b.energy(d(2), D::ZERO).unwrap() - d(8);
            let c = b.energy(D::ONE / d(2), D::ZERO).unwrap() - d(8);
            assert!((a - d(2) * c).abs().to_f64() < 1e-17);
        }
    }
}
