//! Proven degree bounds for pCUT series coefficients as rational functions of one positive
//! integer parameter of `H₀` (the `J` of a two-scale model), for the exact `J → ∞` limit.
//!
//! When every `H₀` weight is affine in `J`, each `ΔQ` a perturbation operator can cause is a
//! physical energy `a + bJ` (a [`LinForm`]). The amplitudes `⟨target|T(m)|root⟩` do not
//! depend on `J`; only the coefficients `C(m)` do, through their energies. Running the
//! Knetter–Uhrig flow over these forms instead of numbers, while keeping only a bound on
//! each coefficient's denominator (a product of forms) and on its numerator degree, gives
//! for every order `k` a polynomial `D_k(J)` and a degree `n_k` such that every order-`k`
//! series coefficient times `D_k(J)` is a polynomial in `J` of degree at most `n_k`, for
//! every `J > J*`. Above `J*` every sign the flow branches on is that of the form's leading
//! term, no two distinct `ΔQ` forms coincide and no sum of up to `k` forms vanishes unless it
//! vanishes identically, so the flow's resonance structure is the generic one.
//!
//! The bound only ever overestimates: coefficients that cancel are kept, so `D_k` is a
//! multiple of the true denominator and `n_k` is at least the true numerator degree. That is
//! all an exact reconstruction from samples at `J > J*` needs
//! ([`weyl_num::interp::interpolate_with_denominator`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use num_integer::Integer;
use weyl_num::Rational;
use weyl_num::interp::UPoly;

/// The energy `a + b·J`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LinForm {
    pub a: i64,
    pub b: i64,
}

impl LinForm {
    pub const ZERO: LinForm = LinForm { a: 0, b: 0 };

    pub fn new(a: i64, b: i64) -> Self {
        Self { a, b }
    }

    pub fn is_zero(self) -> bool {
        self.a == 0 && self.b == 0
    }

    pub fn eval(self, j: i64) -> i128 {
        i128::from(self.a) + i128::from(self.b) * i128::from(j)
    }

    fn checked_add(self, o: Self) -> Option<Self> {
        Some(Self {
            a: self.a.checked_add(o.a)?,
            b: self.b.checked_add(o.b)?,
        })
    }

    fn neg(self) -> Self {
        Self {
            a: -self.a,
            b: -self.b,
        }
    }

    /// The sign for every large enough `J`.
    pub fn sign_large(self) -> i64 {
        if self.b != 0 {
            self.b.signum()
        } else {
            self.a.signum()
        }
    }

    /// `|self|` for every large enough `J`.
    fn abs_large(self) -> Self {
        if self.sign_large() < 0 {
            self.neg()
        } else {
            self
        }
    }

    /// The smallest integer above which the form has no root (its sign is
    /// [`LinForm::sign_large`] and it is nonzero), or `None` for a constant form.
    fn root_floor(self) -> Option<i64> {
        if self.b == 0 {
            return None;
        }
        // root −a/b; every J > floor(−a/b) is strictly past it.
        Some(Integer::div_floor(&(-self.a), &self.b))
    }

    /// The primitive form with positive `J` coefficient that divides `self` up to a
    /// constant, or `None` for a constant form (a constant factor costs no degree in `J`).
    fn primitive(self) -> Option<Self> {
        if self.b == 0 {
            return None;
        }
        let g = self.a.gcd(&self.b);
        let s = self.b.signum();
        Some(Self {
            a: s * self.a / g,
            b: s * self.b / g,
        })
    }
}

impl fmt::Display for LinForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.a, self.b) {
            (a, 0) => write!(f, "{a}"),
            (0, 1) => write!(f, "J"),
            (0, b) => write!(f, "{b}J"),
            (a, 1) => write!(f, "J{a:+}"),
            (a, b) => write!(f, "{b}J{a:+}"),
        }
    }
}

/// A coefficient of the form `N(J) / ∏ f^e` with `deg N ≤ num`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Bound {
    den: BTreeMap<LinForm, u32>,
    num: u32,
}

impl Bound {
    fn one() -> Self {
        Self::default()
    }

    fn den_degree(&self) -> u32 {
        self.den.values().sum()
    }

    /// A bound for `self + other`: over the lcm of the denominators.
    fn add(&self, other: &Self) -> Self {
        let mut den = self.den.clone();
        for (f, &e) in &other.den {
            let slot = den.entry(*f).or_insert(0);
            *slot = (*slot).max(e);
        }
        let d: u32 = den.values().sum();
        let num = (self.num + d - self.den_degree()).max(other.num + d - other.den_degree());
        Self { den, num }
    }

    fn mul(&self, other: &Self) -> Self {
        let mut den = self.den.clone();
        for (f, &e) in &other.den {
            *den.entry(*f).or_insert(0) += e;
        }
        Self {
            den,
            num: self.num + other.num,
        }
    }

    fn divide(mut self, f: LinForm) -> Self {
        if let Some(p) = f.primitive() {
            *self.den.entry(p).or_insert(0) += 1;
        }
        self
    }
}

fn add_into(slot: &mut Option<Bound>, b: &Bound) {
    *slot = Some(match slot.take() {
        Some(s) => s.add(b),
        None => b.clone(),
    });
}

/// A flow function `Σ c_{p,q} l^p e^{−q l}` with `q` a form, holding only coefficient bounds.
type SymFlow = BTreeMap<(LinForm, u32), Bound>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JLimitError {
    Overflow(String),
    Empty,
}

impl fmt::Display for JLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JLimitError::Overflow(what) => write!(f, "overflow in {what}"),
            JLimitError::Empty => write!(f, "no ΔQ forms"),
        }
    }
}

impl std::error::Error for JLimitError {}

/// The bound for one order `k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderBound {
    pub order: u32,
    /// Primitive forms (positive `J` coefficient) with their multiplicities in `D_k`.
    pub den: Vec<(LinForm, u32)>,
    /// Every order-`k` coefficient times `D_k(J)` has degree at most this in `J`.
    pub num_deg: u32,
    /// Number of `ΔQ` form sequences of length `k` with identically vanishing sum.
    pub sequences: u64,
}

impl OrderBound {
    pub fn den_degree(&self) -> u32 {
        self.den.iter().map(|(_, e)| e).sum()
    }

    /// `D_k(J)` as a polynomial.
    pub fn den_poly(&self) -> UPoly {
        let factors: Vec<(Rational, Rational, u32)> = self
            .den
            .iter()
            .map(|(f, e)| (Rational::from_i64(f.a), Rational::from_i64(f.b), *e))
            .collect();
        UPoly::product_of_linear(&factors)
    }
}

/// The bounds for every order through `max_order`, and the threshold `J*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyBounds {
    pub orders: Vec<OrderBound>,
    /// Every `J > j_star` has the generic resonance structure.
    pub j_star: i64,
}

impl FamilyBounds {
    /// The fewest samples at `J > J*` that determine every order's coefficients.
    pub fn samples_needed(&self) -> u32 {
        self.orders.iter().map(|o| o.num_deg + 1).max().unwrap_or(1)
    }
}

/// Bounds for the coefficients of series built from pCUT coefficients over the `ΔQ` forms
/// `forms` (closed under negation is not required; it is taken), through `max_order`.
///
/// `extra_roots` are further forms whose sign must be generic (the `H₀` term energies).
pub fn family_bounds(
    forms: &[LinForm],
    extra_roots: &[LinForm],
    max_order: u32,
) -> Result<FamilyBounds, JLimitError> {
    let mut s: BTreeSet<LinForm> = BTreeSet::new();
    for &f in forms {
        s.insert(f);
        s.insert(f.neg());
    }
    if s.is_empty() {
        return Err(JLimitError::Empty);
    }
    let alphabet: Vec<LinForm> = s.into_iter().collect();
    let mut roots = RootTracker::default();
    for &f in extra_roots {
        roots.see(f);
    }
    // reach[r] = every sum of exactly r letters.
    let mut reach: Vec<BTreeSet<LinForm>> = vec![BTreeSet::from([LinForm::ZERO])];
    for r in 1..=max_order as usize {
        let mut next = BTreeSet::new();
        for p in &reach[r - 1] {
            for &f in &alphabet {
                let q = p
                    .checked_add(f)
                    .ok_or_else(|| JLimitError::Overflow("ΔQ sums".to_string()))?;
                next.insert(q);
            }
        }
        for &q in &next {
            roots.see(q);
        }
        reach.push(next);
    }
    // Pairwise differences of letters are sums of two letters (the alphabet is symmetric).
    let mut tracker = Tracker {
        alphabet: &alphabet,
        memo: HashMap::new(),
        roots,
    };
    let mut orders = vec![OrderBound {
        order: 0,
        den: Vec::new(),
        // The unperturbed energies are affine in J.
        num_deg: 1,
        sequences: 1,
    }];
    for k in 1..=max_order as usize {
        let mut total: Option<Bound> = None;
        let mut count = 0u64;
        let mut seq = Vec::with_capacity(k);
        tracker.enumerate(k, LinForm::ZERO, &reach, &mut seq, &mut |t, seq| {
            count += 1;
            if let Some(b) = t.limit(seq) {
                add_into(&mut total, &b);
            }
        });
        let b = total.unwrap_or_default();
        orders.push(OrderBound {
            order: k as u32,
            den: b.den.iter().map(|(f, e)| (*f, *e)).collect(),
            num_deg: b.num,
            sequences: count,
        });
    }
    let j_star = tracker.roots.j_star();
    Ok(FamilyBounds { orders, j_star })
}

#[derive(Default)]
struct RootTracker {
    max_floor: Option<i64>,
}

impl RootTracker {
    fn see(&mut self, f: LinForm) {
        if let Some(r) = f.root_floor() {
            self.max_floor = Some(self.max_floor.map_or(r, |m| m.max(r)));
        }
    }

    fn j_star(&self) -> i64 {
        // J is a positive integer: J* ≥ 0 means J ≥ 1.
        self.max_floor.unwrap_or(0).max(0)
    }
}

struct Tracker<'a> {
    alphabet: &'a [LinForm],
    memo: HashMap<Vec<u16>, SymFlow>,
    roots: RootTracker,
}

impl Tracker<'_> {
    /// Every sequence of `remaining` more letters that brings `partial` back to zero.
    fn enumerate(
        &mut self,
        remaining: usize,
        partial: LinForm,
        reach: &[BTreeSet<LinForm>],
        seq: &mut Vec<u16>,
        visit: &mut dyn FnMut(&mut Self, &[u16]),
    ) {
        if remaining == 0 {
            if partial.is_zero() {
                let s = seq.clone();
                visit(self, &s);
            }
            return;
        }
        for (i, &f) in self.alphabet.iter().enumerate() {
            let Some(p) = partial.checked_add(f) else {
                continue;
            };
            if !reach[remaining - 1].contains(&p.neg()) {
                continue;
            }
            seq.push(i as u16);
            self.enumerate(remaining - 1, p, reach, seq, visit);
            seq.pop();
        }
    }

    fn sum(&self, seq: &[u16]) -> LinForm {
        seq.iter().fold(LinForm::ZERO, |acc, &i| {
            acc.checked_add(self.alphabet[i as usize])
                .expect("sums bounded by the reach sets")
        })
    }

    /// `lim_{l→∞} F(l; m)`: the `q ≡ 0`, `p = 0` part.
    fn limit(&mut self, seq: &[u16]) -> Option<Bound> {
        let f = self.flow(seq);
        f.get(&(LinForm::ZERO, 0)).cloned()
    }

    fn flow(&mut self, seq: &[u16]) -> SymFlow {
        if let Some(f) = self.memo.get(seq) {
            return f.clone();
        }
        let out = if seq.len() == 1 {
            let q = self.alphabet[seq[0] as usize].abs_large();
            SymFlow::from([((q, 0), Bound::one())])
        } else {
            let mut rhs = SymFlow::new();
            for split in 1..seq.len() {
                let (l, r) = seq.split_at(split);
                let sd = self.sum(l).sign_large() - self.sum(r).sign_large();
                if sd == 0 {
                    continue;
                }
                let fl = self.flow(l);
                let fr = self.flow(r);
                for ((ql, pl), bl) in &fl {
                    for ((qr, pr), br) in &fr {
                        let q = ql.checked_add(*qr).expect("bounded exponents");
                        merge(&mut rhs, (q, pl + pr), &bl.mul(br));
                    }
                }
            }
            let mu = self.sum(seq).abs_large();
            self.roots.see(self.sum(seq));
            self.integrate(mu, &rhs)
        };
        self.memo.insert(seq.to_vec(), out.clone());
        out
    }

    fn integrate(&mut self, mu: LinForm, rhs: &SymFlow) -> SymFlow {
        let mut out = SymFlow::new();
        let mut groups: BTreeMap<LinForm, BTreeMap<u32, &Bound>> = BTreeMap::new();
        for ((q, p), b) in rhs {
            groups.entry(*q).or_default().insert(*p, b);
        }
        for (q, group) in groups {
            if q == mu {
                for (p, b) in group {
                    merge(&mut out, (mu, p + 1), b);
                }
                continue;
            }
            let alpha = LinForm {
                a: q.a - mu.a,
                b: q.b - mu.b,
            };
            self.roots.see(alpha);
            let p_max = *group.keys().next_back().expect("nonempty group");
            let mut c: Option<Bound> = None;
            for r in (0..=p_max).rev() {
                let mut numer = c.take();
                if let Some(b) = group.get(&r) {
                    add_into(&mut numer, b);
                }
                c = numer.map(|n| n.divide(alpha));
                if let Some(ref cb) = c {
                    merge(&mut out, (q, r), cb);
                }
            }
            if let Some(cb) = c {
                merge(&mut out, (mu, 0), &cb);
            }
        }
        out
    }
}

fn merge(out: &mut SymFlow, key: (LinForm, u32), b: &Bound) {
    match out.get_mut(&key) {
        Some(slot) => *slot = slot.add(b),
        None => {
            out.insert(key, b.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::solve_flow_sequence;

    #[test]
    fn order_two_has_the_bulk_pole() {
        // A boundary energy 2 and a bulk energy 2J, with their sum.
        let forms = [LinForm::new(2, 0), LinForm::new(0, 2), LinForm::new(2, 2)];
        let fb = family_bounds(&forms, &[], 4).unwrap();
        // (±2, ∓2), (±2J, ∓2J), (±(2J+2), ∓(2J+2)).
        assert_eq!(fb.orders[2].sequences, 6);
        let den = &fb.orders[2].den;
        assert!(den.contains(&(LinForm::new(0, 1), 1)), "{den:?}");
        assert!(den.contains(&(LinForm::new(1, 1), 1)), "{den:?}");
        assert_eq!(fb.orders[2].num_deg, 2);
    }

    /// Per-sequence: the numeric coefficient at many `J` is interpolated exactly by a
    /// polynomial of degree ≤ n over D(J).
    #[test]
    fn single_sequences_reconstruct_exactly() {
        let alphabet = [LinForm::new(2, 0), LinForm::new(0, 2), LinForm::new(2, 2)];
        let fb = family_bounds(&alphabet, &[], 4).unwrap();
        let full: Vec<LinForm> = {
            let mut s: BTreeSet<LinForm> = BTreeSet::new();
            for f in alphabet {
                s.insert(f);
                s.insert(f.neg());
            }
            s.into_iter().collect()
        };
        // (2J+2, −2, −2J) and (2, 2J, −2, −2J): energy-conserving at every J.
        let seqs: [&[LinForm]; 2] = [
            &[LinForm::new(2, 2), LinForm::new(-2, 0), LinForm::new(0, -2)],
            &[
                LinForm::new(2, 0),
                LinForm::new(0, 2),
                LinForm::new(-2, 0),
                LinForm::new(0, -2),
            ],
        ];
        for seq in seqs {
            assert!(seq.iter().all(|f| full.contains(f)));
            let ob = &fb.orders[seq.len()];
            let den = ob.den_poly();
            let points: Vec<(Rational, Rational)> = (fb.j_star + 1..)
                .take(ob.num_deg as usize + 3)
                .map(|j| {
                    let m: Vec<i32> = seq.iter().map(|f| f.eval(j) as i32).collect();
                    (Rational::from_i64(j), solve_flow_sequence(&m).limit_l_inf())
                })
                .collect();
            weyl_num::interp::interpolate_with_denominator(&points, &den, ob.num_deg)
                .unwrap_or_else(|e| panic!("{seq:?}: {e:?} with {ob:?}"));
        }
    }
}
