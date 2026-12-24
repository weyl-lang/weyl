//! ℤ_N parafermions (Fradkin–Kadanoff): the graded algebra with
//!
//! ```text
//! χ_j χ_k = ω χ_k χ_j   (j < k),     χ_j^N = 1,     χ_j† = χ_j^{N−1},     ω = e^{2πi/N}.
//! ```
//!
//! A monomial `Π_j χ_j^{p_j}` (modes ascending, `0 < p_j < N`) times another is again one
//! monomial up to a power of `ω`, so the exchange law is a pure phase given by the
//! bicharacter `ε(χ_j^p, χ_k^q) = ω^{pq}`; `ε(a,b) ε(b,a) = 1` as the A.8 rule asks.
//! The coefficients live in the cyclotomic field `ℚ(ζ_M)`, `M = lcm(N, 4)`, which holds
//! both `ω` and `i`. `N = 2` is the Majorana algebra.
//!
//! The ℤ_N charge of a monomial is `Σ_j p_j mod N`; a Hamiltonian term must be neutral.

use std::collections::BTreeMap;
use std::fmt;

use crate::opalg::OperatorAlgebra;
use crate::scalar::CRational;
use weyl_num::Cyclotomic;

/// The normal-ordered monomial `Π_j χ_j^{p_j}`: `(mode, power)` with modes ascending and
/// powers in `1..N`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ParafermionWord {
    factors: Vec<(u32, u32)>,
}

impl ParafermionWord {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn factors(&self) -> &[(u32, u32)] {
        &self.factors
    }

    /// The same word in ℤ_N: powers reduced mod `N`, trivial factors dropped (a word
    /// built at another order, or with `χ^N`, becomes normal-ordered).
    fn reduced(mut self, n: u32) -> Self {
        self.factors.retain_mut(|(_, p)| {
            *p %= n;
            *p != 0
        });
        self
    }

    /// The ℤ_N charge `Σ p_j mod N`.
    pub fn charge(&self, n: u32) -> u32 {
        self.factors.iter().fold(0, |acc, &(_, p)| (acc + p) % n)
    }

    /// `self · rhs = ω^e · word` in ℤ_N; returns `(e mod N, word)`.
    pub fn mul_word(&self, rhs: &Self, n: u32) -> (u32, Self) {
        let n64 = u64::from(n);
        let mut exp = 0u64;
        // Moving χ_k^q of `rhs` left past χ_j^p of `self` with j > k costs ω^{−pq}.
        for &(k, q) in &rhs.factors {
            let past: u64 = self
                .factors
                .iter()
                .rev()
                .take_while(|&&(j, _)| j > k)
                .map(|&(_, p)| u64::from(p) * u64::from(q) % n64)
                .sum();
            exp = (exp + n64 * n64 - past % n64) % n64;
        }
        let mut factors = Vec::with_capacity(self.factors.len() + rhs.factors.len());
        let (mut i, mut j) = (0, 0);
        let (l, r) = (&self.factors, &rhs.factors);
        while i < l.len() || j < r.len() {
            match (l.get(i), r.get(j)) {
                (Some(&(a, p)), Some(&(b, q))) if a == b => {
                    let s = (p + q) % n;
                    if s != 0 {
                        factors.push((a, s));
                    }
                    i += 1;
                    j += 1;
                }
                (Some(&f), Some(&(b, _))) if f.0 < b => {
                    factors.push(f);
                    i += 1;
                }
                (Some(&f), None) => {
                    factors.push(f);
                    i += 1;
                }
                (_, Some(&g)) => {
                    factors.push(g);
                    j += 1;
                }
                (None, None) => unreachable!(),
            }
        }
        (exp as u32, Self { factors })
    }

    /// `self† = ω^e · word`; returns `(e mod N, word)`.
    pub fn adjoint_word(&self, n: u32) -> (u32, Self) {
        let n64 = u64::from(n);
        // Reversing Π χ_j^{−p_j} back to ascending order costs ω^{−Σ_{a<b} p_a p_b}.
        let mut pairs = 0u64;
        let mut prefix = 0u64;
        for &(_, p) in &self.factors {
            pairs = (pairs + prefix * u64::from(p)) % n64;
            prefix = (prefix + u64::from(p)) % n64;
        }
        let factors = self.factors.iter().map(|&(m, p)| (m, n - p)).collect();
        (((n64 - pairs) % n64) as u32, Self { factors })
    }
}

/// `lcm(N, 4)`: the cyclotomic order holding `ω = ζ_N` and `i`.
/// The largest supported `N` of ℤ_N.
pub const MAX_PARAFERMION_ORDER: u32 = 128;

pub fn parafermion_field(n: u32) -> u32 {
    let g = num_integer::gcd(n, 4);
    n / g * 4
}

/// `re + i·im` in `ℚ(ζ_m)`; `None` unless `4 | m` or the value is real.
pub fn gauss_to_cyclotomic(m: u32, c: &CRational) -> Option<Cyclotomic> {
    let re = Cyclotomic::from_rational(m, c.re.clone());
    if c.im.is_zero() {
        return Some(re);
    }
    m.is_multiple_of(4).then(|| {
        let i = Cyclotomic::root(m, i64::from(m / 4));
        &re + &i.scale(&c.im)
    })
}

/// A parafermion monomial over `ℚ(i)`: `ω^phase · word` in ℤ_N, with `phase` below the
/// degree `d = [ℚ(ζ_lcm(N,4)) : ℚ(i)]` of `ω` over `ℚ(i)`.
///
/// The powers `ω^0, …, ω^{d−1}` are a `ℚ(i)`-basis of the coefficient field, so a
/// parafermion polynomial with cyclotomic coefficients is uniquely a [`Poly`](crate::Poly)
/// of these monomials with Gaussian coefficients: equality, Hermiticity and products are
/// decided by the one polynomial algebra every other species uses, and parafermions share
/// tensor products with them. Parafermions of different sites commute with every other
/// species, so the grade is `Even`. `n = 0` marks the identity of no particular `N`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ParaWord {
    n: u32,
    phase: u32,
    word: ParafermionWord,
}

impl ParaWord {
    pub fn coefficient(value: &Cyclotomic, order: u32) -> Option<crate::Poly<Self>> {
        if let Some(q) = value.as_rational() {
            return Some(crate::Poly::scalar(CRational::real(q)));
        }
        if !(2..=MAX_PARAFERMION_ORDER).contains(&order) {
            return None;
        }
        let m = parafermion_field(order);
        let v = value.embed(m).or_else(|| value.restrict(m))?;
        let mut terms = Vec::new();
        for (k, r) in v.coeffs().iter().enumerate().filter(|(_, r)| !r.is_zero()) {
            let start = terms.len();
            let mut power = k as u32;
            let mut factor = CRational::real(r.clone());
            let step = m / order;
            while !power.is_multiple_of(step) {
                power = (power + m - m / 4) % m;
                factor = &factor * &CRational::i();
            }
            Self::expand(order, power / step, ParafermionWord::identity(), &mut terms);
            for (_, c) in &mut terms[start..] {
                *c = &*c * &factor
            }
        }
        Some(crate::Poly::from_terms(terms))
    }
    /// `χ_mode` in ℤ_N.
    pub fn generator(n: u32, mode: u32) -> Self {
        assert!(
            (2..=MAX_PARAFERMION_ORDER).contains(&n),
            "ℤ_N parafermions need 2 ≤ N ≤ {MAX_PARAFERMION_ORDER}"
        );
        Self {
            n,
            phase: 0,
            word: ParafermionWord {
                factors: vec![(mode, 1)],
            },
        }
    }

    /// The `N` of ℤ_N; `0` for the bare identity.
    pub fn order(&self) -> u32 {
        self.n
    }

    /// The ℤ_N charge of the word (`0` for the identity).
    pub fn charge(&self) -> u32 {
        if self.n == 0 {
            0
        } else {
            self.word.charge(self.n)
        }
    }

    /// The exponent `j` of the basis phase `ω^j`.
    pub fn phase(&self) -> u32 {
        self.phase
    }

    pub fn word(&self) -> &ParafermionWord {
        &self.word
    }

    /// `ω^k · word` expanded in the basis and appended to `out`.
    fn expand(n: u32, k: u32, word: ParafermionWord, out: &mut Vec<(Self, CRational)>) {
        let at = |j: usize, word: ParafermionWord| {
            let (n, phase) = if j == 0 && word.factors.is_empty() {
                (0, 0)
            } else {
                (n, j as u32)
            };
            Self { n, phase, word }
        };
        if k.is_multiple_of(n) {
            // ω⁰ = 1: no phase table is needed (nor built, for a large `N`).
            out.push((at(0, word), CRational::one()));
            return;
        }
        with_phase_row(n, k % n, |row| {
            let mut word = Some(word);
            let mut nonzero = row.iter().enumerate().filter(|(_, c)| !c.is_zero());
            let mut cur = nonzero.next();
            while let Some((j, c)) = cur {
                cur = nonzero.next();
                // The word moves into the last term (the only one for `k < d`) and is
                // cloned only for the others.
                let w = if cur.is_some() {
                    word.clone()
                } else {
                    word.take()
                };
                out.push((at(j, w.expect("word")), c.clone()));
            }
        });
    }
}

impl crate::opalg::Monomial for ParaWord {
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        let n = match (self.n, rhs.n) {
            (0, 0) => {
                out.push((Self::default(), CRational::one()));
                return;
            }
            (0, n) | (n, 0) => n,
            (a, b) => {
                assert_eq!(a, b, "ℤ_{a} and ℤ_{b} parafermions mixed");
                a
            }
        };
        let (e, word) = self.word.mul_word(&rhs.word, n);
        Self::expand(n, self.phase + rhs.phase + e, word, out);
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        if self.n == 0 {
            out.push((Self::default(), CRational::one()));
            return;
        }
        let n = self.n;
        let (e, word) = self.word.adjoint_word(n);
        Self::expand(n, n - self.phase % n + e, word, out);
    }

    /// A ℤ₂ parafermion is a Majorana mode: odd words anticommute with fermions. For
    /// N > 2 the ω-commutation lives inside the word and every word is even.
    fn grade(&self) -> crate::algebra::Grade {
        if self.n == 2 && self.charge() == 1 {
            crate::algebra::Grade::Odd
        } else {
            crate::algebra::Grade::Even
        }
    }

    fn support(&self) -> Vec<u32> {
        self.word.factors.iter().map(|f| f.0).collect()
    }
}

/// Parafermion polynomials over `ℚ(i)` in the phase basis of [`ParaWord`].
pub type ParaPoly = crate::opalg::Poly<ParaWord>;

impl crate::opalg::Poly<ParaWord> {
    /// `χ_mode` in ℤ_N.
    pub fn parafermion(n: u32, mode: u32) -> Self {
        Self::monomial(ParaWord::generator(n, mode), CRational::one())
    }
}

/// Calls `f` with `T[k]`, the Gaussian-rational coordinates of `ω^k = Σ_{j<d} T[k][j] ω^j`
/// over `ℚ(i)` (`k < N`). Tables are built once per `N` and thread, so a product neither
/// locks nor touches a reference count.
fn with_phase_row<R>(n: u32, k: u32, f: impl FnOnce(&[CRational]) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static TABLES: RefCell<BTreeMap<u32, Vec<Vec<CRational>>>> =
            const { RefCell::new(BTreeMap::new()) };
    }
    TABLES.with(|tables| {
        let mut tables = tables.borrow_mut();
        let table = tables.entry(n).or_insert_with(|| build_phase_table(n));
        f(&table[k as usize])
    })
}

/// `ω^k mod f` for the minimal polynomial `f` of `ω = ζ_N` over `ℚ(i)`.
fn build_phase_table(n: u32) -> Vec<Vec<CRational>> {
    let f = phase_minimal_polynomial(n);
    let d = f.len() - 1;
    let mut table = Vec::with_capacity(n as usize);
    let mut cur = vec![CRational::zero(); d];
    cur[0] = CRational::one();
    for _ in 0..n {
        table.push(cur.clone());
        // cur ← x · cur mod f.
        let top = cur[d - 1].clone();
        for j in (1..d).rev() {
            cur[j] = cur[j - 1].clone();
        }
        cur[0] = CRational::zero();
        if !top.is_zero() {
            for (j, fj) in f[..d].iter().enumerate() {
                cur[j] = &cur[j] - &(&top * fj);
            }
        }
    }
    table
}

/// The minimal polynomial of `ω = ζ_N` over `ℚ(i)`, monic, low degree first, as a
/// Möbius product of binomials with Gaussian-integer coefficients (no field arithmetic
/// in `ℚ(ζ_N)`):
///
/// - `4 ∤ N`: `ℚ(ζ_N) ∩ ℚ(i) = ℚ`, so it is `Φ_N = Π_{d | N} (x^{N/d} − 1)^{μ(d)}`.
/// - `N = 4M`: its roots are the primitive `ζ_N^k` with `k ≡ 1 mod 4`, the `ξ` with
///   `ξ^M = i` and `num_integer::gcd(k, M) = 1`; those with an odd `d | k` solve `x^{M/d} = i^d`, so
///   it is `Π_{d | M, d odd} (x^{M/d} − i^d)^{μ(d)}`.
fn phase_minimal_polynomial(n: u32) -> Vec<CRational> {
    let binomial = |degree: u32, constant: CRational| {
        let mut p = vec![CRational::zero(); degree as usize + 1];
        p[0] = -constant;
        p[degree as usize] = CRational::one();
        p
    };
    let (base, factors): (u32, Vec<(u32, CRational)>) = if n.is_multiple_of(4) {
        let m = n / 4;
        let i_pow = |d: u32| match d % 4 {
            1 => CRational::i(),
            3 => -CRational::i(),
            _ => unreachable!("d is odd"),
        };
        (
            m,
            (1..=m)
                .filter(|d| d % 2 == 1 && m.is_multiple_of(*d))
                .map(|d| (d, i_pow(d)))
                .collect(),
        )
    } else {
        (
            n,
            (1..=n)
                .filter(|d| n.is_multiple_of(*d))
                .map(|d| (d, CRational::one()))
                .collect(),
        )
    };
    let mut num = vec![CRational::one()];
    let mut den = vec![CRational::one()];
    for (d, constant) in factors {
        match mobius(d) {
            1 => num = poly_mul(&num, &binomial(base / d, constant)),
            -1 => den = poly_mul(&den, &binomial(base / d, constant)),
            _ => {}
        }
    }
    poly_div_monic(&num, &den)
}

/// The Möbius function.
fn mobius(mut d: u32) -> i32 {
    let mut sign = 1;
    let mut p = 2;
    while p * p <= d {
        if d.is_multiple_of(p) {
            d /= p;
            if d.is_multiple_of(p) {
                return 0;
            }
            sign = -sign;
        }
        p += 1;
    }
    if d > 1 { -sign } else { sign }
}

fn poly_mul(a: &[CRational], b: &[CRational]) -> Vec<CRational> {
    let mut out = vec![CRational::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        if x.is_zero() {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            if !y.is_zero() {
                out[i + j] = &out[i + j] + &(x * y);
            }
        }
    }
    out
}

/// `a / b` for a monic `b` dividing `a` exactly.
fn poly_div_monic(a: &[CRational], b: &[CRational]) -> Vec<CRational> {
    let (db, mut rem) = (b.len() - 1, a.to_vec());
    let mut q = vec![CRational::zero(); a.len() - db];
    for k in (0..q.len()).rev() {
        let c = rem[k + db].clone();
        if c.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().enumerate() {
            rem[k + j] = &rem[k + j] - &(&c * bj);
        }
        q[k] = c;
    }
    debug_assert!(rem.iter().all(CRational::is_zero), "the division is exact");
    q
}

/// A finite sum of parafermion monomials with coefficients in `ℚ(ζ_{lcm(N,4)})`.
#[derive(Clone, PartialEq, Eq)]
pub struct ParafermionPoly {
    n: u32,
    terms: BTreeMap<ParafermionWord, Cyclotomic>,
}

impl ParafermionPoly {
    pub fn zero(n: u32) -> Self {
        assert!(
            (2..=MAX_PARAFERMION_ORDER).contains(&n),
            "ℤ_N parafermions need 2 ≤ N ≤ {MAX_PARAFERMION_ORDER}"
        );
        Self {
            n,
            terms: BTreeMap::new(),
        }
    }

    pub fn identity(n: u32) -> Self {
        Self::monomial(
            n,
            ParafermionWord::identity(),
            Cyclotomic::one(parafermion_field(n)),
        )
    }

    /// `χ_mode`.
    pub fn generator(n: u32, mode: u32) -> Self {
        Self::monomial(
            n,
            ParafermionWord {
                factors: vec![(mode, 1)],
            },
            Cyclotomic::one(parafermion_field(n)),
        )
    }

    pub fn monomial(n: u32, word: ParafermionWord, coeff: Cyclotomic) -> Self {
        let mut out = Self::zero(n);
        out.add_term(word, coeff);
        out
    }

    /// The `N` of ℤ_N.
    pub fn order(&self) -> u32 {
        self.n
    }

    /// The cyclotomic order of the coefficients.
    pub fn field(&self) -> u32 {
        parafermion_field(self.n)
    }

    /// `ω^k` as a coefficient.
    pub fn omega(&self, k: u32) -> Cyclotomic {
        let m = self.field();
        Cyclotomic::root(m, i64::from(m / self.n * (k % self.n)))
    }

    pub fn terms(&self) -> impl Iterator<Item = (&ParafermionWord, &Cyclotomic)> {
        self.terms.iter()
    }

    /// Add `coeff · word`, dropping the entry if it cancels. `coeff` must be in the
    /// coefficient field.
    pub fn add_term(&mut self, word: ParafermionWord, coeff: Cyclotomic) {
        let word = word.reduced(self.n);
        let coeff = self
            .lift(&coeff)
            .expect("coefficient outside ℚ(ζ_lcm(N,4))");
        if coeff.is_zero() {
            return;
        }
        match self.terms.entry(word) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(coeff);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                let sum = slot.get() + &coeff;
                if sum.is_zero() {
                    slot.remove();
                } else {
                    *slot.get_mut() = sum;
                }
            }
        }
    }

    /// `c` embedded in the coefficient field, if it lies in it.
    pub fn lift(&self, c: &Cyclotomic) -> Option<Cyclotomic> {
        let m = self.field();
        if c.order() == m {
            return Some(c.clone());
        }
        c.embed(m).or_else(|| c.restrict(m))
    }

    /// The common ℤ_N charge of all terms; `None` if they differ. Zero is neutral.
    pub fn charge(&self) -> Option<u32> {
        let mut charges = self.terms.keys().map(|w| w.charge(self.n));
        let first = charges.next().unwrap_or(0);
        charges.all(|c| c == first).then_some(first)
    }

    /// The modes the polynomial acts on, ascending.
    pub fn support(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .terms
            .keys()
            .flat_map(|w| w.factors.iter().map(|f| f.0))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut out = self.identity_like();
        let mut base = self.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                out = out.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        out
    }

    fn with_terms(&self, terms: BTreeMap<ParafermionWord, Cyclotomic>) -> Self {
        Self { n: self.n, terms }
    }

    fn same_order(&self, rhs: &Self) {
        assert_eq!(
            self.n, rhs.n,
            "ℤ_{} and ℤ_{} parafermions mixed",
            self.n, rhs.n
        );
    }
}

impl OperatorAlgebra for ParafermionPoly {
    type Scalar = Cyclotomic;

    fn zero_like(&self) -> Self {
        Self::zero(self.n)
    }

    fn identity_like(&self) -> Self {
        Self::identity(self.n)
    }

    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    fn add(&self, rhs: &Self) -> Self {
        self.same_order(rhs);
        let mut out = self.clone();
        for (w, c) in &rhs.terms {
            out.add_term(w.clone(), c.clone());
        }
        out
    }

    fn neg(&self) -> Self {
        self.with_terms(self.terms.iter().map(|(w, c)| (w.clone(), -c)).collect())
    }

    fn scale(&self, by: &Cyclotomic) -> Self {
        let by = self.lift(by).expect("scalar outside ℚ(ζ_lcm(N,4))");
        if by.is_zero() {
            return self.zero_like();
        }
        self.with_terms(
            self.terms
                .iter()
                .map(|(w, c)| (w.clone(), c * &by))
                .collect(),
        )
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.same_order(rhs);
        let mut out = self.zero_like();
        for (wa, ca) in &self.terms {
            for (wb, cb) in &rhs.terms {
                let (e, w) = wa.mul_word(wb, self.n);
                out.add_term(w, &(ca * cb) * &self.omega(e));
            }
        }
        out
    }

    fn adjoint(&self) -> Self {
        let mut out = self.zero_like();
        for (w, c) in &self.terms {
            let (e, adj) = w.adjoint_word(self.n);
            out.add_term(adj, &c.conj() * &self.omega(e));
        }
        out
    }

    fn n_terms(&self) -> usize {
        self.terms.len()
    }
}

impl fmt::Debug for ParafermionPoly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "0");
        }
        for (k, (w, c)) in self.terms.iter().enumerate() {
            if k > 0 {
                write!(f, " + ")?;
            }
            write!(f, "{c:?}·")?;
            if w.factors.is_empty() {
                write!(f, "1")?;
            }
            for (m, p) in &w.factors {
                write!(f, "χ{m}^{p}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Grade, MajoranaPoly, MajoranaWord};

    fn chi(n: u32, j: u32) -> ParafermionPoly {
        ParafermionPoly::generator(n, j)
    }

    #[test]
    fn phase_minimal_polynomial_vanishes_at_omega_with_the_field_degree() {
        for n in 2..=MAX_PARAFERMION_ORDER {
            let f = phase_minimal_polynomial(n);
            let l = parafermion_field(n);
            let totient = (1..l).filter(|&k| num_integer::gcd(k, l) == 1).count();
            assert_eq!(f.len() - 1, totient / 2, "N = {n}");
            let omega = Cyclotomic::root(l, i64::from(l / n));
            let mut power = Cyclotomic::one(l);
            let mut value = Cyclotomic::zero(l);
            for c in &f {
                value = &value + &(&gauss_to_cyclotomic(l, c).unwrap() * &power);
                power = &power * &omega;
            }
            assert!(value.is_zero(), "N = {n}");
        }
    }

    #[test]
    fn lift_restricts_a_coefficient_from_a_larger_field() {
        // ℤ₂ coefficients live in Q(i): ζ₈² = i lifts, √2 = ζ₈ + ζ₈⁻¹ does not.
        let x = chi(2, 0);
        assert_eq!(
            x.lift(&Cyclotomic::root(8, 2)),
            Some(Cyclotomic::root(4, 1))
        );
        let sqrt2 = &Cyclotomic::root(8, 1) + &Cyclotomic::root(8, -1);
        assert_eq!(x.lift(&sqrt2), None);
    }

    #[test]
    fn defining_relations_for_small_n() {
        for n in 2..=6u32 {
            let one = ParafermionPoly::identity(n);
            for j in 0..3 {
                assert_eq!(chi(n, j).pow(n), one, "χ^N = 1, N = {n}");
                assert_eq!(chi(n, j).adjoint(), chi(n, j).pow(n - 1));
                assert!(chi(n, j).is_unitary());
                for k in (j + 1)..4 {
                    let w = chi(n, k).mul(&chi(n, j));
                    let omega = w.omega(1);
                    assert_eq!(chi(n, j).mul(&chi(n, k)), w.scale(&omega));
                }
            }
            // Associativity on a mixed product, and the adjoint reverses products.
            let a = chi(n, 2).mul(&chi(n, 0)).add(&chi(n, 1).pow(2));
            let b = chi(n, 1).add(&chi(n, 3).mul(&chi(n, 2)).mul(&chi(n, 2)));
            let c = chi(n, 0).pow(n - 1).add(&chi(n, 3));
            assert_eq!(a.mul(&b).mul(&c), a.mul(&b.mul(&c)));
            assert_eq!(a.mul(&b).adjoint(), b.adjoint().mul(&a.adjoint()));
            // The neutral bilinear χ_j† χ_{j+1} + h.c. is Hermitian with charge 0.
            let hop = chi(n, 0).adjoint().mul(&chi(n, 1));
            let h = hop.add(&hop.adjoint());
            assert!(h.is_hermitian());
            assert_eq!(h.charge(), Some(0));
            assert_eq!(chi(n, 0).charge(), Some(1));
        }
    }

    #[test]
    fn z2_parafermions_are_majoranas() {
        let to_pf = |p: &MajoranaPoly| {
            let mut out = ParafermionPoly::zero(2);
            for (w, c) in p.terms() {
                let word = ParafermionWord {
                    factors: w.indices().map(|m| (m, 1)).collect(),
                };
                out.add_term(word, gauss_to_cyclotomic(4, c).unwrap());
            }
            out
        };
        let g = |j| MajoranaPoly::monomial(MajoranaWord::single(j), CRational::one());
        let polys = [
            g(0),
            g(1).mul(&g(2)),
            g(0).mul(&g(2)).scale(&CRational::i()).add(&g(3)),
            g(2).mul(&g(1))
                .mul(&g(0))
                .add(&MajoranaPoly::scalar(CRational::ratio(1, 3))),
        ];
        for a in &polys {
            assert_eq!(to_pf(&a.adjoint()), to_pf(a).adjoint());
            for b in &polys {
                assert_eq!(to_pf(&a.mul(b)), to_pf(a).mul(&to_pf(b)));
            }
        }
    }

    /// Dense `N^L × N^L` matrices over ℚ(ζ_M) for odd `N`: clock `σ` and shift `τ` with
    /// `σ τ = ω τ σ`, and the Fradkin–Kadanoff string `χ_{2l} = (Π_{m<l} τ_m) σ_l`,
    /// `χ_{2l+1} = (Π_{m<l} τ_m) σ_l τ_l`.
    fn dense_chi(n: u32, sites: usize, mode: u32) -> Vec<Vec<Cyclotomic>> {
        let m = parafermion_field(n);
        let dim = (n as usize).pow(sites as u32);
        let digit = |x: usize, s: usize| (x / (n as usize).pow(s as u32)) % n as usize;
        let l = (mode / 2) as usize;
        let with_tau = mode % 2 == 1;
        let shift_site = |x: usize, s: usize| {
            let p = (n as usize).pow(s as u32);
            x - digit(x, s) * p + ((digit(x, s) + 1) % n as usize) * p
        };
        // τ_s |k⟩ = |k+1⟩, σ_s |k⟩ = ω^k |k⟩; apply right to left.
        let image = |col: usize| {
            let mut row = if with_tau { shift_site(col, l) } else { col };
            let phase = digit(row, l) as i64;
            for s in 0..l {
                row = shift_site(row, s);
            }
            (row, Cyclotomic::root(m, phase * i64::from(m / n)))
        };
        let mut out = vec![vec![Cyclotomic::zero(m); dim]; dim];
        for (col, (row, value)) in (0..dim).map(image).enumerate() {
            out[row][col] = value;
        }
        out
    }

    fn dense_matmul(a: &[Vec<Cyclotomic>], b: &[Vec<Cyclotomic>]) -> Vec<Vec<Cyclotomic>> {
        let d = a.len();
        let z = Cyclotomic::zero(a[0][0].order());
        let mut out = vec![vec![z.clone(); d]; d];
        for r in 0..d {
            for k in 0..d {
                if a[r][k].is_zero() {
                    continue;
                }
                for c in 0..d {
                    out[r][c] = &out[r][c] + &(&a[r][k] * &b[k][c]);
                }
            }
        }
        out
    }

    fn dense(p: &ParafermionPoly, sites: usize) -> Vec<Vec<Cyclotomic>> {
        let n = p.order();
        let m = p.field();
        let dim = (n as usize).pow(sites as u32);
        let mut out = vec![vec![Cyclotomic::zero(m); dim]; dim];
        for (w, c) in p.terms() {
            let mut mat: Vec<Vec<Cyclotomic>> = (0..dim)
                .map(|r| {
                    (0..dim)
                        .map(|k| {
                            if r == k {
                                c.clone()
                            } else {
                                Cyclotomic::zero(m)
                            }
                        })
                        .collect()
                })
                .collect();
            for &(mode, pw) in w.factors() {
                let x = dense_chi(n, sites, mode);
                for _ in 0..pw {
                    mat = dense_matmul(&mat, &x);
                }
            }
            for r in 0..dim {
                for k in 0..dim {
                    out[r][k] = &out[r][k] + &mat[r][k];
                }
            }
        }
        out
    }

    #[test]
    fn products_match_the_clock_and_shift_representation() {
        let mut rng = weyl_num::DetRng::from_u64(0x2A_F3E5);
        for n in [3u32, 5] {
            let sites = 2;
            let modes = 2 * sites as u64;
            for case in 0..40 {
                let random = |rng: &mut weyl_num::DetRng| {
                    let mut p = ParafermionPoly::zero(n);
                    for _ in 0..3 {
                        let mut w = ParafermionPoly::identity(n);
                        for _ in 0..1 + rng.gen_range(3) {
                            w = w.mul(&chi(n, rng.gen_range(modes) as u32));
                        }
                        let k = rng.gen_range(u64::from(n)) as u32;
                        p = p.add(&w.scale(&w.omega(k)));
                    }
                    p
                };
                let a = random(&mut rng);
                let b = random(&mut rng);
                assert_eq!(
                    dense(&a.mul(&b), sites),
                    dense_matmul(&dense(&a, sites), &dense(&b, sites)),
                    "N = {n}, case {case}"
                );
            }
        }
    }

    #[test]
    fn gaussian_phase_basis_matches_cyclotomic_coefficients() {
        use crate::opalg::Monomial;
        for n in 2..=8u32 {
            let lower = |p: &ParaPoly| {
                let mut out = ParafermionPoly::zero(n);
                for (w, c) in p.terms() {
                    let c = gauss_to_cyclotomic(parafermion_field(n), c).unwrap();
                    let omega = out.omega(w.phase());
                    out.add_term(w.word().clone(), &c * &omega);
                }
                out
            };
            let x = |j| ParaPoly::parafermion(n, j);
            let one = ParaPoly::scalar(CRational::one());
            let half_i = CRational::new(CRational::ratio(1, 2).re, CRational::ratio(1, 3).re);
            let polys = [
                x(0),
                x(1).mul(&x(0)).scale(&half_i),
                x(2).pow(n - 1).add(&x(0).mul(&x(2))),
                x(1).mul(&x(1)).mul(&x(0)).add(&one.scale(&CRational::i())),
            ];
            for a in &polys {
                assert_eq!(lower(&a.adjoint()), lower(a).adjoint(), "N = {n}");
                assert_eq!(a.adjoint().adjoint(), *a);
                for b in &polys {
                    assert_eq!(lower(&a.mul(b)), lower(a).mul(&lower(b)), "N = {n}");
                }
            }
            assert_eq!(x(0).pow(n), one, "χ^N = 1, N = {n}");
            assert_eq!(x(0).adjoint(), x(0).pow(n - 1));
            let hop = x(0).adjoint().mul(&x(1));
            assert!(hop.add(&hop.adjoint()).is_hermitian());
            assert!(
                x(0).mul(&x(1))
                    .terms()
                    .all(|(w, _)| w.grade() == Grade::Even)
            );
        }
    }

    #[test]
    fn foreign_words_and_large_exponents_are_reduced() {
        // χ³ built in ℤ₄ is χ in ℤ₂; ω^(2³⁰) = ω in ℤ₃.
        let cube = chi(4, 0).pow(3);
        let (word, _) = cube.terms().next().unwrap();
        let z2 = ParafermionPoly::monomial(2, word.clone(), Cyclotomic::one(parafermion_field(2)));
        assert_eq!(z2, chi(2, 0));
        assert_eq!(z2.adjoint(), chi(2, 0));
        let z3 = ParafermionPoly::identity(3);
        assert_eq!(z3.omega(1 << 30), z3.omega(1));
    }
}
