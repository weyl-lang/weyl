//! Exact arithmetic in the cyclotomic field `Q(ζ_n)`.
//!
//! An element is a polynomial in `ζ = e^{2πi/n}` of degree below `φ(n)` with rational
//! coefficients, reduced modulo the cyclotomic polynomial `Φ_n`. The representation is
//! canonical, so equality of elements is equality of coefficient vectors. Everything the
//! topological layer proves about a finite instance (characters, `S` and `T` matrices,
//! modular invariance, idempotents) is a statement in such a field and is checked here
//! without rounding.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};
use std::sync::{Arc, Mutex, OnceLock};

use crate::rational::Rational;

/// Coefficients of `Φ_n`, lowest degree first.
pub fn cyclotomic_polynomial(n: u32) -> Arc<[i64]> {
    static CACHE: OnceLock<Mutex<BTreeMap<u32, Arc<[i64]>>>> = OnceLock::new();
    assert!(n >= 1, "Φ_0 does not exist");
    let cache = CACHE.get_or_init(Default::default);
    if let Some(found) = cache.lock().expect("no panics while cached").get(&n) {
        return Arc::clone(found);
    }
    // Φ_n = (xⁿ − 1) / ∏_{d | n, d < n} Φ_d, by exact long division.
    let mut poly = vec![0i64; n as usize + 1];
    poly[0] = -1;
    poly[n as usize] = 1;
    for d in (1..n).filter(|d| n.is_multiple_of(*d)) {
        let divisor = cyclotomic_polynomial(d);
        let deg = divisor.len() - 1;
        let mut quotient = vec![0i64; poly.len() - deg];
        for i in (0..quotient.len()).rev() {
            // Cyclotomic polynomials are monic.
            let q = poly[i + deg];
            quotient[i] = q;
            for (j, c) in divisor.iter().enumerate() {
                poly[i + j] -= q * c;
            }
        }
        debug_assert!(poly.iter().all(|c| *c == 0), "Φ_d divides xⁿ − 1");
        poly = quotient;
    }
    let poly: Arc<[i64]> = poly.into();
    cache
        .lock()
        .expect("no panics while cached")
        .insert(n, Arc::clone(&poly));
    poly
}

/// Euler's totient, the degree of `Q(ζ_n)` over `Q`.
pub fn totient(n: u32) -> usize {
    cyclotomic_polynomial(n).len() - 1
}

/// An element of `Q(ζ_n)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Cyclotomic {
    n: u32,
    /// Coefficients of `1, ζ, …, ζ^{φ(n)−1}`.
    coeffs: Vec<Rational>,
}

/// Reduce a polynomial in `ζ` (any length) modulo `Φ_n`.
fn reduce(n: u32, mut poly: Vec<Rational>) -> Vec<Rational> {
    let phi = cyclotomic_polynomial(n);
    let deg = phi.len() - 1;
    while poly.len() > deg {
        let top = poly.pop().expect("longer than the degree");
        if top.is_zero() {
            continue;
        }
        let base = poly.len() - deg;
        for (j, c) in phi[..deg].iter().enumerate() {
            if *c != 0 {
                poly[base + j] = &poly[base + j] - &(&top * &Rational::from_i64(*c));
            }
        }
    }
    poly.resize(deg, Rational::zero());
    poly
}

impl Cyclotomic {
    pub fn zero(n: u32) -> Self {
        Self {
            n,
            coeffs: vec![Rational::zero(); totient(n)],
        }
    }

    pub fn one(n: u32) -> Self {
        Self::from_rational(n, Rational::one())
    }

    pub fn from_rational(n: u32, value: Rational) -> Self {
        let mut out = Self::zero(n);
        out.coeffs[0] = value;
        out
    }

    pub fn from_i64(n: u32, value: i64) -> Self {
        Self::from_rational(n, Rational::from_i64(value))
    }

    /// `ζ_n^k`, for any integer `k`.
    pub fn root(n: u32, k: i64) -> Self {
        let k = k.rem_euclid(i64::from(n)) as usize;
        let mut poly = vec![Rational::zero(); k + 1];
        poly[k] = Rational::one();
        Self {
            n,
            coeffs: reduce(n, poly),
        }
    }

    /// `e^{2πi·num/den}` as an element of `Q(ζ_n)`; `None` unless the reduced denominator
    /// divides `n`.
    pub fn root_of_unity(n: u32, num: i64, den: u32) -> Option<Self> {
        if n == 0 || den == 0 {
            return None;
        }
        let r = num.rem_euclid(i64::from(den)) as u32;
        if r == 0 {
            return Some(Self::one(n));
        }
        let g = num_integer::gcd(r, den);
        let red_num = r / g;
        let red_den = den / g;
        if !n.is_multiple_of(red_den) {
            return None;
        }
        Some(Self::root(n, i64::from(red_num) * i64::from(n / red_den)))
    }

    /// The `n` of the field this element lives in.
    pub fn order(&self) -> u32 {
        self.n
    }

    pub fn coeffs(&self) -> &[Rational] {
        &self.coeffs
    }

    pub fn is_positive_real(&self) -> bool {
        if let Some(value) = self.as_rational() {
            return value > Rational::zero();
        }
        if self.conj() != *self {
            return false;
        }
        let two = Rational::from_i64(2);
        let square = Rational::from_u64(u64::from(self.n).pow(2));
        let mut lower = &two - &(&Rational::from_i64(40) / &square);
        let mut upper = &two - &(&Rational::from_i64(16) / &square);
        let slope_bound = self
            .coeffs
            .iter()
            .enumerate()
            .fold(Rational::zero(), |sum, (k, c)| {
                &sum + &(&c.abs() * &Rational::from_u64((k as u64).pow(2)))
            });
        loop {
            let x = &(&lower + &upper) / &two;
            let mut value = Rational::zero();
            let (mut previous, mut current) = (x.clone(), two.clone());
            for c in &self.coeffs {
                value = &value + &(c * &current);
                (previous, current) = (current.clone(), &(&x * &current) - &previous);
            }
            if value.abs() > &slope_bound * &(&upper - &x) {
                return value > Rational::zero();
            }
            let (mut prev, mut sine) = (Rational::zero(), Rational::one());
            for _ in 1..self.n {
                (prev, sine) = (sine.clone(), &(&x * &sine) - &prev);
            }
            match sine.cmp(&Rational::zero()) {
                std::cmp::Ordering::Greater => lower = x,
                std::cmp::Ordering::Less => upper = x,
                std::cmp::Ordering::Equal => return value > Rational::zero(),
            }
        }
    }

    pub fn is_zero(&self) -> bool {
        self.coeffs.iter().all(Rational::is_zero)
    }

    pub fn is_one(&self) -> bool {
        *self == Self::one(self.n)
    }

    /// The value, if it is rational.
    pub fn as_rational(&self) -> Option<Rational> {
        self.coeffs[1..]
            .iter()
            .all(Rational::is_zero)
            .then(|| self.coeffs[0].clone())
    }

    /// The image under the Galois automorphism `ζ ↦ ζ^k`, or `None` when `k` is not a
    /// unit modulo `n` (then `ζ ↦ ζ^k` is no ring homomorphism).
    pub fn galois(&self, k: i64) -> Option<Self> {
        let n = i64::from(self.n);
        let k = k.rem_euclid(n);
        if num_integer::gcd(k, n) != 1 {
            return None;
        }
        let mut poly = vec![Rational::zero(); self.n as usize];
        for (i, c) in self.coeffs.iter().enumerate() {
            if !c.is_zero() {
                let at = (i as i64 * k % n) as usize;
                poly[at] = &poly[at] + c;
            }
        }
        Some(Self {
            n: self.n,
            coeffs: reduce(self.n, poly),
        })
    }

    /// Complex conjugate.
    pub fn conj(&self) -> Self {
        self.galois(-1).expect("−1 is a unit modulo every n")
    }

    pub fn scale(&self, by: &Rational) -> Self {
        Self {
            n: self.n,
            coeffs: self.coeffs.iter().map(|c| c * by).collect(),
        }
    }

    /// Multiplicative inverse, by solving `self · y = 1` over `Q`.
    pub fn inv(&self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let deg = self.coeffs.len();
        // Column j of the matrix is self · ζ^j; the last column is the right-hand side.
        let mut rows = vec![vec![Rational::zero(); deg + 1]; deg];
        let mut column = self.clone();
        let zeta = Self::root(self.n, 1);
        for j in 0..deg {
            for (i, row) in rows.iter_mut().enumerate() {
                row[j] = column.coeffs[i].clone();
            }
            column = &column * &zeta;
        }
        rows[0][deg] = Rational::one();
        for col in 0..deg {
            let pivot = (col..deg).find(|r| !rows[*r][col].is_zero())?;
            rows.swap(col, pivot);
            let inv = rows[col][col].inv().ok()?;
            for entry in rows[col].iter_mut() {
                *entry = &*entry * &inv;
            }
            let pivot_row = rows[col].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r != col && !row[col].is_zero() {
                    let factor = row[col].clone();
                    for (entry, p) in row.iter_mut().zip(&pivot_row) {
                        *entry = &*entry - &(&factor * p);
                    }
                }
            }
        }
        Some(Self {
            n: self.n,
            coeffs: rows
                .into_iter()
                .map(|mut row| row.pop().expect("augmented"))
                .collect(),
        })
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut out = Self::one(self.n);
        while exp > 0 {
            if exp & 1 == 1 {
                out = &out * &base;
            }
            base = &base * &base;
            exp >>= 1;
        }
        out
    }

    /// Least positive root order divisible by both orders, if representable.
    pub fn common_order(n: u32, m: u32) -> Option<u32> {
        if n == 0 || m == 0 {
            return None;
        }
        u32::try_from(num_integer::lcm(u64::from(n), u64::from(m))).ok()
    }

    /// The same number as an element of `Q(ζ_m)`, for `n | m`.
    pub fn embed(&self, m: u32) -> Option<Self> {
        if m == 0 || !m.is_multiple_of(self.n) {
            return None;
        }
        if m == self.n {
            return Some(self.clone());
        }
        let step = (m / self.n) as usize;
        let mut poly = vec![Rational::zero(); (self.coeffs.len() - 1) * step + 1];
        for (i, c) in self.coeffs.iter().enumerate() {
            poly[i * step] = c.clone();
        }
        Some(Self {
            n: m,
            coeffs: reduce(m, poly),
        })
    }

    /// The same number as an element of `Q(ζ_m)`, if it lies there: solved over `Q` in
    /// `Q(ζ_l)`, `l = lcm(n, m)`, against the power basis of `Q(ζ_m)`.
    pub fn restrict(&self, m: u32) -> Option<Self> {
        if m == 0 {
            return None;
        }
        if let Some(q) = self.as_rational() {
            return Some(Self::from_rational(m, q));
        }
        let l = Self::common_order(self.n, m)?;
        if l == m {
            return self.embed(m);
        }
        let target = self.embed(l)?;
        let deg = totient(m);
        let basis: Vec<Self> = (0..deg)
            .map(|j| Self::root(m, j as i64).embed(l))
            .collect::<Option<_>>()?;
        // Row i: the ζ_l^i coefficients of the basis, then of the target.
        let mut rows: Vec<Vec<Rational>> = (0..target.coeffs.len())
            .map(|i| {
                basis
                    .iter()
                    .map(|b| b.coeffs[i].clone())
                    .chain([target.coeffs[i].clone()])
                    .collect()
            })
            .collect();
        let mut rank = 0;
        for col in 0..deg {
            let Some(pivot) = (rank..rows.len()).find(|r| !rows[*r][col].is_zero()) else {
                continue;
            };
            rows.swap(rank, pivot);
            let inv = rows[rank][col].inv().ok()?;
            for entry in rows[rank].iter_mut() {
                *entry = &*entry * &inv;
            }
            let pivot_row = rows[rank].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r != rank && !row[col].is_zero() {
                    let factor = row[col].clone();
                    for (entry, p) in row.iter_mut().zip(&pivot_row) {
                        *entry = &*entry - &(&factor * p);
                    }
                }
            }
            rank += 1;
        }
        // The basis is independent, so every column has a pivot; a leftover nonzero
        // right-hand side means the number is not in `Q(ζ_m)`.
        if rank < deg || rows[rank..].iter().any(|row| !row[deg].is_zero()) {
            return None;
        }
        Some(Self {
            n: m,
            coeffs: rows[..deg].iter().map(|row| row[deg].clone()).collect(),
        })
    }

    fn same_field(&self, rhs: &Self) {
        assert_eq!(
            self.n, rhs.n,
            "elements of Q(ζ_{}) and Q(ζ_{}) do not mix",
            self.n, rhs.n
        );
    }
}

impl Add for &Cyclotomic {
    type Output = Cyclotomic;
    fn add(self, rhs: Self) -> Cyclotomic {
        self.same_field(rhs);
        Cyclotomic {
            n: self.n,
            coeffs: self
                .coeffs
                .iter()
                .zip(&rhs.coeffs)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }
}

impl Sub for &Cyclotomic {
    type Output = Cyclotomic;
    fn sub(self, rhs: Self) -> Cyclotomic {
        self.same_field(rhs);
        Cyclotomic {
            n: self.n,
            coeffs: self
                .coeffs
                .iter()
                .zip(&rhs.coeffs)
                .map(|(a, b)| a - b)
                .collect(),
        }
    }
}

impl Mul for &Cyclotomic {
    type Output = Cyclotomic;
    fn mul(self, rhs: Self) -> Cyclotomic {
        self.same_field(rhs);
        let deg = self.coeffs.len();
        let mut poly = vec![Rational::zero(); 2 * deg - 1];
        for (i, a) in self.coeffs.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            for (j, b) in rhs.coeffs.iter().enumerate() {
                if !b.is_zero() {
                    poly[i + j] = &poly[i + j] + &(a * b);
                }
            }
        }
        Cyclotomic {
            n: self.n,
            coeffs: reduce(self.n, poly),
        }
    }
}

impl Neg for &Cyclotomic {
    type Output = Cyclotomic;
    fn neg(self) -> Cyclotomic {
        Cyclotomic {
            n: self.n,
            coeffs: self.coeffs.iter().map(|c| -c.clone()).collect(),
        }
    }
}

macro_rules! owned_ops {
    ($($tr:ident :: $f:ident),*) => {$(
        impl $tr for Cyclotomic {
            type Output = Cyclotomic;
            fn $f(self, rhs: Cyclotomic) -> Cyclotomic {
                (&self).$f(&rhs)
            }
        }
        impl $tr<&Cyclotomic> for Cyclotomic {
            type Output = Cyclotomic;
            fn $f(self, rhs: &Cyclotomic) -> Cyclotomic {
                (&self).$f(rhs)
            }
        }
    )*};
}
owned_ops!(Add::add, Sub::sub, Mul::mul);

impl Neg for Cyclotomic {
    type Output = Cyclotomic;
    fn neg(self) -> Cyclotomic {
        -&self
    }
}

impl fmt::Display for Cyclotomic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (i, c) in self.coeffs.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            let negative = *c < Rational::zero();
            let magnitude = c.abs();
            match (first, negative) {
                (true, true) => write!(f, "-")?,
                (true, false) => {}
                (false, true) => write!(f, " - ")?,
                (false, false) => write!(f, " + ")?,
            }
            first = false;
            let unit = magnitude == Rational::one();
            match i {
                0 => write!(f, "{magnitude}")?,
                _ => {
                    if !unit {
                        write!(f, "{magnitude}·")?;
                    }
                    write!(f, "ζ{}", self.n)?;
                    if i > 1 {
                        write!(f, "^{i}")?;
                    }
                }
            }
        }
        if first {
            write!(f, "0")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    #[test]
    fn common_orders_are_positive_and_do_not_wrap() {
        assert_eq!(Cyclotomic::common_order(6, 8), Some(24));
        assert_eq!(Cyclotomic::common_order(0, 8), None);
        assert_eq!(Cyclotomic::common_order(2, u32::MAX), None);
        assert_eq!(Cyclotomic::common_order(3, u32::MAX), Some(u32::MAX));
        let z = Cyclotomic::root(12, 7);
        assert_eq!(z.embed(12), Some(z.clone()));
        assert_eq!(z.restrict(12), Some(z));
    }

    #[test]
    fn restriction_finds_the_number_in_a_smaller_field() {
        // ζ₈² = i, ζ₆ = −ζ₃², and ζ₈ + ζ₈⁻¹ = √2 is not in Q(i).
        assert_eq!(
            Cyclotomic::root(8, 2).restrict(4),
            Some(Cyclotomic::root(4, 1))
        );
        assert_eq!(
            Cyclotomic::root(6, 1).restrict(3),
            Some(-Cyclotomic::root(3, 2))
        );
        let sqrt2 = &Cyclotomic::root(8, 1) + &Cyclotomic::root(8, -1);
        assert_eq!(sqrt2.restrict(4), None);
        assert_eq!(sqrt2.restrict(24), sqrt2.embed(24));
        // i lies in Q(ζ₁₂) but not in Q(ζ₆); a rational lies everywhere.
        assert_eq!(
            Cyclotomic::root(4, 1).restrict(12),
            Cyclotomic::root(4, 1).embed(12)
        );
        assert_eq!(Cyclotomic::root(4, 1).restrict(6), None);
        assert_eq!(
            Cyclotomic::from_i64(8, 3).restrict(5),
            Some(Cyclotomic::from_i64(5, 3))
        );
    }

    #[test]
    fn cyclotomic_polynomials_match_the_known_ones() {
        assert_eq!(&*cyclotomic_polynomial(1), &[-1, 1]);
        assert_eq!(&*cyclotomic_polynomial(2), &[1, 1]);
        assert_eq!(&*cyclotomic_polynomial(6), &[1, -1, 1]);
        assert_eq!(&*cyclotomic_polynomial(12), &[1, 0, -1, 0, 1]);
        // Φ_105 is the first with a coefficient outside {−1, 0, 1}.
        let phi = cyclotomic_polynomial(105);
        assert_eq!(phi.len() - 1, 48);
        assert_eq!(phi[7], -2);
        for n in 1..=60u32 {
            let coprime = (1..=n).filter(|k| num_integer::gcd(*k, n) == 1).count();
            assert_eq!(totient(n), coprime, "φ({n})");
        }
    }

    #[test]
    fn roots_of_unity_obey_their_relations() {
        for n in [1u32, 2, 3, 4, 6, 8, 12, 15, 24] {
            let zeta = Cyclotomic::root(n, 1);
            assert!(zeta.pow(n).is_one(), "ζ_{n}^{n}");
            // The n-th roots of unity sum to zero (for n > 1).
            let sum = (0..n).fold(Cyclotomic::zero(n), |acc, k| {
                &acc + &Cyclotomic::root(n, i64::from(k))
            });
            assert_eq!(sum.is_zero(), n > 1);
            for k in 0..n as i64 {
                let r = Cyclotomic::root(n, k);
                assert!((&r * &r.conj()).is_one());
                assert_eq!(r.conj(), Cyclotomic::root(n, -k));
                assert_eq!(r.inv().unwrap(), r.conj());
                // A proper power of ζ is 1 only for multiples of n.
                assert_eq!(r.is_one(), k == 0);
            }
        }
        // i² = −1 and (1 + i)/√2-free identities in Q(ζ_8): ζ + ζ⁷ squares to 2.
        let z = Cyclotomic::root(8, 1);
        let sqrt2 = &z + &z.conj();
        assert_eq!((&sqrt2 * &sqrt2).as_rational(), Some(q(2, 1)));
        assert_eq!(sqrt2.as_rational(), None);
        // √−3 lives in Q(ζ_3): (ζ − ζ²)² = −3.
        let w = Cyclotomic::root(3, 1);
        let d = &w - &w.pow(2);
        assert_eq!((&d * &d).as_rational(), Some(q(-3, 1)));
    }

    #[test]
    fn field_axioms_hold_on_generic_elements() {
        let n = 12;
        let mk = |seed: i64| Cyclotomic {
            n,
            coeffs: (0..4)
                .map(|i| q((seed * (i + 2) * 7) % 11 - 5, 1 + (seed + i) % 4))
                .collect(),
        };
        let (a, b, c) = (mk(1), mk(2), mk(3));
        assert_eq!(&(&a + &b) * &c, &(&a * &c) + &(&b * &c));
        assert_eq!(&(&a * &b) * &c, &a * &(&b * &c));
        assert_eq!(&a * &b, &b * &a);
        assert!((&a * &a.inv().unwrap()).is_one());
        assert_eq!((&a * &b).conj(), &a.conj() * &b.conj());
        // Galois automorphisms are ring homomorphisms, and the norm is rational.
        for k in [1, 5, 7, 11] {
            assert_eq!(
                (&a * &b).galois(k).unwrap(),
                &a.galois(k).unwrap() * &b.galois(k).unwrap()
            );
        }
        // A non-unit exponent is no automorphism.
        assert_eq!(a.galois(2), None);
        assert_eq!(Cyclotomic::root(4, 1).galois(2), None);
        let norm = [1, 5, 7, 11]
            .iter()
            .fold(Cyclotomic::one(n), |acc, k| &acc * &a.galois(*k).unwrap());
        assert!(norm.as_rational().is_some());
        assert_eq!(Cyclotomic::zero(n).inv(), None);
    }

    #[test]
    fn embeddings_commute_with_arithmetic() {
        let a = &Cyclotomic::root(4, 1) + &Cyclotomic::from_rational(4, q(2, 3));
        let b = &Cyclotomic::root(4, 3) - &Cyclotomic::from_i64(4, 5);
        let up = |x: &Cyclotomic| x.embed(12).unwrap();
        assert_eq!(up(&(&a * &b)), &up(&a) * &up(&b));
        assert_eq!(up(&Cyclotomic::root(4, 1)), Cyclotomic::root(12, 3));
        assert_eq!(a.embed(6), None);
        assert_eq!(
            Cyclotomic::root_of_unity(12, 1, 3),
            Some(Cyclotomic::root(12, 4))
        );
        assert_eq!(Cyclotomic::root_of_unity(12, 1, 5), None);
        assert_eq!(
            format!("{}", &Cyclotomic::root(3, 1) - &Cyclotomic::from_i64(3, 2)),
            "-2 + ζ3"
        );
    }
}
