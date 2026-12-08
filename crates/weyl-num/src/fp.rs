//! 63-bit prime pool (`PrimeTable`, `PrimeId`) and prime-field arithmetic (`Fp`).

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use crate::field::Field;

/// Curated pool of 63-bit primes (`< 2^63`, all verified prime).
///
/// Chosen near `2^63` so each prime carries ~63 bits of CRT capacity while leaving
/// headroom for signed/u128 intermediate reduction without overflow.
pub const PRIMES_63: &[u64] = &[
    9_223_372_036_854_775_783, // 2^63 - 25
    9_223_372_036_854_775_643, // 2^63 - 165
    9_223_372_036_854_775_549, // 2^63 - 259
    9_223_372_036_854_775_507, // 2^63 - 301
    9_223_372_036_854_775_433, // 2^63 - 375
    9_223_372_036_854_775_421, // 2^63 - 387
    9_223_372_036_854_775_417, // 2^63 - 391
    9_223_372_036_854_775_399, // 2^63 - 409
    9_223_372_036_854_775_351, // 2^63 - 457
    9_223_372_036_854_775_337, // 2^63 - 471
    9_223_372_036_854_775_291, // 2^63 - 517
    9_223_372_036_854_775_279, // 2^63 - 529
    9_223_372_036_854_775_259, // 2^63 - 549
    9_223_372_036_854_775_181, // 2^63 - 627
    9_223_372_036_854_775_159, // 2^63 - 649
    9_223_372_036_854_775_139, // 2^63 - 669
];

/// `c_i = 2^63 - PRIMES_63[i]` for fast pseudo-Mersenne modular reduction.
const DELTAS_63: &[u64] = &[
    25, 165, 259, 301, 375, 387, 391, 409, 457, 471, 517, 529, 549, 627, 649, 669,
];

const MASK_63: u128 = (1u128 << 63) - 1;

/// Exact reduction of a product `x < p^2` modulo `p = 2^63 - c` (`c <= 669`) without division.
#[inline(always)]
fn reduce_pseudo_mersenne(x: u128, p: u64, c: u64) -> u64 {
    // 2^63 ≡ c (mod p). First fold: y < 670 * 2^63 < 2^73.
    let y = (x >> 63) * (c as u128) + (x & MASK_63);
    // Second fold: z < 669 * 669 + 2^63 < 2 * p (fits in u64).
    let z = ((y >> 63) as u64) * c + ((y & MASK_63) as u64);
    if z >= p { z - p } else { z }
}

/// Index into [`PrimeTable`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PrimeId(pub u16);

impl PrimeId {
    /// Sentinel used by `Field::zero()` / `Field::one()` when prime context is inherited
    /// from the paired operand.
    pub const UNIVERSAL: Self = Self(u16::MAX);

    #[inline(always)]
    pub fn modulus(self) -> u64 {
        if self == Self::UNIVERSAL {
            PRIMES_63[0]
        } else {
            PRIMES_63[self.0 as usize]
        }
    }

    #[inline(always)]
    fn delta(self) -> u64 {
        if self == Self::UNIVERSAL {
            DELTAS_63[0]
        } else {
            DELTAS_63[self.0 as usize]
        }
    }
}

/// Curated 63-bit prime pool manager.
#[derive(Debug, Clone)]
pub struct PrimeTable;

impl PrimeTable {
    pub fn len() -> usize {
        PRIMES_63.len()
    }

    pub fn is_empty() -> bool {
        PRIMES_63.is_empty()
    }

    pub fn get(id: PrimeId) -> u64 {
        id.modulus()
    }

    pub fn id(index: usize) -> Option<PrimeId> {
        (index < PRIMES_63.len()).then_some(PrimeId(index as u16))
    }

    /// Select the first `k` primes that do not divide `avoid` (e.g., common denominator `D_k`).
    pub fn select_coprime(k: usize, avoid: u64) -> Vec<PrimeId> {
        PRIMES_63
            .iter()
            .enumerate()
            .filter(|&(_, &p)| avoid == 0 || !avoid.is_multiple_of(p))
            .take(k)
            .map(|(i, _)| PrimeId(i as u16))
            .collect()
    }
}

/// Element of the prime field $\mathbb{F}_p$ with $p < 2^{63}$.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Fp {
    pub v: u64,
    pub p: PrimeId,
}

impl Fp {
    #[inline(always)]
    pub fn new(val: u64, p: PrimeId) -> Self {
        let m = p.modulus();
        // Every prime in PRIMES_63 satisfies m > 2^62, so val < 3 * m.
        let mut v = val;
        if v >= m {
            v -= m;
            if v >= m {
                v -= m;
            }
        }
        Self { v, p }
    }

    /// Construct from a word already guaranteed to be in `[0, p.modulus())`.
    #[inline(always)]
    pub fn from_canonical(v: u64, p: PrimeId) -> Self {
        debug_assert!(v < p.modulus());
        Self { v, p }
    }

    #[inline(always)]
    pub fn from_i64(val: i64, p: PrimeId) -> Self {
        let m = p.modulus();
        let v = if val >= 0 {
            let u = val as u64;
            if u >= m { u - m } else { u }
        } else {
            let u = val.unsigned_abs();
            let r = if u >= m { u - m } else { u };
            if r == 0 { 0 } else { m - r }
        };
        Self { v, p }
    }

    #[inline(always)]
    pub fn zero_in(p: PrimeId) -> Self {
        Self { v: 0, p }
    }

    #[inline(always)]
    pub fn one_in(p: PrimeId) -> Self {
        Self { v: 1, p }
    }

    #[inline(always)]
    pub fn value(self) -> u64 {
        self.v
    }

    #[inline(always)]
    pub fn modulus(self) -> u64 {
        self.p.modulus()
    }

    #[inline]
    pub fn pow(self, mut exp: u64) -> Self {
        let p = self.p;
        let m = p.modulus();
        let c = p.delta();
        let mut base = self.v;
        let mut acc = 1u64;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = reduce_pseudo_mersenne(acc as u128 * base as u128, m, c);
            }
            base = reduce_pseudo_mersenne(base as u128 * base as u128, m, c);
            exp >>= 1;
        }
        Self { v: acc, p }
    }

    #[inline(always)]
    fn resolve_prime(a: PrimeId, b: PrimeId) -> PrimeId {
        if a == b {
            a
        } else if a == PrimeId::UNIVERSAL {
            b
        } else if b == PrimeId::UNIVERSAL {
            a
        } else {
            panic!("Fp operands must belong to the same prime field: {a:?} != {b:?}");
        }
    }
}

impl fmt::Display for Fp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (mod p{})", self.v, self.p.0)
    }
}

impl Add for Fp {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        let p = Self::resolve_prime(self.p, rhs.p);
        let m = p.modulus();
        // Both operands are < m < 2^63, so self.v + rhs.v never overflows u64.
        let sum = self.v + rhs.v;
        let v = if sum >= m { sum - m } else { sum };
        Self { v, p }
    }
}

impl Sub for Fp {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        let p = Self::resolve_prime(self.p, rhs.p);
        let m = p.modulus();
        let v = if self.v >= rhs.v {
            self.v - rhs.v
        } else {
            m - (rhs.v - self.v)
        };
        Self { v, p }
    }
}

impl Mul for Fp {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        let p = Self::resolve_prime(self.p, rhs.p);
        let v = reduce_pseudo_mersenne(self.v as u128 * rhs.v as u128, p.modulus(), p.delta());
        Self { v, p }
    }
}

impl Neg for Fp {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        if self.v == 0 {
            self
        } else {
            Self {
                v: self.p.modulus() - self.v,
                p: self.p,
            }
        }
    }
}

impl Field for Fp {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            v: 0,
            p: PrimeId::UNIVERSAL,
        }
    }

    #[inline(always)]
    fn one() -> Self {
        Self {
            v: 1,
            p: PrimeId::UNIVERSAL,
        }
    }

    #[inline]
    fn inv(self) -> Option<Self> {
        if self.v == 0 {
            return None;
        }
        let inv_v = mod_inv_u64(self.v, self.p.modulus())?;
        Some(Self {
            v: inv_v,
            p: self.p,
        })
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        self.v == 0
    }
}

/// Extended Euclidean modular inverse of `a (mod m)`.
#[inline]
pub fn mod_inv_u64(a: u64, m: u64) -> Option<u64> {
    if m <= 1 {
        return None;
    }
    // Unsigned alternating-sign Bézout coefficients: `t_k <= m` always fits in `u64`.
    let mut r0 = m;
    let mut r1 = if a >= m { a % m } else { a };
    let mut t0 = 0u64;
    let mut t1 = 1u64;
    let mut r0_neg = true;

    while r1 != 0 {
        let q = r0 / r1;
        let next_r = r0 - q * r1;
        r0 = r1;
        r1 = next_r;
        let next_t = t0 + q * t1;
        t0 = t1;
        t1 = next_t;
        r0_neg = !r0_neg;
    }

    if r0 != 1 {
        return None;
    }
    Some(if r0_neg { m - t0 } else { t0 })
}

/// Deterministic Miller-Rabin primality test for all 64-bit unsigned integers.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    // Deterministic witness set for all u64 (Sinclair / Jim Sinclair 2011).
    for &a in &[2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a % n == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a % n, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u128;
    let mut b = (base % m) as u128;
    let m128 = m as u128;
    base %= m;
    let _ = base;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m128;
        }
        b = (b * b) % m128;
        exp >>= 1;
    }
    acc as u64
}
