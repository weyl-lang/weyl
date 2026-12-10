//! Factorization of polynomials over `Q` and `Q(ζ_n)` into irreducibles.
//!
//! * Over `Q`: Zassenhaus. The primitive integer polynomial is factored modulo a prime
//!   (distinct-degree, then equal-degree splitting), the factors are Hensel-lifted past
//!   the Mignotte bound, and every subset of lifted factors is tried in increasing size
//!   as a divisor over `Z`. The search is exhaustive, so what is left undivided is
//!   irreducible.
//! * Over `Q(ζ_n)`: Trager. For a shift `s` that makes the norm
//!   `N(t) = ∏_σ σ(f(t − sζ))` squarefree, the irreducible factors of `f` are the
//!   `gcd(f(t − sζ), N_j)` over the irreducible factors `N_j ∈ Q[t]` of the norm.
//! * Several variables: Kronecker's substitution `x_i ↦ s^{B^i}` turns the polynomial
//!   into a univariate one whose irreducible factors are recombined, again exhaustively
//!   and in increasing size, into divisors of the original. This is exponential and is
//!   refused beyond a size limit; `None` means "not decided", never "irreducible".
//!
//! Every factorization is multiplied back and compared with the input before it is
//! returned.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::poly::{Monomial, Poly};
use super::roots::UniPoly;
use crate::cyclotomic::{Cyclotomic, totient};
use crate::fp::{is_prime_u64, mod_inv_u64};
use crate::rational::Rational;

// ---------------------------------------------------------------------------------------
// Dense polynomials over F_p, low degree first, no trailing zeros
// ---------------------------------------------------------------------------------------

mod fp {
    use super::mod_inv_u64;

    pub fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
        (u128::from(a) * u128::from(b) % u128::from(p)) as u64
    }

    pub fn trim(mut a: Vec<u64>) -> Vec<u64> {
        while a.last() == Some(&0) {
            a.pop();
        }
        a
    }

    pub fn sub(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        let mut out = vec![0; a.len().max(b.len())];
        for (i, x) in out.iter_mut().enumerate() {
            let (l, r) = (
                a.get(i).copied().unwrap_or(0),
                b.get(i).copied().unwrap_or(0),
            );
            *x = (l + p - r) % p;
        }
        trim(out)
    }

    pub fn mul(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0u64; a.len() + b.len() - 1];
        for (i, x) in a.iter().enumerate() {
            if *x == 0 {
                continue;
            }
            for (j, y) in b.iter().enumerate() {
                out[i + j] = (out[i + j] + mul_mod(*x, *y, p)) % p;
            }
        }
        trim(out)
    }

    /// Quotient and remainder; `b` is nonzero.
    pub fn div_rem(a: &[u64], b: &[u64], p: u64) -> (Vec<u64>, Vec<u64>) {
        let d = b.len() - 1;
        let inv = mod_inv_u64(b[d], p).expect("nonzero leading coefficient");
        let mut rem = a.to_vec();
        let mut quot = vec![0u64; rem.len().saturating_sub(d)];
        while rem.len() > d {
            let top = rem.pop().expect("longer than the divisor");
            if top == 0 {
                continue;
            }
            let c = mul_mod(top, inv, p);
            let base = rem.len() - d;
            for (i, x) in b[..d].iter().enumerate() {
                rem[base + i] = (rem[base + i] + p - mul_mod(c, *x, p)) % p;
            }
            quot[base] = c;
        }
        (trim(quot), trim(rem))
    }

    pub fn monic(a: &[u64], p: u64) -> Vec<u64> {
        match a.last() {
            None => Vec::new(),
            Some(lead) => {
                let inv = mod_inv_u64(*lead, p).expect("nonzero");
                a.iter().map(|x| mul_mod(*x, inv, p)).collect()
            }
        }
    }

    pub fn gcd(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        let (mut a, mut b) = (a.to_vec(), b.to_vec());
        while !b.is_empty() {
            let r = div_rem(&a, &b, p).1;
            a = b;
            b = r;
        }
        monic(&a, p)
    }

    /// `(s, t)` with `s·a + t·b = 1` for coprime `a`, `b`.
    pub fn bezout(a: &[u64], b: &[u64], p: u64) -> (Vec<u64>, Vec<u64>) {
        let (mut r0, mut r1) = (a.to_vec(), b.to_vec());
        let (mut s0, mut s1) = (vec![1u64], Vec::new());
        let (mut t0, mut t1) = (Vec::new(), vec![1u64]);
        while !r1.is_empty() {
            let (q, r) = div_rem(&r0, &r1, p);
            let s = sub(&s0, &mul(&q, &s1, p), p);
            let t = sub(&t0, &mul(&q, &t1, p), p);
            (r0, r1) = (r1, r);
            (s0, s1) = (s1, s);
            (t0, t1) = (t1, t);
        }
        assert_eq!(r0.len(), 1, "the polynomials are coprime");
        let inv = mod_inv_u64(r0[0], p).expect("nonzero");
        (
            s0.iter().map(|x| mul_mod(*x, inv, p)).collect(),
            t0.iter().map(|x| mul_mod(*x, inv, p)).collect(),
        )
    }

    pub fn pow_rem(base: &[u64], mut exp: u64, m: &[u64], p: u64) -> Vec<u64> {
        let mut out = vec![1u64];
        let mut b = div_rem(base, m, p).1;
        while exp > 0 {
            if exp & 1 == 1 {
                out = div_rem(&mul(&out, &b, p), m, p).1;
            }
            b = div_rem(&mul(&b, &b, p), m, p).1;
            exp >>= 1;
        }
        out
    }

    pub fn derivative(a: &[u64], p: u64) -> Vec<u64> {
        trim(
            a.iter()
                .enumerate()
                .skip(1)
                .map(|(i, x)| mul_mod(*x, i as u64 % p, p))
                .collect(),
        )
    }

    /// The irreducible factors of a monic squarefree polynomial, for an odd prime `p`.
    pub fn factor(f: &[u64], p: u64) -> Vec<Vec<u64>> {
        let mut out = Vec::new();
        let mut rest = f.to_vec();
        let mut frobenius = vec![0, 1];
        let mut d = 0;
        while rest.len() > 1 {
            d += 1;
            if 2 * d > rest.len() - 1 {
                out.push(rest);
                break;
            }
            frobenius = pow_rem(&frobenius, p, &rest, p);
            let g = gcd(&sub(&frobenius, &[0, 1], p), &rest, p);
            if g.len() > 1 {
                equal_degree(&g, d, p, &mut out);
                rest = div_rem(&rest, &g, p).0;
                frobenius = div_rem(&frobenius, &rest, p).1;
            }
        }
        out.sort();
        out
    }

    /// Split a product of irreducibles of degree `d`.
    fn equal_degree(g: &[u64], d: usize, p: u64, out: &mut Vec<Vec<u64>>) {
        if g.len() - 1 == d {
            out.push(g.to_vec());
            return;
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (g.len() as u64) ^ g[0];
        loop {
            // A pseudo-random polynomial of degree below deg g.
            let r: Vec<u64> = (0..g.len() - 1)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 11) % p
                })
                .collect();
            let r = trim(r);
            if r.len() <= 1 {
                continue;
            }
            // r^{(p^d − 1)/2} = (r · r^p ⋯ r^{p^{d−1}})^{(p−1)/2}
            let mut trace = vec![1u64];
            let mut power = r.clone();
            for _ in 0..d {
                trace = div_rem(&mul(&trace, &power, p), g, p).1;
                power = pow_rem(&power, p, g, p);
            }
            let h = pow_rem(&trace, (p - 1) / 2, g, p);
            let part = gcd(&sub(&h, &[1], p), g, p);
            if part.len() > 1 && part.len() < g.len() {
                equal_degree(&part, d, p, out);
                equal_degree(&div_rem(g, &part, p).0, d, p, out);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Dense polynomials over Z and Z/m, low degree first
// ---------------------------------------------------------------------------------------

type ZPoly = Vec<BigInt>;

fn z_trim(mut a: ZPoly) -> ZPoly {
    while a.last().is_some_and(Zero::is_zero) {
        a.pop();
    }
    a
}

fn z_mul(a: &[BigInt], b: &[BigInt]) -> ZPoly {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![BigInt::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        if x.is_zero() {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    z_trim(out)
}

fn z_sub(a: &[BigInt], b: &[BigInt]) -> ZPoly {
    let mut out = vec![BigInt::zero(); a.len().max(b.len())];
    for (i, x) in out.iter_mut().enumerate() {
        *x = a.get(i).cloned().unwrap_or_default() - b.get(i).cloned().unwrap_or_default();
    }
    z_trim(out)
}

fn z_add(a: &[BigInt], b: &[BigInt]) -> ZPoly {
    let mut out = vec![BigInt::zero(); a.len().max(b.len())];
    for (i, x) in out.iter_mut().enumerate() {
        *x = a.get(i).cloned().unwrap_or_default() + b.get(i).cloned().unwrap_or_default();
    }
    z_trim(out)
}

fn z_mod(a: &[BigInt], m: &BigInt) -> ZPoly {
    z_trim(a.iter().map(|x| x.mod_floor(m)).collect())
}

/// Quotient and remainder modulo `m` by a monic polynomial.
fn z_div_rem_monic(a: &[BigInt], b: &[BigInt], m: &BigInt) -> (ZPoly, ZPoly) {
    let d = b.len() - 1;
    debug_assert!(b[d].is_one());
    let mut rem = z_mod(a, m);
    let mut quot = vec![BigInt::zero(); rem.len().saturating_sub(d)];
    while rem.len() > d {
        let top = rem.pop().expect("longer than the divisor");
        if top.is_zero() {
            continue;
        }
        let base = rem.len() - d;
        for (i, x) in b[..d].iter().enumerate() {
            rem[base + i] = (&rem[base + i] - &top * x).mod_floor(m);
        }
        quot[base] = top;
    }
    (z_trim(quot), z_trim(rem))
}

fn z_content(a: &[BigInt]) -> BigInt {
    a.iter().fold(BigInt::zero(), |acc, x| acc.gcd(x))
}

fn z_primitive(a: &[BigInt]) -> ZPoly {
    let c = z_content(a);
    if c.is_zero() {
        return Vec::new();
    }
    let sign = if a.last().is_some_and(Signed::is_negative) {
        -c
    } else {
        c
    };
    a.iter().map(|x| x / &sign).collect()
}

/// `a / b` if the division is exact over `Z`.
fn z_div_exact(a: &[BigInt], b: &[BigInt]) -> Option<ZPoly> {
    if b.is_empty() || a.len() < b.len() {
        return a.is_empty().then(Vec::new);
    }
    let d = b.len() - 1;
    let mut rem = a.to_vec();
    let mut quot = vec![BigInt::zero(); rem.len() - d];
    while rem.len() > d {
        let top = rem.pop().expect("longer than the divisor");
        if top.is_zero() {
            continue;
        }
        let (q, r) = top.div_rem(&b[d]);
        if !r.is_zero() {
            return None;
        }
        let base = rem.len() - d;
        for (i, x) in b[..d].iter().enumerate() {
            rem[base + i] -= &q * x;
        }
        quot[base] = q;
    }
    rem.iter().all(Zero::is_zero).then(|| z_trim(quot))
}

fn to_fp(a: &[BigInt], p: u64) -> Vec<u64> {
    let m = BigInt::from(p);
    fp::trim(
        a.iter()
            .map(|x| x.mod_floor(&m).to_u64().expect("reduced"))
            .collect(),
    )
}

fn from_fp(a: &[u64]) -> ZPoly {
    a.iter().map(|x| BigInt::from(*x)).collect()
}

/// One quadratic Hensel step: from `f ≡ g·h`, `s·g + t·h ≡ 1 (mod m)` with `h` monic to
/// the same modulo `m²`.
fn hensel_step(
    f: &[BigInt],
    g: &[BigInt],
    h: &[BigInt],
    s: &[BigInt],
    t: &[BigInt],
    m: &BigInt,
) -> (ZPoly, ZPoly, ZPoly, ZPoly) {
    let m2 = m * m;
    let e = z_mod(&z_sub(f, &z_mul(g, h)), &m2);
    let (q, r) = z_div_rem_monic(&z_mul(s, &e), h, &m2);
    let g_new = z_mod(&z_add(&z_add(g, &z_mul(t, &e)), &z_mul(&q, g)), &m2);
    let h_new = z_mod(&z_add(h, &r), &m2);
    let b = z_mod(
        &z_sub(
            &z_add(&z_mul(s, &g_new), &z_mul(t, &h_new)),
            &[BigInt::one()],
        ),
        &m2,
    );
    let (c, d) = z_div_rem_monic(&z_mul(s, &b), &h_new, &m2);
    let s_new = z_mod(&z_sub(s, &d), &m2);
    let t_new = z_mod(&z_sub(&z_sub(t, &z_mul(t, &b)), &z_mul(&c, &g_new)), &m2);
    (g_new, h_new, s_new, t_new)
}

/// Lift the monic factors of a monic `f` modulo `p` to factors modulo `p^(2^steps)`.
fn hensel_lift(
    f_monic: &dyn Fn(&BigInt) -> ZPoly,
    factors: &[Vec<u64>],
    p: u64,
    steps: u32,
) -> Vec<ZPoly> {
    let mut out = Vec::with_capacity(factors.len());
    // Split off one factor at a time: f = h · (the rest), then recurse on the rest.
    let mut target: Box<dyn Fn(&BigInt) -> ZPoly + '_> = Box::new(|m| f_monic(m));
    for (i, factor) in factors.iter().enumerate() {
        if i + 1 == factors.len() {
            let mut modulus = BigInt::from(p);
            for _ in 0..steps {
                modulus = &modulus * &modulus;
            }
            out.push(target(&modulus));
            break;
        }
        let rest = factors[i + 1..]
            .iter()
            .fold(vec![1u64], |acc, g| fp::mul(&acc, g, p));
        let (s, t) = fp::bezout(&rest, factor, p);
        // g = the rest, h = this factor (monic), s·g + t·h = 1.
        let (mut g, mut h, mut s, mut t) =
            (from_fp(&rest), from_fp(factor), from_fp(&s), from_fp(&t));
        let mut modulus = BigInt::from(p);
        for _ in 0..steps {
            let f = target(&(&modulus * &modulus));
            (g, h, s, t) = hensel_step(&f, &g, &h, &s, &t, &modulus);
            modulus = &modulus * &modulus;
        }
        out.push(h);
        let lifted_rest = g;
        target = Box::new(move |m| z_mod(&lifted_rest, m));
    }
    out
}

fn symmetric(a: &[BigInt], m: &BigInt) -> ZPoly {
    let half = m / 2;
    z_trim(
        a.iter()
            .map(|x| {
                let r = x.mod_floor(m);
                if r > half { r - m } else { r }
            })
            .collect(),
    )
}

pub(super) fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut pick: Vec<usize> = (0..k).collect();
    if k > n {
        return out;
    }
    loop {
        out.push(pick.clone());
        let mut i = k;
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            if pick[i] != i + n - k {
                break;
            }
        }
        pick[i] += 1;
        for j in i + 1..k {
            pick[j] = pick[j - 1] + 1;
        }
    }
}

/// The irreducible factors over `Z` of a primitive squarefree polynomial of positive
/// degree. `None` if the recombination would be too large.
fn factor_squarefree_integer(f: &[BigInt]) -> Option<Vec<ZPoly>> {
    let degree = f.len() - 1;
    if degree == 1 {
        return Some(vec![f.to_vec()]);
    }
    let lead = f[degree].clone();
    // A prime that keeps the degree and the squarefreeness, with few modular factors.
    let mut best: Option<(u64, Vec<Vec<u64>>)> = None;
    let mut p = (1u64 << 31) + 10;
    let mut tried = 0;
    while tried < 6 {
        p += 1;
        if !is_prime_u64(p) {
            continue;
        }
        let image = to_fp(f, p);
        if image.len() != f.len() {
            continue;
        }
        let image = fp::monic(&image, p);
        if fp::gcd(&image, &fp::derivative(&image, p), p).len() > 1 {
            continue;
        }
        tried += 1;
        let factors = fp::factor(&image, p);
        if best
            .as_ref()
            .is_none_or(|(_, known)| factors.len() < known.len())
        {
            best = Some((p, factors));
        }
        if best.as_ref().is_some_and(|(_, known)| known.len() == 1) {
            return Some(vec![f.to_vec()]);
        }
    }
    let (p, modular) = best.expect("six primes were tried");
    if modular.len() > 20 {
        return None;
    }
    // Mignotte: a factor g of f has ‖g‖∞ ≤ 2^deg · ‖f‖₂; candidates are lc(f)·(monic factor).
    let norm_sq: BigInt = f.iter().map(|x| x * x).sum();
    let bound = (norm_sq.sqrt() + 1) * (BigInt::one() << degree) * lead.abs() * 2;
    let mut steps = 0;
    let mut modulus = BigInt::from(p);
    while modulus <= bound {
        modulus = &modulus * &modulus;
        steps += 1;
    }
    let lead_for = lead.clone();
    let f_owned = f.to_vec();
    let f_monic = move |m: &BigInt| -> ZPoly {
        let inv = lead_for
            .modinv(m)
            .expect("the prime does not divide the leading coefficient");
        z_mod(&f_owned.iter().map(|x| x * &inv).collect::<Vec<_>>(), m)
    };
    let mut pool = hensel_lift(&f_monic, &modular, p, steps);
    let mut rest = f.to_vec();
    let mut out = Vec::new();
    let mut size = 1;
    while 2 * size <= pool.len() {
        let mut found = None;
        for subset in combinations(pool.len(), size) {
            let lc = rest.last().expect("nonzero").clone();
            let product = subset
                .iter()
                .fold(vec![lc], |acc, i| z_mod(&z_mul(&acc, &pool[*i]), &modulus));
            let candidate = z_primitive(&symmetric(&product, &modulus));
            if candidate.len() < 2 {
                continue;
            }
            if let Some(quotient) = z_div_exact(&rest, &candidate) {
                found = Some((subset, candidate, quotient));
                break;
            }
        }
        match found {
            Some((subset, candidate, quotient)) => {
                out.push(candidate);
                rest = quotient;
                for i in subset.into_iter().rev() {
                    pool.remove(i);
                }
            }
            None => size += 1,
        }
    }
    if rest.len() > 1 {
        out.push(z_primitive(&rest));
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------
// Univariate polynomials over Q(ζ_n)
// ---------------------------------------------------------------------------------------

fn u_mul(a: &UniPoly, b: &UniPoly) -> UniPoly {
    if a.is_zero() || b.is_zero() {
        return UniPoly::new(a.n, Vec::new());
    }
    let mut out = vec![Cyclotomic::zero(a.n); a.coeffs.len() + b.coeffs.len() - 1];
    for (i, x) in a.coeffs.iter().enumerate() {
        for (j, y) in b.coeffs.iter().enumerate() {
            out[i + j] = &out[i + j] + &(x * y);
        }
    }
    UniPoly::new(a.n, out)
}

/// `f(t + a)`.
fn u_shift(f: &UniPoly, a: &Cyclotomic) -> UniPoly {
    let n = f.n;
    let linear = UniPoly::new(n, vec![a.clone(), Cyclotomic::one(n)]);
    let mut acc = UniPoly::new(n, Vec::new());
    for c in f.coeffs.iter().rev() {
        acc = u_mul(&acc, &linear);
        let mut coeffs = acc.coeffs;
        if coeffs.is_empty() {
            coeffs.push(c.clone());
        } else {
            coeffs[0] = &coeffs[0] + c;
        }
        acc = UniPoly::new(n, coeffs);
    }
    acc
}

/// A polynomial with rational coefficients as a primitive integer polynomial.
fn to_integer(f: &UniPoly) -> Option<ZPoly> {
    let rationals: Vec<Rational> = f
        .coeffs
        .iter()
        .map(Cyclotomic::as_rational)
        .collect::<Option<_>>()?;
    let denominator = rationals.iter().fold(BigInt::one(), |acc, r| {
        acc.lcm(&BigInt::from(r.denom().clone()))
    });
    Some(z_primitive(
        &rationals
            .iter()
            .map(|r| r.numer() * &denominator / BigInt::from(r.denom().clone()))
            .collect::<Vec<_>>(),
    ))
}

fn from_integer(n: u32, f: &[BigInt]) -> UniPoly {
    UniPoly::new(
        n,
        f.iter()
            .map(|x| Cyclotomic::from_rational(n, Rational::from_bigint(x.clone())))
            .collect(),
    )
    .monic()
}

/// The squarefree decomposition `f = c · ∏ g_i^i` (Yun): the pairs `(g_i, i)` with `g_i`
/// monic, squarefree and pairwise coprime.
pub fn squarefree_decomposition(f: &UniPoly) -> Vec<(UniPoly, usize)> {
    let mut out = Vec::new();
    if f.degree() == 0 {
        return out;
    }
    let f = f.monic();
    let d = f.derivative();
    let g = f.gcd(&d);
    let mut b = f.div_rem(&g).0;
    let mut c = d.div_rem(&g).0;
    let mut i = 1;
    loop {
        // d = c − b′
        let b_prime = b.derivative();
        let len = c.coeffs.len().max(b_prime.coeffs.len());
        let zero = Cyclotomic::zero(f.n);
        let diff = UniPoly::new(
            f.n,
            (0..len)
                .map(|k| c.coeffs.get(k).unwrap_or(&zero) - b_prime.coeffs.get(k).unwrap_or(&zero))
                .collect(),
        );
        let a = b.gcd(&diff);
        if a.degree() > 0 {
            out.push((a.clone(), i));
        }
        b = b.div_rem(&a).0;
        if b.degree() == 0 {
            break;
        }
        c = diff.div_rem(&a).0;
        i += 1;
    }
    out
}

/// The monic irreducible factors over `Q(ζ_n)` of a squarefree polynomial.
fn factor_squarefree(f: &UniPoly) -> Option<Vec<UniPoly>> {
    let n = f.n;
    let f = f.monic();
    if f.degree() <= 1 {
        return Some(if f.degree() == 1 { vec![f] } else { Vec::new() });
    }
    if totient(n) == 1
        && let Some(integer) = to_integer(&f)
    {
        return Some(
            factor_squarefree_integer(&integer)?
                .iter()
                .map(|g| from_integer(n, g))
                .collect(),
        );
    }
    let units: Vec<i64> = (1..=i64::from(n))
        .filter(|k| k.gcd(&i64::from(n)) == 1)
        .collect();
    let zeta = Cyclotomic::root(n, 1);
    for s in 0..64i64 {
        let shift = zeta.scale(&Rational::from_i64(-s));
        let shifted = u_shift(&f, &shift);
        // The norm: the product over the Galois group.
        let norm = units
            .iter()
            .fold(UniPoly::new(n, vec![Cyclotomic::one(n)]), |acc, k| {
                u_mul(
                    &acc,
                    &UniPoly::new(
                        n,
                        shifted
                            .coeffs
                            .iter()
                            .map(|c| c.galois(*k).expect("k is a unit modulo n"))
                            .collect(),
                    ),
                )
            });
        if norm.gcd(&norm.derivative()).degree() > 0 {
            continue;
        }
        let integer = to_integer(&norm).expect("a norm has rational coefficients");
        let pieces = factor_squarefree_integer(&integer)?;
        if pieces.len() == 1 {
            return Some(vec![f]);
        }
        let back = zeta.scale(&Rational::from_i64(s));
        let factors: Vec<UniPoly> = pieces
            .iter()
            .map(|piece| u_shift(&shifted.gcd(&from_integer(n, piece)), &back))
            .collect();
        return Some(factors);
    }
    None
}

/// The monic irreducible factors of `f` over `Q(ζ_n)` with their multiplicities, sorted
/// by degree. `None` if the factorization was not decided within the limits.
pub fn factor_univariate(f: &UniPoly) -> Option<Vec<(UniPoly, usize)>> {
    let mut out = Vec::new();
    for (part, multiplicity) in squarefree_decomposition(f) {
        for factor in factor_squarefree(&part)? {
            out.push((factor, multiplicity));
        }
    }
    // The product is the input, up to its leading coefficient.
    let product = out.iter().fold(
        UniPoly::new(f.n, vec![Cyclotomic::one(f.n)]),
        |acc, (g, e)| (0..*e).fold(acc, |acc, _| u_mul(&acc, g)),
    );
    assert!(
        f.degree() == 0 || product == f.monic(),
        "a factorization does not multiply back to its input"
    );
    out.sort_by(|a, b| {
        a.0.degree()
            .cmp(&b.0.degree())
            .then_with(|| format!("{:?}", a.0.coeffs).cmp(&format!("{:?}", b.0.coeffs)))
    });
    Some(out)
}

// ---------------------------------------------------------------------------------------
// Several variables
// ---------------------------------------------------------------------------------------

/// `f / g` if the division is exact.
pub fn divide_exact(f: &Poly, g: &Poly) -> Option<Poly> {
    let (gm, gc) = g.leading()?;
    let inv = gc.inv().expect("nonzero");
    let mut rest = f.clone();
    let mut quotient = Poly::zero(f.order(), f.vars());
    while let Some((m, c)) = rest.leading().map(|(m, c)| (m.clone(), c.clone())) {
        let q = gm.quotient_of(&m)?;
        let factor = &c * &inv;
        rest.sub_multiple(&factor, &q, g);
        quotient.add_term(q, &factor);
    }
    Some(quotient)
}

/// The largest univariate degree the Kronecker image may have.
const KRONECKER_LIMIT: usize = 2048;
/// The largest number of univariate factors recombined.
const RECOMBINATION_LIMIT: usize = 16;

/// The monic irreducible factors of `f` over `Q(ζ_n)` with their multiplicities. `None`
/// if the polynomial is too large for the method; a constant has no factors.
pub fn factor_multivariate(f: &Poly) -> Option<Vec<(Poly, usize)>> {
    let (n, vars) = (f.order(), f.vars());
    if f.degree() == 0 {
        return Some(Vec::new());
    }
    // The variables that occur, and a base larger than every exponent of f.
    let used: Vec<usize> = (0..vars)
        .filter(|i| f.terms().any(|(m, _)| m.0[*i] > 0))
        .collect();
    let base = f
        .terms()
        .flat_map(|(m, _)| m.0.iter().copied())
        .max()
        .unwrap_or(0) as usize
        + 1;
    let mut weights = Vec::with_capacity(used.len());
    let mut weight = 1usize;
    for _ in &used {
        weights.push(weight);
        weight = weight.checked_mul(base)?;
        if weight > KRONECKER_LIMIT {
            return None;
        }
    }
    let encode = |m: &Monomial| -> usize {
        used.iter()
            .zip(&weights)
            .map(|(i, w)| m.0[*i] as usize * w)
            .sum()
    };
    let decode = |mut e: usize| -> Monomial {
        let mut m = vec![0u16; vars];
        for i in &used {
            m[*i] = (e % base) as u16;
            e /= base;
        }
        Monomial(m)
    };
    let mut image = vec![Cyclotomic::zero(n); weight];
    for (m, c) in f.terms() {
        image[encode(m)] = c.clone();
    }
    let univariate = factor_univariate(&UniPoly::new(n, image))?;
    let mut pool: Vec<UniPoly> = univariate
        .iter()
        .flat_map(|(g, e)| std::iter::repeat_n(g.clone(), *e))
        .collect();
    if pool.len() > RECOMBINATION_LIMIT {
        return None;
    }
    let mut rest = f.clone();
    let mut found: Vec<Poly> = Vec::new();
    let mut size = 1;
    while 2 * size <= pool.len() {
        let mut hit = None;
        for subset in combinations(pool.len(), size) {
            let product = subset
                .iter()
                .fold(UniPoly::new(n, vec![Cyclotomic::one(n)]), |acc, i| {
                    u_mul(&acc, &pool[*i])
                });
            let mut candidate = Poly::zero(n, vars);
            for (e, c) in product.coeffs.iter().enumerate() {
                candidate.add_term(decode(e), c);
            }
            if candidate.degree() == 0 {
                continue;
            }
            if let Some(quotient) = divide_exact(&rest, &candidate) {
                hit = Some((subset, candidate.monic(), quotient));
                break;
            }
        }
        match hit {
            Some((subset, candidate, quotient)) => {
                found.push(candidate);
                rest = quotient;
                for i in subset.into_iter().rev() {
                    pool.remove(i);
                }
            }
            None => size += 1,
        }
    }
    if rest.degree() > 0 {
        found.push(rest.monic());
    }
    let mut out: Vec<(Poly, usize)> = Vec::new();
    for g in found {
        match out.iter_mut().find(|(known, _)| *known == g) {
            Some(entry) => entry.1 += 1,
            None => out.push((g, 1)),
        }
    }
    let product = out.iter().fold(
        Poly::constant(n, vars, Cyclotomic::one(n)),
        |acc, (g, e)| (0..*e).fold(acc, |acc, _| acc.mul(g)),
    );
    assert_eq!(
        product,
        f.monic(),
        "a factorization does not multiply back to its input"
    );
    out.sort_by(|a, b| {
        a.0.degree()
            .cmp(&b.0.degree())
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uni(n: u32, coeffs: &[i64]) -> UniPoly {
        UniPoly::new(
            n,
            coeffs.iter().map(|c| Cyclotomic::from_i64(n, *c)).collect(),
        )
    }

    fn degrees(factors: &[(UniPoly, usize)]) -> Vec<(usize, usize)> {
        factors.iter().map(|(g, e)| (g.degree(), *e)).collect()
    }

    #[test]
    fn over_the_rationals() {
        // (x − 1)(x + 2)(x² + 1)(x² − 2)
        let f = [
            uni(1, &[-1, 1]),
            uni(1, &[2, 1]),
            uni(1, &[1, 0, 1]),
            uni(1, &[-2, 0, 1]),
        ]
        .iter()
        .fold(uni(1, &[1]), |acc, g| u_mul(&acc, g));
        assert_eq!(
            degrees(&factor_univariate(&f).unwrap()),
            [(1, 1), (1, 1), (2, 1), (2, 1)]
        );
        // x⁴ + 1 is irreducible over Q although it splits modulo every prime.
        assert_eq!(
            degrees(&factor_univariate(&uni(1, &[1, 0, 0, 0, 1])).unwrap()),
            [(4, 1)]
        );
        // Swinnerton-Dyer: the minimal polynomial of √2 + √3, many modular factors.
        assert_eq!(
            degrees(&factor_univariate(&uni(1, &[1, 0, -10, 0, 1])).unwrap()),
            [(4, 1)]
        );
        // x¹² − 1 = Φ₁ Φ₂ Φ₃ Φ₄ Φ₆ Φ₁₂
        let mut x12 = vec![0i64; 13];
        (x12[0], x12[12]) = (-1, 1);
        assert_eq!(
            degrees(&factor_univariate(&uni(1, &x12)).unwrap()),
            [(1, 1), (1, 1), (2, 1), (2, 1), (2, 1), (4, 1)]
        );
        // Multiplicities and a non-monic input with large coefficients.
        let g = u_mul(&uni(1, &[3, 7]), &uni(1, &[3, 7]));
        let h = u_mul(&g, &uni(1, &[-1_000_003, 0, 0, 5]));
        assert_eq!(degrees(&factor_univariate(&h).unwrap()), [(1, 2), (3, 1)]);
        assert!(factor_univariate(&uni(1, &[5])).unwrap().is_empty());
    }

    #[test]
    fn over_cyclotomic_fields() {
        // x² + 1 splits over Q(i), x⁴ + 1 into two quadratics, x² − 2 stays irreducible.
        assert_eq!(
            degrees(&factor_univariate(&uni(4, &[1, 0, 1])).unwrap()),
            [(1, 1), (1, 1)]
        );
        assert_eq!(
            degrees(&factor_univariate(&uni(4, &[1, 0, 0, 0, 1])).unwrap()),
            [(2, 1), (2, 1)]
        );
        assert_eq!(
            degrees(&factor_univariate(&uni(4, &[-2, 0, 1])).unwrap()),
            [(2, 1)]
        );
        // Over Q(ζ₈) both split completely: √2 = ζ₈ + ζ₈⁻¹.
        assert_eq!(
            degrees(&factor_univariate(&uni(8, &[1, 0, 0, 0, 1])).unwrap()),
            [(1, 1); 4]
        );
        assert_eq!(
            degrees(&factor_univariate(&uni(8, &[-2, 0, 1])).unwrap()),
            [(1, 1), (1, 1)]
        );
        // x² + x + 1 over Q(ζ₃), x² + 3 too (√−3 = 2ζ₃ + 1), x³ − 2 not.
        assert_eq!(
            degrees(&factor_univariate(&uni(3, &[1, 1, 1])).unwrap()),
            [(1, 1), (1, 1)]
        );
        assert_eq!(
            degrees(&factor_univariate(&uni(3, &[3, 0, 1])).unwrap()),
            [(1, 1), (1, 1)]
        );
        assert_eq!(
            degrees(&factor_univariate(&uni(3, &[-2, 0, 0, 1])).unwrap()),
            [(3, 1)]
        );
        // Coefficients outside Q: (x − i)(x² − i) over Q(i); x² − i has no root there.
        let i = Cyclotomic::root(4, 1);
        let f = u_mul(
            &UniPoly::new(4, vec![-&i, Cyclotomic::one(4)]),
            &UniPoly::new(4, vec![-&i, Cyclotomic::zero(4), Cyclotomic::one(4)]),
        );
        assert_eq!(degrees(&factor_univariate(&f).unwrap()), [(1, 1), (2, 1)]);
    }

    fn poly(n: u32, vars: usize, terms: &[(i64, &[u16])]) -> Poly {
        let mut out = Poly::zero(n, vars);
        for (c, exps) in terms {
            let mut m = vec![0u16; vars];
            m[..exps.len()].copy_from_slice(exps);
            out.add_term(Monomial(m), &Cyclotomic::from_i64(n, *c));
        }
        out
    }

    #[test]
    fn in_several_variables() {
        // (x y − 1)(x + y)²(x² + y² + z)
        let a = poly(1, 3, &[(1, &[1, 1]), (-1, &[])]);
        let b = poly(1, 3, &[(1, &[1]), (1, &[0, 1])]);
        let c = poly(1, 3, &[(1, &[2]), (1, &[0, 2]), (1, &[0, 0, 1])]);
        let f = a.mul(&b).mul(&b).mul(&c);
        let factors = factor_multivariate(&f).unwrap();
        assert_eq!(factors.len(), 3);
        assert!(
            factors.contains(&(b.monic(), 2))
                && factors.contains(&(a.monic(), 1))
                && factors.contains(&(c.monic(), 1))
        );
        // x² + y² is irreducible over Q and splits over Q(i).
        assert_eq!(
            factor_multivariate(&poly(1, 2, &[(1, &[2]), (1, &[0, 2])]))
                .unwrap()
                .len(),
            1
        );
        let split = factor_multivariate(&poly(4, 2, &[(1, &[2]), (1, &[0, 2])])).unwrap();
        assert_eq!(split.len(), 2);
        assert!(split.iter().all(|(g, e)| g.degree() == 1 && *e == 1));
        // x² − y³ and x y − z² are irreducible.
        assert_eq!(
            factor_multivariate(&poly(1, 2, &[(1, &[2]), (-1, &[0, 3])]))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            factor_multivariate(&poly(1, 3, &[(1, &[1, 1]), (-1, &[0, 0, 2])]))
                .unwrap()
                .len(),
            1
        );
        assert!(
            factor_multivariate(&poly(1, 2, &[(7, &[])]))
                .unwrap()
                .is_empty()
        );
        // Too large for the substitution: not decided.
        assert_eq!(
            factor_multivariate(&poly(1, 4, &[(1, &[9, 9, 9, 9]), (1, &[])])),
            None
        );
    }

    #[test]
    fn exact_division() {
        let a = poly(1, 2, &[(1, &[1, 1]), (-1, &[])]);
        let b = poly(1, 2, &[(1, &[1]), (1, &[0, 1])]);
        assert_eq!(divide_exact(&a.mul(&b), &a), Some(b.clone()));
        assert_eq!(
            divide_exact(&a.mul(&b).add(&poly(1, 2, &[(1, &[])])), &a),
            None
        );
    }
}
