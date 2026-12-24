//! Dense polynomials over `F_p`, low degree first, no trailing zeros.

use crate::fp::{mod_inv_u64, mul_mod_u64};

/// `a` without its trailing zeros.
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
            out[i + j] = (out[i + j] + mul_mod_u64(*x, *y, p)) % p;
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
        let c = mul_mod_u64(top, inv, p);
        let base = rem.len() - d;
        for (i, x) in b[..d].iter().enumerate() {
            rem[base + i] = (rem[base + i] + p - mul_mod_u64(c, *x, p)) % p;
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
            a.iter().map(|x| mul_mod_u64(*x, inv, p)).collect()
        }
    }
}

/// The monic greatest common divisor.
pub fn gcd(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    let (mut a, mut b) = (trim(a.to_vec()), trim(b.to_vec()));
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
        s0.iter().map(|x| mul_mod_u64(*x, inv, p)).collect(),
        t0.iter().map(|x| mul_mod_u64(*x, inv, p)).collect(),
    )
}

/// `base^exp` modulo the nonconstant polynomial `m`.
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
            .map(|(i, x)| mul_mod_u64(*x, i as u64 % p, p))
            .collect(),
    )
}

/// All roots in `F_p` of a polynomial, for an odd prime `p`.
pub fn roots(f: &[u64], p: u64) -> Vec<u64> {
    let f = trim(f.to_vec());
    if f.len() <= 1 {
        return Vec::new();
    }
    // gcd(x^p − x, f) is the product of the distinct linear factors.
    let mut xp = pow_rem(&[0, 1], p, &f, p);
    xp.resize(xp.len().max(2), 0);
    xp[1] = (xp[1] + p - 1) % p;
    let linear = gcd(&f, &trim(xp), p);
    let mut out = Vec::new();
    split(&linear, p, 1, &mut out);
    out.sort_unstable();
    out
}

fn split(f: &[u64], p: u64, shift: u64, out: &mut Vec<u64>) {
    match f.len() {
        0 | 1 => {}
        2 => out.push(mul_mod_u64(
            p - f[0],
            mod_inv_u64(f[1], p).expect("nonzero"),
            p,
        )),
        _ => {
            // (x + a)^{(p−1)/2} − 1 separates the roots r by the character of r + a.
            let mut a = shift;
            loop {
                let mut h = pow_rem(&[a % p, 1], (p - 1) / 2, f, p);
                if h.is_empty() {
                    h.push(0);
                }
                h[0] = (h[0] + p - 1) % p;
                let g = gcd(f, &trim(h), p);
                if g.len() > 1 && g.len() < f.len() {
                    let q = div_rem(f, &g, p).0;
                    split(&g, p, a + 1, out);
                    split(&q, p, a + 1, out);
                    return;
                }
                a += 1;
            }
        }
    }
}
