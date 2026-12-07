//! Univariate polynomials over `Q(ζ_n)` and their roots in that field.
//!
//! Roots are found p-adically. For a prime `p ≡ 1 (mod n)` the field has `φ(n)`
//! embeddings into `Q_p`, one for each primitive `n`-th root of unity modulo `p`. A root
//! `α ∈ Q(ζ_n)` of `f` maps under each embedding to a root of the embedded polynomial, so
//! `α` is recovered from one `F_p`-root per embedding: lift them by Newton iteration,
//! solve the Vandermonde system for the coefficients of `α`, reconstruct rationals, and
//! **verify `f(α) = 0` exactly**. Completeness is certified separately: once the found
//! roots are divided out, a cofactor without an `F_p`-root under some embedding has no
//! root in the field.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use crate::cyclotomic::{Cyclotomic, totient};
use crate::fp::is_prime_u64;
use crate::rational::{Rational, rational_reconstruct};

/// A univariate polynomial, coefficients from the constant term up, no trailing zeros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniPoly {
    pub n: u32,
    pub coeffs: Vec<Cyclotomic>,
}

impl UniPoly {
    pub fn new(n: u32, mut coeffs: Vec<Cyclotomic>) -> Self {
        while coeffs.last().is_some_and(Cyclotomic::is_zero) {
            coeffs.pop();
        }
        Self { n, coeffs }
    }

    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// The degree; zero for the zero polynomial.
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    pub fn monic(&self) -> Self {
        let Some(lead) = self.coeffs.last() else {
            return self.clone();
        };
        let inv = lead.inv().expect("leading coefficients are nonzero");
        Self::new(self.n, self.coeffs.iter().map(|c| c * &inv).collect())
    }

    pub fn eval(&self, x: &Cyclotomic) -> Cyclotomic {
        self.coeffs
            .iter()
            .rev()
            .fold(Cyclotomic::zero(self.n), |acc, c| &(&acc * x) + c)
    }

    pub fn derivative(&self) -> Self {
        Self::new(
            self.n,
            self.coeffs
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c.scale(&Rational::from_i64(i as i64)))
                .collect(),
        )
    }

    /// Quotient and remainder on division by a nonzero polynomial.
    pub fn div_rem(&self, by: &Self) -> (Self, Self) {
        assert!(!by.is_zero(), "division by the zero polynomial");
        let inv = by.coeffs.last().expect("nonzero").inv().expect("nonzero");
        let mut rem = self.coeffs.clone();
        let d = by.degree();
        let mut quot = vec![Cyclotomic::zero(self.n); rem.len().saturating_sub(d)];
        while rem.len() > d {
            let top = rem.pop().expect("longer than the divisor");
            if top.is_zero() {
                continue;
            }
            let q = &top * &inv;
            let base = rem.len() - d;
            for (i, c) in by.coeffs[..d].iter().enumerate() {
                rem[base + i] = &rem[base + i] - &(&q * c);
            }
            quot[base] = q;
        }
        (Self::new(self.n, quot), Self::new(self.n, rem))
    }

    pub fn gcd(&self, rhs: &Self) -> Self {
        let (mut a, mut b) = (self.clone(), rhs.clone());
        while !b.is_zero() {
            let r = a.div_rem(&b).1;
            a = b;
            b = r;
        }
        a.monic()
    }

    /// The product of the distinct irreducible factors.
    pub fn squarefree(&self) -> Self {
        if self.degree() == 0 {
            return self.clone();
        }
        self.div_rem(&self.gcd(&self.derivative())).0.monic()
    }
}

/// The roots found and whether they are all the roots in the field.
#[derive(Debug, Clone)]
pub struct Roots {
    pub roots: Vec<Cyclotomic>,
    /// The squarefree part with the found roots divided out.
    pub cofactor: UniPoly,
    /// `true` when the cofactor is proved to have no root in `Q(ζ_n)`.
    pub complete: bool,
}

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1;
    while exp > 0 {
        if exp & 1 == 1 {
            out = mul_mod(out, base, p);
        }
        base = mul_mod(base, base, p);
        exp >>= 1;
    }
    out
}

/// Dense polynomials over `F_p`, low degree first.
mod fp_poly {
    use super::{mul_mod, pow_mod};

    pub fn trim(mut a: Vec<u64>) -> Vec<u64> {
        while a.last() == Some(&0) {
            a.pop();
        }
        a
    }

    pub fn rem(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        let mut r = a.to_vec();
        let d = b.len() - 1;
        let inv = pow_mod(b[d], p - 2, p);
        while r.len() > d {
            let top = r.pop().expect("longer than the divisor");
            if top == 0 {
                continue;
            }
            let q = mul_mod(top, inv, p);
            let base = r.len() - d;
            for (i, c) in b[..d].iter().enumerate() {
                r[base + i] = (r[base + i] + p - mul_mod(q, *c, p)) % p;
            }
        }
        trim(r)
    }

    pub fn mul_rem(a: &[u64], b: &[u64], m: &[u64], p: u64) -> Vec<u64> {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0u64; a.len() + b.len() - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                out[i + j] = (out[i + j] + mul_mod(*x, *y, p)) % p;
            }
        }
        rem(&out, m, p)
    }

    pub fn gcd(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        let (mut a, mut b) = (trim(a.to_vec()), trim(b.to_vec()));
        while !b.is_empty() {
            let r = rem(&a, &b, p);
            a = b;
            b = r;
        }
        a
    }

    pub fn pow_rem(base: &[u64], mut exp: u64, m: &[u64], p: u64) -> Vec<u64> {
        let mut out = rem(&[1], m, p);
        let mut base = rem(base, m, p);
        while exp > 0 {
            if exp & 1 == 1 {
                out = mul_rem(&out, &base, m, p);
            }
            base = mul_rem(&base, &base, m, p);
            exp >>= 1;
        }
        out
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
            2 => out.push(mul_mod(p - f[0], pow_mod(f[1], p - 2, p), p)),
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
                        let mut quotient = f.to_vec();
                        // Exact division f / g.
                        let d = g.len() - 1;
                        let inv = pow_mod(g[d], p - 2, p);
                        let mut q = vec![0u64; quotient.len() - d];
                        while quotient.len() > d {
                            let top = quotient.pop().expect("longer than the divisor");
                            let c = mul_mod(top, inv, p);
                            let base = quotient.len() - d;
                            for (i, x) in g[..d].iter().enumerate() {
                                quotient[base + i] =
                                    (quotient[base + i] + p - mul_mod(c, *x, p)) % p;
                            }
                            q[base] = c;
                        }
                        split(&g, p, a + 1, out);
                        split(&q, p, a + 1, out);
                        return;
                    }
                    a += 1;
                }
            }
        }
    }
}

fn mod_big(x: &BigInt, m: &BigInt) -> BigInt {
    x.mod_floor(m)
}

fn inv_big(x: &BigInt, m: &BigInt) -> Option<BigInt> {
    let e = x.extended_gcd(m);
    e.gcd.is_one().then(|| mod_big(&e.x, m))
}

/// A rational modulo `m`; `None` if the denominator is not a unit.
fn rational_mod(r: &Rational, m: &BigInt) -> Option<BigInt> {
    let den = BigInt::from(r.denom().clone());
    Some(mod_big(&(r.numer() * inv_big(&den, m)?), m))
}

/// The image of a field element under `ζ ↦ omega`, modulo `m`.
fn embed(c: &Cyclotomic, omega: &BigInt, m: &BigInt) -> Option<BigInt> {
    let mut total = BigInt::zero();
    for coeff in c.coeffs().iter().rev() {
        total = mod_big(&(total * omega + rational_mod(coeff, m)?), m);
    }
    Some(total)
}

fn eval_big(f: &[BigInt], x: &BigInt, m: &BigInt) -> BigInt {
    f.iter()
        .rev()
        .fold(BigInt::zero(), |acc, c| mod_big(&(acc * x + c), m))
}

/// All roots of `f` in `Q(ζ_n)`, each once.
pub fn roots_in_field(f: &UniPoly) -> Roots {
    if f.is_zero() {
        return Roots {
            roots: Vec::new(),
            cofactor: f.clone(),
            complete: false,
        };
    }
    let n = f.n;
    let mut cofactor = f.squarefree();
    let mut roots: Vec<Cyclotomic> = Vec::new();
    if cofactor.degree() == 0 {
        return Roots {
            roots,
            cofactor,
            complete: true,
        };
    }
    let phi = totient(n);
    let units: Vec<u64> = (1..=u64::from(n))
        .filter(|k| k.gcd(&u64::from(n)) == 1)
        .collect();
    let mut p = (1u64 << 30) / u64::from(n) * u64::from(n) + 1;
    let mut attempts = 0;
    let mut digits = 8u32;
    let mut complete = false;
    while attempts < 16 && !complete {
        p += u64::from(n);
        if !is_prime_u64(p) {
            continue;
        }
        attempts += 1;
        // A primitive n-th root of unity modulo p, and the cofactor under each embedding.
        let Some(omega) = (2..p)
            .map(|g| pow_mod(g, (p - 1) / u64::from(n), p))
            .find(|w| (1..n).all(|k| pow_mod(*w, u64::from(k), p) != 1) || n == 1)
        else {
            continue;
        };
        let p_big = BigInt::from(p);
        let small = |c: &Cyclotomic, w: u64| -> Option<u64> {
            let v = embed(c, &BigInt::from(w), &p_big)?;
            Some(u64::try_from(v).expect("reduced modulo p"))
        };
        let mut per_embedding: Vec<(u64, Vec<u64>)> = Vec::with_capacity(phi);
        let mut usable = true;
        for k in &units {
            let w = pow_mod(omega, *k, p);
            let Some(image) = cofactor
                .coeffs
                .iter()
                .map(|c| small(c, w))
                .collect::<Option<Vec<u64>>>()
            else {
                usable = false;
                break;
            };
            // The embedded polynomial must stay squarefree for Newton lifting.
            let derivative: Vec<u64> = image
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| mul_mod(*c, i as u64 % p, p))
                .collect();
            if fp_poly::gcd(&image, &derivative, p).len() > 1 {
                usable = false;
                break;
            }
            per_embedding.push((w, fp_poly::roots(&image, p)));
        }
        if !usable {
            continue;
        }
        if per_embedding.iter().any(|(_, r)| r.is_empty()) {
            // No root modulo p under one embedding: no root in the field.
            complete = true;
            break;
        }
        // Lift ω and every root to p^digits.
        let modulus = p_big.pow(digits);
        let lift = |poly: &[BigInt], start: u64| -> Option<BigInt> {
            let derivative: Vec<BigInt> = poly
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c * BigInt::from(i))
                .collect();
            let mut x = BigInt::from(start);
            let mut precision = 1;
            while precision < digits {
                precision = (precision * 2).min(digits);
                let m = p_big.pow(precision);
                let slope = inv_big(&eval_big(&derivative, &x, &m), &m)?;
                x = mod_big(&(&x - eval_big(poly, &x, &m) * slope), &m);
            }
            Some(x)
        };
        let mut unity = vec![BigInt::zero(); n as usize + 1];
        unity[0] = BigInt::from(-1);
        unity[n as usize] = BigInt::one();
        let mut lifted: Vec<(BigInt, Vec<BigInt>)> = Vec::with_capacity(phi);
        let mut ok = true;
        for (w, small_roots) in &per_embedding {
            let Some(w_big) = (if n == 1 {
                Some(BigInt::one())
            } else {
                lift(&unity, *w)
            }) else {
                ok = false;
                break;
            };
            let Some(image) = cofactor
                .coeffs
                .iter()
                .map(|c| embed(c, &w_big, &modulus))
                .collect::<Option<Vec<BigInt>>>()
            else {
                ok = false;
                break;
            };
            let Some(big_roots) = small_roots
                .iter()
                .map(|r| lift(&image, *r))
                .collect::<Option<Vec<BigInt>>>()
            else {
                ok = false;
                break;
            };
            lifted.push((w_big, big_roots));
        }
        if !ok {
            continue;
        }
        // Inverse of the Vandermonde matrix (ω_j^i) modulo p^digits.
        let mut matrix: Vec<Vec<BigInt>> = lifted
            .iter()
            .map(|(w, _)| {
                let mut row = Vec::with_capacity(2 * phi);
                let mut power = BigInt::one();
                for _ in 0..phi {
                    row.push(power.clone());
                    power = mod_big(&(&power * w), &modulus);
                }
                row
            })
            .collect();
        for (j, row) in matrix.iter_mut().enumerate() {
            row.extend((0..phi).map(|i| BigInt::from(u8::from(i == j))));
        }
        let mut invertible = true;
        for col in 0..phi {
            let Some((pivot, inv)) =
                (col..phi).find_map(|r| inv_big(&matrix[r][col], &modulus).map(|inv| (r, inv)))
            else {
                invertible = false;
                break;
            };
            matrix.swap(col, pivot);
            for x in matrix[col].iter_mut() {
                *x = mod_big(&(&*x * &inv), &modulus);
            }
            let pivot_row = matrix[col].clone();
            for (r, row) in matrix.iter_mut().enumerate() {
                if r != col && !row[col].is_zero() {
                    let factor = row[col].clone();
                    for (x, y) in row.iter_mut().zip(&pivot_row) {
                        *x = mod_big(&(&*x - &factor * y), &modulus);
                    }
                }
            }
        }
        if !invertible {
            continue;
        }
        let modulus_u: BigUint = modulus.to_biguint().expect("positive");
        // One lifted root per embedding determines a candidate.
        let mut choice = vec![0usize; phi];
        let mut found: Vec<Cyclotomic> = Vec::new();
        'combos: loop {
            let mut coeffs = Vec::with_capacity(phi);
            let mut rational = true;
            for row in matrix.iter().take(phi) {
                let mut c = BigInt::zero();
                for (j, (_, rs)) in lifted.iter().enumerate() {
                    c = mod_big(&(c + &row[phi + j] * &rs[choice[j]]), &modulus);
                }
                debug_assert!(!c.is_negative());
                match rational_reconstruct(&c.to_biguint().expect("reduced"), &modulus_u) {
                    Some(r) => coeffs.push(r),
                    None => {
                        rational = false;
                        break;
                    }
                }
            }
            if rational {
                let mut candidate = Cyclotomic::zero(n);
                for (i, c) in coeffs.iter().enumerate() {
                    candidate = &candidate + &Cyclotomic::root(n, i as i64).scale(c);
                }
                if cofactor.eval(&candidate).is_zero() && !found.contains(&candidate) {
                    found.push(candidate);
                }
            }
            for j in 0..phi {
                choice[j] += 1;
                if choice[j] < lifted[j].1.len() {
                    continue 'combos;
                }
                choice[j] = 0;
            }
            break;
        }
        for root in found {
            let linear = UniPoly::new(n, vec![-&root, Cyclotomic::one(n)]);
            cofactor = cofactor.div_rem(&linear).0;
            roots.push(root);
        }
        if cofactor.degree() == 0 {
            complete = true;
        } else {
            // Roots modulo p remain that did not lift to field elements at this
            // precision: look again with more digits at another prime.
            digits = (digits * 2).min(256);
        }
    }
    roots.sort();
    Roots {
        roots,
        cofactor,
        complete,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly(n: u32, roots: &[Cyclotomic]) -> UniPoly {
        roots
            .iter()
            .fold(UniPoly::new(n, vec![Cyclotomic::one(n)]), |acc, r| {
                let mut out = vec![Cyclotomic::zero(n); acc.coeffs.len() + 1];
                for (i, c) in acc.coeffs.iter().enumerate() {
                    out[i + 1] = &out[i + 1] + c;
                    out[i] = &out[i] - &(c * r);
                }
                UniPoly::new(n, out)
            })
    }

    fn q(n: u32, a: i64, b: i64) -> Cyclotomic {
        Cyclotomic::from_rational(n, Rational::new_i64(a, b).unwrap())
    }

    #[test]
    fn rational_roots_with_multiplicity_and_an_irreducible_factor() {
        // (x − 1/2)² (x + 3) (x² − 2) over Q: √2 is not rational.
        let f = poly(1, &[q(1, 1, 2), q(1, 1, 2), q(1, -3, 1)]);
        let quad = UniPoly::new(1, vec![q(1, -2, 1), q(1, 0, 1), q(1, 1, 1)]);
        let mut product = vec![Cyclotomic::zero(1); f.coeffs.len() + 2];
        for (i, a) in f.coeffs.iter().enumerate() {
            for (j, b) in quad.coeffs.iter().enumerate() {
                product[i + j] = &product[i + j] + &(a * b);
            }
        }
        let found = roots_in_field(&UniPoly::new(1, product));
        assert_eq!(found.roots, [q(1, -3, 1), q(1, 1, 2)]);
        assert!(found.complete);
        assert_eq!(found.cofactor, quad);
    }

    #[test]
    fn roots_that_need_the_cyclotomic_field() {
        // x² + x + 1 has no rational root but splits over Q(ζ₃).
        let coeffs = |n| vec![q(n, 1, 1), q(n, 1, 1), q(n, 1, 1)];
        let over_q = roots_in_field(&UniPoly::new(1, coeffs(1)));
        assert!(over_q.roots.is_empty() && over_q.complete);
        let over_z3 = roots_in_field(&UniPoly::new(3, coeffs(3)));
        assert_eq!(over_z3.roots.len(), 2);
        assert!(over_z3.roots.contains(&Cyclotomic::root(3, 1)));
        assert!(over_z3.complete);
        // x² − 2 over Q(ζ₈) and x² + 3 over Q(ζ₁₂); x² − 5 has no root in either.
        let z = Cyclotomic::root(8, 1);
        let sqrt2 = &z + &z.conj();
        let found = roots_in_field(&UniPoly::new(8, vec![q(8, -2, 1), q(8, 0, 1), q(8, 1, 1)]));
        assert!(found.roots.contains(&sqrt2) && found.roots.contains(&-&sqrt2) && found.complete);
        let found = roots_in_field(&UniPoly::new(
            12,
            vec![q(12, 3, 1), q(12, 0, 1), q(12, 1, 1)],
        ));
        assert_eq!(found.roots.len(), 2);
        let found = roots_in_field(&UniPoly::new(
            12,
            vec![q(12, -5, 1), q(12, 0, 1), q(12, 1, 1)],
        ));
        assert!(found.roots.is_empty() && found.complete);
    }

    #[test]
    fn mixed_roots_with_field_coefficients() {
        let n = 12;
        let wanted = [
            Cyclotomic::root(n, 1),
            &Cyclotomic::root(n, 5) + &q(n, 7, 3),
            q(n, -2, 5),
            &Cyclotomic::root(n, 2).scale(&Rational::new_i64(3, 4).unwrap())
                - &Cyclotomic::root(n, 3),
        ];
        let found = roots_in_field(&poly(n, &wanted));
        assert!(found.complete);
        assert_eq!(found.roots.len(), 4);
        for r in &wanted {
            assert!(found.roots.contains(r), "{r}");
        }
        assert_eq!(found.cofactor.degree(), 0);
    }

    #[test]
    fn univariate_arithmetic() {
        let f = poly(1, &[q(1, 1, 1), q(1, 2, 1), q(1, 2, 1)]);
        let g = poly(1, &[q(1, 2, 1), q(1, 3, 1)]);
        assert_eq!(f.gcd(&g), poly(1, &[q(1, 2, 1)]));
        assert_eq!(f.squarefree(), poly(1, &[q(1, 1, 1), q(1, 2, 1)]));
        let (quot, rem) = f.div_rem(&g);
        assert_eq!(quot.degree(), 1);
        assert!(rem.degree() < 2);
        assert_eq!(f.derivative().degree(), 2);
        assert!(f.eval(&q(1, 2, 1)).is_zero());
    }
}
