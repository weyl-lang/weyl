//! Gröbner bases over `Q(ζ_n)` by modular images.
//!
//! For a prime `p ≡ 1 (mod n)` the field `F_p` contains the `φ(n)` primitive `n`-th roots
//! of unity, and each gives a map `Q(ζ_n) → F_p` (where no denominator vanishes). The
//! reduced Gröbner basis is computed in every one of these images. If all `φ(n)` images
//! have the same leading monomials, each coefficient of the basis is known at `φ(n)`
//! points and is interpolated to its `F_p`-coefficients in the power basis
//! `1, ζ, …, ζ^{φ(n)−1}`; these are combined across primes by the Chinese remainder
//! theorem and lifted to rationals. A prime whose images disagree is not used, and no
//! single embedding is ever lifted on its own.
//!
//! The lifted basis is a candidate only. It is accepted after an exact check in
//! `Q(ζ_n)`:
//!
//! 1. every generator reduces to zero modulo the candidate (`I ⊆ ⟨G⟩`);
//! 2. every S-polynomial of the candidate reduces to zero (`G` is a Gröbner basis);
//! 3. the candidate has the leading monomials of the Gröbner basis of the image of `I`
//!    at a prime, in every embedding.
//!
//! By Arnold's criterion (E. A. Arnold, *Modular algorithms for computing Gröbner
//! bases*, J. Symbolic Comput. 35 (2003), Thm 7.5.1) these three give `⟨G⟩ = I`: the
//! quotient by `⟨G⟩` is no larger than the quotient by `I` by (1), the image of `I` at
//! a prime has a quotient no larger than that of `I`, and (2) with (3) make the first
//! and the last the same size degree by degree.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

use super::groebner::{GroebnerLimits, verify_groebner};
use super::poly::{Monomial, Poly};
use crate::cyclotomic::{Cyclotomic, totient};
use crate::fp::{is_prime_u64, mod_inv_u64};
use crate::rational::{Rational, rational_reconstruct};

/// What the modular computation used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModularReport {
    /// The primes whose images went into the reconstruction.
    pub primes: Vec<u64>,
    /// Primes set aside: a vanishing denominator, or images with different leading
    /// monomials.
    pub discarded: Vec<u64>,
    /// The number of embeddings `Q(ζ_n) → F_p` computed per prime, `φ(n)`.
    pub embeddings: usize,
}

fn mul(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

fn pow(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1;
    while exp > 0 {
        if exp & 1 == 1 {
            out = mul(out, base, p);
        }
        base = mul(base, base, p);
        exp >>= 1;
    }
    out
}

/// A polynomial over `F_p`; zero terms are not stored.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FpPoly(BTreeMap<Monomial, u64>);

impl FpPoly {
    fn leading(&self) -> Option<(&Monomial, u64)> {
        self.0.last_key_value().map(|(m, c)| (m, *c))
    }

    /// `self -= c · m · rhs`.
    fn sub_multiple(&mut self, c: u64, m: &Monomial, rhs: &Self, p: u64) {
        for (m2, c2) in &rhs.0 {
            let key = m.mul(m2);
            let delta = p - mul(c, *c2, p);
            let value = (self.0.get(&key).copied().unwrap_or(0) + delta) % p;
            if value == 0 {
                self.0.remove(&key);
            } else {
                self.0.insert(key, value);
            }
        }
    }

    fn monic(mut self, p: u64) -> Self {
        if let Some((_, lead)) = self.leading() {
            let inv = mod_inv_u64(lead, p).expect("a nonzero leading coefficient");
            for c in self.0.values_mut() {
                *c = mul(*c, inv, p);
            }
        }
        self
    }

    /// The remainder on division by `basis` (whose elements are monic), fully reduced.
    fn normal_form(&self, basis: &[Self], p: u64) -> Self {
        let mut rest = self.clone();
        let mut out = BTreeMap::new();
        while let Some((m, c)) = rest.leading().map(|(m, c)| (m.clone(), c)) {
            let divisor = basis.iter().find_map(|g| {
                let (gm, _) = g.leading()?;
                gm.quotient_of(&m).map(|q| (g, q))
            });
            match divisor {
                Some((g, q)) => rest.sub_multiple(c, &q, g, p),
                None => {
                    rest.0.remove(&m);
                    out.insert(m, c);
                }
            }
        }
        Self(out)
    }
}

fn s_polynomial(f: &FpPoly, g: &FpPoly, p: u64) -> FpPoly {
    let (fm, _) = f.leading().expect("nonzero");
    let (gm, _) = g.leading().expect("nonzero");
    let lcm = fm.lcm(gm);
    let mut out = FpPoly(BTreeMap::new());
    out.sub_multiple(p - 1, &fm.quotient_of(&lcm).expect("divides"), f, p);
    out.sub_multiple(1, &gm.quotient_of(&lcm).expect("divides"), g, p);
    out
}

/// The reduced Gröbner basis over `F_p`, sorted by leading monomial. The same
/// algorithm, order and criteria as the exact one.
fn groebner_fp(generators: &[FpPoly], p: u64, limits: GroebnerLimits) -> Option<Vec<FpPoly>> {
    let mut basis: Vec<FpPoly> = Vec::new();
    let mut pairs: BTreeSet<(u32, usize, usize)> = BTreeSet::new();
    let push = |basis: &mut Vec<FpPoly>, pairs: &mut BTreeSet<(u32, usize, usize)>, f: FpPoly| {
        let j = basis.len();
        let lm = f.leading().expect("nonzero").0.clone();
        for (i, g) in basis.iter().enumerate() {
            let gm = g.leading().expect("nonzero").0;
            let coprime = gm.0.iter().zip(&lm.0).all(|(&a, &b)| a == 0 || b == 0);
            if !coprime {
                pairs.insert((gm.lcm(&lm).degree(), i, j));
            }
        }
        basis.push(f);
    };
    let mut inputs: Vec<&FpPoly> = generators.iter().filter(|g| !g.0.is_empty()).collect();
    inputs.sort_by(|a, b| a.leading().map(|l| l.0).cmp(&b.leading().map(|l| l.0)));
    for g in inputs {
        let r = g.normal_form(&basis, p);
        if !r.0.is_empty() {
            push(&mut basis, &mut pairs, r.monic(p));
        }
    }
    let mut reductions = 0;
    while let Some((_, i, j)) = pairs.pop_first() {
        let lcm = basis[i]
            .leading()
            .expect("nonzero")
            .0
            .lcm(basis[j].leading().expect("nonzero").0);
        let pending = |a: usize, b: usize| {
            let (a, b) = (a.min(b), a.max(b));
            pairs.iter().any(|(_, x, y)| (*x, *y) == (a, b))
        };
        let redundant = (0..basis.len()).any(|k| {
            k != i
                && k != j
                && basis[k].leading().expect("nonzero").0.divides(&lcm)
                && !pending(i, k)
                && !pending(j, k)
        });
        if redundant {
            continue;
        }
        reductions += 1;
        if reductions > limits.max_reductions {
            return None;
        }
        let r = s_polynomial(&basis[i], &basis[j], p).normal_form(&basis, p);
        if !r.0.is_empty() {
            push(&mut basis, &mut pairs, r.monic(p));
        }
    }
    // Minimal and inter-reduced.
    let leads: Vec<Monomial> = basis
        .iter()
        .map(|g| g.leading().expect("nonzero").0.clone())
        .collect();
    let minimal: Vec<FpPoly> = basis
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            !leads
                .iter()
                .enumerate()
                .any(|(j, m)| j != *i && m.divides(&leads[*i]) && (*m != leads[*i] || j < *i))
        })
        .map(|(_, g)| g.clone())
        .collect();
    let mut out: Vec<FpPoly> = (0..minimal.len())
        .map(|i| {
            let others: Vec<FpPoly> = minimal
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, g)| g.clone())
                .collect();
            minimal[i].normal_form(&others, p).monic(p)
        })
        .collect();
    out.sort_by(|a, b| a.leading().map(|l| l.0).cmp(&b.leading().map(|l| l.0)));
    Some(out)
}

/// The primitive `n`-th roots of unity in `F_p`, for `p ≡ 1 (mod n)`.
fn primitive_roots(n: u32, p: u64) -> Vec<u64> {
    let n64 = u64::from(n);
    let mut factors = Vec::new();
    let mut m = n64;
    let mut q = 2;
    while q * q <= m {
        if m % q == 0 {
            factors.push(q);
            while m % q == 0 {
                m /= q;
            }
        }
        q += 1;
    }
    if m > 1 {
        factors.push(m);
    }
    let omega = (2..p)
        .map(|g| pow(g, (p - 1) / n64, p))
        .find(|w| factors.iter().all(|q| pow(*w, n64 / q, p) != 1))
        .unwrap_or(1);
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    (1..=n64)
        .filter(|k| gcd(*k, n64) == 1)
        .map(|k| pow(omega, k, p))
        .collect()
}

/// The image of a coefficient under `ζ ↦ ω`; `None` if a denominator vanishes mod `p`.
fn embed(c: &Cyclotomic, omega: u64, p: u64) -> Option<u64> {
    let modulus = BigInt::from(p);
    let mut acc = 0u64;
    for q in c.coeffs().iter().rev() {
        let num = ((q.numer() % &modulus) + &modulus) % &modulus;
        let num = u64::try_from(num).expect("reduced");
        let den = u64::try_from(q.denom() % BigUint::from(p)).expect("reduced");
        acc = (mul(acc, omega, p) + mul(num, mod_inv_u64(den, p)?, p)) % p;
    }
    Some(acc)
}

fn embed_poly(f: &Poly, omega: u64, p: u64) -> Option<FpPoly> {
    let mut out = BTreeMap::new();
    for (m, c) in f.terms() {
        let value = embed(c, omega, p)?;
        if value != 0 {
            out.insert(m.clone(), value);
        }
    }
    Some(FpPoly(out))
}

/// The inverse of the Vandermonde matrix of `nodes` over `F_p`: row `i` of the result
/// gives the coefficient of `z^i` of the interpolating polynomial from its values.
fn inverse_vandermonde(nodes: &[u64], p: u64) -> Vec<Vec<u64>> {
    let d = nodes.len();
    let mut a: Vec<Vec<u64>> = nodes
        .iter()
        .enumerate()
        .map(|(row, x)| {
            let mut line: Vec<u64> = (0..d)
                .scan(1u64, |power, _| {
                    Some(std::mem::replace(power, mul(*power, *x, p)))
                })
                .collect();
            line.extend((0..d).map(|col| u64::from(col == row)));
            line
        })
        .collect();
    for col in 0..d {
        let pivot = (col..d)
            .find(|r| a[*r][col] != 0)
            .expect("distinct nodes: the matrix is invertible");
        a.swap(col, pivot);
        let inv = mod_inv_u64(a[col][col], p).expect("nonzero pivot");
        for x in a[col].iter_mut() {
            *x = mul(*x, inv, p);
        }
        for r in 0..d {
            if r != col && a[r][col] != 0 {
                let factor = a[r][col];
                let pivot_row = a[col].clone();
                for (x, y) in a[r].iter_mut().zip(&pivot_row) {
                    *x = (*x + p - mul(factor, *y, p)) % p;
                }
            }
        }
    }
    a.into_iter().map(|row| row[d..].to_vec()).collect()
}

/// The shape of a basis: the monomials of every element, leading one last.
type Shape = Vec<Vec<Monomial>>;

/// For every element and every monomial of its support, the `F_p`-coordinates of the
/// coefficient in the power basis.
type Coordinates = Vec<Vec<Vec<u64>>>;

/// The basis at one prime: its shape and coordinates. `Ok(None)` if the prime cannot be
/// used; `Err` if the reduction limit was reached.
fn basis_at_prime(
    generators: &[Poly],
    n: u32,
    p: u64,
    limits: GroebnerLimits,
) -> Result<Option<(Shape, Coordinates)>, ()> {
    let roots = primitive_roots(n, p);
    let mut images: Vec<Vec<FpPoly>> = Vec::with_capacity(roots.len());
    for &omega in &roots {
        let Some(embedded) = generators
            .iter()
            .map(|g| embed_poly(g, omega, p))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        images.push(groebner_fp(&embedded, p, limits).ok_or(())?);
    }
    // All embeddings must agree on which monomials lead; the support of the lifted
    // element is the union of the supports.
    let leads = |basis: &[FpPoly]| -> Vec<Monomial> {
        basis
            .iter()
            .map(|g| g.leading().expect("nonzero").0.clone())
            .collect()
    };
    let first = leads(&images[0]);
    if images.iter().any(|basis| leads(basis) != first) {
        return Ok(None);
    }
    let shape: Shape = (0..first.len())
        .map(|i| {
            let support: BTreeSet<&Monomial> =
                images.iter().flat_map(|basis| basis[i].0.keys()).collect();
            support.into_iter().cloned().collect()
        })
        .collect();
    let inverse = inverse_vandermonde(&roots, p);
    let coordinates = shape
        .iter()
        .enumerate()
        .map(|(i, monomials)| {
            monomials
                .iter()
                .map(|m| {
                    let values: Vec<u64> = images
                        .iter()
                        .map(|basis| basis[i].0.get(m).copied().unwrap_or(0))
                        .collect();
                    inverse
                        .iter()
                        .map(|row| {
                            row.iter()
                                .zip(&values)
                                .fold(0u64, |acc, (a, v)| (acc + mul(*a, *v, p)) % p)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Ok(Some((shape, coordinates)))
}

/// The reduced Gröbner basis of the ideal generated by `generators`, computed through
/// modular images and verified exactly. `None` if no verified basis was found within the
/// limits; the caller then computes exactly.
pub fn groebner_modular(
    generators: &[Poly],
    limits: GroebnerLimits,
) -> Option<(Vec<Poly>, ModularReport)> {
    let generators: Vec<&Poly> = generators.iter().filter(|g| !g.is_zero()).collect();
    let first = generators.first()?;
    let (n, vars) = (first.order(), first.vars());
    let generators: Vec<Poly> = generators.into_iter().cloned().collect();
    let degree = totient(n);
    let mut report = ModularReport {
        primes: Vec::new(),
        discarded: Vec::new(),
        embeddings: degree,
    };
    // Residues of every coordinate modulo the product of the primes used so far.
    let mut shape: Option<Shape> = None;
    let mut residues: Vec<Vec<Vec<BigUint>>> = Vec::new();
    let mut modulus = BigUint::one();
    let mut previous: Option<Vec<Poly>> = None;
    let mut p = ((1u64 << 31) / u64::from(n)) * u64::from(n) + 1;
    const MAX_PRIMES: usize = 48;
    let is_bad_prime = |prime: u64| -> bool {
        let p_big = BigUint::from(prime);
        generators.iter().any(|g| {
            g.terms().any(|(_, c)| {
                let any_denom = c.coeffs().iter().any(|q| (q.denom() % &p_big).is_zero());
                let all_num_zero = !c.is_zero()
                    && c.coeffs()
                        .iter()
                        .all(|q| (q.numer().magnitude() % &p_big).is_zero());
                any_denom || all_num_zero
            })
        })
    };
    while report.primes.len() + report.discarded.len() < MAX_PRIMES {
        p += u64::from(n);
        if !is_prime_u64(p) {
            continue;
        }
        if is_bad_prime(p) {
            report.discarded.push(p);
            continue;
        }
        let Some((new_shape, coordinates)) = basis_at_prime(&generators, n, p, limits).ok()? else {
            report.discarded.push(p);
            continue;
        };
        match &shape {
            None => {
                residues = coordinates
                    .iter()
                    .map(|element| {
                        element
                            .iter()
                            .map(|c| c.iter().map(|x| BigUint::from(*x)).collect())
                            .collect()
                    })
                    .collect();
                modulus = BigUint::from(p);
                shape = Some(new_shape);
            }
            Some(known) => {
                // The supports may differ where a coefficient vanishes modulo a prime;
                // the leading monomials may not.
                let leads = |s: &Shape| -> Vec<Monomial> {
                    s.iter()
                        .map(|m| m.last().expect("nonzero").clone())
                        .collect()
                };
                if leads(known) != leads(&new_shape) {
                    // One of the two is unlucky. Without knowing which, keep the images
                    // collected so far unless they are a single prime's.
                    if report.primes.len() == 1 {
                        report.discarded.push(report.primes.remove(0));
                        shape = None;
                        previous = None;
                        // Use this prime as the new start.
                        p -= u64::from(n);
                    } else {
                        report.discarded.push(p);
                    }
                    continue;
                }
                // Merge supports, then extend every residue by the new prime.
                let merged: Shape = known
                    .iter()
                    .zip(&new_shape)
                    .map(|(a, b)| {
                        a.iter()
                            .chain(b)
                            .cloned()
                            .collect::<BTreeSet<_>>()
                            .into_iter()
                            .collect()
                    })
                    .collect();
                let inverse = mod_inv_u64(
                    u64::try_from(&modulus % BigUint::from(p)).expect("reduced"),
                    p,
                )
                .expect("distinct primes");
                let mut next: Vec<Vec<Vec<BigUint>>> = Vec::with_capacity(merged.len());
                for (i, monomials) in merged.iter().enumerate() {
                    let mut element = Vec::with_capacity(monomials.len());
                    for m in monomials {
                        let old: Vec<BigUint> = known[i].iter().position(|x| x == m).map_or_else(
                            || vec![BigUint::zero(); degree],
                            |at| residues[i][at].clone(),
                        );
                        let new: Vec<u64> = new_shape[i]
                            .iter()
                            .position(|x| x == m)
                            .map_or_else(|| vec![0; degree], |at| coordinates[i][at].clone());
                        element.push(
                            old.iter()
                                .zip(&new)
                                .map(|(a, r)| {
                                    let a_mod =
                                        u64::try_from(a % BigUint::from(p)).expect("reduced");
                                    let t = mul((r + p - a_mod) % p, inverse, p);
                                    a + &modulus * BigUint::from(t)
                                })
                                .collect(),
                        );
                    }
                    next.push(element);
                }
                residues = next;
                modulus *= BigUint::from(p);
                shape = Some(merged);
            }
        }
        report.primes.push(p);
        // Lift every coordinate to a rational.
        let known = shape.as_ref().expect("set above");
        let lifted: Option<Vec<Poly>> = known
            .iter()
            .zip(&residues)
            .map(|(monomials, element)| {
                let mut poly = Poly::zero(n, vars);
                for (m, coordinates) in monomials.iter().zip(element) {
                    let mut c = Cyclotomic::zero(n);
                    for (k, residue) in coordinates.iter().enumerate() {
                        let q: Rational = rational_reconstruct(residue, &modulus)?;
                        c = &c + &Cyclotomic::root(n, k as i64).scale(&q);
                    }
                    poly.add_term(m.clone(), &c);
                }
                Some(poly)
            })
            .collect();
        let Some(candidate) = lifted else { continue };
        // Verify when one more prime did not change the lift.
        if previous.as_ref() == Some(&candidate) {
            let leads_kept = candidate
                .iter()
                .zip(known)
                .all(|(g, monomials)| g.leading().map(|l| l.0) == monomials.last());
            if leads_kept && verify_groebner(&candidate, &generators).is_ok() {
                // `verify_groebner` establishes ⟨generators⟩ ⊆ ⟨candidate⟩. Certify the
                // reverse inclusion ⟨candidate⟩ ⊆ ⟨generators⟩ so an unlucky-prime strict
                // overideal (such as `[1]` or `{x², z}`) can never be accepted.
                let exact_match = crate::solve::groebner::groebner_basis(&generators, limits)
                    .is_some_and(|exact| candidate.iter().all(|c| c.normal_form(&exact).is_zero()));
                if exact_match {
                    return Some((candidate, report));
                }
                return None;
            }
        }
        previous = Some(candidate);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::groebner::groebner_basis;

    fn poly(n: u32, vars: usize, terms: &[(Cyclotomic, &[u16])]) -> Poly {
        let mut out = Poly::zero(n, vars);
        for (c, exps) in terms {
            let mut m = vec![0u16; vars];
            m[..exps.len()].copy_from_slice(exps);
            out.add_term(Monomial(m), c);
        }
        out
    }

    fn int(n: u32, k: i64) -> Cyclotomic {
        Cyclotomic::from_i64(n, k)
    }

    #[test]
    fn roots_of_unity_and_interpolation() {
        for n in [1u32, 2, 3, 4, 5, 8, 12] {
            let mut p = ((1u64 << 31) / u64::from(n)) * u64::from(n) + 1;
            while !is_prime_u64(p) {
                p += u64::from(n);
            }
            let roots = primitive_roots(n, p);
            assert_eq!(roots.len(), totient(n));
            for w in &roots {
                assert_eq!(pow(*w, u64::from(n), p), 1);
                assert!(
                    (1..n).all(|k| pow(*w, u64::from(k), p) != 1),
                    "order exactly {n}"
                );
            }
            // Interpolating the images of an element recovers its coordinates.
            let c = (0..totient(n)).fold(Cyclotomic::zero(n), |acc, k| {
                &acc + &Cyclotomic::root(n, k as i64)
                    .scale(&Rational::new_i64(3 * k as i64 - 4, 7).unwrap())
            });
            let values: Vec<u64> = roots.iter().map(|w| embed(&c, *w, p).unwrap()).collect();
            let inverse = inverse_vandermonde(&roots, p);
            for (k, row) in inverse.iter().enumerate() {
                let coordinate = row
                    .iter()
                    .zip(&values)
                    .fold(0u64, |acc, (a, v)| (acc + mul(*a, *v, p)) % p);
                let expected =
                    embed(&Cyclotomic::from_rational(n, c.coeffs()[k].clone()), 1, p).unwrap();
                assert_eq!(coordinate, expected, "n = {n}, coordinate {k}");
            }
        }
    }

    #[test]
    fn the_modular_basis_is_the_exact_basis() {
        // Rational coefficients with growth; coefficients in Q(i) and Q(ζ₃), where a
        // single embedding per prime would lift to something else.
        let i = Cyclotomic::root(4, 1);
        let w = Cyclotomic::root(3, 1);
        let third = |n| Cyclotomic::from_rational(n, Rational::new_i64(1, 3).unwrap());
        let systems: Vec<Vec<Poly>> = vec![
            // cyclic-3
            vec![
                poly(
                    1,
                    3,
                    &[
                        (int(1, 1), &[1]),
                        (int(1, 1), &[0, 1]),
                        (int(1, 1), &[0, 0, 1]),
                    ],
                ),
                poly(
                    1,
                    3,
                    &[
                        (int(1, 1), &[1, 1]),
                        (int(1, 1), &[0, 1, 1]),
                        (int(1, 1), &[1, 0, 1]),
                    ],
                ),
                poly(1, 3, &[(int(1, 1), &[1, 1, 1]), (int(1, -1), &[])]),
            ],
            // denominators and large numbers
            vec![
                poly(
                    1,
                    2,
                    &[
                        (int(1, 7), &[2]),
                        (third(1), &[1, 1]),
                        (int(1, -1_000_003), &[]),
                    ],
                ),
                poly(
                    1,
                    2,
                    &[(int(1, 5), &[0, 3]), (int(1, 11), &[1]), (third(1), &[])],
                ),
            ],
            // Q(i): x² + i y, x y − (1 + i)
            vec![
                poly(4, 2, &[(int(4, 1), &[2]), (i.clone(), &[0, 1])]),
                poly(4, 2, &[(int(4, 1), &[1, 1]), (&int(4, -1) - &i, &[])]),
            ],
            // Q(ζ₃): the idempotents of a twisted group algebra
            vec![
                poly(
                    3,
                    2,
                    &[(int(3, 1), &[2]), (w.clone(), &[0, 1]), (third(3), &[])],
                ),
                poly(
                    3,
                    2,
                    &[(int(3, 1), &[0, 2]), (&w * &w, &[1]), (int(3, -2), &[])],
                ),
            ],
            // a curve
            vec![poly(
                1,
                3,
                &[(int(1, 1), &[1, 1, 0]), (int(1, -1), &[0, 0, 1])],
            )],
            // the unit ideal
            vec![
                poly(4, 1, &[(int(4, 1), &[1])]),
                poly(4, 1, &[(int(4, 1), &[1]), (i.clone(), &[])]),
            ],
        ];
        for (k, system) in systems.iter().enumerate() {
            let exact = groebner_basis(system, GroebnerLimits::default()).unwrap();
            let (modular, report) = groebner_modular(system, GroebnerLimits::default())
                .unwrap_or_else(|| panic!("system {k}"));
            assert_eq!(modular, exact, "system {k}");
            assert_eq!(report.embeddings, totient(system[0].order()));
            assert!(
                report.primes.len() >= 2,
                "a lift is verified only after a second prime confirms it"
            );
        }
    }

    #[test]
    fn an_unlucky_prime_is_set_aside() {
        // 2147483659 is the first prime the search uses for n = 1. With it as a
        // coefficient, the leading monomials of the image differ there.
        let unlucky = 2_147_483_659i64;
        assert!(is_prime_u64(unlucky as u64));
        let system = vec![
            poly(1, 2, &[(int(1, unlucky), &[2]), (int(1, 1), &[0, 1])]),
            poly(1, 2, &[(int(1, 1), &[1, 1]), (int(1, -1), &[])]),
        ];
        let exact = groebner_basis(&system, GroebnerLimits::default()).unwrap();
        let (modular, report) = groebner_modular(&system, GroebnerLimits::default()).unwrap();
        assert_eq!(modular, exact);
        assert_eq!(report.discarded, [unlucky as u64]);
    }
}
