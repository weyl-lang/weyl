//! SU(2) recoupling, exactly: Clebsch–Gordan coefficients, 6j symbols, the
//! Wigner–Eckart theorem and the couplings SU(2) symmetry allows between spins.
//!
//! Spins are given doubled (`2j`, `2m`) so half-integers are integers. Every coefficient
//! is a signed square root of a rational, `±√q`, held exactly as [`SqrtRational`].
//!
//! Conventions (Edmonds, Sakurai): `⟨j′ m′| T^k_q |j m⟩ = ⟨j m; k q | j′ m′⟩ ⟨j′‖T^k‖j⟩ /
//! √(2j′+1)`, so that `⟨j‖S‖j⟩ = √(j(j+1)(2j+1))`.

use std::fmt;

use weyl_num::Rational;

use crate::ring::{RepRing, Su2Ring};

/// An exact real number `±√q` with `q ≥ 0` rational.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqrtRational {
    negative: bool,
    square: Rational,
}

impl SqrtRational {
    pub fn zero() -> Self {
        Self {
            negative: false,
            square: Rational::zero(),
        }
    }

    /// `q · √r` for rational `q` and `r ≥ 0`.
    pub fn new(q: &Rational, r: &Rational) -> Self {
        let square = &(q * q) * r;
        Self {
            negative: *q < Rational::zero() && !square.is_zero(),
            square,
        }
    }

    pub fn rational(q: &Rational) -> Self {
        Self::new(q, &Rational::one())
    }

    /// `√r` for `r ≥ 0`.
    pub fn sqrt(r: &Rational) -> Self {
        Self::new(&Rational::one(), r)
    }

    pub fn is_zero(&self) -> bool {
        self.square.is_zero()
    }

    /// The square `q` of `±√q`.
    pub fn square(&self) -> &Rational {
        &self.square
    }

    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// The value as a rational, when it is one.
    pub fn as_rational(&self) -> Option<Rational> {
        let (n, d) = (self.square.numer(), self.square.denom());
        let (rn, rd) = (n.sqrt(), d.sqrt());
        if &(&rn * &rn) != n || &(&rd * &rd) != d {
            return None;
        }
        let r = Rational::from_big_parts(rn, rd).ok()?;
        Some(if self.negative { -r } else { r })
    }

    pub fn mul(&self, other: &Self) -> Self {
        let square = &self.square * &other.square;
        Self {
            negative: (self.negative != other.negative) && !square.is_zero(),
            square,
        }
    }

    pub fn neg(&self) -> Self {
        Self {
            negative: !self.negative && !self.is_zero(),
            square: self.square.clone(),
        }
    }

    pub fn to_f64(&self) -> f64 {
        if self.square.is_zero() {
            return 0.0;
        }
        // Extract an even power of 2 (`2^(2*half_exp)`) so converting `square` to `f64`
        // cannot overflow or underflow when the square root itself is representable.
        let num_bits = self.square.numer().bits() as i64;
        let den_bits = self.square.denom().bits() as i64;
        let half_exp = (num_bits - den_bits) / 2;
        let pow2_rat = |mut exp: u64| -> Rational {
            let mut base = Rational::from_i64(2);
            let mut acc = Rational::one();
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = &acc * &base;
                }
                exp >>= 1;
                if exp > 0 {
                    base = &base * &base;
                }
            }
            acc
        };
        let scaled = if half_exp > 0 {
            &self.square / &pow2_rat((2 * half_exp) as u64)
        } else if half_exp < 0 {
            &self.square * &pow2_rat((2 * (-half_exp)) as u64)
        } else {
            self.square.clone()
        };
        let mant = scaled.to_f64().sqrt();
        let v = if half_exp > i64::from(i32::MAX) {
            f64::INFINITY
        } else if half_exp < i64::from(i32::MIN) {
            0.0
        } else {
            let exp = half_exp as i32;
            // Split large exponents so `2.0f64.powi` never overflows/underflows prematurely.
            if exp > 1022 {
                mant * 2.0_f64.powi(1022) * 2.0_f64.powi(exp - 1022)
            } else if exp < -1022 {
                mant * 2.0_f64.powi(-1022) * 2.0_f64.powi(exp + 1022)
            } else {
                mant * 2.0_f64.powi(exp)
            }
        };
        if self.negative { -v } else { v }
    }
}

impl fmt::Display for SqrtRational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.negative { "-" } else { "" };
        match self.as_rational() {
            Some(r) => write!(f, "{r}"),
            None => write!(f, "{sign}√({})", self.square),
        }
    }
}

fn fact(n: i64) -> Rational {
    (2..=n).fold(Rational::one(), |acc, k| &acc * &Rational::from_i64(k))
}

fn sign(k: i64) -> Rational {
    if k.rem_euclid(2) == 0 {
        Rational::one()
    } else {
        -Rational::one()
    }
}

/// Whether doubled spins `a, b, c` satisfy the triangle rule with an integer sum.
pub fn triangle(a: u32, b: u32, c: u32) -> bool {
    let (a, b, c) = (u64::from(a), u64::from(b), u64::from(c));
    c <= a + b && a <= b + c && b <= a + c && (a + b + c).is_multiple_of(2)
}

/// `Δ(abc)² = (a+b−c)!(a−b+c)!(−a+b+c)! / (a+b+c+1)!`, doubled arguments.
fn delta_sq(a: u32, b: u32, c: u32) -> Rational {
    let (a, b, c) = (i64::from(a), i64::from(b), i64::from(c));
    &(&(&fact((a + b - c) / 2) * &fact((a - b + c) / 2)) * &fact((-a + b + c) / 2))
        / &fact((a + b + c) / 2 + 1)
}

/// The Clebsch–Gordan coefficient `⟨j₁ m₁; j₂ m₂ | J M⟩` (all arguments doubled), by
/// Racah's formula.
pub fn clebsch_gordan(j1: u32, m1: i32, j2: u32, m2: i32, j: u32, m: i32) -> SqrtRational {
    let valid_m = |jj: u32, mm: i32| {
        u64::from(mm.unsigned_abs()) <= u64::from(jj) && (i64::from(jj) - i64::from(mm)) % 2 == 0
    };
    if i64::from(m1) + i64::from(m2) != i64::from(m)
        || !triangle(j1, j2, j)
        || !valid_m(j1, m1)
        || !valid_m(j2, m2)
        || !valid_m(j, m)
    {
        return SqrtRational::zero();
    }
    let h = |x: i64| x / 2;
    let (j1, j2, j, m1, m2, m) = (
        i64::from(j1),
        i64::from(j2),
        i64::from(j),
        i64::from(m1),
        i64::from(m2),
        i64::from(m),
    );
    let pre = &(&Rational::from_i64(j + 1) * &delta_sq(j1 as u32, j2 as u32, j as u32))
        * &[
            h(j + m),
            h(j - m),
            h(j1 - m1),
            h(j1 + m1),
            h(j2 - m2),
            h(j2 + m2),
        ]
        .iter()
        .fold(Rational::one(), |acc, &n| &acc * &fact(n));
    let mut sum = Rational::zero();
    for k in 0..=h(j1 + j2 - j) {
        let terms = [
            k,
            h(j1 + j2 - j) - k,
            h(j1 - m1) - k,
            h(j2 + m2) - k,
            h(j - j2 + m1) + k,
            h(j - j1 - m2) + k,
        ];
        if terms.iter().any(|&t| t < 0) {
            continue;
        }
        let den = terms
            .iter()
            .fold(Rational::one(), |acc, &t| &acc * &fact(t));
        sum = &sum + &(&sign(k) / &den);
    }
    SqrtRational::new(&sum, &pre)
}

/// The Wigner 6j symbol `{j₁ j₂ j₃; j₄ j₅ j₆}` (doubled arguments), by Racah's formula.
/// Zero unless the four triads `(j₁j₂j₃) (j₁j₅j₆) (j₄j₂j₆) (j₄j₅j₃)` are triangles.
pub fn six_j(j1: u32, j2: u32, j3: u32, j4: u32, j5: u32, j6: u32) -> SqrtRational {
    let triads = [(j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3)];
    if !triads.iter().all(|&(a, b, c)| triangle(a, b, c)) {
        return SqrtRational::zero();
    }
    let pre = triads
        .iter()
        .fold(Rational::one(), |acc, &(a, b, c)| &acc * &delta_sq(a, b, c));
    let a: Vec<i64> = triads
        .iter()
        .map(|&(a, b, c)| (i64::from(a) + i64::from(b) + i64::from(c)) / 2)
        .collect();
    let b = [
        (i64::from(j1) + i64::from(j2) + i64::from(j4) + i64::from(j5)) / 2,
        (i64::from(j2) + i64::from(j3) + i64::from(j5) + i64::from(j6)) / 2,
        (i64::from(j3) + i64::from(j1) + i64::from(j6) + i64::from(j4)) / 2,
    ];
    let lo = *a.iter().max().expect("four triads");
    let hi = *b.iter().min().expect("three sums");
    let mut sum = Rational::zero();
    for t in lo..=hi {
        let den = a
            .iter()
            .map(|&x| t - x)
            .chain(b.iter().map(|&x| x - t))
            .fold(Rational::one(), |acc, n| &acc * &fact(n));
        sum = &sum + &(&(&sign(t) * &fact(t + 1)) / &den);
    }
    SqrtRational::new(&sum, &pre)
}

/// Wigner–Eckart: `⟨j′ m′| T^k_q |j m⟩` from the reduced matrix element `⟨j′‖T^k‖j⟩`.
pub fn wigner_eckart(
    jp: u32,
    mp: i32,
    k: u32,
    q: i32,
    j: u32,
    m: i32,
    reduced: &SqrtRational,
) -> SqrtRational {
    clebsch_gordan(j, m, k, q, jp, mp)
        .mul(reduced)
        .mul(&SqrtRational::sqrt(
            &Rational::new_i64(1, i64::from(jp) + 1).expect("nonzero"),
        ))
}

/// `⟨j‖S‖j⟩ = √(j(j+1)(2j+1))`, the reduced matrix element of the spin operator.
pub fn spin_reduced(j: u32) -> SqrtRational {
    let j = i64::from(j);
    // j(j+1)(2j+1) with doubled j: (j/2)(j/2+1)(j+1) = j(j+2)(j+1)/4.
    let num = &(&Rational::from_i64(j) * &Rational::from_i64(j + 2)) * &Rational::from_i64(j + 1);
    SqrtRational::sqrt(&(&num / &Rational::from_i64(4)))
}

/// The spectrum of the scalar coupling `T^k(1) · U^k(2)` on the total-spin multiplets of
/// `j₁ ⊗ j₂`: one eigenvalue per `J`, from a 6j symbol and the two reduced elements,
///
/// `⟨(j₁j₂)J| T^k·U^k |(j₁j₂)J⟩ = (−1)^{j₁+j₂+J} {J j₂ j₁; k j₁ j₂} ⟨j₁‖T‖j₁⟩⟨j₂‖U‖j₂⟩`.
///
/// For `k = 1` and spin operators this is `S₁·S₂ = ½[J(J+1) − j₁(j₁+1) − j₂(j₂+1)]`.
pub fn scalar_coupling_spectrum(
    j1: u32,
    j2: u32,
    k: u32,
    reduced1: &SqrtRational,
    reduced2: &SqrtRational,
) -> Vec<(u32, SqrtRational)> {
    Su2Ring
        .tensor(&j1, &j2)
        .into_iter()
        .map(|(jt, _)| {
            let phase = sign((i64::from(j1) + i64::from(j2) + i64::from(jt)) / 2);
            let value = SqrtRational::rational(&phase)
                .mul(&six_j(jt, j2, j1, k, j1, j2))
                .mul(reduced1)
                .mul(reduced2);
            (jt, value)
        })
        .collect()
}

/// The SU(2)-allowed two-site couplings between spins `j₁` and `j₂`: the ranks `k` (doubled)
/// of the scalars `T^k(1)·T^k(2)`, `k = 0, 1, …, min(2j₁, 2j₂)`. For spin ½ these are the
/// identity and Heisenberg `S·S`; spin 1 adds the biquadratic `(S·S)²`.
pub fn pair_couplings(j1: u32, j2: u32) -> Vec<u32> {
    (0..=j1.min(j2)).map(|k| 2 * k).collect()
}

/// The number of linearly independent SU(2)-invariant operators on sites of spins `spins`
/// (doubled): `dim End_{SU(2)}(⊗ V_j) = Σ_J (multiplicity of J)²`, in `u128`.
pub fn invariant_operator_count_u128(spins: &[u32]) -> u128 {
    let mut mults: std::collections::BTreeMap<u32, u128> =
        std::collections::BTreeMap::from([(0, 1)]);
    for &j in spins {
        let mut next: std::collections::BTreeMap<u32, u128> = std::collections::BTreeMap::new();
        for (j1, m) in mults {
            let lo = j1.abs_diff(j);
            let hi = j1.checked_add(j).expect("SU(2) spin sum overflow");
            let mut k = lo;
            while k <= hi {
                let slot = next.entry(k).or_insert(0);
                *slot = slot.checked_add(m).expect("SU(2) multiplicity overflow");
                match k.checked_add(2) {
                    Some(nk) => k = nk,
                    None => break,
                }
            }
        }
        mults = next;
    }
    mults
        .into_values()
        .try_fold(0u128, |acc, n| {
            let sq = n.checked_mul(n)?;
            acc.checked_add(sq)
        })
        .expect("invariant operator count overflow")
}

/// The number of linearly independent SU(2)-invariant operators on sites of spins `spins`
/// (doubled): `dim End_{SU(2)}(⊗ V_j) = Σ_J (multiplicity of J)²`.
pub fn invariant_operator_count(spins: &[u32]) -> u64 {
    u64::try_from(invariant_operator_count_u128(spins))
        .expect("invariant operator count exceeds u64")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    #[test]
    fn clebsch_gordan_values() {
        // ⟨½ ½; ½ −½ | 0 0⟩ = 1/√2, ⟨½ −½; ½ ½ | 0 0⟩ = −1/√2.
        let c = clebsch_gordan(1, 1, 1, -1, 0, 0);
        assert_eq!((c.square().clone(), c.is_negative()), (r(1, 2), false));
        assert!(clebsch_gordan(1, -1, 1, 1, 0, 0).is_negative());
        // Stretched state: ⟨1 1; 1 1 | 2 2⟩ = 1.
        assert_eq!(
            clebsch_gordan(2, 2, 2, 2, 4, 4).as_rational(),
            Some(Rational::one())
        );
        // ⟨1 0; 1 0 | 1 0⟩ = 0.
        assert!(clebsch_gordan(2, 0, 2, 0, 2, 0).is_zero());
        // Orthonormality of the J = 1, 0 columns of ½ ⊗ ½ at M = 0.
        let mut total = Rational::zero();
        for (m1, m2) in [(1, -1), (-1, 1)] {
            let a = clebsch_gordan(1, m1, 1, m2, 2, 0);
            let b = clebsch_gordan(1, m1, 1, m2, 0, 0);
            total = &total + &a.mul(&b).as_rational().unwrap();
        }
        assert!(total.is_zero());
    }

    #[test]
    fn six_j_values_and_orthogonality() {
        // {j₁ j₂ j₃; j₂ j₁ 0} = (−1)^{j₁+j₂+j₃} / √((2j₁+1)(2j₂+1)).
        let s = six_j(1, 1, 2, 1, 1, 0);
        assert_eq!(s.as_rational(), Some(r(1, 2)));
        let s = six_j(2, 2, 2, 2, 2, 0);
        assert_eq!((s.square().clone(), s.is_negative()), (r(1, 9), true));
        // Orthogonality: Σ_x (2x+1)(2p+1) {a b x; c d p}{c d x; a b q} = δ_pq, all spins ½.
        for p in [0u32, 2] {
            for q in [0u32, 2] {
                let mut sum = Rational::zero();
                for x in [0u32, 2] {
                    let term = six_j(1, 1, x, 1, 1, p).mul(&six_j(1, 1, x, 1, 1, q));
                    let w = Rational::from_i64(i64::from((x + 1) * (p + 1)));
                    sum = &sum + &(&w * &term.as_rational().unwrap());
                }
                assert_eq!(sum, Rational::from_i64(i64::from(p == q)));
            }
        }
        // Triangle violations vanish.
        assert!(six_j(1, 1, 4, 1, 1, 0).is_zero());
    }

    #[test]
    fn wigner_eckart_reproduces_sz() {
        // ⟨1 m| S_z |1 m⟩ = m from ⟨1‖S‖1⟩ alone.
        let red = spin_reduced(2);
        for m in [-2, 0, 2] {
            let v = wigner_eckart(2, m, 2, 0, 2, m, &red);
            assert_eq!(v.as_rational(), Some(r(i64::from(m), 2)));
        }
        // A vector operator does not connect j = 0 to j = 0.
        assert!(wigner_eckart(0, 0, 2, 0, 0, 0, &red).is_zero());
    }

    #[test]
    fn heisenberg_spectrum_from_six_j() {
        // S₁·S₂ for two spins ½: −¾ on the singlet, ¼ on the triplet.
        let half = spin_reduced(1);
        let spec = scalar_coupling_spectrum(1, 1, 2, &half, &half);
        let values: Vec<(u32, Rational)> = spec
            .iter()
            .map(|(j, v)| (*j, v.as_rational().unwrap()))
            .collect();
        assert_eq!(values, vec![(0, r(-3, 4)), (2, r(1, 4))]);
        // Two spins 1: −2, −1, 1 on J = 0, 1, 2.
        let one = spin_reduced(2);
        let spec = scalar_coupling_spectrum(2, 2, 2, &one, &one);
        let values: Vec<Rational> = spec.iter().map(|(_, v)| v.as_rational().unwrap()).collect();
        assert_eq!(values, vec![r(-2, 1), r(-1, 1), r(1, 1)]);
    }

    #[test]
    fn allowed_spin_couplings() {
        assert_eq!(pair_couplings(1, 1), vec![0, 2]);
        assert_eq!(pair_couplings(2, 2), vec![0, 2, 4]);
        assert_eq!(pair_couplings(1, 4), vec![0, 2]);
        // Two spins: one invariant per coupling rank.
        assert_eq!(invariant_operator_count(&[1, 1]), 2);
        assert_eq!(invariant_operator_count(&[2, 2]), 3);
        // Three spins ½: ½ ⊕ ½ ⊕ 3/2 gives 2² + 1² = 5 (1, three S·S, and the chirality).
        assert_eq!(invariant_operator_count(&[1, 1, 1]), 5);
    }
}
