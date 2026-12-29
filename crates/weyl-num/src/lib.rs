//! Numeric foundations for the Weyl compiler:
//! prime fields (`Fp`), curated 63-bit prime pool, arbitrary-precision rationals,
//! Chinese Remainder Theorem merging, Wang rational reconstruction, and deterministic seeds.

pub mod bounds;
pub mod cyclotomic;
pub mod dd;
pub mod field;
pub mod fp;
pub mod fp_poly;
pub mod interp;
mod jacobi;
pub use jacobi::{JacobiResult, jacobi};
pub mod rational;
pub mod roots;
pub mod seed;

pub use bounds::{
    BoundInputs, MIN_PRIMES, PrimePlan, PriorBound, reconstruct_rational,
    reconstruct_with_denominator,
};
pub use cyclotomic::{Cyclotomic, cyclotomic_polynomial, totient};
pub use field::Field;
pub use fp::{
    Fp, PRIMES_63, PrimeId, PrimeTable, is_prime_u64, mod_inv_u64, mul_mod_u64, pow_mod_u64,
    reduce_pseudo_mersenne,
};
pub use rational::{
    NumError, Rational, crt_merge_centered, crt_merge_unsigned, rational_reconstruct,
};
pub use seed::DetRng;

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;

    use super::*;

    #[test]
    fn all_table_primes_are_valid_63_bit_primes() {
        assert!(PrimeTable::len() >= 16);
        for &p in PRIMES_63 {
            assert!(p < (1u64 << 63), "prime {p} exceeds 63 bits");
            assert!(is_prime_u64(p), "{p} is not prime");
        }
    }

    #[test]
    fn fp_field_axioms_and_inverse() {
        let p0 = PrimeId(0);
        let a = Fp::from_i64(123_456_789, p0);
        let b = Fp::from_i64(-987_654_321, p0);
        let c = Fp::from_i64(42, p0);

        assert_eq!((a + b) + c, a + (b + c));
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a + (-a), Fp::zero_in(p0));
        assert_eq!(a + Fp::zero(), a);
        assert_eq!(a * Fp::one(), a);

        let inv_a = a.inv().expect("nonzero element is invertible");
        assert_eq!(a * inv_a, Fp::one_in(p0));
        assert!(Fp::zero_in(p0).inv().is_none());
    }

    #[test]
    fn crt_and_wang_rational_reconstruction() {
        let p0 = PrimeId(0);
        let p1 = PrimeId(1);
        let expected = Rational::new_i64(-355, 113).unwrap();

        let residues: Vec<(u64, u64)> = [p0, p1]
            .into_iter()
            .map(|pid| {
                let num = Fp::from_i64(-355, pid);
                let den = Fp::from_i64(113, pid).inv().unwrap();
                ((num * den).value(), pid.modulus())
            })
            .collect();

        let (a, m) = crt_merge_unsigned(&residues).unwrap();
        let rec = rational_reconstruct(&a, &m).expect("Wang reconstruction should succeed");
        assert_eq!(rec, expected);

        // Centered CRT for exact negative integer
        let neg_val: i64 = -1_000_000_007;
        let int_res: Vec<(u64, u64)> = [p0, p1]
            .into_iter()
            .map(|pid| (Fp::from_i64(neg_val, pid).value(), pid.modulus()))
            .collect();
        let (centered, _) = crt_merge_centered(&int_res).unwrap();
        assert_eq!(centered, num_bigint::BigInt::from(neg_val));

        // Zero reconstructs cleanly
        assert_eq!(
            rational_reconstruct(&BigUint::from(0u32), &m),
            Some(Rational::zero())
        );
    }

    #[test]
    fn det_rng_reproducibility() {
        let r1 = DetRng::from_u64(42);
        let r2 = DetRng::from_u64(42);
        let mut a = r1.derive("lanczos");
        let mut b = r2.derive("lanczos");
        let mut c = r1.derive("prime_probe");

        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
    }

    /// Complex numbers over a prime field as (real, imaginary) components with `i² = −1`.
    fn cmul(a: (Fp, Fp), b: (Fp, Fp)) -> (Fp, Fp) {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    #[test]
    fn imaginary_unit_squares_to_minus_one_in_every_prime_field() {
        let mut rng = DetRng::from_u64(0x1_5EED);
        for idx in 0..PrimeTable::len() {
            let pid = PrimeTable::id(idx).unwrap();
            let zero = Fp::zero_in(pid);
            let one = Fp::one_in(pid);
            let i = (zero, one);
            assert_eq!(cmul(i, i), (zero - one, zero));
            // i⁴ = 1 and (a + bi)(a − bi) = a² + b².
            assert_eq!(cmul(cmul(i, i), cmul(i, i)), (one, zero));
            for _ in 0..50 {
                let rand = |rng: &mut DetRng| {
                    (
                        Fp::from_i64(rng.next_u64() as i64, pid),
                        Fp::from_i64(rng.next_u64() as i64, pid),
                    )
                };
                let (x, y, z) = (rand(&mut rng), rand(&mut rng), rand(&mut rng));
                assert_eq!(cmul(cmul(x, y), z), cmul(x, cmul(y, z)));
                assert_eq!(cmul(x, y), cmul(y, x));
                let conj = (x.0, zero - x.1);
                assert_eq!(cmul(x, conj), (x.0 * x.0 + x.1 * x.1, zero));
                // Multiplying by i rotates the components: i(a + bi) = −b + ai.
                assert_eq!(cmul(i, x), (zero - x.1, x.0));
            }
        }
    }

    #[test]
    fn gaussian_integer_products_reconstruct_exactly_across_primes() {
        // Small Gaussian integers multiplied mod p reconstruct to the exact product.
        let mut rng = DetRng::from_u64(0x6A55);
        for _ in 0..200 {
            let pick = |rng: &mut DetRng| rng.gen_range(2_000_001) as i64 - 1_000_000;
            let (a, b, c, d) = (
                pick(&mut rng),
                pick(&mut rng),
                pick(&mut rng),
                pick(&mut rng),
            );
            let exact = (a * c - b * d, a * d + b * c);
            let mut re = Vec::new();
            let mut im = Vec::new();
            for idx in 0..2 {
                let pid = PrimeTable::id(idx).unwrap();
                let prod = cmul(
                    (Fp::from_i64(a, pid), Fp::from_i64(b, pid)),
                    (Fp::from_i64(c, pid), Fp::from_i64(d, pid)),
                );
                re.push((prod.0.value(), pid.modulus()));
                im.push((prod.1.value(), pid.modulus()));
            }
            assert_eq!(
                crt_merge_centered(&re).unwrap().0,
                num_bigint::BigInt::from(exact.0)
            );
            assert_eq!(
                crt_merge_centered(&im).unwrap().0,
                num_bigint::BigInt::from(exact.1)
            );
        }
    }
}
