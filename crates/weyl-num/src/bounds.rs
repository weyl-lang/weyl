//! A-priori reconstruction bounds and prime selection.
//!
//! Multi-prime reconstruction is only a proof when the modulus exceeds a bound known
//! *before* the expansion runs. [`PriorBound`] derives, for one perturbative order, the exact
//! common denominator `D_k` of every output coefficient and an upper bound `N_k` on the
//! absolute value of the integer numerators `D_k · c`. [`PrimePlan`] then fixes the 63-bit
//! primes, and [`reconstruct_with_denominator`] recovers each coefficient uniquely.
//!
//! The bound deliberately counts everything that multiplies a pCUT coefficient `C(m)` on its
//! way into an output: the energy rescaling `ε₀^{1−k}`, the number of operator paths per
//! sequence, the number of cluster embeddings, and the inclusion–exclusion weights. Looking at
//! the numerators and denominators of the `C(m)` alone would not bound the result.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use serde::{Deserialize, Serialize};

use crate::fp::{PRIMES_63, PrimeId};
use crate::rational::{
    NumError, Rational, crt_merge_centered, crt_merge_unsigned, rational_reconstruct,
};

/// Minimum number of primes used for any reconstruction.
pub const MIN_PRIMES: usize = 4;

/// Everything that scales a pCUT coefficient before it reaches an output coefficient.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundInputs {
    /// Perturbative order `k`.
    pub order: u32,
    /// Energy quantum `ε₀`; order-`k` physical coefficients carry `ε₀^{1−k}`.
    pub energy_quantum: u32,
    /// Upper bound on the number of operator paths one sequence `T(m)` contributes on one
    /// cluster, each with a matrix element of modulus at most one.
    pub paths_per_sequence: BigUint,
    /// Upper bound on the number of cluster embeddings entering one output coefficient.
    pub embeddings: BigUint,
    /// Upper bound on the sum of absolute inclusion–exclusion weights.
    pub weight_sum: BigUint,
    /// Common denominator of the embedding and inclusion–exclusion weights (`1` if integral).
    pub weight_denominator: BigUint,
}

impl BoundInputs {
    /// Bounds for linked-cluster evaluation on chain segments of at most `max_sites` sites
    /// with `local_terms` perturbation operators per site.
    ///
    /// Each of the `k` factors of `T(m)` acts as a sum of at most `max_sites · local_terms`
    /// local operators, so one sequence contributes at most that many to the `k` paths; a
    /// segment embeds in at most `max_sites` ways, and subtracting its sub-clusters involves at
    /// most `2^max_sites` subsets with unit weights.
    pub fn chain_clusters(
        order: u32,
        energy_quantum: u32,
        max_sites: u32,
        local_terms: u32,
    ) -> Self {
        let per_factor = BigUint::from(max_sites.max(1)) * BigUint::from(local_terms.max(1));
        Self {
            order,
            energy_quantum,
            paths_per_sequence: per_factor.pow(order),
            embeddings: BigUint::from(max_sites.max(1)),
            weight_sum: BigUint::one() << max_sites.max(1),
            weight_denominator: BigUint::one(),
        }
    }
}

/// Exact common denominator and numerator bound of one order's output coefficients.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriorBound {
    pub order: u32,
    /// `D_k`: every output coefficient times `D_k` is an integer.
    pub denominator: BigUint,
    /// `N_k`: that integer has absolute value at most `N_k`.
    pub numerator_bound: BigUint,
}

fn energy_scale(energy_quantum: u32, order: u32) -> Result<Rational, NumError> {
    // ε₀^{1−k}: a factor ε₀ at order 0, one at order 1, 1/ε₀^{k−1} beyond.
    let eps = BigInt::from(energy_quantum);
    if order == 0 {
        return Ok(Rational::from_bigint(eps));
    }
    let den = num_traits::pow(eps, (order - 1) as usize);
    Rational::new(BigInt::one(), den)
}

impl PriorBound {
    /// Derive `D_k` and `N_k` from every `C(m)` of the order and the cluster bounds.
    ///
    /// With `s_m = C(m) · ε₀^{1−k}`, an output coefficient is a sum over embeddings and
    /// inclusion–exclusion weights `w` (denominator dividing `weight_denominator`) of
    /// `w · s_m · (path sum)`. Hence `D_k = lcm_m den(s_m) · weight_denominator`, and
    /// `|D_k · c| ≤ embeddings · weight_sum · paths · Σ_m |D_k · s_m|`.
    pub fn for_order(coeffs: &[Rational], inputs: &BoundInputs) -> Result<Self, NumError> {
        if inputs.energy_quantum == 0 {
            return Err(NumError::DivisionByZero);
        }
        let scale = energy_scale(inputs.energy_quantum, inputs.order)?;
        let scaled: Vec<Rational> = coeffs.iter().map(|c| c * &scale).collect();

        let mut lcm = BigUint::one();
        for s in &scaled {
            lcm = lcm.lcm(s.denom());
        }
        if inputs.weight_denominator.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        let weight_den = inputs.weight_denominator.clone();
        let denominator = &lcm * &weight_den;

        // Σ_m |lcm · s_m| is an integer; the weight denominator is already spent on the weights.
        let mut abs_sum = BigUint::zero();
        for s in &scaled {
            let (_, mag) = s.numer().abs().into_parts();
            abs_sum += mag * (&lcm / s.denom());
        }
        let numerator_bound = &inputs.embeddings
            * &inputs.weight_sum
            * &inputs.paths_per_sequence
            * abs_sum
            * weight_den;

        Ok(Self {
            order: inputs.order,
            denominator,
            numerator_bound,
        })
    }

    /// The primes that make reconstruction of this order's coefficients unique.
    pub fn prime_plan(&self) -> Result<PrimePlan, NumError> {
        PrimePlan::for_known_denominator(&self.denominator, &self.numerator_bound)
    }

    /// The plan with at least `at_least` primes (never fewer than the bound requires).
    pub fn prime_plan_at_least(&self, at_least: usize) -> Result<PrimePlan, NumError> {
        PrimePlan::for_known_denominator_at_least(
            &self.denominator,
            &self.numerator_bound,
            at_least,
        )
    }

    /// Residue of the integer `D_k · c` modulo the prime `p`, for a coefficient `c` whose
    /// denominator divides `D_k`.
    pub fn scaled_residue(&self, c: &Rational, p: u64) -> Result<u64, NumError> {
        if p == 0 || self.denominator.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        let scaled = c * &Rational::from_bigint(BigInt::from(self.denominator.clone()));
        if !scaled.is_integer() {
            return Err(NumError::DenominatorMismatch);
        }
        let m = BigInt::from(p);
        let r = ((scaled.numer() % &m) + &m) % &m;
        let (_, mag) = r.into_parts();
        Ok(mag.iter_u64_digits().next().unwrap_or(0))
    }
}

/// A fixed, ordered choice of 63-bit primes whose product exceeds the reconstruction bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimePlan {
    pub primes: Vec<PrimeId>,
    /// Product of the chosen primes.
    pub modulus: BigUint,
}

impl PrimePlan {
    fn select(avoid: &BigUint, threshold: &BigUint) -> Result<Self, NumError> {
        Self::select_at_least(avoid, threshold, MIN_PRIMES)
    }

    fn select_at_least(
        avoid: &BigUint,
        threshold: &BigUint,
        at_least: usize,
    ) -> Result<Self, NumError> {
        let at_least = at_least.max(MIN_PRIMES);
        let mut primes = Vec::new();
        let mut modulus = BigUint::one();
        for (idx, &p) in PRIMES_63.iter().enumerate() {
            if primes.len() >= at_least && &modulus > threshold {
                break;
            }
            // A prime dividing the denominator would make the residues meaningless.
            if !avoid.is_zero() && (avoid % BigUint::from(p)).is_zero() {
                continue;
            }
            primes.push(PrimeId(idx as u16));
            modulus *= BigUint::from(p);
        }
        if primes.len() < at_least || &modulus <= threshold {
            return Err(NumError::InsufficientPrimes);
        }
        Ok(Self { primes, modulus })
    }

    /// [`PrimePlan::for_known_denominator`] with at least `at_least` primes. More primes
    /// than the bound needs add redundancy, never information: the plan can only grow.
    pub fn for_known_denominator_at_least(
        d: &BigUint,
        n: &BigUint,
        at_least: usize,
    ) -> Result<Self, NumError> {
        if d.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        Self::select_at_least(d, &(n << 1usize), at_least)
    }

    /// Primes `p ∤ D` with `∏ p > 2N`: enough to recover the integer `D · c`, `|D · c| ≤ N`,
    /// from its centered CRT representative.
    pub fn for_known_denominator(d: &BigUint, n: &BigUint) -> Result<Self, NumError> {
        if d.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        Self::select(d, &(n << 1usize))
    }

    /// Primes with `∏ p > 2 N D`: enough for rational reconstruction of `n/d` with
    /// `|n| ≤ N`, `1 ≤ d ≤ D` when the denominator itself is unknown.
    ///
    /// Wang's algorithm recovers numerators and denominators up to `√(M/2)`, so the product
    /// is also taken above `2·max(N, D)²`.
    pub fn for_rational_bound(n: &BigUint, d: &BigUint) -> Result<Self, NumError> {
        let product = (n * d) << 1usize;
        let largest = n.max(d);
        let wang = (largest * largest) << 1usize;
        Self::select(&BigUint::zero(), &product.max(wang))
    }

    /// Number of primes `K`.
    pub fn len(&self) -> usize {
        self.primes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.primes.is_empty()
    }

    /// The prime moduli, in plan order.
    pub fn moduli(&self) -> Vec<u64> {
        self.primes.iter().map(|p| p.modulus()).collect()
    }
}

/// Recover `c = x / D` from the residues `[(x mod p_i, p_i)]` of the integer `x = D · c`.
///
/// The centered CRT representative equals `x` whenever `∏ p_i > 2|x|`, which a
/// [`PrimePlan::for_known_denominator`] plan guarantees.
pub fn reconstruct_with_denominator(
    residues: &[(u64, u64)],
    d: &BigUint,
) -> Result<Rational, NumError> {
    if d.is_zero() {
        return Err(NumError::DivisionByZero);
    }
    let (centered, _) = crt_merge_centered(residues)?;
    Rational::new(centered, BigInt::from(d.clone()))
}

/// Recover `n/d` from residues of `n · d⁻¹` when only bounds on `n` and `d` are known.
pub fn reconstruct_rational(residues: &[(u64, u64)]) -> Result<Option<Rational>, NumError> {
    let (a, m) = crt_merge_unsigned(residues)?;
    Ok(rational_reconstruct(&a, &m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field as _;
    use crate::fp::Fp;
    use crate::seed::DetRng;

    fn random_big(rng: &mut DetRng, limbs: usize) -> BigUint {
        let mut out = BigUint::zero();
        for _ in 0..limbs {
            out = (out << 64usize) + BigUint::from(rng.next_u64());
        }
        out + BigUint::one()
    }

    #[test]
    fn second_order_bound_counts_scale_paths_and_embeddings() {
        // Order 2, ε₀ = 2: C(−2, 2) = −1/2 and C(2, −2) = 1/2 carry ε₀^{−1}.
        let coeffs = [
            Rational::new_i64(-1, 2).unwrap(),
            Rational::new_i64(1, 2).unwrap(),
        ];
        let inputs = BoundInputs {
            order: 2,
            energy_quantum: 2,
            paths_per_sequence: BigUint::from(9u32),
            embeddings: BigUint::from(3u32),
            weight_sum: BigUint::from(8u32),
            weight_denominator: BigUint::one(),
        };
        let bound = PriorBound::for_order(&coeffs, &inputs).unwrap();
        assert_eq!(bound.denominator, BigUint::from(4u32));
        // Σ|4 · (±1/4)| = 2, times 3 · 8 · 9.
        assert_eq!(bound.numerator_bound, BigUint::from(432u32));
        // The single coefficients alone would have suggested a bound of 1.
        assert!(bound.numerator_bound > BigUint::one());

        let plan = bound.prime_plan().unwrap();
        assert_eq!(plan.len(), MIN_PRIMES);
        assert!(plan.modulus > (&bound.numerator_bound << 1usize));
    }

    #[test]
    fn plan_skips_primes_dividing_the_denominator_and_grows_with_the_bound() {
        let p0 = BigUint::from(PRIMES_63[0]);
        let plan = PrimePlan::for_known_denominator(&(&p0 * 6u32), &BigUint::from(10u32)).unwrap();
        assert!(!plan.primes.contains(&PrimeId(0)));
        assert_eq!(plan.len(), MIN_PRIMES);

        // A bound of ~8 limbs needs more than four 63-bit primes.
        let big = BigUint::one() << 500usize;
        let plan = PrimePlan::for_known_denominator(&BigUint::one(), &big).unwrap();
        assert!(plan.len() > MIN_PRIMES);
        assert!(plan.modulus > (&big << 1usize));

        // Beyond the pool the plan refuses instead of under-provisioning.
        let huge = BigUint::one() << 2000usize;
        assert_eq!(
            PrimePlan::for_known_denominator(&BigUint::one(), &huge),
            Err(NumError::InsufficientPrimes)
        );
    }

    #[test]
    fn known_denominator_roundtrip_on_extreme_rationals() {
        let mut rng = DetRng::from_u64(0x5EED_B0D5);
        for case in 0..300 {
            let limbs = 1 + (case % 6);
            let d = random_big(&mut rng, limbs);
            let n_mag = random_big(&mut rng, limbs + 1);
            let negative = rng.next_u64() & 1 == 1;
            let n = if negative {
                -BigInt::from(n_mag.clone())
            } else {
                BigInt::from(n_mag.clone())
            };
            let c = Rational::new(n.clone(), BigInt::from(d.clone())).unwrap();

            let bound = PriorBound {
                order: case as u32,
                denominator: d.clone(),
                numerator_bound: n_mag.clone(),
            };
            let plan = bound.prime_plan().unwrap();
            let residues: Vec<(u64, u64)> = plan
                .moduli()
                .into_iter()
                .map(|p| (bound.scaled_residue(&c, p).unwrap(), p))
                .collect();
            let rec = reconstruct_with_denominator(&residues, &d).unwrap();
            assert_eq!(rec, c, "case {case}");

            // One prime fewer than the plan is not guaranteed, and for these sizes fails.
            if plan.len() > MIN_PRIMES {
                let short = &residues[..residues.len() - 1];
                let (_, m) = crt_merge_centered(short).unwrap();
                if m <= (&n_mag << 1usize) {
                    assert_ne!(reconstruct_with_denominator(short, &d).unwrap(), c);
                }
            }
        }
    }

    #[test]
    fn unknown_denominator_roundtrip_through_wang() {
        let mut rng = DetRng::from_u64(0xA11C_E5ED);
        for case in 0..300 {
            let limbs = 1 + (case % 4);
            let mut d = random_big(&mut rng, limbs);
            let mut n = random_big(&mut rng, limbs);
            let g = n.gcd(&d);
            n /= &g;
            d /= &g;
            let plan = PrimePlan::for_rational_bound(&n, &d).unwrap();
            let negative = rng.next_u64() & 1 == 1;
            let expected = Rational::new(
                if negative {
                    -BigInt::from(n.clone())
                } else {
                    BigInt::from(n.clone())
                },
                BigInt::from(d.clone()),
            )
            .unwrap();

            let residues: Vec<(u64, u64)> = plan
                .primes
                .iter()
                .map(|&pid| {
                    let p = pid.modulus();
                    let reduce =
                        |x: &BigUint| (x % BigUint::from(p)).iter_u64_digits().next().unwrap_or(0);
                    let num = Fp::new(reduce(&n), pid);
                    let den = Fp::new(reduce(&d), pid).inv().unwrap();
                    let v = num * den;
                    let v = if negative { Fp::zero_in(pid) - v } else { v };
                    (v.value(), p)
                })
                .collect();
            assert_eq!(
                reconstruct_rational(&residues).unwrap(),
                Some(expected),
                "case {case}"
            );
        }
    }

    #[test]
    fn mismatched_denominator_is_reported() {
        let bound = PriorBound {
            order: 1,
            denominator: BigUint::from(4u32),
            numerator_bound: BigUint::from(100u32),
        };
        let c = Rational::new_i64(1, 3).unwrap();
        assert_eq!(
            bound.scaled_residue(&c, PRIMES_63[0]),
            Err(NumError::DenominatorMismatch)
        );
        assert_eq!(
            reconstruct_with_denominator(&[(1, PRIMES_63[0])], &BigUint::zero()),
            Err(NumError::DivisionByZero)
        );
    }
}
