//! The KIR term-stream path of the cluster expansion.
//!
//! [`PcutExpansion::stream_cluster`] evaluates the effective Hamiltonian on one chain
//! cluster and emits its amplitudes as KIR terms: the monomial bytes name the observable
//! and the parameter monomial `x^a κ₁^b κ₂^c`, and the coefficient vector holds the
//! residues of the scaled integer `D_k · w · amplitude` in the reconstruction primes
//! (`w` is the cluster's inclusion–exclusion weight). Streams of several clusters are
//! concatenated and normalized by `weyl-cas`, which adds like terms prime by prime; the
//! inclusion–exclusion sum is therefore taken in the prime fields, and
//! [`reconstruct`] (KIR `Reconstruct`) lifts the result back to ℚ.
//!
//! This is the generic route of the design. `cluster.eval` uses the specialized linked
//! search of [`crate::cluster`] directly; the two must agree term for term, which is a
//! differential test of both.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use weyl_cas::{MemBudget, SortingSink, SpillDir, Stream, TermSink};
use weyl_hir::SirModel;
use weyl_hir::lattice::Lattice;
use weyl_num::{Field, Fp, PrimeId, PrimePlan, PriorBound, Rational};

use crate::cluster::{
    ClusterError, EvalOpts, EvalStats, ParamRoles, SegmentAmplitudes, SegmentOrder,
    segment_amplitudes,
};
use crate::{Cluster, Observable, PcutExpansion};

/// The model an expansion is bound to for cluster evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterContext {
    pub sir: SirModel,
    pub lattice: Lattice,
    pub roles: ParamRoles,
}

/// What a KIR series term stands for.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum SeriesKey {
    /// `⟨vac|H_eff|vac⟩` at this parameter monomial.
    Vacuum(Vec<u32>),
    /// The hopping amplitude over `delta` cells at this parameter monomial.
    Hopping { delta: i32, monomial: Vec<u32> },
}

impl SeriesKey {
    pub fn order(&self) -> u32 {
        match self {
            Self::Vacuum(m) | Self::Hopping { monomial: m, .. } => m.iter().sum(),
        }
    }

    /// Whether the key fits its byte encoding: displacements within ±127 cells and
    /// exponents below 256.
    pub fn encodable(&self) -> bool {
        let (delta, monomial) = match self {
            Self::Vacuum(m) => (0, m),
            Self::Hopping { delta, monomial } => (*delta, monomial),
        };
        (-127..=127).contains(&delta) && monomial.iter().all(|&e| e < 256)
    }

    /// The monomial bytes: a kind byte, the displacement (biased by 128), then one byte
    /// per parameter exponent. Byte order is the series order: vacuum first, then
    /// hoppings by displacement, each by exponents.
    pub fn encode(&self) -> Vec<u8> {
        assert!(
            self.encodable(),
            "SeriesKey out of encodable range (|delta| <= 127, exponents < 256)"
        );
        let (kind, delta, monomial) = match self {
            Self::Vacuum(m) => (0u8, 0i32, m),
            Self::Hopping { delta, monomial } => (1u8, *delta, monomial),
        };
        let mut out = vec![kind, (delta + 128) as u8];
        out.extend(monomial.iter().map(|&e| e as u8));
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (&kind, rest) = bytes.split_first()?;
        let (&delta, exps) = rest.split_first()?;
        let monomial: Vec<u32> = exps.iter().map(|&e| u32::from(e)).collect();
        match kind {
            0 if delta == 128 => Some(Self::Vacuum(monomial)),
            1 if delta != 0 => Some(Self::Hopping {
                delta: i32::from(delta) - 128,
                monomial,
            }),
            _ => None,
        }
    }
}

/// How the coefficients of a set of cluster streams are scaled and in which primes they
/// live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPlan {
    /// The primes of the coefficient vectors, in order.
    pub primes: Vec<PrimeId>,
    /// `D_k` for `k = 1..`: a term of order `k` carries the residues of `D_k` times its
    /// value.
    pub denominators: Vec<BigUint>,
    /// `N_k`: the bound on `|D_k · Σ_c w_c · amplitude_c|` the primes were chosen for.
    pub numerator_bounds: Vec<BigUint>,
    /// The order of the first entry of `denominators`.
    pub first_order: u32,
}

impl StreamPlan {
    /// The plan for the weighted sum `Σ_c w_c · amplitudes(c)` of clusters, through the
    /// highest order every cluster reached.
    ///
    /// `D_k` is the largest of the clusters' denominators, which every other must divide;
    /// `N_k = Σ_c |w_c| · N_k(c) · D_k / D_k(c)`, so the bound covers the inclusion–exclusion
    /// weights and not only each cluster by itself. One list of primes serves every order:
    /// coprime to every `D_k`, with product above `2 · max_k N_k`.
    pub fn for_clusters(clusters: &[(&SegmentAmplitudes, i64)]) -> Result<Self, ClusterError> {
        let orders = clusters
            .iter()
            .map(|(a, _)| a.bounds.len())
            .min()
            .unwrap_or(0);
        let mut denominators = Vec::with_capacity(orders);
        let mut numerator_bounds = Vec::with_capacity(orders);
        for k in 0..orders {
            let d = clusters
                .iter()
                .map(|(a, _)| &a.bounds[k].denominator)
                .max()
                .expect("orders > 0 only with clusters")
                .clone();
            let mut n = BigUint::zero();
            for (a, w) in clusters {
                let b = &a.bounds[k];
                if b.denominator.is_zero() || !(&d % &b.denominator).is_zero() {
                    return Err(ClusterError::Overflow(format!(
                        "the order-{} denominators of the clusters do not divide a common one",
                        k + 1
                    )));
                }
                n += &b.numerator_bound * (&d / &b.denominator) * BigUint::from(w.unsigned_abs());
            }
            denominators.push(d);
            numerator_bounds.push(n);
        }
        // One prime list for all orders: avoid the product of the denominators.
        let avoid = denominators.iter().fold(BigUint::one(), |acc, d| acc * d);
        let largest = numerator_bounds.iter().max().cloned().unwrap_or_default();
        let primes = PrimePlan::for_known_denominator(&avoid, &largest)?.primes;
        Ok(Self {
            primes,
            denominators,
            numerator_bounds,
            first_order: 1,
        })
    }

    /// The plan for a weighted sum of amplitudes of one order that share the bound
    /// `bound`: `N = Σ |w| · N_k`, and at least `min_primes` primes.
    pub fn for_order(
        order: u32,
        bound: &PriorBound,
        weights: &[i64],
        min_primes: usize,
    ) -> Result<Self, ClusterError> {
        let weight_sum = weights.iter().fold(BigUint::zero(), |acc, w| {
            acc + BigUint::from(w.unsigned_abs())
        });
        let weight_factor = if weight_sum.is_zero() {
            BigUint::one()
        } else {
            weight_sum
        };
        let n = &bound.numerator_bound * weight_factor;
        let primes =
            PrimePlan::for_known_denominator_at_least(&bound.denominator, &n, min_primes)?.primes;
        Ok(Self {
            primes,
            denominators: vec![bound.denominator.clone()],
            numerator_bounds: vec![n],
            first_order: order,
        })
    }

    /// Highest order the plan covers.
    pub fn max_order(&self) -> u32 {
        self.first_order + self.denominators.len() as u32 - 1
    }

    fn denominator(&self, order: u32) -> Option<&BigUint> {
        self.denominators
            .get(order.checked_sub(self.first_order)? as usize)
    }
}

/// The terms of `obs` among the amplitudes of a cluster, in series order.
fn terms_of(amps: &SegmentAmplitudes, obs: Observable) -> Vec<(SeriesKey, &Rational)> {
    let vacuum = amps
        .vacuum
        .iter()
        .map(|(m, v)| (SeriesKey::Vacuum(m.clone()), v));
    let hopping = |only: Option<i32>| {
        amps.hopping
            .iter()
            .filter(move |(d, _)| only.is_none_or(|o| o == **d))
            .flat_map(|(d, by_monomial)| {
                by_monomial.iter().map(|(m, v)| {
                    (
                        SeriesKey::Hopping {
                            delta: *d,
                            monomial: m.clone(),
                        },
                        v,
                    )
                })
            })
    };
    match obs {
        Observable::GroundStateEnergy => vacuum.collect(),
        Observable::OneParticleHopping { delta } => hopping(Some(delta)).collect(),
        Observable::EffectiveHamiltonian => vacuum.chain(hopping(None)).collect(),
    }
}

/// The image of an integer under the ring homomorphism ℤ → F.
fn embed_integer<F: Field>(n: &BigInt) -> F {
    let mut acc = F::zero();
    let mut power = F::one();
    let two = F::one() + F::one();
    for digit in n.magnitude().iter_u64_digits() {
        for bit in 0..64 {
            if digit >> bit & 1 == 1 {
                acc = acc + power;
            }
            power = power * two;
        }
    }
    if n.sign() == num_bigint::Sign::Minus {
        -acc
    } else {
        acc
    }
}

impl PcutExpansion {
    /// Bind the model whose clusters [`crate::Expansion::evaluate_on_cluster`] evaluates.
    pub fn bind(&mut self, sir: &SirModel, lattice: &Lattice, roles: &ParamRoles) {
        self.context = Some(Box::new(ClusterContext {
            sir: sir.clone(),
            lattice: lattice.clone(),
            roles: roles.clone(),
        }));
    }

    pub fn context(&self) -> Option<&ClusterContext> {
        self.context.as_deref()
    }

    /// The amplitudes of the bound model on a chain cluster of `c.length` cells.
    pub fn cluster_amplitudes(&self, c: &Cluster) -> Result<SegmentAmplitudes, ClusterError> {
        let ctx = self.context().ok_or_else(|| {
            ClusterError::Unsupported(
                "no model is bound to the expansion (call `bind`)".to_string(),
            )
        })?;
        segment_amplitudes(
            &ctx.sir,
            &ctx.lattice,
            &ctx.roles,
            self.max_order(),
            self,
            c.length,
        )
    }

    /// Emit `c.embedding_factor` times the cluster's amplitudes of `obs` as KIR terms over
    /// the reconstruction primes of the plan for this one cluster, which is returned.
    /// To add several clusters, compute their amplitudes, make one
    /// [`StreamPlan::for_clusters`] and use [`stream_amplitudes`].
    pub fn stream_cluster(
        &self,
        c: &Cluster,
        obs: Observable,
        sink: &mut dyn TermSink<Fp>,
    ) -> Result<StreamPlan, ClusterError> {
        let amps = self.cluster_amplitudes(c)?;
        let plan = StreamPlan::for_clusters(&[(&amps, c.embedding_factor)])?;
        stream_amplitudes(&amps, c.embedding_factor, obs, &plan, sink)?;
        Ok(plan)
    }

    /// The generic form behind [`crate::Expansion::evaluate_on_cluster`]: one coefficient
    /// per term, the image of `w · amplitude` in `F` (numerator times inverse denominator).
    pub fn stream_cluster_in<F: Field>(
        &self,
        c: &Cluster,
        obs: Observable,
        sink: &mut dyn TermSink<F>,
    ) -> Result<(), ClusterError> {
        let amps = self.cluster_amplitudes(c)?;
        let weight = Rational::from_i64(c.embedding_factor);
        for (key, value) in terms_of(&amps, obs) {
            let v = value * &weight;
            let den = embed_integer::<F>(&BigInt::from(v.denom().clone()))
                .inv()
                .ok_or_else(|| {
                    ClusterError::Overflow(
                        "a denominator vanishes in the coefficient field".to_string(),
                    )
                })?;
            sink.push(&[embed_integer::<F>(v.numer()) * den], &key.encode());
        }
        Ok(())
    }
}

/// Emit `weight` times the amplitudes of `obs` as KIR terms under `plan`: a term of order
/// `k` carries the residues of the integer `D_k · weight · amplitude` in the plan's primes.
/// Orders beyond the plan are not emitted.
pub fn stream_amplitudes(
    amps: &SegmentAmplitudes,
    weight: i64,
    obs: Observable,
    plan: &StreamPlan,
    sink: &mut dyn TermSink<Fp>,
) -> Result<(), ClusterError> {
    for (key, value) in terms_of(amps, obs) {
        if plan.denominator(key.order()).is_some() {
            push_term(plan, &key, value, weight, sink)?;
        }
    }
    Ok(())
}

/// Push `weight · value` under `key`: the residues of the integer `D_k · weight · value`
/// in the plan's primes.
pub fn push_term(
    plan: &StreamPlan,
    key: &SeriesKey,
    value: &Rational,
    weight: i64,
    sink: &mut dyn TermSink<Fp>,
) -> Result<(), ClusterError> {
    if !key.encodable() {
        return Err(ClusterError::Stream(format!(
            "{key:?} does not fit a series key"
        )));
    }
    let d = plan.denominator(key.order()).ok_or_else(|| {
        ClusterError::Stream(format!(
            "the plan has no denominator for order {}",
            key.order()
        ))
    })?;
    let scaled =
        &(value * &Rational::from_i64(weight)) * &Rational::from_bigint(BigInt::from(d.clone()));
    if !scaled.is_integer() {
        return Err(ClusterError::Overflow(format!(
            "an order-{} amplitude is not a multiple of 1/D_k",
            key.order()
        )));
    }
    let coeff: Vec<Fp> = plan
        .primes
        .iter()
        .map(|&p| {
            let m = BigInt::from(p.modulus());
            let r = ((scaled.numer() % &m) + &m) % &m;
            Fp::new(r.magnitude().iter_u64_digits().next().unwrap_or(0), p)
        })
        .collect();
    sink.push(&coeff, &key.encode());
    Ok(())
}

/// The difference of two cluster shards of one order: the amplitudes of
/// the segment (`+1`) and of the segment a cell shorter (`−1`) go through the term-stream
/// kernel as residues, are merged there, and come back as rationals.
pub(crate) fn subtract_shards(
    order: u32,
    bound: &PriorBound,
    monomials: &[Vec<u32>],
    opts: &EvalOpts,
    long: &SegmentOrder,
    short: Option<&SegmentOrder>,
    stats: &mut EvalStats,
) -> Result<SegmentOrder, ClusterError> {
    let t0 = std::time::Instant::now();
    let plan = StreamPlan::for_order(order, bound, &[1, -1], opts.min_primes)?;
    let budget = MemBudget {
        max_bytes: opts.mem_bytes.map_or(MemBudget::default().max_bytes, |b| {
            b.min(usize::MAX as u64) as usize
        }),
    };
    let spill = SpillDir {
        path: opts.spill.clone(),
    };
    let mut sink =
        SortingSink::<Fp>::new(plan.primes.len(), &budget, &spill).with_threads(opts.workers());
    for (shard, weight) in [(Some(long), 1), (short, -1)] {
        let Some(shard) = shard else { continue };
        for (mi, value) in shard.vacuum.iter().enumerate() {
            if !value.is_zero() {
                let key = SeriesKey::Vacuum(monomials[mi].clone());
                push_term(&plan, &key, value, weight, &mut sink)?;
            }
        }
        for (&(delta, mi), value) in &shard.hops {
            let key = SeriesKey::Hopping {
                delta,
                monomial: monomials[mi].clone(),
            };
            push_term(&plan, &key, value, weight, &mut sink)?;
        }
    }
    let (stream, sort) = sink
        .finish_with_stats()
        .map_err(|e| ClusterError::Stream(e.to_string()))?;
    let index: BTreeMap<&Vec<u32>, usize> =
        monomials.iter().enumerate().map(|(i, m)| (m, i)).collect();
    let mut out = SegmentOrder {
        vacuum: vec![Rational::zero(); monomials.len()],
        hops: BTreeMap::new(),
        stats: EvalStats::default(),
    };
    for (key, value) in reconstruct(&stream, &plan)? {
        let slot = |m: &Vec<u32>| {
            index.get(m).copied().ok_or_else(|| {
                ClusterError::Stream(format!(
                    "the stream returned a monomial {m:?} of another order"
                ))
            })
        };
        match key {
            SeriesKey::Vacuum(m) => out.vacuum[slot(&m)?] = value,
            SeriesKey::Hopping { delta, monomial } => {
                out.hops.insert((delta, slot(&monomial)?), value);
            }
        }
    }
    stats.stream_terms += sort.terms_in;
    stats.spill_bytes += sort.spilled_bytes;
    stats.normalize_ms += t0.elapsed().as_millis() as u64;
    Ok(out)
}

/// KIR `Reconstruct`: lift a normalized series stream back to ℚ. Every term's centered CRT
/// representative is divided by the denominator of its order.
pub fn reconstruct(
    stream: &Stream<Fp>,
    plan: &StreamPlan,
) -> Result<BTreeMap<SeriesKey, Rational>, ClusterError> {
    let mut out = BTreeMap::new();
    for record in stream.iter() {
        if record.is_imaginary() {
            return Err(ClusterError::Overflow(
                "cannot reconstruct an imaginary term into a real series".to_string(),
            ));
        }
        let key = SeriesKey::decode(&record.mono).ok_or_else(|| {
            ClusterError::Overflow("a term of the stream is not a series term".to_string())
        })?;
        let d = plan.denominator(key.order()).ok_or_else(|| {
            ClusterError::Overflow(format!("no denominator for order {}", key.order()))
        })?;
        if record.coeff.len() != plan.primes.len() {
            return Err(ClusterError::Overflow(
                "a coefficient vector does not match the prime plan".to_string(),
            ));
        }
        let mut residues = Vec::with_capacity(record.coeff.len());
        for (c, p) in record.coeff.iter().zip(&plan.primes) {
            if c.p != *p && c.p != PrimeId::UNIVERSAL {
                return Err(ClusterError::Overflow(
                    "a coefficient lane does not belong to the planned prime field".to_string(),
                ));
            }
            residues.push((c.value(), p.modulus()));
        }
        let value = weyl_num::reconstruct_with_denominator(&residues, d)?;
        if !value.is_zero() {
            out.insert(key, value);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_keys_round_trip_and_sort_in_series_order() {
        let keys = [
            SeriesKey::Vacuum(vec![2, 0, 0]),
            SeriesKey::Vacuum(vec![2, 1, 1]),
            SeriesKey::Hopping {
                delta: -3,
                monomial: vec![3, 0, 0],
            },
            SeriesKey::Hopping {
                delta: 0,
                monomial: vec![0, 2, 1],
            },
            SeriesKey::Hopping {
                delta: 2,
                monomial: vec![2, 0, 0],
            },
        ];
        let encoded: Vec<Vec<u8>> = keys.iter().map(SeriesKey::encode).collect();
        for (key, bytes) in keys.iter().zip(&encoded) {
            assert_eq!(SeriesKey::decode(bytes).as_ref(), Some(key));
        }
        assert!(encoded.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(keys[1].order(), 4);
        assert_eq!(SeriesKey::decode(&[9, 128]), None);
    }

    #[test]
    fn integers_embed_as_a_ring_homomorphism() {
        let p = PrimeId(0);
        let embed = |n: i64| embed_integer::<Fp>(&BigInt::from(n)) + Fp::zero_in(p);
        assert_eq!(embed(0), Fp::from_i64(0, p));
        assert_eq!(embed(1_000_003), Fp::from_i64(1_000_003, p));
        assert_eq!(embed(-17), Fp::from_i64(-17, p));
        assert_eq!(embed(6) * embed(-7), embed(-42));
        // Beyond one machine word.
        let big = BigInt::from(u64::MAX) * BigInt::from(3u32) + BigInt::from(5u32);
        let direct = Fp::new(u64::MAX % p.modulus(), p) * Fp::from_i64(3, p) + Fp::from_i64(5, p);
        assert_eq!(embed_integer::<Fp>(&big) + Fp::zero_in(p), direct);
    }
}
