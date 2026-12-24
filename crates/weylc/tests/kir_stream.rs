//! The KIR term-stream route of the cluster expansion:
//! clusters are evaluated one by one, streamed as residues in the reconstruction primes,
//! added by `weyl-cas` with their inclusion–exclusion weights, and lifted back to ℚ. The
//! result must be, term for term, the series `cluster.eval` computes by its linked search.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_cas::{MemBudget, SpillDir, TermSink, VecTermSink, normalize};
use weyl_hir::SirModel;
use weyl_num::{Fp, PrimeId, Rational};
use weyl_series::cluster::{ParamRoles, delta_q_values, one_particle_series, vacuum_energy_series};
use weyl_series::kir::{SeriesKey, StreamPlan, reconstruct, stream_amplitudes};
use weyl_series::{Cluster, Expansion, Observable, PcutExpansion};
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn toric_sir() -> (SirModel, weyl_hir::Lattice) {
    let c = CompileSession::from_source("toric_boundary.weyl", TORIC).check();
    assert!(!c.has_errors(), "{:?}", c.diagnostics);
    let (sir, _) = weyl_hir::lower_to_sir(&c.hir);
    (sir, c.hir.lattice.clone())
}

fn chain(id: u32, length: u32, weight: i64) -> Cluster {
    Cluster {
        id,
        length,
        sites: (0..length).collect(),
        embedding_factor: weight,
    }
}

/// The linked series through `order`, and the same from two cluster streams.
fn compare(roles: &ParamRoles, order: u32) {
    let (sir, lattice) = toric_sir();
    let dq = delta_q_values(&sir, &lattice, roles).unwrap();
    let mut tables = PcutExpansion::with_order(&dq, order);
    let vs = vacuum_energy_series(&sir, &lattice, roles, order, &tables, None).unwrap();
    let hs = one_particle_series(&sir, &lattice, roles, order, &tables, &vs, None).unwrap();
    assert_eq!(hs.reached, order);

    // Every connected set of `order` operators fits in `n` cells; such a set of span `w`
    // lies in `n − w + 1` segments of `n` cells and `n − w` of `n − 1`, so the per-cell
    // series is (segment of n) − (segment of n − 1).
    let g = hs.hops.keys().map(|d| d[0]).max().unwrap() as u32 / order;
    let n = (order - 1) * g + 1;
    let clusters = [chain(0, n, 1), chain(1, n - 1, -1)];

    tables.bind(&sir, &lattice, roles);
    let amplitudes: Vec<_> = clusters
        .iter()
        .map(|c| tables.cluster_amplitudes(c).unwrap())
        .collect();
    let weighted: Vec<_> = amplitudes
        .iter()
        .zip(&clusters)
        .map(|(a, c)| (a, c.embedding_factor))
        .collect();
    let plan = StreamPlan::for_clusters(&weighted).unwrap();
    assert_eq!(plan.max_order(), order);
    assert!(plan.primes.len() >= 4, "at least K = 4 primes: {plan:?}");

    let mut sink = VecTermSink::new(plan.primes.len());
    for (a, w) in &weighted {
        stream_amplitudes(a, *w, Observable::EffectiveHamiltonian, &plan, &mut sink).unwrap();
    }
    let raw = sink.finish();
    let stream = normalize(raw.clone(), &MemBudget::default(), &SpillDir::default());
    assert!(stream.sorted);
    // The subtraction happened in the prime fields: like terms of the two clusters merged.
    assert!(
        stream.len() < raw.len(),
        "{} vs {}",
        stream.len(),
        raw.len()
    );
    let series = reconstruct(&stream, &plan).unwrap();

    // The same series from the linked search, orders ≥ 1.
    let mut expected: BTreeMap<SeriesKey, Rational> = BTreeMap::new();
    for (mono, value) in &vs.terms {
        if mono.iter().sum::<u32>() > 0 && !value.is_zero() {
            expected.insert(SeriesKey::Vacuum(mono.clone()), value.clone());
        }
    }
    for (delta, by_monomial) in &hs.terms {
        for (mono, value) in by_monomial {
            if mono.iter().sum::<u32>() > 0 && !value.is_zero() {
                expected.insert(
                    SeriesKey::Hopping {
                        delta: delta[0],
                        monomial: mono.clone(),
                    },
                    value.clone(),
                );
            }
        }
    }
    assert!(
        expected.len() > 10,
        "a nontrivial series: {}",
        expected.len()
    );
    assert_eq!(series, expected);

    // Normalization is a function of the multiset of terms: the order clusters are
    // streamed in does not change a byte of the result.
    let mut reversed = VecTermSink::new(plan.primes.len());
    for (a, w) in weighted.iter().rev() {
        stream_amplitudes(
            a,
            *w,
            Observable::EffectiveHamiltonian,
            &plan,
            &mut reversed,
        )
        .unwrap();
    }
    let again = normalize(
        reversed.finish(),
        &MemBudget::default(),
        &SpillDir::default(),
    );
    assert_eq!(again, stream);
}

#[test]
fn stage_a_stream_reconstructs_the_linked_series() {
    compare(&ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]), 6);
}

#[test]
fn stage_b_stream_reconstructs_the_linked_series() {
    let roles = ParamRoles {
        vars: ["x", "κ₁", "κ₂"].iter().map(SmolStr::new).collect(),
        zeroed: vec![],
        integers: vec!["J".into()],
        fixed: Some([(SmolStr::new("J"), 1)].into_iter().collect()),
    };
    compare(&roles, 4);
}

#[test]
fn the_expansion_trait_streams_a_cluster_in_any_field() {
    let (sir, lattice) = toric_sir();
    let roles = ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]);
    let mut tables = PcutExpansion::with_order(&[-2, 0, 2], 4);
    tables.bind(&sir, &lattice, &roles);
    let cluster = chain(0, 3, 1);
    let amps = tables.cluster_amplitudes(&cluster).unwrap();
    // Three cells with open ends: the second-order vacuum energy is not three times the
    // per-cell −1/4, which is what makes the subtraction of sub-clusters necessary.
    let e2 = amps.vacuum.get(&vec![2]).unwrap().clone();
    assert!(e2 < Rational::zero());

    let mut sink = VecTermSink::<Fp>::new(1);
    tables.evaluate_on_cluster(&cluster, Observable::GroundStateEnergy, &mut sink);
    let stream = sink.finish();
    assert_eq!(stream.len(), amps.vacuum.len());
    let p = PrimeId(0);
    for record in stream.iter() {
        let Some(SeriesKey::Vacuum(mono)) = SeriesKey::decode(record.mono) else {
            panic!("not a vacuum term");
        };
        let value = &amps.vacuum[&mono];
        // numerator · denominator⁻¹ in F_p.
        let digit = |n: &num_bigint::BigUint| {
            let r = n % num_bigint::BigUint::from(p.modulus());
            Fp::new(r.iter_u64_digits().next().unwrap_or(0), p)
        };
        let mut expected =
            digit(value.numer().magnitude()) * weyl_num::Field::inv(digit(value.denom())).unwrap();
        if value.numer().sign() == num_bigint::Sign::Minus {
            expected = -expected;
        }
        assert_eq!(record.coeff[0].value(), expected.value());
    }

    // One displacement only.
    let mut hop = VecTermSink::<Fp>::new(1);
    tables.evaluate_on_cluster(
        &cluster,
        Observable::OneParticleHopping { delta: 1 },
        &mut hop,
    );
    let hop = hop.finish();
    assert!(!hop.is_empty());
    assert!(hop.iter().all(|r| matches!(
        SeriesKey::decode(r.mono),
        Some(SeriesKey::Hopping { delta: 1, .. })
    )));
}

#[test]
#[should_panic(expected = "no model is bound")]
fn evaluating_without_a_bound_model_is_an_error_not_an_empty_stream() {
    let tables = PcutExpansion::with_order(&[-2, 0, 2], 2);
    let mut sink = VecTermSink::<Fp>::new(1);
    tables.evaluate_on_cluster(&chain(0, 2, 1), Observable::GroundStateEnergy, &mut sink);
}

// ---------------------------------------------------------------------------------------
// Scheduling choices of the evaluator: none may change a coefficient.
// ---------------------------------------------------------------------------------------

use weyl_series::cluster::{
    ClusterError, EvalOpts, HoppingSeries, Shard, VacuumSeries, one_particle_series_with,
    vacuum_energy_series_with,
};

fn stage_b_roles() -> ParamRoles {
    ParamRoles {
        vars: ["x", "κ₁", "κ₂"].iter().map(SmolStr::new).collect(),
        zeroed: vec![],
        integers: vec!["J".into()],
        fixed: Some([(SmolStr::new("J"), 2)].into_iter().collect()),
    }
}

fn evaluate(
    roles: &ParamRoles,
    order: u32,
    opts: &EvalOpts,
) -> Result<(VacuumSeries, HoppingSeries), ClusterError> {
    let (sir, lattice) = toric_sir();
    let tables = PcutExpansion::with_order(&delta_q_values(&sir, &lattice, roles)?, order);
    let vs = vacuum_energy_series_with(&sir, &lattice, roles, order, &tables, opts)?;
    let hs = one_particle_series_with(&sir, &lattice, roles, order, &tables, &vs, opts)?;
    Ok((vs, hs))
}

/// What a run publishes: the coefficients, and nothing about how they were obtained.
fn published(vs: &VacuumSeries, hs: &HoppingSeries) -> String {
    format!("{:?}", (&vs.terms, &hs.terms, &hs.hops, &vs.per_cell))
}

#[test]
fn cluster_length_shards_give_the_linked_series() {
    let dir = std::env::temp_dir().join(format!("weyl-shard-test-{}", std::process::id()));
    for (roles, order) in [
        (ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]), 8),
        (stage_b_roles(), 5),
    ] {
        let (vs, hs) = evaluate(&roles, order, &EvalOpts::default()).unwrap();
        assert_eq!(hs.stats.stream_terms, 0);
        let sharded = EvalOpts {
            shard: Shard::ByClusterLength,
            spill: Some(dir.clone()),
            ..EvalOpts::default()
        };
        let (vs2, hs2) = evaluate(&roles, order, &sharded).unwrap();
        assert_eq!(hs2.reached, order);
        assert!(hs2.stats.stream_terms > 0, "{:?}", hs2.stats);
        assert_eq!(published(&vs2, &hs2), published(&vs, &hs));
        assert_eq!(hs2.denominators, hs.denominators);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn threads_and_primes_do_not_change_a_coefficient() {
    let roles = stage_b_roles();
    // Order 6 is the first the search distributes over worker threads.
    let (vs, hs) = evaluate(&roles, 6, &EvalOpts::default()).unwrap();
    let reference = published(&vs, &hs);
    for threads in [1, 4, 64] {
        for shard in [Shard::Linked, Shard::ByClusterLength] {
            let opts = EvalOpts {
                threads: Some(threads),
                shard,
                ..EvalOpts::default()
            };
            let (vs2, hs2) = evaluate(&roles, 6, &opts).unwrap();
            assert_eq!(
                published(&vs2, &hs2),
                reference,
                "{threads} threads, {shard:?}"
            );
            // The work counters are sums over the same search: they agree too.
            assert_eq!(vs2.stats.transitions, vs.stats.transitions);
        }
    }
    // More primes than the bound needs: redundancy, the same rationals.
    let opts = EvalOpts {
        min_primes: 7,
        ..EvalOpts::default()
    };
    let (vs2, hs2) = evaluate(&roles, 6, &opts).unwrap();
    assert!(
        vs2.primes_per_order[1..].iter().all(|&n| n >= 7),
        "{:?}",
        vs2.primes_per_order
    );
    assert!(hs2.primes_per_order[1..].iter().all(|&n| n >= 7));
    assert!(vs.primes_per_order[1..].iter().any(|&n| n < 7));
    assert_eq!(published(&vs2, &hs2), reference);
}

#[test]
fn a_memory_budget_too_small_for_the_search_is_an_error_not_a_wrong_series() {
    let opts = EvalOpts {
        mem_bytes: Some(4 << 10),
        ..EvalOpts::default()
    };
    match evaluate(&stage_b_roles(), 6, &opts) {
        Err(ClusterError::Memory {
            needed_bytes,
            limit_bytes,
        }) => {
            assert_eq!(limit_bytes, 4 << 10);
            assert!(needed_bytes > limit_bytes);
        }
        other => panic!("expected a memory error, got {:?}", other.map(|_| ())),
    }
    // A budget the search fits in gives the series.
    let opts = EvalOpts {
        mem_bytes: Some(1 << 30),
        ..EvalOpts::default()
    };
    assert!(evaluate(&stage_b_roles(), 6, &opts).is_ok());
}

#[test]
fn released_sibling_maps_do_not_consume_the_later_search_budget() {
    // One worker makes the budget independent of host parallelism.
    let opts = EvalOpts {
        mem_bytes: Some(425_664),
        threads: Some(1),
        ..EvalOpts::default()
    };
    let (vs, hs) = evaluate(&stage_b_roles(), 6, &opts).unwrap();
    assert_eq!(vs.reached, 6);
    assert_eq!(hs.reached, 6);
}

// ---------------------------------------------------------------------------------------
// The vacuum block by KIR operators (Load / Apply / Project / Reconstruct) against the
// specialized search: two evaluators that share the model and nothing else.
// ---------------------------------------------------------------------------------------

#[test]
fn kir_operators_reproduce_the_vacuum_series() {
    use weyl_series::cluster::vacuum_energy_by_kir;
    for (roles, order) in [
        (ParamRoles::single("x", &["κ₁", "κ₂"], &["J"]), 6),
        (stage_b_roles(), 4),
    ] {
        let (sir, lattice) = toric_sir();
        let tables =
            PcutExpansion::with_order(&delta_q_values(&sir, &lattice, &roles).unwrap(), order);
        let search = vacuum_energy_series(&sir, &lattice, &roles, order, &tables, None).unwrap();
        let kir =
            vacuum_energy_by_kir(&sir, &lattice, &roles, order, &tables, &EvalOpts::default())
                .unwrap();
        assert_eq!(kir.reached, order);
        assert!(
            kir.stats.ops > 10 && kir.stats.terms_peak > 1,
            "{:?}",
            kir.stats
        );
        let expected: BTreeMap<Vec<u32>, Rational> = search
            .terms
            .iter()
            .filter(|(m, v)| m.iter().sum::<u32>() > 0 && !v.is_zero())
            .map(|(m, v)| (m.clone(), v.clone()))
            .collect();
        let got: BTreeMap<Vec<u32>, Rational> = kir
            .terms
            .into_iter()
            .filter(|(_, v)| !v.is_zero())
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(got, expected, "{:?}", roles.vars);
    }
}
