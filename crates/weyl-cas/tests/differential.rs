//! Differential tests of the term-stream kernel: the sort-merge
//! normalization against the hash-table reference, the spill path against the in-memory
//! path, and 1/4/64 sorting threads, all byte for byte.

use weyl_cas::{
    MemBudget, SortingSink, SpillDir, Stream, TermSink, VecTermSink, normalize, normalize_naive,
    normalize_with, wire_bytes,
};
use weyl_num::{DetRng, Fp, PrimeId};

const K: usize = 4;

/// A stream with many like terms, exact cancellations, both components, and monomials
/// that are prefixes of one another (the empty one included).
fn random_stream(seed: u64, n: usize, alphabet: u64, max_len: u64) -> Stream<Fp> {
    let mut rng = DetRng::from_u64(seed);
    let mut sink = VecTermSink::new(K);
    let coeffs = |v: i64| -> Vec<Fp> {
        (0..K)
            .map(|i| Fp::from_i64(v * (i as i64 + 1), PrimeId(i as u16)))
            .collect()
    };
    for _ in 0..n {
        let len = rng.next_u64() % (max_len + 1);
        let mono: Vec<u8> = (0..len)
            .map(|_| ((rng.next_u64() % alphabet) as u8).wrapping_mul(37))
            .collect();
        let imaginary = rng.next_u64().is_multiple_of(3);
        let v = (rng.next_u64() % 7) as i64 - 3;
        sink.push_flagged(&coeffs(v), &mono, imaginary);
        // Every fifth term is cancelled exactly, somewhere later in the stream.
        if rng.next_u64().is_multiple_of(5) {
            sink.push_flagged(&coeffs(-v), &mono, imaginary);
        }
    }
    sink.finish()
}

fn spill_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("weyl-cas-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn sort_merge_agrees_with_the_hash_table_reference() {
    for (seed, n, alphabet, max_len) in [
        (1, 0, 3, 4),
        (2, 1, 3, 4),
        (3, 5_000, 3, 5),
        (4, 20_000, 7, 9),
        (5, 3_000, 2, 70),
    ] {
        let stream = random_stream(seed, n, alphabet, max_len);
        let reference = normalize_naive(stream.clone());
        let sorted = normalize(stream, &MemBudget::default(), &SpillDir::default());
        assert!(sorted.sorted);
        assert_eq!(sorted.n_terms, reference.n_terms, "seed {seed}");
        assert_eq!(sorted, reference, "seed {seed}");
        assert_eq!(wire_bytes(&sorted), wire_bytes(&reference));
        // Strictly increasing keys: sorted, and no like terms left.
        let keys: Vec<_> = sorted
            .iter()
            .map(|r| (r.mono.to_vec(), r.is_imaginary()))
            .collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        assert!(
            sorted
                .iter()
                .all(|r| r.coeff.iter().any(|c| c.value() != 0))
        );
    }
}

#[test]
fn spill_path_agrees_with_the_in_memory_path() {
    let stream = random_stream(11, 30_000, 5, 8);
    let (in_memory, stats) = normalize_with(
        stream.clone(),
        &MemBudget::default(),
        &SpillDir::default(),
        1,
    )
    .unwrap();
    assert_eq!((stats.runs, stats.spilled_runs), (1, 0));

    // A 16 KiB budget: 8 KiB buffers, runs spilled as soon as 8 KiB of them exist.
    let dir = spill_dir("spill");
    let tight = MemBudget {
        max_bytes: 16 << 10,
    };
    let spill = SpillDir {
        path: Some(dir.clone()),
    };
    let (spilled, stats) = normalize_with(stream.clone(), &tight, &spill, 1).unwrap();
    assert!(stats.runs > 100, "{stats:?}");
    // All but the runs that still fit the 8 KiB left beside the buffer.
    assert!(stats.spilled_runs + 4 >= stats.runs, "{stats:?}");
    assert!(stats.spilled_bytes > 0);
    assert_eq!(stats.terms_in, stream.len() as u64);
    assert_eq!(stats.terms_out, in_memory.len() as u64);
    assert_eq!(wire_bytes(&spilled), wire_bytes(&in_memory));
    assert_eq!(spilled, in_memory);
    // Nothing is left behind.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

    // The same budget without a spill directory: many runs, all in memory.
    let (unspilled, stats) = normalize_with(stream, &tight, &SpillDir::default(), 1).unwrap();
    assert!(stats.runs > 100 && stats.spilled_runs == 0, "{stats:?}");
    assert_eq!(wire_bytes(&unspilled), wire_bytes(&in_memory));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn more_runs_than_the_merge_fan_in_take_several_passes() {
    // 2 KiB budget: 1 KiB buffers of about 18 terms each, far more than 256 runs.
    let stream = random_stream(21, 12_000, 6, 6);
    let reference = normalize_naive(stream.clone());
    let dir = spill_dir("passes");
    let budget = MemBudget { max_bytes: 2 << 10 };
    for spill in [
        SpillDir {
            path: Some(dir.clone()),
        },
        SpillDir::default(),
    ] {
        let (out, stats) = normalize_with(stream.clone(), &budget, &spill, 1).unwrap();
        assert!(stats.runs > 256 && stats.merge_passes >= 1, "{stats:?}");
        assert_eq!(wire_bytes(&out), wire_bytes(&reference));
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn one_four_and_sixty_four_threads_are_byte_identical() {
    let stream = random_stream(31, 200_000, 9, 10);
    let reference = wire_bytes(&normalize_naive(stream.clone()));
    for budget in [MemBudget::default(), MemBudget { max_bytes: 1 << 20 }] {
        for threads in [1, 4, 64] {
            let (out, stats) =
                normalize_with(stream.clone(), &budget, &SpillDir::default(), threads).unwrap();
            assert_eq!(wire_bytes(&out), reference, "{threads} threads, {stats:?}");
        }
    }
}

#[test]
fn the_sink_normalizes_while_terms_are_generated() {
    // The generator never holds the raw stream: 400 000 raw terms over 64 monomials.
    let dir = spill_dir("sink");
    let budget = MemBudget {
        max_bytes: 64 << 10,
    };
    let mut sink = SortingSink::<Fp>::new(
        K,
        &budget,
        &SpillDir {
            path: Some(dir.clone()),
        },
    );
    let mut expected = [0i64; 64];
    let mut rng = DetRng::from_u64(7);
    for _ in 0..400_000 {
        let m = (rng.next_u64() % 64) as usize;
        let v = (rng.next_u64() % 11) as i64 - 5;
        expected[m] += v;
        let coeff: Vec<Fp> = (0..K).map(|i| Fp::from_i64(v, PrimeId(i as u16))).collect();
        sink.push(&coeff, &[m as u8, 0xff]);
    }
    let (stream, stats) = sink.finish_with_stats().unwrap();
    assert!(stats.spilled_runs > 0, "{stats:?}");
    // Each run holds at most 64 terms, so the spilled data is a small fraction of the input.
    assert!(stats.spilled_bytes < 400_000 * 56 / 10, "{stats:?}");
    let survivors: Vec<usize> = (0..64).filter(|&m| expected[m] != 0).collect();
    assert_eq!(stream.len(), survivors.len());
    for (rec, &m) in stream.iter().zip(&survivors) {
        assert_eq!(rec.mono, [m as u8, 0xff]);
        for (i, c) in rec.coeff.iter().enumerate() {
            assert_eq!(*c, Fp::from_i64(expected[m], PrimeId(i as u16)));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_terms_are_errors() {
    let p = PrimeId(0);
    let mut sink = SortingSink::<Fp>::new(2, &MemBudget::default(), &SpillDir::default());
    sink.push(&[Fp::from_i64(1, p)], b"a");
    assert!(matches!(
        sink.finish_with_stats(),
        Err(weyl_cas::CasError::WidthMismatch {
            expected: 2,
            got: 1
        })
    ));
    // One slot, two primes.
    let mut sink = SortingSink::<Fp>::new(1, &MemBudget::default(), &SpillDir::default());
    sink.push(&[Fp::from_i64(1, p)], b"a");
    sink.push(&[Fp::from_i64(1, PrimeId(1))], b"b");
    assert!(matches!(
        sink.finish_with_stats(),
        Err(weyl_cas::CasError::CoefficientContext { slot: 0 })
    ));
}
