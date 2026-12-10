//! Scale acceptance of the external-memory merge (DESIGN.md 6.5): 10^8 terms complete
//! within the 64 GiB design budget, a budget far below the input forces the spill path,
//! and both runs publish the same bytes whatever the sorting thread count.
//!
//! Ignored by default: it needs GiBs of memory and disk and minutes of time. The nightly
//! suite runs it through `--include-ignored`.
//!
//! - `WEYL_CAS_SCALE_TERMS` scales the input down (default `100000000`).
//! - `WEYL_CAS_SCALE_SPILL_DIR` chooses where runs are spilled (default: the cargo
//!   integration-test temp directory, else the system temp directory). It must be on a
//!   real disk: a tmpfs spill directory counts against memory.

use std::time::Instant;

use weyl_cas::{MemBudget, SortStats, SortingSink, SpillDir, TermSink};
use weyl_num::{DetRng, Fp, PrimeId};

const K: usize = 4;
const MONO_LEN: usize = 8;
/// Wire size of one input term: header, `K` coefficient words, the monomial, padding.
const RECORD_BYTES: u64 = 8 + 8 * K as u64 + MONO_LEN as u64;
const SEED: u64 = 0x5ca1e;
/// DESIGN.md 6.5: 10^8 terms within a 64 GB budget.
const DESIGN_BUDGET_BYTES: usize = 64 << 30;
const SPILL_THREADS: usize = 64;

struct Pass {
    stats: SortStats,
    /// Order-sensitive digest of the published stream.
    digest: u64,
}

fn scale_terms() -> u64 {
    match std::env::var("WEYL_CAS_SCALE_TERMS") {
        Ok(v) => v
            .parse()
            .expect("WEYL_CAS_SCALE_TERMS must be a term count"),
        Err(_) => 100_000_000,
    }
}

fn spill_dir() -> std::path::PathBuf {
    let base = std::env::var_os("WEYL_CAS_SCALE_SPILL_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("CARGO_TARGET_TMPDIR").map(std::path::PathBuf::from))
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!("weyl-cas-scale-{}", std::process::id()))
}

/// A sixteenth of the input, far below what the sorted runs need: they go to disk as soon
/// as the in-memory allowance is exceeded.
fn tight_budget(terms: u64) -> usize {
    (terms.saturating_mul(RECORD_BYTES) / 16).max(4 << 10) as usize
}

#[inline]
fn add_mod(a: u64, b: u64, m: u64) -> u64 {
    let s = a + b;
    if s >= m { s - m } else { s }
}

#[inline]
fn mix(h: u64, w: u64) -> u64 {
    let h = (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ (h >> 29)
}

/// Peak resident set size of this process, when the kernel reports it.
#[cfg(target_os = "linux")]
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb << 10)
}

#[cfg(not(target_os = "linux"))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

/// Normalize `terms` generated terms and check the published stream against the input.
fn run(terms: u64, budget: &MemBudget, spill: &SpillDir, threads: usize) -> Pass {
    let mut sink = SortingSink::<Fp>::new(K, budget, spill).with_threads(threads);
    let mut rng = DetRng::from_u64(SEED);
    let key_space = (terms / 2).max(1);
    let mut coeff = [Fp::zero_in(PrimeId(0)); K];
    // Per component (real, imaginary) and prime slot: the sum of every pushed coefficient.
    let mut sums = [[0u64; K]; 2];
    for _ in 0..terms {
        let w = rng.next_u64();
        let key = w % key_space;
        let v = ((w >> 32) % 7) as i64 - 3;
        let imaginary = w >> 63 == 1;
        for (slot, c) in coeff.iter_mut().enumerate() {
            *c = Fp::from_i64(v, PrimeId(slot as u16));
            let sum = &mut sums[imaginary as usize][slot];
            *sum = add_mod(*sum, c.v, c.modulus());
        }
        sink.push_flagged(&coeff, &key.to_be_bytes(), imaginary);
    }
    let (stream, stats) = sink.finish_streaming().expect("external-memory merge");
    if stats.runs > 1 {
        assert!(
            stream.is_disk_backed(),
            "the merged output must stay on disk"
        );
    }

    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut out_sums = [[0u64; K]; 2];
    let mut prev: Option<([u8; MONO_LEN], bool)> = None;
    let mut count = 0u64;
    for rec in stream {
        let rec = rec.expect("merged run record");
        assert_eq!(rec.coeff.len(), K);
        let mono: [u8; MONO_LEN] = rec.mono.as_slice().try_into().expect("8-byte monomial");
        let key = (mono, rec.is_imaginary());
        if let Some(p) = prev {
            assert!(p < key, "keys out of order at term {count}");
        }
        prev = Some(key);
        assert!(rec.coeff.iter().any(|c| c.v != 0), "zero term at {count}");
        digest = mix(digest, u64::from_be_bytes(mono));
        digest = mix(digest, key.1 as u64);
        for (slot, c) in rec.coeff.iter().enumerate() {
            let sum = &mut out_sums[key.1 as usize][slot];
            *sum = add_mod(*sum, c.v, c.modulus());
            digest = mix(digest, c.v);
        }
        count += 1;
    }
    assert_eq!(stats.terms_in, terms);
    assert_eq!(stats.terms_out, count);
    // Like terms are merged and zeros dropped, so the per-component coefficient sums are
    // those of the input: a dropped, duplicated or corrupted term changes them.
    assert_eq!(out_sums, sums, "coefficient sums differ from the input");
    Pass { stats, digest }
}

#[test]
#[ignore = "scale acceptance: 10^8 terms need GiBs of memory and disk and minutes"]
fn one_hundred_million_terms_merge_within_the_design_budget_and_replay() {
    let terms = scale_terms();
    let dir = spill_dir();
    let _ = std::fs::remove_dir_all(&dir);
    let spill = SpillDir {
        path: Some(dir.clone()),
    };

    // The design budget, one sorting thread: no run is spilled for lack of budget, so the
    // only files written are intermediate merge outputs and the merged run itself.
    let budget = MemBudget {
        max_bytes: DESIGN_BUDGET_BYTES,
    };
    let started = Instant::now();
    let in_budget = run(terms, &budget, &spill, 1);
    let elapsed = started.elapsed();
    assert!(
        in_budget.stats.spilled_runs <= in_budget.stats.merge_passes + 1,
        "{:?}",
        in_budget.stats
    );
    if let Some(peak) = peak_rss_bytes() {
        assert!(
            peak <= DESIGN_BUDGET_BYTES as u64,
            "peak RSS {peak} B exceeds the budget"
        );
    }
    eprintln!(
        "{terms} terms in budget: {:?}, {:.1} s end to end on one thread, peak RSS {:?}",
        in_budget.stats,
        elapsed.as_secs_f64(),
        peak_rss_bytes()
    );

    // A budget far below the input: runs spill, 64 sorting threads, the same bytes out.
    let tight = MemBudget {
        max_bytes: tight_budget(terms),
    };
    let spilled = run(terms, &tight, &spill, SPILL_THREADS);
    assert!(
        spilled.stats.spilled_runs > spilled.stats.merge_passes + 1,
        "{:?}",
        spilled.stats
    );
    assert_eq!(spilled.stats.terms_out, in_budget.stats.terms_out);
    assert_eq!(
        spilled.digest, in_budget.digest,
        "spilled output differs from the in-budget output"
    );
    eprintln!("{terms} terms spilled: {:?}", spilled.stats);

    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "spill files left behind"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
