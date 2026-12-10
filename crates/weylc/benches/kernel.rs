//! The three tracked performance figures: merge throughput of the term
//! stream kernel, generation time of the pCUT coefficient tables, and the time of one
//! Lanczos step in one sector of the ED oracle.
//!
//! `cargo run -p xtask -- bench-gate` runs these and fails on a regression of more than
//! 10 % against `benches/baseline.json`.

use std::collections::BTreeMap;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use smol_str::SmolStr;
use weyl_cas::{MemBudget, SpillDir, Stream, TermSink, VecTermSink, normalize_with};
use weyl_num::dd::Dd;
use weyl_num::{DetRng, Fp, PrimeId, Rational};
use weyl_oracle::ed::{BlockHamiltonian, LinOp, Momentum, MomentumBasis, Reference, Sector};
use weyl_oracle::micro::{MicroModel, Reduced};
use weyl_series::compute_pcut_tables;
use weylc::CompileSession;

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

/// 2²⁰ terms of four 63-bit residues over about 2¹⁷ distinct 12-byte monomials.
fn raw_stream() -> Stream<Fp> {
    let mut rng = DetRng::from_u64(0x5eed);
    let mut sink = VecTermSink::new(4);
    for _ in 0..1 << 20 {
        let id = rng.next_u64() % (1 << 17);
        let mut mono = [0u8; 12];
        mono[..8].copy_from_slice(&id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
        let v = rng.next_u64();
        let coeff: Vec<Fp> = (0..4).map(|i| Fp::new(v, PrimeId(i))).collect();
        sink.push(&coeff, &mono);
    }
    sink.finish()
}

fn merge_throughput(c: &mut Criterion) {
    let stream = raw_stream();
    let mut group = c.benchmark_group("merge");
    group.throughput(Throughput::Elements(stream.len() as u64));
    group.sample_size(10);
    // One core, runs of 16 MiB: sorting, in-run merging and the 5-way loser-tree merge.
    let budget = MemBudget {
        max_bytes: 32 << 20,
    };
    group.bench_function("normalize_1M_terms_single_core", |b| {
        b.iter_batched(
            || stream.clone(),
            |s| normalize_with(s, &budget, &SpillDir::default(), 1).unwrap(),
            BatchSize::LargeInput,
        )
    });
    group.finish();
}

fn pcut_tables(c: &mut Criterion) {
    let mut group = c.benchmark_group("pcut");
    group.sample_size(10);
    group.bench_function("tables_dq_2_order_8", |b| {
        b.iter(|| compute_pcut_tables(&[-2, 0, 2], 8))
    });
    group.finish();
}

fn lanczos_step(c: &mut Criterion) {
    let hir = CompileSession::from_source("toric_boundary.weyl", TORIC)
        .check()
        .hir;
    let (sir, _) = weyl_hir::lower_to_sir(&hir);
    let (l, w) = (10, 2);
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let at: BTreeMap<SmolStr, Rational> = [
        ("J", q(1, 1)),
        ("x", q(1, 10)),
        ("κ₁", q(1, 10)),
        ("κ₂", q(1, 10)),
        ("L", q(l, 1)),
        ("W", q(w, 1)),
    ]
    .into_iter()
    .map(|(n, v)| (SmolStr::new(n), v))
    .collect();
    let model = MicroModel::place(&sir, &hir.lattice, l as i32, w as i32).unwrap();
    let red = Reduced::new(&model, &at).unwrap();
    let sector = Sector::of(&red, &Reference::Vacuum, &at).unwrap();
    let perm = sector
        .translation(red.translation.as_ref().unwrap())
        .unwrap();
    let basis = MomentumBasis::new(&perm, l as usize, Momentum::Zero).unwrap();
    let h = BlockHamiltonian::<Dd>::new(&red, &sector, &basis, &at).unwrap();
    let v = basis.project(&sector.reference_state::<Dd>(&red).unwrap());

    let mut group = c.benchmark_group("lanczos");
    group.sample_size(20);
    // The matrix-vector product of one step, vacuum sector, momentum 0, double-double.
    group.bench_function("step_L10_W2_dd", |b| b.iter(|| h.apply(&v)));
    // Includes the two reorthogonalization passes and the host Ritz solve.
    group.bench_function("solve_L10_W2_dd", |b| {
        b.iter(|| {
            weyl_oracle::ed::lowest_eigenvalue(&h, v.clone(), None, &Default::default()).unwrap()
        })
    });
    group.finish();
}

criterion_group!(benches, merge_throughput, pcut_tables, lanczos_step);
criterion_main!(benches);
