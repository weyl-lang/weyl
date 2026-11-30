//! Stage A n ∈ {-2, 0, 2} 14th-order pCUT coefficient table generation and cache
//! byte-identity acceptance.

use weyl_num::Rational;
use weyl_series::{
    CoeffTable, PcutExpansion, cache_key, compute_pcut_tables, decode_cache, encode_cache,
    solve_flow_sequence,
};

#[test]
fn stage_a_order_14_table_generation_and_cache_roundtrip() {
    let t0 = std::time::Instant::now();
    let tables = compute_pcut_tables(&[-2, 0, 2], 14);
    let elapsed = t0.elapsed();
    assert_eq!(tables.len(), 15);
    let counts: Vec<usize> = tables.iter().map(CoeffTable::len).collect();
    eprintln!("order-14 tables computed in {elapsed:?}; entry counts = {counts:?}");
    for (k, t) in tables.iter().enumerate() {
        assert_eq!(t.order as usize, k);
        assert!(t.entries.windows(2).all(|w| w[0].0 < w[1].0));
        for (m, c) in &t.entries {
            assert_eq!(m.len(), k);
            assert_eq!(m.iter().map(|&x| x as i64).sum::<i64>(), 0);
            assert!(!c.is_zero());
        }
        if k >= 1 {
            assert!(!t.is_empty(), "order {k} table unexpectedly empty");
        }
    }

    // Spot-check random-ish order 6..=8 entries against the unpruned reference solver.
    for k in [6usize, 7, 8] {
        for (m, c) in tables[k].entries.iter().step_by(37).take(12) {
            assert_eq!(
                &solve_flow_sequence(m).limit_l_inf(),
                c,
                "mismatch at {m:?}"
            );
        }
    }
    // Known closed forms.
    assert_eq!(tables[2].get(&[-2, 2]), Rational::new_i64(-1, 2).unwrap());
    assert_eq!(tables[3].get(&[-2, 0, 2]), Rational::new_i64(1, 4).unwrap());

    // Cache bytes are canonical: encode → decode → encode is byte identical.
    let bytes = encode_cache(&[-2, 0, 2], &tables);
    let (dq, decoded) = decode_cache(&bytes).unwrap();
    assert_eq!(dq, vec![-2, 0, 2]);
    assert_eq!(decoded, tables);
    assert_eq!(encode_cache(&dq, &decoded), bytes);

    // Disk cache reread is byte identical.
    let dir = std::env::temp_dir().join(format!("weyl_pcut14_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let first = PcutExpansion::load_or_compute(&dir, &[-2, 0, 2], 14).unwrap();
    let on_disk = std::fs::read(dir.join(cache_key(&[-2, 0, 2], 14))).unwrap();
    assert_eq!(on_disk, bytes);
    let second = PcutExpansion::load_or_compute(&dir, &[-2, 0, 2], 14).unwrap();
    assert_eq!(second.tables(), first.tables());
    assert_eq!(second.encode(), on_disk);
    let _ = std::fs::remove_dir_all(&dir);

    // A-priori reconstruction bound for order 14, known before any cluster is expanded:
    // the common denominator D_14 clears every scaled coefficient, and the prime count K
    // makes the product exceed twice the numerator bound.
    let bound = first.prior_bound(14, 2, 1).unwrap();
    let scale = Rational::new_i64(1, 1 << 13).unwrap();
    for (_, c) in &first.tables()[14].entries {
        let scaled = c * &scale;
        assert_eq!((&bound.denominator % scaled.denom()).bits(), 0);
    }
    let (plan, bounds) = first.prime_plan(14, 2, 1).unwrap();
    assert_eq!(bounds.len(), 15);
    assert!(plan.len() >= 4);
    for b in &bounds {
        assert!(plan.modulus > (&b.numerator_bound << 1usize));
    }
    eprintln!(
        "order-14 prior bound: K = {} primes, D_14 has {} bits, N_14 has {} bits",
        plan.len(),
        bound.denominator.bits(),
        bound.numerator_bound.bits()
    );
}
