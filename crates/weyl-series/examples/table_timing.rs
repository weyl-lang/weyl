//! Times the pCUT coefficient tables for a ΔQ set: `table_timing <max_order> <n>...`.
use std::time::Instant;
use weyl_series::compute_pcut_tables;

fn main() {
    let args: Vec<i32> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("integer"))
        .collect();
    let (order, set) = args
        .split_first()
        .expect("usage: table_timing <max_order> <n>...");
    for k in 1..=*order as u32 {
        let t0 = Instant::now();
        let tables = compute_pcut_tables(set, k);
        println!(
            "order {k}: {} sequences, {:?}",
            tables[k as usize].entries.len(),
            t0.elapsed()
        );
    }
}
