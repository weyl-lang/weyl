use super::packed;
use weyl_num::Cyclotomic as C;
pub(super) fn encode(blocks: &[Vec<C>]) -> String {
    let mut offsets = Vec::new();
    let mut values = Vec::new();
    for block in blocks {
        offsets.push(values.len());
        values.extend(block.iter().map(crate::ribbon::value));
    }
    format!(
        "def entryOffsets := {}\ndef entryTable : Array Value := #[{}]",
        packed(&offsets),
        values.join(",")
    )
}

/// Separate reductions let the kernel release its cache between simple objects.
pub(super) fn acts(table: &str, rank: usize) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for i in 0..rank {
        writeln!(
            out,
            "theorem acts{i} : {table}.Acts phi {i} := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(
        out,
        "theorem acts : ∀ i, {table}.Acts phi i := by\n  intro i\n  fin_cases i"
    )
    .unwrap();
    for i in 0..rank {
        writeln!(out, "  · exact acts{i}").unwrap();
    }
    out
}
