//! Three-site physical representations of the closed MPO algebra.
use crate::fusion_diagram::{PRELUDE, Symbols};
use std::fmt::Write;
use weyl_symtft::CachedMpoCarrier;
use weyl_types::FusionCat;

pub(super) fn append(
    source: &mut String,
    category: &FusionCat,
    carrier: &CachedMpoCarrier,
) -> Result<(), String> {
    let data = &carrier.data;
    let n = data.simples();
    let mut symbols = Symbols::default();
    symbols
        .vertices
        .extend((0..n).flat_map(|a| (0..n).map(move |b| (a, b))));
    let metric = &carrier.metric;
    let base = symbols.value(metric.base.clone());
    source.push_str(PRELUDE.trim_start_matches("import Std\n"));
    source.push_str(include_str!("../../../lean/MpoCheck.lean"));
    source.push_str("\nset_option maxHeartbeats 12000000\nset_option maxRecDepth 16384\n");
    source.push_str("def metricPower : Nat → Nat → Nat → Nat\n");
    for ([a, b, c], p) in &metric.exponents {
        writeln!(source, "  | {a}, {b}, {c} => {p}").unwrap();
    }
    source.push_str("  | _, _, _ => 0\n");

    let mut defs = String::new();
    let mut sectors = vec![];
    for (i, sector) in carrier.sectors.iter().enumerate() {
        let mut ops = vec![];
        for op in sector {
            let mut edges = vec![];
            for (key, q) in op.entries_on(&[0, 1, 2]) {
                let (output, input): (Vec<_>, Vec<_>) = key.into_iter().unzip();
                edges.push(format!("⟨{input:?},{output:?},{}⟩", symbols.value(q)));
            }
            ops.push(format!("[{}]", edges.join(",")));
        }
        writeln!(
            defs,
            "def sector{i} : Array FusionDiagramCheck.Matrix := #[{}]",
            ops.join(",")
        )
        .unwrap();
        sectors.push(format!("sector{i}"));
    }
    symbols.tables(data, source)?;
    source.push_str(&defs);
    let pointed = matches!(category, FusionCat::Vec(_));
    let permutations = if pointed {
        source.push_str(
            "theorem actLaws : MpoCheck.LabelLaws table := by constructor <;> decide +kernel\n",
        );
        "actLaws.onPaths"
    } else {
        "trivial"
    };
    writeln!(
        source,
        "def physicalLoops : MpoCheck.Input {n} := ⟨{pointed},diagramTables,{base},metricPower,#[{}]⟩",
        sectors.join(",")
    )
    .unwrap();
    source.push_str("section\nset_option Elab.async false\ntheorem physicalSymbols : MpoCheck.linked table physicalLoops = true := by decide +kernel\n");
    let mut proofs = Vec::new();
    let blocks = if pointed { n * n } else { sectors.len() };
    for i in 0..blocks {
        writeln!(source,"theorem physicalBlock{i} : MpoCheck.atIndex table physicalLoops {i} = true := by decide +kernel").unwrap();
        proofs.push(format!("physicalBlock{i}"));
    }
    proofs.reverse();
    writeln!(source,"theorem physicalSectors : MpoCheck.Valid table physicalLoops := ⟨fusionRules,{permutations},physicalSymbols, ⟨{},trivial⟩⟩",proofs.join(",")).unwrap();
    source
        .push_str("end\ndef physicalImage := MpoCheck.image table physicalLoops physicalSectors\n");
    Ok(())
}
