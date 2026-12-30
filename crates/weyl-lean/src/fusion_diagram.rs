//! Export Core diagrams and their local F/R symbols. No evaluated matrix, basis or
//! normalization result is supplied to the Lean comb evaluator as evidence.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use weyl_core::{Carrier, CoreTerm, CoreTheory, Obj};
use weyl_num::{Cyclotomic, cyclotomic_polynomial};
use weyl_symtft::{coeff_to_cyclotomic, fusion_data, resolve_fusion_wires};
use weyl_topo::FusionData;

pub(super) const PRELUDE: &str = concat!(
    include_str!("../../../lean/ModularCheck.lean"),
    include_str!("../../../lean/FusionDiagramCheck.lean")
);

#[derive(Default)]
pub(super) struct Symbols {
    values: BTreeMap<Cyclotomic, usize>,
    pub(super) vertices: BTreeSet<(usize, usize)>,
    braids: BTreeSet<(usize, usize)>,
}

impl Symbols {
    pub(super) fn value(&mut self, q: Cyclotomic) -> String {
        let next = self.values.len();
        let i = self.values.entry(q).or_insert(next);
        format!("diagramQ{i}")
    }

    fn expr(
        &mut self,
        theory: &CoreTheory,
        data: &FusionData,
        term: &CoreTerm,
        depth: usize,
    ) -> Result<String, String> {
        if depth > 64 {
            return Err("fusion diagram exceeds nesting limit".into());
        }
        let wires = |o: &Obj| {
            resolve_fusion_wires(data, o).ok_or_else(|| format!("unknown fusion wires {o:?}"))
        };
        let word = |o: &Obj| {
            Ok::<_, String>(
                wires(o)?
                    .into_iter()
                    .filter(|&a| a != 0)
                    .collect::<Vec<_>>(),
            )
        };
        let mut sub = |x| self.expr(theory, data, x, depth + 1);
        Ok(match term {
            CoreTerm::Id(o) => format!("(.id {:?})", word(o)?),
            CoreTerm::Zero { dom, cod } => format!("(.zero {:?} {:?})", word(dom)?, word(cod)?),
            CoreTerm::Gen { indices, .. } if !indices.is_empty() => {
                return Err("indexed fusion vertex".into());
            }
            CoreTerm::Var(name) | CoreTerm::Gen { name, .. } => {
                if let Some(def) = theory.defs.get(name) {
                    return sub(def);
                }
                let decl = theory
                    .generators
                    .get(name)
                    .ok_or_else(|| format!("missing fusion vertex {name}"))?;
                let (a, b, c, split) =
                    match (wires(&decl.dom)?.as_slice(), wires(&decl.cod)?.as_slice()) {
                        (&[a, b], &[c]) => (a, b, c, false),
                        (&[c], &[a, b]) => (a, b, c, true),
                        _ => {
                            return Err(format!(
                                "expected a fusion or splitting vertex for {name}"
                            ));
                        }
                    };
                if data.multiplicity(a, b, c) != 1 {
                    return Err(format!("no unique fusion channel for {name}"));
                }
                self.vertices.insert((a, b));
                format!("(.vertex {a} {b} {c} {split})")
            }
            CoreTerm::Braid {
                left,
                right,
                inverse,
            } => {
                let (&[a], &[b]) = (wires(left)?.as_slice(), wires(right)?.as_slice()) else {
                    return Err("braiding requires simple objects".into());
                };
                if !data.is_braided() {
                    return Err("category has no braiding".into());
                }
                self.vertices.extend([(a, b), (b, a)]);
                self.braids.extend([(a, b), (b, a)]);
                format!("(.cross {a} {b} {inverse})")
            }
            CoreTerm::Adj(x) => format!("(.adj {})", sub(x)?),
            CoreTerm::Comp(x, y) => format!("(.comp {} {})", sub(x)?, sub(y)?),
            CoreTerm::Tensor(x, y) => format!("(.tensor {} {})", sub(x)?, sub(y)?),
            CoreTerm::Add(x, y) => format!("(.add {} {})", sub(x)?, sub(y)?),
            CoreTerm::Scale { coeff, body } => {
                let x = sub(body)?;
                let q = coeff_to_cyclotomic(coeff, data.n)
                    .ok_or("non-cyclotomic diagram coefficient")?;
                format!("(.scale {} {x})", self.value(q))
            }
            _ => return Err("unsupported fusion diagram".into()),
        })
    }

    pub(super) fn tables(mut self, data: &FusionData, out: &mut String) -> Result<(), String> {
        let n = data.n;
        let r = data.simples();
        let phi = cyclotomic_polynomial(n);
        let mut product = String::from("def diagramProduct : Nat → Nat → List Nat\n");
        for a in 0..r {
            for b in 0..r {
                writeln!(product, "  | {a}, {b} => {:?}", data.product(a, b)).unwrap();
                // Coherence also constrains channels absent from the input expression.
                self.vertices.insert((a, b));
                if data.is_braided() {
                    self.braids.insert((a, b));
                }
            }
        }
        let mut moves =
            String::from("def diagramMoves : Nat → Nat → Nat → List FusionDiagramCheck.Move\n");
        for (a, b) in std::mem::take(&mut self.vertices) {
            for l in 0..r {
                let mut rows = vec![];
                for d in 0..r {
                    let (left, right) = data.channels(l, a, b, d);
                    for x in left {
                        for &y in &right {
                            let f = data.f(l, a, b, d, x, y);
                            let g = data.f_inverse(l, a, b, d, y, x);
                            if !f.is_zero() || !g.is_zero() {
                                rows.push(format!(
                                    "⟨{},{d},{},{},{}⟩",
                                    x.0,
                                    y.0,
                                    self.value(f),
                                    self.value(g)
                                ));
                            }
                        }
                    }
                }
                writeln!(moves, "  | {l}, {a}, {b} => [{}]", rows.join(",")).unwrap();
            }
        }
        let mut braid = String::from(
            "def diagramBraid : Nat → Nat → Nat → Option (FusionDiagramCheck.Q × FusionDiagramCheck.Q)\n",
        );
        for (a, b) in std::mem::take(&mut self.braids) {
            for &c in data.product(a, b) {
                let f = data.r(a, b, c, 0, 0).map_err(|e| e.to_string())?;
                let g = f.inv().ok_or("singular R symbol")?;
                writeln!(
                    braid,
                    "  | {a}, {b}, {c} => some ({},{})",
                    self.value(f),
                    self.value(g)
                )
                .unwrap();
            }
        }
        for (q, i) in self.values {
            let (den, num) = crate::modular::fraction(n, &q)?;
            writeln!(
                out,
                "def diagramQ{i} : FusionDiagramCheck.Q := ⟨{num},{den}⟩"
            )
            .unwrap();
        }
        writeln!(
            out,
            "{product}  | _, _ => []\n{moves}  | _, _, _ => []\n{braid}  | _, _, _ => none"
        )
        .unwrap();
        writeln!(out,"def diagramTables : FusionDiagramCheck.Tables := ⟨{:?},{n},{r},diagramProduct,diagramMoves,diagramBraid⟩",&phi[..phi.len()-1]).unwrap();
        Ok(())
    }
}

pub(crate) fn trace_source(
    theory: &CoreTheory,
    terms: &[&CoreTerm],
) -> Result<(String, Vec<String>), String> {
    let Some(Carrier::Fusion(category)) = &theory.carrier else {
        return Err("no fusion category for diagram".into());
    };
    let data = fusion_data(category)?;
    if data.has_multiplicities() {
        return Err("fusion diagram needs explicit multiplicity indices".into());
    }
    let mut symbols = Symbols::default();
    let mut defs = String::new();
    let mut names = vec![];
    for (i, t) in terms.iter().enumerate() {
        let expr = symbols.expr(theory, &data, t, 0)?;
        writeln!(
            defs,
            "def diagramTerm{i} : FusionDiagramCheck.Expr := {expr}"
        )
        .unwrap();
        if i > 0 {
            let name = format!("fusionDiagramStep_{i}");
            let j = i - 1;
            writeln!(defs,
                "theorem {name} : FusionDiagramCheck.Equivalent diagramTables diagramTerm{j} diagramTerm{i} :=\n  FusionDiagramCheck.sound _ _ _ (by decide +kernel)\n#print axioms {name}"
            ).unwrap();
            names.push(name);
        }
    }
    let mut out = String::from(PRELUDE);
    out.push_str("\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n");
    symbols.tables(&data, &mut out)?;
    out.push_str(&defs);
    Ok((out, names))
}
