use crate::CheckOutput;
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_lean::translate::{group_source, header};
use weyl_num::Cyclotomic;
use weyl_topo::{ExactTensor, FusionData, MatrixUnitOp};

#[derive(Default)]
pub(crate) struct Data {
    source: String,
    count: usize,
    uses_groups: bool,
}
fn coeff(x: &Cyclotomic) -> String {
    let terms = x
        .coeffs()
        .iter()
        .map(|r| format!("({}, {})", r.numer(), r.denom()))
        .collect::<Vec<_>>();
    format!("[{}]", terms.join(", "))
}
impl Data {
    pub(crate) fn emit(&mut self, name: &str, body: &str) {
        let i = self.count;
        self.count += 1;
        writeln!(
            self.source,
            "namespace Object{i}\ndef label : String := {name:?}\n{body}\nend Object{i}\n"
        )
        .unwrap();
    }
    pub(crate) fn group(&mut self, name: &str, group: &FinGroup) {
        self.uses_groups = true;
        self.emit(name, &group_source(group));
    }
    fn entries(
        &mut self,
        name: &str,
        order: u32,
        shape: &str,
        entries: impl Iterator<Item = (Vec<usize>, String)>,
    ) {
        let rows = entries
            .map(|(key, v)| format!("({key:?}, {v})"))
            .collect::<Vec<_>>();
        self.emit(name,&format!("def conductor : Nat := {order}\n{shape}\ndef entries : List (List Nat × List (Int × Nat)) := [\n{}]",rows.join(",\n")));
    }
    pub(crate) fn tensor(&mut self, name: &str, t: &ExactTensor) {
        let legs = t
            .legs
            .iter()
            .map(|l| format!("({:?}, {}, \"{:?}\")", l.name, l.dim, l.role))
            .collect::<Vec<_>>();
        self.entries(
            name,
            t.n,
            &format!(
                "def legs : List (String × Nat × String) := [{}]",
                legs.join(", ")
            ),
            t.entries.iter().map(|(key, v)| (key.clone(), coeff(v))),
        );
    }
    pub(crate) fn operator(&mut self, name: &str, t: &MatrixUnitOp) {
        self.entries(
            name,
            t.order(),
            &format!(
                "def sites : List Nat := {:?}\ndef dimension : Nat := {}",
                t.sites(),
                t.dim()
            ),
            t.terms().iter().map(|(key, v)| {
                (
                    key.iter()
                        .flat_map(|&(i, j)| [i as usize, j as usize])
                        .collect(),
                    coeff(v),
                )
            }),
        );
    }
    pub(crate) fn fusion(&mut self, name: &str, f: &FusionData) {
        let mut rows = Vec::new();
        let mut fusion = Vec::new();
        let objects = 0..f.simples();
        for a in objects.clone() {
            for b in objects.clone() {
                for &c in f.product(a, b) {
                    fusion.push((a, b, c, f.multiplicity(a, b, c)));
                }
                for c in objects.clone() {
                    for d in objects.clone() {
                        let (left, right) = f.channels(a, b, c, d);
                        for &l in &left {
                            for &r in &right {
                                rows.push((
                                    vec![a, b, c, d, l.0, l.1, l.2, r.0, r.1, r.2],
                                    coeff(&f.f(a, b, c, d, l, r)),
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.entries(name,f.n,&format!("def objects : List String := {:?}\ndef fusion : List (Nat × Nat × Nat × Nat) := {fusion:?}",f.names),rows.into_iter());
    }
}

pub fn lean(checked: &CheckOutput) -> Result<String, String> {
    if checked.has_errors() {
        return Err("resolve the model diagnostics before exporting to Lean".into());
    }
    let mut data = Data::default();
    let hir = &checked.hir;
    if let Some(model) = &hir.tensor {
        crate::tensor_model::export(model, &mut data)?;
    }
    if let Some(model) = hir.string_net.as_ref().and_then(|s| s.hamiltonian.as_ref()) {
        let net = crate::string_net_model::category(&model.category, &model.f_symbols)?;
        data.fusion(&model.name, &net.category);
        let dims = net
            .dimensions
            .iter()
            .map(coeff)
            .collect::<Vec<_>>()
            .join(", ");
        data.emit(&model.name,&format!("def torus : Nat × Nat := ({},{})\ndef dimensions : List (List (Int × Nat)) := [{dims}]",model.circumference,model.height));
    }
    if let Some(model) = &hir.cohomology {
        for (name, g) in &model.groups {
            data.group(name, g);
        }
        for (name, (g, w)) in &model.cocycles {
            data.emit(name,&format!("{}\ndef degree : Nat := {}\ndef denominator : Nat := {}\ndef exponents : List Nat := {:?}",group_source(g),w.degree,w.den,w.values));
        }
        for (name, net) in &model.gauged_models {
            data.fusion(name, &net.category);
        }
    }
    let gauge = &checked.exact.gauge;
    if gauge.active {
        for name in &gauge.instances {
            data.group(
                name,
                &FinGroup::named(name).ok_or_else(|| format!("unknown group {name}"))?,
            );
        }
        for thm in &gauge.theorems {
            let s = gauge.lean_statement(thm)?;
            data.emit(
                &s.name,
                &format!("def statement {} : Prop := {}", s.binders, s.prop),
            );
        }
    }
    if data.count == 0 {
        return Err("the model has no finite instance data or gauge statement to export".into());
    }
    let imports = if gauge.active || hir.cohomology.is_some() || data.uses_groups {
        header(&data.source)
    } else {
        String::new()
    };
    Ok(format!(
        "{imports}namespace WeylModel\n{}end WeylModel\n",
        data.source
    ))
}
