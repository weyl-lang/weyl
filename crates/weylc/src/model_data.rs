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
    if let Some(model) = hir.tensor() {
        crate::tensor_model::export(model, &mut data)?;
    }
    if let Some(net) = hir.string_net()
        && let Some(model) = &net.hamiltonian
    {
        let net = crate::string_net_model::category(&model.category, &model.f_symbols)?;
        data.fusion(&model.name, &net.category);
        let dims = net
            .dimensions
            .iter()
            .map(coeff)
            .collect::<Vec<_>>()
            .join(", ");
        data.emit(
            &model.name,
            &format!(
                "def torus : Nat × Nat := ({},{})\ndef dimensions : List (List (Int × Nat)) := [{dims}]",
                model.circumference, model.height
            ),
        );
    }
    if let Some(model) = hir.cohomology() {
        for (name, g) in &model.groups {
            data.group(name, g);
        }
        for (name, (g, w)) in &model.cocycles {
            data.emit(
                name,
                &format!(
                    "{}\ndef degree : Nat := {}\ndef denominator : Nat := {}\ndef exponents : List Nat := {:?}",
                    group_source(g),
                    w.degree,
                    w.den,
                    w.values
                ),
            );
        }
        for (name, net) in &model.gauged_models {
            data.fusion(name, &net.category);
        }
    }
    if let Some(gauge) = checked.exact.gauge() {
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
    let mut proofs = String::new();
    let mut proof_imports = std::collections::BTreeSet::new();
    // Each standalone file owns its prelude and theorem names. Isolate
    // them in separate namespaces and put the shared import at the top.
    let mut append = |name: &str, source: &str| {
        writeln!(proofs, "namespace {name}").unwrap();
        for line in source.lines() {
            if line.starts_with("import ") {
                proof_imports.insert(line.to_owned());
            } else {
                writeln!(proofs, "{line}").unwrap();
            }
        }
        writeln!(proofs, "end {name}").unwrap();
    };
    if let Some(gauge) = checked.exact.gauge() {
        let (claims, names, _) = crate::exact::gauge::certificate(gauge);
        if !names.is_empty() {
            append("GaugeClaims", &claims);
        }
    }
    if let Some(tensor) = checked.exact.tensor() {
        let coherence = tensor.categories.iter().map(|category| {
            weyl_lean::fusion::contraction_source(category.coherence(), category.n)
        });
        for (i, proof) in coherence
            .chain(tensor.contractions.files())
            .chain(tensor.obligations.files())
            .enumerate()
        {
            append(&format!("Tensor{i}"), &proof?.0);
        }
    }
    if hir.core.has_declared_items() {
        let findings = checked.checked_symtft()?;
        let traces = crate::driver::execute_core(&hir.core, findings)?;
        for (i, trace) in traces.iter().enumerate() {
            append(
                &format!("Trace{i}"),
                &checked.routes.export(&hir.core, trace)?,
            );
        }
        if weyl_lean::realize::has_obligations(&hir.core) {
            append(
                "Realizations",
                &weyl_lean::realize::lean_source(&hir.core)?.0,
            );
        }
        for (i, source) in weyl_lean::fusion_trace::export_laws(&hir.core).enumerate() {
            append(&format!("FusionLaw{i}"), &source);
        }
        let mut covered = vec![false; findings.reports.len()];
        for (i, instance) in findings.instances.iter().enumerate() {
            let claims = instance.claims.iter().map(|(_, c)| c).collect::<Vec<_>>();
            let files = match weyl_lean::modular::certificates(&instance.category, &claims) {
                Ok(files) => files,
                Err(weyl_lean::modular::Failure::NotRun(reason)) => {
                    append(
                        &format!("Bulk{i}"),
                        &format!("-- Open: bulk {:?} {reason:?}", instance.category.name),
                    );
                    continue;
                }
                Err(e) => return Err(format!("cannot export {}: {e:?}", instance.category.name)),
            };
            for &(index, _) in &instance.claims {
                *covered
                    .get_mut(index)
                    .ok_or("missing transform for exported claim")? = true;
            }
            for (j, file) in files.iter().enumerate() {
                let name = if j == 0 {
                    format!("Bulk{i}")
                } else {
                    format!("Bulk{i}Witness{j}")
                };
                append(&name, &file.source);
            }
        }
        // A transform with no modular witness must remain visible even when
        // other claims in the same model have standalone proofs.
        for (i, report) in findings.reports.iter().enumerate() {
            if !covered[i] {
                append(
                    &format!("Transform{i}"),
                    &format!(
                        "-- Open: transform {:?} {:?}",
                        report.transform, report.detail
                    ),
                );
            }
        }
    }
    if data.count == 0 && proofs.is_empty() {
        return Err(
            "the model has no finite instance data, gauge statement or Core proof to export".into(),
        );
    }
    let imports = if checked
        .exact
        .gauge()
        .is_some_and(|gauge| !gauge.theorems.is_empty())
    {
        header(&data.source)
    } else {
        // Finite groups only need Fintype, Group and matrix notation. Inferring
        // imports from arbitrary labels or tensor leg names loads unrelated modules.
        if data.uses_groups || hir.cohomology().is_some_and(|m| !m.cocycles.is_empty()) {
            proof_imports.insert("import WeylLib.Ribbon".into());
        }
        String::new()
    };
    if !proofs.is_empty() {
        proof_imports.insert("import Std".to_string());
    }
    let mut prelude = String::new();
    for line in proof_imports {
        if !imports.lines().any(|existing| existing == line) {
            writeln!(prelude, "{line}").unwrap();
        }
    }
    Ok(format!(
        "{prelude}{imports}namespace WeylModel\n{}{proofs}end WeylModel\n",
        data.source
    ))
}
