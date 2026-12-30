//! Serialize the actual Core loop expressions and fusion multiplicities.
//! Lean implements the algebra and certifies each equation on both sides of
//! a realization. There is no Rust-normalized expression in the proof.
use crate::lean::LeanProject;
use std::fmt::Write;

use weyl_core::{
    Carrier, CoreModule, CoreRealize, CoreTerm, CoreTheory, DerivationTrace, GenAlgebra, LeanCheck,
    Obj, TypeEnv,
    check::{expand_defs_in_term, is_mpo_realization, mapped_laws},
    check_term,
};
use weyl_egraph::{operator::scalar_pair, trace::exact_terms};
use weyl_symtft::{mpo_carrier, mpo_category};
use weyl_types::FusionCat;

struct Loops<'a> {
    theory: &'a CoreTheory,
    category: FusionCat,
    n: usize,
    source: String,
    names: Vec<String>,
    physical_names: Vec<String>,
}

impl<'a> Loops<'a> {
    fn new(theory: &'a CoreTheory, category: FusionCat) -> Result<Self, String> {
        let carrier = mpo_carrier(&category)?;
        let data = &carrier.data;
        let n = data.simples();
        let dual: Vec<_> = (0..n).map(|i| data.dual(i)).collect();
        let mut products = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let row: Vec<_> = (0..n)
                    .flat_map(|k| std::iter::repeat_n(k, data.multiplicity(i, j, k)))
                    .collect();
                products.push(row);
            }
        }
        let mut source = include_str!("../../../lean/FusionTrace.lean").to_owned();
        writeln!(
            source,
            r#"
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
def table : FusionCheck.Table {n} where
  unit := 0
  dual i := (#{dual:?} : Array (Fin {n}))[i.val]!
  out i j := (#{products:?} : Array (List (Fin {n})))[i.val * {n} + j.val]!
abbrev FusionModel := FusionCheck.Model table
theorem fusionRules : table.Valid := by constructor <;> decide +kernel
theorem distinctVacuum : (FusionCheck.regular table).one ≠ (FusionCheck.regular table).zero :=
  FusionCheck.nontrivial table"#
        )
        .unwrap();
        crate::mpo::append(&mut source, &category, &carrier)?;
        Ok(Self {
            theory,
            category,
            n,
            source,
            names: Vec::new(),
            physical_names: Vec::new(),
        })
    }

    fn expr(&self, t: &CoreTerm) -> Result<String, String> {
        use CoreTerm::*;
        Ok(match t {
            Id(_) => ".one".into(),
            Zero { .. } => ".zero".into(),
            Gen { indices, .. } if !indices.is_empty() => return Err("indexed MPO loop".into()),
            Gen { name, .. } | Var(name) => {
                let Some(GenAlgebra::MpoLoop {
                    category,
                    simple_index,
                }) = self
                    .theory
                    .generators
                    .get(name)
                    .and_then(|g| g.algebra.as_ref())
                else {
                    return Err(format!("generator {name} is not a closed MPO loop"));
                };
                if (*simple_index != 0 && *category != self.category) || *simple_index >= self.n {
                    return Err(format!("loop {name} does not belong to {}", self.category));
                }
                format!("(.loop {simple_index})")
            }
            Scalar(k) => format!("(.scalar {})", scalar_pair(k)?),
            Scale { coeff, body } => format!(
                "(.mul (.scalar {}) {})",
                scalar_pair(coeff)?,
                self.expr(body)?
            ),
            Comp(x, y) => format!("(.mul {} {})", self.expr(x)?, self.expr(y)?),
            Add(x, y) => format!("(.add {} {})", self.expr(x)?, self.expr(y)?),
            Adj(x) => format!("(.adj {})", self.expr(x)?),
            _ => return Err("not a linear combination or product of closed MPO loops".into()),
        })
    }

    fn encode(&self, term: &CoreTerm) -> Result<String, String> {
        self.expr(&expand_defs_in_term(
            self.theory,
            term,
            &Default::default(),
            0,
        ))
    }

    fn define(&mut self, name: &str, term: &CoreTerm) -> Result<(), String> {
        let expr = self.encode(term)?;
        writeln!(
            self.source,
            "def {name} : FusionCheck.Expr {} := {expr}",
            self.n
        )
        .unwrap();
        Ok(())
    }

    fn on_sectors(&mut self, lhs: &str, rhs: &str, proof: &str) {
        let name = format!("physicalEquality{}", self.physical_names.len());
        writeln!(self.source,
            "theorem {name} : physicalImage ((FusionCheck.regular table).eval {lhs}) = physicalImage ((FusionCheck.regular table).eval {rhs}) :=\n  congrArg physicalImage ({proof})"
        ).unwrap();
        self.physical_names.push(name);
    }

    fn law(&mut self, lhs: &str, rhs: &str) {
        let name = format!("fusionLaw{}", self.names.len());
        writeln!(self.source,
            "theorem {name} (A : FusionModel) : A.eval {lhs} = A.eval {rhs} :=\n  A.sound {lhs} {rhs} (by decide +kernel)"
        ).unwrap();
        self.on_sectors(lhs, rhs, &format!("{name} (FusionCheck.regular table)"));
        self.names.push(name);
    }

    fn finish(mut self) -> (String, Vec<String>) {
        // The strict functor consumes the presentation laws in order.
        self.names
            .extend(["fusionRules".to_string(), "distinctVacuum".to_string()]);
        self.names.push("physicalSectors".into());
        self.names.extend(self.physical_names);
        for name in &self.names {
            writeln!(self.source, "#print axioms {name}").unwrap();
        }
        (self.source, self.names)
    }
}

/// Include every exact law, then the declared dagger and unitary laws in
/// presentation order. The consumer checks these against the unexpanded map.
pub fn realization_source(
    module: &CoreModule,
    real: &CoreRealize,
) -> Result<(String, Vec<String>), String> {
    let lookup = |name: &str| {
        module
            .theories
            .get(name)
            .ok_or_else(|| format!("unknown theory {name}"))
    };
    let src = lookup(&real.source_theory)?;
    let dst = lookup(&real.target_theory)?;
    let completed = real.completed(src, dst)?;
    let real = completed.as_ref();
    if !is_mpo_realization(module, real) {
        return Err("expected a realization by closed MPO loops".into());
    }
    let category = mpo_category(dst, real.gen_map.values()).ok_or("incompatible MPO categories")?;
    let mut out = Loops::new(dst, category)?;
    for law in mapped_laws(src, dst, real) {
        let law = law.map_err(|e| e.message)?;
        if !law.params.is_empty() {
            return Err(format!("{} needs a parameterized fusion proof", law.name));
        }
        out.law(&out.encode(&law.lhs)?, &out.encode(&law.rhs)?);
    }
    for (i, g) in src.generators.values().enumerate() {
        let image = real
            .gen_map
            .get(&g.name)
            .ok_or_else(|| format!("unmapped generator {}", g.name))?;
        // The same closed loop in the same table retains its fusion rules.
        // Other algebra maps need a separate proof of their implicit laws.
        let same_loop = src.name == dst.name
            && matches!(g.algebra, Some(GenAlgebra::MpoLoop { .. }))
            && image == &CoreTerm::generator(g.name.clone(), vec![]);
        if !g.index_params.is_empty() || (g.algebra.is_some() && !same_loop) {
            return Err(format!("{} requires additional operator laws", g.name));
        }
        let id = format!("operatorImage{i}");
        out.define(&id, image)?;
        for (_, lhs, rhs) in g.attribute_equations(
            id,
            |a| format!("(.adj {a})"),
            |a, b| format!("(.mul {a} {b})"),
            |_| ".one".into(),
        ) {
            out.law(&lhs, &rhs);
        }
    }
    Ok(out.finish())
}

/// Every adjacent pair is checked on the original theory, including the
/// final result. Fusion diagrams with open legs have a separate evaluator.
pub fn trace_source(
    theory: &CoreTheory,
    trace: &DerivationTrace,
) -> Result<(String, Vec<String>), String> {
    if theory.name != trace.theory {
        return Err("mismatched fusion theory".into());
    }
    let terms = exact_terms(trace)?;
    terms_source(theory, &terms)
}

fn terms_source(theory: &CoreTheory, terms: &[&CoreTerm]) -> Result<(String, Vec<String>), String> {
    if terms.len() < 2 {
        return Err("no fusion steps".into());
    }
    let ty = |t| {
        check_term(theory, &TypeEnv::default(), t)
            .map(|value| value.ty.normalize_monoidal())
            .map_err(|e| e.message)
    };
    let common = ty(terms[0])?;
    let Obj::Hom(dom, cod) = &common else {
        return Err("expected a fusion morphism".into());
    };
    for &t in &terms[1..] {
        if ty(t)? != common {
            return Err("fusion morphism types disagree".into());
        }
    }
    if matches!(theory.carrier, Some(Carrier::Fusion(_)))
        && !terms.iter().any(|t| {
            let expanded = expand_defs_in_term(theory, t, &Default::default(), 0);
            expanded.generator_names().any(|name| {
                matches!(
                    theory.generators.get(name).and_then(|g| g.algebra.as_ref()),
                    Some(GenAlgebra::MpoLoop { .. })
                )
            })
        })
    {
        return crate::fusion_diagram::trace_source(theory, terms);
    }
    if dom != cod {
        return Err("loops must act on the same object".into());
    }
    let category =
        mpo_category(theory, terms.iter().copied()).ok_or("expected a common MPO category")?;
    let mut out = Loops::new(theory, category)?;
    for (i, t) in terms.iter().enumerate() {
        out.define(&format!("loopTerm{i}"), t)?;
        if i > 0 {
            let j = i - 1;
            writeln!(out.source, "theorem loopStep{i} : (FusionCheck.regular table).eval loopTerm{j} = (FusionCheck.regular table).eval loopTerm{i} :=\n  (FusionCheck.regular table).sound loopTerm{j} loopTerm{i} (by decide +kernel)").unwrap();
            out.on_sectors(
                &format!("loopTerm{j}"),
                &format!("loopTerm{i}"),
                &format!("loopStep{i}"),
            );
            out.names.push(format!("loopStep{i}"));
        }
    }
    Ok(out.finish())
}

/// A relation with morphism parameters is a presentation hypothesis. Closed
/// laws in a declared fusion category have an independent numerical meaning.
fn laws(module: &CoreModule) -> impl Iterator<Item = (String, &CoreTheory, [&CoreTerm; 2])> {
    module
        .theories
        .values()
        .filter(|th| matches!(th.carrier, Some(Carrier::Fusion(_))))
        .flat_map(|th| {
            th.closed_laws()
                .map(move |(name, _, lhs, rhs)| (format!("{}.{}", th.name, name), th, [lhs, rhs]))
        })
}

pub fn pending_laws(module: &CoreModule) -> Option<LeanCheck> {
    let check = LeanCheck::unchecked(laws(module).map(|(label, _, _)| label));
    (!check.open.is_empty()).then_some(check)
}

/// Each file is independent, so an unsupported term never suppresses the
/// other declarations or counts as a proof of the declaration itself.
pub fn export_laws(module: &CoreModule) -> impl Iterator<Item = String> + '_ {
    laws(module).map(|(label, th, terms)| match terms_source(th, &terms) {
        Ok((file, _)) => format!("-- Fusion law {label:?}\n{file}"),
        Err(e) => format!("-- Open fusion law {label:?}: {e:?}\n"),
    })
}

pub fn check_laws(project: &LeanProject, module: &CoreModule) -> Option<LeanCheck> {
    let mut check = LeanCheck {
        proved: Vec::new(),
        open: Vec::new(),
    };
    for (label, th, terms) in laws(module) {
        match terms_source(th, &terms).and_then(|(file, names)| project.certify(&file, &names)) {
            Ok(()) => check.proved.push(label),
            Err(e) => check.open.push(format!("{label}: {e}")),
        }
    }
    (!check.proved.is_empty() || !check.open.is_empty()).then_some(check)
}
