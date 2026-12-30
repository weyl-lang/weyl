//! A physical family is interpreted at every tuple, not just the sample
//! sites used by a finite decision. Explicit laws reserve low mode numbers.
use super::{Modes, role};
use crate::trace::family_type;
use std::{collections::BTreeMap, fmt::Write};
use weyl_canonical::PauliAxis::{X, Y, Z};
use weyl_core::{CoreModule, CoreRealize, GenAlgebra, IndexArg};

pub(super) const PRELUDE: &str = concat!(
    include_str!("../../../../lean/ModeEmbedding.lean"),
    "\n",
    include_str!("../../../../lean/IndexedOperators.lean"),
    "\n"
);

pub(super) fn needed(module: &CoreModule, real: &CoreRealize) -> bool {
    module
        .theories
        .get(&real.source_theory)
        .is_some_and(|src| src.generators.values().any(|g| !g.index_params.is_empty()))
}

fn tuple(arity: usize) -> String {
    let mut vars = vec![];
    let mut rest = "i".to_string();
    for _ in 1..arity {
        vars.push(format!("{rest}.1"));
        rest.push_str(".2");
    }
    if arity > 0 {
        vars.push(rest);
    }
    format!("[{}]", vars.join(", "))
}

pub(super) fn families(
    module: &CoreModule,
    real: &CoreRealize,
    modes: &Modes,
    proofs: &[String],
    physical: bool,
) -> Result<(String, Vec<String>), String> {
    let src = &module.theories[&real.source_theory];
    let dst = &module.theories[&real.target_theory];
    let mut order = vec![String::new(); modes.len()];
    for ((family, indices), &slot) in modes {
        let mut args = vec![];
        for i in indices {
            let IndexArg::Int(j) = i else {
                return Err("unresolved literal mode".into());
            };
            args.push(format!(".literal ({j})"));
        }
        order[slot] = format!("({:?}, [{}])", family.as_bytes(), args.join(", "));
    }
    let mut body = format!(
        "open WeylCore.Modes\ndef literalSites : List Site := [{}]\n",
        order.join(", ")
    );
    let mut variants = String::new();
    let mut source = String::new();
    let mut target = String::new();
    let mut rows = String::new();
    let mut kinds = String::new();
    // A proposed basis is only a witness. Lean checks its action on each
    // axis against the actual arrow image, including every shared site.
    let mut bases = BTreeMap::new();
    body.push_str("theorem indexedSlots {x y : Site} (h : mode literalSites x = mode literalSites y) : x = y := mode_inj _ h\n#print axioms indexedSlots\n");
    let mut names = vec!["indexedSlots".to_string()];
    let mut law = src.exact_laws().count();
    for (j, g) in src.generators.values().enumerate() {
        let arity = g.index_params.len();
        let image = real.gen_map.get(&g.name).ok_or("unmapped operator")?;
        let target_alg = dst
            .bare_image(image, arity)
            .and_then(|d| d.algebra.as_ref())
            .filter(|a| !matches!(a, GenAlgebra::MpoLoop { .. }));
        let dest = target_alg.map(role);
        let (binder, arg) = if arity == 0 {
            (String::new(), "")
        } else {
            (format!(" (i : {})", family_type(arity)), " i")
        };
        let coords = tuple(arity);
        let mut value = format!("operatorImage{j}");
        if arity > 0 {
            let rhs = if let Some((family, kind)) = dest {
                format!(
                    "(.leaf (op .{kind} (mode literalSites ({:?}, {coords}))))",
                    family.as_bytes()
                )
            } else {
                value.clone()
            };
            writeln!(
                body,
                "def operatorFamily{j}{binder} : RealizeCheck.Expr := {rhs}"
            )
            .unwrap();
            value = format!("(operatorFamily{j} i)");
        }
        for (_, lhs, rhs) in g.attribute_equations(
            format!("(A.eval {value})"),
            |a| format!("(A.adj {a})"),
            |a, b| format!("(A.mul {a} {b})"),
            |_| "(A.poly one)".into(),
        ) {
            if arity > 0 {
                let name = format!("indexedLaw{law}");
                writeln!(
                    body,
                    "theorem {name} (A : RealizeCheck.Model){binder} : {lhs} = {rhs} := by"
                )
                .unwrap();
                if let Some((family, kind)) = dest {
                    let slot = format!("(mode literalSites ({:?}, {coords}))", family.as_bytes());
                    writeln!(body, "  have h : Kind.{kind} ≠ .create ∧ Kind.{kind} ≠ .destroy := by constructor <;> intro e <;> cases e").unwrap();
                    writeln!(body, "  have herm := canonical_hermitian A .{kind} {slot} h\n  simp only [operatorFamily{j}, RealizeCheck.Model.eval, herm]\n  all_goals exact canonical_square A .{kind} {slot} h").unwrap();
                } else {
                    writeln!(body, "  exact A.sound {}", proofs[law]).unwrap();
                }
                writeln!(body, "#print axioms {name}").unwrap();
                if dest.is_none() {
                    names.push(name);
                }
            }
            law += 1;
        }
        let Some(alg) = &g.algebra else {
            continue;
        };
        if matches!(alg, GenAlgebra::MpoLoop { .. }) {
            return Err("mixed physical presentation".into());
        }
        let (family, kind) = role(alg);
        let Some(dst_alg) = target_alg else {
            return Err("indexed physical law requires an image at every site".into());
        };
        let (dst_family, dst_kind) = role(dst_alg);
        let (turn, exchange) = bases.entry((dst_family, arity)).or_insert(("keep", false));
        match (alg, dst_alg) {
            (GenAlgebra::Pauli { axis: a, .. }, GenAlgebra::Pauli { axis: b, .. }) => {
                *turn = match (a, b) {
                    (X, Y) | (Y, Z) | (Z, X) => "forward",
                    (X, Z) | (Y, X) | (Z, Y) => "backward",
                    _ => "keep",
                };
            }
            (GenAlgebra::Fermion { dagger: a, .. }, GenAlgebra::Fermion { dagger: b, .. }) => {
                *exchange = a != b
            }
            _ => {}
        }
        writeln!(variants, "  | g{j}{binder}").unwrap();
        let wildcard = if arity == 0 { "" } else { " _" };
        writeln!(kinds, "  | .g{j}{wildcard} => .{dst_kind}").unwrap();
        writeln!(
            source,
            "  | .g{j}{arg} => ({:?}, {coords})",
            family.as_bytes()
        )
        .unwrap();
        writeln!(
            target,
            "  | .g{j}{arg} => ({:?}, {coords})",
            dst_family.as_bytes()
        )
        .unwrap();
        writeln!(
            rows,
            "  | .g{j}{arg} => ⟨.{kind}, mode literalSites (project (.g{j}{arg})), {value}⟩"
        )
        .unwrap();
    }
    if !variants.is_empty() {
        writeln!(body, "inductive Port where\n{variants}def site : Port → Site\n{source}def project : Port → Site\n{target}def targetKind : Port → RealizeCheck.Kind\n{kinds}def row : Port → RealizeCheck.Image\n{rows}").unwrap();
        body.push_str("def basisAt (p : Site) : RealizeCheck.Indexed.SiteBasis :=\n");
        for ((family, arity), (turn, exchange)) in bases {
            writeln!(
                body,
                "  if p.1 == {:?} && p.2.length == {arity} then ⟨.{turn}, {exchange}⟩ else",
                family.as_bytes()
            )
            .unwrap();
        }
        body.push_str("  ⟨.keep, false⟩\n");
        body.push_str(
            r#"
-- Sites from disjoint factors act on independent tensor components.
def component (a : Port) : Nat :=
  if car (row a) then 2 else if (row a).kind == .majorana then 1 else 0

theorem slotIdentity (a b : Port) (same : component a = component b) :
    (row a).mode = (row b).mode ↔ site a = site b := by
  have h (p : Port) : (row p).mode = mode literalSites (project p) := by cases p <;> rfl
  rw [h, h, show ∀ x y, mode literalSites x = mode literalSites y ↔ x = y from
    fun _ _ => ⟨mode_inj _, congrArg _⟩]
  cases a <;> cases b <;> simp [component, car, row, RealizeCheck.Indexed.eqKind, site, project] at same ⊢
#print axioms slotIdentity

theorem axisOrientation (p : Port) :
    RealizeCheck.Indexed.axis (basisAt (project p)) (row p).kind = targetKind p := by
  cases p <;> rfl
#print axioms axisOrientation

theorem indexedRelations (M : RealizeCheck.Model) (xs : List Port) :
    M.realizes (xs.map row) := by
  let label (p : Port) := ((row p).kind, (row p).mode)
  let basis := RealizeCheck.Indexed.basisFor (mode literalSites) basisAt
  have eq : row = fun p => RealizeCheck.Indexed.row basis (label p).1 (label p).2 := by
    funext p
    have hp : (row p).mode = mode literalSites (project p) := by cases p <;> rfl
    dsimp only [RealizeCheck.Indexed.row, label, basis]
    rw [hp, RealizeCheck.Indexed.basisFor_apply indexedSlots, axisOrientation]
    cases p <;> rfl
  have proof := basis_realizes M basis (xs.map label)
  unfold RealizeCheck.Indexed.rows at proof
  rw [List.map_map] at proof
  rw [eq]
  exact proof
#print axioms indexedRelations

theorem physicalRelations (xs : List Port) :
    computationalBasis.realizes (xs.map row) := indexedRelations computationalBasis xs
#print axioms physicalRelations
"#,
        );
        names.extend([
            "slotIdentity".into(),
            "axisOrientation".into(),
            "indexedRelations".into(),
            "physicalRelations".into(),
        ]);
        if physical {
            body.push_str(
                r#"
theorem physicalRelations_hilbert (N : Nat) (xs : List Port)
    (hxs : ((RealizeCheck.equations (xs.map row)).all fun e =>
      (bridgeExpr e.1).inRangeBool N && (bridgeExpr e.2).inRangeBool N) = true) :
    ∀ e ∈ RealizeCheck.equations (xs.map row),
      (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr e.1) =
        (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr e.2) :=
  hilbert_realizes_of_computationalBasis hxs (physicalRelations xs)
#print axioms physicalRelations_hilbert
"#,
            );
            names.push("physicalRelations_hilbert".into());
        }
    }
    Ok((body, names))
}
