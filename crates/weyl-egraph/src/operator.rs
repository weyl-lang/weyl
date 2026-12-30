//! Translate the explicit and implicit operator laws of a checked Core realization. Rust sends
//! raw target expressions and generator metadata. Lean multiplies the words and
//! checks the relations independently of the Rust canonical carrier.

mod indexed;
use crate::trace::decide;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use weyl_canonical::PauliAxis;
use weyl_core::{
    Coeff, CoreModule, CoreRealize, CoreTerm, CoreTheory, DerivationTrace, GenAlgebra, IndexArg,
    Obj, TypeEnv, apply_realization_in_theory, check_term,
};

type Modes = BTreeMap<(String, Vec<IndexArg>), usize>;

fn atom(alg: &GenAlgebra, indices: &[IndexArg], modes: &mut Modes) -> (&'static str, usize) {
    let (family, kind) = role(alg);
    let next = modes.len();
    (
        kind,
        *modes
            .entry((family.to_string(), indices.to_vec()))
            .or_insert(next),
    )
}

fn role(alg: &GenAlgebra) -> (&str, &'static str) {
    match alg {
        GenAlgebra::Pauli { family, axis } => (
            family,
            match axis {
                PauliAxis::X => "x",
                PauliAxis::Y => "y",
                PauliAxis::Z => "z",
            },
        ),
        GenAlgebra::Majorana { family } => (family, "majorana"),
        GenAlgebra::Fermion { family, dagger } => {
            (family, if *dagger { "create" } else { "destroy" })
        }
        GenAlgebra::MpoLoop { .. } => unreachable!("MPO has separate fusion obligations"),
    }
}

fn scalar_parts(coeff: &Coeff) -> Result<(String, String), String> {
    let Coeff::CRat(c) = coeff else {
        return Err("symbolic coefficient in an operator image".into());
    };
    let rat = |x: &weyl_num::Rational| format!("Rat.divInt ({}) {}", x.numer(), x.denom());
    Ok((rat(&c.re), rat(&c.im)))
}

/// A Gaussian rational for the pair-valued fusion coefficient type.
pub fn scalar_pair(coeff: &Coeff) -> Result<String, String> {
    let (r, i) = scalar_parts(coeff)?;
    Ok(format!("({r}, {i})"))
}

pub(crate) fn scalar(coeff: &Coeff) -> Result<String, String> {
    let (r, i) = scalar_parts(coeff)?;
    Ok(format!("(scalar ({r}) ({i}))"))
}

fn expression(
    dst: &CoreTheory,
    t: &CoreTerm,
    modes: &mut Modes,
    stack: &mut BTreeSet<String>,
) -> Result<String, String> {
    use CoreTerm::*;
    Ok(match t {
        Id(_) => "(.leaf one)".into(),
        Zero { .. } => "(.leaf [])".into(),
        Scalar(c) => format!("(.leaf {})", scalar(c)?),
        Gen { name, indices } => {
            let g = dst
                .generators
                .get(name)
                .ok_or_else(|| format!("unknown generator {name}"))?;
            let alg = g
                .algebra
                .as_ref()
                .filter(|a| !matches!(a, GenAlgebra::MpoLoop { .. }))
                .ok_or_else(|| format!("no operator algebra for target generator {name}"))?;
            if g.index_params.len() != indices.len()
                || !indices.iter().all(|i| matches!(i, IndexArg::Int(_)))
            {
                return Err(format!("unresolved target indices for {name}"));
            }
            let (kind, slot) = atom(alg, indices, modes);
            format!("(.leaf (op .{kind} {slot}))")
        }
        Var(v) if !dst.defs.contains_key(v) && dst.generators.contains_key(v) => {
            return expression(dst, &CoreTerm::generator(v.clone(), vec![]), modes, stack);
        }
        Var(v) => {
            let body = dst
                .defs
                .get(v)
                .ok_or_else(|| format!("unknown image {v}"))?;
            if !stack.insert(v.to_string()) {
                return Err(format!("recursive definition {v}"));
            }
            let e = expression(dst, body, modes, stack)?;
            stack.remove(v.as_str());
            return Ok(e);
        }
        Add(p, q) | Comp(p, q) => {
            let a = expression(dst, p, modes, stack)?;
            let b = expression(dst, q, modes, stack)?;
            if matches!(t, Add(..)) {
                format!("(.sum {a} {b})")
            } else {
                format!("(.prod {a} {b})")
            }
        }
        Scale { coeff, body } => {
            let a = expression(dst, body, modes, stack)?;
            format!("(.prod (.leaf {}) {a})", scalar(coeff)?)
        }
        Adj(p) => format!("(.star {})", expression(dst, p, modes, stack)?),
        _ => return Err(format!("unsupported operator image {t:?}")),
    })
}

fn operators(theory: &CoreTheory) -> impl Iterator<Item = (&weyl_core::GenDecl, &GenAlgebra)> {
    theory.generators.values().filter_map(|g| {
        let alg = g
            .algebra
            .as_ref()
            .filter(|alg| !matches!(alg, GenAlgebra::MpoLoop { .. }))?;
        Some((g, alg))
    })
}

/// Physical realizations need the source presentation's equations as well
/// as the implicit operator algebra laws. MPOs have separate fusion checks.
pub fn is_operator_realization(module: &CoreModule, real: &CoreRealize) -> bool {
    module.theories.get(&real.source_theory).is_some_and(|src| {
        operators(src).next().is_some()
            || ((src.exact_laws().next().is_some()
                || src.generators.values().any(|g| g.unitary || g.hermitian))
                && module.theories.get(&real.target_theory).is_some_and(|dst| {
                    if operators(dst).next().is_none() {
                        return false;
                    }
                    weyl_core::check::realization_targets(dst, real).is_none_or(|used| {
                        used.is_empty() || operators(dst).any(|(g, _)| used.contains(&g.name))
                    })
                }))
    })
}

/// Cheap offline discovery. Unsupported images remain obligations.
pub fn has_obligations(module: &CoreModule) -> bool {
    module
        .realizations()
        .any(|r| is_operator_realization(module, r))
}

enum Goal {
    Equation(String, String),
    Family,
    Implicit(String),
}

fn concrete_equality(source: &mut String, names: &mut Vec<String>, name: String, a: &str, b: &str) {
    writeln!(
        source,
        "theorem {name} : computationalBasis.eval {a} = computationalBasis.eval {b} :=
  computationalBasis.sound (k := operatorLimit) (a := {a}) (b := {b}) (by decide +kernel)
#print axioms {name}"
    )
    .unwrap();
    names.push(name);
}

fn obligations(
    module: &CoreModule,
    real: &CoreRealize,
    definitions: &mut String,
    modes: &mut Modes,
) -> Result<(Vec<(String, Goal)>, usize), String> {
    let src = module
        .theories
        .get(&real.source_theory)
        .ok_or("missing source theory")?;
    let dst = module
        .theories
        .get(&real.target_theory)
        .ok_or("missing target theory")?;
    let mut by_object: BTreeMap<Obj, Vec<_>> = BTreeMap::new();
    for (g, alg) in operators(src) {
        if !real.gen_map.contains_key(&g.name) {
            return Err(format!("unmapped operator generator {}", g.name));
        }
        by_object
            .entry(g.dom.normalize_monoidal())
            .or_default()
            .push((g, alg));
    }
    let mut goals = vec![];
    for law in weyl_core::check::mapped_laws(src, dst, real) {
        let law = law.map_err(|e| e.message)?;
        if !law.params.is_empty() {
            return Err(format!(
                "operator law {} requires quantified parameters",
                law.name
            ));
        }
        let a = expression(dst, &law.lhs, modes, &mut BTreeSet::new())?;
        let b = expression(dst, &law.rhs, modes, &mut BTreeSet::new())?;
        goals.push((law.name.to_string(), Goal::Equation(a, b)));
    }
    // A forwarded family is certified for arbitrary indices in one theorem.
    // A fixed image needs one closed operator decision.
    for (i, g) in src.generators.values().enumerate() {
        if !real.gen_map.contains_key(&g.name) {
            return Err(format!("unmapped generator {}", g.name));
        }
        if !g.index_params.is_empty()
            && let Some(image) = real.gen_map.get(&g.name)
            && let Some(target) = dst.bare_image(image, g.index_params.len())
            && target
                .algebra
                .as_ref()
                .is_some_and(|a| !matches!(a, GenAlgebra::MpoLoop { .. }))
        {
            for (label, ..) in g.attribute_laws(vec![]) {
                goals.push((format!("{}_{label}", g.name), Goal::Family));
            }
            continue;
        }
        let gen_term =
            CoreTerm::generator(g.name.clone(), vec![IndexArg::Int(0); g.index_params.len()]);
        let image = apply_realization_in_theory(Some(dst), real, &gen_term);
        let a = expression(dst, &image, modes, &mut BTreeSet::new())?;
        writeln!(
            definitions,
            "def operatorImage{i} : RealizeCheck.Expr := {a}"
        )
        .unwrap();
        for (label, lhs, rhs) in g.attribute_equations(
            format!("operatorImage{i}"),
            |a| format!("(.star {a})"),
            |a, b| format!("(.prod {a} {b})"),
            |_| "(.leaf one)".into(),
        ) {
            goals.push((format!("{}_{label}", g.name), Goal::Equation(lhs, rhs)));
        }
    }
    if indexed::needed(module, real)
        && by_object.values().flatten().all(|(g, _)| {
            real.gen_map
                .get(&g.name)
                .and_then(|t| dst.bare_image(t, g.index_params.len()))
                .is_some()
        })
    {
        // The universal proof checks every list of sites. Do not also
        // enumerate finite instances of these same implicit relations.
        return Ok((goals, modes.len()));
    }
    let mut max_modes = modes.len();
    for group in by_object.values() {
        let mut targets = Modes::new();
        let mut sources = Modes::new();
        let mut images = vec![];
        // Core only forwards indices for a bare target generator of matching
        // arity. All other images are fixed. Collect the literal tuples in
        // fixed images first, since a forwarded index may coincide with one.
        let mut fixed = BTreeMap::new();
        for (g, _) in group {
            let Some(t) = real.gen_map.get(&g.name) else {
                continue;
            };
            if dst.bare_image(t, g.index_params.len()).is_some() {
                continue;
            }
            let value = expression(dst, t, &mut targets, &mut BTreeSet::new())?;
            fixed.insert(&g.name, value);
        }
        let literals: BTreeSet<_> = targets.keys().map(|(_, idx)| idx.clone()).collect();
        for (g, alg) in group {
            let arity = g.index_params.len();
            // Each law involves at most two independent index tuples (the
            // oriented XYZ product is at one site). Include both equality
            // patterns away from the literal sites, without a lattice cutoff.
            let cases = if arity == 0 {
                vec![vec![]]
            } else {
                let fresh = (0..)
                    .map(|i| vec![IndexArg::Int(i); arity])
                    .filter(|idx| !literals.contains(idx))
                    .take(2);
                literals
                    .iter()
                    .filter(|i| i.len() == arity)
                    .cloned()
                    .chain(fresh)
                    .collect()
            };
            for idx in cases {
                let (kind, slot) = atom(alg, &idx, &mut sources);
                let value = if let Some(value) = fixed.get(&g.name) {
                    value.clone()
                } else {
                    let t = CoreTerm::generator(g.name.clone(), idx);
                    let image = apply_realization_in_theory(Some(dst), real, &t);
                    expression(dst, &image, &mut targets, &mut BTreeSet::new())?
                };
                images.push(format!("⟨.{kind}, {slot}, {value}⟩"));
            }
        }
        max_modes = max_modes.max(targets.len());
        goals.push(("implicit".into(), Goal::Implicit(images.join(",\n  "))));
    }

    Ok((goals, max_modes.max(modes.len())))
}

fn prelude() -> String {
    let mut source = include_str!("../../../lean/RealizeCheck.lean").to_owned();
    source.push_str("\nopen RealizeCheck\nset_option maxHeartbeats 4000000\n");
    let limit = std::env::var("WEYL_LEAN_OPERATOR_TERMS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2048);
    source.push_str(&format!("def operatorLimit : Nat := {limit}\n"));
    source
}

/// Export every individual equality in the same target algebra used for realizations.
pub fn trace_source(
    theory: &CoreTheory,
    trace: &DerivationTrace,
) -> Result<(String, Vec<String>), String> {
    if theory.name != trace.theory {
        return Err("mismatched operator theory".into());
    }
    let terms = crate::trace::exact_terms(trace)?;
    let env = TypeEnv::default();
    let mut source = prelude();
    let mut names = vec![];
    let mut modes = Modes::new();
    let mut space = None;
    for (i, t) in terms.into_iter().enumerate() {
        let ty = check_term(theory, &env, t).map_err(|e| e.message)?.ty;
        if !matches!(&ty, Obj::Hom(dom, cod) if dom == cod)
            || space.as_ref().is_some_and(|s| s != &ty)
        {
            return Err("expected endomorphisms on a common object".into());
        }
        space = Some(ty);
        let value = expression(theory, t, &mut modes, &mut BTreeSet::new())?;
        writeln!(source, "def operatorTerm{i} : RealizeCheck.Expr := {value}").unwrap();
        if i > 0 {
            let name = format!("operatorStep_{i}");
            let j = i - 1;
            concrete_equality(
                &mut source,
                &mut names,
                name,
                &format!("operatorTerm{j}"),
                &format!("operatorTerm{i}"),
            );
        }
    }
    if names.is_empty() {
        return Err("no operator steps".into());
    }
    Ok((source, names))
}

/// Generate each decision once. The functor proof uses its general
/// interpretation, the standalone certificate also instantiates it on the
/// computational basis. Keep physical names out of the ordered law prefix.
fn certificates(
    module: &CoreModule,
    real: &CoreRealize,
    source: &mut String,
    physical: bool,
) -> Result<Vec<String>, String> {
    let completed = real.completed(
        module
            .theories
            .get(&real.source_theory)
            .ok_or("missing source theory")?,
        module
            .theories
            .get(&real.target_theory)
            .ok_or("missing target theory")?,
    )?;
    let real = completed.as_ref();
    let mut names = vec![];
    let mut concrete = vec![];
    let mut reserved = vec![];
    let mut modes = Modes::new();
    let (goal_list, max_modes) = obligations(module, real, source, &mut modes)
        .map_err(|e| format!("realize `{}`: {e}", real.name))?;
    let qubits = 3 * max_modes.max(1);
    for (label, goal) in goal_list {
        let i = names.len();
        let mut name = format!("realizeOperators_{i}_{}_{}", real.name, label);
        name.retain(|c| c.is_ascii_alphanumeric() || c == '_');
        let mut hilbert_name = format!("hilbertBridge_{i}_{}_{}", real.name, label);
        hilbert_name.retain(|c| c.is_ascii_alphanumeric() || c == '_');
        match goal {
            Goal::Family => {
                reserved.push(i);
                names.push(format!("indexedLaw{i}"));
            }
            Goal::Equation(l, r) => {
                let witness = if physical {
                    format!("relation{i}")
                } else {
                    name.clone()
                };
                writeln!(
                    source,
                    "def lhs{i} : RealizeCheck.Expr := {l}\ndef rhs{i} : RealizeCheck.Expr := {r}"
                )
                .unwrap();
                decide(
                    source,
                    &mut names,
                    witness.clone(),
                    &format!("same operatorLimit lhs{i} rhs{i}"),
                );
                if physical {
                    writeln!(
                        source,
                        "theorem {name} : computationalBasis.eval lhs{i} = computationalBasis.eval rhs{i} :=\n  computationalBasis.sound {witness}\n#print axioms {name}\ntheorem {hilbert_name} :\n    (WeylLib.RealizeBridge.hilbertModel {qubits}).eval (bridgeExpr lhs{i}) =\n      (WeylLib.RealizeBridge.hilbertModel {qubits}).eval (bridgeExpr rhs{i}) :=\n  hilbert_eq_of_computationalBasis (by decide +kernel) (by decide +kernel) {name}\n#print axioms {hilbert_name}"
                    )
                    .unwrap();
                    concrete.push(name);
                    concrete.push(hilbert_name);
                }
            }
            Goal::Implicit(images) => {
                writeln!(
                    source,
                    "def images{i} : List RealizeCheck.Image := [{images}]\ntheorem {name} : computationalBasis.realizes images{i} :=\n  computationalBasis.preserves_sound (limit := operatorLimit) (xs := images{i}) (by decide +kernel)\n#print axioms {name}"
                )
                .unwrap();
                if physical {
                    writeln!(
                        source,
                        "theorem {hilbert_name} :\n    ∀ e ∈ RealizeCheck.equations images{i},\n      (WeylLib.RealizeBridge.hilbertModel {qubits}).eval (bridgeExpr e.1) =\n        (WeylLib.RealizeBridge.hilbertModel {qubits}).eval (bridgeExpr e.2) :=\n  hilbert_realizes_of_computationalBasis (by decide +kernel) {name}\n#print axioms {hilbert_name}"
                    )
                    .unwrap();
                    concrete.push(hilbert_name);
                }
                names.push(name);
            }
        }
    }
    names.extend(concrete);
    if indexed::needed(module, real) {
        match indexed::families(module, real, &modes, &names, physical) {
            Ok((body, claims)) => {
                source.push_str(&body);
                names.extend(claims);
            }
            Err(reason) => {
                for i in reserved.into_iter().rev() {
                    names.remove(i);
                }
                writeln!(source, "-- Open family: {reason:?}").unwrap();
            }
        }
    }
    Ok(names)
}

/// All algebraic obligations for one transport step.
pub fn realization_source(
    module: &CoreModule,
    real: &CoreRealize,
) -> Result<(String, Vec<String>), String> {
    let mut source = prelude();
    source.push_str(crate::trace::PRELUDE);
    if indexed::needed(module, real) {
        source.push_str(indexed::PRELUDE);
    }
    let names = certificates(module, real, &mut source, false)?;
    Ok((source, names))
}

const HILBERT_BRIDGE_PRELUDE: &str = r#"
def bridgeTerm (t : RealizeCheck.Term) : WeylLib.RealizeBridge.PauliTerm :=
  ⟨t.x, t.z, t.re, t.im⟩

def unbridgeTerm (t : WeylLib.RealizeBridge.PauliTerm) : RealizeCheck.Term :=
  ⟨t.x, t.z, t.re, t.im⟩

def bridgePoly (p : RealizeCheck.Poly) : List WeylLib.RealizeBridge.PauliTerm :=
  p.map bridgeTerm

def unbridgePoly (p : List WeylLib.RealizeBridge.PauliTerm) : RealizeCheck.Poly :=
  p.map unbridgeTerm

def bridgeExpr : RealizeCheck.Expr → WeylLib.RealizeBridge.PauliExpr
  | .leaf v => .leaf (bridgePoly v)
  | .sum a b => .sum (bridgeExpr a) (bridgeExpr b)
  | .prod a b => .prod (bridgeExpr a) (bridgeExpr b)
  | .star a => .star (bridgeExpr a)

private theorem unbridge_bridgePoly (p : RealizeCheck.Poly) :
    unbridgePoly (bridgePoly p) = p := by
  induction p with
  | nil => rfl
  | cons t ts ih =>
    change unbridgeTerm (bridgeTerm t) :: unbridgePoly (bridgePoly ts) = t :: ts
    rw [ih]
    rfl

private theorem ketActPoly_eq_basis (p : List WeylLib.RealizeBridge.PauliTerm)
    (v : RealizeCheck.Basis.Ket) (n : Nat) :
    WeylLib.RealizeBridge.ketActPoly p v n =
      (RealizeCheck.Basis.poly (unbridgePoly p)).f.run v n := by
  induction p with
  | nil => rfl
  | cons t ts ih =>
    change WeylLib.RealizeBridge.ketAdd (WeylLib.RealizeBridge.ketActTerm t v n)
        (WeylLib.RealizeBridge.ketActPoly ts v n) =
      RealizeCheck.Basis.add ((RealizeCheck.Basis.atom (unbridgeTerm t)).f.run v)
        ((RealizeCheck.Basis.poly (unbridgePoly ts)).f.run v) n
    rw [ih]
    rfl

private theorem poly_unbridge_map_wordMul (a : WeylLib.RealizeBridge.PauliTerm)
    (q : List WeylLib.RealizeBridge.PauliTerm) :
    RealizeCheck.Basis.poly (unbridgePoly (q.map fun b => WeylLib.RealizeBridge.wordMul a b)) =
      RealizeCheck.Basis.prod (RealizeCheck.Basis.atom (unbridgeTerm a))
        (RealizeCheck.Basis.poly (unbridgePoly q)) := by
  induction q with
  | nil =>
    change RealizeCheck.Basis.null = RealizeCheck.Basis.prod _ RealizeCheck.Basis.null
    exact (RealizeCheck.Basis.prod_null _).symm
  | cons b rest ih =>
    change RealizeCheck.Basis.plus
        (RealizeCheck.Basis.atom (RealizeCheck.word (unbridgeTerm a) (unbridgeTerm b)))
        (RealizeCheck.Basis.poly (unbridgePoly (rest.map fun c => WeylLib.RealizeBridge.wordMul a c))) =
      RealizeCheck.Basis.prod (RealizeCheck.Basis.atom (unbridgeTerm a))
        (RealizeCheck.Basis.plus (RealizeCheck.Basis.atom (unbridgeTerm b))
          (RealizeCheck.Basis.poly (unbridgePoly rest)))
    rw [ih, RealizeCheck.Basis.atom_prod, RealizeCheck.Basis.prod_plus]

private theorem poly_unbridge_polyMul (p q : List WeylLib.RealizeBridge.PauliTerm) :
    RealizeCheck.Basis.poly (unbridgePoly (WeylLib.RealizeBridge.polyMul p q)) =
      RealizeCheck.Basis.prod (RealizeCheck.Basis.poly (unbridgePoly p))
        (RealizeCheck.Basis.poly (unbridgePoly q)) := by
  induction p with
  | nil =>
    change RealizeCheck.Basis.null = RealizeCheck.Basis.prod RealizeCheck.Basis.null _
    exact (RealizeCheck.Basis.null_prod _).symm
  | cons a rest ih =>
    unfold WeylLib.RealizeBridge.polyMul at ih ⊢
    rw [List.flatMap_cons, unbridgePoly, List.map_append]
    change RealizeCheck.Basis.poly
        (unbridgePoly (q.map fun b => WeylLib.RealizeBridge.wordMul a b) ++
          unbridgePoly (rest.flatMap fun x => q.map fun b => WeylLib.RealizeBridge.wordMul x b)) =
      RealizeCheck.Basis.prod
        (RealizeCheck.Basis.plus (RealizeCheck.Basis.atom (unbridgeTerm a))
          (RealizeCheck.Basis.poly (unbridgePoly rest)))
        (RealizeCheck.Basis.poly (unbridgePoly q))
    rw [RealizeCheck.Basis.poly_append, poly_unbridge_map_wordMul, ih,
      RealizeCheck.Basis.plus_prod]

private theorem unbridge_polyAdj (p : List WeylLib.RealizeBridge.PauliTerm) :
    unbridgePoly (WeylLib.RealizeBridge.polyAdj p) =
      RealizeCheck.adj (unbridgePoly p) := by
  induction p with
  | nil => rfl
  | cons a rest ih =>
    unfold unbridgePoly WeylLib.RealizeBridge.polyAdj RealizeCheck.adj at ih ⊢
    simp only [List.map_cons]
    exact congrArg (List.cons _) ih

private theorem basis_poly_unbridge_expand (e : RealizeCheck.Expr) :
    RealizeCheck.Basis.poly (unbridgePoly (bridgeExpr e).expand) =
      RealizeCheck.computationalBasis.eval e := by
  induction e with
  | leaf v =>
    change RealizeCheck.Basis.poly (unbridgePoly (bridgePoly v)) = RealizeCheck.Basis.poly v
    rw [unbridge_bridgePoly]
  | sum a b iha ihb =>
    change RealizeCheck.Basis.poly
        (unbridgePoly ((bridgeExpr a).expand ++ (bridgeExpr b).expand)) =
      RealizeCheck.Basis.plus (RealizeCheck.computationalBasis.eval a)
        (RealizeCheck.computationalBasis.eval b)
    rw [unbridgePoly, List.map_append]
    change RealizeCheck.Basis.poly
        (unbridgePoly (bridgeExpr a).expand ++ unbridgePoly (bridgeExpr b).expand) = _
    rw [RealizeCheck.Basis.poly_append, iha, ihb]
  | prod a b iha ihb =>
    change RealizeCheck.Basis.poly
        (unbridgePoly (WeylLib.RealizeBridge.polyMul (bridgeExpr a).expand (bridgeExpr b).expand)) =
      RealizeCheck.Basis.prod (RealizeCheck.computationalBasis.eval a)
        (RealizeCheck.computationalBasis.eval b)
    rw [poly_unbridge_polyMul, iha, ihb]
  | star a ih =>
    change RealizeCheck.Basis.poly
        (unbridgePoly (WeylLib.RealizeBridge.polyAdj (bridgeExpr a).expand)) =
      RealizeCheck.Basis.star (RealizeCheck.computationalBasis.eval a)
    rw [unbridge_polyAdj, RealizeCheck.Basis.poly_adj, ih]

theorem hilbert_eq_of_computationalBasis {N : Nat} {a b : RealizeCheck.Expr}
    (ha : (bridgeExpr a).inRangeBool N = true)
    (hb : (bridgeExpr b).inRangeBool N = true)
    (h : RealizeCheck.computationalBasis.eval a = RealizeCheck.computationalBasis.eval b) :
    (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr a) =
      (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr b) := by
  refine WeylLib.RealizeBridge.hilbertModel_sound ha hb fun r s => ?_
  rw [ketActPoly_eq_basis, ketActPoly_eq_basis, basis_poly_unbridge_expand,
    basis_poly_unbridge_expand, h]

theorem hilbert_realizes_of_computationalBasis {N : Nat} {xs : List RealizeCheck.Image}
    (hxs : ((RealizeCheck.equations xs).all fun e =>
      (bridgeExpr e.1).inRangeBool N && (bridgeExpr e.2).inRangeBool N) = true)
    (h : RealizeCheck.computationalBasis.realizes xs) :
    ∀ e ∈ RealizeCheck.equations xs,
      (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr e.1) =
        (WeylLib.RealizeBridge.hilbertModel N).eval (bridgeExpr e.2) := by
  intro e he
  have hr := (Bool.and_eq_true _ _).mp (List.all_eq_true.mp hxs e he)
  exact hilbert_eq_of_computationalBasis hr.1 hr.2 (h e he)
"#;

/// Keep physical equations and unresolved functor obligations separate.
pub fn standalone(
    module: &CoreModule,
    open: &mut Vec<String>,
) -> Result<(String, Vec<String>), String> {
    let base_prelude = prelude();
    let mut source = format!(
        "import Std\nimport WeylLib.RealizeBridge\n{}",
        base_prelude
            .strip_prefix("import Std\n")
            .unwrap_or(&base_prelude)
    );
    source.push_str(HILBERT_BRIDGE_PRELUDE);
    source.push_str(crate::trace::PRELUDE);
    if module
        .realizations()
        .any(|r| is_operator_realization(module, r) && indexed::needed(module, r))
    {
        source.push_str(indexed::PRELUDE);
    }
    let mut names = vec![];
    for (i, real) in module
        .realizations()
        .filter(|r| is_operator_realization(module, r))
        .enumerate()
    {
        writeln!(source, "namespace Operator{i}\nopen WeylCore").unwrap();
        let mut proofs = certificates(module, real, &mut source, true)?;
        match crate::trace::realization_functor(
            &module.theories[&real.source_theory],
            &module.theories[&real.target_theory],
            real,
            i,
            Some((crate::trace::Endomorphisms::Operator, &proofs)),
        ) {
            Ok((body, name)) => {
                source.push_str(&body);
                proofs.push(name);
            }
            Err(e) => open.push(format!("realize {}: {e}", real.name)),
        }
        names.extend(proofs.into_iter().map(|name| format!("Operator{i}.{name}")));
        writeln!(source, "end Operator{i}").unwrap();
    }
    Ok((source, names))
}

/// All standalone realizations into or out of operator presentations.
pub fn lean_source(module: &CoreModule) -> Result<(String, Vec<String>), String> {
    let mut open = vec![];
    let result = standalone(module, &mut open)?;
    if open.is_empty() {
        Ok(result)
    } else {
        Err(open.join("; "))
    }
}
