//! Compile a model of the source presentation in the target diagram. Lean
//! checks the assigned arrows' endpoints and all the source relations before
//! descending to equivalence classes. No source equation is a hypothesis.
use super::{Context, Diagram, attribute, family_type};
use std::fmt::Write as _;
use weyl_core::{
    CoreRealize, CoreTerm, CoreTheory, Obj,
    check::{expand_defs_in_term, map_obj, mapped_laws},
};

fn conjunction(laws: &[String]) -> String {
    if laws.is_empty() {
        "True".into()
    } else {
        laws.iter()
            .map(|l| format!("({l})"))
            .collect::<Vec<_>>()
            .join(" ∧\n    ")
    }
}

/// A concrete endomorphism algebra, with theorems in declaration order.
/// The logical representation into a diagram is shared by the two models.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Endomorphisms {
    Operator,
    Fusion,
}

impl Endomorphisms {
    fn one(self) -> &'static str {
        match self {
            Self::Operator => "(A.poly one)",
            Self::Fusion => "A.one",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Self::Operator => "(A.poly [])",
            Self::Fusion => "A.zero",
        }
    }

    fn scalar(self, k: &weyl_core::Coeff) -> Result<String, String> {
        Ok(match self {
            Self::Operator => format!("(A.poly {})", crate::operator::scalar(k)?),
            Self::Fusion => format!("(A.scalar {})", crate::operator::scalar_pair(k)?),
        })
    }

    fn model(self) -> &'static str {
        match self {
            Self::Operator => "RealizeCheck.Model",
            Self::Fusion => "FusionModel",
        }
    }
}

/// The strict fragment of the declared realization. A partial map is a map
/// from its listed subpresentation only. Every explicit source relation must
/// still close over the listed generators, including rules with parameters.
pub fn strict_functor(
    src: &CoreTheory,
    dst: &CoreTheory,
    real: &CoreRealize,
    i: usize,
    step: (&CoreTerm, &CoreTerm),
    operator_proofs: Option<(Endomorphisms, &[String])>,
) -> Result<(String, String), String> {
    generate(src, dst, real, i, Some(step), operator_proofs)
}

/// A standalone realization has no designated input. State descent and
/// uniqueness on every hom set of its presentation.
pub fn realization_functor(
    src: &CoreTheory,
    dst: &CoreTheory,
    real: &CoreRealize,
    i: usize,
    operator_proofs: Option<(Endomorphisms, &[String])>,
) -> Result<(String, String), String> {
    generate(src, dst, real, i, None, operator_proofs)
}

fn generate(
    src: &CoreTheory,
    dst: &CoreTheory,
    real: &CoreRealize,
    i: usize,
    step: Option<(&CoreTerm, &CoreTerm)>,
    operator_proofs: Option<(Endomorphisms, &[String])>,
) -> Result<(String, String), String> {
    let completed = real.completed(src, dst)?;
    let real = completed.as_ref();
    let mut source = Diagram {
        context: Context::Model,
        ..Default::default()
    };
    for name in real.obj_map.keys() {
        if !src.objects.contains(name) {
            return Err(format!("unknown source object {name}"));
        }
        source.word(&Obj::Named(name.clone()));
    }
    let mut partial = src.generators.keys().ne(real.gen_map.keys());
    for name in &src.objects {
        let object = Obj::Named(name.clone());
        if weyl_core::check::check_obj_declared(dst, &map_obj(real, &object)).is_ok() {
            source.word(&object);
        } else {
            partial = true;
        }
    }
    let mut gens = String::new();
    let mut dom = String::new();
    let mut cod = String::new();
    let mut metadata = Vec::new();
    for (j, name) in real.gen_map.keys().enumerate() {
        let g = src
            .generators
            .get(name)
            .ok_or_else(|| format!("unknown source generator {name}"))?;
        if &g.name != name {
            return Err(format!("mismatched generator declaration for {name}"));
        }
        weyl_core::check::typed_generator_image(dst, real, g).map_err(|e| e.message)?;
        let arity = g.index_params.len();
        if arity > 0
            && operator_proofs
                .is_some_and(|(_, proofs)| !proofs.iter().any(|n| n == "indexedSlots"))
        {
            return Err(format!(
                "operator family {name} requires a uniform representation"
            ));
        }
        if g.algebra.is_some() && operator_proofs.is_none() {
            return Err(format!(
                "generator {name} requires the operator presentation"
            ));
        }
        let generator = CoreTerm::generator(name.clone(), vec![]);
        source.atoms.insert(generator, j);
        let (binder, pat) = if arity == 0 {
            (String::new(), "")
        } else {
            (format!(" (i : {})", family_type(arity)), " _")
        };
        writeln!(gens, "  | g{j}{binder} -- {name:?}").unwrap();
        writeln!(dom, "    | .g{j}{pat} => {}", source.word(&g.dom)).unwrap();
        writeln!(cod, "    | .g{j}{pat} => {}", source.word(&g.cod)).unwrap();
        metadata.extend(g.attribute_laws(vec![]).map(|(_, l, r)| (l, r, arity)));
    }
    let mut laws = vec![];
    let mut equations = vec![];
    for (_, params, l, r) in src.exact_laws() {
        let bound = params.iter().map(|(p, _)| p.clone()).collect();
        let lhs = expand_defs_in_term(src, l, &bound, 0);
        let rhs = expand_defs_in_term(src, r, &bound, 0);
        laws.push(source.equation(src, params, &lhs, &rhs)?);
        equations.push((lhs, rhs, 0));
    }
    for (l, r, arity) in &metadata {
        laws.push(attribute(&mut source, src, l, r, *arity)?);
    }
    // Reify the actual step as a typed expression of the presentation.
    // Its class must be sent to the raw target term by *every* descending map.
    let input = if let Some((before, _)) = step {
        let ty = weyl_core::check_term(src, &Default::default(), before)
            .map_err(|e| e.message)?
            .ty;
        let Obj::Hom(a, b) = ty else {
            return Err("expected a diagram transport".into());
        };
        source.context = Context::Expression;
        let expr = source.term(src, before)?;
        format!(
            "def input : Presentation.Expr S {} {} := {expr}\n",
            source.word(&a),
            source.word(&b)
        )
    } else {
        String::new()
    };
    // A presentation with cups or caps also includes their typed partners.
    // The target must realize each by its own corresponding distinguished
    // arrow. Prove the source snake law before descending to the quotient.
    let rigid: Vec<_> = source
        .atoms
        .iter()
        .filter(|(t, _)| matches!(t, CoreTerm::Eval(_) | CoreTerm::Coeval(_)))
        .map(|(t, j)| (t.clone(), *j))
        .collect();
    if !rigid.is_empty() && operator_proofs.is_some() {
        return Err("a rigid operator representation is required".into());
    }
    source.context = Context::Model;
    for (term, j) in &rigid {
        let ty = weyl_core::check_term(src, &Default::default(), term)
            .map_err(|e| e.message)?
            .ty;
        let Obj::Hom(a, b) = ty else {
            return Err("rigid arrow has no endpoints".into());
        };
        writeln!(gens, "  | g{j} -- {term:?}").unwrap();
        writeln!(dom, "    | .g{j} => {}", source.word(&a)).unwrap();
        writeln!(cod, "    | .g{j} => {}", source.word(&b)).unwrap();
        if let CoreTerm::Eval(x) = term {
            let id = CoreTerm::Id(x.clone());
            let snake = CoreTerm::comp(
                CoreTerm::tensor(CoreTerm::Coeval(x.clone()), id.clone()),
                CoreTerm::tensor(id.clone(), term.clone()),
            );
            laws.push(source.equation(src, &[], &snake, &id)?);
            metadata.push((snake, id, 0));
        }
    }
    let mut target = Diagram {
        scalars: source.scalars.clone(),
        ..Default::default()
    };
    let mut obj = String::new();
    for (a, id) in &source.objects {
        let image = map_obj(real, a);
        weyl_core::check::check_obj_declared(dst, &image)?;
        writeln!(obj, "    | {id} => {} -- {a:?}", target.word(&image)).unwrap();
    }
    let mut arrows = String::new();
    let mut ns = if step.is_some() {
        format!("WeylCore.Audit.Step{i}")
    } else {
        let label: String = real
            .name
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect();
        format!("WeylCore.Audit.Realization{i}_{label}")
    };
    if partial {
        ns.push_str(".MappedSubpresentation");
    }
    let mut body = format!("namespace {ns}\nopen Presentation\n");
    writeln!(
        body,
        "-- Strict functor on the mapped generators of {:?} via {:?}",
        src.name, real.name
    )
    .unwrap();
    for (a, id) in &target.objects {
        writeln!(body, "-- target object {id} = {a:?}").unwrap();
    }
    for (k, id) in &target.scalars {
        writeln!(body, "-- scalar {id} = {k:?}").unwrap();
    }
    if gens.is_empty() {
        body.push_str("def S : Signature := ⟨Empty, Empty.elim, Empty.elim⟩\n");
        arrows.push_str("    | x => nomatch x\n");
    } else {
        writeln!(body,"inductive Generator where\n{gens}def S : Signature where\n  Gen := Generator\n  dom\n{dom}  cod\n{cod}").unwrap();
    }
    writeln!(
        body,
        "def laws (M : Presentation.Model S) : Prop :=\n    {}",
        conjunction(&laws)
    )
    .unwrap();
    body.push_str(&input);
    if let Some((algebra, proofs)) = operator_proofs {
        equations.extend(metadata);
        if src.generators.keys().ne(real.gen_map.keys()) || proofs.len() < equations.len() {
            return Err(
                "a complete operator generator map and all presentation equations are required"
                    .into(),
            );
        }
        let g = src
            .generators
            .values()
            .next()
            .ok_or("empty operator presentation")?;
        let object = map_obj(real, &g.dom).normalize_monoidal();
        if src.generators.values().any(|decl| {
            map_obj(real, &decl.dom).normalize_monoidal() != object
                || map_obj(real, &decl.cod).normalize_monoidal() != object
        }) {
            return Err("the operator presentation requires a common endomorphism object".into());
        }
        let w = target.word(&object);
        for (j, gen_decl) in src.generators.values().enumerate() {
            if gen_decl.index_params.is_empty() {
                writeln!(arrows, "    | .g{j} => R.repr (A.eval operatorImage{j})").unwrap();
            } else {
                writeln!(
                    arrows,
                    "    | .g{j} i => R.repr (A.eval (operatorFamily{j} i))"
                )
                .unwrap();
            }
        }
        let model = algebra.model();
        let one = algebra.one();
        let zero = algebra.zero();
        writeln!(
            body,
            r#"
structure Representation (A : {model}) (D : Diagram) (w : Word) where
  repr : A.A → D.Hom w w
  mapOne : repr {one} = D.ident w
  mapZero : repr {zero} = D.zero w w
  mapComp : ∀ x y, repr (A.mul x y) = D.comp (repr x) (repr y)
  mapAdd : ∀ x y, repr (A.add x y) = D.add (repr x) (repr y)
  mapAdj : ∀ x, repr (A.adj x) = D.adj (repr x)"#
        )
        .unwrap();
        let args = format!("(A : {model}) (D : Diagram) (R : Representation A D {w})");
        writeln!(body,"def image {args} : Presentation.Model S where\n  D := D\n  obj\n{obj}    | _ => []\n  gen\n{arrows}").unwrap();
        writeln!(
            body,
            "set_option linter.unusedSimpArgs false in\ntheorem functoriality {args}"
        )
        .unwrap();
        let mut simp = String::from("R.mapComp, R.mapAdd, R.mapAdj, R.mapOne, R.mapZero");
        for (k, n) in &source.scalars {
            let scalar = algebra.scalar(k)?;
            writeln!(
                body,
                "    (scale{n} : ∀ (x : D.Hom {w} {w}), D.comp (R.repr {scalar}) x = D.scale {n} x)"
            )
            .unwrap();
            write!(simp, ", scale{n}").unwrap();
        }
        let image = "(image A D R)";
        let functor = format!("StrictFunctor laws {image}");
        writeln!(body, "    : laws {image} ∧ Nonempty ({functor}) ∧").unwrap();
        if let Some((_, after)) = step {
            // Translate the raw substitution independently using the definitions
            // from the algebra certificate. Keep large operator images opaque.
            let mut actual = Diagram::default();
            for (j, value) in real.gen_map.values().enumerate() {
                actual.atoms.insert(value.clone(), j);
            }
            let raw = operator_value(&actual, algebra, after)?;
            let claim = format!("∀ F : {functor}, F.map (classOf laws input) = R.repr {raw}");
            writeln!(
                body,
                "      {claim} := by
  have transfer : {claim} := by
    intro F
    rw [F.onExpression]
    try simp only [{simp}]
    all_goals rfl
  suffices ok : laws {image} from ⟨ok, ⟨descend ok⟩, transfer⟩"
            )
            .unwrap();
        } else {
            writeln!(
                body,
                "      {} := by
  suffices ok : laws {image} from ⟨ok, ⟨descend ok⟩, fun F G _ _ x => F.unique G x⟩",
                uniqueness(&functor)
            )
            .unwrap();
        }
        let mut witnesses = vec![];
        for (j, ((l, r, arity), proof)) in equations.iter().zip(proofs).enumerate() {
            source.index_binder = *arity;
            let left = operator_value(&source, algebra, l)?;
            let right = operator_value(&source, algebra, r)?;
            let witness = match algebra {
                Endomorphisms::Operator if *arity > 0 => format!("indexedLaw{j} A i"),
                Endomorphisms::Operator => format!("A.sound {proof}"),
                Endomorphisms::Fusion => format!("{proof} A"),
            };
            let binder = if *arity == 0 {
                String::new()
            } else {
                format!(" (i : {})", family_type(*arity))
            };
            writeln!(
                body,
                "  have e{j}{binder} : R.repr {left} = R.repr {right} := congrArg R.repr ({witness})"
            )
            .unwrap();
            writeln!(body, "  try simp only [{simp}] at e{j}").unwrap();
            witnesses.push(format!("e{j}"));
        }
        match witnesses.len() {
            0 => body.push_str("  exact True.intro\n"),
            1 => body.push_str("  exact e0\n"),
            _ => writeln!(body, "  exact ⟨{}⟩", witnesses.join(", ")).unwrap(),
        }
        writeln!(body, "#print axioms functoriality\nend {ns}").unwrap();
        return Ok((body, format!("{ns}.functoriality")));
    }
    for (j, (name, t)) in real.gen_map.iter().enumerate() {
        let g = &src.generators[name];
        let arity = g.index_params.len();
        let image = expand_defs_in_term(dst, t, &Default::default(), 0);
        let pat = if arity == 0 {
            ""
        } else if dst.bare_image(t, arity).is_some() {
            " i"
        } else {
            " _"
        };
        target.index_binder = arity;
        writeln!(arrows, "    | .g{j}{pat} => {}", target.term(dst, &image)?).unwrap();
        target.index_binder = 0;
    }
    for (term, j) in rigid {
        let image = weyl_core::apply_realization_in_theory(Some(dst), real, &term);
        writeln!(arrows, "    | .g{j} => {}", target.term(dst, &image)?).unwrap();
    }
    let mut mapped = vec![];
    for law in mapped_laws(src, dst, real) {
        let law = law.map_err(|e| e.message)?;
        mapped.push(target.equation(dst, &law.params, &law.lhs, &law.rhs)?);
    }
    for (l, r, arity) in metadata {
        let map = |x| {
            let image = weyl_core::apply_realization_in_theory(Some(dst), real, x);
            expand_defs_in_term(dst, &image, &Default::default(), 0)
        };
        mapped.push(attribute(&mut target, dst, &map(&l), &map(&r), arity)?);
    }
    let raw = step
        .map(|(_, after)| {
            target.term(
                dst,
                &expand_defs_in_term(dst, after, &Default::default(), 0),
            )
        })
        .transpose()?;
    let lemmas = target.assumptions(dst)?;
    let args = format!("(D : Diagram)\n{}", target.binders);
    let vars = (0..target.atoms.len())
        .map(|n| format!(" f{n}"))
        .collect::<String>();
    writeln!(
        body,
        "def image {args}    : Presentation.Model S where\n  D := D\n  obj\n{obj}    | _ => []\n  gen\n{arrows}"
    )
    .unwrap();
    writeln!(
        body,
        "set_option linter.unusedSimpArgs false in\ntheorem functoriality {args}"
    )
    .unwrap();
    let simp = target.write_premises(&mut body, lemmas);
    let image = format!("(image D{vars})");
    let functor = format!("StrictFunctor laws {image}");
    let (claim, proof) = if let Some(raw) = raw {
        (
            format!("∀ F : {functor}, F.map (classOf laws input) = {raw}"),
            "fun F => F.onExpression input",
        )
    } else {
        (uniqueness(&functor), "fun F G _ _ x => F.unique G x")
    };
    writeln!(
        body,
        "    : laws {image} ∧ Nonempty ({functor}) ∧
      {claim} := by
  suffices ok : laws {image} from ⟨ok, ⟨descend ok⟩, {proof}⟩"
    )
    .unwrap();
    // `change` checks definitional equality against the actual source
    // equations applied to this object and generator map.
    writeln!(body, "  change {}", conjunction(&mapped)).unwrap();
    if laws.is_empty() {
        body.push_str("  exact True.intro\n");
    } else {
        target.sort_scalars(&mut body);
        writeln!(
            body,
            "  simp only [{simp}, and_self, true_and, and_true, implies_true]"
        )
        .unwrap();
    }
    writeln!(body, "#print axioms functoriality\nend {ns}").unwrap();
    Ok((body, format!("{ns}.functoriality")))
}

fn uniqueness(functor: &str) -> String {
    format!("∀ F G : {functor}, ∀ (a b : Word) (x : Presentation.Hom laws a b), F.map x = G.map x")
}

// Keep operator images opaque while deriving the presentation equations.
// Lean checks each `A.sound` result against this independently emitted tree.
fn operator_value(
    source: &Diagram,
    algebra: Endomorphisms,
    t: &CoreTerm,
) -> Result<String, String> {
    use CoreTerm::*;
    if let Some(i) = source.atoms.get(t) {
        return Ok(if source.index_binder > 0 {
            format!("(A.eval (operatorFamily{i} i))")
        } else {
            format!("(A.eval operatorImage{i})")
        });
    }
    if let Gen { name, indices } = t
        && !indices.is_empty()
        && let Some(i) = source.atoms.get(&CoreTerm::generator(name.clone(), vec![]))
    {
        return Ok(format!(
            "(A.eval (operatorFamily{i} {}))",
            super::index_tuple(indices)
        ));
    }
    let go = |a| operator_value(source, algebra, a);
    Ok(match t {
        Id(_) => algebra.one().into(),
        Zero { .. } => algebra.zero().into(),
        Comp(a, b) => format!("(A.mul {} {})", go(a)?, go(b)?),
        Add(a, b) => format!("(A.add {} {})", go(a)?, go(b)?),
        Adj(a) => format!("(A.adj {})", go(a)?),
        Scale { coeff, body } => format!("(A.mul {} {})", algebra.scalar(coeff)?, go(body)?),
        _ => return Err("source term outside the endomorphism presentation".into()),
    })
}
