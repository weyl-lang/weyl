//! Export typed diagram equalities. No proof text or Lean identifiers are read from
//! the program. An exact user rule is a hypothesis of the presentation, never an axiom.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use weyl_core::{
    Coeff, CoreTerm, CoreTheory, DerivationTrace, FormatStyle, IndexArg, Obj, format_term,
};

mod functor;
pub use functor::{Endomorphisms, realization_functor, strict_functor};

pub const PRELUDE: &str = include_str!("../../../lean/CoreTrace.lean");

/// Append a Boolean goal evaluated by the kernel and register its axiom audit.
pub fn decide(source: &mut String, names: &mut Vec<String>, name: String, goal: &str) {
    writeln!(
        source,
        "theorem {name} : {goal} = true := by decide +kernel\n#print axioms {name}"
    )
    .unwrap();
    names.push(name);
}

fn intern<K: Ord>(table: &mut BTreeMap<K, usize>, key: K) -> usize {
    let n = table.len();
    *table.entry(key).or_insert(n)
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Context {
    #[default]
    Target,
    Model,
    Expression,
}

/// A family takes one tuple, whose arity is part of the Lean type.
pub(crate) fn family_type(arity: usize) -> String {
    std::iter::repeat_n("WeylCore.Index", arity)
        .collect::<Vec<_>>()
        .join(" × ")
}

fn index_tuple(indices: &[IndexArg]) -> String {
    let terms = indices
        .iter()
        .map(|i| match i {
            IndexArg::Int(n) => format!(".literal ({n})"),
            IndexArg::Name(n) => format!(".symbol {:?}", n.as_bytes()),
            IndexArg::Shift { base, delta } => format!(".shift {:?} ({delta})", base.as_bytes()),
        })
        .collect::<Vec<_>>();
    format!("({})", terms.join(", "))
}

#[derive(Default)]
struct Diagram {
    // Source laws range over all models of the presentation. In a target
    // context the generators instead become fixed Hom-valued binders.
    context: Context,
    // Only generated attribute laws and family definitions may use bare
    // indexed names, denoting the family applied at the bound tuple.
    index_binder: usize,
    objects: BTreeMap<Obj, usize>,
    scalars: BTreeMap<Coeff, usize>,
    atoms: BTreeMap<CoreTerm, usize>,
    binders: String,
    parameters: BTreeMap<String, usize>,
    env: weyl_core::TypeEnv,
    laws: Vec<String>,
}

impl Diagram {
    fn word(&mut self, obj: &Obj) -> String {
        format!(
            "{:?}",
            obj.tensor_factors()
                .into_iter()
                .map(|o| intern(&mut self.objects, o))
                .collect::<Vec<_>>()
        )
    }

    fn atom(&mut self, term: &CoreTerm, dom: &Obj, cod: &Obj) -> String {
        self.family(term, dom, cod, 0)
    }

    fn family(&mut self, term: &CoreTerm, dom: &Obj, cod: &Obj, arity: usize) -> String {
        let index = self.atoms.len();
        let id = intern(&mut self.atoms, term.clone());
        if id == index {
            let a = self.word(dom);
            let b = self.word(cod);
            let domain = if arity == 0 {
                String::new()
            } else {
                format!("{} → ", family_type(arity))
            };
            writeln!(
                self.binders,
                "    (f{id} : {domain}D.Hom {a} {b}) -- {:?}",
                format_term(term, FormatStyle::Ascii)
            )
            .unwrap();
        }
        format!("f{id}")
    }

    fn term(&mut self, th: &CoreTheory, term: &CoreTerm) -> Result<String, String> {
        use CoreTerm::*;
        let d = match self.context {
            Context::Target => "D",
            Context::Model => "M.D",
            Context::Expression => "Presentation.Expr",
        };
        Ok(match term {
            Gen { name, indices } => {
                let decl = th
                    .generators
                    .get(name)
                    .ok_or_else(|| format!("unknown generator {name}"))?;
                let arity = decl.index_params.len();
                let arg = if arity == 0 && indices.is_empty() {
                    String::new()
                } else if arity > 0 && indices.is_empty() && self.index_binder == arity {
                    " i".into()
                } else if indices.len() == arity {
                    format!(" {}", index_tuple(indices))
                } else {
                    return Err(format!("generator {name} expects {arity} indices"));
                };
                let key = CoreTerm::generator(name.clone(), vec![]);
                if self.context == Context::Target {
                    let f = self.family(&key, &decl.dom, &decl.cod, arity);
                    if arity == 0 { f } else { format!("({f}{arg})") }
                } else {
                    let id = self
                        .atoms
                        .get(&key)
                        .ok_or_else(|| format!("source generator {term:?} has no image"))?;
                    let gen_expr = if arity == 0 {
                        format!(".g{id}")
                    } else {
                        format!("(.g{id}{arg})")
                    };
                    if self.context == Context::Expression {
                        format!("(Presentation.Expr.gen (S := S) {gen_expr})")
                    } else {
                        format!("(M.gen {gen_expr})")
                    }
                }
            }
            Var(x)
                if self.context != Context::Target && !self.parameters.contains_key(x.as_str()) =>
            {
                return Err(format!("unexpanded source definition {x}"));
            }
            Eval(a) | Coeval(a) if self.context != Context::Target => {
                // The pair of rigid arrows is part of the signature. A single
                // occurrence of either one also brings in the snake equation.
                intern(&mut self.atoms, Eval(a.clone()));
                intern(&mut self.atoms, Coeval(a.clone()));
                let id = self.atoms[term];
                if self.context == Context::Expression {
                    format!("(Presentation.Expr.gen (S := S) .g{id})")
                } else {
                    format!("(M.gen .g{id})")
                }
            }
            // Keep a checked local definition opaque for purely diagrammatic
            // steps. Expanding a lattice operator here can be exponential.
            Var(x) if !self.parameters.contains_key(x.as_str()) && th.defs.contains_key(x) => {
                let ty = weyl_core::check_term(th, &weyl_core::TypeEnv::default(), term)
                    .map_err(|e| e.message)?
                    .ty;
                let Obj::Hom(dom, cod) = ty else {
                    return Err(format!("expected a morphism definition for {x}"));
                };
                self.atom(term, &dom, &cod)
            }
            Var(x) => {
                let id = self
                    .parameters
                    .get(x.as_str())
                    .ok_or_else(|| format!("unbound variable {x}"))?;
                format!("p{id}")
            }
            Id(a) if self.context == Context::Expression => {
                format!("({d}.ident (S := S) {})", self.word(a))
            }
            Zero { dom, cod } if self.context == Context::Expression => {
                format!("({d}.zero (S := S) {} {})", self.word(dom), self.word(cod))
            }
            Id(a) if self.context != Context::Target => {
                format!("(M.D.ident (M.word {}))", self.word(a))
            }
            Zero { dom, cod } if self.context != Context::Target => format!(
                "(M.D.zero (M.word {}) (M.word {}))",
                self.word(dom),
                self.word(cod)
            ),
            Id(a) => format!("(D.ident {})", self.word(a)),
            Zero { dom, cod } => format!("(D.zero {} {})", self.word(dom), self.word(cod)),
            Comp(a, b) | Tensor(a, b) | Add(a, b) => {
                let op = match term {
                    Comp(..) => "comp",
                    Tensor(..) => "tensor",
                    _ => "add",
                };
                let owner = if self.context == Context::Model && matches!(term, Tensor(..)) {
                    "M"
                } else {
                    d
                };
                let value = format!("({owner}.{op} {} {})", self.term(th, a)?, self.term(th, b)?);
                // Infer the tensor factors before unifying the flattened middle
                // word of a composite. Its two factorizations can differ.
                if matches!(term, Tensor(..)) {
                    format!("(let g := {value}; g)")
                } else {
                    value
                }
            }
            Adj(t) => format!("({d}.adj {})", self.term(th, t)?),
            Braid {
                left,
                right,
                inverse,
            } => {
                let owner = match self.context {
                    Context::Target => "D.braid",
                    Context::Model => "M.braid",
                    Context::Expression => "Presentation.Expr.braid (S := S)",
                };
                format!(
                    "({owner} {} {} {inverse})",
                    self.word(left),
                    self.word(right)
                )
            }
            Eval(a) | Coeval(a) => {
                let dual = Obj::dual(a.clone());
                let cup = self.atom(
                    &Coeval(a.clone()),
                    &Obj::Unit,
                    &Obj::tensor(a.clone(), dual.clone()),
                );
                let cap = self.atom(&Eval(a.clone()), &Obj::tensor(dual, a.clone()), &Obj::Unit);
                let x = self.word(a);
                let law = format!(
                    "D.comp (let g := D.tensor {cup} (D.ident {x}); g) (let g := D.tensor (D.ident {x}) {cap}; g) = D.ident {x}"
                );
                if !self.laws.contains(&law) {
                    self.laws.push(law);
                }
                if matches!(term, Eval(_)) { cap } else { cup }
            }
            Trace { traced, body } => {
                // Core spells a full trace as trace(I, f) for an endomorphism
                // f. The Lean term specifies every discarded tensor factor.
                let endpoints = |t| {
                    let ty = weyl_core::check_term(th, &self.env, t)
                        .map_err(|e| e.message)?
                        .ty;
                    match ty {
                        Obj::Hom(a, b) => Ok((*a, *b)),
                        Obj::Scalar(_) => Ok((Obj::Unit, Obj::Unit)),
                        _ => Err("trace expects a morphism".to_string()),
                    }
                };
                let (a, b) = endpoints(term)?;
                let t = if traced.normalize_monoidal() == Obj::Unit {
                    endpoints(body)?.0
                } else {
                    traced.clone()
                };
                let owner = match self.context {
                    Context::Target => "D.close",
                    Context::Model => "M.close",
                    Context::Expression => "Presentation.Expr.close (S := S)",
                };
                format!(
                    "({owner} {} {} {} {})",
                    self.word(&a),
                    self.word(&b),
                    self.word(&t),
                    self.term(th, body)?
                )
            }
            Scalar(coeff) => self.term(
                th,
                &Scale {
                    coeff: coeff.clone(),
                    body: Box::new(Id(Obj::Unit)),
                },
            )?,
            Scale { coeff, body } if coeff.is_one() => self.term(th, body)?,
            Scale { coeff, body } => {
                let mut value = self.term(th, body)?;
                let mut act = |c: Coeff| {
                    let k = intern(&mut self.scalars, c);
                    value = format!("({d}.scale {k} {value})");
                };
                match coeff {
                    Coeff::Sym(sym) => {
                        for s in sym.split('*').rev() {
                            act(Coeff::sym(s));
                        }
                    }
                    c => act(c.clone()),
                }
                value
            }
            _ => return Err("unsupported Core term in diagram equality".into()),
        })
    }
}

/// The same bound tuple instantiates both sides of a generator attribute,
/// whether the image forwards the indices or is independent of them.
fn attribute(
    d: &mut Diagram,
    th: &CoreTheory,
    l: &CoreTerm,
    r: &CoreTerm,
    arity: usize,
) -> Result<String, String> {
    d.index_binder = arity;
    let law = d.equation(th, &[], l, r)?;
    d.index_binder = 0;
    Ok(if arity == 0 {
        law
    } else {
        format!("∀ (i : {}), {law}", family_type(arity))
    })
}

impl Diagram {
    fn equation(
        &mut self,
        theory: &CoreTheory,
        params: &[(smol_str::SmolStr, Obj)],
        lhs: &CoreTerm,
        rhs: &CoreTerm,
    ) -> Result<String, String> {
        self.parameters.clear();
        self.env.vars.clear();
        let mut quantifiers = String::new();
        let model = if self.context != Context::Target {
            "M"
        } else {
            "D"
        };
        for (i, (name, obj)) in params.iter().enumerate() {
            let Obj::Hom(a, b) = obj else {
                return Err(format!("expected a morphism parameter for {name}"));
            };
            self.parameters.insert(name.to_string(), i);
            self.env
                .vars
                .insert(name.clone(), weyl_core::check::Judgment::exact(obj.clone()));
            write!(
                quantifiers,
                "∀ (p{i} : {model}.Hom {} {}), ",
                self.word(a),
                self.word(b)
            )
            .unwrap();
        }
        let l = self.term(theory, lhs)?;
        let r = self.term(theory, rhs)?;
        Ok(format!("{quantifiers}{l} = {r}"))
    }

    fn assumptions(&mut self, theory: &CoreTheory) -> Result<Vec<String>, String> {
        for (_, params, lhs, rhs) in theory.exact_laws() {
            if let Ok(law) = self.equation(theory, params, lhs, rhs) {
                self.laws.push(law);
            }
        }
        let mut lemmas = vec![];
        let declarations = self
            .atoms
            .keys()
            .filter_map(|atom| match atom {
                CoreTerm::Gen { name, .. } => theory.generators.get(name),
                _ => None,
            })
            .collect::<Vec<_>>();
        for g in declarations {
            let arity = g.index_params.len();
            let start = self.laws.len();
            for (_, lhs, rhs) in g.attribute_laws(vec![]) {
                let law = attribute(self, theory, &lhs, &rhs, arity)?;
                self.laws.push(law);
            }
            if g.hermitian && g.unitary {
                let unit = start + 1;
                lemmas.push(if arity == 0 {
                    format!("D.square h{start} h{unit}")
                } else {
                    format!("(fun i => D.square (h{start} i) (h{unit} i))")
                });
            }
        }
        Ok(lemmas)
    }

    fn write_premises(&self, out: &mut String, lemmas: Vec<String>) -> String {
        let mut simp = String::from(
            "List.cons_append, List.nil_append, D.leftId, D.rightId, D.assoc, D.tensorLeft, D.tensorId, D.adjAdj, D.adjId, D.adjComp, D.adjTensor, D.adjBraid, Bool.not_true, Bool.not_false, D.cancelLeft, D.cancelRight, D.cancelTail, D.scaleComp, D.compScale, D.scaleTensor, D.tensorScale, D.swapScale, D.compAdd, D.addComp, D.swapAdd, D.addZero, D.zeroAdd, D.zeroComp, D.compZero, D.closeZero, D.closeAdd, D.closeScale, D.scaleAdd, D.tensorAdd, D.addTensor, D.adjAdd, D.adjZero, D.interchange",
        );
        for (i, law) in self.laws.iter().enumerate() {
            writeln!(out, "    (h{i} : {law})").unwrap();
            write!(simp, ", h{i}").unwrap();
        }
        for lemma in lemmas {
            write!(simp, ", {lemma}").unwrap();
        }
        simp
    }

    fn sort_scalars(&self, out: &mut String) {
        // Sort commuting scalar actions on both sides of every local equation before
        // simp uses them, including cancellation equations like phi * phi_inv = 1.
        let scalar_laws = self
            .laws
            .iter()
            .enumerate()
            .filter(|(_, law)| law.contains("D.scale"))
            .map(|(i, _)| format!("h{i}"))
            .collect::<Vec<_>>();
        if !scalar_laws.is_empty() {
            writeln!(
                out,
                "  try simp only [D.swapScale] at {}",
                scalar_laws.join(" ")
            )
            .unwrap();
        }
    }
}

/// Recover a contiguous chain of exact, same-theory terms, checking the rendered
/// audit log against each intermediate AST and the final conclusion.
pub fn exact_terms(trace: &DerivationTrace) -> Result<Vec<&CoreTerm>, String> {
    const EQUALITY_STEPS: &[&str] = &["normalize", "extract", "saturate", "apply"];
    if trace
        .steps
        .iter()
        .any(|s| !EQUALITY_STEPS.contains(&s.op.as_str()))
    {
        return Err("transport is not a same-theory equality".into());
    }
    checked_terms(trace)
}

/// Validate the links of a trace even when the source theory changes along the way.
pub fn checked_terms(trace: &DerivationTrace) -> Result<Vec<&CoreTerm>, String> {
    if !trace.final_grade.is_exact() {
        return Err("approximate or assumed derivation".into());
    }
    let mut terms = vec![&trace.start];
    let mut previous = &trace.start;
    for (i, step) in trace.steps.iter().enumerate() {
        if !step.grade.is_exact() {
            return Err(format!(
                "step {i} ({}) requires a separate transport or approximation proof",
                step.op
            ));
        }
        let result = step
            .result
            .as_ref()
            .ok_or_else(|| format!("step {i} has no term"))?;
        if step.step_index != i
            || step.before != format_term(previous, FormatStyle::Ascii)
            || step.after != format_term(result, FormatStyle::Ascii)
        {
            return Err(format!("inconsistent step {i}"));
        }
        terms.push(result);
        previous = result;
    }
    if previous != &trace.result {
        return Err("inconsistent conclusion".into());
    }
    Ok(terms)
}

/// A theorem body for one member of a batch. `theory` must come from the checked module.
pub fn theorem(
    theory: &CoreTheory,
    trace: &DerivationTrace,
    index: usize,
) -> Result<(String, String), String> {
    theorem_with_params(theory, trace, index, &[])
}

/// Mapped equations can quantify over morphisms of the target category.
pub fn theorem_with_params(
    theory: &CoreTheory,
    trace: &DerivationTrace,
    index: usize,
    params: &[(smol_str::SmolStr, Obj)],
) -> Result<(String, String), String> {
    if theory.name != trace.theory {
        return Err("expected an exact derivation in its source theory".into());
    }
    let mut d = Diagram::default();
    for (i, (name, obj)) in params.iter().enumerate() {
        let Obj::Hom(a, b) = obj else {
            return Err(format!("expected a morphism parameter for {name}"));
        };
        d.parameters.insert(name.to_string(), i);
        d.env
            .vars
            .insert(name.clone(), weyl_core::check::Judgment::exact(obj.clone()));
        let (a, b) = (d.word(a), d.word(b));
        writeln!(d.binders, "    (p{i} : D.Hom {a} {b})").unwrap();
    }
    let words = exact_terms(trace)?
        .into_iter()
        .map(|t| d.term(theory, t))
        .collect::<Result<Vec<_>, _>>()?;
    let lemmas = d.assumptions(theory)?;
    let name = format!("WeylCore.Audit.derive{index}");
    let mut out = format!(
        "-- WeylCore.Audit.{} / {:?}\n",
        trace.theory.escape_debug(),
        trace.name
    );
    for (obj, id) in &d.objects {
        writeln!(out, "-- object {id} = {obj:?}").unwrap();
    }
    for (c, id) in &d.scalars {
        writeln!(out, "-- scalar {id} = {c:?}").unwrap();
    }
    writeln!(
        out,
        "set_option linter.unusedSimpArgs false in\ntheorem {name} (D : WeylCore.Diagram)\n{}",
        d.binders
    )
    .unwrap();
    let simp = d.write_premises(&mut out, lemmas);
    writeln!(out, "    : {} = {} := by", words[0], words.last().unwrap()).unwrap();
    d.sort_scalars(&mut out);
    if trace.steps.is_empty() {
        out.push_str("  rfl\n");
    } else {
        out.push_str("  calc\n");
        for (i, pair) in words.windows(2).enumerate() {
            let proof = if pair[0] == pair[1] {
                "rfl".to_owned()
            } else {
                format!("by simp only [{simp}]")
            };
            writeln!(
                out,
                "    {} = {} := {proof}",
                if i == 0 { &pair[0] } else { "_" },
                pair[1]
            )
            .unwrap();
        }
    }
    writeln!(out, "#print axioms {name}").unwrap();
    Ok((out, name))
}

/// A self-contained Lean proof attempt. Checking always regenerates the theorem from
/// the original module, independent of this convenience export.
pub fn export_trace_to_lean(trace: &DerivationTrace) -> String {
    match trace
        .presentation
        .as_deref()
        .ok_or_else(|| "missing source theory".to_string())
        .and_then(|th| {
            if trace
                .steps
                .iter()
                .any(|s| s.op == "normalize" && s.detail == "carrier=canonical")
            {
                crate::operator::trace_source(th, trace).map(|(source, _)| source)
            } else {
                theorem(th, trace, 0).map(|(body, _)| format!("{PRELUDE}\n{body}"))
            }
        }) {
        Ok(source) => source,
        Err(reason) => format!("-- Unproved: {reason:?}\n"),
    }
}
