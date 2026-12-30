//! Unified carrier evaluation trait (`CarrierEval`), exact monoidal-linear normalizer,
//! functorial realization transport, and auditable `DerivationTrace`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_types::{Err, ErrLattice};

use crate::check::{TypeEnv, beta_reduce, check_term, map_obj, subst_index};
use crate::format::{FormatStyle, format_term};
use crate::ir::*;

/// One recorded step of a programmable derivation pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceStep {
    pub step_index: usize,
    pub op: SmolStr,
    pub detail: String,
    pub before: String,
    pub after: String,
    /// Lossless intermediate judgment. The preceding result is this step's input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<CoreTerm>,
    pub grade: Err,
}

/// How much of an exact conclusion the Lean kernel has checked. Exact statements are proved
/// in Lean only; what Weyl computes for them is untrusted input until then.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeanCheck {
    /// The statements the kernel has accepted.
    pub proved: Vec<String>,
    /// What the conclusion needs beyond them.
    pub open: Vec<String>,
}

impl LeanCheck {
    pub fn unchecked(open: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            proved: Vec::new(),
            open: open.into_iter().map(Into::into).collect(),
        }
    }

    /// Whether the kernel accepted something and nothing is left open.
    pub fn is_complete(&self) -> bool {
        self.open.is_empty() && !self.proved.is_empty()
    }
}

impl std::fmt::Display for LeanCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match (self.is_complete(), self.proved.is_empty()) {
            (true, _) => "checked by Lean",
            (false, true) => "not checked by Lean",
            (false, false) => "partly checked by Lean",
        })
    }
}

/// Auditable, replayable output of executing a `CoreDerive` pipeline.
///
/// `final_grade` says which approximations the steps used, not that they are proved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivationTrace {
    pub name: SmolStr,
    pub theory: SmolStr,
    pub start: CoreTerm,
    pub result: CoreTerm,
    pub final_grade: Err,
    pub lean: LeanCheck,
    pub steps: Vec<TraceStep>,
    /// Local presentation for standalone Lean export. The checker always reads the
    /// original module instead, never hypotheses supplied by a serialized trace.
    #[serde(skip)]
    pub presentation: Option<Box<CoreTheory>>,
}

impl DerivationTrace {
    pub fn push_step(
        &mut self,
        op: impl Into<SmolStr>,
        detail: impl Into<String>,
        before: &CoreTerm,
        after: &CoreTerm,
        step_grade: &Err,
        style: FormatStyle,
    ) {
        self.final_grade = self.final_grade.join(step_grade);
        self.steps.push(TraceStep {
            step_index: self.steps.len(),
            op: op.into(),
            detail: detail.into(),
            before: format_term(before, style),
            after: format_term(after, style),
            result: Some(after.clone()),
            grade: self.final_grade.clone(),
        });
    }
}

/// Single authoritative evaluation interface shared by monoidal diagrams, finite clusters,
/// periodic lattices, and matrix carriers.
pub trait CarrierEval {
    fn carrier_name(&self) -> &'static str;

    fn normalize(&self, theory: &CoreTheory, term: &CoreTerm) -> Result<CoreTerm, String>;

    fn check_equal(
        &self,
        theory: &CoreTheory,
        lhs: &CoreTerm,
        rhs: &CoreTerm,
    ) -> Result<bool, String> {
        Ok(self.normalize(theory, lhs)? == self.normalize(theory, rhs)?)
    }
}

/// Normalizers a host adds to the ones of this crate.
pub type HostCarriers<'a> = &'a [&'a (dyn CarrierEval + Sync)];

/// The carrier `normalize(name)` asks for: one of this crate's, or one `host` registers.
pub fn find_carrier<'a>(
    host: HostCarriers<'a>,
    name: &str,
) -> Result<&'a (dyn CarrierEval + Sync), String> {
    let known = || {
        [
            &MonoidalLinearCarrier as &(dyn CarrierEval + Sync),
            &crate::CanonicalAlgebraCarrier,
        ]
        .into_iter()
        .chain(host.iter().copied())
    };
    known().find(|c| c.carrier_name() == name).ok_or_else(|| {
        let names: Vec<String> = known().map(|c| format!("`{}`", c.carrier_name())).collect();
        format!(
            "unknown normalizer carrier `{name}` (expected {})",
            names.join(", ")
        )
    })
}

/// Exact structural normalizer for dagger-monoidal linear categories:
/// - β-reduces first-class `Lam`/`App`
/// - Eliminates `id(A) ; f = f = f ; id(B)` and `id(Unit) * f = f`
/// - Right-associates `Comp` and `Tensor`
/// - Pushes `Adj` contravariantly through `Comp`, covariantly through `Tensor`/`Add`, conjugates `Scale`, cancels `Adj(Adj(f)) = f`
/// - Collects exact linear combinations (`Zero` elimination, scalar folding, sorted canonical sums)
#[derive(Debug, Default, Clone, Copy)]
pub struct MonoidalLinearCarrier;

fn flatten_add(term: &CoreTerm, coeff: &Coeff, out: &mut BTreeMap<CoreTerm, Vec<Coeff>>) {
    if coeff.is_zero() {
        return;
    }
    match term {
        CoreTerm::Zero { .. } => {}
        CoreTerm::Scalar(c) if c.is_zero() => {}
        CoreTerm::Scale { coeff: c, body } => {
            flatten_add(body, &coeff.mul(c), out);
        }
        CoreTerm::Add(a, b) => {
            flatten_add(a, coeff, out);
            flatten_add(b, coeff, out);
        }
        other => {
            let list = out.entry(other.clone()).or_default();
            for existing in list.iter_mut() {
                if let Some(sum) = existing.try_add(coeff) {
                    *existing = sum;
                    list.retain(|c| !c.is_zero());
                    if list.is_empty() {
                        out.remove(other);
                    }
                    return;
                }
            }
            list.push(coeff.clone());
        }
    }
}

fn rebuild_sum(
    terms: BTreeMap<CoreTerm, Vec<Coeff>>,
    fallback_zero: Option<(Obj, Obj)>,
) -> CoreTerm {
    let mut items: Vec<CoreTerm> = Vec::new();
    for (t, mut coeffs) in terms {
        coeffs.retain(|c| !c.is_zero());
        coeffs.sort();
        for c in coeffs {
            if c.is_one() {
                items.push(t.clone());
            } else if matches!(t, CoreTerm::Scalar(ref sc) if sc.is_one()) {
                items.push(CoreTerm::Scalar(c));
            } else {
                items.push(CoreTerm::scale(c, t.clone()));
            }
        }
    }
    if items.is_empty() {
        return match fallback_zero {
            Some((dom, cod)) => CoreTerm::Zero { dom, cod },
            None => CoreTerm::Scalar(Coeff::zero()),
        };
    }
    let first = items.remove(0);
    items.into_iter().fold(first, CoreTerm::plus)
}

fn typed_zero(theory: &CoreTheory, term: &CoreTerm) -> Option<CoreTerm> {
    let judgment = check_term(theory, &TypeEnv::default(), term).ok()?;
    let Obj::Hom(dom, cod) = judgment.ty.normalize_monoidal() else {
        return None;
    };
    Some(CoreTerm::Zero {
        dom: *dom,
        cod: *cod,
    })
}

fn normalize_inner(theory: &CoreTheory, term: &CoreTerm) -> CoreTerm {
    match term {
        CoreTerm::Id(obj) => CoreTerm::Id(obj.normalize_monoidal()),
        CoreTerm::Zero { dom, cod } => CoreTerm::Zero {
            dom: dom.normalize_monoidal(),
            cod: cod.normalize_monoidal(),
        },
        CoreTerm::Scalar(c) => CoreTerm::Scalar(c.clone()),
        CoreTerm::Braid {
            left,
            right,
            inverse,
        } => {
            let l = left.normalize_monoidal();
            let r = right.normalize_monoidal();
            if l == Obj::Unit {
                CoreTerm::Id(r)
            } else if r == Obj::Unit {
                CoreTerm::Id(l)
            } else {
                CoreTerm::Braid {
                    left: l,
                    right: r,
                    inverse: *inverse,
                }
            }
        }
        CoreTerm::Eval(o) => CoreTerm::Eval(o.normalize_monoidal()),
        CoreTerm::Coeval(o) => CoreTerm::Coeval(o.normalize_monoidal()),
        CoreTerm::Adj(inner) => match normalize_inner(theory, inner) {
            CoreTerm::Adj(x) => *x,
            CoreTerm::Id(o) => CoreTerm::Id(o),
            CoreTerm::Zero { dom, cod } => CoreTerm::Zero { dom: cod, cod: dom },
            CoreTerm::Scalar(c) => CoreTerm::Scalar(c.conj()),
            CoreTerm::Scale { coeff, body } => {
                normalize_inner(theory, &CoreTerm::scale(coeff.conj(), CoreTerm::adj(*body)))
            }
            CoreTerm::Add(a, b) => normalize_inner(
                theory,
                &CoreTerm::plus(CoreTerm::adj(*a), CoreTerm::adj(*b)),
            ),
            CoreTerm::Comp(a, b) => normalize_inner(
                theory,
                &CoreTerm::comp(CoreTerm::adj(*b), CoreTerm::adj(*a)),
            ),
            CoreTerm::Tensor(a, b) => normalize_inner(
                theory,
                &CoreTerm::tensor(CoreTerm::adj(*a), CoreTerm::adj(*b)),
            ),
            CoreTerm::Braid {
                left,
                right,
                inverse,
            } => CoreTerm::Braid {
                left: right,
                right: left,
                inverse: !inverse,
            },
            CoreTerm::Gen { name, indices }
                if theory.generators.get(&name).is_some_and(|g| g.hermitian) =>
            {
                CoreTerm::Gen { name, indices }
            }
            other => CoreTerm::adj(other),
        },
        CoreTerm::Scale { coeff, body } => {
            if coeff.is_zero() {
                if let Ok(j) = check_term(theory, &TypeEnv::default(), body)
                    && let Obj::Hom(dom, cod) = j.ty.normalize_monoidal()
                {
                    return CoreTerm::Zero {
                        dom: *dom,
                        cod: *cod,
                    };
                }
                return CoreTerm::Zero {
                    dom: Obj::Unit,
                    cod: Obj::Unit,
                };
            }
            let b = normalize_inner(theory, body);
            if coeff.is_one() {
                return b;
            }
            match b {
                CoreTerm::Zero { dom, cod } => CoreTerm::Zero { dom, cod },
                CoreTerm::Scalar(c) => CoreTerm::Scalar(coeff.mul(&c)),
                CoreTerm::Scale {
                    coeff: inner_c,
                    body: inner_b,
                } => normalize_inner(theory, &CoreTerm::scale(coeff.mul(&inner_c), *inner_b)),
                CoreTerm::Add(x, y) => normalize_inner(
                    theory,
                    &CoreTerm::plus(
                        CoreTerm::scale(coeff.clone(), *x),
                        CoreTerm::scale(coeff.clone(), *y),
                    ),
                ),
                other => CoreTerm::scale(coeff.clone(), other),
            }
        }
        CoreTerm::Add(a, b) => {
            let na = normalize_inner(theory, a);
            let nb = normalize_inner(theory, b);
            let mut acc = BTreeMap::new();
            flatten_add(&na, &Coeff::one(), &mut acc);
            flatten_add(&nb, &Coeff::one(), &mut acc);
            let fallback = match (&na, &nb) {
                (CoreTerm::Zero { dom, cod }, _) | (_, CoreTerm::Zero { dom, cod }) => {
                    Some((dom.clone(), cod.clone()))
                }
                _ => check_term(theory, &TypeEnv::default(), &na)
                    .or_else(|_| check_term(theory, &TypeEnv::default(), &nb))
                    .ok()
                    .and_then(|j| match j.ty.normalize_monoidal() {
                        Obj::Hom(dom, cod) => Some((*dom, *cod)),
                        _ => None,
                    }),
            };
            rebuild_sum(acc, fallback)
        }
        CoreTerm::Comp(a, b) => {
            let na = normalize_inner(theory, a);
            let nb = normalize_inner(theory, b);
            match (na, nb) {
                (CoreTerm::Id(_), x) | (x, CoreTerm::Id(_)) => x,
                (x @ CoreTerm::Zero { .. }, y) | (x, y @ CoreTerm::Zero { .. }) => {
                    typed_zero(theory, term).unwrap_or_else(|| CoreTerm::comp(x, y))
                }
                (CoreTerm::Tensor(a, b), CoreTerm::Tensor(c, d)) => match (&*a, &*b, &*c, &*d) {
                    (CoreTerm::Coeval(x), CoreTerm::Id(y), CoreTerm::Id(z), CoreTerm::Eval(w))
                        if x == y && x == z && x == w =>
                    {
                        CoreTerm::Id(x.clone())
                    }
                    (CoreTerm::Id(x), CoreTerm::Coeval(y), CoreTerm::Eval(z), CoreTerm::Id(w))
                        if y == z && x == w && *x == Obj::dual(y.clone()).normalize_monoidal() =>
                    {
                        CoreTerm::Id(x.clone())
                    }
                    _ => CoreTerm::comp(CoreTerm::Tensor(a, b), CoreTerm::Tensor(c, d)),
                },
                (CoreTerm::Scalar(c1), CoreTerm::Scalar(c2)) => CoreTerm::Scalar(c1.mul(&c2)),
                (CoreTerm::Scale { coeff, body }, y) => {
                    normalize_inner(theory, &CoreTerm::scale(coeff, CoreTerm::comp(*body, y)))
                }
                (x, CoreTerm::Scale { coeff, body }) => {
                    normalize_inner(theory, &CoreTerm::scale(coeff, CoreTerm::comp(x, *body)))
                }
                (CoreTerm::Add(x1, x2), y) => normalize_inner(
                    theory,
                    &CoreTerm::plus(CoreTerm::comp(*x1, y.clone()), CoreTerm::comp(*x2, y)),
                ),
                (x, CoreTerm::Add(y1, y2)) => normalize_inner(
                    theory,
                    &CoreTerm::plus(CoreTerm::comp(x.clone(), *y1), CoreTerm::comp(x, *y2)),
                ),
                // Right-associate `(f ; g) ; h  =>  f ; (g ; h)`.
                (CoreTerm::Comp(f, g), h) => {
                    normalize_inner(theory, &CoreTerm::comp(*f, CoreTerm::comp(*g, h)))
                }
                // Exact braid inverse cancellation.
                (
                    CoreTerm::Braid {
                        left: l1,
                        right: r1,
                        inverse: i1,
                    },
                    CoreTerm::Braid {
                        left: l2,
                        right: r2,
                        inverse: i2,
                    },
                ) if l1 == r2 && r1 == l2 && i1 != i2 => CoreTerm::Id(Obj::tensor(l1, r1)),
                (x, y) => CoreTerm::comp(x, y),
            }
        }
        CoreTerm::Tensor(a, b) => {
            let na = normalize_inner(theory, a);
            let nb = normalize_inner(theory, b);
            match (na, nb) {
                (CoreTerm::Id(Obj::Unit), x) | (x, CoreTerm::Id(Obj::Unit)) => x,
                (x @ CoreTerm::Zero { .. }, y) | (x, y @ CoreTerm::Zero { .. }) => {
                    typed_zero(theory, term).unwrap_or_else(|| CoreTerm::tensor(x, y))
                }
                (CoreTerm::Id(o1), CoreTerm::Id(o2)) => CoreTerm::Id(Obj::tensor(o1, o2)),
                (CoreTerm::Scalar(c), x) | (x, CoreTerm::Scalar(c)) => {
                    normalize_inner(theory, &CoreTerm::scale(c, x))
                }
                (CoreTerm::Scale { coeff, body }, y) => {
                    normalize_inner(theory, &CoreTerm::scale(coeff, CoreTerm::tensor(*body, y)))
                }
                (x, CoreTerm::Scale { coeff, body }) => {
                    normalize_inner(theory, &CoreTerm::scale(coeff, CoreTerm::tensor(x, *body)))
                }
                (CoreTerm::Add(x1, x2), y) => normalize_inner(
                    theory,
                    &CoreTerm::plus(CoreTerm::tensor(*x1, y.clone()), CoreTerm::tensor(*x2, y)),
                ),
                (x, CoreTerm::Add(y1, y2)) => normalize_inner(
                    theory,
                    &CoreTerm::plus(CoreTerm::tensor(x.clone(), *y1), CoreTerm::tensor(x, *y2)),
                ),
                // Right-associate `(f * g) * h  =>  f * (g * h)`.
                (CoreTerm::Tensor(f, g), h) => {
                    normalize_inner(theory, &CoreTerm::tensor(*f, CoreTerm::tensor(*g, h)))
                }
                (x, y) => CoreTerm::tensor(x, y),
            }
        }
        CoreTerm::Trace { traced, body } => {
            let traced = traced.normalize_monoidal();
            let ni = normalize_inner(theory, body);
            match ni {
                CoreTerm::Scale { coeff, body } => normalize_inner(
                    theory,
                    &CoreTerm::scale(coeff, CoreTerm::trace(traced, *body)),
                ),
                CoreTerm::Add(a, b) => normalize_inner(
                    theory,
                    &CoreTerm::plus(
                        CoreTerm::trace(traced.clone(), *a),
                        CoreTerm::trace(traced, *b),
                    ),
                ),
                CoreTerm::Zero { dom, cod } => {
                    let tf = traced.tensor_factors();
                    if tf.is_empty() {
                        return CoreTerm::Zero {
                            dom: Obj::Unit,
                            cod: Obj::Unit,
                        };
                    }
                    let mut df = dom.tensor_factors();
                    let mut cf = cod.tensor_factors();
                    if df.len() >= tf.len() && cf.len() >= tf.len() {
                        df.truncate(df.len() - tf.len());
                        cf.truncate(cf.len() - tf.len());
                        CoreTerm::Zero {
                            dom: Obj::from_factors(df),
                            cod: Obj::from_factors(cf),
                        }
                    } else {
                        CoreTerm::Zero {
                            dom: Obj::Unit,
                            cod: Obj::Unit,
                        }
                    }
                }
                other => CoreTerm::trace(traced, other),
            }
        }
        CoreTerm::Sum {
            binder,
            domain,
            body,
        }
        | CoreTerm::Prod {
            binder,
            domain,
            body,
        } => {
            let sum = matches!(term, CoreTerm::Sum { .. });
            let Some(elements) = domain.small_elements() else {
                let (binder, domain, body) = (
                    binder.clone(),
                    domain.clone(),
                    Box::new(normalize_inner(theory, body)),
                );
                return if sum {
                    CoreTerm::Sum {
                        binder,
                        domain,
                        body,
                    }
                } else {
                    CoreTerm::Prod {
                        binder,
                        domain,
                        body,
                    }
                };
            };
            let combine = if sum { CoreTerm::plus } else { CoreTerm::comp };
            if let Some(expanded) = elements
                .iter()
                .map(|el| subst_index(body, binder, el))
                .reduce(combine)
            {
                return normalize_inner(theory, &expanded);
            }
            let env = TypeEnv::default().with_var(
                binder.clone(),
                crate::check::Judgment::exact(Obj::Index(SmolStr::new("Index"))),
            );
            let (dom, cod) = match check_term(theory, &env, body).map(|j| j.ty.normalize_monoidal())
            {
                Ok(Obj::Hom(dom, cod)) => (*dom, *cod),
                _ => (Obj::Unit, Obj::Unit),
            };
            if sum {
                CoreTerm::Zero { dom, cod }
            } else {
                CoreTerm::Id(dom)
            }
        }
        other => other.clone(),
    }
}

impl CarrierEval for MonoidalLinearCarrier {
    fn carrier_name(&self) -> &'static str {
        "monoidal"
    }

    fn normalize(&self, theory: &CoreTheory, term: &CoreTerm) -> Result<CoreTerm, String> {
        let reduced = beta_reduce(term, 1024).map_err(|e| e.message)?;
        Ok(normalize_inner(theory, &reduced))
    }
}

/// Transport a term `t` of `real.source_theory` along the exact functorial realization
/// `real : C_exact -> Model_phys`, preserving generator arity against `target_theory` when given.
pub fn apply_realization(real: &CoreRealize, term: &CoreTerm) -> CoreTerm {
    apply_realization_in_theory(None, real, term)
}

/// Transport a term `t` of `real.source_theory` into `target_theory`, forwarding source
/// generator indices only when the bare target generator declares the matching index arity.
pub fn apply_realization_in_theory(
    target_theory: Option<&CoreTheory>,
    real: &CoreRealize,
    term: &CoreTerm,
) -> CoreTerm {
    match term {
        CoreTerm::Gen { name, indices } => {
            let Some(image) = real.gen_map.get(name) else {
                return term.clone();
            };
            if !indices.is_empty()
                && let Some(g) = target_theory.and_then(|t| t.bare_image(image, indices.len()))
            {
                return CoreTerm::generator(g.name.clone(), indices.clone());
            }
            image.clone()
        }
        CoreTerm::Id(o) => CoreTerm::Id(map_obj(real, o)),
        CoreTerm::Zero { dom, cod } => CoreTerm::Zero {
            dom: map_obj(real, dom),
            cod: map_obj(real, cod),
        },
        CoreTerm::Braid {
            left,
            right,
            inverse,
        } => {
            let left = map_obj(real, left);
            let right = map_obj(real, right);
            if left == Obj::Unit || right == Obj::Unit {
                CoreTerm::Id(Obj::tensor(left, right))
            } else {
                CoreTerm::Braid {
                    left,
                    right,
                    inverse: *inverse,
                }
            }
        }
        CoreTerm::Eval(o) => CoreTerm::Eval(map_obj(real, o)),
        CoreTerm::Coeval(o) => CoreTerm::Coeval(map_obj(real, o)),
        CoreTerm::Comp(a, b) => CoreTerm::comp(
            apply_realization_in_theory(target_theory, real, a),
            apply_realization_in_theory(target_theory, real, b),
        ),
        CoreTerm::Tensor(a, b) => CoreTerm::tensor(
            apply_realization_in_theory(target_theory, real, a),
            apply_realization_in_theory(target_theory, real, b),
        ),
        CoreTerm::Add(a, b) => CoreTerm::plus(
            apply_realization_in_theory(target_theory, real, a),
            apply_realization_in_theory(target_theory, real, b),
        ),
        CoreTerm::Scale { coeff, body } => CoreTerm::scale(
            coeff.clone(),
            apply_realization_in_theory(target_theory, real, body),
        ),
        CoreTerm::Adj(body) => {
            CoreTerm::adj(apply_realization_in_theory(target_theory, real, body))
        }
        CoreTerm::Trace { traced, body } => CoreTerm::trace(
            map_obj(real, traced),
            apply_realization_in_theory(target_theory, real, body),
        ),
        CoreTerm::Lam {
            param,
            param_ty,
            body,
        } => CoreTerm::Lam {
            param: param.clone(),
            param_ty: map_obj(real, param_ty),
            body: Box::new(apply_realization_in_theory(target_theory, real, body)),
        },
        CoreTerm::App { func, arg } => CoreTerm::App {
            func: Box::new(apply_realization_in_theory(target_theory, real, func)),
            arg: Box::new(apply_realization_in_theory(target_theory, real, arg)),
        },
        CoreTerm::Sum {
            binder,
            domain,
            body,
        } => CoreTerm::Sum {
            binder: binder.clone(),
            domain: domain.clone(),
            body: Box::new(apply_realization_in_theory(target_theory, real, body)),
        },
        CoreTerm::Prod {
            binder,
            domain,
            body,
        } => CoreTerm::Prod {
            binder: binder.clone(),
            domain: domain.clone(),
            body: Box::new(apply_realization_in_theory(target_theory, real, body)),
        },
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{
        TypeEnv, check_module, check_realization, check_rule, check_term, check_theory, subst,
    };
    use crate::format::{FormatStyle, format_obj, format_rule, format_term, format_theory};

    #[test]
    fn a_check_without_accepted_statements_is_not_complete() {
        let mut check = LeanCheck::unchecked(Vec::<String>::new());
        assert!(!check.is_complete());
        assert!(check.to_string().starts_with("not checked by Lean"));
        check.proved.push("p".into());
        assert!(check.is_complete());
    }

    fn fibonacci_theory() -> CoreTheory {
        let mut t = CoreTheory {
            name: SmolStr::new("Fibonacci"),
            objects: vec![SmolStr::new("1"), SmolStr::new("tau")],
            ..Default::default()
        };
        let tau = Obj::named("tau");
        t.generators.insert(
            SmolStr::new("v"),
            GenDecl {
                name: SmolStr::new("v"),
                index_params: vec![],
                dom: Obj::tensor(tau.clone(), tau.clone()),
                cod: tau.clone(),
                hermitian: false,
                unitary: false,
                algebra: None,
            },
        );
        t.generators.insert(
            SmolStr::new("cap"),
            GenDecl {
                name: SmolStr::new("cap"),
                index_params: vec![],
                dom: Obj::tensor(tau.clone(), tau.clone()),
                cod: Obj::Unit,
                hermitian: false,
                unitary: false,
                algebra: None,
            },
        );
        t
    }

    #[test]
    fn core_type_checker_enforces_composition_tensor_dagger_and_rules() {
        let t = fibonacci_theory();
        let tau = Obj::named("tau");
        let v = CoreTerm::generator("v", vec![]);
        let lhs = CoreTerm::comp(
            CoreTerm::tensor(v.clone(), CoreTerm::Id(tau.clone())),
            v.clone(),
        );
        let rhs = CoreTerm::comp(
            CoreTerm::tensor(CoreTerm::Id(tau.clone()), v.clone()),
            v.clone(),
        );
        let env = TypeEnv::default();
        let lj = check_term(&t, &env, &lhs).expect("well-typed fusion tree");
        let rj = check_term(&t, &env, &rhs).expect("well-typed fusion tree");
        assert_eq!(lj.ty, rj.ty);

        // Dagger reverses `tau ⊗ tau -> tau` into `tau -> tau ⊗ tau`.
        let v_dag = CoreTerm::adj(v.clone());
        let bubble = CoreTerm::comp(v_dag, v.clone());
        let bj = check_term(&t, &env, &bubble).expect("bubble End(tau)");
        assert_eq!(bj.ty, Obj::end(tau.clone()));

        // Mismatched composition `v ; v` (`tau ⊗ tau -> tau` composed with `tau ⊗ tau -> tau`) fails.
        assert!(check_term(&t, &env, &CoreTerm::comp(v.clone(), v.clone())).is_err());

        // Rule preserving type passes; mismatched rule fails.
        let good_rule = CoreRule {
            name: SmolStr::new("f_move"),
            params: vec![],
            lhs: lhs.clone(),
            rhs: CoreTerm::scale(Coeff::sym("phi_inv"), rhs.clone()),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        };
        assert!(check_rule(&t, &good_rule).is_ok());
        let bad_rule = CoreRule {
            name: SmolStr::new("bad"),
            params: vec![],
            lhs,
            rhs: CoreTerm::Id(tau),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        };
        assert!(check_rule(&t, &bad_rule).is_err());
    }

    #[test]
    fn monoidal_carrier_normalizes_braid_inverse_dagger_and_beta() {
        let t = fibonacci_theory();
        let tau = Obj::named("tau");
        let b = CoreTerm::Braid {
            left: tau.clone(),
            right: tau.clone(),
            inverse: false,
        };
        let b_inv = CoreTerm::Braid {
            left: tau.clone(),
            right: tau.clone(),
            inverse: true,
        };
        let carrier = MonoidalLinearCarrier;
        assert_eq!(
            carrier.normalize(&t, &CoreTerm::comp(b, b_inv)).unwrap(),
            CoreTerm::Id(Obj::tensor(tau.clone(), tau.clone()))
        );

        // Capture-avoiding beta reduction: `(fn (f : Hom(tau, tau)) => f ; f)(id(tau)) == id(tau)`.
        let lam = CoreTerm::Lam {
            param: SmolStr::new("f"),
            param_ty: Obj::end(tau.clone()),
            body: Box::new(CoreTerm::comp(CoreTerm::var("f"), CoreTerm::var("f"))),
        };
        let app = CoreTerm::App {
            func: Box::new(lam),
            arg: Box::new(CoreTerm::Id(tau.clone())),
        };
        assert_eq!(
            carrier.normalize(&t, &app).unwrap(),
            CoreTerm::Id(tau.clone())
        );

        // Bidirectional ASCII and Unicode formatting.
        let v = CoreTerm::generator("v", vec![]);
        let expr = CoreTerm::comp(CoreTerm::adj(v.clone()), v);
        assert_eq!(format_term(&expr, FormatStyle::Ascii), "(adj(v) ; v)");
        assert_eq!(format_term(&expr, FormatStyle::Unicode), "(v† ⨟ v)");
        assert_eq!(
            format_obj(&Obj::tensor(tau.clone(), tau), FormatStyle::Unicode),
            "(tau ⊗ tau)"
        );
    }

    #[test]
    fn capture_avoiding_subst_prevents_variable_capture_under_lam_and_sum() {
        let tau = Obj::named("tau");
        // `(fn (y : End(tau)) => x ; y)[x := y]` must α-rename binder `y` so free `y` is not captured.
        let lam = CoreTerm::Lam {
            param: SmolStr::new("y"),
            param_ty: Obj::end(tau.clone()),
            body: Box::new(CoreTerm::comp(CoreTerm::var("x"), CoreTerm::var("y"))),
        };
        let substituted = subst(&lam, "x", &CoreTerm::var("y"));
        match substituted {
            CoreTerm::Lam { param, body, .. } => {
                assert_ne!(param.as_str(), "y");
                assert_eq!(
                    *body,
                    CoreTerm::comp(CoreTerm::var("y"), CoreTerm::var(param))
                );
            }
            other => panic!("expected Lam, got {other:?}"),
        }

        // Shadowed binder does NOT substitute inner bound `x`.
        let shadowed = CoreTerm::Lam {
            param: SmolStr::new("x"),
            param_ty: Obj::end(tau.clone()),
            body: Box::new(CoreTerm::var("x")),
        };
        assert_eq!(subst(&shadowed, "x", &CoreTerm::Id(tau.clone())), shadowed);

        // Sum binder α-renames when free variable collides.
        let sum_term = CoreTerm::Sum {
            binder: SmolStr::new("j"),
            domain: IndexDomain::Elements(vec![
                IndexArg::Name(SmolStr::new("a")),
                IndexArg::Name(SmolStr::new("b")),
            ]),
            body: Box::new(CoreTerm::plus(CoreTerm::var("x"), CoreTerm::var("j"))),
        };
        let subst_sum = subst(&sum_term, "x", &CoreTerm::var("j"));
        match subst_sum {
            CoreTerm::Sum { binder, body, .. } => {
                assert_ne!(binder.as_str(), "j");
                assert_eq!(
                    *body,
                    CoreTerm::plus(CoreTerm::var("j"), CoreTerm::var(binder))
                );
            }
            other => panic!("expected Sum, got {other:?}"),
        }
    }

    #[test]
    fn index_domains_stay_outside_the_scope_of_their_binders() {
        let term = CoreTerm::Prod {
            binder: "i".into(),
            domain: IndexDomain::Elements(vec![IndexArg::Shift {
                base: "i".into(),
                delta: 1,
            }]),
            body: Box::new(CoreTerm::generator("x", vec![IndexArg::Name("i".into())])),
        };
        let renamed = subst(&term, "i", &CoreTerm::var("k"));
        assert_eq!(
            renamed,
            subst_index(&term, "i", &IndexArg::Name("k".into()))
        );
        let CoreTerm::Prod { domain, body, .. } = subst_index(&renamed, "k", &IndexArg::Int(4))
        else {
            panic!()
        };
        assert_eq!(domain, IndexDomain::Elements(vec![IndexArg::Int(5)]));
        assert_eq!(
            *body,
            CoreTerm::generator("x", vec![IndexArg::Name("i".into())])
        );
        assert!(
            IndexDomain::Range {
                start: i64::MIN,
                end: i64::MAX
            }
            .small_elements()
            .is_none()
        );
    }

    #[test]
    fn realization_functor_verifies_functoriality_and_transports_terms() {
        let mut src = fibonacci_theory();
        src.name = SmolStr::new("Cat");
        let mut dst = CoreTheory {
            name: SmolStr::new("Lattice"),
            objects: vec![SmolStr::new("Q")],
            ..Default::default()
        };
        let q = Obj::named("Q");
        dst.generators.insert(
            SmolStr::new("M"),
            GenDecl {
                name: SmolStr::new("M"),
                index_params: vec![],
                dom: Obj::tensor(q.clone(), q.clone()),
                cod: q.clone(),
                hermitian: false,
                unitary: false,
                algebra: None,
            },
        );
        let real = CoreRealize {
            name: SmolStr::new("R"),
            source_theory: SmolStr::new("Cat"),
            target_theory: SmolStr::new("Lattice"),
            obj_map: BTreeMap::from([(SmolStr::new("tau"), q.clone())]),
            gen_map: BTreeMap::from([(SmolStr::new("v"), CoreTerm::generator("M", vec![]))]),
        };
        let mut module = CoreModule::default();
        module.theories.insert(src.name.clone(), src);
        module.theories.insert(dst.name.clone(), dst);
        module.global_realizations.push(real.clone());
        assert!(check_module(&module).is_ok());

        let v = CoreTerm::generator("v", vec![]);
        let transported = apply_realization(&real, &CoreTerm::comp(CoreTerm::adj(v.clone()), v));
        assert_eq!(
            transported,
            CoreTerm::comp(
                CoreTerm::adj(CoreTerm::generator("M", vec![])),
                CoreTerm::generator("M", vec![])
            )
        );
        assert!(check_theory(&module.theories["Lattice"]).is_ok());

        // Broken realization mapping `v : tau * tau -> tau` to `id(Q) : Q -> Q` must be rejected.
        let bad_real = CoreRealize {
            name: SmolStr::new("BadR"),
            source_theory: SmolStr::new("Cat"),
            target_theory: SmolStr::new("Lattice"),
            obj_map: BTreeMap::from([(SmolStr::new("tau"), q.clone())]),
            gen_map: BTreeMap::from([(SmolStr::new("v"), CoreTerm::Id(q))]),
        };
        assert!(check_realization(&module, &bad_real).is_err());

        // Lowering also registers local maps globally. An unequal local
        // declaration must not inherit the checks of the global map.
        let mut conflicting = bad_real;
        conflicting.name = real.name.clone();
        module.theories.get_mut("Cat").unwrap().realizations = vec![real.clone(), conflicting];
        assert_eq!(module.realizations().count(), 2);
        let errors = check_module(&module).unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| e.message.contains("conflicting realization"))
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message.contains("breaks functoriality"))
        );

        // Type inference on an identity cannot establish that its object
        // exists in the target. Test an undeclared internal wire too.
        let mut unknown = real.clone();
        let ghost = Obj::named("Ghost");
        unknown.gen_map.insert(
            "v".into(),
            CoreTerm::comp(
                CoreTerm::Zero {
                    dom: Obj::tensor(Obj::named("Q"), Obj::named("Q")),
                    cod: ghost.clone(),
                },
                CoreTerm::Zero {
                    dom: ghost,
                    cod: Obj::named("Q"),
                },
            ),
        );
        assert!(
            check_realization(&module, &unknown)
                .unwrap_err()
                .iter()
                .any(|e| e.message.contains("Ghost"))
        );

        // Formatter renders rules and theories cleanly in both ASCII and Unicode modes.
        let rule = CoreRule {
            name: SmolStr::new("bubble"),
            params: vec![],
            lhs: CoreTerm::comp(
                CoreTerm::adj(CoreTerm::generator("v", vec![])),
                CoreTerm::generator("v", vec![]),
            ),
            rhs: CoreTerm::Id(Obj::named("tau")),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        };
        assert!(format_rule(&rule, FormatStyle::Ascii).contains("~>"));
        assert!(format_rule(&rule, FormatStyle::Unicode).contains("⇝"));
        assert!(format_theory(&module.theories["Cat"], FormatStyle::Ascii).contains("theory Cat"));
    }
}
