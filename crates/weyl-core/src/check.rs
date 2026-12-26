//! Single authoritative type/grade checker and capture-avoiding β-reducer for Core Weyl.
//!
//! Enforces the unified judgment `Γ ⊢ e : τ @ ε` across objects, morphisms, presentations,
//! rewrite rules, transformations, derivation pipelines, and functorial realizations.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_types::{Err, ErrLattice};

use crate::canonical_carrier::CanonicalAlgebraCarrier;
use crate::eval::{
    CarrierEval, HostCarriers, MonoidalLinearCarrier, apply_realization_in_theory, find_carrier,
};
use crate::ir::*;

/// Optional exact equational prover invoked to verify that a strict realization preserves
/// every source theory relation and exact rule in the target theory.
pub type ExactEquivProver<'a> =
    dyn Fn(&CoreTheory, &[(SmolStr, Obj)], &CoreTerm, &CoreTerm) -> bool + 'a;

/// Static typing and error-grading judgment for a core term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judgment {
    pub ty: Obj,
    pub err: Err,
}

impl Judgment {
    pub fn exact(ty: Obj) -> Self {
        Self {
            ty: ty.normalize_monoidal(),
            err: Err::exact(),
        }
    }

    pub fn graded(ty: Obj, err: Err) -> Self {
        Self {
            ty: ty.normalize_monoidal(),
            err,
        }
    }
}

/// Structured diagnostic emitted by the core checker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckError {
    pub code: &'static str,
    pub subject: SmolStr,
    pub message: String,
}

impl CheckError {
    pub fn new(
        code: &'static str,
        subject: impl Into<SmolStr>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            subject: subject.into(),
            message: message.into(),
        }
    }
}

/// Lexical typing environment `Γ`.
#[derive(Debug, Clone, Default)]
pub struct TypeEnv {
    pub vars: BTreeMap<SmolStr, Judgment>,
}

impl TypeEnv {
    pub fn with_var(&self, name: SmolStr, judgment: Judgment) -> Self {
        let mut next = self.clone();
        next.vars.insert(name, judgment);
        next
    }
}

/// Collect all free variable names occurring in `term`.
pub fn term_free_vars(term: &CoreTerm) -> BTreeSet<SmolStr> {
    let mut out = BTreeSet::new();
    free_vars(term, &mut out);
    out
}

fn free_vars(term: &CoreTerm, out: &mut BTreeSet<SmolStr>) {
    match term {
        CoreTerm::Var(v) => {
            out.insert(v.clone());
        }
        CoreTerm::Lam { param, body, .. } => {
            let mut inner = BTreeSet::new();
            free_vars(body, &mut inner);
            inner.remove(param);
            out.extend(inner);
        }
        CoreTerm::App { func, arg } => {
            free_vars(func, out);
            free_vars(arg, out);
        }
        CoreTerm::Comp(a, b) | CoreTerm::Tensor(a, b) | CoreTerm::Add(a, b) => {
            free_vars(a, out);
            free_vars(b, out);
        }
        CoreTerm::Scale { body, .. } | CoreTerm::Adj(body) | CoreTerm::Trace { body, .. } => {
            free_vars(body, out);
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
            if let IndexDomain::Elements(elems) = domain {
                for idx in elems {
                    match idx {
                        IndexArg::Name(n) => {
                            out.insert(n.clone());
                        }
                        IndexArg::Shift { base, .. } => {
                            out.insert(base.clone());
                        }
                        IndexArg::Int(_) => {}
                    }
                }
            }
            let mut inner = BTreeSet::new();
            free_vars(body, &mut inner);
            inner.remove(binder);
            out.extend(inner);
        }
        CoreTerm::Gen { indices, .. } => {
            for idx in indices {
                match idx {
                    IndexArg::Name(n) => {
                        out.insert(n.clone());
                    }
                    IndexArg::Shift { base, .. } => {
                        out.insert(base.clone());
                    }
                    IndexArg::Int(_) => {}
                }
            }
        }
        CoreTerm::Id(_)
        | CoreTerm::Zero { .. }
        | CoreTerm::Scalar(_)
        | CoreTerm::Braid { .. }
        | CoreTerm::Eval(_)
        | CoreTerm::Coeval(_) => {}
    }
}

fn fresh_name(base: &str, avoid: &BTreeSet<SmolStr>) -> SmolStr {
    let mut n = 0usize;
    loop {
        let cand = SmolStr::new(format!("{base}{n}"));
        if !avoid.contains(&cand) {
            return cand;
        }
        n += 1;
    }
}

fn substitute_index_arg_with(arg: &IndexArg, var: &str, replacement: &IndexArg) -> IndexArg {
    match arg {
        IndexArg::Name(n) if n == var => replacement.clone(),
        IndexArg::Shift { base, delta } if base == var => match replacement {
            IndexArg::Int(k) => IndexArg::Int(k + delta),
            IndexArg::Name(n) => IndexArg::Shift {
                base: n.clone(),
                delta: *delta,
            },
            IndexArg::Shift {
                base: rbase,
                delta: rdelta,
            } => {
                let total = rdelta + delta;
                if total == 0 {
                    IndexArg::Name(rbase.clone())
                } else {
                    IndexArg::Shift {
                        base: rbase.clone(),
                        delta: total,
                    }
                }
            }
        },
        other => other.clone(),
    }
}

/// Substitute a concrete index, evaluating shifts such as `i+1` at `i := 0`.
pub fn subst_index(body: &CoreTerm, var: &str, replacement: &IndexArg) -> CoreTerm {
    let (value, free) = match replacement {
        IndexArg::Name(n) => (n.clone(), BTreeSet::from([n.clone()])),
        IndexArg::Int(k) => (SmolStr::new(k.to_string()), BTreeSet::new()),
        IndexArg::Shift { base, delta } => (
            SmolStr::new(format!("{base}{delta:+}")),
            BTreeSet::from([base.clone()]),
        ),
    };
    Substitution {
        var,
        value: &CoreTerm::Var(value),
        index: Some(replacement.clone()),
        free,
    }
    .apply(body)
}

/// Capture-avoiding substitution `body[param := arg]`.
pub fn subst(body: &CoreTerm, param: &str, arg: &CoreTerm) -> CoreTerm {
    let index = match arg {
        CoreTerm::Var(name) => Some(IndexArg::Name(name.clone())),
        _ => None,
    };
    Substitution {
        var: param,
        value: arg,
        index,
        free: term_free_vars(arg),
    }
    .apply(body)
}

struct Substitution<'a> {
    var: &'a str,
    value: &'a CoreTerm,
    index: Option<IndexArg>,
    free: BTreeSet<SmolStr>,
}

impl Substitution<'_> {
    fn indices(&self, args: &[IndexArg]) -> Vec<IndexArg> {
        match &self.index {
            Some(idx) => args
                .iter()
                .map(|a| substitute_index_arg_with(a, self.var, idx))
                .collect(),
            None => args.to_vec(),
        }
    }

    fn under(&self, binder: &SmolStr, body: &CoreTerm) -> (SmolStr, Box<CoreTerm>) {
        if binder == self.var {
            return (binder.clone(), Box::new(body.clone()));
        }
        if !self.free.contains(binder) {
            return (binder.clone(), Box::new(self.apply(body)));
        }
        let mut avoid = self.free.clone();
        free_vars(body, &mut avoid);
        avoid.insert(SmolStr::new(self.var));
        let fresh = fresh_name(binder, &avoid);
        let renamed = subst(body, binder, &CoreTerm::Var(fresh.clone()));
        (fresh, Box::new(self.apply(&renamed)))
    }

    fn apply(&self, term: &CoreTerm) -> CoreTerm {
        use CoreTerm::*;
        match term {
            Var(name) if name == self.var => self.value.clone(),
            Gen { name, indices } => Gen {
                name: name.clone(),
                indices: self.indices(indices),
            },
            Comp(a, b) => CoreTerm::comp(self.apply(a), self.apply(b)),
            Tensor(a, b) => CoreTerm::tensor(self.apply(a), self.apply(b)),
            Add(a, b) => CoreTerm::plus(self.apply(a), self.apply(b)),
            Scale { coeff, body } => CoreTerm::scale(coeff.clone(), self.apply(body)),
            Adj(x) => CoreTerm::adj(self.apply(x)),
            Trace { traced, body } => CoreTerm::trace(traced.clone(), self.apply(body)),
            App { func, arg } => App {
                func: Box::new(self.apply(func)),
                arg: Box::new(self.apply(arg)),
            },
            Lam {
                param,
                param_ty,
                body,
            } => {
                let (param, body) = self.under(param, body);
                Lam {
                    param,
                    param_ty: param_ty.clone(),
                    body,
                }
            }
            Sum {
                binder,
                domain,
                body,
            }
            | Prod {
                binder,
                domain,
                body,
            } => {
                // The binder scopes only over the body. Its domain can still
                // refer to an enclosing index with the same spelling.
                let domain = match domain {
                    IndexDomain::Elements(elems) => IndexDomain::Elements(self.indices(elems)),
                    _ => domain.clone(),
                };
                let (binder, body) = self.under(binder, body);
                if matches!(term, Sum { .. }) {
                    Sum {
                        binder,
                        domain,
                        body,
                    }
                } else {
                    Prod {
                        binder,
                        domain,
                        body,
                    }
                }
            }
            Var(_) | Id(_) | Zero { .. } | Scalar(_) | Braid { .. } | Eval(_) | Coeval(_) => {
                term.clone()
            }
        }
    }
}

/// Bounded capture-avoiding β-reduction (`(fn (x : T) => e)(a) ↦ e[x := a]`).
pub fn beta_reduce(term: &CoreTerm, max_steps: usize) -> Result<CoreTerm, CheckError> {
    fn step(t: &CoreTerm, budget: &mut usize) -> Result<CoreTerm, CheckError> {
        if *budget == 0 {
            return Err(CheckError::new(
                "C0010",
                "beta_reduce",
                "β-reduction exceeded step budget (possible non-terminating application)",
            ));
        }
        Ok(match t {
            CoreTerm::App { func, arg } => {
                let f = step(func, budget)?;
                let a = step(arg, budget)?;
                if let CoreTerm::Lam { param, body, .. } = f {
                    *budget -= 1;
                    let substituted = subst(&body, &param, &a);
                    step(&substituted, budget)?
                } else {
                    CoreTerm::App {
                        func: Box::new(f),
                        arg: Box::new(a),
                    }
                }
            }
            CoreTerm::Lam {
                param,
                param_ty,
                body,
            } => CoreTerm::Lam {
                param: param.clone(),
                param_ty: param_ty.clone(),
                body: Box::new(step(body, budget)?),
            },
            CoreTerm::Comp(a, b) => {
                CoreTerm::Comp(Box::new(step(a, budget)?), Box::new(step(b, budget)?))
            }
            CoreTerm::Tensor(a, b) => {
                CoreTerm::Tensor(Box::new(step(a, budget)?), Box::new(step(b, budget)?))
            }
            CoreTerm::Add(a, b) => {
                CoreTerm::Add(Box::new(step(a, budget)?), Box::new(step(b, budget)?))
            }
            CoreTerm::Scale { coeff, body } => CoreTerm::Scale {
                coeff: coeff.clone(),
                body: Box::new(step(body, budget)?),
            },
            CoreTerm::Adj(body) => CoreTerm::Adj(Box::new(step(body, budget)?)),
            CoreTerm::Trace { traced, body } => CoreTerm::Trace {
                traced: traced.clone(),
                body: Box::new(step(body, budget)?),
            },
            CoreTerm::Sum {
                binder,
                domain,
                body,
            } => CoreTerm::Sum {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(step(body, budget)?),
            },
            CoreTerm::Prod {
                binder,
                domain,
                body,
            } => CoreTerm::Prod {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(step(body, budget)?),
            },
            other => other.clone(),
        })
    }
    let mut budget = max_steps.max(1);
    step(term, &mut budget)
}

fn expect_hom(subject: &str, ty: &Obj) -> Result<(Obj, Obj), CheckError> {
    match ty.normalize_monoidal() {
        Obj::Hom(a, b) => Ok((*a, *b)),
        Obj::Scalar(_) => Ok((Obj::Unit, Obj::Unit)),
        other => Err(CheckError::new(
            "C0101",
            subject,
            format!("expected morphism type `Hom(A, B)`, got `{other:?}`"),
        )),
    }
}

/// Authoritative type and error-grade judgment `Γ ⊢ term : τ @ ε` within `theory`.
pub fn check_term(
    theory: &CoreTheory,
    env: &TypeEnv,
    term: &CoreTerm,
) -> Result<Judgment, CheckError> {
    let mut visiting = BTreeSet::new();
    check_term_inner(theory, env, term, &mut visiting)
}

fn check_term_inner(
    theory: &CoreTheory,
    env: &TypeEnv,
    term: &CoreTerm,
    visiting: &mut BTreeSet<SmolStr>,
) -> Result<Judgment, CheckError> {
    match term {
        CoreTerm::Var(name) => {
            if let Some(j) = env.vars.get(name) {
                return Ok(j.clone());
            }
            if let Some(def) = theory.defs.get(name) {
                if !visiting.insert(name.clone()) {
                    return Err(CheckError::new(
                        "C0115",
                        name.clone(),
                        format!(
                            "recursive definition cycle involving `{name}` in theory `{}`",
                            theory.name
                        ),
                    ));
                }
                let res = check_term_inner(theory, env, def, visiting);
                visiting.remove(name);
                return res;
            }
            if let Some(gen_decl) = theory.generators.get(name)
                && gen_decl.index_params.is_empty()
            {
                return Ok(Judgment::exact(Obj::hom(
                    gen_decl.dom.clone(),
                    gen_decl.cod.clone(),
                )));
            }
            Err(CheckError::new(
                "C0100",
                name.clone(),
                format!(
                    "unbound variable or definition `{name}` in theory `{}`",
                    theory.name
                ),
            ))
        }
        CoreTerm::Lam {
            param,
            param_ty,
            body,
        } => {
            let next = env.with_var(param.clone(), Judgment::exact(param_ty.clone()));
            let body_j = check_term_inner(theory, &next, body, visiting)?;
            Ok(Judgment::graded(
                Obj::hom(param_ty.clone(), body_j.ty),
                body_j.err,
            ))
        }
        CoreTerm::App { func, arg } => {
            let fj = check_term_inner(theory, env, func, visiting)?;
            let aj = check_term_inner(theory, env, arg, visiting)?;
            let (dom, cod) = expect_hom("app", &fj.ty)?;
            if dom != aj.ty {
                return Err(CheckError::new(
                    "C0102",
                    "app",
                    format!(
                        "argument type mismatch: expected `{dom:?}`, got `{:?}`",
                        aj.ty
                    ),
                ));
            }
            Ok(Judgment::graded(cod, fj.err.join(&aj.err)))
        }
        CoreTerm::Id(obj) => Ok(Judgment::exact(Obj::end(obj.clone()))),
        CoreTerm::Comp(f, g) => {
            let fj = check_term_inner(theory, env, f, visiting)?;
            let gj = check_term_inner(theory, env, g, visiting)?;
            let (a, b1) = expect_hom("comp.lhs", &fj.ty)?;
            let (b2, c) = expect_hom("comp.rhs", &gj.ty)?;
            if b1 != b2 {
                return Err(CheckError::new(
                    "C0103",
                    "comp",
                    format!(
                        "composition domain/codomain mismatch: `{a:?} -> {b1:?}` cannot compose with `{b2:?} -> {c:?}`"
                    ),
                ));
            }
            Ok(Judgment::graded(Obj::hom(a, c), fj.err.join(&gj.err)))
        }
        CoreTerm::Tensor(f, g) => {
            let fj = check_term_inner(theory, env, f, visiting)?;
            let gj = check_term_inner(theory, env, g, visiting)?;
            let (a, b) = expect_hom("tensor.lhs", &fj.ty)?;
            let (c, d) = expect_hom("tensor.rhs", &gj.ty)?;
            Ok(Judgment::graded(
                Obj::hom(Obj::tensor(a, c), Obj::tensor(b, d)),
                fj.err.join(&gj.err),
            ))
        }
        CoreTerm::Zero { dom, cod } => Ok(Judgment::exact(Obj::hom(dom.clone(), cod.clone()))),
        CoreTerm::Scalar(_) => Ok(Judgment::exact(Obj::end(Obj::Unit))),
        CoreTerm::Scale { body, .. } => check_term_inner(theory, env, body, visiting),
        CoreTerm::Add(a, b) => {
            let aj = check_term_inner(theory, env, a, visiting)?;
            let bj = check_term_inner(theory, env, b, visiting)?;
            let (da, ca) = expect_hom("add.lhs", &aj.ty)?;
            let (db, cb) = expect_hom("add.rhs", &bj.ty)?;
            if da != db || ca != cb {
                return Err(CheckError::new(
                    "C0104",
                    "add",
                    format!(
                        "addition type mismatch: `Hom({da:?}, {ca:?})` vs `Hom({db:?}, {cb:?})`"
                    ),
                ));
            }
            Ok(Judgment::graded(Obj::hom(da, ca), aj.err.join(&bj.err)))
        }
        CoreTerm::Adj(body) => {
            let j = check_term_inner(theory, env, body, visiting)?;
            let (a, b) = expect_hom("adj", &j.ty)?;
            Ok(Judgment::graded(Obj::hom(b, a), j.err))
        }
        CoreTerm::Braid { left, right, .. } => Ok(Judgment::exact(Obj::hom(
            Obj::tensor(left.clone(), right.clone()),
            Obj::tensor(right.clone(), left.clone()),
        ))),
        CoreTerm::Eval(obj) => Ok(Judgment::exact(Obj::hom(
            Obj::tensor(Obj::dual(obj.clone()), obj.clone()),
            Obj::Unit,
        ))),
        CoreTerm::Coeval(obj) => Ok(Judgment::exact(Obj::hom(
            Obj::Unit,
            Obj::tensor(obj.clone(), Obj::dual(obj.clone())),
        ))),
        CoreTerm::Trace { traced, body } => {
            let j = check_term_inner(theory, env, body, visiting)?;
            let (a, b) = expect_hom("trace", &j.ty)?;
            let traced_factors = traced.normalize_monoidal().tensor_factors();
            let mut af = a.tensor_factors();
            let mut bf = b.tensor_factors();
            if traced_factors.is_empty() {
                if a == b {
                    return Ok(Judgment::graded(Obj::end(Obj::Unit), j.err));
                }
                return Err(CheckError::new(
                    "C0105",
                    "trace",
                    format!("trivial trace over `I` requires `Hom(A, A)`, got `Hom({a:?}, {b:?})`"),
                ));
            }
            if af.len() >= traced_factors.len()
                && bf.len() >= traced_factors.len()
                && af[af.len() - traced_factors.len()..] == traced_factors[..]
                && bf[bf.len() - traced_factors.len()..] == traced_factors[..]
            {
                af.truncate(af.len() - traced_factors.len());
                bf.truncate(bf.len() - traced_factors.len());
                Ok(Judgment::graded(
                    Obj::hom(Obj::from_factors(af), Obj::from_factors(bf)),
                    j.err,
                ))
            } else {
                Err(CheckError::new(
                    "C0105",
                    "trace",
                    format!(
                        "trace over `{traced:?}` requires matching right tensor factor on both domain and codomain, got `Hom({a:?}, {b:?})`"
                    ),
                ))
            }
        }
        CoreTerm::Gen { name, indices } => {
            let Some(decl) = theory.generators.get(name) else {
                return Err(CheckError::new(
                    "C0100",
                    name.clone(),
                    format!("undeclared generator `{name}` in theory `{}`", theory.name),
                ));
            };
            if decl.index_params.len() != indices.len() {
                return Err(CheckError::new(
                    "C0106",
                    name.clone(),
                    format!(
                        "generator `{name}` expects {} index argument(s), got {}",
                        decl.index_params.len(),
                        indices.len()
                    ),
                ));
            }
            Ok(Judgment::exact(Obj::hom(
                decl.dom.clone(),
                decl.cod.clone(),
            )))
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
            let dom_name = match domain {
                IndexDomain::Named(n) => n.clone(),
                _ => SmolStr::new("Index"),
            };
            let next = env.with_var(binder.clone(), Judgment::exact(Obj::Index(dom_name)));
            let j = check_term_inner(theory, &next, body, visiting)?;
            if matches!(term, CoreTerm::Sum { .. }) {
                return Ok(j);
            }
            let (a, b) = expect_hom("prod", &j.ty)?;
            if a != b {
                return Err(CheckError::new(
                    "C0103",
                    "prod",
                    format!(
                        "indexed product requires endomorphism `End(A)`, got `Hom({a:?}, {b:?})`"
                    ),
                ));
            }
            Ok(j)
        }
    }
}

/// Type-check a rewrite rule `rule name(params...) : lhs ~> rhs @ soundness`.
pub fn check_rule(theory: &CoreTheory, rule: &CoreRule) -> Result<Judgment, CheckError> {
    let mut env = TypeEnv::default();
    for (p, ty) in &rule.params {
        env.vars.insert(p.clone(), Judgment::exact(ty.clone()));
    }
    let lj = check_term(theory, &env, &rule.lhs)?;
    let rj = check_term(theory, &env, &rule.rhs)?;
    if lj.ty != rj.ty {
        return Err(CheckError::new(
            "C0201",
            rule.name.clone(),
            format!(
                "rule `{}` does not preserve type: LHS has `{:?}`, RHS has `{:?}`",
                rule.name, lj.ty, rj.ty
            ),
        ));
    }
    let err = lj.err.join(&rj.err).join(&rule.soundness.err());
    Ok(Judgment::graded(lj.ty, err))
}

/// Type-check an entire `CoreTheory` (generators, definitions, relations, rules, derives).
pub fn check_theory(theory: &CoreTheory) -> Result<BTreeMap<SmolStr, Judgment>, Vec<CheckError>> {
    let mut errors = Vec::new();
    for (gname, decl) in &theory.generators {
        if decl.hermitian && decl.dom.normalize_monoidal() != decl.cod.normalize_monoidal() {
            errors.push(CheckError::new(
                "C0206",
                gname.clone(),
                format!(
                    "Hermitian generator `{gname}` in `{}` must be an endomorphism, got `{:?} -> {:?}`",
                    theory.name, decl.dom, decl.cod
                ),
            ));
        }
        if decl.algebra.is_some() && decl.dom.normalize_monoidal() != decl.cod.normalize_monoidal()
        {
            errors.push(CheckError::new(
                "C0206",
                gname.clone(),
                format!(
                    "generator `{gname}` of an operator algebra in `{}` must be an endomorphism, got `{:?} -> {:?}`",
                    theory.name, decl.dom, decl.cod
                ),
            ));
        }
    }
    let mut seen_rules = BTreeSet::new();
    for rule in &theory.rules {
        if !seen_rules.insert(rule.name.clone()) {
            errors.push(CheckError::new(
                "C0207",
                rule.name.clone(),
                format!(
                    "duplicate rule name `{}` in theory `{}`",
                    rule.name, theory.name
                ),
            ));
        }
    }
    let mut env = TypeEnv::default();
    for (p, ty) in &theory.params {
        env.vars.insert(p.clone(), Judgment::exact(ty.clone()));
    }
    let mut checked_defs = BTreeMap::new();
    for (name, def) in &theory.defs {
        match check_term(theory, &env, def) {
            Ok(j) => {
                env.vars.insert(name.clone(), j.clone());
                checked_defs.insert(name.clone(), j);
            }
            Err(e) => errors.push(e),
        }
    }
    for rel in &theory.relations {
        let mut renv = env.clone();
        for (p, ty) in &rel.params {
            renv.vars.insert(p.clone(), Judgment::exact(ty.clone()));
        }
        match (
            check_term(theory, &renv, &rel.lhs),
            check_term(theory, &renv, &rel.rhs),
        ) {
            (Ok(l), Ok(r)) if l.ty != r.ty => errors.push(CheckError::new(
                "C0200",
                rel.name.clone(),
                format!(
                    "relation `{}` equates incompatible types `{:?}` and `{:?}`",
                    rel.name, l.ty, r.ty
                ),
            )),
            (Err(e), _) | (_, Err(e)) => errors.push(e),
            _ => {}
        }
    }
    for rule in &theory.rules {
        if let Err(e) = check_rule(theory, rule) {
            errors.push(e);
        }
    }
    for derive in &theory.derives {
        if let Err(e) = check_term(theory, &env, &derive.start) {
            errors.push(e);
        }
    }
    if errors.is_empty() {
        Ok(checked_defs)
    } else {
        Err(errors)
    }
}

impl CoreRealize {
    /// An omitted image is the generator itself only within one presentation.
    /// A bare image forwards the full index tuple, just like an explicit map.
    pub fn completed<'a>(
        &'a self,
        src: &CoreTheory,
        dst: &CoreTheory,
    ) -> Result<std::borrow::Cow<'a, Self>, String> {
        if src.name != self.source_theory || dst.name != self.target_theory {
            return Err("realization endpoints differ from its presentation".into());
        }
        let mut result = std::borrow::Cow::Borrowed(self);
        if src.name != dst.name {
            return Ok(result);
        }
        if !std::ptr::eq(src, dst) && src != dst {
            return Err(format!("ambiguous presentation for {}", src.name));
        }
        for (name, g) in &src.generators {
            if self.gen_map.contains_key(name) {
                continue;
            }
            if &g.name != name
                || [&g.dom, &g.cod]
                    .into_iter()
                    .any(|o| map_obj(self, o).normalize_monoidal() != o.normalize_monoidal())
            {
                return Err(format!(
                    "realization {} cannot infer an identity image for {name}",
                    self.name
                ));
            }
            result
                .to_mut()
                .gen_map
                .insert(name.clone(), CoreTerm::generator(name.clone(), vec![]));
        }
        Ok(result)
    }
}

/// Map an object along a functorial realization `R : C_exact -> Model_phys`.
pub fn map_obj(real: &CoreRealize, obj: &Obj) -> Obj {
    match obj {
        Obj::Named(n) => real.obj_map.get(n).cloned().unwrap_or_else(|| obj.clone()),
        Obj::Tensor(a, b) => Obj::tensor(map_obj(real, a), map_obj(real, b)),
        Obj::DirectSum(a, b) => Obj::direct_sum(map_obj(real, a), map_obj(real, b)),
        Obj::Dual(a) => Obj::dual(map_obj(real, a)),
        Obj::Hom(a, b) => Obj::hom(map_obj(real, a), map_obj(real, b)),
        Obj::Forall { var, domain, body } => Obj::Forall {
            var: var.clone(),
            domain: domain.clone(),
            body: Box::new(map_obj(real, body)),
        },
        other => other.clone(),
    }
}

/// Map every exact law with the same parameter scope and definition expansion
/// for offline diagnostics and for kernel replay.
pub fn mapped_laws<'a>(
    src: &'a CoreTheory,
    dst: &'a CoreTheory,
    real: &'a CoreRealize,
) -> impl Iterator<Item = Result<CoreRelation, CheckError>> + 'a {
    // Resolve target-local defs inside generator images up front so target def names
    // cannot be accidentally captured by quantified source law parameters.
    let mut resolved_real = real.clone();
    for img in resolved_real.gen_map.values_mut() {
        *img = expand_defs_in_term(dst, img, &BTreeSet::new(), 0);
    }
    src.exact_laws().map(move |(law_name, params, lhs, rhs)| {
        let law_bound: BTreeSet<SmolStr> = params.iter().map(|(p, _)| p.clone()).collect();
        let lhs_src = expand_defs_in_term(src, lhs, &law_bound, 0);
        let rhs_src = expand_defs_in_term(src, rhs, &law_bound, 0);
        if src.name != dst.name {
            let used: BTreeSet<_> = lhs_src.generator_names().chain(rhs_src.generator_names()).collect();
            let unmapped: Vec<String> = used
                .into_iter()
                .filter(|g| src.generators.contains_key(*g) && !real.gen_map.contains_key(*g))
                .map(|g| g.to_string())
                .collect();
            if !unmapped.is_empty() {
                return Err(CheckError::new(
                    "C0307",
                    real.name.clone(),
                    format!(
                        "realization `{}` cannot verify source relation `{law_name}`: unmapped source generator(s) {}",
                        real.name,
                        unmapped.join(", ")
                    ),
                ));
            }
        }
        let lhs_img = apply_realization_in_theory(Some(dst), &resolved_real, &lhs_src);
        let rhs_img = apply_realization_in_theory(Some(dst), &resolved_real, &rhs_src);
        let mapped_params: Vec<(SmolStr, Obj)> = params
            .iter()
            .map(|(p, o)| (p.clone(), map_obj(real, o)))
            .collect();
        Ok(CoreRelation {
            name: law_name.clone(),
            params: mapped_params,
            lhs: lhs_img,
            rhs: rhs_img,
        })
    })
}

/// Preserve object annotations even in a realization whose concrete algebra
/// encodes every identity by the same polynomial or fusion coefficient.
pub fn typed_generator_image(
    dst: &CoreTheory,
    real: &CoreRealize,
    decl: &GenDecl,
) -> Result<CoreTerm, CheckError> {
    let expected = Obj::hom(map_obj(real, &decl.dom), map_obj(real, &decl.cod));
    let image = apply_realization_in_theory(Some(dst), real, &decl.prototype());
    check_obj_declared(dst, &expected)
        .and_then(|_| term_objects_declared_in(dst, &image))
        .map_err(|msg| {
            CheckError::new(
                "C0308",
                real.name.clone(),
                format!(
                    "realization `{}` image of `{}`: {msg}",
                    real.name, decl.name
                ),
            )
        })?;
    let j = check_term(dst, &TypeEnv::default(), &image)?;
    if j.ty != expected {
        return Err(CheckError::new(
            "C0302",
            real.name.clone(),
            format!(
                "realization `{}` breaks functoriality on `{}`: expected `{expected:?}`, got `{:?}`",
                real.name, decl.name, j.ty
            ),
        ));
    }
    Ok(image)
}

/// Type-check an exact-to-physical realization `realize R : C_exact -> Model_phys`,
/// verifying functoriality on every mapped generator (`R(g) : R(dom(g)) -> R(cod(g))`),
/// target object declaration, Hermiticity/unitarity preservation, and exact preservation
/// of every source relation and exact rule in the target theory.
pub fn check_realization(module: &CoreModule, real: &CoreRealize) -> Result<(), Vec<CheckError>> {
    check_realization_with_prover(module, real, None)
}

/// Same as [`check_realization`], with an optional exact equational prover (e.g. a typed
/// E-graph over target exact relations/rules) to discharge non-trivial target identities.
pub fn check_realization_with_prover(
    module: &CoreModule,
    real: &CoreRealize,
    prover: Option<&ExactEquivProver<'_>>,
) -> Result<(), Vec<CheckError>> {
    let mut errors = Vec::new();
    let Some(src) = module.theories.get(&real.source_theory) else {
        return Err(vec![CheckError::new(
            "C0300",
            real.name.clone(),
            format!("unknown source theory `{}`", real.source_theory),
        )]);
    };
    let Some(dst) = module.theories.get(&real.target_theory) else {
        return Err(vec![CheckError::new(
            "C0300",
            real.name.clone(),
            format!("unknown target theory `{}`", real.target_theory),
        )]);
    };
    let completed = real
        .completed(src, dst)
        .map_err(|message| vec![CheckError::new("C0300", real.name.clone(), message)])?;
    let real = completed.as_ref();
    for (src_obj, dst_obj) in &real.obj_map {
        if !src.objects.contains(src_obj) {
            errors.push(CheckError::new(
                "C0308",
                real.name.clone(),
                format!(
                    "realization `{}` maps unknown object `{src_obj}` of `{}`",
                    real.name, src.name
                ),
            ));
        }
        if let Err(msg) = check_obj_declared(dst, dst_obj) {
            errors.push(CheckError::new(
                "C0308",
                real.name.clone(),
                format!(
                    "realization `{}` maps object `{src_obj}` to undeclared target object: {msg}",
                    real.name
                ),
            ));
        }
    }
    for gen_name in real.gen_map.keys() {
        let Some(decl) = src.generators.get(gen_name) else {
            errors.push(CheckError::new(
                "C0301",
                real.name.clone(),
                format!(
                    "realization `{}` maps unknown generator `{gen_name}` of `{}`",
                    real.name, src.name
                ),
            ));
            continue;
        };
        match typed_generator_image(dst, real, decl) {
            Ok(checked_image) => {
                let expanded_img = expand_defs_in_term(dst, &checked_image, &BTreeSet::new(), 0);
                if decl.hermitian
                    && !term_is_hermitian(dst, &expanded_img)
                    && !verify_target_relation_equiv(
                        dst,
                        &[],
                        &CoreTerm::adj(expanded_img.clone()),
                        &expanded_img,
                        prover,
                    )
                {
                    errors.push(CheckError::new(
                        "C0303",
                        real.name.clone(),
                        format!(
                            "realization `{}` maps Hermitian generator `{gen_name}` to non-Hermitian target term",
                            real.name
                        ),
                    ));
                }
                if decl.unitary {
                    let unitary_ok = term_is_unitary(dst, &expanded_img)
                        || decl
                            .attribute_equations(
                                expanded_img,
                                CoreTerm::adj,
                                CoreTerm::comp,
                                |obj| CoreTerm::Id(map_obj(real, obj).normalize_monoidal()),
                            )
                            .skip(usize::from(decl.hermitian))
                            .all(|(_, lhs, rhs)| {
                                verify_target_relation_equiv(dst, &[], &lhs, &rhs, prover)
                            });
                    if !unitary_ok {
                        errors.push(CheckError::new(
                            "C0304",
                            real.name.clone(),
                            format!(
                                "realization `{}` maps unitary generator `{gen_name}` to non-unitary target term",
                                real.name
                            ),
                        ));
                    }
                }
            }
            Err(e) => errors.push(e),
        }
    }

    // Strict functoriality requires preserving every source equational relation and exact rule.
    if errors.is_empty() {
        for mapped in mapped_laws(src, dst, real) {
            let CoreRelation {
                name: law_name,
                params: mapped_params,
                lhs: lhs_img,
                rhs: rhs_img,
            } = match mapped {
                Ok(law) => law,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };
            if let Err(msg) = mapped_params
                .iter()
                .try_for_each(|(_, ty)| check_obj_declared(dst, ty))
                .and_then(|_| term_objects_declared_in(dst, &lhs_img))
                .and_then(|_| term_objects_declared_in(dst, &rhs_img))
            {
                errors.push(CheckError::new(
                    "C0308",
                    real.name.clone(),
                    format!(
                        "realization `{}` image of law `{law_name}`: {msg}",
                        real.name
                    ),
                ));
                continue;
            }
            let mut env = TypeEnv::default();
            for (p, ty) in &mapped_params {
                env.vars.insert(p.clone(), Judgment::exact(ty.clone()));
            }
            match (
                check_term(dst, &env, &lhs_img),
                check_term(dst, &env, &rhs_img),
            ) {
                (Ok(lj), Ok(rj)) if lj.ty != rj.ty => {
                    errors.push(CheckError::new(
                        "C0307",
                        real.name.clone(),
                        format!(
                            "realization `{}` maps source relation `{law_name}` to mismatched types `{:?}` and `{:?}` in `{}`",
                            real.name, lj.ty, rj.ty, dst.name
                        ),
                    ));
                    continue;
                }
                (Err(e), _) | (_, Err(e)) => {
                    errors.push(e);
                    continue;
                }
                _ => {}
            }

            if !verify_target_relation_equiv(dst, &mapped_params, &lhs_img, &rhs_img, prover) {
                errors.push(CheckError::new(
                    "C0307",
                    real.name.clone(),
                    format!(
                        "realization `{}` fails to preserve source relation `{law_name}` in target theory `{}`",
                        real.name, dst.name
                    ),
                ));
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Validate object annotations even when the annotated subterm is internal
/// and therefore absent from the type of the entire diagram.
pub fn term_objects_declared_in(theory: &CoreTheory, term: &CoreTerm) -> Result<(), String> {
    let check = |o| check_obj_declared(theory, o);
    for node in term.subterms() {
        match node {
            CoreTerm::Id(o)
            | CoreTerm::Eval(o)
            | CoreTerm::Coeval(o)
            | CoreTerm::Trace { traced: o, .. }
            | CoreTerm::Lam { param_ty: o, .. } => check(o)?,
            CoreTerm::Zero { dom: a, cod: b }
            | CoreTerm::Braid {
                left: a, right: b, ..
            } => {
                check(a)?;
                check(b)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Check every named factor, including ones inside duals and direct sums.
pub fn check_obj_declared(theory: &CoreTheory, obj: &Obj) -> Result<(), String> {
    match obj {
        Obj::Unit | Obj::Scalar(_) | Obj::Index(_) | Obj::Theory(_) => Ok(()),
        Obj::Named(n) => {
            if theory.objects.contains(n) {
                Ok(())
            } else {
                Err(format!(
                    "object `{n}` is not declared in target theory `{}`",
                    theory.name
                ))
            }
        }
        Obj::Tensor(a, b) | Obj::DirectSum(a, b) | Obj::Hom(a, b) => {
            check_obj_declared(theory, a)?;
            check_obj_declared(theory, b)
        }
        Obj::Dual(a) | Obj::Forall { body: a, .. } => check_obj_declared(theory, a),
    }
}

/// Route a realization by the generators its images actually use. A surface
/// theory may contain both local fields and MPOs. A mixed expression must
/// never be discharged by checking just its MPO factors.
pub fn is_mpo_realization(module: &CoreModule, real: &CoreRealize) -> bool {
    let Some(dst) = module.theories.get(&real.target_theory) else {
        return false;
    };
    if !dst
        .generators
        .values()
        .any(|g| matches!(g.algebra, Some(GenAlgebra::MpoLoop { .. })))
    {
        return false;
    }
    let Some(src) = module.theories.get(&real.source_theory) else {
        return false;
    };
    let Ok(completed) = real.completed(src, dst) else {
        return false;
    };
    realization_targets(dst, &completed).is_some_and(|used| {
        !used.is_empty()
            && used.iter().all(|g| {
                matches!(
                    dst.generators.get(g).and_then(|d| d.algebra.as_ref()),
                    Some(GenAlgebra::MpoLoop { .. })
                )
            })
    })
}

/// Target generators actually used by the realization. A recursive or
/// unresolved definition cannot be treated as an empty set of operators.
pub fn realization_targets(dst: &CoreTheory, real: &CoreRealize) -> Option<BTreeSet<SmolStr>> {
    let mut used = BTreeSet::new();
    for image in real.gen_map.values() {
        let image = expand_defs_in_term(dst, image, &BTreeSet::new(), 0);
        used.extend(image.generator_names().cloned());
        let mut vars = BTreeSet::new();
        free_vars(&image, &mut vars);
        if vars.iter().any(|v| dst.defs.contains_key(v)) {
            return None;
        }
        used.extend(vars.into_iter().filter(|v| dst.generators.contains_key(v)));
    }
    Some(used)
}

/// Expand theory-local definitions without substituting shadowed variables.
pub fn expand_defs_in_term(
    theory: &CoreTheory,
    term: &CoreTerm,
    bound: &BTreeSet<SmolStr>,
    depth: usize,
) -> CoreTerm {
    if depth > 32 {
        return term.clone();
    }
    match term {
        CoreTerm::Var(v) => {
            if !bound.contains(v) {
                if let Some(def) = theory.defs.get(v) {
                    return expand_defs_in_term(theory, def, &BTreeSet::new(), depth + 1);
                }
                // check_term also accepts a bare, nullary generator as a Var.
                // Canonicalize before mapping so target names cannot capture it.
                if theory
                    .generators
                    .get(v)
                    .is_some_and(|g| g.index_params.is_empty())
                {
                    return CoreTerm::generator(v.clone(), vec![]);
                }
            }
            term.clone()
        }
        CoreTerm::Comp(a, b) => CoreTerm::comp(
            expand_defs_in_term(theory, a, bound, depth + 1),
            expand_defs_in_term(theory, b, bound, depth + 1),
        ),
        CoreTerm::Tensor(a, b) => CoreTerm::tensor(
            expand_defs_in_term(theory, a, bound, depth + 1),
            expand_defs_in_term(theory, b, bound, depth + 1),
        ),
        CoreTerm::Add(a, b) => CoreTerm::plus(
            expand_defs_in_term(theory, a, bound, depth + 1),
            expand_defs_in_term(theory, b, bound, depth + 1),
        ),
        CoreTerm::Scale { coeff, body } => CoreTerm::scale(
            coeff.clone(),
            expand_defs_in_term(theory, body, bound, depth + 1),
        ),
        CoreTerm::Adj(body) => CoreTerm::adj(expand_defs_in_term(theory, body, bound, depth + 1)),
        CoreTerm::Trace { traced, body } => CoreTerm::trace(
            traced.clone(),
            expand_defs_in_term(theory, body, bound, depth + 1),
        ),
        CoreTerm::Lam {
            param,
            param_ty,
            body,
        } => {
            let mut next = bound.clone();
            next.insert(param.clone());
            CoreTerm::Lam {
                param: param.clone(),
                param_ty: param_ty.clone(),
                body: Box::new(expand_defs_in_term(theory, body, &next, depth + 1)),
            }
        }
        CoreTerm::App { func, arg } => CoreTerm::App {
            func: Box::new(expand_defs_in_term(theory, func, bound, depth + 1)),
            arg: Box::new(expand_defs_in_term(theory, arg, bound, depth + 1)),
        },
        CoreTerm::Sum {
            binder,
            domain,
            body,
        } => {
            let mut next = bound.clone();
            next.insert(binder.clone());
            CoreTerm::Sum {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(expand_defs_in_term(theory, body, &next, depth + 1)),
            }
        }
        CoreTerm::Prod {
            binder,
            domain,
            body,
        } => {
            let mut next = bound.clone();
            next.insert(binder.clone());
            CoreTerm::Prod {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(expand_defs_in_term(theory, body, &next, depth + 1)),
            }
        }
        _ => term.clone(),
    }
}

fn verify_target_relation_equiv(
    dst: &CoreTheory,
    params: &[(SmolStr, Obj)],
    lhs: &CoreTerm,
    rhs: &CoreTerm,
    prover: Option<&ExactEquivProver<'_>>,
) -> bool {
    let bound: BTreeSet<SmolStr> = params.iter().map(|(p, _)| p.clone()).collect();
    let lhs_exp = expand_defs_in_term(dst, lhs, &bound, 0);
    let rhs_exp = expand_defs_in_term(dst, rhs, &bound, 0);

    if params.is_empty()
        && let Some(verdict) = CanonicalAlgebraCarrier::try_decide_equal(dst, &lhs_exp, &rhs_exp)
    {
        return verdict;
    }

    let lhs_norm = MonoidalLinearCarrier
        .normalize(dst, &lhs_exp)
        .unwrap_or_else(|_| lhs_exp.clone());
    let rhs_norm = MonoidalLinearCarrier
        .normalize(dst, &rhs_exp)
        .unwrap_or_else(|_| rhs_exp.clone());
    if lhs_norm == rhs_norm {
        return true;
    }

    if params.is_empty()
        && let (Ok(cl), Ok(cr)) = (
            CanonicalAlgebraCarrier.normalize(dst, &lhs_norm),
            CanonicalAlgebraCarrier.normalize(dst, &rhs_norm),
        )
        && cl == cr
    {
        return true;
    }

    // Direct match against a declared exact relation or exact rule in the target theory.
    let normalize = |term: &CoreTerm| {
        MonoidalLinearCarrier
            .normalize(dst, &expand_defs_in_term(dst, term, &BTreeSet::new(), 0))
            .unwrap_or_else(|_| term.clone())
    };
    for (_, _, left, right) in dst.closed_laws() {
        let (rl, rr) = (normalize(left), normalize(right));
        if (lhs_norm == rl && rhs_norm == rr) || (lhs_norm == rr && rhs_norm == rl) {
            return true;
        }
    }

    if let Some(p) = prover
        && p(dst, params, &lhs_norm, &rhs_norm)
    {
        return true;
    }

    false
}

fn term_is_hermitian(theory: &CoreTheory, term: &CoreTerm) -> bool {
    match term {
        CoreTerm::Id(_) => true,
        CoreTerm::Zero { dom, cod } => dom.normalize_monoidal() == cod.normalize_monoidal(),
        CoreTerm::Gen { name, .. } => theory.generators.get(name).is_some_and(|g| g.hermitian),
        CoreTerm::Add(a, b) | CoreTerm::Tensor(a, b) => {
            term_is_hermitian(theory, a) && term_is_hermitian(theory, b)
        }
        CoreTerm::Scale { coeff, body } => {
            coeff.conj() == *coeff && term_is_hermitian(theory, body)
        }
        CoreTerm::Comp(a, b) => {
            matches!((a.as_ref(), b.as_ref()), (CoreTerm::Adj(x), y) if x.as_ref() == y)
                || matches!((a.as_ref(), b.as_ref()), (x, CoreTerm::Adj(y)) if x == y.as_ref())
        }
        _ => false,
    }
}

fn term_is_unitary(theory: &CoreTheory, term: &CoreTerm) -> bool {
    match term {
        CoreTerm::Id(_) | CoreTerm::Braid { .. } => true,
        CoreTerm::Zero { .. } => false,
        CoreTerm::Gen { name, .. } => theory.generators.get(name).is_some_and(|g| g.unitary),
        CoreTerm::Adj(inner) => term_is_unitary(theory, inner),
        CoreTerm::Comp(a, b) | CoreTerm::Tensor(a, b) => {
            term_is_unitary(theory, a) && term_is_unitary(theory, b)
        }
        _ => false,
    }
}

/// Authoritative module-wide check across all theories, global rules, derives, and realizations.
pub fn check_module(module: &CoreModule) -> Result<(), Vec<CheckError>> {
    check_module_with_host(module, None, &[])
}

/// Same as [`check_module`], with the host's normalizers and an optional exact equational
/// prover for strict realization relation verification.
pub fn check_module_with_host(
    module: &CoreModule,
    prover: Option<&ExactEquivProver<'_>>,
    carriers: HostCarriers<'_>,
) -> Result<(), Vec<CheckError>> {
    let mut errors = Vec::new();
    for theory in module.theories.values() {
        if let Err(es) = check_theory(theory) {
            errors.extend(es);
        }
    }
    for derive in &module.global_derives {
        let Some(theory) = module.theories.get(&derive.theory) else {
            errors.push(CheckError::new(
                "C0305",
                derive.name.clone(),
                format!(
                    "derive `{}` references unknown theory `{}`",
                    derive.name, derive.theory
                ),
            ));
            continue;
        };
        if let Err(e) = check_term(theory, &TypeEnv::default(), &derive.start) {
            errors.push(e);
        }
    }
    let mut seen_transforms = BTreeSet::new();
    for tr in &module.global_transforms {
        if !seen_transforms.insert(tr.name.clone()) {
            errors.push(CheckError::new(
                "C0306",
                tr.name.clone(),
                format!("duplicate transform name `{}` in module", tr.name),
            ));
        }
        if !module.theories.contains_key(&tr.input_theory) {
            errors.push(CheckError::new(
                "C0305",
                tr.name.clone(),
                format!(
                    "transform `{}` references unknown input theory `{}`",
                    tr.name, tr.input_theory
                ),
            ));
        }
        if !module.theories.contains_key(&tr.output_theory) {
            errors.push(CheckError::new(
                "C0305",
                tr.name.clone(),
                format!(
                    "transform `{}` references unknown output theory `{}`",
                    tr.name, tr.output_theory
                ),
            ));
        }
    }
    let mut checked_reals = BTreeSet::new();
    for real in module.realizations() {
        if !checked_reals.insert(&real.name) {
            errors.push(CheckError::new(
                "C0306",
                real.name.clone(),
                format!("conflicting realization declarations named `{}`", real.name),
            ));
        }
        if let Err(es) = check_realization_with_prover(module, real, prover) {
            errors.extend(es);
        }
    }
    for derive in &module.global_derives {
        for step in &derive.steps {
            if let DeriveStep::Normalize { carrier } = step
                && let Err(unknown) = find_carrier(carriers, carrier)
            {
                errors.push(CheckError::new(
                    "C0305",
                    derive.name.clone(),
                    format!("derive `{}`: {unknown}", derive.name),
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
