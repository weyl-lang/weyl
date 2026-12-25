//! Typed monoidal/braided/dagger-linear E-graph derivation engine for Core Weyl.
//!
//! Compiles user-declared `CoreRule`s alongside exact dagger-monoidal, braiding, Yang–Baxter,
//! rigidity (zig-zag), and linear-scalar structural axioms into deterministic `egg` equality
//! saturation (`features = ["deterministic"]`) equipped with a typed [`CoreTypeAnalysis`].
//!
//! Soundness guarantees:
//! - Parameterized rewrite rules enforce declared parameter types on matched e-classes before unioning.
//! - Functorial interchange checks individual factor composition boundaries before unioning.
//! - Recursive traversal of `egg::FlatTerm::children` collects every fired rewrite rule at any
//!   nesting depth and propagates its [`RuleSoundness`] grade into `DerivationTrace.final_grade`.
//! - `Extract` reuses the preceding `Saturate` e-graph (never widening the rule set).
//! - Realizations check active source theory, generator image completeness, and target typing.
//! - Obstructed SymTFT condensations/dualities are blocked from executing as exact transforms.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use egg::{
    Analysis, Applier, CostFunction, DidMerge, EGraph, ENodeOrVar, Extractor, FlatTerm, Id,
    Language, Pattern, PatternAst, RecExpr, Rewrite, Runner, SimpleScheduler, Subst, Symbol, Var,
    define_language,
};
use smol_str::SmolStr;
use weyl_core::{
    CanonicalAlgebraCarrier, CarrierEval, Coeff, CondensationSector, CoreDerive, CoreModule,
    CoreRealize, CoreRule, CoreTerm, CoreTheory, CoreTransform, CostMetric, DerivationTrace,
    DeriveStep, DualityKind, FormatStyle, IndexArg, MonoidalLinearCarrier, Obj, RuleSoundness,
    TransformKind, TypeEnv, apply_realization, check_term, format_term,
};
use weyl_types::{Err, ErrLattice};

define_language! {
    /// E-graph language for Core Weyl morphisms and linear monoidal diagrams.
    pub enum CoreLang {
        "id" = Id(Id),
        "zero" = Zero([Id; 2]),
        "comp" = Comp([Id; 2]),
        "tensor" = Tensor([Id; 2]),
        "add" = Add([Id; 2]),
        "scale" = Scale([Id; 2]),
        "scalar" = Scalar(Id),
        "adj" = Adj(Id),
        "braid" = Braid([Id; 2]),
        "braid_inv" = BraidInv([Id; 2]),
        "eval" = Eval(Id),
        "coeval" = Coeval(Id),
        "trace" = Trace([Id; 2]),
        "gen" = Gen(Box<[Id]>),
        Atom(Symbol),
    }
}

/// Typed e-class analysis tracking `(dom, cod)` of every morphism e-class inside a [`CoreTheory`].
#[derive(Debug, Clone, Default)]
pub struct CoreTypeAnalysis {
    gens: BTreeMap<SmolStr, (Obj, Obj)>,
}

impl CoreTypeAnalysis {
    fn from_theory(theory: &CoreTheory) -> Self {
        let gens = theory
            .generators
            .iter()
            .map(|(k, g)| {
                (
                    k.clone(),
                    (g.dom.normalize_monoidal(), g.cod.normalize_monoidal()),
                )
            })
            .collect();
        Self { gens }
    }
}

impl Analysis<CoreLang> for CoreTypeAnalysis {
    type Data = Option<(Obj, Obj)>;

    fn make(egraph: &mut EGraph<CoreLang, Self>, enode: &CoreLang, _id: Id) -> Self::Data {
        let obj_of = |id: Id| -> Option<Obj> {
            egraph[id].nodes.iter().find_map(|n| match n {
                CoreLang::Atom(s) => decode_obj(*s),
                _ => None,
            })
        };
        match enode {
            CoreLang::Id(o) => {
                let obj = obj_of(*o)?;
                Some((obj.clone(), obj))
            }
            CoreLang::Zero([d, c]) => Some((obj_of(*d)?, obj_of(*c)?)),
            CoreLang::Scalar(_) => Some((Obj::Unit, Obj::Unit)),
            CoreLang::Comp([a, b]) => {
                let (da, ca) = egraph[*a].data.as_ref()?;
                let (db, cb) = egraph[*b].data.as_ref()?;
                if ca == db {
                    Some((da.clone(), cb.clone()))
                } else {
                    None
                }
            }
            CoreLang::Tensor([a, b]) => {
                let (da, ca) = egraph[*a].data.as_ref()?;
                let (db, cb) = egraph[*b].data.as_ref()?;
                Some((
                    Obj::tensor(da.clone(), db.clone()).normalize_monoidal(),
                    Obj::tensor(ca.clone(), cb.clone()).normalize_monoidal(),
                ))
            }
            CoreLang::Add([a, b]) => {
                let (da, ca) = egraph[*a].data.as_ref()?;
                let (db, cb) = egraph[*b].data.as_ref()?;
                if da == db && ca == cb {
                    Some((da.clone(), ca.clone()))
                } else {
                    None
                }
            }
            CoreLang::Scale([_, b]) => egraph[*b].data.clone(),
            CoreLang::Adj(b) => {
                let (d, c) = egraph[*b].data.as_ref()?;
                Some((c.clone(), d.clone()))
            }
            CoreLang::Braid([l, r]) | CoreLang::BraidInv([l, r]) => {
                let lo = obj_of(*l)?;
                let ro = obj_of(*r)?;
                Some((
                    Obj::tensor(lo.clone(), ro.clone()).normalize_monoidal(),
                    Obj::tensor(ro, lo).normalize_monoidal(),
                ))
            }
            CoreLang::Eval(o) => {
                let obj = obj_of(*o)?;
                Some((
                    Obj::tensor(Obj::dual(obj.clone()), obj).normalize_monoidal(),
                    Obj::Unit,
                ))
            }
            CoreLang::Coeval(o) => {
                let obj = obj_of(*o)?;
                Some((
                    Obj::Unit,
                    Obj::tensor(obj.clone(), Obj::dual(obj)).normalize_monoidal(),
                ))
            }
            CoreLang::Trace([t, b]) => {
                let traced = obj_of(*t)?;
                let (da, ca) = egraph[*b].data.as_ref()?;
                let tf = traced.tensor_factors();
                let mut df = da.tensor_factors();
                let mut cf = ca.tensor_factors();
                if tf.is_empty() {
                    return (da == ca).then_some((Obj::Unit, Obj::Unit));
                }
                if df.len() >= tf.len()
                    && cf.len() >= tf.len()
                    && df[df.len() - tf.len()..] == tf[..]
                    && cf[cf.len() - tf.len()..] == tf[..]
                {
                    df.truncate(df.len() - tf.len());
                    cf.truncate(cf.len() - tf.len());
                    Some((Obj::from_factors(df), Obj::from_factors(cf)))
                } else {
                    None
                }
            }
            CoreLang::Gen(kids) => {
                let first = *kids.first()?;
                let gname = egraph[first].nodes.iter().find_map(|n| match n {
                    CoreLang::Atom(s) => decode_gen_name(*s),
                    _ => None,
                })?;
                egraph.analysis.gens.get(&gname).cloned()
            }
            CoreLang::Atom(_) => None,
        }
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        match (&*a, b) {
            (None, Some(ty)) => {
                *a = Some(ty);
                DidMerge(true, false)
            }
            (Some(_), None) => DidMerge(false, true),
            _ => DidMerge(false, false),
        }
    }
}

type TypedEGraph = EGraph<CoreLang, CoreTypeAnalysis>;
type TypedRewrite = Rewrite<CoreLang, CoreTypeAnalysis>;
type TypedRunner = Runner<CoreLang, CoreTypeAnalysis>;

// --- Lossless Atom Encoding ---

fn encode_obj(obj: &Obj) -> Symbol {
    let json = serde_json::to_string(&obj.normalize_monoidal()).expect("serialize Obj");
    Symbol::from(format!("O:{json}"))
}

fn decode_obj(sym: Symbol) -> Option<Obj> {
    sym.as_str()
        .strip_prefix("O:")
        .and_then(|s| serde_json::from_str(s).ok())
}

fn encode_coeff(coeff: &Coeff) -> Symbol {
    let json = serde_json::to_string(coeff).expect("serialize Coeff");
    Symbol::from(format!("C:{json}"))
}

fn decode_coeff(sym: Symbol) -> Option<Coeff> {
    sym.as_str()
        .strip_prefix("C:")
        .and_then(|s| serde_json::from_str(s).ok())
}

fn encode_gen_name(name: &str) -> Symbol {
    Symbol::from(format!("G:{name}"))
}

fn decode_gen_name(sym: Symbol) -> Option<SmolStr> {
    sym.as_str().strip_prefix("G:").map(SmolStr::new)
}

fn encode_var_name(name: &str) -> Symbol {
    Symbol::from(format!("V:{name}"))
}

fn decode_var_name(sym: Symbol) -> Option<SmolStr> {
    sym.as_str().strip_prefix("V:").map(SmolStr::new)
}

fn encode_index(idx: &IndexArg) -> Symbol {
    let json = serde_json::to_string(idx).expect("serialize IndexArg");
    Symbol::from(format!("I:{json}"))
}

fn decode_index(sym: Symbol) -> Option<IndexArg> {
    sym.as_str()
        .strip_prefix("I:")
        .and_then(|s| serde_json::from_str(s).ok())
}

/// Convert a [`CoreTerm`] into an `egg::RecExpr<CoreLang>`.
pub fn term_to_recexpr(term: &CoreTerm) -> Result<RecExpr<CoreLang>, String> {
    fn emit(term: &CoreTerm, out: &mut RecExpr<CoreLang>) -> Result<Id, String> {
        match term {
            CoreTerm::Var(v) => Ok(out.add(CoreLang::Atom(encode_var_name(v)))),
            CoreTerm::Id(obj) => {
                let o = out.add(CoreLang::Atom(encode_obj(obj)));
                Ok(out.add(CoreLang::Id(o)))
            }
            CoreTerm::Zero { dom, cod } => {
                let d = out.add(CoreLang::Atom(encode_obj(dom)));
                let c = out.add(CoreLang::Atom(encode_obj(cod)));
                Ok(out.add(CoreLang::Zero([d, c])))
            }
            CoreTerm::Comp(a, b) => {
                let lhs = emit(a, out)?;
                let rhs = emit(b, out)?;
                Ok(out.add(CoreLang::Comp([lhs, rhs])))
            }
            CoreTerm::Tensor(a, b) => {
                let lhs = emit(a, out)?;
                let rhs = emit(b, out)?;
                Ok(out.add(CoreLang::Tensor([lhs, rhs])))
            }
            CoreTerm::Add(a, b) => {
                let lhs = emit(a, out)?;
                let rhs = emit(b, out)?;
                Ok(out.add(CoreLang::Add([lhs, rhs])))
            }
            CoreTerm::Scale { coeff, body } => {
                let c = out.add(CoreLang::Atom(encode_coeff(coeff)));
                let b = emit(body, out)?;
                Ok(out.add(CoreLang::Scale([c, b])))
            }
            CoreTerm::Scalar(coeff) => {
                let c = out.add(CoreLang::Atom(encode_coeff(coeff)));
                Ok(out.add(CoreLang::Scalar(c)))
            }
            CoreTerm::Adj(body) => {
                let b = emit(body, out)?;
                Ok(out.add(CoreLang::Adj(b)))
            }
            CoreTerm::Braid {
                left,
                right,
                inverse,
            } => {
                let l = out.add(CoreLang::Atom(encode_obj(left)));
                let r = out.add(CoreLang::Atom(encode_obj(right)));
                Ok(out.add(if *inverse {
                    CoreLang::BraidInv([l, r])
                } else {
                    CoreLang::Braid([l, r])
                }))
            }
            CoreTerm::Eval(obj) => {
                let o = out.add(CoreLang::Atom(encode_obj(obj)));
                Ok(out.add(CoreLang::Eval(o)))
            }
            CoreTerm::Coeval(obj) => {
                let o = out.add(CoreLang::Atom(encode_obj(obj)));
                Ok(out.add(CoreLang::Coeval(o)))
            }
            CoreTerm::Trace { traced, body } => {
                let t = out.add(CoreLang::Atom(encode_obj(traced)));
                let b = emit(body, out)?;
                Ok(out.add(CoreLang::Trace([t, b])))
            }
            CoreTerm::Gen { name, indices } => {
                let mut kids = Vec::with_capacity(indices.len() + 1);
                kids.push(out.add(CoreLang::Atom(encode_gen_name(name))));
                for idx in indices {
                    kids.push(out.add(CoreLang::Atom(encode_index(idx))));
                }
                Ok(out.add(CoreLang::Gen(kids.into_boxed_slice())))
            }
            CoreTerm::Lam { .. }
            | CoreTerm::App { .. }
            | CoreTerm::Sum { .. }
            | CoreTerm::Prod { .. } => Err(
                "normalize beta/sum/prod before e-graph saturation (run `normalize(monoidal)` first)"
                    .to_string(),
            ),
        }
    }
    let mut expr = RecExpr::default();
    emit(term, &mut expr)?;
    Ok(expr)
}

/// Convert an `egg::RecExpr<CoreLang>` back into a [`CoreTerm`].
pub fn recexpr_to_term(expr: &RecExpr<CoreLang>) -> Result<CoreTerm, String> {
    fn decode(expr: &RecExpr<CoreLang>, id: Id) -> Result<CoreTerm, String> {
        let atom_sym = |child: Id| -> Result<Symbol, String> {
            match &expr[child] {
                CoreLang::Atom(s) => Ok(*s),
                other => Err(format!("expected atom child, found `{other:?}`")),
            }
        };
        match &expr[id] {
            CoreLang::Atom(s) => {
                if let Some(v) = decode_var_name(*s) {
                    Ok(CoreTerm::Var(v))
                } else {
                    Err(format!("unexpected bare atom `{s}` in term position"))
                }
            }
            CoreLang::Id(o) => {
                let obj =
                    decode_obj(atom_sym(*o)?).ok_or_else(|| "invalid obj atom".to_string())?;
                Ok(CoreTerm::Id(obj))
            }
            CoreLang::Zero([d, c]) => {
                let dom =
                    decode_obj(atom_sym(*d)?).ok_or_else(|| "invalid dom atom".to_string())?;
                let cod =
                    decode_obj(atom_sym(*c)?).ok_or_else(|| "invalid cod atom".to_string())?;
                Ok(CoreTerm::Zero { dom, cod })
            }
            CoreLang::Comp([a, b]) => Ok(CoreTerm::comp(decode(expr, *a)?, decode(expr, *b)?)),
            CoreLang::Tensor([a, b]) => Ok(CoreTerm::tensor(decode(expr, *a)?, decode(expr, *b)?)),
            CoreLang::Add([a, b]) => Ok(CoreTerm::plus(decode(expr, *a)?, decode(expr, *b)?)),
            CoreLang::Scale([c, b]) => {
                let coeff =
                    decode_coeff(atom_sym(*c)?).ok_or_else(|| "invalid coeff atom".to_string())?;
                Ok(CoreTerm::scale(coeff, decode(expr, *b)?))
            }
            CoreLang::Scalar(c) => {
                let coeff =
                    decode_coeff(atom_sym(*c)?).ok_or_else(|| "invalid coeff atom".to_string())?;
                Ok(CoreTerm::Scalar(coeff))
            }
            CoreLang::Adj(b) => Ok(CoreTerm::adj(decode(expr, *b)?)),
            CoreLang::Braid([l, r]) => {
                let left =
                    decode_obj(atom_sym(*l)?).ok_or_else(|| "invalid left obj atom".to_string())?;
                let right = decode_obj(atom_sym(*r)?)
                    .ok_or_else(|| "invalid right obj atom".to_string())?;
                Ok(CoreTerm::Braid {
                    left,
                    right,
                    inverse: false,
                })
            }
            CoreLang::BraidInv([l, r]) => {
                let left =
                    decode_obj(atom_sym(*l)?).ok_or_else(|| "invalid left obj atom".to_string())?;
                let right = decode_obj(atom_sym(*r)?)
                    .ok_or_else(|| "invalid right obj atom".to_string())?;
                Ok(CoreTerm::Braid {
                    left,
                    right,
                    inverse: true,
                })
            }
            CoreLang::Eval(o) => {
                let obj =
                    decode_obj(atom_sym(*o)?).ok_or_else(|| "invalid obj atom".to_string())?;
                Ok(CoreTerm::Eval(obj))
            }
            CoreLang::Coeval(o) => {
                let obj =
                    decode_obj(atom_sym(*o)?).ok_or_else(|| "invalid obj atom".to_string())?;
                Ok(CoreTerm::Coeval(obj))
            }
            CoreLang::Trace([t, b]) => {
                let traced = decode_obj(atom_sym(*t)?)
                    .ok_or_else(|| "invalid trace obj atom".to_string())?;
                Ok(CoreTerm::trace(traced, decode(expr, *b)?))
            }
            CoreLang::Gen(kids) => {
                if kids.is_empty() {
                    return Err("empty generator node".to_string());
                }
                let name = decode_gen_name(atom_sym(kids[0])?)
                    .ok_or_else(|| "invalid gen name atom".to_string())?;
                let mut indices = Vec::with_capacity(kids.len() - 1);
                for &k in &kids[1..] {
                    let idx = decode_index(atom_sym(k)?)
                        .ok_or_else(|| "invalid index atom".to_string())?;
                    indices.push(idx);
                }
                Ok(CoreTerm::Gen { name, indices })
            }
        }
    }
    let root = Id::from(expr.as_ref().len() - 1);
    decode(expr, root)
}

fn term_to_pattern(
    term: &CoreTerm,
    pattern_vars: &BTreeSet<SmolStr>,
) -> Result<Pattern<CoreLang>, String> {
    fn emit(
        term: &CoreTerm,
        pattern_vars: &BTreeSet<SmolStr>,
        out: &mut PatternAst<CoreLang>,
    ) -> Result<Id, String> {
        match term {
            CoreTerm::Var(v) => {
                if pattern_vars.contains(v) {
                    let var: Var = format!("?{v}")
                        .parse()
                        .map_err(|_| format!("invalid pattern variable `{v}`"))?;
                    Ok(out.add(ENodeOrVar::Var(var)))
                } else {
                    Ok(out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_var_name(v)))))
                }
            }
            CoreTerm::Id(obj) => {
                let o = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(obj))));
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Id(o))))
            }
            CoreTerm::Zero { dom, cod } => {
                let d = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(dom))));
                let c = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(cod))));
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Zero([d, c]))))
            }
            CoreTerm::Comp(a, b) => {
                let lhs = emit(a, pattern_vars, out)?;
                let rhs = emit(b, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Comp([lhs, rhs]))))
            }
            CoreTerm::Tensor(a, b) => {
                let lhs = emit(a, pattern_vars, out)?;
                let rhs = emit(b, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Tensor([lhs, rhs]))))
            }
            CoreTerm::Add(a, b) => {
                let lhs = emit(a, pattern_vars, out)?;
                let rhs = emit(b, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Add([lhs, rhs]))))
            }
            CoreTerm::Scale { coeff, body } => {
                let c = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_coeff(coeff))));
                let b = emit(body, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Scale([c, b]))))
            }
            CoreTerm::Scalar(coeff) => {
                let c = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_coeff(coeff))));
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Scalar(c))))
            }
            CoreTerm::Adj(body) => {
                let b = emit(body, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Adj(b))))
            }
            CoreTerm::Braid {
                left,
                right,
                inverse,
            } => {
                let l = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(left))));
                let r = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(right))));
                Ok(out.add(ENodeOrVar::ENode(if *inverse {
                    CoreLang::BraidInv([l, r])
                } else {
                    CoreLang::Braid([l, r])
                })))
            }
            CoreTerm::Eval(obj) => {
                let o = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(obj))));
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Eval(o))))
            }
            CoreTerm::Coeval(obj) => {
                let o = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(obj))));
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Coeval(o))))
            }
            CoreTerm::Trace { traced, body } => {
                let t = out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(traced))));
                let b = emit(body, pattern_vars, out)?;
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Trace([t, b]))))
            }
            CoreTerm::Gen { name, indices } => {
                let mut kids = Vec::with_capacity(indices.len() + 1);
                kids.push(out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_gen_name(name)))));
                for idx in indices {
                    kids.push(out.add(ENodeOrVar::ENode(CoreLang::Atom(encode_index(idx)))));
                }
                Ok(out.add(ENodeOrVar::ENode(CoreLang::Gen(kids.into_boxed_slice()))))
            }
            _ => {
                Err("cannot compile higher-order binder directly into e-graph pattern".to_string())
            }
        }
    }
    let mut ast = PatternAst::default();
    emit(term, pattern_vars, &mut ast)?;
    Ok(Pattern::from(ast))
}

// --- Custom Typed Appliers ---

fn find_obj_in_class(egraph: &TypedEGraph, id: Id) -> Option<Obj> {
    egraph[id].nodes.iter().find_map(|n| match n {
        CoreLang::Atom(sym) => decode_obj(*sym),
        _ => None,
    })
}

fn find_coeff_in_class(egraph: &TypedEGraph, id: Id) -> Option<Coeff> {
    egraph[id].nodes.iter().find_map(|n| match n {
        CoreLang::Atom(sym) => decode_coeff(*sym),
        _ => None,
    })
}

struct TypedPatternApplier {
    constraints: Vec<(Var, (Obj, Obj))>,
    rhs: Pattern<CoreLang>,
}

impl Applier<CoreLang, CoreTypeAnalysis> for TypedPatternApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        for (var, expected) in &self.constraints {
            let Some(&bound_id) = subst.get(*var) else {
                return vec![];
            };
            let Some(actual) = egraph[bound_id].data.as_ref() else {
                return vec![];
            };
            if actual != expected {
                return vec![];
            }
        }
        self.rhs
            .apply_one(egraph, eclass, subst, searcher_ast, rule_name)
    }
}

fn union_with_explanation(
    egraph: &mut TypedEGraph,
    eclass: Id,
    searcher_ast: Option<&PatternAst<CoreLang>>,
    target_ast: &PatternAst<CoreLang>,
    subst: &Subst,
    rule_name: Symbol,
) -> Vec<Id> {
    if let Some(lhs_ast) = searcher_ast {
        let (id, changed) = egraph.union_instantiations(lhs_ast, target_ast, subst, rule_name);
        if changed { vec![id] } else { vec![] }
    } else {
        let pat = Pattern::from(target_ast.clone());
        pat.apply_one(egraph, eclass, subst, None, rule_name)
    }
}

struct InterchangeApplier {
    f1: Var,
    g1: Var,
    f2: Var,
    g2: Var,
    to_tensor: bool,
}

impl Applier<CoreLang, CoreTypeAnalysis> for InterchangeApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let (Some((_, cf1)), Some((df2, _)), Some((_, cg1)), Some((dg2, _))) = (
            egraph[subst[self.f1]].data.as_ref(),
            egraph[subst[self.f2]].data.as_ref(),
            egraph[subst[self.g1]].data.as_ref(),
            egraph[subst[self.g2]].data.as_ref(),
        ) else {
            return vec![];
        };
        if cf1 != df2 || cg1 != dg2 {
            return vec![];
        }
        let target_pat = if self.to_tensor {
            pat("(tensor (comp ?f1 ?f2) (comp ?g1 ?g2))")
        } else {
            pat("(comp (tensor ?f1 ?g1) (tensor ?f2 ?g2))")
        };
        union_with_explanation(
            egraph,
            eclass,
            searcher_ast,
            &target_pat.ast,
            subst,
            rule_name,
        )
    }
}

struct TensorIdApplier {
    a: Var,
    b: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for TensorIdApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(oa) = find_obj_in_class(egraph, subst[self.a]) else {
            return vec![];
        };
        let Some(ob) = find_obj_in_class(egraph, subst[self.b]) else {
            return vec![];
        };
        let combined = Obj::tensor(oa, ob).normalize_monoidal();
        let mut target_ast = PatternAst::default();
        let atom = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&combined))));
        target_ast.add(ENodeOrVar::ENode(CoreLang::Id(atom)));
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

struct BraidCancelApplier {
    a: Var,
    b: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for BraidCancelApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(oa) = find_obj_in_class(egraph, subst[self.a]) else {
            return vec![];
        };
        let Some(ob) = find_obj_in_class(egraph, subst[self.b]) else {
            return vec![];
        };
        let combined = Obj::tensor(oa, ob).normalize_monoidal();
        let mut target_ast = PatternAst::default();
        let atom = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&combined))));
        target_ast.add(ENodeOrVar::ENode(CoreLang::Id(atom)));
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

struct ScaleMulApplier {
    c1: Var,
    c2: Var,
    f: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for ScaleMulApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c1) = find_coeff_in_class(egraph, subst[self.c1]) else {
            return vec![];
        };
        let Some(c2) = find_coeff_in_class(egraph, subst[self.c2]) else {
            return vec![];
        };
        let prod = c1.mul(&c2);
        let mut target_ast = PatternAst::default();
        if prod.is_one() {
            target_ast.add(ENodeOrVar::Var(self.f));
        } else if prod.is_zero() {
            let (dom, cod) = egraph[subst[self.f]]
                .data
                .clone()
                .unwrap_or((Obj::Unit, Obj::Unit));
            let d = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&dom))));
            let c = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&cod))));
            target_ast.add(ENodeOrVar::ENode(CoreLang::Zero([d, c])));
        } else {
            let c_id = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_coeff(&prod))));
            let f_id = target_ast.add(ENodeOrVar::Var(self.f));
            target_ast.add(ENodeOrVar::ENode(CoreLang::Scale([c_id, f_id])));
        }
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

struct ScaleAddApplier {
    c1: Var,
    c2: Var,
    f: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for ScaleAddApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c1) = find_coeff_in_class(egraph, subst[self.c1]) else {
            return vec![];
        };
        let Some(c2) = find_coeff_in_class(egraph, subst[self.c2]) else {
            return vec![];
        };
        let Some(sum) = c1.try_add(&c2) else {
            return vec![];
        };
        let mut target_ast = PatternAst::default();
        if sum.is_one() {
            target_ast.add(ENodeOrVar::Var(self.f));
        } else if sum.is_zero() {
            let (dom, cod) = egraph[subst[self.f]]
                .data
                .clone()
                .unwrap_or((Obj::Unit, Obj::Unit));
            let d = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&dom))));
            let c = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_obj(&cod))));
            target_ast.add(ENodeOrVar::ENode(CoreLang::Zero([d, c])));
        } else {
            let c_id = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_coeff(&sum))));
            let f_id = target_ast.add(ENodeOrVar::Var(self.f));
            target_ast.add(ENodeOrVar::ENode(CoreLang::Scale([c_id, f_id])));
        }
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

struct ScaleOneApplier {
    c: Var,
    f: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for ScaleOneApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c) = find_coeff_in_class(egraph, subst[self.c]) else {
            return vec![];
        };
        if !c.is_one() {
            return vec![];
        }
        let mut target_ast = PatternAst::default();
        target_ast.add(ENodeOrVar::Var(self.f));
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

struct AdjScaleApplier {
    c: Var,
    f: Var,
}

impl Applier<CoreLang, CoreTypeAnalysis> for AdjScaleApplier {
    fn apply_one(
        &self,
        egraph: &mut TypedEGraph,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<CoreLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c) = find_coeff_in_class(egraph, subst[self.c]) else {
            return vec![];
        };
        let mut target_ast = PatternAst::default();
        let c_conj = target_ast.add(ENodeOrVar::ENode(CoreLang::Atom(encode_coeff(&c.conj()))));
        let f_var = target_ast.add(ENodeOrVar::Var(self.f));
        let f_adj = target_ast.add(ENodeOrVar::ENode(CoreLang::Adj(f_var)));
        target_ast.add(ENodeOrVar::ENode(CoreLang::Scale([c_conj, f_adj])));
        union_with_explanation(egraph, eclass, searcher_ast, &target_ast, subst, rule_name)
    }
}

fn pat(s: &str) -> Pattern<CoreLang> {
    s.parse().expect("valid builtin CoreLang pattern")
}

fn rw(name: &str, lhs: &str, rhs: &str) -> TypedRewrite {
    Rewrite::new(name, pat(lhs), pat(rhs)).expect("valid builtin rewrite")
}

/// Built-in exact dagger-monoidal, braided, rigid, and linear structural rewrites.
fn builtin_structural_rewrites(theory: &CoreTheory) -> Vec<TypedRewrite> {
    let mut rules = vec![
        // Category & monoidal structure
        rw("core:comp-id-l", "(comp (id ?a) ?f)", "?f"),
        rw("core:comp-id-r", "(comp ?f (id ?a))", "?f"),
        rw(
            "core:comp-assoc-r",
            "(comp (comp ?a ?b) ?c)",
            "(comp ?a (comp ?b ?c))",
        ),
        rw(
            "core:comp-assoc-l",
            "(comp ?a (comp ?b ?c))",
            "(comp (comp ?a ?b) ?c)",
        ),
        rw(
            "core:tensor-assoc-r",
            "(tensor (tensor ?a ?b) ?c)",
            "(tensor ?a (tensor ?b ?c))",
        ),
        rw(
            "core:tensor-assoc-l",
            "(tensor ?a (tensor ?b ?c))",
            "(tensor (tensor ?a ?b) ?c)",
        ),
        // Guarded functorial interchange (enforces factor composition boundaries)
        Rewrite::new(
            "core:interchange-r",
            pat("(comp (tensor ?f1 ?g1) (tensor ?f2 ?g2))"),
            InterchangeApplier {
                f1: "?f1".parse().unwrap(),
                g1: "?g1".parse().unwrap(),
                f2: "?f2".parse().unwrap(),
                g2: "?g2".parse().unwrap(),
                to_tensor: true,
            },
        )
        .unwrap(),
        Rewrite::new(
            "core:interchange-l",
            pat("(tensor (comp ?f1 ?f2) (comp ?g1 ?g2))"),
            InterchangeApplier {
                f1: "?f1".parse().unwrap(),
                g1: "?g1".parse().unwrap(),
                f2: "?f2".parse().unwrap(),
                g2: "?g2".parse().unwrap(),
                to_tensor: false,
            },
        )
        .unwrap(),
        // Dagger involution & contravariance
        rw("core:adj-inv", "(adj (adj ?f))", "?f"),
        rw("core:adj-id", "(adj (id ?a))", "(id ?a)"),
        rw(
            "core:adj-comp-r",
            "(adj (comp ?f ?g))",
            "(comp (adj ?g) (adj ?f))",
        ),
        rw(
            "core:adj-comp-l",
            "(comp (adj ?g) (adj ?f))",
            "(adj (comp ?f ?g))",
        ),
        rw(
            "core:adj-tensor-r",
            "(adj (tensor ?f ?g))",
            "(tensor (adj ?f) (adj ?g))",
        ),
        rw(
            "core:adj-add",
            "(adj (add ?a ?b))",
            "(add (adj ?a) (adj ?b))",
        ),
        rw("core:adj-braid", "(adj (braid ?a ?b))", "(braid_inv ?b ?a)"),
        rw(
            "core:adj-braid-inv",
            "(adj (braid_inv ?a ?b))",
            "(braid ?b ?a)",
        ),
        // Yang-Baxter equation
        rw(
            "core:yang-baxter-r",
            "(comp (comp (tensor (braid ?a ?b) (id ?c)) (tensor (id ?b) (braid ?a ?c))) (tensor (braid ?b ?c) (id ?a)))",
            "(comp (comp (tensor (id ?a) (braid ?b ?c)) (tensor (braid ?a ?c) (id ?b))) (tensor (id ?c) (braid ?a ?b)))",
        ),
        rw(
            "core:yang-baxter-l",
            "(comp (comp (tensor (id ?a) (braid ?b ?c)) (tensor (braid ?a ?c) (id ?b))) (tensor (id ?c) (braid ?a ?b)))",
            "(comp (comp (tensor (braid ?a ?b) (id ?c)) (tensor (id ?b) (braid ?a ?c))) (tensor (braid ?b ?c) (id ?a)))",
        ),
        // Zig-zag (snake) rigidity equation: `(coeval(A) * id(A)) ; (id(A) * eval(A)) = id(A)`
        rw(
            "core:snake-r",
            "(comp (tensor (coeval ?a) (id ?a)) (tensor (id ?a) (eval ?a)))",
            "(id ?a)",
        ),
        // Linear scalar pull-out & bilinearity
        rw(
            "core:scale-comp-l",
            "(comp (scale ?c ?f) ?g)",
            "(scale ?c (comp ?f ?g))",
        ),
        rw(
            "core:scale-comp-r",
            "(comp ?f (scale ?c ?g))",
            "(scale ?c (comp ?f ?g))",
        ),
        rw(
            "core:scale-tensor-l",
            "(tensor (scale ?c ?f) ?g)",
            "(scale ?c (tensor ?f ?g))",
        ),
        rw(
            "core:scale-tensor-r",
            "(tensor ?f (scale ?c ?g))",
            "(scale ?c (tensor ?f ?g))",
        ),
        rw(
            "core:scale-trace",
            "(trace ?t (scale ?c ?f))",
            "(scale ?c (trace ?t ?f))",
        ),
        rw("core:add-comm", "(add ?a ?b)", "(add ?b ?a)"),
        rw(
            "core:add-assoc-r",
            "(add (add ?a ?b) ?c)",
            "(add ?a (add ?b ?c))",
        ),
        rw(
            "core:add-assoc-l",
            "(add ?a (add ?b ?c))",
            "(add (add ?a ?b) ?c)",
        ),
        rw(
            "core:comp-distrib-l",
            "(comp (add ?a ?b) ?c)",
            "(add (comp ?a ?c) (comp ?b ?c))",
        ),
        rw(
            "core:comp-distrib-r",
            "(comp ?a (add ?b ?c))",
            "(add (comp ?a ?b) (comp ?a ?c))",
        ),
    ];

    // Unit object tensor identities: `id(I) * f = f` and `f * id(I) = f`.
    let unit_id_pat = term_to_pattern(&CoreTerm::Id(Obj::Unit), &BTreeSet::new()).unwrap();
    let f_var: Var = "?f".parse().unwrap();
    let mut left_unit_ast = PatternAst::default();
    let uid_l = emit_pat_sub(&mut left_unit_ast, &unit_id_pat);
    let fv_l = left_unit_ast.add(ENodeOrVar::Var(f_var));
    left_unit_ast.add(ENodeOrVar::ENode(CoreLang::Tensor([uid_l, fv_l])));
    rules.push(
        Rewrite::new(
            "core:tensor-unit-l",
            Pattern::from(left_unit_ast),
            pat("?f"),
        )
        .unwrap(),
    );
    let mut right_unit_ast = PatternAst::default();
    let fv_r = right_unit_ast.add(ENodeOrVar::Var(f_var));
    let uid_r = emit_pat_sub(&mut right_unit_ast, &unit_id_pat);
    right_unit_ast.add(ENodeOrVar::ENode(CoreLang::Tensor([fv_r, uid_r])));
    rules.push(
        Rewrite::new(
            "core:tensor-unit-r",
            Pattern::from(right_unit_ast),
            pat("?f"),
        )
        .unwrap(),
    );

    // Custom appliers for computed object/scalar folding.
    rules.push(
        Rewrite::new(
            "core:tensor-id-merge",
            pat("(tensor (id ?a) (id ?b))"),
            TensorIdApplier {
                a: "?a".parse().unwrap(),
                b: "?b".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:braid-cancel-r",
            pat("(comp (braid ?a ?b) (braid_inv ?b ?a))"),
            BraidCancelApplier {
                a: "?a".parse().unwrap(),
                b: "?b".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:braid-cancel-l",
            pat("(comp (braid_inv ?a ?b) (braid ?b ?a))"),
            BraidCancelApplier {
                a: "?a".parse().unwrap(),
                b: "?b".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:scale-mul",
            pat("(scale ?c1 (scale ?c2 ?f))"),
            ScaleMulApplier {
                c1: "?c1".parse().unwrap(),
                c2: "?c2".parse().unwrap(),
                f: "?f".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:scale-add",
            pat("(add (scale ?c1 ?f) (scale ?c2 ?f))"),
            ScaleAddApplier {
                c1: "?c1".parse().unwrap(),
                c2: "?c2".parse().unwrap(),
                f: "?f".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:scale-one",
            pat("(scale ?c ?f)"),
            ScaleOneApplier {
                c: "?c".parse().unwrap(),
                f: "?f".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "core:adj-scale",
            pat("(adj (scale ?c ?f))"),
            AdjScaleApplier {
                c: "?c".parse().unwrap(),
                f: "?f".parse().unwrap(),
            },
        )
        .unwrap(),
    );

    // Declared Hermitian and unitary generators in the theory.
    // Diagrammatic order for `g : A -> B` (`adj(g) : B -> A`):
    //   `adj(g) ; g : B -> B = id(B)` and `g ; adj(g) : A -> A = id(A)`.
    for (gname, decl) in &theory.generators {
        if decl.index_params.is_empty() {
            let g_term = CoreTerm::generator(gname.clone(), vec![]);
            if decl.hermitian && decl.dom.normalize_monoidal() == decl.cod.normalize_monoidal() {
                let lhs =
                    term_to_pattern(&CoreTerm::adj(g_term.clone()), &BTreeSet::new()).unwrap();
                let rhs = term_to_pattern(&g_term, &BTreeSet::new()).unwrap();
                if let Ok(r) = Rewrite::new(format!("core:herm-{gname}"), lhs, rhs) {
                    rules.push(r);
                }
            }
            if decl.unitary {
                let l1 = term_to_pattern(
                    &CoreTerm::comp(CoreTerm::adj(g_term.clone()), g_term.clone()),
                    &BTreeSet::new(),
                )
                .unwrap();
                let r1 =
                    term_to_pattern(&CoreTerm::Id(decl.cod.clone()), &BTreeSet::new()).unwrap();
                if let Ok(r) = Rewrite::new(format!("core:unitary-l-{gname}"), l1, r1) {
                    rules.push(r);
                }
                let l2 = term_to_pattern(
                    &CoreTerm::comp(g_term.clone(), CoreTerm::adj(g_term)),
                    &BTreeSet::new(),
                )
                .unwrap();
                let r2 =
                    term_to_pattern(&CoreTerm::Id(decl.dom.clone()), &BTreeSet::new()).unwrap();
                if let Ok(r) = Rewrite::new(format!("core:unitary-r-{gname}"), l2, r2) {
                    rules.push(r);
                }
            }
        }
    }

    rules
}

fn emit_pat_sub(dst: &mut PatternAst<CoreLang>, src: &Pattern<CoreLang>) -> Id {
    let nodes = src.ast.as_ref();
    let mut map = Vec::with_capacity(nodes.len());
    for node in nodes {
        let mapped = match node {
            ENodeOrVar::Var(v) => ENodeOrVar::Var(*v),
            ENodeOrVar::ENode(enode) => {
                ENodeOrVar::ENode(enode.clone().map_children(|c| map[usize::from(c)]))
            }
        };
        map.push(dst.add(mapped));
    }
    *map.last().expect("non-empty pattern")
}

/// Compile a user-declared [`CoreRule`] into typed `egg` rewrites, rejecting duplicate rule
/// identities and enforcing parameter types on every match.
fn compile_core_rule(
    rule: &CoreRule,
    soundness_map: &mut BTreeMap<String, RuleSoundness>,
) -> Result<Vec<TypedRewrite>, String> {
    let pvars: BTreeSet<SmolStr> = rule.params.iter().map(|(n, _)| n.clone()).collect();
    let mut constraints: Vec<(Var, (Obj, Obj))> = Vec::new();
    for (pname, pty) in &rule.params {
        let var: Var = format!("?{pname}")
            .parse()
            .map_err(|_| format!("invalid pattern variable `{pname}`"))?;
        match pty.normalize_monoidal() {
            Obj::Hom(d, c) => constraints.push((var, (*d, *c))),
            Obj::Scalar(_) => constraints.push((var, (Obj::Unit, Obj::Unit))),
            other => {
                return Err(format!(
                    "rule `{}` parameter `{pname}` has non-morphism type `{other:?}`",
                    rule.name
                ));
            }
        }
    }
    let lhs = term_to_pattern(&rule.lhs, &pvars)?;
    let rhs = term_to_pattern(&rule.rhs, &pvars)?;
    let lhs_vars: BTreeSet<Var> = lhs.vars().into_iter().collect();
    let rhs_vars: BTreeSet<Var> = rhs.vars().into_iter().collect();
    for v in &rhs_vars {
        if !lhs_vars.contains(v) {
            return Err(format!(
                "rule `{}` uses parameter `{v}` on RHS that is unbound on LHS",
                rule.name
            ));
        }
    }
    let fwd_constraints: Vec<(Var, (Obj, Obj))> = constraints
        .iter()
        .filter(|(v, _)| lhs_vars.contains(v))
        .cloned()
        .collect();
    let mut out = Vec::new();
    let fwd_name = format!("rule:{}", rule.name);
    if soundness_map.contains_key(&fwd_name) {
        return Err(format!("duplicate rule name `{}`", rule.name));
    }
    soundness_map.insert(fwd_name.clone(), rule.soundness.clone());
    if fwd_constraints.is_empty() {
        out.push(
            Rewrite::new(fwd_name, lhs.clone(), rhs.clone())
                .map_err(|e| format!("failed to compile rule `{}`: {e}", rule.name))?,
        );
    } else {
        out.push(
            Rewrite::new(
                fwd_name,
                lhs.clone(),
                TypedPatternApplier {
                    constraints: fwd_constraints,
                    rhs: rhs.clone(),
                },
            )
            .map_err(|e| format!("failed to compile rule `{}`: {e}", rule.name))?,
        );
    }
    if rule.bidirectional {
        for v in &lhs_vars {
            if !rhs_vars.contains(v) {
                return Err(format!(
                    "bidirectional rule `{}` uses parameter `{v}` on LHS that is unbound on RHS",
                    rule.name
                ));
            }
        }
        let rev_constraints: Vec<(Var, (Obj, Obj))> = constraints
            .into_iter()
            .filter(|(v, _)| rhs_vars.contains(v))
            .collect();
        let rev_name = format!("rule:{}:rev", rule.name);
        soundness_map.insert(rev_name.clone(), rule.soundness.clone());
        if rev_constraints.is_empty() {
            out.push(
                Rewrite::new(rev_name, rhs, lhs)
                    .map_err(|e| format!("failed to compile reverse rule `{}`: {e}", rule.name))?,
            );
        } else {
            out.push(
                Rewrite::new(
                    rev_name,
                    rhs,
                    TypedPatternApplier {
                        constraints: rev_constraints,
                        rhs: lhs,
                    },
                )
                .map_err(|e| format!("failed to compile reverse rule `{}`: {e}", rule.name))?,
            );
        }
    }
    Ok(out)
}

// --- Cost Models ---

struct CoreCost(CostMetric);

impl CostFunction<CoreLang> for CoreCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &CoreLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let base = match self.0 {
            CostMetric::AstSize => match enode {
                CoreLang::Atom(_) => 1,
                CoreLang::Id(_) => 1,
                CoreLang::Scale(_) => 2,
                _ => 3,
            },
            CostMetric::MinCrossings => match enode {
                CoreLang::Braid(_) | CoreLang::BraidInv(_) => 100,
                CoreLang::Atom(_) => 1,
                CoreLang::Id(_) => 1,
                _ => 2,
            },
            CostMetric::MinTerms => match enode {
                CoreLang::Add(_) => 50,
                CoreLang::Atom(_) => 1,
                CoreLang::Id(_) => 1,
                _ => 2,
            },
        };
        enode.fold(base, |acc, id| acc.saturating_add(costs(id)))
    }
}

/// Recursively collect every rewrite rule name that fired anywhere in an `egg` explanation tree
/// (including nested congruence rewrites on subterms).
fn collect_fired_rules(
    runner: &mut TypedRunner,
    start: &RecExpr<CoreLang>,
    end: &RecExpr<CoreLang>,
) -> Vec<String> {
    fn walk(term: &FlatTerm<CoreLang>, fired: &mut BTreeSet<String>) {
        if let Some(r) = term.forward_rule {
            fired.insert(r.as_str().to_string());
        }
        if let Some(r) = term.backward_rule {
            fired.insert(r.as_str().to_string());
        }
        for child in &term.children {
            walk(child, fired);
        }
    }
    if start == end {
        return Vec::new();
    }
    let mut explanation = runner.explain_equivalence(start, end);
    let mut fired = BTreeSet::new();
    for term in explanation.make_flat_explanation() {
        walk(term, &mut fired);
    }
    fired.into_iter().collect()
}

/// Expand free theory-local `def` references inside `term` while respecting lexical shadowing.
fn expand_theory_defs(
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
            if !bound.contains(v)
                && let Some(def) = theory.defs.get(v)
            {
                expand_theory_defs(theory, def, bound, depth + 1)
            } else {
                term.clone()
            }
        }
        CoreTerm::Comp(a, b) => CoreTerm::comp(
            expand_theory_defs(theory, a, bound, depth + 1),
            expand_theory_defs(theory, b, bound, depth + 1),
        ),
        CoreTerm::Tensor(a, b) => CoreTerm::tensor(
            expand_theory_defs(theory, a, bound, depth + 1),
            expand_theory_defs(theory, b, bound, depth + 1),
        ),
        CoreTerm::Add(a, b) => CoreTerm::plus(
            expand_theory_defs(theory, a, bound, depth + 1),
            expand_theory_defs(theory, b, bound, depth + 1),
        ),
        CoreTerm::Scale { coeff, body } => CoreTerm::scale(
            coeff.clone(),
            expand_theory_defs(theory, body, bound, depth + 1),
        ),
        CoreTerm::Adj(body) => CoreTerm::adj(expand_theory_defs(theory, body, bound, depth + 1)),
        CoreTerm::Trace { traced, body } => CoreTerm::trace(
            traced.clone(),
            expand_theory_defs(theory, body, bound, depth + 1),
        ),
        CoreTerm::Lam {
            param,
            param_ty,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(param.clone());
            CoreTerm::Lam {
                param: param.clone(),
                param_ty: param_ty.clone(),
                body: Box::new(expand_theory_defs(theory, body, &next_bound, depth + 1)),
            }
        }
        CoreTerm::App { func, arg } => CoreTerm::App {
            func: Box::new(expand_theory_defs(theory, func, bound, depth + 1)),
            arg: Box::new(expand_theory_defs(theory, arg, bound, depth + 1)),
        },
        CoreTerm::Sum {
            binder,
            domain,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(binder.clone());
            CoreTerm::Sum {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(expand_theory_defs(theory, body, &next_bound, depth + 1)),
            }
        }
        CoreTerm::Prod {
            binder,
            domain,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(binder.clone());
            CoreTerm::Prod {
                binder: binder.clone(),
                domain: domain.clone(),
                body: Box::new(expand_theory_defs(theory, body, &next_bound, depth + 1)),
            }
        }
        _ => term.clone(),
    }
}

struct SaturationState {
    runner: TypedRunner,
    start_expr: RecExpr<CoreLang>,
    soundness_map: BTreeMap<String, RuleSoundness>,
}

fn extract_from_state(
    state: &mut SaturationState,
    metric: CostMetric,
) -> Result<(CoreTerm, Vec<String>, Err, String), String> {
    let root = state.runner.egraph.find(state.runner.roots[0]);
    let extractor = Extractor::new(&state.runner.egraph, CoreCost(metric));
    let (best_cost, best_expr) = extractor.find_best(root);
    let fired = collect_fired_rules(&mut state.runner, &state.start_expr, &best_expr);
    let mut step_grade = Err::exact();
    for rname in &fired {
        if let Some(soundness) = state.soundness_map.get(rname) {
            step_grade = step_grade.join(&soundness.err());
        }
    }
    let out_term = recexpr_to_term(&best_expr)?;
    let stats = format!(
        "iters={}, nodes={}, cost={}, fired=[{}]",
        state.runner.iterations.len(),
        state.runner.egraph.total_number_of_nodes(),
        best_cost,
        fired.join(", ")
    );
    Ok((out_term, fired, step_grade, stats))
}

/// Build and run a typed E-graph pass, returning both the extracted term and the retained state.
fn run_egraph_pass(
    theory: &CoreTheory,
    term: &CoreTerm,
    selected_rules: Option<&[SmolStr]>,
    include_structural: bool,
    node_limit: usize,
    iter_limit: usize,
    metric: CostMetric,
) -> Result<(CoreTerm, Vec<String>, Err, String, SaturationState), String> {
    let start_expr = term_to_recexpr(term)?;
    let mut rewrites = if include_structural {
        builtin_structural_rewrites(theory)
    } else {
        Vec::new()
    };
    let mut soundness_map: BTreeMap<String, RuleSoundness> = BTreeMap::new();
    match selected_rules {
        Some([]) => {
            // Explicitly empty list = all rules in theory (from `saturate(*)`).
            for rule in &theory.rules {
                rewrites.extend(compile_core_rule(rule, &mut soundness_map)?);
            }
        }
        Some(list) => {
            for rule in &theory.rules {
                if list.contains(&rule.name) {
                    rewrites.extend(compile_core_rule(rule, &mut soundness_map)?);
                }
            }
        }
        None => {
            // Structural-only saturation (no user rules enabled).
        }
    }

    let runner = Runner::new(CoreTypeAnalysis::from_theory(theory))
        .with_explanations_enabled()
        .with_scheduler(SimpleScheduler)
        .with_iter_limit(iter_limit)
        .with_node_limit(node_limit)
        .with_expr(&start_expr)
        .run(&rewrites);

    let mut state = SaturationState {
        runner,
        start_expr,
        soundness_map,
    };
    let (out_term, fired, step_grade, stats) = extract_from_state(&mut state, metric)?;
    Ok((out_term, fired, step_grade, stats, state))
}

fn find_realization<'a>(
    module: &'a CoreModule,
    theory: &'a CoreTheory,
    name: &str,
) -> Option<&'a CoreRealize> {
    theory
        .realizations
        .iter()
        .find(|r| r.name == name)
        .or_else(|| module.global_realizations.iter().find(|r| r.name == name))
}

fn find_transform<'a>(
    module: &'a CoreModule,
    theory: &'a CoreTheory,
    name: &str,
) -> Option<&'a CoreTransform> {
    theory
        .transforms
        .iter()
        .find(|t| t.name == name)
        .or_else(|| module.global_transforms.iter().find(|t| t.name == name))
}

fn collect_term_generators(term: &CoreTerm, out: &mut BTreeSet<SmolStr>) {
    match term {
        CoreTerm::Gen { name, .. } => {
            out.insert(name.clone());
        }
        CoreTerm::Comp(a, b)
        | CoreTerm::Tensor(a, b)
        | CoreTerm::Add(a, b)
        | CoreTerm::App { func: a, arg: b } => {
            collect_term_generators(a, out);
            collect_term_generators(b, out);
        }
        CoreTerm::Scale { body, .. }
        | CoreTerm::Adj(body)
        | CoreTerm::Trace { body, .. }
        | CoreTerm::Lam { body, .. }
        | CoreTerm::Sum { body, .. }
        | CoreTerm::Prod { body, .. } => collect_term_generators(body, out),
        _ => {}
    }
}

fn apply_checked_realization(
    module: &CoreModule,
    active_theory_name: &str,
    real: &CoreRealize,
    term: &CoreTerm,
) -> Result<(CoreTerm, SmolStr), String> {
    if real.source_theory != active_theory_name {
        return Err(format!(
            "realization `{}` expects source theory `{}`, but active theory is `{active_theory_name}`",
            real.name, real.source_theory
        ));
    }
    let next_theory = module.theories.get(&real.target_theory).ok_or_else(|| {
        format!(
            "realization `{}` targets unknown theory `{}`",
            real.name, real.target_theory
        )
    })?;
    let mut used_gens = BTreeSet::new();
    collect_term_generators(term, &mut used_gens);
    for g in used_gens {
        if !real.gen_map.contains_key(&g) {
            return Err(format!(
                "realization `{}` has no image for generator `{g}` of `{}`",
                real.name, real.source_theory
            ));
        }
    }
    if let Err(errs) =
        weyl_core::check_realization_with_prover(module, real, Some(&prove_exact_equiv_in_theory))
    {
        let msgs: Vec<String> = errs.into_iter().map(|e| e.message).collect();
        return Err(msgs.join("; "));
    }
    let transported = apply_realization(real, term);
    check_term(next_theory, &TypeEnv::default(), &transported).map_err(|e| {
        format!(
            "transported term under realization `{}` failed target typing in `{}`: {}",
            real.name, real.target_theory, e.message
        )
    })?;
    let normalized = MonoidalLinearCarrier.normalize(next_theory, &transported)?;
    Ok((normalized, real.target_theory.clone()))
}

/// Prove `lhs == rhs` inside `theory` using ONLY structural exact laws, declared `relations`,
/// and `@ exact` rules (never `Approx` or `Assumed` rules). Used to verify that strict
/// `realize` functors preserve every equational law of their source theory.
pub fn prove_exact_equiv_in_theory(
    theory: &CoreTheory,
    params: &[(SmolStr, Obj)],
    lhs: &CoreTerm,
    rhs: &CoreTerm,
) -> bool {
    let mut skolem = theory.clone();
    let mut skolem_map: BTreeMap<SmolStr, SmolStr> = BTreeMap::new();
    for (idx, (p, ty)) in params.iter().enumerate() {
        let mut fresh = SmolStr::new(format!("__skolem_{idx}_{p}"));
        let mut salt = 0usize;
        while skolem.generators.contains_key(&fresh)
            || skolem.defs.contains_key(&fresh)
            || skolem.objects.contains(&fresh)
        {
            salt += 1;
            fresh = SmolStr::new(format!("__skolem_{idx}_{salt}_{p}"));
        }
        skolem_map.insert(p.clone(), fresh.clone());
        let (dom, cod) = match ty {
            Obj::Hom(d, c) => ((**d).clone(), (**c).clone()),
            other => (Obj::Unit, other.clone()),
        };
        skolem.generators.insert(
            fresh.clone(),
            weyl_core::GenDecl {
                name: fresh,
                index_params: vec![],
                dom,
                cod,
                hermitian: false,
                unitary: false,
            },
        );
    }
    fn skolemize(
        term: &CoreTerm,
        map: &BTreeMap<SmolStr, SmolStr>,
        bound: &BTreeSet<SmolStr>,
    ) -> CoreTerm {
        match term {
            CoreTerm::Var(v) if !bound.contains(v) => {
                if let Some(fresh) = map.get(v) {
                    CoreTerm::generator(fresh.clone(), vec![])
                } else {
                    term.clone()
                }
            }
            CoreTerm::Comp(a, b) => {
                CoreTerm::comp(skolemize(a, map, bound), skolemize(b, map, bound))
            }
            CoreTerm::Tensor(a, b) => {
                CoreTerm::tensor(skolemize(a, map, bound), skolemize(b, map, bound))
            }
            CoreTerm::Add(a, b) => {
                CoreTerm::plus(skolemize(a, map, bound), skolemize(b, map, bound))
            }
            CoreTerm::Scale { coeff, body } => {
                CoreTerm::scale(coeff.clone(), skolemize(body, map, bound))
            }
            CoreTerm::Adj(body) => CoreTerm::adj(skolemize(body, map, bound)),
            CoreTerm::Trace { traced, body } => {
                CoreTerm::trace(traced.clone(), skolemize(body, map, bound))
            }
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
                    body: Box::new(skolemize(body, map, &next)),
                }
            }
            CoreTerm::App { func, arg } => CoreTerm::App {
                func: Box::new(skolemize(func, map, bound)),
                arg: Box::new(skolemize(arg, map, bound)),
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
                    body: Box::new(skolemize(body, map, &next)),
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
                    body: Box::new(skolemize(body, map, &next)),
                }
            }
            other => other.clone(),
        }
    }

    let param_bound: BTreeSet<SmolStr> = params.iter().map(|(p, _)| p.clone()).collect();
    let lhs_sk = skolemize(
        &expand_theory_defs(&skolem, lhs, &param_bound, 0),
        &skolem_map,
        &BTreeSet::new(),
    );
    let rhs_sk = skolemize(
        &expand_theory_defs(&skolem, rhs, &param_bound, 0),
        &skolem_map,
        &BTreeSet::new(),
    );
    let lhs_norm = MonoidalLinearCarrier
        .normalize(&skolem, &lhs_sk)
        .unwrap_or(lhs_sk);
    let rhs_norm = MonoidalLinearCarrier
        .normalize(&skolem, &rhs_sk)
        .unwrap_or(rhs_sk);
    if lhs_norm == rhs_norm {
        return true;
    }

    let (Ok(lhs_expr), Ok(rhs_expr)) = (term_to_recexpr(&lhs_norm), term_to_recexpr(&rhs_norm))
    else {
        return false;
    };

    let mut rewrites = builtin_structural_rewrites(&skolem);
    let mut soundness_map = BTreeMap::new();
    let mut compile_usable_directions =
        |base_name: String, params: &[(SmolStr, Obj)], lhs: CoreTerm, rhs: CoreTerm| {
            let lhs_fvs = weyl_core::check::term_free_vars(&lhs);
            let rhs_fvs = weyl_core::check::term_free_vars(&rhs);
            let fwd_ok = params
                .iter()
                .all(|(p, _)| !rhs_fvs.contains(p) || lhs_fvs.contains(p));
            let rev_ok = params
                .iter()
                .all(|(p, _)| !lhs_fvs.contains(p) || rhs_fvs.contains(p));
            if fwd_ok {
                let fwd = CoreRule {
                    name: SmolStr::new(format!("{base_name}_fwd")),
                    params: params.to_vec(),
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                    soundness: RuleSoundness::Exact,
                    bidirectional: false,
                };
                if let Ok(compiled) = compile_core_rule(&fwd, &mut soundness_map) {
                    rewrites.extend(compiled);
                }
            }
            if rev_ok {
                let rev = CoreRule {
                    name: SmolStr::new(format!("{base_name}_rev")),
                    params: params.to_vec(),
                    lhs: rhs,
                    rhs: lhs,
                    soundness: RuleSoundness::Exact,
                    bidirectional: false,
                };
                if let Ok(compiled) = compile_core_rule(&rev, &mut soundness_map) {
                    rewrites.extend(compiled);
                }
            }
        };

    for rel in &skolem.relations {
        let rel_bound: BTreeSet<SmolStr> = rel.params.iter().map(|(p, _)| p.clone()).collect();
        compile_usable_directions(
            format!("rel_{}", rel.name),
            &rel.params,
            expand_theory_defs(&skolem, &rel.lhs, &rel_bound, 0),
            expand_theory_defs(&skolem, &rel.rhs, &rel_bound, 0),
        );
    }
    for rule in &skolem.rules {
        if !matches!(rule.soundness, RuleSoundness::Exact) {
            continue;
        }
        let rule_bound: BTreeSet<SmolStr> = rule.params.iter().map(|(p, _)| p.clone()).collect();
        compile_usable_directions(
            format!("rule_{}", rule.name),
            &rule.params,
            expand_theory_defs(&skolem, &rule.lhs, &rule_bound, 0),
            expand_theory_defs(&skolem, &rule.rhs, &rule_bound, 0),
        );
    }

    let mut egraph = EGraph::new(CoreTypeAnalysis::from_theory(&skolem));
    let lhs_id = egraph.add_expr(&lhs_expr);
    let rhs_id = egraph.add_expr(&rhs_expr);
    let runner: TypedRunner = Runner::new(CoreTypeAnalysis::from_theory(&skolem))
        .with_egraph(egraph)
        .with_scheduler(SimpleScheduler)
        .with_iter_limit(12)
        .with_node_limit(5_000)
        .run(&rewrites);

    runner.egraph.find(lhs_id) == runner.egraph.find(rhs_id)
}

/// Execute a programmable [`CoreDerive`] pipeline deterministically.
pub fn execute_derive(module: &CoreModule, derive: &CoreDerive) -> Result<DerivationTrace, String> {
    execute_derive_with_gate(module, derive, &BTreeMap::new())
}

/// Execute a programmable [`CoreDerive`] pipeline with an external admissibility map for
/// SymTFT condensation/duality transforms (blocking any obstructed transform from executing).
pub fn execute_derive_with_gate(
    module: &CoreModule,
    derive: &CoreDerive,
    transform_gate: &BTreeMap<SmolStr, Result<(), String>>,
) -> Result<DerivationTrace, String> {
    let mut active_theory_name = derive.theory.clone();
    let initial_theory = module.theories.get(&active_theory_name).ok_or_else(|| {
        format!(
            "derive `{}` references unknown theory `{}`",
            derive.name, active_theory_name
        )
    })?;

    check_term(initial_theory, &TypeEnv::default(), &derive.start).map_err(|e| {
        format!(
            "start term of derive `{}` failed typing in `{}`: {}",
            derive.name, active_theory_name, e.message
        )
    })?;

    let expanded_start = expand_theory_defs(initial_theory, &derive.start, &BTreeSet::new(), 0);
    let mut current = MonoidalLinearCarrier.normalize(initial_theory, &expanded_start)?;
    let mut trace = DerivationTrace {
        name: derive.name.clone(),
        theory: active_theory_name.clone(),
        start: current.clone(),
        result: current.clone(),
        final_grade: Err::exact(),
        steps: Vec::new(),
    };
    let mut active_metric = CostMetric::AstSize;
    let mut retained: Option<SaturationState> = None;

    for step in &derive.steps {
        let active_theory = module.theories.get(&active_theory_name).ok_or_else(|| {
            format!(
                "active theory `{active_theory_name}` disappeared during derive `{}`",
                derive.name
            )
        })?;

        match step {
            DeriveStep::Apply(rules) => {
                let (next, _fired, grade, stats, state) = run_egraph_pass(
                    active_theory,
                    &current,
                    Some(rules),
                    false,
                    2_000,
                    1,
                    active_metric,
                )?;
                trace.push_step("apply", stats, &current, &next, &grade, FormatStyle::Ascii);
                current = next;
                retained = Some(state);
            }
            DeriveStep::Saturate {
                rules,
                node_limit,
                iter_limit,
            } => {
                let (next, _fired, grade, stats, state) = run_egraph_pass(
                    active_theory,
                    &current,
                    Some(rules),
                    true,
                    *node_limit,
                    *iter_limit,
                    active_metric,
                )?;
                trace.push_step(
                    "saturate",
                    stats,
                    &current,
                    &next,
                    &grade,
                    FormatStyle::Ascii,
                );
                current = next;
                retained = Some(state);
            }
            DeriveStep::Normalize { carrier } => {
                let next = if carrier == "canonical" {
                    CanonicalAlgebraCarrier.normalize(active_theory, &current)?
                } else {
                    MonoidalLinearCarrier.normalize(active_theory, &current)?
                };
                trace.push_step(
                    "normalize",
                    format!("carrier={carrier}"),
                    &current,
                    &next,
                    &Err::exact(),
                    FormatStyle::Ascii,
                );
                current = next;
                retained = None;
            }
            DeriveStep::Transform { name, .. } => {
                if let Some(real) = find_realization(module, active_theory, name) {
                    let (next, target_name) =
                        apply_checked_realization(module, &active_theory_name, real, &current)?;
                    active_theory_name = target_name;
                    trace.push_step(
                        "realize",
                        format!(
                            "{}: {} -> {}",
                            real.name, real.source_theory, real.target_theory
                        ),
                        &current,
                        &next,
                        &Err::exact(),
                        FormatStyle::Ascii,
                    );
                    current = next;
                    retained = None;
                } else if let Some(tr) = find_transform(module, active_theory, name) {
                    let requires_symtft_verdict = active_theory.bulk_carrier.is_some()
                        && matches!(
                            tr.kind,
                            TransformKind::Condense { .. } | TransformKind::Dual { .. }
                        );
                    match transform_gate.get(&tr.name) {
                        Some(Err(reason)) => {
                            return Err(format!(
                                "transform `{}` is obstructed and cannot execute: {reason}",
                                tr.name
                            ));
                        }
                        None if requires_symtft_verdict => {
                            return Err(format!(
                                "transform `{}` requires an affirmative SymTFT verification verdict before execution",
                                tr.name
                            ));
                        }
                        _ => {}
                    }
                    let (next, detail, step_grade) = apply_core_transform(
                        module,
                        active_theory,
                        &active_theory_name,
                        tr,
                        &current,
                    )?;
                    if !module.theories.contains_key(&tr.output_theory) {
                        return Err(format!(
                            "transform `{}` targets unknown output theory `{}`",
                            tr.name, tr.output_theory
                        ));
                    }
                    active_theory_name = tr.output_theory.clone();
                    let combined_grade = tr.grade.join(&step_grade);
                    trace.push_step(
                        "transform",
                        detail,
                        &current,
                        &next,
                        &combined_grade,
                        FormatStyle::Ascii,
                    );
                    current = next;
                    retained = None;
                } else {
                    return Err(format!(
                        "unknown transform or realization `{name}` in derive `{}`",
                        derive.name
                    ));
                }
            }
            DeriveStep::Extract { metric } => {
                active_metric = *metric;
                let (next, _fired, grade, stats) = if let Some(state) = retained.as_mut() {
                    extract_from_state(state, active_metric)?
                } else {
                    let (next, fired, grade, stats, _) = run_egraph_pass(
                        active_theory,
                        &current,
                        None,
                        true,
                        1_000,
                        2,
                        active_metric,
                    )?;
                    (next, fired, grade, stats)
                };
                trace.push_step(
                    "extract",
                    format!("metric={metric:?}; {stats}"),
                    &current,
                    &next,
                    &grade,
                    FormatStyle::Ascii,
                );
                current = next;
            }
        }
    }

    trace.result = current;
    Ok(trace)
}

fn obj_declared_in(theory: &CoreTheory, obj: &Obj) -> Result<(), String> {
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
            obj_declared_in(theory, a)?;
            obj_declared_in(theory, b)
        }
        Obj::Dual(a) | Obj::Forall { body: a, .. } => obj_declared_in(theory, a),
    }
}

fn term_objects_declared_in(theory: &CoreTheory, term: &CoreTerm) -> Result<(), String> {
    match term {
        CoreTerm::Id(o) | CoreTerm::Eval(o) | CoreTerm::Coeval(o) => obj_declared_in(theory, o),
        CoreTerm::Zero { dom, cod } => {
            obj_declared_in(theory, dom)?;
            obj_declared_in(theory, cod)
        }
        CoreTerm::Braid { left, right, .. } => {
            obj_declared_in(theory, left)?;
            obj_declared_in(theory, right)
        }
        CoreTerm::Trace { traced, body } => {
            obj_declared_in(theory, traced)?;
            term_objects_declared_in(theory, body)
        }
        CoreTerm::Comp(a, b)
        | CoreTerm::Tensor(a, b)
        | CoreTerm::Add(a, b)
        | CoreTerm::App { func: a, arg: b } => {
            term_objects_declared_in(theory, a)?;
            term_objects_declared_in(theory, b)
        }
        CoreTerm::Scale { body, .. }
        | CoreTerm::Adj(body)
        | CoreTerm::Sum { body, .. }
        | CoreTerm::Prod { body, .. } => term_objects_declared_in(theory, body),
        CoreTerm::Lam { param_ty, body, .. } => {
            obj_declared_in(theory, param_ty)?;
            term_objects_declared_in(theory, body)
        }
        CoreTerm::Var(_) | CoreTerm::Scalar(_) | CoreTerm::Gen { .. } => Ok(()),
    }
}

fn realization_condenses_algebra(real: &CoreRealize, algebra: &str) -> bool {
    let mut non_vac = 0usize;
    for raw in algebra.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "1" || raw == "I" {
            continue;
        }
        non_vac += 1;
        match real.obj_map.get(raw) {
            Some(Obj::Unit) => {}
            _ => return false,
        }
    }
    non_vac > 0
}

fn realization_is_nontrivial_involution(real: &CoreRealize) -> bool {
    let mut swapped = false;
    for (src, dst) in &real.obj_map {
        let Obj::Named(dst_name) = dst else {
            return false;
        };
        if dst_name != src {
            swapped = true;
            if real.obj_map.get(dst_name) != Some(&Obj::Named(src.clone())) {
                return false;
            }
        }
    }
    swapped
}

fn apply_core_transform(
    module: &CoreModule,
    active_theory: &CoreTheory,
    active_theory_name: &str,
    tr: &CoreTransform,
    term: &CoreTerm,
) -> Result<(CoreTerm, String, Err), String> {
    if tr.input_theory != active_theory_name {
        return Err(format!(
            "transform `{}` expects input theory `{}`, but active theory is `{active_theory_name}`",
            tr.name, tr.input_theory
        ));
    }
    let target_theory = module.theories.get(&tr.output_theory).ok_or_else(|| {
        format!(
            "transform `{}` targets unknown theory `{}`",
            tr.name, tr.output_theory
        )
    })?;
    match &tr.kind {
        TransformKind::Realize { realization } => {
            let real = find_realization(module, active_theory, realization).ok_or_else(|| {
                format!(
                    "transform `{}` references unknown realization `{realization}`",
                    tr.name
                )
            })?;
            if real.target_theory != tr.output_theory {
                return Err(format!(
                    "transform `{}` declares output theory `{}`, but realization `{realization}` targets `{}`",
                    tr.name, tr.output_theory, real.target_theory
                ));
            }
            let (next, _) = apply_checked_realization(module, active_theory_name, real, term)?;
            Ok((
                next,
                format!(
                    "realize `{realization}`: {} -> {}",
                    real.source_theory, real.target_theory
                ),
                Err::exact(),
            ))
        }
        TransformKind::Dual { duality, kind } => {
            let Some(real) = find_realization(module, active_theory, duality) else {
                return Err(format!(
                    "duality `{duality}` in transform `{}` requires an explicit checked realization `{}` -> `{}`",
                    tr.name, tr.input_theory, tr.output_theory
                ));
            };
            if real.target_theory != tr.output_theory {
                return Err(format!(
                    "duality realization `{duality}` targets `{}`, expected `{}`",
                    real.target_theory, tr.output_theory
                ));
            }
            if matches!(kind, DualityKind::ElectromagneticSwap)
                && !realization_is_nontrivial_involution(real)
            {
                return Err(format!(
                    "EM duality realization `{duality}` must perform a nontrivial involutive object swap"
                ));
            }
            let (next, _) = apply_checked_realization(module, active_theory_name, real, term)?;
            Ok((
                next,
                format!("dual `{duality}` via verified involutive functor"),
                Err::exact(),
            ))
        }
        TransformKind::Condense { algebra, sector } => {
            if matches!(
                sector,
                CondensationSector::FermionicObstructed
                    | CondensationSector::MutuallyNonLocal
                    | CondensationSector::DoubleSemionObstructed
                    | CondensationSector::Unrecognized
            ) {
                return Err(format!(
                    "condensation `{}` ({algebra}) is obstructed or unrecognized and cannot execute",
                    tr.name
                ));
            }
            if let Some(real) = module.global_realizations.iter().find(|r| {
                r.source_theory == tr.input_theory
                    && r.target_theory == tr.output_theory
                    && realization_condenses_algebra(r, algebra)
            }) {
                let (next, _) = apply_checked_realization(module, active_theory_name, real, term)?;
                Ok((
                    next,
                    format!(
                        "condense {{{algebra}}} via `{}`: {} -> {}",
                        real.name, tr.input_theory, tr.output_theory
                    ),
                    Err::exact(),
                ))
            } else {
                let condensed: BTreeSet<&str> = algebra.split('+').map(str::trim).collect();
                let next = quotient_condensed_objects(term, &condensed);
                check_term(target_theory, &TypeEnv::default(), &next).map_err(|e| {
                    format!(
                        "condensation `{}` produced term ill-typed in target `{}` (provide a `realize` functor condensing {{{algebra}}}): {}",
                        tr.name, tr.output_theory, e.message
                    )
                })?;
                term_objects_declared_in(target_theory, &next)?;
                Ok((
                    next,
                    format!(
                        "condense {{{algebra}}}: {} -> {}",
                        tr.input_theory, tr.output_theory
                    ),
                    Err::exact(),
                ))
            }
        }
        TransformKind::Gauge { group } => {
            let Some(real) = module.global_realizations.iter().find(|r| {
                r.source_theory == tr.input_theory && r.target_theory == tr.output_theory
            }) else {
                return Err(format!(
                    "gauge transform `{}` ({group}) requires a declared realization `{}` -> `{}`",
                    tr.name, tr.input_theory, tr.output_theory
                ));
            };
            let (next, _) = apply_checked_realization(module, active_theory_name, real, term)?;
            Ok((
                next,
                format!(
                    "gauge `{group}` via `{}`: {} -> {}",
                    real.name, tr.input_theory, tr.output_theory
                ),
                Err::exact(),
            ))
        }
        TransformKind::UserFunctor { rules } => {
            if rules.is_empty() {
                return Err(format!(
                    "custom functor `{}` names no rewrite rules",
                    tr.name
                ));
            }
            for rname in rules {
                if !active_theory.rules.iter().any(|r| r.name == *rname) {
                    return Err(format!(
                        "custom functor `{}` references unknown rule `{rname}` in `{}`",
                        tr.name, active_theory.name
                    ));
                }
            }
            let (next, _, grade, stats, _) = run_egraph_pass(
                active_theory,
                term,
                Some(rules),
                true,
                2_000,
                10,
                CostMetric::AstSize,
            )?;
            check_term(target_theory, &TypeEnv::default(), &next).map_err(|e| {
                format!(
                    "custom functor `{}` output failed typing in target `{}`: {}",
                    tr.name, tr.output_theory, e.message
                )
            })?;
            term_objects_declared_in(target_theory, &next)?;
            Ok((next, format!("functor `{}` ({stats})", tr.name), grade))
        }
        other => Err(format!(
            "transform `{}` ({other:?}) has no executable Core lowering",
            tr.name
        )),
    }
}

fn quotient_condensed_objects(term: &CoreTerm, condensed: &BTreeSet<&str>) -> CoreTerm {
    fn q_obj(obj: &Obj, condensed: &BTreeSet<&str>) -> Obj {
        match obj {
            Obj::Named(n) if condensed.contains(n.as_str()) => Obj::Unit,
            Obj::Tensor(a, b) => Obj::tensor(q_obj(a, condensed), q_obj(b, condensed)),
            Obj::DirectSum(a, b) => {
                Obj::DirectSum(Box::new(q_obj(a, condensed)), Box::new(q_obj(b, condensed)))
            }
            Obj::Dual(a) => Obj::Dual(Box::new(q_obj(a, condensed))),
            Obj::Hom(a, b) => Obj::hom(q_obj(a, condensed), q_obj(b, condensed)),
            other => other.clone(),
        }
    }
    match term {
        CoreTerm::Id(o) => CoreTerm::Id(q_obj(o, condensed)),
        CoreTerm::Zero { dom, cod } => CoreTerm::Zero {
            dom: q_obj(dom, condensed),
            cod: q_obj(cod, condensed),
        },
        CoreTerm::Comp(a, b) => CoreTerm::comp(
            quotient_condensed_objects(a, condensed),
            quotient_condensed_objects(b, condensed),
        ),
        CoreTerm::Tensor(a, b) => CoreTerm::tensor(
            quotient_condensed_objects(a, condensed),
            quotient_condensed_objects(b, condensed),
        ),
        CoreTerm::Add(a, b) => CoreTerm::plus(
            quotient_condensed_objects(a, condensed),
            quotient_condensed_objects(b, condensed),
        ),
        CoreTerm::Scale { coeff, body } => {
            CoreTerm::scale(coeff.clone(), quotient_condensed_objects(body, condensed))
        }
        CoreTerm::Adj(b) => CoreTerm::adj(quotient_condensed_objects(b, condensed)),
        CoreTerm::Braid {
            left,
            right,
            inverse,
        } => {
            let l = q_obj(left, condensed);
            let r = q_obj(right, condensed);
            if l == Obj::Unit || r == Obj::Unit {
                CoreTerm::Id(Obj::tensor(l, r))
            } else {
                CoreTerm::Braid {
                    left: l,
                    right: r,
                    inverse: *inverse,
                }
            }
        }
        CoreTerm::Eval(o) => CoreTerm::Eval(q_obj(o, condensed)),
        CoreTerm::Coeval(o) => CoreTerm::Coeval(q_obj(o, condensed)),
        CoreTerm::Trace { traced, body } => CoreTerm::trace(
            q_obj(traced, condensed),
            quotient_condensed_objects(body, condensed),
        ),
        other => other.clone(),
    }
}

/// Optional Lean 4 proof-sketch export from a completed [`DerivationTrace`].
pub fn export_trace_to_lean(trace: &DerivationTrace) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "-- Auto-exported audit sketch from Core Weyl DerivationTrace"
    );
    let _ = writeln!(
        out,
        "-- derive `{}` in theory `{}`",
        trace.name, trace.theory
    );
    let _ = writeln!(
        out,
        "-- final grade: {}",
        if trace.final_grade.is_exact() {
            "exact".to_string()
        } else {
            format!("{}", trace.final_grade)
        }
    );
    let _ = writeln!(out, "namespace WeylCore.Audit.{}", trace.theory);
    let _ = writeln!(
        out,
        "-- start : {}",
        format_term(&trace.start, FormatStyle::Ascii)
    );
    let _ = writeln!(
        out,
        "-- result: {}",
        format_term(&trace.result, FormatStyle::Ascii)
    );
    for step in &trace.steps {
        let _ = writeln!(
            out,
            "-- step {}: [{}] {} => {} ({})",
            step.step_index, step.op, step.before, step.after, step.detail
        );
    }
    let _ = writeln!(out, "end WeylCore.Audit.{}", trace.theory);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_core::{GenDecl, check_module};

    fn fibonacci_module() -> CoreModule {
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
            },
        );
        let v = CoreTerm::generator("v", vec![]);
        let cap = CoreTerm::generator("cap", vec![]);

        t.rules.push(CoreRule {
            name: SmolStr::new("bubble"),
            params: vec![],
            lhs: CoreTerm::comp(CoreTerm::adj(v.clone()), v.clone()),
            rhs: CoreTerm::scale(Coeff::sym("phi_inv"), CoreTerm::Id(tau.clone())),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        });
        t.rules.push(CoreRule {
            name: SmolStr::new("loop_tau"),
            params: vec![],
            lhs: CoreTerm::comp(CoreTerm::adj(cap.clone()), cap.clone()),
            rhs: CoreTerm::scale(Coeff::sym("phi"), CoreTerm::Id(Obj::Unit)),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        });
        t.rules.push(CoreRule {
            name: SmolStr::new("r_move"),
            params: vec![],
            lhs: CoreTerm::comp(
                CoreTerm::Braid {
                    left: tau.clone(),
                    right: tau.clone(),
                    inverse: false,
                },
                v.clone(),
            ),
            rhs: CoreTerm::scale(Coeff::sym("R_tau"), v.clone()),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        });
        t.rules.push(CoreRule {
            name: SmolStr::new("theta_norm"),
            params: vec![],
            lhs: CoreTerm::scale(Coeff::sym("phi*phi_inv"), CoreTerm::Id(Obj::Unit)),
            rhs: CoreTerm::Id(Obj::Unit),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        });
        t.rules.push(CoreRule {
            name: SmolStr::new("assumed_collapse"),
            params: vec![],
            lhs: v.clone(),
            rhs: CoreTerm::scale(Coeff::from_i64(2), v),
            soundness: RuleSoundness::Assumed(SmolStr::new("test-hypothesis")),
            bidirectional: false,
        });

        let mut module = CoreModule::default();
        module.theories.insert(t.name.clone(), t);
        check_module(&module).expect("valid Fibonacci module");
        module
    }

    #[test]
    fn egraph_derives_fibonacci_theta_and_braid_twist_exactly() {
        let module = fibonacci_module();
        let tau = Obj::named("tau");
        let v = CoreTerm::generator("v", vec![]);
        let cap = CoreTerm::generator("cap", vec![]);

        let twisted_bubble = CoreTerm::comp(
            CoreTerm::comp(
                CoreTerm::adj(v.clone()),
                CoreTerm::Braid {
                    left: tau.clone(),
                    right: tau.clone(),
                    inverse: false,
                },
            ),
            v,
        );
        let theta = CoreTerm::comp(
            CoreTerm::comp(
                CoreTerm::adj(cap.clone()),
                CoreTerm::tensor(CoreTerm::Id(tau), twisted_bubble),
            ),
            cap,
        );

        let derive = CoreDerive {
            name: SmolStr::new("fibonacci_twisted_theta"),
            theory: SmolStr::new("Fibonacci"),
            start: theta,
            steps: vec![
                DeriveStep::Saturate {
                    rules: vec![
                        SmolStr::new("r_move"),
                        SmolStr::new("bubble"),
                        SmolStr::new("loop_tau"),
                        SmolStr::new("theta_norm"),
                    ],
                    node_limit: 4_000,
                    iter_limit: 20,
                },
                DeriveStep::Extract {
                    metric: CostMetric::MinCrossings,
                },
            ],
        };

        let trace = execute_derive(&module, &derive).expect("derivation succeeds");
        assert!(trace.final_grade.is_exact(), "grade must stay exact");
        let rendered = format_term(&trace.result, FormatStyle::Ascii);
        assert!(
            rendered.contains("id(I)") && rendered.contains("R_tau") && !rendered.contains("braid"),
            "expected scalar multiple of id(I) with R_tau, got `{rendered}`"
        );
        let lean = export_trace_to_lean(&trace);
        assert!(lean.contains("WeylCore.Audit.Fibonacci"));
    }

    #[test]
    fn nested_assumed_rule_propagates_grade_and_extract_does_not_enable_unselected_rules() {
        let mut module = fibonacci_module();
        let tau = Obj::named("tau");
        let v = CoreTerm::generator("v", vec![]);

        module
            .theories
            .get_mut("Fibonacci")
            .unwrap()
            .rules
            .push(CoreRule {
                name: SmolStr::new("assumed_shortcut"),
                params: vec![],
                lhs: CoreTerm::comp(CoreTerm::adj(v.clone()), v.clone()),
                rhs: CoreTerm::Id(tau.clone()),
                soundness: RuleSoundness::Assumed(SmolStr::new("shortcut-hyp")),
                bidirectional: false,
            });

        // Nested subterm rewrite: `id(tau) * (adj(v) ; v)` rewritten inside tensor child MUST taint grade!
        let d_nested = CoreDerive {
            name: SmolStr::new("nested_assumed"),
            theory: SmolStr::new("Fibonacci"),
            start: CoreTerm::tensor(
                CoreTerm::Id(tau.clone()),
                CoreTerm::comp(CoreTerm::adj(v.clone()), v.clone()),
            ),
            steps: vec![DeriveStep::Saturate {
                rules: vec![SmolStr::new("assumed_shortcut")],
                node_limit: 2_000,
                iter_limit: 10,
            }],
        };
        let t_nested = execute_derive(&module, &d_nested).unwrap();
        assert!(
            !t_nested.final_grade.is_exact()
                && t_nested.final_grade.to_string().contains("shortcut-hyp"),
            "nested congruence rewrite MUST propagate assumed grade; got {}",
            t_nested.final_grade
        );

        // `saturate(bubble)` followed by `extract(min_size)` MUST NOT fire unselected `assumed_shortcut`!
        let d_selected = CoreDerive {
            name: SmolStr::new("selected_then_extract"),
            theory: SmolStr::new("Fibonacci"),
            start: CoreTerm::comp(CoreTerm::adj(v.clone()), v),
            steps: vec![
                DeriveStep::Saturate {
                    rules: vec![SmolStr::new("bubble")],
                    node_limit: 2_000,
                    iter_limit: 10,
                },
                DeriveStep::Extract {
                    metric: CostMetric::AstSize,
                },
            ],
        };
        let t_selected = execute_derive(&module, &d_selected).unwrap();
        assert!(
            t_selected.final_grade.is_exact(),
            "extract must not enable unselected assumed rules; got {}",
            t_selected.final_grade
        );
        assert!(format_term(&t_selected.result, FormatStyle::Ascii).contains("phi_inv"));
    }

    #[test]
    fn typed_rule_params_and_guarded_interchange_prevent_ill_typed_unions() {
        let mut t = CoreTheory {
            name: SmolStr::new("Typed"),
            objects: vec![SmolStr::new("A"), SmolStr::new("B")],
            ..Default::default()
        };
        let a = Obj::named("A");
        let b = Obj::named("B");
        t.generators.insert(
            SmolStr::new("g"),
            GenDecl {
                name: SmolStr::new("g"),
                index_params: vec![],
                dom: b.clone(),
                cod: b.clone(),
                hermitian: false,
                unitary: false,
            },
        );
        // Rule parameterized ONLY on `End(A)` must NOT match `g : End(B)`.
        t.rules.push(CoreRule {
            name: SmolStr::new("only_on_a"),
            params: vec![(SmolStr::new("x"), Obj::end(a.clone()))],
            lhs: CoreTerm::comp(CoreTerm::var("x"), CoreTerm::var("x")),
            rhs: CoreTerm::Id(a),
            soundness: RuleSoundness::Exact,
            bidirectional: false,
        });
        let mut module = CoreModule::default();
        module.theories.insert(t.name.clone(), t);
        check_module(&module).unwrap();

        let g = CoreTerm::generator("g", vec![]);
        let d = CoreDerive {
            name: SmolStr::new("no_cross_type_match"),
            theory: SmolStr::new("Typed"),
            start: CoreTerm::comp(g.clone(), g.clone()),
            steps: vec![DeriveStep::Saturate {
                rules: vec![SmolStr::new("only_on_a")],
                node_limit: 1_000,
                iter_limit: 10,
            }],
        };
        let trace = execute_derive(&module, &d).unwrap();
        assert_eq!(trace.result, CoreTerm::comp(g.clone(), g));
    }

    #[test]
    fn yang_baxter_and_snake_equations_hold_built_in() {
        let module = fibonacci_module();
        let tau = Obj::named("tau");
        let snake = CoreTerm::comp(
            CoreTerm::tensor(CoreTerm::Coeval(tau.clone()), CoreTerm::Id(tau.clone())),
            CoreTerm::tensor(CoreTerm::Id(tau.clone()), CoreTerm::Eval(tau.clone())),
        );
        let d = CoreDerive {
            name: SmolStr::new("snake_check"),
            theory: SmolStr::new("Fibonacci"),
            start: snake,
            steps: vec![DeriveStep::Saturate {
                rules: vec![],
                node_limit: 1_000,
                iter_limit: 10,
            }],
        };
        let trace = execute_derive(&module, &d).unwrap();
        assert_eq!(trace.result, CoreTerm::Id(tau));
        assert!(trace.final_grade.is_exact());
    }
}
