//! Core IR types: objects/types, morphisms/terms, presentations, rules, transforms,
//! derivation pipelines, and functorial realizations.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::CRational;
use weyl_num::Rational;
use weyl_types::Err;

/// Exact coefficient ring element carried by linear combinations in `CoreTerm`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Coeff {
    /// Exact complex rational `a + b i` (`ℚ(i)`).
    CRat(CRational),
    /// Symbolic scalar expression (parameter name or rational combination, e.g. `J`, `F(τ,τ,τ,τ,1,1)`).
    Sym(SmolStr),
    /// Product of a complex rational and a symbolic factor.
    ScaledSym { factor: CRational, sym: SmolStr },
}

impl PartialOrd for Coeff {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Coeff {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        fn cmp_crat(a: &CRational, b: &CRational) -> std::cmp::Ordering {
            a.re.cmp(&b.re).then_with(|| a.im.cmp(&b.im))
        }
        match (self, other) {
            (Self::CRat(a), Self::CRat(b)) => cmp_crat(a, b),
            (Self::CRat(_), _) => std::cmp::Ordering::Less,
            (_, Self::CRat(_)) => std::cmp::Ordering::Greater,
            (Self::Sym(a), Self::Sym(b)) => a.cmp(b),
            (Self::Sym(_), Self::ScaledSym { .. }) => std::cmp::Ordering::Less,
            (Self::ScaledSym { .. }, Self::Sym(_)) => std::cmp::Ordering::Greater,
            (
                Self::ScaledSym {
                    factor: fa,
                    sym: sa,
                },
                Self::ScaledSym {
                    factor: fb,
                    sym: sb,
                },
            ) => sa.cmp(sb).then_with(|| cmp_crat(fa, fb)),
        }
    }
}

impl Coeff {
    pub fn zero() -> Self {
        Self::CRat(CRational::zero())
    }

    pub fn one() -> Self {
        Self::CRat(CRational::one())
    }

    pub fn from_i64(n: i64) -> Self {
        Self::CRat(CRational::from_i64(n))
    }

    pub fn real(q: Rational) -> Self {
        Self::CRat(CRational::real(q))
    }

    pub fn imag_unit() -> Self {
        Self::CRat(CRational::i())
    }

    pub fn sym(name: impl Into<SmolStr>) -> Self {
        Self::Sym(name.into())
    }

    pub fn is_zero(&self) -> bool {
        match self {
            Self::CRat(c) => c.is_zero(),
            Self::Sym(_) => false,
            Self::ScaledSym { factor, .. } => factor.is_zero(),
        }
    }

    pub fn is_one(&self) -> bool {
        matches!(self, Self::CRat(c) if *c == CRational::one())
    }

    pub fn conj(&self) -> Self {
        fn conj_factor(f: &str) -> String {
            if let Some(inner) = f.strip_prefix("conj(").and_then(|s| s.strip_suffix(')')) {
                inner.to_string()
            } else {
                format!("conj({f})")
            }
        }
        fn conj_sym(s: &str) -> SmolStr {
            let mut parts: Vec<String> = s.split('*').map(conj_factor).collect();
            parts.sort();
            SmolStr::from(parts.join("*"))
        }
        match self {
            Self::CRat(c) => Self::CRat(c.conj()),
            Self::Sym(s) => Self::Sym(conj_sym(s)),
            Self::ScaledSym { factor, sym } => Self::ScaledSym {
                factor: factor.conj(),
                sym: conj_sym(sym),
            },
        }
    }

    pub fn neg(&self) -> Self {
        match self {
            Self::CRat(c) => Self::CRat(-c.clone()),
            Self::Sym(s) => Self::ScaledSym {
                factor: CRational::from_i64(-1),
                sym: s.clone(),
            },
            Self::ScaledSym { factor, sym } => Self::ScaledSym {
                factor: -factor.clone(),
                sym: sym.clone(),
            },
        }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        if self.is_one() {
            return rhs.clone();
        }
        if rhs.is_one() {
            return self.clone();
        }
        match (self, rhs) {
            (Self::CRat(a), Self::CRat(b)) => Self::CRat(a * b),
            (Self::CRat(a), Self::Sym(s)) | (Self::Sym(s), Self::CRat(a)) => Self::ScaledSym {
                factor: a.clone(),
                sym: s.clone(),
            },
            (Self::CRat(a), Self::ScaledSym { factor, sym })
            | (Self::ScaledSym { factor, sym }, Self::CRat(a)) => Self::ScaledSym {
                factor: a * factor,
                sym: sym.clone(),
            },
            (Self::Sym(a), Self::Sym(b)) => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                Self::Sym(SmolStr::new(format!("{lo}*{hi}")))
            }
            (Self::Sym(a), Self::ScaledSym { factor, sym: b })
            | (Self::ScaledSym { factor, sym: b }, Self::Sym(a)) => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                Self::ScaledSym {
                    factor: factor.clone(),
                    sym: SmolStr::new(format!("{lo}*{hi}")),
                }
            }
            (Self::ScaledSym { factor: fa, sym: a }, Self::ScaledSym { factor: fb, sym: b }) => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                Self::ScaledSym {
                    factor: fa * fb,
                    sym: SmolStr::new(format!("{lo}*{hi}")),
                }
            }
        }
    }

    pub fn try_add(&self, rhs: &Self) -> Option<Self> {
        if self.is_zero() {
            return Some(rhs.clone());
        }
        if rhs.is_zero() {
            return Some(self.clone());
        }
        match (self, rhs) {
            (Self::CRat(a), Self::CRat(b)) => Some(Self::CRat(a + b)),
            (Self::Sym(a), Self::Sym(b)) if a == b => Some(Self::ScaledSym {
                factor: CRational::from_i64(2),
                sym: a.clone(),
            }),
            (Self::Sym(a), Self::ScaledSym { factor, sym: b })
            | (Self::ScaledSym { factor, sym: b }, Self::Sym(a))
                if a == b =>
            {
                let sum = factor + &CRational::one();
                if sum.is_zero() {
                    Some(Self::zero())
                } else if sum == CRational::one() {
                    Some(Self::Sym(a.clone()))
                } else {
                    Some(Self::ScaledSym {
                        factor: sum,
                        sym: a.clone(),
                    })
                }
            }
            (Self::ScaledSym { factor: fa, sym: a }, Self::ScaledSym { factor: fb, sym: b })
                if a == b =>
            {
                let sum = fa + fb;
                if sum.is_zero() {
                    Some(Self::zero())
                } else if sum == CRational::one() {
                    Some(Self::Sym(a.clone()))
                } else {
                    Some(Self::ScaledSym {
                        factor: sum,
                        sym: a.clone(),
                    })
                }
            }
            _ => None,
        }
    }
}

/// Scalar field of a presentation or linear category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ScalarField {
    Rational,
    ComplexRational,
    Cyclotomic(u32),
    Real,
}

/// Categorical object / core type.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Obj {
    /// Monoidal unit `I` (also the scalar-morphism endpoint `End(I) ≅ Scalar`).
    Unit,
    /// Scalar value type over `ScalarField`.
    Scalar(ScalarField),
    /// Index value drawn from a named finite domain (e.g. `vertices(L)`, `G`, `Simple(C)`).
    Index(SmolStr),
    /// Named object or simple object (e.g. `tau`, `e`, `m`, `H_site`, `Qubit`).
    Named(SmolStr),
    /// Monoidal tensor product `A * B` (`A ⊗ B`).
    Tensor(Box<Obj>, Box<Obj>),
    /// Direct sum `A + B` (`A ⊕ B`).
    DirectSum(Box<Obj>, Box<Obj>),
    /// Rigid dual `dual(A)` (`A*`).
    Dual(Box<Obj>),
    /// Morphism / operator space `Hom(A, B)` (`A -> B`).
    Hom(Box<Obj>, Box<Obj>),
    /// Dependent indexed family `forall i : D. A`.
    Forall {
        var: SmolStr,
        domain: SmolStr,
        body: Box<Obj>,
    },
    /// First-class theory/presentation type.
    Theory(SmolStr),
}

impl Obj {
    pub fn named(name: impl Into<SmolStr>) -> Self {
        Self::Named(name.into())
    }

    pub fn tensor(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Unit, x) | (x, Self::Unit) => x,
            (a, b) => Self::Tensor(Box::new(a), Box::new(b)),
        }
    }

    pub fn direct_sum(a: Self, b: Self) -> Self {
        Self::DirectSum(Box::new(a), Box::new(b))
    }

    pub fn dual(a: Self) -> Self {
        match a {
            Self::Unit => Self::Unit,
            Self::Dual(inner) => *inner,
            other => Self::Dual(Box::new(other)),
        }
    }

    pub fn hom(dom: Self, cod: Self) -> Self {
        Self::Hom(
            Box::new(dom.normalize_monoidal()),
            Box::new(cod.normalize_monoidal()),
        )
    }

    pub fn end(obj: Self) -> Self {
        Self::hom(obj.clone(), obj)
    }

    /// Flatten monoidal tensor associativity and drop `Unit` factors into right-associated canonical form.
    pub fn normalize_monoidal(&self) -> Self {
        fn collect(obj: &Obj, out: &mut Vec<Obj>) {
            match obj {
                Obj::Unit => {}
                Obj::Tensor(a, b) => {
                    collect(a, out);
                    collect(b, out);
                }
                Obj::DirectSum(a, b) => {
                    out.push(Obj::DirectSum(
                        Box::new(a.normalize_monoidal()),
                        Box::new(b.normalize_monoidal()),
                    ));
                }
                Obj::Dual(a) => match a.normalize_monoidal() {
                    Obj::Unit => {}
                    Obj::Dual(inner) => collect(&inner, out),
                    other => out.push(Obj::Dual(Box::new(other))),
                },
                Obj::Hom(a, b) => {
                    out.push(Obj::Hom(
                        Box::new(a.normalize_monoidal()),
                        Box::new(b.normalize_monoidal()),
                    ));
                }
                Obj::Forall { var, domain, body } => {
                    out.push(Obj::Forall {
                        var: var.clone(),
                        domain: domain.clone(),
                        body: Box::new(body.normalize_monoidal()),
                    });
                }
                other => out.push(other.clone()),
            }
        }
        let mut factors = Vec::new();
        collect(self, &mut factors);
        let mut iter = factors.into_iter().rev();
        let Some(mut acc) = iter.next() else {
            return Obj::Unit;
        };
        for f in iter {
            acc = Obj::Tensor(Box::new(f), Box::new(acc));
        }
        acc
    }

    /// Decompose a normalized monoidal object into its tensor factors (empty for `Unit`).
    pub fn tensor_factors(&self) -> Vec<Obj> {
        let mut out = Vec::new();
        fn push(obj: &Obj, out: &mut Vec<Obj>) {
            match obj {
                Obj::Unit => {}
                Obj::Tensor(a, b) => {
                    push(a, out);
                    push(b, out);
                }
                other => out.push(other.clone()),
            }
        }
        push(&self.normalize_monoidal(), &mut out);
        out
    }

    pub fn from_factors(factors: Vec<Obj>) -> Self {
        let mut iter = factors.into_iter().rev();
        let Some(mut acc) = iter.next() else {
            return Obj::Unit;
        };
        for f in iter {
            acc = Obj::Tensor(Box::new(f), Box::new(acc));
        }
        acc
    }
}

/// An index argument carried by a generator (site index, simple object label, or component).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IndexArg {
    Name(SmolStr),
    Int(i64),
    Shift { base: SmolStr, delta: i64 },
}

/// Finite domain over which `Sum` / `Prod` iterate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IndexDomain {
    Named(SmolStr),
    Range { start: i64, end: i64 },
    Elements(Vec<IndexArg>),
}

/// Core morphism / expression AST (orthogonal 10-construct kernel).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CoreTerm {
    /// Lexical variable reference.
    Var(SmolStr),
    /// Capture-avoiding first-class abstraction `fn (param : param_ty) => body`.
    Lam {
        param: SmolStr,
        param_ty: Obj,
        body: Box<CoreTerm>,
    },
    /// Function application `func(arg)`.
    App {
        func: Box<CoreTerm>,
        arg: Box<CoreTerm>,
    },
    /// Identity morphism `id(A) : A -> A`.
    Id(Obj),
    /// Sequential composition `f ; g : A -> C` (first `f : A -> B`, then `g : B -> C`).
    Comp(Box<CoreTerm>, Box<CoreTerm>),
    /// Parallel monoidal tensor product `f * g : A ⊗ C -> B ⊗ D`.
    Tensor(Box<CoreTerm>, Box<CoreTerm>),
    /// Zero morphism `0 : dom -> cod`.
    Zero { dom: Obj, cod: Obj },
    /// Scalar morphism `c : Unit -> Unit` (or standalone scalar value).
    Scalar(Coeff),
    /// Scalar multiplication `c * body`.
    Scale { coeff: Coeff, body: Box<CoreTerm> },
    /// Linear addition `lhs + rhs`.
    Add(Box<CoreTerm>, Box<CoreTerm>),
    /// Dagger / Hermitian adjoint `adj(body) : B -> A`.
    Adj(Box<CoreTerm>),
    /// Braiding `braid(left, right) : left ⊗ right -> right ⊗ left` (or inverse).
    Braid {
        left: Obj,
        right: Obj,
        inverse: bool,
    },
    /// Rigid evaluation `eval(obj) : dual(obj) ⊗ obj -> Unit`.
    Eval(Obj),
    /// Rigid coevaluation `coeval(obj) : Unit -> obj ⊗ dual(obj)`.
    Coeval(Obj),
    /// Categorical / operator partial or full trace `trace(traced, body)`.
    Trace { traced: Obj, body: Box<CoreTerm> },
    /// Generator from a theory presentation, e.g. `sigma.x[i]` or `v(a, b, c)`.
    Gen {
        name: SmolStr,
        indices: Vec<IndexArg>,
    },
    /// Finite indexed sum `sum(binder in domain) body`.
    Sum {
        binder: SmolStr,
        domain: IndexDomain,
        body: Box<CoreTerm>,
    },
    /// Finite indexed sequential product `prod(binder in domain) body`.
    Prod {
        binder: SmolStr,
        domain: IndexDomain,
        body: Box<CoreTerm>,
    },
}

impl CoreTerm {
    pub fn var(name: impl Into<SmolStr>) -> Self {
        Self::Var(name.into())
    }

    pub fn generator(name: impl Into<SmolStr>, indices: Vec<IndexArg>) -> Self {
        Self::Gen {
            name: name.into(),
            indices,
        }
    }

    pub fn comp(f: Self, g: Self) -> Self {
        Self::Comp(Box::new(f), Box::new(g))
    }

    pub fn tensor(f: Self, g: Self) -> Self {
        Self::Tensor(Box::new(f), Box::new(g))
    }

    pub fn plus(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }

    pub fn scale(coeff: Coeff, body: Self) -> Self {
        Self::Scale {
            coeff,
            body: Box::new(body),
        }
    }

    pub fn adj(body: Self) -> Self {
        Self::Adj(Box::new(body))
    }

    pub fn trace(traced: Obj, body: Self) -> Self {
        Self::Trace {
            traced,
            body: Box::new(body),
        }
    }
}

/// Generator declaration inside a [`CoreTheory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenDecl {
    pub name: SmolStr,
    pub index_params: Vec<(SmolStr, SmolStr)>,
    pub dom: Obj,
    pub cod: Obj,
    /// Optional explicit Hermitian/unitary/involutive tags.
    pub hermitian: bool,
    pub unitary: bool,
}

/// Equational relation `lhs = rhs` inside a [`CoreTheory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreRelation {
    pub name: SmolStr,
    pub params: Vec<(SmolStr, Obj)>,
    pub lhs: CoreTerm,
    pub rhs: CoreTerm,
}

/// Soundness classification of a programmable rewrite rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuleSoundness {
    /// Proved from theory axioms or verified by exact algebra/carrier normal form.
    Exact,
    /// Controlled approximation with explicit error grade.
    Approx(Err),
    /// Declared hypothesis tagged explicitly in `Epi`; never promoted to `Exact`.
    Assumed(SmolStr),
}

impl RuleSoundness {
    pub fn err(&self) -> Err {
        match self {
            Self::Exact => Err::exact(),
            Self::Approx(e) => e.clone(),
            Self::Assumed(label) => Err {
                trunc: weyl_types::Trunc::exact(),
                epi: weyl_types::EpiKind::from_source(
                    weyl_types::EpiSource::External(format!("assumed rule `{label}`")),
                    weyl_types::EpiMethod::ConservativeBound,
                ),
            },
        }
    }
}

/// First-class programmable rewrite rule `rule name(params...) : lhs ~> rhs @ soundness`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreRule {
    pub name: SmolStr,
    pub params: Vec<(SmolStr, Obj)>,
    pub lhs: CoreTerm,
    pub rhs: CoreTerm,
    pub soundness: RuleSoundness,
    pub bidirectional: bool,
}

/// Exact bulk SymTFT / Drinfeld center algebraic carrier attached to a `CoreTheory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BulkCarrier {
    /// Untwisted quantum double `D(Z_n) = Z(Vec_{Z_n})`.
    DrinfeldCyclic(u32),
    /// Twisted Dijkgraaf–Witten quantum double `D^omega(Z_n)` with 3-cocycle class coordinate in `H^3(Z_n, U(1)) ≅ Z_n`.
    DrinfeldTwistedCyclic { order: u32, cocycle_class: u32 },
    /// Non-abelian untwisted quantum double `D(S_n) = Z(Vec_{S_n})`.
    DrinfeldSymmetric(u32),
}

/// Structured sector classification of a condensation algebra inside `TransformKind::Condense`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CondensationSector {
    ElectricDirichlet {
        has_vacuum: bool,
        distinct_anyons: usize,
        named_algebra: bool,
    },
    MagneticNeumann {
        has_vacuum: bool,
        distinct_anyons: usize,
        named_algebra: bool,
    },
    FermionicObstructed,
    MutuallyNonLocal,
    DoubleSemionBoson {
        has_vacuum: bool,
        distinct_anyons: usize,
    },
    DoubleSemionObstructed,
    Unrecognized,
}

/// Structured duality classification inside `TransformKind::Dual`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DualityKind {
    ElectromagneticSwap,
    SymmetricGauging,
    Custom,
}

/// Built-in or user-defined transformation operator kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformKind {
    Gauge {
        group: SmolStr,
    },
    Condense {
        algebra: SmolStr,
        #[serde(default = "default_condense_sector")]
        sector: CondensationSector,
    },
    Dual {
        duality: SmolStr,
        #[serde(default = "default_duality_kind")]
        kind: DualityKind,
    },
    Project {
        constraint: SmolStr,
    },
    Fourier,
    SchriefferWolff {
        order: u32,
    },
    Pcut {
        order: u32,
    },
    Realize {
        realization: SmolStr,
    },
    UserFunctor {
        rules: Vec<SmolStr>,
    },
}

fn default_condense_sector() -> CondensationSector {
    CondensationSector::Unrecognized
}

fn default_duality_kind() -> DualityKind {
    DualityKind::Custom
}

/// First-class graded transformation operator `transform T : Theory_in -> Theory_out @ err`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreTransform {
    pub name: SmolStr,
    pub input_theory: SmolStr,
    pub output_theory: SmolStr,
    pub preconditions: Vec<SmolStr>,
    pub grade: Err,
    pub kind: TransformKind,
}

/// Cost metric for extracting a canonical representative from an E-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CostMetric {
    #[default]
    AstSize,
    MinCrossings,
    MinTerms,
}

/// One programmable step inside a `derive` pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeriveStep {
    /// Apply specific rewrite rules once (fixed-point single pass).
    Apply(Vec<SmolStr>),
    /// Saturate deterministically in a typed E-graph under the listed rules.
    Saturate {
        rules: Vec<SmolStr>,
        node_limit: usize,
        iter_limit: usize,
    },
    /// Normalize with a named carrier (e.g. `"monoidal"`, `"canonical"`, `"diagram"`).
    Normalize { carrier: SmolStr },
    /// Apply a named graded transformation operator.
    Transform {
        name: SmolStr,
        args: BTreeMap<SmolStr, String>,
    },
    /// Extract the lowest-cost equivalent term under `metric`.
    Extract { metric: CostMetric },
}

/// First-class programmable derivation pipeline `derive name from start { steps... }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDerive {
    pub name: SmolStr,
    pub theory: SmolStr,
    pub start: CoreTerm,
    pub steps: Vec<DeriveStep>,
}

/// Exact functorial realization `realize R : C_exact -> Model_phys`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreRealize {
    pub name: SmolStr,
    pub source_theory: SmolStr,
    pub target_theory: SmolStr,
    pub obj_map: BTreeMap<SmolStr, Obj>,
    pub gen_map: BTreeMap<SmolStr, CoreTerm>,
}

/// Unified first-class presentation (`Theory`) covering categories, groups, algebras,
/// SymTFT condensation data, string nets, tensor networks, and lattice Hamiltonians.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreTheory {
    pub name: SmolStr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bulk_carrier: Option<BulkCarrier>,
    pub params: Vec<(SmolStr, Obj)>,
    pub objects: Vec<SmolStr>,
    pub domains: BTreeMap<SmolStr, IndexDomain>,
    pub generators: BTreeMap<SmolStr, GenDecl>,
    pub relations: Vec<CoreRelation>,
    pub defs: BTreeMap<SmolStr, CoreTerm>,
    pub rules: Vec<CoreRule>,
    pub transforms: Vec<CoreTransform>,
    pub derives: Vec<CoreDerive>,
    pub realizations: Vec<CoreRealize>,
}

/// Complete checked Core Weyl module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreModule {
    pub theories: BTreeMap<SmolStr, CoreTheory>,
    pub global_rules: Vec<CoreRule>,
    pub global_transforms: Vec<CoreTransform>,
    pub global_derives: Vec<CoreDerive>,
    pub global_realizations: Vec<CoreRealize>,
}
