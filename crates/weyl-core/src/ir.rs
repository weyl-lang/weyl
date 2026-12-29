//! Core IR types: objects/types, morphisms/terms, presentations, rules, transforms,
//! derivation pipelines, and functorial realizations.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::CRational;
use weyl_num::Rational;
use weyl_types::{Err, FusionCat};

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

    fn scaled(factor: CRational, sym: SmolStr) -> Self {
        if factor.is_zero() {
            Self::zero()
        } else if factor == CRational::one() {
            Self::Sym(sym)
        } else {
            Self::ScaledSym { factor, sym }
        }
    }

    fn parts<'a>(&'a self, one: &'a CRational) -> (&'a CRational, Option<&'a SmolStr>) {
        match self {
            Self::CRat(c) => (c, None),
            Self::Sym(s) => (one, Some(s)),
            Self::ScaledSym { factor, sym } => (factor, Some(sym)),
        }
    }

    pub fn neg(&self) -> Self {
        match self {
            Self::CRat(c) => Self::CRat(-c),
            Self::Sym(s) => Self::scaled(CRational::from_i64(-1), s.clone()),
            Self::ScaledSym { factor, sym } => Self::scaled(-factor, sym.clone()),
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
        if let (Self::CRat(a), Self::CRat(b)) = (self, rhs) {
            return Self::CRat(a * b);
        }
        let one = CRational::one();
        let (a, x) = self.parts(&one);
        let (b, y) = rhs.parts(&one);
        let sym = match (x, y) {
            // Nested products must have the same normal form regardless
            // of grouping. Sorting only the two operands is insufficient.
            (Some(x), Some(y)) => {
                let mut factors = x.split('*').chain(y.split('*')).collect::<Vec<_>>();
                factors.sort_unstable();
                SmolStr::new(factors.join("*"))
            }
            (Some(s), None) | (None, Some(s)) => s.clone(),
            _ => return Self::CRat(a * b),
        };
        Self::scaled(a * b, sym)
    }

    pub fn try_add(&self, rhs: &Self) -> Option<Self> {
        if self.is_zero() {
            return Some(rhs.clone());
        }
        if rhs.is_zero() {
            return Some(self.clone());
        }
        if let (Self::CRat(a), Self::CRat(b)) = (self, rhs) {
            return Some(Self::CRat(a + b));
        }
        let one = CRational::one();
        let (a, x) = self.parts(&one);
        let (b, y) = rhs.parts(&one);
        let sym = x?;
        (Some(sym) == y).then(|| Self::scaled(a + b, sym.clone()))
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

impl IndexDomain {
    /// Shared expansion policy for symbolic diagrams and both concrete
    /// normalizers. Preserve inclusive ranges and guard the span against overflow.
    pub(crate) fn small_elements(&self) -> Option<Vec<IndexArg>> {
        match self {
            Self::Range { start, end }
                if end
                    .checked_sub(*start)
                    .is_some_and(|span| (0..=32).contains(&span)) =>
            {
                Some((*start..=*end).map(IndexArg::Int).collect())
            }
            Self::Elements(els) if els.len() <= 32 => Some(els.clone()),
            _ => None,
        }
    }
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
    /// Visit every node once in prefix order, including terms beneath binders.
    /// Names are syntactic here. Expand local definitions before inspecting
    /// which generators a diagram uses.
    pub fn subterms(&self) -> impl Iterator<Item = &Self> {
        let mut stack = vec![self];
        std::iter::from_fn(move || {
            let next = stack.pop()?;
            match next {
                Self::Comp(a, b)
                | Self::Tensor(a, b)
                | Self::Add(a, b)
                | Self::App { func: a, arg: b } => {
                    stack.push(b);
                    stack.push(a);
                }
                Self::Adj(body)
                | Self::Scale { body, .. }
                | Self::Trace { body, .. }
                | Self::Lam { body, .. }
                | Self::Sum { body, .. }
                | Self::Prod { body, .. } => stack.push(body),
                Self::Gen { .. }
                | Self::Var(_)
                | Self::Id(_)
                | Self::Zero { .. }
                | Self::Scalar(_)
                | Self::Braid { .. }
                | Self::Eval(_)
                | Self::Coeval(_) => {}
            }
            Some(next)
        })
    }

    pub fn generator_names(&self) -> impl Iterator<Item = &SmolStr> {
        self.subterms().filter_map(|t| match t {
            Self::Gen { name, .. } => Some(name),
            _ => None,
        })
    }

    pub fn coefficients(&self) -> impl Iterator<Item = &Coeff> {
        self.subterms().filter_map(|t| match t {
            Self::Scalar(k) | Self::Scale { coeff: k, .. } => Some(k),
            _ => None,
        })
    }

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
    /// The operator algebra this generator is declared to belong to. Nothing infers it from
    /// the generator's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algebra: Option<GenAlgebra>,
}

impl GenDecl {
    /// Use formal names to check the image before choosing any concrete site.
    pub fn prototype(&self) -> CoreTerm {
        CoreTerm::generator(
            self.name.clone(),
            self.index_params
                .iter()
                .map(|(p, _)| IndexArg::Name(p.clone()))
                .collect(),
        )
    }

    /// Equations of one member of a generator family, in declaration order.
    /// Composition is diagrammatic, so adj(f) ; f acts on the codomain.
    pub fn attribute_laws(
        &self,
        indices: Vec<IndexArg>,
    ) -> impl Iterator<Item = (&'static str, CoreTerm, CoreTerm)> {
        self.attribute_equations(
            CoreTerm::generator(self.name.clone(), indices),
            CoreTerm::adj,
            CoreTerm::comp,
            |obj| CoreTerm::Id(obj.clone()),
        )
    }

    /// Interpret the same ordered equations directly on a named Lean image.
    /// This avoids expanding a potentially large physical circuit for each law.
    pub fn attribute_equations<T: Clone>(
        &self,
        f: T,
        adjoint: impl FnOnce(T) -> T,
        compose: impl Fn(T, T) -> T,
        identity: impl Fn(&Obj) -> T,
    ) -> impl Iterator<Item = (&'static str, T, T)> {
        let adj = adjoint(f.clone());
        [
            self.hermitian
                .then(|| ("hermitian", adj.clone(), f.clone())),
            self.unitary.then(|| {
                (
                    "unitary_left",
                    compose(adj.clone(), f.clone()),
                    identity(&self.cod),
                )
            }),
            self.unitary
                .then(|| ("unitary_right", compose(f, adj), identity(&self.dom))),
        ]
        .into_iter()
        .flatten()
    }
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

/// The exact algebraic data a theory is attached to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Carrier {
    /// A modular bulk: its objects are anyons and it can be condensed.
    Bulk(Bulk),
    /// A fusion category: boundary symmetry, string net or MPO algebra. It has no bulk
    /// modular data and nothing condenses in it.
    Fusion(FusionCat),
}

/// A bulk SymTFT. Every bulk has exactly one representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Bulk {
    /// `D^ω(G) = Z(Vec_G^ω)`. `group` is a canonical group name and `cocycle` holds the
    /// coordinates of `[ω]` in `H³(G, U(1))`, empty for the untwisted double.
    Double { group: SmolStr, cocycle: Vec<u32> },
    /// `Z(C)` of a category that is not a group's.
    Center(FusionCat),
}

impl Bulk {
    /// `D^ω(G)`; a vanishing cocycle class is the untwisted double.
    pub fn double(group: impl Into<SmolStr>, cocycle: Vec<u32>) -> Self {
        let trivial = cocycle.iter().all(|k| *k == 0);
        Self::Double {
            group: group.into(),
            cocycle: if trivial { Vec::new() } else { cocycle },
        }
    }

    /// `Z(C)`, where `Z(Vec_G) ≅ Z(Rep G) ≅ D(G)`.
    pub fn center(category: FusionCat) -> Self {
        match category {
            FusionCat::Vec(group) | FusionCat::Rep(group) => Self::double(group, Vec::new()),
            other => Self::Center(other),
        }
    }
}

/// The spelling the carrier clause of a theory takes.
impl std::fmt::Display for Carrier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bulk(bulk) => bulk.fmt(f),
            Self::Fusion(category) => write!(f, "fusion({category})"),
        }
    }
}

impl std::fmt::Display for Bulk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Double { group, cocycle } if cocycle.is_empty() => write!(f, "drinfeld({group})"),
            Self::Double { group, cocycle } => {
                write!(f, "drinfeld_twisted({group}")?;
                for coordinate in cocycle {
                    write!(f, ", {coordinate}")?;
                }
                f.write_str(")")
            }
            Self::Center(category) => write!(f, "double({category})"),
        }
    }
}

/// One summand `multiplicity · name` of a condensation algebra as declared. A lone name may
/// also refer to one of the bulk's Lagrangian algebras.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgebraSummand {
    pub name: SmolStr,
    pub multiplicity: u32,
}

impl std::fmt::Display for AlgebraSummand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.multiplicity != 1 {
            write!(f, "{}*", self.multiplicity)?;
        }
        f.write_str(&self.name)
    }
}

/// `{1, e}`, `{A, B, 2*C}`.
pub fn format_algebra(algebra: &[AlgebraSummand]) -> String {
    let items: Vec<String> = algebra.iter().map(ToString::to_string).collect();
    format!("{{{}}}", items.join(", "))
}

/// How a condensation or duality acts on terms, as established by the authority on the
/// bulk's modular data. The rewrite engine carries it out and judges nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifiedTransform {
    /// Transport along this declared realization.
    Functor { realization: SmolStr },
    /// Send every listed object to that many copies of the unit and leave the others alone.
    Quotient { condensed: BTreeMap<SmolStr, u32> },
}

/// What the authority found out about one transform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformVerdict {
    Verified(VerifiedTransform),
    /// Admissible, but its action on terms is not determined by what was declared.
    Undetermined(String),
    /// Refuted, or nothing declared can establish it.
    Obstructed(String),
}

/// Verdicts by transform name.
pub type TransformVerdicts = BTreeMap<SmolStr, TransformVerdict>;

/// One closed MPO symmetry loop `O_a` of a fusion category.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MpoLoop {
    pub name: SmolStr,
    pub simple_index: usize,
    /// `a* = a`.
    pub hermitian: bool,
    /// `d_a = 1`.
    pub unitary: bool,
}

/// Built-in or user-defined transformation operator kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformKind {
    Gauge {
        group: SmolStr,
    },
    /// Condense the declared algebra; what it is is decided by the carrier's modular data.
    Condense {
        algebra: Vec<AlgebraSummand>,
    },
    /// Act by the braided autoequivalence the named realization declares, or by the
    /// boundary-exchanging one of the bulk if none is named.
    Dual {
        realization: Option<SmolStr>,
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
    /// Normalize with a named carrier (`"monoidal"`, `"canonical"`, or one the host registers).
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
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CoreRealize {
    pub name: SmolStr,
    pub source_theory: SmolStr,
    pub target_theory: SmolStr,
    pub obj_map: BTreeMap<SmolStr, Obj>,
    pub gen_map: BTreeMap<SmolStr, CoreTerm>,
}

impl CoreRealize {
    /// Object map for a verified quotient. Multiplicity m gives m copies
    /// of the unit. The quotient witness supplies no generator images.
    pub fn quotient(tr: &CoreTransform, condensed: &BTreeMap<SmolStr, u32>) -> Self {
        let obj_map = condensed
            .iter()
            .filter(|(_, m)| **m > 0)
            .map(|(name, &m)| {
                let image = (1..m).fold(Obj::Unit, |a, _| Obj::direct_sum(a, Obj::Unit));
                (name.clone(), image)
            })
            .collect();
        Self {
            name: tr.name.clone(),
            source_theory: tr.input_theory.clone(),
            target_theory: tr.output_theory.clone(),
            obj_map,
            gen_map: BTreeMap::new(),
        }
    }
}

/// Algebraic carrier role attached to a generator declaration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenAlgebra {
    Pauli {
        family: SmolStr,
        axis: weyl_canonical::PauliAxis,
    },
    Majorana {
        family: SmolStr,
    },
    Fermion {
        family: SmolStr,
        dagger: bool,
    },
    /// Closed MPO symmetry loop operator `O_a` of a fusion category string-net realization.
    MpoLoop {
        category: FusionCat,
        simple_index: usize,
    },
}

impl GenDecl {
    /// A generator of an operator algebra acting on `on`, with the adjoint and unitarity
    /// properties that algebra gives it.
    pub fn in_algebra(
        name: impl Into<SmolStr>,
        index_params: Vec<(SmolStr, SmolStr)>,
        on: Obj,
        algebra: GenAlgebra,
    ) -> Self {
        let self_adjoint_unitary = matches!(
            algebra,
            GenAlgebra::Pauli { .. } | GenAlgebra::Majorana { .. }
        );
        Self {
            name: name.into(),
            index_params,
            dom: on.clone(),
            cod: on,
            hermitian: self_adjoint_unitary,
            unitary: self_adjoint_unitary,
            algebra: Some(algebra),
        }
    }
}

/// Unified first-class presentation (`Theory`) covering categories, groups, algebras,
/// SymTFT condensation data, string nets, tensor networks, and lattice Hamiltonians.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreTheory {
    pub name: SmolStr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carrier: Option<Carrier>,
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

/// Name, quantified parameters and sides of a presentation equation.
pub type LawRef<'a> = (
    &'a SmolStr,
    &'a [(SmolStr, Obj)],
    &'a CoreTerm,
    &'a CoreTerm,
);

impl CoreTheory {
    /// Only a bare image of the same arity forwards the input indices.
    pub fn bare_image(&self, image: &CoreTerm, arity: usize) -> Option<&GenDecl> {
        let CoreTerm::Gen { name, indices } = image else {
            return None;
        };
        self.generators
            .get(name)
            .filter(|g| indices.is_empty() && g.name == *name && g.index_params.len() == arity)
    }

    /// The exact equations with no local binders. Their coefficients may
    /// still be symbolic and therefore outside a numerical evaluator.
    pub fn closed_laws(&self) -> impl Iterator<Item = LawRef<'_>> {
        self.exact_laws()
            .filter(|(_, params, _, _)| params.is_empty())
    }

    pub fn exact_laws(&self) -> impl Iterator<Item = LawRef<'_>> {
        self.relations
            .iter()
            .map(|r| (&r.name, r.params.as_slice(), &r.lhs, &r.rhs))
            .chain(
                self.rules
                    .iter()
                    .filter(|r| matches!(r.soundness, RuleSoundness::Exact))
                    .map(|r| (&r.name, r.params.as_slice(), &r.lhs, &r.rhs)),
            )
    }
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

/// The theory the declared fields and models of a program are lowered to. A program refers
/// to it by this name and cannot declare another one.
pub const SURFACE_THEORY: &str = "SurfaceModel";

impl CoreModule {
    /// Lowering registers a theory-local map globally too. Deduplicate only
    /// identical declarations so a conflicting generator image remains visible.
    pub fn realizations(&self) -> impl Iterator<Item = &CoreRealize> {
        let mut seen = std::collections::BTreeSet::new();
        self.global_realizations
            .iter()
            .chain(self.theories.values().flat_map(|t| &t.realizations))
            .filter(move |r| seen.insert(*r))
    }

    /// Whether the program declares core items of its own, beyond [`SURFACE_THEORY`].
    pub fn has_declared_items(&self) -> bool {
        !self.global_rules.is_empty()
            || !self.global_transforms.is_empty()
            || !self.global_derives.is_empty()
            || !self.global_realizations.is_empty()
            || self.theories.keys().any(|name| name != SURFACE_THEORY)
    }
}
