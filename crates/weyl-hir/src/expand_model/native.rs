//! Expansion recipes. The checker allocates the actual ExprIds in its own arena,
//! once in the preliminary family pass and once against the complete catalog.
//! Written leaves refer to the original expression, never to rendered core text.
use super::*;
use crate::hir::{CellSet, CondensationPlace, DomainExpr, GivenDecl, SiteExpr};
use rustc_hash::FxHashMap;
use weyl_canonical::PauliAxis;
use weyl_syntax::ast::SiteSet;
use weyl_types::Kind;

#[derive(Clone, Debug)]
pub(crate) enum Core {
    Written(Span),
    Zero,
    Ref(SmolStr),
    Gen(SmolStr, PauliAxis, SiteExpr),
    Member(SmolStr, SmolStr),
    Big {
        product: bool,
        index: SmolStr,
        domain: Option<DomainExpr>,
        body: Box<Core>,
    },
    Mul(Box<Core>, Box<Core>),
    Add(Box<Core>, Box<Core>, bool),
    Neg(Box<Core>),
    At(Span, Box<Core>),
}

impl Core {
    pub(super) fn at(self, span: Span) -> Self {
        Self::At(span, Box::new(self))
    }
    fn times(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
    pub(super) fn plus(self, rhs: Self, subtract: bool) -> Self {
        Self::Add(Box::new(self), Box::new(rhs), subtract)
    }
    pub(super) fn generator(field: &str, axis: PauliAxis, i: &str) -> Self {
        Self::Gen(field.into(), axis, SiteExpr::Var(i.into()))
    }
    pub(super) fn big(self, product: bool, i: &str, domain: Option<DomainExpr>) -> Self {
        Self::Big {
            product,
            index: i.into(),
            domain,
            body: Box::new(self),
        }
    }
    pub(super) fn family(full: &str, index: &str) -> Self {
        let base = full.split_once('_').map_or(full, |(base, _)| base);
        Self::Member(base.into(), index.into()).big(false, index, None)
    }
    pub(super) fn dangling(field: &str, prefix: &str, i: &str, boundary: &SmolStr) -> Self {
        Self::Gen(
            field.into(),
            PauliAxis::X,
            SiteExpr::Indexed {
                prefix: prefix.into(),
                var: i.into(),
                delta: 0,
            },
        )
        .big(false, i, Some(DomainExpr::Cells(boundary.clone())))
    }
    pub(super) fn rough(field: &str, prefix: &str, i: &str) -> Self {
        let z = |p: &str, delta| {
            Self::Gen(
                field.into(),
                PauliAxis::Z,
                SiteExpr::Indexed {
                    prefix: p.into(),
                    var: i.into(),
                    delta,
                },
            )
        };
        z(prefix, 0).times(z("h", 0)).times(z(prefix, 1))
    }
    pub(super) fn terms(terms: &[MTerm]) -> Self {
        let mut sum: Option<Self> = None;
        for t in terms {
            let rhs = t
                .coeff
                .iter()
                .map(|c| c.expr.clone())
                .chain(std::iter::once(t.expr.clone()))
                .reduce(Self::times)
                .unwrap();
            sum = Some(match sum {
                None if t.sign < 0 => Self::Neg(Box::new(rhs)),
                None => rhs,
                Some(lhs) => lhs.plus(rhs, t.sign < 0),
            });
        }
        sum.unwrap_or(Self::Zero)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Factor {
    pub text: String,
    pub expr: Core,
}

impl From<&Operand> for Factor {
    fn from(o: &Operand) -> Self {
        Self {
            text: o.text.clone(),
            expr: Core::Written(o.span),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Step {
    Given(Box<GivenDecl>),
    Define {
        name: SmolStr,
        family: Option<FamilyIndex>,
        expr: Core,
    },
    Integrate {
        name: SmolStr,
        source: Span,
    },
    Coupling(SmolStr),
    Condenses {
        boundary: SmolStr,
        anyons: Vec<SmolStr>,
        place: CondensationPlace,
    },
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Plan {
    pub before: BTreeMap<u32, Vec<(Span, Step)>>,
    pub after: BTreeMap<u32, Vec<(Span, Step)>>,
    pub omit: BTreeSet<u32>,
    pub expressions: FxHashMap<Span, Core>,
}

impl Expander {
    pub(super) fn before(&mut self, span: Span, step: Step) {
        self.plan
            .before
            .entry(self.statement.start)
            .or_default()
            .push((span, step));
    }
    pub(super) fn after(&mut self, span: Span, step: Step) {
        self.plan
            .after
            .entry(self.statement.start)
            .or_default()
            .push((span, step));
    }
    pub(super) fn qubit(&mut self, name: &str, cells: CellSet, lattice: &str) {
        self.before(
            self.origin,
            Step::Given(Box::new(GivenDecl {
                names: vec![name.into()],
                kind: Kind::Algebra,
                identity: GivenIdentity::QubitField {
                    on_sites: SiteSet::new(cells, lattice),
                    identity: None,
                },
            })),
        );
    }
}
