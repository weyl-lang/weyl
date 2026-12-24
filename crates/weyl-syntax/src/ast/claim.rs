//! Typed views of the clauses of a `claim`.

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use super::statement::{Assignment, Cohomology, Written, all_written, assignments, cohomology};
use super::term::{Term, term};
use super::{GroupExpr, group_expr, has, is_word, names, node, nodes, spelled, tokens};
use crate::cst::{SyntaxKind, SyntaxNode};
use crate::token::TokenKind;

/// Where a condensation is claimed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    /// `at x = 0, κ₁ = 0 [in K]`.
    Point {
        assignments: Vec<Assignment>,
        within: Option<SmolStr>,
    },
    /// `at fixed point of K`.
    FixedPoint(SmolStr),
}

/// One property of a property claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Property {
    /// `Hermitian`, `projector`, `G-injective`: the word as written.
    Named(SmolStr),
    /// `invariant under 𝒢`.
    InvariantUnder(SmolStr),
    /// `depth 2 unitary`.
    DepthUnitary(SmolStr),
    /// `conserves N and Sᶻ`.
    Conserves(Vec<SmolStr>),
}

/// The relation of a relation claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimRelation {
    Equal,
    Approximate,
    Cohomologous,
}

/// Both signs, or one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocusSign {
    Plus,
    Minus,
    Both,
}

/// What a momentum component is set to on a locus.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocusValue {
    /// `0`.
    Number(SmolStr),
    /// `k_y`, `π`, `π/c`.
    Name {
        name: SmolStr,
        over: Option<SmolStr>,
    },
}

/// `k_x = ± k_y`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Locus {
    pub component: SmolStr,
    pub sign: Option<LocusSign>,
    pub value: LocusValue,
    /// The locus as written.
    pub text: String,
}

/// One clause of a claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Claim {
    Commutation {
        of: SmolStr,
        under: Option<SmolStr>,
    },
    GroundSpace {
        of: SmolStr,
        dimension: Written,
    },
    CylinderSpace {
        boundaries: [SmolStr; 2],
        dimension: Written,
        under: Option<SmolStr>,
    },
    Admissibility {
        boundary: SmolStr,
        phase: Written,
    },
    Class {
        of: Written,
        cohomology: Cohomology,
        class: Vec<SmolStr>,
    },
    Degeneracy {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    CosetRank {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    Membership {
        state: SmolStr,
        set: SmolStr,
    },
    GroundState {
        state: Written,
        of: Written,
    },
    PullThrough {
        operator: Written,
        tensor: SmolStr,
    },
    Inequivalence {
        lhs: Written,
        rhs: Written,
    },
    Representation {
        element: SmolStr,
        family: Written,
        group: GroupExpr,
    },
    Condensation {
        boundary: Written,
        condensate: Written,
        lagrangian_of: Option<SmolStr>,
        place: Option<Place>,
        under: Option<SmolStr>,
    },
    Conservation {
        target: Written,
        charges: Vec<SmolStr>,
    },
    Irrep {
        target: Written,
        label: SmolStr,
        point: Option<Term>,
        group: SmolStr,
    },
    Property {
        targets: Vec<Written>,
        properties: Vec<Property>,
    },
    Node {
        target: Written,
        value: Written,
        locus: Locus,
    },
    Relation {
        lhs: Written,
        relation: ClaimRelation,
        rhs: Written,
        /// `within 3σ`: the number of standard deviations.
        tolerance: Option<SmolStr>,
    },
}

/// A clause and the node it was read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clause {
    pub node: SyntaxNode,
    /// `None` where the clause is incomplete.
    pub claim: Option<Claim>,
}

fn scope(clause: &SyntaxNode, word: &str) -> Option<SmolStr> {
    nodes(clause, SyntaxKind::Scope)
        .iter()
        .find(|scope| has(scope, word))
        .and_then(|scope| names(scope).into_iter().next())
}

fn conserved(clause: &SyntaxNode) -> Vec<SmolStr> {
    node(clause, SyntaxKind::ConservesClause)
        .map(|charges| names(&charges))
        .unwrap_or_default()
}

fn property(property: &SyntaxNode) -> Property {
    if node(property, SyntaxKind::ConservesClause).is_some() {
        return Property::Conserves(conserved(property));
    }
    if let Some(depth) = node(property, SyntaxKind::NumberLit) {
        return Property::DepthUnitary(spelled(&depth));
    }
    match names(property).into_iter().next() {
        Some(group) => Property::InvariantUnder(group),
        None => Property::Named(spelled(property)),
    }
}

fn locus(locus: &SyntaxNode) -> Option<Locus> {
    let mut named = names(locus).into_iter();
    let component = named.next()?;
    let mut sign = tokens(locus).iter().find_map(|t| match t.kind() {
        TokenKind::Plus => Some(LocusSign::Plus),
        TokenKind::Minus => Some(LocusSign::Minus),
        _ => None,
    });
    let slashed = tokens(locus).iter().any(|t| t.kind() == TokenKind::Slash);
    let number = node(locus, SyntaxKind::NumberLit).map(|n| spelled(&n));
    let mut rest: Vec<SmolStr> = named.collect();
    let value = match (rest.is_empty(), number) {
        (true, Some(number)) => LocusValue::Number(number),
        (_, number) => {
            let over = match number {
                Some(number) => Some(number),
                None if slashed => rest.pop(),
                None => None,
            };
            let mut name = rest.concat();
            if let Some(unsigned) = name.strip_prefix('±') {
                sign = Some(LocusSign::Both);
                name = unsigned.to_string();
            }
            LocusValue::Name {
                name: name.into(),
                over,
            }
        }
    };
    Some(Locus {
        component,
        sign,
        value,
        text: locus.trimmed_text(),
    })
}

fn pair(names: &[SmolStr]) -> Option<[SmolStr; 2]> {
    match names {
        [first, second] => Some([first.clone(), second.clone()]),
        _ => None,
    }
}

fn claim(clause: &SyntaxNode) -> Option<Claim> {
    let sides = all_written(clause);
    let named = names(clause);
    let side = |at: usize| sides.get(at).cloned();
    Some(match clause.kind() {
        SyntaxKind::CommutationClaim => Claim::Commutation {
            of: named.first()?.clone(),
            under: scope(clause, "under"),
        },
        SyntaxKind::GroundSpaceClaim => Claim::GroundSpace {
            of: named.first()?.clone(),
            dimension: side(0)?,
        },
        SyntaxKind::CylinderSpaceClaim => Claim::CylinderSpace {
            boundaries: pair(&named)?,
            dimension: side(0)?,
            under: scope(clause, "under"),
        },
        SyntaxKind::AdmissibilityClaim => Claim::Admissibility {
            boundary: named.first()?.clone(),
            phase: side(0)?,
        },
        SyntaxKind::ClassClaim => Claim::Class {
            of: side(0)?,
            cohomology: cohomology(clause)?,
            class: nodes(clause, SyntaxKind::NumberLit)
                .iter()
                .map(spelled)
                .collect(),
        },
        SyntaxKind::DegeneracyClaim | SyntaxKind::CosetRankClaim => {
            let (tensor, boundaries) = named.split_first()?;
            let tensor = tensor.clone();
            let boundaries = pair(boundaries)?;
            let value = spelled(&node(clause, SyntaxKind::NumberLit)?);
            if clause.kind() == SyntaxKind::DegeneracyClaim {
                Claim::Degeneracy {
                    tensor,
                    boundaries,
                    value,
                }
            } else {
                Claim::CosetRank {
                    tensor,
                    boundaries,
                    value,
                }
            }
        }
        SyntaxKind::MembershipClaim => Claim::Membership {
            state: named.first()?.clone(),
            set: named.get(1)?.clone(),
        },
        SyntaxKind::GroundStateClaim => Claim::GroundState {
            state: side(0)?,
            of: side(1)?,
        },
        SyntaxKind::PullThroughClaim => Claim::PullThrough {
            operator: side(0)?,
            tensor: named.first()?.clone(),
        },
        SyntaxKind::InequivalenceClaim => Claim::Inequivalence {
            lhs: side(0)?,
            rhs: side(1)?,
        },
        SyntaxKind::RepresentationClaim => Claim::Representation {
            element: named.first()?.clone(),
            family: side(0)?,
            group: group_expr(clause)?,
        },
        SyntaxKind::CondensationClaim => {
            let fixed = nodes(clause, SyntaxKind::Scope)
                .iter()
                .find(|scope| has(scope, "fixed"))
                .and_then(|scope| names(scope).into_iter().next());
            let place = match (fixed, node(clause, SyntaxKind::AtClause)) {
                (Some(phase), _) => Some(Place::FixedPoint(phase)),
                (None, Some(point)) => Some(Place::Point {
                    assignments: assignments(&point),
                    within: scope(clause, "in"),
                }),
                (None, None) => None,
            };
            Claim::Condensation {
                boundary: side(0)?,
                condensate: side(1)?,
                lagrangian_of: tokens(clause)
                    .iter()
                    .any(|t| is_word(t, "Lagrangian"))
                    .then(|| named.first().cloned())
                    .flatten(),
                place,
                under: scope(clause, "under"),
            }
        }
        SyntaxKind::ConservationClaim => Claim::Conservation {
            target: side(0)?,
            charges: conserved(clause),
        },
        SyntaxKind::IrrepClaim => Claim::Irrep {
            target: side(0)?,
            label: spelled(&node(clause, SyntaxKind::IrrepLabel)?),
            point: nodes(clause, SyntaxKind::Operand).get(1).map(term),
            group: spelled(&node(clause, SyntaxKind::PointGroupName)?),
        },
        SyntaxKind::PropertyClaim => Claim::Property {
            targets: sides,
            properties: nodes(clause, SyntaxKind::Property)
                .iter()
                .map(property)
                .collect(),
        },
        SyntaxKind::NodeClaim => Claim::Node {
            target: side(0)?,
            value: side(1)?,
            locus: locus(&node(clause, SyntaxKind::Locus)?)?,
        },
        SyntaxKind::RelationClaim => Claim::Relation {
            lhs: side(0)?,
            relation: tokens(clause).iter().find_map(|t| match t.kind() {
                TokenKind::Eq => Some(ClaimRelation::Equal),
                TokenKind::Approx => Some(ClaimRelation::Approximate),
                TokenKind::Cohomologous => Some(ClaimRelation::Cohomologous),
                _ => None,
            })?,
            rhs: side(1)?,
            tolerance: node(clause, SyntaxKind::Tolerance)
                .and_then(|tolerance| node(&tolerance, SyntaxKind::NumberLit))
                .map(|sigmas| spelled(&sigmas)),
        },
        _ => return None,
    })
}

/// The clauses of a `claim` statement, in the order written.
pub fn clauses(stmt: &SyntaxNode) -> Vec<Clause> {
    stmt.children()
        .into_iter()
        .filter(|clause| clause.kind() != SyntaxKind::ErrorNode)
        .map(|clause| Clause {
            claim: claim(&clause),
            node: clause,
        })
        .collect()
}
