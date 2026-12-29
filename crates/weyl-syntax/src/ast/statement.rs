//! Typed views of the derivation statements.

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use super::term::{Term, term};
use super::{
    GroupExpr, IndexBinding, Number, group_expr, group_exprs, has, index_bindings, is_word, name,
    names, node, nodes, number, spelled, tokens,
};
use crate::cst::{SyntaxKind, SyntaxNode};
use crate::token::{TokenKind, decode_superscript};

/// `κ₁ = κ₂ = 0`: the names set and the value they are set to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    pub unit: Option<SmolStr>,
    pub names: Vec<SmolStr>,
    pub value: Number,
}

pub(super) fn assignments(parent: &SyntaxNode) -> Vec<Assignment> {
    nodes(parent, SyntaxKind::Assignment)
        .iter()
        .filter_map(|assignment| {
            Some(Assignment {
                unit: node(assignment, SyntaxKind::Unit).map(|u| spelled(&u)),
                names: names(assignment),
                value: number(&node(assignment, SyntaxKind::NumberLit)?),
            })
        })
        .collect()
}

fn point(parent: &SyntaxNode) -> Option<Vec<Assignment>> {
    node(parent, SyntaxKind::AtClause).map(|clause| assignments(&clause))
}

/// `units ℏ = k_B = 1`.
pub fn units(stmt: &SyntaxNode) -> Option<Vec<Assignment>> {
    node(stmt, SyntaxKind::UnitList).map(|list| assignments(&list))
}

/// The order a series is kept to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Truncation {
    /// `O(x¹⁵)`: the remainder order in one variable; `None` when the power is not a
    /// positive whole number.
    Remainder {
        variable: SmolStr,
        order: Option<u32>,
    },
    /// `total order 4 in (t, δ)`: the kept total order.
    Total {
        variables: Vec<SmolStr>,
        order: Option<u32>,
    },
}

fn exponent(power: &SyntaxNode) -> Option<i32> {
    let parts = tokens(power);
    if let [superscript] = parts.as_slice()
        && superscript.kind() == TokenKind::Superscript
    {
        return decode_superscript(superscript.text())
            .replace('\u{2212}', "-")
            .parse()
            .ok();
    }
    let magnitude: i32 = parts
        .iter()
        .find(|t| t.kind() == TokenKind::Number)?
        .text()
        .parse()
        .ok()?;
    Some(if parts.iter().any(|t| t.kind() == TokenKind::Minus) {
        -magnitude
    } else {
        magnitude
    })
}

fn truncation(parent: &SyntaxNode) -> Option<Truncation> {
    if let Some(bound) = node(parent, SyntaxKind::OrderBound) {
        return Some(Truncation::Remainder {
            variable: name(&bound)?,
            order: match node(&bound, SyntaxKind::Power) {
                Some(power) => exponent(&power).and_then(|n| u32::try_from(n).ok()),
                None => Some(1),
            },
        });
    }
    let total = node(parent, SyntaxKind::TotalOrder)?;
    Some(Truncation::Total {
        variables: names(&total),
        order: node(&total, SyntaxKind::NumberLit).and_then(|n| spelled(&n).parse().ok()),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpansionMethod {
    #[serde(rename = "pCUT")]
    Pcut,
    #[serde(rename = "SW")]
    SchriefferWolff,
}

impl std::fmt::Display for ExpansionMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pcut => "pCUT",
            Self::SchriefferWolff => "SW",
        })
    }
}

/// `to O(x¹⁵) at κ₁ = 1/100`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandSpec {
    pub truncation: Truncation,
    pub point: Option<Vec<Assignment>>,
    pub node: SyntaxNode,
}

/// The sector an expansion is restricted to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SectorChoice {
    /// `in the sector Low`.
    Named(SmolStr),
    /// `in the sector where every conserved A, B equals +1`.
    Conserved {
        charges: Vec<SmolStr>,
        value: Number,
    },
}

/// `expand H_eff ≔ pCUT of H around H₀ …`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expansion {
    pub start_order: Option<SmolStr>,
    pub name: SmolStr,
    pub method: ExpansionMethod,
    /// The expanded operator and the unperturbed one; `None` where the expression did
    /// not parse.
    pub target: Option<SyntaxNode>,
    pub around: Option<SyntaxNode>,
    pub specs: Vec<ExpandSpec>,
    pub sector: Option<SectorChoice>,
}

fn operand(operand: &SyntaxNode) -> Option<SyntaxNode> {
    operand
        .children()
        .into_iter()
        .find(|n| n.kind() != SyntaxKind::ErrorNode)
}

/// An integration with two ordinary operator operands uses the same typed
/// input as an explicit expansion. Preserve the operand nodes and their spans.
pub fn integration(stmt: &SyntaxNode, method: ExpansionMethod) -> Option<Expansion> {
    let def = definition(stmt)?;
    let [head] = def.heads.as_slice() else {
        return None;
    };
    let DefinitionBody::Expression(body) = def.body else {
        return None;
    };
    if def.family.is_some() {
        return None;
    }
    integration_expr(body.node.as_ref()?, head.term.name()?.into(), method)
}

/// Resolve a nested integration just like a top-level one, keeping both operands
/// and the order at their original locations.
pub fn integration_expr(
    body: &SyntaxNode,
    name: SmolStr,
    method: ExpansionMethod,
) -> Option<Expansion> {
    use super::term::Script;
    let Term::Construction(parts) = term(body) else {
        return None;
    };
    let [verb, out, _, inside, _, to, bound] = parts.as_slice() else {
        return None;
    };
    if !(verb.is_word("integrate")
        && out.is_word("out")
        && inside.is_word("in")
        && to.is_word("to"))
    {
        return None;
    }
    let Term::Apply {
        head: big_o,
        square: false,
        args,
    } = bound
    else {
        return None;
    };
    let [Term::Scripted { base, scripts }] = args.as_slice() else {
        return None;
    };
    let [Script::Sup(powers)] = scripts.as_slice() else {
        return None;
    };
    let [power] = powers.as_slice() else {
        return None;
    };
    if !big_o.is_name("O") {
        return None;
    }
    let operands = body.children();
    let [around, target, order] = operands.as_slice() else {
        return None;
    };
    Some(Expansion {
        start_order: None,
        name,
        method,
        around: Some(around.clone()),
        target: Some(target.clone()),
        specs: vec![ExpandSpec {
            truncation: Truncation::Remainder {
                variable: base.name()?.into(),
                order: Some(power.integer()?.try_into().ok()?),
            },
            point: None,
            node: order.clone(),
        }],
        sector: None,
    })
}

pub fn expansion(stmt: &SyntaxNode) -> Option<Expansion> {
    let expansion = node(stmt, SyntaxKind::Expansion)?;
    let method = node(&expansion, SyntaxKind::Method)?;
    let operands = nodes(&expansion, SyntaxKind::Operand);
    let [target, around] = operands.as_slice() else {
        return None;
    };
    Some(Expansion {
        start_order: through(&expansion),
        name: name(&expansion)?,
        method: if has(&method, "pCUT") {
            ExpansionMethod::Pcut
        } else {
            ExpansionMethod::SchriefferWolff
        },
        target: operand(target),
        around: operand(around),
        specs: nodes(&expansion, SyntaxKind::ExpandSpec)
            .into_iter()
            .filter_map(|spec| {
                Some(ExpandSpec {
                    truncation: truncation(&spec)?,
                    point: point(&spec),
                    node: spec,
                })
            })
            .collect(),
        sector: node(&expansion, SyntaxKind::SectorClause).and_then(|clause| {
            Some(if has(&clause, "where") {
                SectorChoice::Conserved {
                    charges: names(&clause),
                    value: number(&node(&clause, SyntaxKind::NumberLit)?),
                }
            } else {
                SectorChoice::Named(name(&clause)?)
            })
        }),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EstimateMethod {
    #[serde(rename = "dlog-Padé")]
    DlogPade,
}

impl std::fmt::Display for EstimateMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("dlog-Padé")
    }
}

/// `estimate (x_c, zν) from Δ at J = 1 by dlog-Padé in x`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Estimation {
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    pub point: Option<Vec<Assignment>>,
    pub method: EstimateMethod,
    pub variable: Option<SmolStr>,
}

pub fn estimation(stmt: &SyntaxNode) -> Option<Estimation> {
    let estimation = node(stmt, SyntaxKind::Estimation)?;
    let mut named = names(&estimation).into_iter();
    Some(Estimation {
        targets: names(&node(&estimation, SyntaxKind::TargetList)?),
        source: named.next()?,
        point: point(&estimation),
        method: EstimateMethod::DlogPade,
        variable: named.next(),
    })
}

/// `estimate (J, h) from Δ through order 4 with gap of D at g = 1/2 using K estimated with E of M within 2σ by least
/// squares`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inference {
    pub backend: Option<(SmolStr, SmolStr, SmolStr)>,
    pub offset: bool,
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    pub order: Option<SmolStr>,
    pub column: SmolStr,
    pub dataset: SmolStr,
    pub point: Option<Vec<Assignment>>,
    pub estimated: Vec<Estimated>,
    pub tolerance: Option<SmolStr>,
}

pub fn inference(stmt: &SyntaxNode) -> Option<Inference> {
    let inference = node(stmt, SyntaxKind::Inference)?;
    let mut reference = names(&node(&inference, SyntaxKind::DataRef)?).into_iter();
    let method = node(&inference, SyntaxKind::Method)?;
    let numbers = nodes(&method, SyntaxKind::NumberLit);
    let backend = if let [seed, samples] = numbers.as_slice() {
        Some((name(&method)?, spelled(seed), spelled(samples)))
    } else {
        None
    };
    Some(Inference {
        backend,
        offset: has(&inference, "plus"),
        targets: names(&node(&inference, SyntaxKind::TargetList)?),
        source: name(&inference)?,
        order: node(&inference, SyntaxKind::ThroughClause)
            .and_then(|clause| node(&clause, SyntaxKind::NumberLit))
            .map(|n| spelled(&n)),
        column: reference.next()?,
        dataset: reference.next()?,
        point: point(&inference),
        estimated: match node(&inference, SyntaxKind::EstimatedClause) {
            Some(clause) => nodes(&clause, SyntaxKind::EstimatedValue)
                .iter()
                .map(estimated)
                .collect::<Option<_>>()?,
            None => Vec::new(),
        },
        tolerance: node(&inference, SyntaxKind::Tolerance)
            .and_then(|tolerance| node(&tolerance, SyntaxKind::NumberLit))
            .map(|sigmas| spelled(&sigmas)),
    })
}

/// The value a sector fixes a symmetry at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SectorValue {
    Pi,
    Number(Number),
}

/// `vacuum sector (k = 0, W_e^top = +1)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparedSector {
    /// The one-particle sector, rather than the vacuum sector.
    pub particle: bool,
    /// Each stated momentum; `None` for a bare `k`.
    pub momenta: Vec<Option<SectorValue>>,
    /// The symmetries the sector fixes, with the stated eigenvalues.
    pub symmetries: Vec<(SmolStr, SectorValue)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arithmetic {
    #[serde(rename = "f64")]
    F64,
    #[serde(rename = "double-double")]
    DoubleDouble,
}

/// `J estimated with E of K through order 4`: a parameter and the estimate it is taken
/// from, named by the column, the data set and the order of the estimate as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Estimated {
    pub parameter: SmolStr,
    pub column: SmolStr,
    pub dataset: SmolStr,
    pub order: Option<SmolStr>,
}

fn estimated(value: &SyntaxNode) -> Option<Estimated> {
    let mut reference = names(&node(value, SyntaxKind::DataRef)?).into_iter();
    Some(Estimated {
        parameter: name(value)?,
        column: reference.next()?,
        dataset: reference.next()?,
        order: through(value),
    })
}

/// What a `compare` statement compares with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reference {
    ExactSpectrum,
    ExactDiagonalization {
        point: Option<Vec<Assignment>>,
        sizes: Vec<Assignment>,
        sectors: Vec<ComparedSector>,
        precision: Option<Arithmetic>,
    },
    FreeFermions {
        point: Option<Vec<Assignment>>,
    },
    /// A method named in words: `quantum Monte Carlo at β = 20`.
    Method {
        words: Vec<SmolStr>,
        point: Option<Vec<Assignment>>,
    },
    /// A column of a declared data set: `gap of D at J = 1/2 within 2σ`.
    Data {
        column: SmolStr,
        dataset: SmolStr,
        point: Option<Vec<Assignment>>,
        /// The number of standard deviations after `within`, as written.
        tolerance: Option<SmolStr>,
        /// The prediction after `against` and its order after `through`, as written.
        rival: Option<(SmolStr, Option<SmolStr>)>,
        extra: Vec<(SmolStr, Option<SmolStr>)>,
        /// The parameters taken from estimates.
        estimated: Vec<Estimated>,
    },
}

/// `compare H_eff through total order 10 with …`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comparison {
    pub target: SmolStr,
    /// The order after `through`, as written.
    pub order: Option<SmolStr>,
    pub reference: Reference,
}

fn sector_value(entry: &SyntaxNode) -> Option<SectorValue> {
    match node(entry, SyntaxKind::NumberLit) {
        Some(value) => Some(SectorValue::Number(number(&value))),
        None => tokens(entry)
            .iter()
            .any(|t| t.kind() == TokenKind::Eq)
            .then_some(SectorValue::Pi),
    }
}

fn compared_sector(sector: &SyntaxNode) -> ComparedSector {
    ComparedSector {
        particle: has(sector, "particle"),
        momenta: nodes(sector, SyntaxKind::MomentumEntry)
            .iter()
            .map(sector_value)
            .collect(),
        symmetries: nodes(sector, SyntaxKind::SectorEntry)
            .iter()
            .filter_map(|entry| Some((name(entry)?, sector_value(entry)?)))
            .collect(),
    }
}

/// The order after `through` in a truncated prediction, as written.
fn through(truncated: &SyntaxNode) -> Option<SmolStr> {
    node(truncated, SyntaxKind::ThroughClause)
        .and_then(|clause| node(&clause, SyntaxKind::NumberLit))
        .map(|n| spelled(&n))
}

pub fn comparison(stmt: &SyntaxNode) -> Option<Comparison> {
    let comparison = stmt.children().into_iter().find(|n| {
        matches!(
            n.kind(),
            SyntaxKind::SpectrumComparison
                | SyntaxKind::DiagonalizationComparison
                | SyntaxKind::FreeFermionComparison
                | SyntaxKind::MethodComparison
                | SyntaxKind::DataComparison
                | SyntaxKind::ModelComparison
        )
    })?;
    let reference = match comparison.kind() {
        SyntaxKind::SpectrumComparison => Reference::ExactSpectrum,
        SyntaxKind::DiagonalizationComparison => Reference::ExactDiagonalization {
            point: point(&comparison),
            sizes: node(&comparison, SyntaxKind::SizeClause)
                .map(|clause| assignments(&clause))
                .unwrap_or_default(),
            sectors: nodes(&comparison, SyntaxKind::ComparedSector)
                .iter()
                .map(compared_sector)
                .collect(),
            precision: node(&comparison, SyntaxKind::PrecisionClause).map(|clause| {
                if has(&clause, "f64") {
                    Arithmetic::F64
                } else {
                    Arithmetic::DoubleDouble
                }
            }),
        },
        SyntaxKind::FreeFermionComparison => Reference::FreeFermions {
            point: point(&comparison),
        },
        SyntaxKind::DataComparison | SyntaxKind::ModelComparison => {
            let mut reference = names(&node(&comparison, SyntaxKind::DataRef)?).into_iter();
            let rival = match node(&comparison, SyntaxKind::Rival) {
                Some(rival) => Some((name(&rival)?, through(&rival))),
                None => None,
            };
            Reference::Data {
                rival,
                extra: nodes(&comparison, SyntaxKind::Rival)
                    .iter()
                    .skip(1)
                    .map(|r| Some((name(r)?, through(r))))
                    .collect::<Option<_>>()?,
                estimated: match node(&comparison, SyntaxKind::EstimatedClause) {
                    Some(clause) => nodes(&clause, SyntaxKind::EstimatedValue)
                        .iter()
                        .map(estimated)
                        .collect::<Option<_>>()?,
                    None => Vec::new(),
                },
                column: reference.next()?,
                dataset: reference.next()?,
                point: point(&comparison),
                tolerance: node(&comparison, SyntaxKind::Tolerance)
                    .and_then(|tolerance| node(&tolerance, SyntaxKind::NumberLit))
                    .map(|sigmas| spelled(&sigmas)),
            }
        }
        _ => Reference::Method {
            words: tokens(&node(&comparison, SyntaxKind::Method)?)
                .iter()
                .map(|t| SmolStr::new(t.text()))
                .collect(),
            point: point(&comparison),
        },
    };
    Some(Comparison {
        target: name(&comparison)?,
        order: through(&comparison),
        reference,
    })
}

/// `2.5 × 10⁻⁴ eV/atom`: `mantissa × 10^exponent` in `unit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Threshold {
    /// The decimal before the power of ten; `None` for a bare power (`10⁻³`).
    pub mantissa: Option<SmolStr>,
    /// The power of ten; `None` when it is not a whole number.
    pub exponent: Option<i32>,
    pub unit: Option<SmolStr>,
}

fn threshold(gate: &SyntaxNode) -> Option<Threshold> {
    let written = node(gate, SyntaxKind::Threshold)?;
    let parts = tokens(&written);
    let unit = node(gate, SyntaxKind::Unit).map(|unit| spelled(&unit));
    let first = SmolStr::new(parts.first()?.text());
    if let Some(power) = node(&written, SyntaxKind::Power) {
        return Some(Threshold {
            mantissa: (parts.len() > 1).then_some(first),
            exponent: exponent(&power),
            unit,
        });
    }
    let Some(marker) = parts.get(1) else {
        return Some(Threshold {
            mantissa: Some(first),
            exponent: Some(0),
            unit,
        });
    };
    let digits = &marker.text()[1..];
    let exponent = if digits.is_empty() {
        parts
            .last()
            .and_then(|t| t.text().parse::<i32>().ok())
            .map(|n| {
                if parts.iter().any(|t| t.kind() == TokenKind::Minus) {
                    -n
                } else {
                    n
                }
            })
    } else {
        digits.parse().ok()
    };
    Some(Threshold {
        mantissa: Some(first),
        exponent,
        unit,
    })
}

/// What runs when an uncertainty gate does not hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fallback {
    ExpandHigherOrder,
    ExactSolver,
    Named(SmolStr),
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExpandHigherOrder => f.write_str("expand to higher order"),
            Self::ExactSolver => f.write_str("switch to the exact solver"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// A `require` gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gate {
    /// `Δ known to O(x¹¹)`.
    Known {
        target: SmolStr,
        truncation: Truncation,
    },
    /// `uncertainty of x_c at J = 1 < 10⁻³ otherwise expand to higher order`.
    Uncertainty {
        target: SmolStr,
        /// For a Cartesian component `F_x`: the vector `F` and the axis, counted from 0.
        component: Option<(SmolStr, u8)>,
        point: Option<Vec<Assignment>>,
        threshold: Threshold,
        fallback: Option<Fallback>,
    },
}

pub fn gate(stmt: &SyntaxNode) -> Option<Gate> {
    if let Some(known) = node(stmt, SyntaxKind::KnownGate) {
        return Some(Gate::Known {
            target: name(&known)?,
            truncation: truncation(&known)?,
        });
    }
    let gate = node(stmt, SyntaxKind::UncertaintyGate)?;
    let target = name(&gate)?;
    let component = target.rsplit_once('_').and_then(|(vector, axis)| {
        let axis = ["x", "y", "z"].iter().position(|a| *a == axis)?;
        Some((SmolStr::new(vector), axis as u8))
    });
    Some(Gate::Uncertainty {
        target,
        component,
        point: point(&gate),
        threshold: threshold(&gate)?,
        fallback: node(&gate, SyntaxKind::Fallback).map(|fallback| {
            let words = tokens(&fallback);
            if words.first().is_some_and(|t| is_word(t, "expand")) {
                Fallback::ExpandHigherOrder
            } else if words.first().is_some_and(|t| is_word(t, "switch")) {
                Fallback::ExactSolver
            } else {
                Fallback::Named(spelled(&fallback))
            }
        }),
    })
}

/// `LHS = RHS` between terms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Equation {
    pub lhs: Term,
    pub rhs: Term,
    /// The equation as written, on one line.
    pub text: String,
}

fn equations(parent: &SyntaxNode) -> Vec<Equation> {
    nodes(parent, SyntaxKind::Equation)
        .iter()
        .filter_map(|equation| {
            let sides = nodes(equation, SyntaxKind::Operand);
            let [lhs, rhs] = sides.as_slice() else {
                return None;
            };
            Some(Equation {
                lhs: term(lhs),
                rhs: term(rhs),
                text: on_one_line(equation),
            })
        })
        .collect()
}

/// What a bound group name ranges over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Range {
    /// `G = S₃`.
    One(GroupExpr),
    /// `G ∈ {ℤ₂, S₃}`.
    AnyOf(Vec<GroupExpr>),
    /// `K ∈ subgroups(S₃)`.
    SubgroupsOf(GroupExpr),
}

/// `G = S₃`, `G ∈ {ℤ₂, S₃}`, `K ∈ subgroups(S₃)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub name: SmolStr,
    pub range: Range,
}

fn binding(binding: &SyntaxNode) -> Option<Binding> {
    let range = if let Some(subgroups) = node(binding, SyntaxKind::SubgroupsOf) {
        Range::SubgroupsOf(group_expr(&subgroups)?)
    } else if tokens(binding).iter().any(|t| t.kind() == TokenKind::Eq) {
        Range::One(group_expr(binding)?)
    } else {
        Range::AnyOf(group_exprs(binding))
    };
    Some(Binding {
        name: name(binding)?,
        range,
    })
}

fn bindings(parent: &SyntaxNode) -> Vec<Binding> {
    node(parent, SyntaxKind::InstanceClause)
        .map(|clause| {
            nodes(&clause, SyntaxKind::Binding)
                .iter()
                .filter_map(binding)
                .collect()
        })
        .unwrap_or_default()
}

/// One generator of a `modulo` action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModuloGenerator {
    /// A group or subgroup, acting by conjugation.
    Named(SmolStr),
    /// `a ↦ −S[a]`.
    Map {
        variable: SmolStr,
        image: Term,
        /// The generator as written.
        text: String,
    },
}

/// `modulo K` or `modulo ⟨K, a ↦ −S[a]⟩`: the group acting on the solutions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuloDecl {
    /// The clause as written, after `modulo`.
    pub text: String,
    /// Whether the clause is the bare `modulo K`.
    pub bare: bool,
    pub generators: Vec<ModuloGenerator>,
}

fn on_one_line(node: &SyntaxNode) -> String {
    node.trimmed_text()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `for a such that a a = a, S[a] = a modulo G for G ∈ {ℤ₂, S₃}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EquationSystem {
    pub unknown: SmolStr,
    pub equations: Vec<Equation>,
    pub modulo: Option<ModuloDecl>,
    pub instances: Vec<Binding>,
}

pub fn equation_system(stmt: &SyntaxNode) -> Option<EquationSystem> {
    let system = node(stmt, SyntaxKind::EquationSystem)?;
    let modulo = node(&system, SyntaxKind::ModuloClause).map(|clause| {
        let written = on_one_line(&clause);
        ModuloDecl {
            text: written
                .strip_prefix("modulo")
                .unwrap_or(&written)
                .trim()
                .to_string(),
            bare: !tokens(&clause)
                .iter()
                .any(|t| t.kind() == TokenKind::LAngle),
            generators: nodes(&clause, SyntaxKind::Generator)
                .iter()
                .filter_map(|generator| {
                    let variable = name(generator)?;
                    Some(match node(generator, SyntaxKind::Operand) {
                        Some(image) => ModuloGenerator::Map {
                            variable,
                            image: term(&image),
                            text: on_one_line(generator),
                        },
                        None => ModuloGenerator::Named(variable),
                    })
                })
                .collect(),
        }
    });
    Some(EquationSystem {
        unknown: name(&system)?,
        equations: equations(&system),
        modulo,
        instances: bindings(&system),
    })
}

/// `check all claims [for G = S₃, K ∈ subgroups(S₃)]`: the instances named.
pub fn claim_check(stmt: &SyntaxNode) -> Option<Vec<Binding>> {
    node(stmt, SyntaxKind::ClaimCheck).map(|check| bindings(&check))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParamKind {
    FiniteGroup,
    SubgroupOf(SmolStr),
    AbelianSubgroupOf(SmolStr),
    /// `2-cocycle on H valued in U(1)`.
    Cocycle(SmolStr),
    FusionCategory,
    Topo,
    LagAlg(SmolStr),
}

/// A parameter a theorem quantifies over. Without a kind it is a declared name and has
/// the kind of its declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremParam {
    pub name: SmolStr,
    pub kind: Option<ParamKind>,
}

fn parameter_kind(kind: &SyntaxNode) -> Option<ParamKind> {
    let words = tokens(kind);
    let of = || name(kind);
    let first = words.first()?;
    Some(if is_word(first, "finite") {
        ParamKind::FiniteGroup
    } else if is_word(first, "subgroup") {
        ParamKind::SubgroupOf(of()?)
    } else if is_word(first, "abelian") {
        ParamKind::AbelianSubgroupOf(of()?)
    } else if is_word(first, "fusion") {
        ParamKind::FusionCategory
    } else if is_word(first, "Topo") || is_word(first, "modular") {
        ParamKind::Topo
    } else if is_word(first, "LagAlg") || is_word(first, "Lagrangian") {
        ParamKind::LagAlg(of()?)
    } else {
        ParamKind::Cocycle(of()?)
    })
}

fn parameters(parent: &SyntaxNode) -> Vec<TheoremParam> {
    nodes(parent, SyntaxKind::Parameter)
        .iter()
        .filter_map(|parameter| {
            Some(TheoremParam {
                name: name(parameter)?,
                kind: match node(parameter, SyntaxKind::ParameterKind) {
                    Some(kind) => Some(parameter_kind(&kind)?),
                    None => None,
                },
            })
        })
        .collect()
}

/// An expression of a definition or claim: its node, and what it says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    /// `None` where the expression did not parse.
    pub node: Option<SyntaxNode>,
    pub term: Term,
}

pub(super) fn written(slot: &SyntaxNode) -> Written {
    Written {
        node: operand(slot),
        term: term(slot),
    }
}

pub(super) fn all_written(parent: &SyntaxNode) -> Vec<Written> {
    nodes(parent, SyntaxKind::Operand)
        .iter()
        .map(written)
        .collect()
}

/// `H³(G, U(1))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cohomology {
    pub degree: i32,
    pub group: GroupExpr,
}

pub(super) fn cohomology(parent: &SyntaxNode) -> Option<Cohomology> {
    Some(Cohomology {
        degree: exponent(&node(parent, SyntaxKind::Power)?)?,
        group: group_expr(parent)?,
    })
}

/// What a definition gives its names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefinitionBody {
    Expression(Written),
    /// `projector onto holonomy(∂p) = 1`.
    Projector {
        onto: Written,
        value: Written,
    },
    /// `one-particle dispersion of H_eff`.
    Dispersion {
        of: SmolStr,
    },
    /// `one-particle weight of M in H_eff`, or the cross weight `… of M with N in H_eff`.
    Weight {
        observable: SmolStr,
        partner: Option<SmolStr>,
        of: SmolStr,
    },
    /// `structure factor of M in H_eff`, or `structure factor of (M₁, M₂, …) in H_eff`.
    StructureFactor {
        observables: Vec<SmolStr>,
        of: SmolStr,
    },
    /// `project H to S_z = M` or `project H to no double occupancy`.
    Project {
        operator: SmolStr,
        constraint: ProjectionConstraint,
    },
    /// `dress D in H_eff`: carry `D` into the canonical frame `e^S D e^{-S}` of `H_eff`.
    Dress {
        observable: SmolStr,
        of: SmolStr,
    },
    /// `generator 1 of H³(G, U(1))`, or the trivial class `0 of H³(G, U(1))`.
    Cocycle {
        generator: Option<SmolStr>,
        cohomology: Cohomology,
    },
    /// `trivialization of ω on K`.
    Trivialization {
        cocycle: SmolStr,
        on: SmolStr,
    },
    /// `LUCircuit([H(0)]; [CNOT(0, 1)])`: the gates of each layer.
    Circuit {
        layers: Vec<Vec<Term>>,
    },
}

/// Constraint of `project H to …`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectionConstraint {
    NoDoubleOccupancy,
    /// `S_z = M` or `Sᶻ = M`, storing `2M` so half-integer values are exact.
    SpinZ {
        two_m: i64,
    },
    /// `N = k` (total particle number).
    ParticleNumber {
        n: i64,
    },
    /// Any other constraint `O = v`.
    Other {
        operator: Term,
        value: Term,
    },
}

fn parse_half_int(term: &Term) -> Option<i64> {
    let text: String = term.spelled().split_whitespace().collect();
    let (neg, rest) = match text.strip_prefix('−').or_else(|| text.strip_prefix('-')) {
        Some(r) => (true, r),
        None => (false, text.as_str()),
    };
    let val = if let Some((num, den)) = rest.split_once('/') {
        let n = num.parse::<i64>().ok()?;
        let d = den.parse::<i64>().ok()?;
        if d == 1 {
            n.checked_mul(2)?
        } else if d == 2 {
            n
        } else {
            return None;
        }
    } else {
        rest.parse::<i64>().ok()?.checked_mul(2)?
    };
    Some(if neg { -val } else { val })
}

fn projection_constraint(op: &Term, value: &Term) -> ProjectionConstraint {
    let op_text: String = op.spelled().split_whitespace().collect();
    if matches!(op_text.as_str(), "S_z" | "Sᶻ" | "Sz")
        && let Some(two_m) = parse_half_int(value)
    {
        return ProjectionConstraint::SpinZ { two_m };
    }
    if op_text == "N"
        && let Some(two_n) = parse_half_int(value)
        && two_n % 2 == 0
    {
        return ProjectionConstraint::ParticleNumber { n: two_n / 2 };
    }
    ProjectionConstraint::Other {
        operator: op.clone(),
        value: value.clone(),
    }
}

/// `[define] A_v [, O] ≔ BODY [for v ∈ vertices(Λ)]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Definition {
    pub heads: Vec<Written>,
    pub body: DefinitionBody,
    pub family: Option<IndexBinding>,
}

pub fn definition(stmt: &SyntaxNode) -> Option<Definition> {
    let production = stmt.children().into_iter().next()?;
    let operands = all_written(&production);
    let sign = production
        .significant_children()
        .iter()
        .position(|e| e.as_token().is_some_and(|t| t.kind() == TokenKind::ColonEq))?;
    let heads = production.significant_children()[..sign]
        .iter()
        .filter(|e| e.as_node().is_some_and(|n| n.kind() == SyntaxKind::Operand))
        .count();
    let (heads, rest) = operands.split_at(heads);
    let named = names(&production);
    let body = match (production.kind(), rest, named.as_slice()) {
        (SyntaxKind::Definition, [body], _) => DefinitionBody::Expression(body.clone()),
        (SyntaxKind::ProjectorDefinition, [onto, value], _) => DefinitionBody::Projector {
            onto: onto.clone(),
            value: value.clone(),
        },
        (SyntaxKind::DispersionDefinition, _, [of]) => {
            DefinitionBody::Dispersion { of: of.clone() }
        }
        (SyntaxKind::WeightDefinition, _, [observable, of]) => DefinitionBody::Weight {
            observable: observable.clone(),
            partner: None,
            of: of.clone(),
        },
        (SyntaxKind::WeightDefinition, _, [observable, partner, of]) => DefinitionBody::Weight {
            observable: observable.clone(),
            partner: Some(partner.clone()),
            of: of.clone(),
        },
        (SyntaxKind::StructureFactorDefinition, _, [observables @ .., of])
            if !observables.is_empty() =>
        {
            DefinitionBody::StructureFactor {
                observables: observables.to_vec(),
                of: of.clone(),
            }
        }
        (SyntaxKind::ProjectDefinition, [], [operator]) => DefinitionBody::Project {
            operator: operator.clone(),
            constraint: ProjectionConstraint::NoDoubleOccupancy,
        },
        (SyntaxKind::ProjectDefinition, [charge_op, value], [operator]) => {
            DefinitionBody::Project {
                operator: operator.clone(),
                constraint: projection_constraint(&charge_op.term, &value.term),
            }
        }
        (SyntaxKind::DressDefinition, _, [observable, of]) => DefinitionBody::Dress {
            observable: observable.clone(),
            of: of.clone(),
        },
        (SyntaxKind::CocycleDefinition, _, _) => DefinitionBody::Cocycle {
            generator: has(&production, "generator")
                .then(|| node(&production, SyntaxKind::NumberLit).map(|n| spelled(&n)))
                .flatten(),
            cohomology: cohomology(&production)?,
        },
        (SyntaxKind::TrivializationDefinition, _, [cocycle, on]) => {
            DefinitionBody::Trivialization {
                cocycle: cocycle.clone(),
                on: on.clone(),
            }
        }
        (SyntaxKind::CircuitDefinition, _, _) => DefinitionBody::Circuit {
            layers: nodes(&production, SyntaxKind::CircuitLayer)
                .iter()
                .map(|layer| nodes(layer, SyntaxKind::Operand).iter().map(term).collect())
                .collect(),
        },
        _ => return None,
    };
    Some(Definition {
        heads: heads.to_vec(),
        body,
        family: node(&production, SyntaxKind::ForClause)
            .and_then(|family| index_bindings(&family).into_iter().next()),
    })
}

/// `claim for all g, h ∈ G with g h = h g : …`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremClaim {
    /// The quantified element names and the group they are taken from.
    pub elements: Option<(Vec<SmolStr>, SmolStr)>,
    pub hypotheses: Vec<Equation>,
    pub conclusions: Vec<Equation>,
}

/// How a theorem is to be established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Proof {
    /// `prove automatically [within 2 h]`; the budget in minutes, saturating.
    Automatic { minutes: Option<u64> },
    /// `by axiom cite("…")`.
    Axiom { cite: SmolStr },
    /// `by lean "path/Proof.lean"`.
    Lean { path: SmolStr },
}

/// One clause of a theorem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Clause {
    Quantifier(Vec<TheoremParam>),
    Definition {
        name: SmolStr,
        value: Term,
    },
    Claim(TheoremClaim),
    Proof(Proof),
    /// `falsify on G ∈ {S₃, D₄}`.
    Falsify(Binding),
}

/// A theorem: its name and its clauses in the order written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Theorem {
    pub name: Option<SmolStr>,
    pub clauses: Vec<Clause>,
}

fn quoted(parent: &SyntaxNode) -> Option<SmolStr> {
    let literal = node(parent, SyntaxKind::StringLit)?;
    Some(literal.trimmed_text().trim_matches('"').into())
}

fn falsify(clause: &SyntaxNode) -> Option<Clause> {
    node(clause, SyntaxKind::Binding)
        .as_ref()
        .and_then(binding)
        .map(Clause::Falsify)
}

fn clauses(clause: &SyntaxNode, out: &mut Vec<Clause>) -> Option<()> {
    match clause.kind() {
        SyntaxKind::Quantifier => out.push(Clause::Quantifier(parameters(clause))),
        SyntaxKind::QuantifiedStatement => {
            out.push(Clause::Quantifier(parameters(clause)));
            out.push(Clause::Claim(TheoremClaim {
                elements: None,
                hypotheses: Vec::new(),
                conclusions: equations(clause),
            }));
            if let Some(inner) = node(clause, SyntaxKind::FalsifyClause) {
                out.push(falsify(&inner)?);
            }
        }
        SyntaxKind::TheoremDefinition => out.push(Clause::Definition {
            name: name(clause)?,
            value: term(&node(clause, SyntaxKind::Operand)?),
        }),
        SyntaxKind::TheoremClaim => {
            let elements = match node(clause, SyntaxKind::ElementQuantifier) {
                Some(quantifier) => {
                    let mut all = names(&quantifier);
                    let group = all.pop()?;
                    Some((all, group))
                }
                None => None,
            };
            out.push(Clause::Claim(TheoremClaim {
                elements,
                hypotheses: node(clause, SyntaxKind::Hypotheses)
                    .map(|hypotheses| equations(&hypotheses))
                    .unwrap_or_default(),
                conclusions: equations(clause),
            }));
        }
        SyntaxKind::AutomaticProof => {
            let minutes = match node(clause, SyntaxKind::Budget) {
                Some(budget) => {
                    let amount: u64 = spelled(&node(&budget, SyntaxKind::NumberLit)?)
                        .parse()
                        .unwrap_or(u64::MAX);
                    let unit = spelled(&node(&budget, SyntaxKind::Unit)?);
                    let per = if unit.starts_with('h') { 60 } else { 1 };
                    Some(amount.saturating_mul(per))
                }
                None => None,
            };
            out.push(Clause::Proof(Proof::Automatic { minutes }));
        }
        SyntaxKind::AxiomProof => out.push(Clause::Proof(Proof::Axiom {
            cite: quoted(clause)?,
        })),
        SyntaxKind::LeanProof => out.push(Clause::Proof(Proof::Lean {
            path: quoted(clause)?,
        })),
        SyntaxKind::FalsifyClause => out.push(falsify(clause)?),
        _ => {}
    }
    Some(())
}

/// The theorem a `theorem` statement says; `None` when a clause matched no production.
pub fn theorem(stmt: &SyntaxNode) -> Option<Theorem> {
    if stmt.kind() != SyntaxKind::TheoremStmt {
        return None;
    }
    let mut out = Vec::new();
    let mut name = None;
    for element in stmt.significant_children() {
        match element {
            crate::cst::SyntaxElement::Node(child) if child.kind() == SyntaxKind::NameRef => {
                name = Some(spelled(&child));
            }
            crate::cst::SyntaxElement::Node(child) => clauses(&child, &mut out)?,
            crate::cst::SyntaxElement::Token(token) => {
                if !matches!(token.kind(), TokenKind::KwTheorem | TokenKind::Colon) {
                    return None;
                }
            }
        }
    }
    Some(Theorem { name, clauses: out })
}
