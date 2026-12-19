//! The derivation statements `units`, `expand`, `estimate`, `compare` and `require`, read
//! from their syntax trees.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::ast::Number;
use weyl_syntax::ast::claim;
use weyl_syntax::ast::statement as ast;
use weyl_syntax::{
    DiagCode, Diagnostic, FileId, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind,
};
use weyl_types::{
    EpiKind, EpiMethod, EpiSource, Err, ScalarTy, Trunc, Ty, Typed, check_pcut,
    check_require_epistemic, check_require_trunc,
};

use super::Elaborator;
use crate::hir::{
    Arithmetic, CheckDecl, ClaimKind, CompareDecl, ComparedSector, CondensationPlace,
    Diagonalization, Equation, EstimateDecl, EstimateMethod, ExpandDecl, ExpansionMethod,
    ExpansionSector, Fallback, GivenIdentity, GroupBinding, GroupRange, Item, ItemId, Link, Locus,
    LocusSign, LocusValue, ModuloDecl, ModuloGenerator, Operand, OperandShape, ParamKind,
    PointValue, ProofSource, Property, Reference, RequireDecl, RequireKind, SectorValue, SolveDecl,
    TheoremClaim, TheoremDecl, TheoremParam, TheoremStep, Threshold, UnitsDecl,
    estimate_point_label,
};

fn written(number: &Number) -> String {
    let sign = if number.negative { "-" } else { "" };
    match &number.denominator {
        Some(denominator) => format!("{sign}{}/{denominator}", number.numerator),
        None => format!("{sign}{}", number.numerator),
    }
}

fn exact(number: &Number) -> Option<Rational> {
    written(number).parse().ok()
}

fn point_value(number: &Number) -> Option<PointValue> {
    if number.denominator.is_none() && !number.negative && number.numerator == "∞" {
        return Some(PointValue::Infinity);
    }
    exact(number).map(PointValue::Exact)
}

/// The parameters an `at` clause pins; a value that is neither exact nor `∞` pins none.
pub(super) fn pinned(assignments: &[ast::Assignment]) -> Vec<(SmolStr, PointValue)> {
    let mut at = Vec::new();
    for assignment in assignments {
        if let Some(value) = point_value(&assignment.value) {
            at.extend(
                assignment
                    .names
                    .iter()
                    .map(|name| (name.clone(), value.clone())),
            );
        }
    }
    at
}

/// `J = 1, κ₁ = 1/100`: names with exact values, or `J = ∞` for a limit, in one order
/// whatever order the assignments are written in, so that an estimate and a gate naming
/// the same point agree.
pub(crate) fn point(assignments: &[ast::Assignment]) -> Result<Vec<(SmolStr, PointValue)>, String> {
    let mut at = Vec::new();
    for assignment in assignments {
        let value = point_value(&assignment.value).ok_or_else(|| {
            format!(
                "`{}` is not an exact number or `∞`",
                written(&assignment.value)
            )
        })?;
        for name in &assignment.names {
            at.push((name.clone(), value.clone()));
        }
    }
    at.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(at)
}

fn optional_point(
    assignments: Option<&Vec<ast::Assignment>>,
) -> Result<Vec<(SmolStr, PointValue)>, String> {
    assignments.map_or_else(|| Ok(Vec::new()), |at| point(at))
}

/// The remainder ideal of a truncation: `O(x¹⁵)` drops `x¹⁵`, and keeping through total
/// order 10 drops total order 11.
fn trunc(truncation: &ast::Truncation) -> Option<Trunc> {
    match truncation {
        ast::Truncation::Remainder { variable, order } => {
            Some(Trunc::box_trunc(&[(variable.as_str(), (*order)?)]))
        }
        ast::Truncation::Total { variables, order } => {
            let names: Vec<&str> = variables.iter().map(SmolStr::as_str).collect();
            Some(Trunc::total_trunc(&names, (*order)?.checked_add(1)?))
        }
    }
}

/// The estimate a statement declares, before its source is checked. A malformed point is
/// reported by [`Elaborator::elaborate_estimate`]; the names stay bare until then.
pub(super) fn estimate_decl(estimation: &ast::Estimation) -> EstimateDecl {
    EstimateDecl {
        targets: estimation.targets.clone(),
        source: estimation.source.clone(),
        method: match estimation.method {
            ast::EstimateMethod::DlogPade => EstimateMethod::DlogPade,
        },
        var: estimation
            .variable
            .clone()
            .unwrap_or_else(|| SmolStr::new("x")),
        at: optional_point(estimation.point.as_ref()).unwrap_or_default(),
    }
}

/// The gate a statement declares, before its target is checked.
pub(super) fn require_decl(gate: &ast::Gate) -> Result<RequireDecl, String> {
    let kind = match gate {
        ast::Gate::Known { target, truncation } => RequireKind::Known {
            target: target.clone(),
            trunc: trunc(truncation)
                .ok_or("the truncation order of `require` is not a positive whole number")?,
        },
        ast::Gate::Uncertainty {
            target,
            component,
            point: at,
            threshold,
            fallback,
        } => {
            let target = match at {
                Some(at) => SmolStr::new(format!(
                    "{target} @ {}",
                    estimate_point_label(
                        &point(at).map_err(|why| format!("malformed `at` clause: {why}"))?
                    )
                )),
                None => target.clone(),
            };
            let mantissa = match &threshold.mantissa {
                Some(mantissa) => mantissa
                    .parse::<Rational>()
                    .map_err(|_| format!("the threshold mantissa `{mantissa}` is not a number"))?,
                None => Rational::one(),
            };
            RequireKind::Uncertainty {
                target,
                component: component.clone(),
                threshold: Threshold {
                    mantissa,
                    exponent: threshold
                        .exponent
                        .ok_or("the threshold's power of ten is not a whole number")?,
                    unit: threshold.unit.clone(),
                },
                otherwise: fallback.as_ref().map(|fallback| match fallback {
                    ast::Fallback::ExpandHigherOrder => Fallback::ExpandHigherOrder,
                    ast::Fallback::ExactSolver => Fallback::ExactSolver,
                    ast::Fallback::Named(name) => Fallback::Named(name.clone()),
                }),
            }
        }
    };
    Ok(RequireDecl { kind })
}

fn sector_value(value: &ast::SectorValue) -> Result<SectorValue, String> {
    match value {
        ast::SectorValue::Pi => Ok(SectorValue::Pi),
        ast::SectorValue::Number(number) => exact(number)
            .map(SectorValue::Exact)
            .ok_or_else(|| format!("`{}` is not an exact number", written(number))),
    }
}

fn compared_sector(sector: &ast::ComparedSector) -> Result<ComparedSector, String> {
    Ok(ComparedSector {
        particle: sector.particle,
        momenta: sector
            .momenta
            .iter()
            .map(|k| k.as_ref().map(sector_value).transpose())
            .collect::<Result<_, _>>()?,
        symmetries: sector
            .symmetries
            .iter()
            .map(|(name, value)| Ok((name.clone(), sector_value(value)?)))
            .collect::<Result<_, String>>()?,
    })
}

fn group_binding(binding: &ast::Binding) -> GroupBinding {
    GroupBinding {
        name: binding.name.clone(),
        range: match &binding.range {
            ast::Range::One(group) => GroupRange::One(group.spelled()),
            ast::Range::AnyOf(groups) => {
                GroupRange::AnyOf(groups.iter().map(|g| g.spelled()).collect())
            }
            ast::Range::SubgroupsOf(group) => GroupRange::SubgroupsOf(group.spelled()),
        },
    }
}

fn equation(equation: &ast::Equation) -> Equation {
    Equation {
        lhs: equation.lhs.clone(),
        rhs: equation.rhs.clone(),
        text: equation.text.clone(),
    }
}

pub(super) fn check_decl(bindings: &[ast::Binding]) -> CheckDecl {
    CheckDecl {
        instances: bindings.iter().map(group_binding).collect(),
    }
}

pub(super) fn solve_decl(system: &ast::EquationSystem) -> SolveDecl {
    SolveDecl {
        unknown: system.unknown.clone(),
        equations: system.equations.iter().map(equation).collect(),
        modulo: system.modulo.as_ref().map(|modulo| ModuloDecl {
            text: modulo.text.clone(),
            bare: modulo.bare,
            generators: modulo
                .generators
                .iter()
                .map(|generator| match generator {
                    ast::Generator::Named(name) => ModuloGenerator::Named(name.clone()),
                    ast::Generator::Map {
                        variable,
                        image,
                        text,
                    } => ModuloGenerator::Map {
                        variable: variable.clone(),
                        image: image.clone(),
                        text: text.clone(),
                    },
                })
                .collect(),
        }),
        instances: system.instances.iter().map(group_binding).collect(),
    }
}

fn param_kind(kind: &ast::ParameterKind) -> ParamKind {
    match kind {
        ast::ParameterKind::FiniteGroup => ParamKind::FiniteGroup,
        ast::ParameterKind::SubgroupOf(of) => ParamKind::SubgroupOf(of.clone()),
        ast::ParameterKind::AbelianSubgroupOf(of) => ParamKind::AbelianSubgroupOf(of.clone()),
        ast::ParameterKind::Cocycle(on) => ParamKind::Cocycle(on.clone()),
        ast::ParameterKind::FusionCategory => ParamKind::FusionCategory,
        ast::ParameterKind::Topo => ParamKind::Topo,
        ast::ParameterKind::LagAlg(of) => ParamKind::LagAlg(of.clone()),
    }
}

/// A theorem from its clauses: one quantifier, first; at most one proof and one
/// `falsify` clause.
pub(super) fn theorem_decl(theorem: &ast::Theorem) -> Result<TheoremDecl, String> {
    let mut decl = TheoremDecl {
        name: theorem.name.clone(),
        params: Vec::new(),
        steps: Vec::new(),
        proof: None,
        falsify: None,
    };
    for (at, clause) in theorem.clauses.iter().enumerate() {
        match clause {
            ast::Clause::Quantifier(_) if at > 0 => {
                return Err("a theorem has one `for all` clause".to_string());
            }
            ast::Clause::Quantifier(parameters) => {
                decl.params = parameters
                    .iter()
                    .map(|parameter| TheoremParam {
                        name: parameter.name.clone(),
                        kind: parameter.kind.as_ref().map(param_kind),
                    })
                    .collect();
            }
            _ if at == 0 => {
                return Err(
                    "a theorem needs `for all G : finite group` before anything else".to_string(),
                );
            }
            ast::Clause::Definition { name, value } => {
                decl.steps
                    .push(TheoremStep::Define(name.clone(), value.clone()));
            }
            ast::Clause::Claim(claim) => decl.steps.push(TheoremStep::Claim(TheoremClaim {
                elements: claim.elements.clone(),
                hypotheses: claim.hypotheses.iter().map(equation).collect(),
                conclusions: claim.conclusions.iter().map(equation).collect(),
            })),
            ast::Clause::Proof(_) if decl.proof.is_some() => {
                return Err("a theorem has one proof clause".to_string());
            }
            ast::Clause::Proof(proof) => {
                decl.proof = Some(match proof {
                    ast::Proof::Automatic { minutes } => ProofSource::Automatic {
                        minutes: match minutes {
                            Some(minutes) => Some(u32::try_from(*minutes).map_err(|_| {
                                "a proof budget that long is not representable".to_string()
                            })?),
                            None => None,
                        },
                    },
                    ast::Proof::Axiom { cite } => ProofSource::Axiom {
                        cite: cite.to_string(),
                    },
                    ast::Proof::Lean { path } => ProofSource::Lean {
                        path: path.to_string(),
                    },
                });
            }
            ast::Clause::Falsify(_) if decl.falsify.is_some() => {
                return Err("a theorem has one `falsify` clause".to_string());
            }
            ast::Clause::Falsify(binding) => decl.falsify = Some(group_binding(binding)),
        }
    }
    if decl.params.is_empty() {
        return Err("a theorem needs `for all G : finite group`".to_string());
    }
    Ok(decl)
}

impl Elaborator {
    /// `units ℏ = k_B = 1`: every name set to one joins the natural-unit quotient.
    pub(super) fn collect_units(&mut self, stmt: &SyntaxNode) -> Option<UnitsDecl> {
        let span = stmt.span(self.file);
        let mut names = Vec::new();
        for assignment in ast::units(stmt)? {
            if exact(&assignment.value) != Some(Rational::one()) {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "invalid natural-unit assignment `{} = {}`",
                            assignment.names.join(" = "),
                            written(&assignment.value)
                        ),
                    )
                    .with_primary_label(span, "expected a quantity set to 1")
                    .with_help("write `units U = 1` or `units ℏ = k_B = 1`"),
                );
                continue;
            }
            for name in assignment.names {
                self.units.add_unit_one(&name);
                names.push(name);
            }
        }
        Some(UnitsDecl { names })
    }

    pub(super) fn elaborate_expand(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let Some(expansion) = ast::expansion(stmt) else {
            return;
        };
        let (Some(target), Some(around)) = (&expansion.target, &expansion.around) else {
            return;
        };
        let method = match expansion.method {
            ast::ExpansionMethod::Pcut => ExpansionMethod::Pcut,
            ast::ExpansionMethod::SchriefferWolff => ExpansionMethod::Sw,
        };
        let target_id = self.elaborate_expr(target);
        let around_id = self.elaborate_expr(around);

        let mut truncs: Vec<Trunc> = Vec::new();
        let mut at = None;
        for spec in &expansion.specs {
            if let Some(assignments) = &spec.point {
                if !truncs.is_empty() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0412,
                            "only the primary pCUT expansion accepts an expansion point",
                        )
                        .with_primary_label(span, "unsupported expansion point"),
                    );
                    return;
                }
                at = Some(assignments);
            }
            match trunc(&spec.truncation) {
                Some(t) => truncs.push(t),
                None => self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        "the truncation order of an expansion is a positive whole number",
                    )
                    .with_primary_label(spec.node.span(self.file), "malformed truncation order"),
                ),
            }
        }

        if [target_id, around_id]
            .iter()
            .filter_map(|id| self.module.types.get_expr(*id))
            .any(|t| t.ty.outside_operators())
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    "Hamiltonian expansion requires Hamiltonian operands",
                )
                .with_primary_label(span, "operand belongs to a different formalism"),
            );
            return;
        }
        let primary_trunc = truncs
            .first()
            .cloned()
            .unwrap_or_else(|| Trunc::box_trunc(&[("x", 15)]));
        let alt_trunc = truncs.get(1).cloned();

        let mut zeroed: Vec<SmolStr> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Given(g)
                    if method == ExpansionMethod::Pcut
                        && matches!(g.identity, GivenIdentity::SmallParameter) =>
                {
                    Some(&g.names)
                }
                _ => None,
            })
            .flatten()
            .filter(|v| primary_trunc.vars.index_of(v).is_none())
            .cloned()
            .collect();
        let mut fixed = Vec::new();
        let mut integers = BTreeMap::new();
        if let Some(assignments) = at {
            match self.expansion_point(assignments, method, &primary_trunc, &zeroed) {
                Ok(parsed) => (fixed, integers) = parsed,
                Err(why) => {
                    self.diagnostics.push(
                        Diagnostic::error(DiagCode::E0412, why)
                            .with_primary_label(span, "invalid pCUT expansion point"),
                    );
                    return;
                }
            }
            zeroed.retain(|v| !fixed.iter().any(|(n, _)| n == v));
        }
        let sector = match (&expansion.sector, method) {
            (None, _) => None,
            (Some(ast::SectorChoice::Named(name)), ExpansionMethod::Sw) => {
                Some(ExpansionSector::Named(name.clone()))
            }
            (Some(ast::SectorChoice::Conserved { charges, value }), ExpansionMethod::Pcut)
                if exact(value) == Some(Rational::one()) =>
            {
                Some(ExpansionSector::ConservedPlus(charges.clone()))
            }
            (Some(choice), _) => {
                let clause = match choice {
                    ast::SectorChoice::Named(name) => format!("in the sector {name}"),
                    ast::SectorChoice::Conserved { charges, value } => format!(
                        "in the sector where every conserved {} equals {}",
                        charges.join(", "),
                        written(value)
                    ),
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0320,
                        format!(
                            "unsupported sector `{clause}`: pCUT requires conserved stabilizers with eigenvalue +1"
                        ),
                    )
                    .with_primary_label(span, "unsupported sector selection"),
                );
                return;
            }
        };
        if method == ExpansionMethod::Pcut {
            let mut h0_terms = Vec::new();
            self.collect_pcut_terms(around_id, &mut h0_terms);
            if let std::result::Result::Err(diags) =
                check_pcut(&self.module.interner, &h0_terms, span)
            {
                self.diagnostics.extend(diags);
            }
        }

        let decl = ExpandDecl {
            name: expansion.name.clone(),
            method,
            target: target_id,
            around: around_id,
            primary_trunc,
            zeroed,
            point: fixed,
            integers,
            alt_trunc,
            sector,
        };
        let target = self
            .module
            .types
            .get_expr(target_id)
            .cloned()
            .unwrap_or_else(|| Typed::exact(Ty::Scalar(ScalarTy::Real)));
        self.module.morphisms.remove(&decl.name);
        let err = if decl.method == ExpansionMethod::Sw {
            self.elaborate_sw_morphism(&decl, &target.err, span)
        } else {
            let mut err = target.err.clone();
            let names: Vec<_> = decl.point.iter().map(|(n, _)| n.as_str()).collect();
            let remainder = if names.is_empty() {
                Err::perturbative(decl.primary_trunc.clone())
            } else {
                Err::sliced_total(
                    Some(&decl.primary_trunc.vars.vars[0]),
                    &names,
                    decl.primary_trunc.total_order().unwrap_or(0),
                )
            };
            err.trunc = err.trunc.join(&remainder.trunc);
            err.epi = err.epi.join(&remainder.epi);
            err
        };
        self.module
            .types
            .set_item(item_id, decl.name.clone(), Typed::new(target.ty, err));
        self.module.items[item_id] = Item::Expand(decl);
    }

    /// The point of a pCUT expansion: the nonzero values of the auxiliary small parameters
    /// and the values of the positive-integer parameters.
    #[allow(clippy::type_complexity)]
    fn expansion_point(
        &self,
        assignments: &[ast::Assignment],
        method: ExpansionMethod,
        primary_trunc: &Trunc,
        zeroed: &[SmolStr],
    ) -> Result<(Vec<(SmolStr, Rational)>, BTreeMap<SmolStr, i64>), String> {
        if method != ExpansionMethod::Pcut || primary_trunc.vars.len() != 1 {
            return Err("an expansion point needs a single-variable pCUT series".into());
        }
        let mut seen = BTreeSet::new();
        let mut fixed = Vec::new();
        let mut integers = BTreeMap::new();
        for assignment in assignments {
            let value = exact(&assignment.value).ok_or_else(|| {
                format!(
                    "expected an exact rational value, got {}",
                    written(&assignment.value)
                )
            })?;
            for name in &assignment.names {
                if !seen.insert(name) {
                    return Err(format!("{name} is fixed twice"));
                }
                if zeroed.contains(name) {
                    if !value.is_zero() {
                        fixed.push((name.clone(), value.clone()));
                    }
                } else if self
                    .module
                    .symbols
                    .get(name)
                    .is_some_and(|s| s.is_integer_param)
                {
                    let v = value
                        .to_string()
                        .parse::<i64>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| format!("{name} requires a positive integer"))?;
                    integers.insert(name.clone(), v);
                } else {
                    return Err(format!("expected an auxiliary parameter, got {name}"));
                }
            }
        }
        if !integers.is_empty()
            && self.module.items.iter().any(|(_, item)| {
                matches!(item,
                    Item::Given(g) if matches!(g.identity, GivenIdentity::PositiveInteger)
                        && g.names.iter().any(|n| !integers.contains_key(n)))
            })
        {
            return Err("specify all positive integer parameters together".into());
        }
        fixed.sort_by(|a, b| a.0.cmp(&b.0));
        Ok((fixed, integers))
    }

    pub(super) fn elaborate_estimate(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let Some(estimation) = ast::estimation(stmt) else {
            return;
        };
        let decl = estimate_decl(&estimation);
        let fail = |why: String, label: &str| {
            Diagnostic::error(DiagCode::E0101, why).with_primary_label(span, label)
        };
        if decl.targets.is_empty()
            || decl
                .targets
                .iter()
                .enumerate()
                .any(|(i, n)| !matches!(n.as_str(), "x_c" | "zν") || decl.targets[..i].contains(n))
        {
            self.diagnostics.push(fail(
                "dlog-Padé estimates x_c and zν; specify each requested quantity once".into(),
                "invalid estimate targets",
            ));
            return;
        }
        if self
            .module
            .types
            .named_types
            .get(&decl.source)
            .is_some_and(|t| t.ty.outside_operators())
        {
            self.diagnostics.push(fail(
                format!(
                    "series extrapolation requires a series, got `{}`",
                    decl.source
                ),
                "invalid estimate source",
            ));
            return;
        }
        if let std::result::Result::Err(why) = optional_point(estimation.point.as_ref()) {
            self.diagnostics.push(fail(
                format!("malformed `at` clause: {why}"),
                "invalid estimate point",
            ));
            return;
        }
        let pade_epi = EpiKind::from_source(
            EpiSource::PadeSpread {
                family: decl.method.to_string(),
            },
            EpiMethod::JointEnsemble,
        );
        let out_err = if decl.at.is_empty() {
            match self.module.types.named_types.get(&decl.source) {
                Some(source) => Err {
                    trunc: source.err.trunc.extrapolate_var(&decl.var),
                    epi: source.err.epi.join(&pade_epi),
                },
                None => Err::epistemic(pade_epi),
            }
        } else {
            match self.estimate_point_err(&decl.source, &decl.var, &decl.at) {
                Ok(slice) => Err {
                    trunc: slice.trunc.extrapolate_var(&decl.var),
                    epi: slice.epi.join(&pade_epi),
                },
                std::result::Result::Err(why) => {
                    self.diagnostics.push(fail(why, "invalid estimate point"));
                    return;
                }
            }
        };
        for t in decl.qualified_targets() {
            self.module.types.set_item(
                item_id,
                t,
                Typed::new(Ty::Scalar(ScalarTy::Real), out_err.clone()),
            );
        }
        self.module.items[item_id] = Item::Estimate(decl);
    }

    /// The comparison a statement declares, or why it declares none.
    pub(super) fn compare_decl(&self, comparison: &ast::Comparison) -> Result<CompareDecl, String> {
        let order = match &comparison.order {
            None => None,
            Some(written) => Some(
                written
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| format!("invalid comparison order `{written}`"))?,
            ),
        };
        let reference = match &comparison.reference {
            ast::Reference::ExactSpectrum => Reference::ExactSpectrum,
            ast::Reference::ExactDiagonalization {
                point: at,
                sizes,
                sectors,
                precision,
            } => {
                let mut extents = Vec::new();
                for size in sizes {
                    let extent = exact(&size.value)
                        .filter(Rational::is_integer)
                        .and_then(|v| v.to_string().parse::<u32>().ok())
                        .filter(|n| *n > 0)
                        .ok_or_else(|| {
                            format!(
                                "the size `{} = {}` is not a positive whole number",
                                size.names.join(" = "),
                                written(&size.value)
                            )
                        })?;
                    extents.extend(size.names.iter().map(|name| (name.clone(), extent)));
                }
                Reference::ExactDiagonalization(Diagonalization {
                    at: optional_point(at.as_ref())
                        .map_err(|why| format!("malformed `at` clause: {why}"))?,
                    sizes: extents,
                    sectors: sectors
                        .iter()
                        .map(compared_sector)
                        .collect::<Result<_, _>>()?,
                    precision: precision.map(|precision| match precision {
                        ast::Precision::F64 => Arithmetic::F64,
                        ast::Precision::DoubleDouble => Arithmetic::DoubleDouble,
                    }),
                })
            }
            ast::Reference::FreeFermions { point: at } => {
                let mut names: Vec<SmolStr> = Vec::new();
                for assignment in at.iter().flatten() {
                    if !exact(&assignment.value).is_some_and(|v| v.is_zero()) {
                        return Err(
                            "the free-fermion solution requires zero auxiliary couplings".into(),
                        );
                    }
                    for var in &assignment.names {
                        let small = self.module.items.iter().any(|(_, item)| {
                            matches!(item,
                                Item::Given(g) if matches!(g.identity, GivenIdentity::SmallParameter)
                                    && g.names.contains(var))
                        });
                        let kept = self.module.items.iter().any(|(_, item)| {
                            matches!(item,
                                Item::Expand(e) if e.name == comparison.target
                                    && e.primary_trunc.vars.index_of(var).is_some())
                        });
                        if !small || kept || names.contains(var) {
                            return Err(format!(
                                "expected a distinct auxiliary small parameter, got `{var}`"
                            ));
                        }
                        names.push(var.clone());
                    }
                }
                Reference::FreeFermions {
                    zero_couplings: names,
                }
            }
            ast::Reference::Method { words, point: at } => Reference::Method {
                name: words.join(" "),
                at: optional_point(at.as_ref())
                    .map_err(|why| format!("malformed `at` clause: {why}"))?,
            },
        };
        Ok(CompareDecl {
            target: comparison.target.clone(),
            order,
            reference,
        })
    }

    pub(super) fn elaborate_compare(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let Some(comparison) = ast::comparison(stmt) else {
            return;
        };
        match self.compare_decl(&comparison) {
            Ok(decl) => self.module.items[item_id] = Item::Compare(decl),
            std::result::Result::Err(why) => self.diagnostics.push(
                Diagnostic::error(DiagCode::E0101, why)
                    .with_primary_label(stmt.span(self.file), "invalid comparison"),
            ),
        }
    }

    /// `require Δ known to O(x¹¹)` and `require uncertainty of x_c < 10⁻³ [otherwise …]`.
    pub(super) fn elaborate_require(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let Item::Require(decl) = &self.module.items[item_id] else {
            return;
        };
        match decl.kind.clone() {
            RequireKind::Known { target, trunc } => {
                match self.module.types.named_types.get(&target).cloned() {
                    Some(typed) => {
                        if let std::result::Result::Err(d) =
                            check_require_trunc(&target, &typed.err, &trunc, span)
                        {
                            self.diagnostics.push(d);
                        }
                    }
                    None => self.unknown_require_target(&target, span),
                }
            }
            RequireKind::Uncertainty {
                target, component, ..
            } => {
                let typed = self
                    .module
                    .types
                    .named_types
                    .get(&target)
                    .or_else(|| {
                        component
                            .as_ref()
                            .and_then(|(vector, _)| self.module.types.named_types.get(vector))
                    })
                    .cloned();
                match typed {
                    Some(typed) => {
                        if let std::result::Result::Err(d) =
                            check_require_epistemic(&target, &typed.err, span)
                        {
                            self.diagnostics.push(d);
                        }
                    }
                    None => self.unknown_require_target(&target, span),
                }
            }
        }
    }

    fn unknown_require_target(&mut self, target: &str, span: Span) {
        self.diagnostics.push(
            Diagnostic::error(
                DiagCode::E0101,
                format!("`require` refers to `{target}`, which is not defined before it"),
            )
            .with_primary_label(span, "unknown quantity"),
        );
    }
}

fn locus(locus: &claim::Locus) -> Locus {
    Locus {
        component: locus.component.clone(),
        sign: locus.sign.map(|sign| match sign {
            claim::LocusSign::Plus => LocusSign::Plus,
            claim::LocusSign::Minus => LocusSign::Minus,
            claim::LocusSign::Both => LocusSign::Both,
        }),
        value: match &locus.value {
            claim::LocusValue::Number(number) => LocusValue::Number(number.clone()),
            claim::LocusValue::Name { name, over } => LocusValue::Name {
                name: name.clone(),
                over: over.clone(),
            },
        },
        text: locus.text.clone(),
    }
}

/// The claims one clause makes, as written: a property clause that also names conserved
/// charges is one conservation claim for each target next to the property claim.
pub(super) fn claim_kinds(clause: &claim::Claim) -> Vec<ClaimKind> {
    use claim::{Claim, ClaimRelation};
    let one = |kind| vec![kind];
    match clause {
        Claim::Irrep {
            target,
            label,
            point,
            group,
        } => one(ClaimKind::Irrep {
            target: target.term.clone(),
            label: label.clone(),
            point: point.clone(),
            group: group.clone(),
        }),
        Claim::Node {
            target,
            value,
            locus: at,
        } => one(ClaimKind::Node {
            target: target.term.clone(),
            value: value.term.clone(),
            locus: locus(at),
        }),
        Claim::Property {
            targets,
            properties,
        } => {
            let mut kinds = Vec::new();
            let mut read = Vec::new();
            for property in properties {
                match property {
                    claim::Property::Conserves(charges) => {
                        kinds.extend(targets.iter().map(|target| ClaimKind::Conserves {
                            target: target.term.clone(),
                            charges: charges.clone(),
                        }));
                    }
                    claim::Property::InvariantUnder(group) => {
                        read.push(Property::InvariantUnder(group.clone()));
                    }
                    claim::Property::DepthUnitary(depth) => read.push(match depth.parse() {
                        Ok(depth) => Property::DepthUnitary(depth),
                        Err(_) => Property::Unknown(format!("depth {depth} unitary").into()),
                    }),
                    claim::Property::Named(word) => read.push(Property::named(word)),
                }
            }
            if !read.is_empty() {
                kinds.push(ClaimKind::Property {
                    targets: targets.iter().map(|t| t.term.clone()).collect(),
                    properties: read,
                });
            }
            kinds
        }
        Claim::Relation {
            lhs,
            relation: ClaimRelation::Cohomologous,
            rhs,
            ..
        } => one(ClaimKind::Cohomologous {
            lhs: lhs.term.clone(),
            rhs: rhs.term.clone(),
        }),
        Claim::Relation {
            lhs,
            relation,
            rhs,
            tolerance,
        } => one(ClaimKind::Equation {
            lhs: lhs.term.clone(),
            rhs: rhs.term.clone(),
            approx: *relation == ClaimRelation::Approximate,
            tolerance: tolerance
                .as_ref()
                .map(|sigmas| sigmas.parse().unwrap_or(u32::MAX)),
            exprs: None,
        }),
        Claim::Conservation { target, charges } => one(ClaimKind::Conserves {
            target: target.term.clone(),
            charges: charges.clone(),
        }),
        Claim::Condensation {
            boundary,
            condensate,
            lagrangian_of,
            place,
            under,
        } => one(ClaimKind::Condenses {
            boundary: boundary.term.clone(),
            condensate: condensate.term.clone(),
            lagrangian_of: lagrangian_of.clone(),
            place: place.as_ref().map(|place| match place {
                claim::Place::Point {
                    assignments,
                    within,
                } => CondensationPlace::Point {
                    point: pinned(assignments),
                    within: within.clone(),
                },
                claim::Place::FixedPoint(of) => CondensationPlace::FixedPoint(of.clone()),
            }),
            under: under.clone(),
        }),
        Claim::Commutation { of, under } => one(ClaimKind::Commutation {
            of: of.clone(),
            under: under.clone(),
        }),
        Claim::GroundSpace { of, dimension } => one(ClaimKind::GroundSpace {
            of: of.clone(),
            dimension: dimension.term.clone(),
        }),
        Claim::CylinderSpace {
            boundaries,
            dimension,
            under,
        } => one(ClaimKind::CylinderSpace {
            boundaries: boundaries.clone(),
            dimension: dimension.term.clone(),
            under: under.clone(),
        }),
        Claim::Admissibility { boundary, phase } => one(ClaimKind::Admissibility {
            boundary: boundary.clone(),
            phase: phase.term.clone(),
        }),
        Claim::Class {
            of,
            cohomology,
            class,
        } => one(ClaimKind::Class {
            of: of.term.clone(),
            cohomology: super::cohomology_group(cohomology),
            class: class.clone(),
        }),
        Claim::Degeneracy {
            tensor,
            boundaries,
            value,
        } => one(ClaimKind::Degeneracy {
            tensor: tensor.clone(),
            boundaries: boundaries.clone(),
            value: value.clone(),
        }),
        Claim::CosetRank {
            tensor,
            boundaries,
            value,
        } => one(ClaimKind::CosetRank {
            tensor: tensor.clone(),
            boundaries: boundaries.clone(),
            value: value.clone(),
        }),
        Claim::GroundState { state, of } => one(ClaimKind::GroundState {
            state: state.term.clone(),
            of: of.term.clone(),
        }),
        Claim::PullThrough { operator, tensor } => one(ClaimKind::PullThrough {
            operator: operator.term.clone(),
            tensor: tensor.clone(),
        }),
        Claim::Inequivalence { lhs, rhs } => one(ClaimKind::Inequivalence {
            lhs: lhs.term.clone(),
            rhs: rhs.term.clone(),
        }),
        Claim::Representation {
            element,
            family,
            group,
        } => one(ClaimKind::Representation {
            element: element.clone(),
            family: family.term.clone(),
            group: group.factors.clone(),
        }),
    }
}

/// Whether a high-level construction is written in the tree.
pub(super) fn has_construction(node: &SyntaxNode) -> bool {
    node.kind() == SyntaxKind::CombinatorExpr || node.children().iter().any(has_construction)
}

/// An expression where it was written, down to its innermost operands.
pub(crate) fn operand(node: &SyntaxNode, file: FileId) -> Operand {
    let tokens: Vec<_> = node
        .significant_children()
        .into_iter()
        .filter_map(|element| match element {
            SyntaxElement::Token(token) => Some(token),
            SyntaxElement::Node(_) => None,
        })
        .collect();
    let shape = match node.kind() {
        SyntaxKind::CombinatorExpr => OperandShape::Construction {
            head: tokens
                .first()
                .map(|token| SmolStr::new(token.text()))
                .unwrap_or_default(),
            links: tokens
                .iter()
                .filter_map(|token| match token.kind() {
                    TokenKind::Mapsto => Some(Link::MapsTo),
                    TokenKind::Comma => Some(Link::Comma),
                    _ => None,
                })
                .collect(),
        },
        SyntaxKind::ParenExpr => OperandShape::Paren,
        SyntaxKind::UnaryExpr => OperandShape::Signed {
            negative: tokens.iter().any(|token| token.kind() == TokenKind::Minus),
        },
        SyntaxKind::BinaryExpr => OperandShape::Binary(
            tokens
                .first()
                .and_then(|token| weyl_syntax::ast::term::operator(token.kind())),
        ),
        SyntaxKind::JuxtaposeExpr => OperandShape::Juxtaposed,
        SyntaxKind::PostfixAtom | SyntaxKind::NameRef => OperandShape::Name,
        SyntaxKind::SumExpr => OperandShape::Sum,
        _ => OperandShape::Other,
    };
    Operand {
        text: node.trimmed_text(),
        span: node.span(file),
        shape,
        parts: node
            .children()
            .iter()
            .map(|child| operand(child, file))
            .collect(),
        words: tokens
            .iter()
            .map(|token| SmolStr::new(token.text()))
            .collect(),
    }
}

/// The expressions a claim relates or qualifies, in the order written.
fn claim_operands(node: &SyntaxNode, file: FileId, out: &mut Vec<Operand>) {
    for child in node.children() {
        if child.kind() == SyntaxKind::Operand {
            out.extend(child.children().iter().map(|side| operand(side, file)));
        } else {
            claim_operands(&child, file, out);
        }
    }
}

/// Every claim a `claim` statement makes, as written.
pub(super) fn claim_decl(stmt: &SyntaxNode, file: FileId) -> crate::hir::ClaimDecl {
    let mut operands = Vec::new();
    claim_operands(stmt, file, &mut operands);
    crate::hir::ClaimDecl {
        operands,
        clauses: claim::clauses(stmt)
            .iter()
            .filter_map(|clause| clause.claim.as_ref())
            .flat_map(claim_kinds)
            .collect(),
    }
}
