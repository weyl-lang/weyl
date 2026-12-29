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

mod cell;

use super::Elaborator;
use crate::hir::{
    CheckDecl, ClaimKind, CompareDecl, ComparedSector, CondensationPlace, Diagonalization,
    EstimateDecl, ExpandDecl, ExpansionMethod, ExpansionSector, GivenIdentity, GroupBinding,
    GroupRange, InferDecl, Item, ItemId, Link, Operand, OperandShape, PointValue, ProofSource,
    Property, Reference, RequireDecl, RequireKind, SectorValue, SolveDecl, TheoremDecl,
    TheoremStep, Threshold, UnitsDecl, estimate_point_label,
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
        method: estimation.method,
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
                otherwise: fallback.clone(),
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

pub(super) fn check_decl(bindings: &[ast::Binding]) -> CheckDecl {
    CheckDecl {
        instances: bindings.iter().map(group_binding).collect(),
    }
}

pub(super) fn solve_decl(system: &ast::EquationSystem) -> SolveDecl {
    SolveDecl {
        unknown: system.unknown.clone(),
        equations: system.equations.clone(),
        modulo: system.modulo.clone(),
        instances: system.instances.iter().map(group_binding).collect(),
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
                decl.params.clone_from(parameters);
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
            ast::Clause::Claim(claim) => decl.steps.push(TheoremStep::Claim(claim.clone())),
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

/// The two pCUT solvers share the same physical premise. If the involution
/// proof fails, keep its diagnostics until the numeric proof succeeds.
enum PcutRoute {
    Templates,
    Operator,
    CheckLadder(Vec<Diagnostic>),
}

/// Certify Q = (H₀ − E_min)/Δ directly on the normal-ordered operator.
/// Independent number modes and spin weights give finite integer transfer
/// decompositions by [n, a†] = a† and [Sᶻ, E_shift,m] = shift E_shift,m.
/// No sampling or floating point tolerance enters this check.
fn occupation_quantum(model: &crate::sir::SwModel) -> Result<Rational, String> {
    let crate::sir::SwModel::Numeric(m) = model else {
        return Err("the spacings of H₀ must be numeric".into());
    };
    if !m.physical.is_empty() {
        return Err("independence of the projected occupation levels is unproved".into());
    }
    let mut ladders = Vec::new();
    let mut occupied = BTreeSet::new();
    let mut spins: BTreeMap<u32, (Rational, u16)> = BTreeMap::new();
    for term in &m.h0 {
        let c = term.coeff.as_real().ok_or("complex occupation energy")?;
        if c.is_zero() {
            continue;
        }
        match (
            term.create.as_slice(),
            term.annihilate.as_slice(),
            term.bose.as_slice(),
            term.spin.as_slice(),
        ) {
            ([], [], [], []) => continue, // energy offset
            // Equal creation and annihilation sets give, up to a sign, a
            // product of number projectors (e.g. a Hubbard doublon). Disjoint
            // supports allow any subset of these binary levels to be occupied.
            (a, b, [], []) if a.len() == b.len() && a.iter().all(|i| b.contains(i)) => {
                if !a.iter().all(|i| occupied.insert(*i)) {
                    return Err("fermion occupation projectors in H₀ overlap".into());
                }
                ladders.push((c.abs(), Some(1)));
            }
            ([], [], [b], []) if b.create == 1 && b.annihilate == 1 => {
                let cap = m.bose_max_occ.get(b.mode as usize).copied().unwrap_or(0);
                if cap == 0 && c < &Rational::zero() {
                    return Err("H₀ has no lower bound on an uncapped boson mode".into());
                }
                ladders.push((c.abs(), (cap > 0).then_some(cap)));
            }
            ([], [], [], [s]) if s.shift == 0 => {
                // Π_{−S} is folded into the constant. Coefficients at all
                // remaining weights must equal (m + S) times one spacing.
                let size = m.spins[s.spin as usize].two_s;
                let k = i64::from(s.m2) + i64::from(size);
                if k <= 0 || k % 2 != 0 {
                    return Err("invalid spin weight in H₀".into());
                }
                let step = c / &Rational::from_i64(k / 2);
                let (known, count) = spins.entry(s.spin).or_insert((step.clone(), 0));
                if *known != step {
                    return Err("spin levels of H₀ are not equally spaced".into());
                }
                *count += 1;
            }
            _ => return Err("H₀ is not a sum of independent occupation ladders".into()),
        }
    }
    for (site, (step, count)) in spins {
        if count != m.spins[site as usize].two_s {
            return Err("H₀ is missing a spin weight in its ladder".into());
        }
        ladders.push((step.abs(), Some(count)));
    }
    ladders.sort_unstable();
    let quantum = ladders
        .first()
        .ok_or("H₀ has no nonconstant levels")?
        .0
        .clone();
    // If [0,r] is already covered, adding a mode of weight w fills the
    // entire enlarged interval iff w ≤ r+1. Commensurability alone would
    // incorrectly admit e.g. n₁ + 3n₂ with missing level 2.
    let mut covered = Some(Rational::zero());
    for (spacing, cap) in ladders {
        let weight = &spacing / &quantum;
        if !weight.is_integer()
            || covered
                .as_ref()
                .is_some_and(|r| weight > r + &Rational::one())
        {
            return Err(format!(
                "occupation energy {spacing} leaves a gap in the ladder of step {quantum}"
            ));
        }
        covered = covered
            .zip(cap)
            .map(|(r, n)| r + weight * Rational::from_i64(i64::from(n)));
    }
    Ok(quantum)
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
            if let Some(unit) = assignment.unit {
                if !matches!(weyl_types::energy_scale_ev(&unit), Some((_, false))) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            format!("unknown model energy scale {unit}"),
                        )
                        .with_primary_label(span, "expected an energy unit"),
                    );
                    continue;
                }
                names.push(unit);
            }
            for name in assignment.names {
                self.units.add_unit_one(&name);
                names.push(name);
            }
        }
        Some(UnitsDecl { names })
    }

    fn pcut_premises(
        &self,
        roots: [crate::hir::ExprId; 2],
        trunc: &Trunc,
        span: Span,
    ) -> Result<PcutRoute, Vec<Diagnostic>> {
        let unavailable = |reason: String| {
            let d = weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::Unsupported)
                .diagnostic(
                    "pCUT requires local transitions with definite changes of quasiparticle number",
                )
                .with_primary_label(span, reason)
                .with_reasoning(
                    "T-Pcut",
                    Some(span),
                    "the cluster sum needs the action of Q on each perturbation".to_string(),
                )
                .with_help("use SW when the unperturbed energy manifolds are known");
            vec![d]
        };
        let [around, target] = roots;
        let vars = &trunc.vars.vars;
        let Some(order) = trunc
            .total_order()
            .and_then(|n| n.checked_sub(1))
            .filter(|_| !vars.is_empty())
        else {
            return std::result::Result::Err(vec![
                Diagnostic::error(
                    DiagCode::E0412,
                    "pCUT requires a total order in the expansion parameters",
                )
                .with_primary_label(span, "specify a total order in the small parameters"),
            ]);
        };
        if let Some(name) = vars.iter().find(|v| {
            !self
                .module
                .symbols
                .get(v.as_str())
                .is_some_and(|s| s.is_small_param)
        }) {
            return std::result::Result::Err(vec![
                Diagnostic::error(
                    DiagCode::E0412,
                    format!("expected a small parameter, got `{name}`"),
                )
                .with_primary_label(span, "invalid pCUT expansion parameter"),
            ]);
        }
        let h0 = crate::query::additive_terms(&self.module, around).map_err(unavailable)?;
        let h0_terms: Vec<_> = h0.iter().filter_map(|term| self.pcut_term(term)).collect();
        let involutions = check_pcut(
            &self.module.interner,
            &h0_terms,
            |a, b| self.pcut_identity(a, b),
            span,
        );
        let tilted = crate::lower::Tilt::detect(&self.module, &h0).is_some();
        if let Err(diags) = involutions
            && (!tilted || self.reads_expansion(target).is_some())
        {
            return Ok(PcutRoute::CheckLadder(diags));
        }
        // Different commuting products on the very same support may be
        // dependent (the three components of a dimer exchange are a simple
        // example). Independent stabilizer signs would give spurious levels.
        // Resolve such a unit in its physical operator algebra instead.
        let mut products = BTreeMap::new();
        for term in &h0_terms {
            if let Some(word) = self
                .module
                .interner
                .get_op(term.op_ty)
                .reps
                .transition_word()
                && word.factors.len() > 1
                && let Some(previous) =
                    products.insert(word.factors.keys().collect::<Vec<_>>(), word)
                && previous != word
            {
                return Ok(PcutRoute::CheckLadder(vec![
                    Diagnostic::error(
                        DiagCode::E0412,
                        "pCUT needs a spectrum for overlapping products on the same support",
                    )
                    .with_primary_label(span, "cannot assume independent excitation numbers"),
                ]));
            }
        }
        if self.geom.unit_cell.kind.vectors.len() > 2 {
            return std::result::Result::Err(unavailable(
                "transition templates need at most two independent translation indices".into(),
            ));
        }
        // The operator solver resolves transfers of each polynomial coefficient.
        // Microscopic transition templates cannot represent an effective operator.
        if self.reads_expansion(target).is_some() {
            return Ok(PcutRoute::Operator);
        }
        let h = crate::query::additive_terms(&self.module, target).map_err(unavailable)?;
        self.geom.check_connectivity().map_err(unavailable)?;
        let mut reach = crate::lattice::Reach::default();
        let mut rotated_terms = 0usize;
        for (unperturbed, term) in h0
            .into_iter()
            .map(|t| (true, t))
            .chain(h.into_iter().map(|t| (false, t)))
        {
            if matches!(self.module.exprs[term.body], crate::hir::Expr::Number(_)) {
                continue;
            }
            if matches!(term.domain, Some(crate::hir::DomainExpr::Bonds { .. }))
                && self.geom.bonds.is_empty()
                && self.geom.unit_cell.kind.bonds.is_empty()
            {
                return std::result::Result::Err(unavailable(format!(
                    "{} needs bond placements for both ends of the interaction",
                    term.name
                )));
            }
            let templates = crate::query::transition_templates(&self.module, &term);
            if tilted
                && super::get_op_ty(&self.module, term.body)
                    .and_then(|op| op.reps.transition_word().cloned())
                    .is_some_and(|g| g.factors.keys().any(|(_, s)| s.contains('·')))
            {
                return Err(unavailable(
                    "tilted-field pCUT needs a single qubit field".into(),
                ));
            }
            let scalar = super::get_op_ty(&self.module, term.body)
                .is_some_and(|op| op.supp.sites.is_empty());
            let active = unperturbed
                || crate::query::coeff_poly(&self.module, &term).is_some_and(|p| {
                    p.terms
                        .iter()
                        .any(|(m, _)| vars.iter().any(|v| m.contains_key(v)))
                });
            for (region, grade) in &templates.placements {
                if self.geom.bulk_orbit()
                    && let Some(g) = grade
                {
                    if tilted {
                        // Each X or Z splits into two terms in the number basis.
                        let splits = g
                            .factors
                            .values()
                            .filter(|&&a| a != weyl_canonical::PauliAxis::Y)
                            .count();
                        let copies = 1usize.checked_shl(splits as u32).unwrap_or(usize::MAX);
                        rotated_terms = rotated_terms.saturating_add(copies);
                        if rotated_terms > crate::query::MAX_HAM_TERMS {
                            return Err(unavailable(
                                "the tilted-field rotation exceeds the Hamiltonian term limit"
                                    .into(),
                            ));
                        }
                    }
                    if active {
                        reach.include(*region, g.factors.keys().map(|(p, _)| *p), unperturbed);
                    }
                    crate::lattice::check_bulk_template(
                        &term.name,
                        *region,
                        g.factors.keys().map(|(_, s)| s.as_str()),
                    )
                    .map_err(unavailable)?;
                }
            }
            if templates.placements.is_empty()
                || templates
                    .placements
                    .iter()
                    .any(|(_, g)| g.as_ref().is_none_or(|g| g.factors.is_empty() && !scalar))
            {
                return std::result::Result::Err(unavailable(format!(
                    "no local transition template for {}",
                    term.name
                )));
            }
        }
        if self.geom.bulk_orbit() {
            let k = i64::from(order.max(1));
            let rows = (!self.geom.chain).then(|| reach.rows(k).saturating_add(1));
            self.geom
                .check_extent(reach.cells(k), rows)
                .map_err(unavailable)?;
        }
        Ok(PcutRoute::Templates)
    }

    pub(super) fn elaborate_expand(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let Some(expansion) = ast::expansion(stmt) else {
            return;
        };
        self.elaborate_expansion(expansion, span, item_id);
    }

    pub(super) fn elaborate_expansion(
        &mut self,
        expansion: ast::Expansion,
        span: Span,
        item_id: ItemId,
    ) {
        let (Some(target), Some(around)) = (&expansion.target, &expansion.around) else {
            return;
        };
        let method = expansion.method;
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
                        && matches!(g.identity, GivenIdentity::SmallParameter(_)) =>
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
            (Some(ast::SectorChoice::Named(name)), ExpansionMethod::SchriefferWolff) => {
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
        let mut route = PcutRoute::Templates;
        if method == ExpansionMethod::Pcut {
            match self.pcut_premises([around_id, target_id], &primary_trunc, span) {
                Ok(PcutRoute::Templates) => {}
                // Try a noncommuting cell before falling back to SW. Keep
                // the SW generator for ordinary occupation and chained models.
                Ok(PcutRoute::CheckLadder(diags))
                    if diags.iter().any(|d| d.code == DiagCode::E0413)
                        && self.reads_expansion(target_id).is_none() =>
                {
                    route = PcutRoute::CheckLadder(diags);
                }
                _ if self.integrations.contains(&expansion.name) => {
                    self.without_pcut.insert(expansion.name.clone());
                    return;
                }
                Ok(selected) => route = selected,
                Err(diags) => {
                    self.diagnostics.extend(diags);
                    return;
                }
            }
        }

        let start_order = if let Some(raw) = &expansion.start_order {
            let Some(start) = raw.parse::<u32>().ok().filter(|&n| {
                n > 0 && alt_trunc.is_none() && primary_trunc.total_order().is_some_and(|m| n < m)
            }) else {
                self.diagnostics.push(Diagnostic::error(DiagCode::E0101,"starting order requires a single total truncation and must lie within its retained orders"));
                return;
            };
            Some(start)
        } else {
            None
        };
        let decl = ExpandDecl {
            start_order,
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
        self.expansion_roots
            .insert(decl.name.clone(), (decl.target, decl.around));
        // The perturbation and energy denominators depend on both inputs.
        let mut input_err = target.err;
        if let Some(around) = self.module.types.get_expr(around_id) {
            input_err.trunc = input_err.trunc.join(&around.err.trunc);
            input_err.epi = input_err.epi.join(&around.err.epi);
        }
        let err = if decl.method == ExpansionMethod::SchriefferWolff {
            self.elaborate_sw_morphism(&decl, &input_err, span)
        } else {
            let mut err = input_err;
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
            let mut operator = decl.clone();
            if !matches!(route, PcutRoute::Templates) {
                operator.primary_trunc = err.trunc.clone();
            }
            let built = self.pcut_operator_model(&operator, span).and_then(|model| {
                if matches!(route, PcutRoute::CheckLadder(_))
                    && let Err(first) = occupation_quantum(&model)
                {
                    cell::certify(self, &model, operator.around, operator.target)
                        .map_err(|reason| format!("{first}; unit-cell proof: {reason}"))?;
                }
                Ok(model)
            });
            match built {
                Ok(model) => {
                    if !matches!(route, PcutRoute::Templates) {
                        self.module.operator_pcuts.insert(decl.name.clone());
                    }
                    self.module.operator_models.push(model);
                }
                Err(_)
                    if self.integrations.contains(&decl.name)
                        && !matches!(route, PcutRoute::Templates) =>
                {
                    self.without_pcut.insert(decl.name.clone());
                    return;
                }
                Err(reason) => {
                    match route {
                        PcutRoute::Templates => {}
                        PcutRoute::Operator => self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0412,
                                format!("cannot apply operator pCUT to this expansion: {reason}"),
                            )
                            .with_primary_label(span, "operator pCUT unavailable")
                            .with_help(
                                "use SW for a supported cluster with known energy manifolds",
                            ),
                        ),
                        PcutRoute::CheckLadder(diags) => {
                            self.diagnostics.extend(diags.into_iter().map(|diag| {
                                diag.with_reasoning(
                                    "T-Pcut",
                                    Some(span),
                                    format!("the operator ladder proof also failed: {reason}"),
                                )
                                .with_help("use SW when the unperturbed energy manifolds are known")
                            }))
                        }
                    }
                    self.unavailable_operators.insert(decl.name.clone(), reason);
                }
            }
            err
        };
        let mut ty = target.ty;
        if let Some(op_id) = ty.as_op() {
            let mut op = self.module.interner.get_op(op_id).clone();
            if self.module.operator_model(&decl.name).is_some() {
                op.herm = weyl_types::Herm::Herm;
            }
            op.frame = weyl_types::OpFrame::Effective {
                expansion: decl.name.clone(),
            };
            ty = Ty::op(self.module.interner.intern_op(op));
        }
        // A direct integration starts as a definition. Mark it as a result
        // before attaching omissions that apply to the entire model.
        let name = decl.name.clone();
        self.module.items[item_id] = Item::Expand(decl);
        self.record_type(item_id, name, Typed::new(ty, err));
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
        if method != ExpansionMethod::Pcut {
            return Err("an expansion point needs a pCUT series".into());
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
                        if primary_trunc.vars.len() != 1 {
                            return Err(
                                "a nonzero auxiliary coupling needs a single-variable pCUT series"
                                    .into(),
                            );
                        }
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
        if let Some(inference) = ast::inference(stmt) {
            self.elaborate_infer(&inference, span, item_id);
            return;
        }
        let Some(estimation) = ast::estimation(stmt) else {
            return;
        };
        let decl = estimate_decl(&estimation);
        let fail = |why: String, label: &str| {
            Diagnostic::error(DiagCode::E0101, why).with_primary_label(span, label)
        };
        if weyl_types::prelude::dlog_outputs(&decl.targets).is_none() {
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
            self.record_type(
                item_id,
                t,
                Typed::new(Ty::Scalar(ScalarTy::Real), out_err.clone()),
            );
        }
        self.module.items[item_id] = Item::Estimate(decl);
    }

    /// The comparison a statement declares, or why it declares none.
    pub(super) fn compare_decl(
        &self,
        comparison: &ast::Comparison,
        item_id: ItemId,
    ) -> Result<CompareDecl, String> {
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
                    precision: *precision,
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
                                Item::Given(g) if matches!(g.identity, GivenIdentity::SmallParameter(_))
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
            ast::Reference::Data {
                column,
                dataset,
                point: at,
                tolerance,
                rival,
                extra,
                estimated,
            } => {
                let (at, sigmas) =
                    self.data_reference(column, dataset, at.as_ref(), tolerance.as_ref())?;
                let estimated = self.estimated(estimated, column, dataset, &at, item_id)?;
                let rival = match rival {
                    None => None,
                    Some((name, written)) => {
                        let rival_order = match written {
                            None => None,
                            Some(written) => {
                                Some(written.parse::<u32>().ok().filter(|n| *n > 0).ok_or_else(
                                    || format!("invalid comparison order `{written}`"),
                                )?)
                            }
                        };
                        if *name == comparison.target && rival_order == order {
                            return Err(format!(
                                "`{name}` is weighed against itself: the two predictions differ in name or in order"
                            ));
                        }
                        Some(crate::hir::Rival {
                            target: name.clone(),
                            order: rival_order,
                        })
                    }
                };
                let mut others = Vec::<crate::hir::Rival>::new();
                for (name, written) in extra {
                    let level = written
                        .as_ref()
                        .map(|w| {
                            w.parse::<u32>()
                                .ok()
                                .filter(|x| *x > 0)
                                .ok_or_else(|| format!("invalid comparison order {w}"))
                        })
                        .transpose()?;
                    if (name == &comparison.target && level == order)
                        || rival
                            .iter()
                            .chain(&others)
                            .any(|r| r.target == *name && r.order == level)
                    {
                        return Err(format!("duplicate candidate {name}"));
                    }
                    others.push(crate::hir::Rival {
                        target: name.clone(),
                        order: level,
                    });
                }
                Reference::Data {
                    extra: others,
                    column: column.clone(),
                    dataset: dataset.clone(),
                    at,
                    sigmas,
                    rival,
                    estimated,
                }
            }
        };
        Ok(CompareDecl {
            target: comparison.target.clone(),
            order,
            reference,
        })
    }

    /// Canonical identity `(normalized_file, column_index)` of a measured column, so two
    /// dataset bindings to the same file and column position are recognized as the same data.
    fn data_source_key(&self, column: &SmolStr, dataset: &SmolStr) -> Option<(SmolStr, usize)> {
        self.module.items.iter().find_map(|(_, item)| match item {
            Item::Given(given) if given.names.contains(dataset) => match &given.identity {
                GivenIdentity::Dataset { file, columns } => {
                    let pos = columns.iter().position(|c| c.name == *column)?;
                    let norm: String = std::path::Path::new(file)
                        .components()
                        .filter_map(|c| match c {
                            std::path::Component::CurDir => None,
                            other => Some(other.as_os_str().to_string_lossy().into_owned()),
                        })
                        .collect::<Vec<_>>()
                        .join("/");
                    Some((SmolStr::new(norm), pos))
                }
                _ => None,
            },
            _ => None,
        })
    }

    /// Every canonical data source `(file, col_index)` that `infer` depends on, directly
    /// or transitively through earlier estimates named in its `using` clause.
    fn transitive_data_deps(
        &self,
        start_id: ItemId,
        start: &InferDecl,
    ) -> std::collections::BTreeMap<(SmolStr, usize), (SmolStr, SmolStr, ItemId)> {
        let mut deps = std::collections::BTreeMap::new();
        let mut stack: Vec<(ItemId, &InferDecl)> = vec![(start_id, start)];
        let mut visited = std::collections::BTreeSet::from([start_id]);
        while let Some((cur_id, cur)) = stack.pop() {
            if let Some(key) = self.data_source_key(&cur.column, &cur.dataset) {
                deps.entry(key)
                    .or_insert_with(|| (cur.column.clone(), cur.dataset.clone(), cur_id));
            }
            for est in &cur.estimated {
                if let Some((up_id, up)) = self
                    .module
                    .items
                    .iter()
                    .take_while(|(id, _)| *id != cur_id)
                    .find_map(|(id, item)| match item {
                        Item::Infer(infer) if infer.qualified_targets().contains(&est.estimate) => {
                            Some((id, infer))
                        }
                        _ => None,
                    })
                    && visited.insert(up_id)
                {
                    stack.push((up_id, up));
                }
            }
        }
        deps
    }

    /// `using J estimated with E of K`: each parameter with the estimate, made by an
    /// earlier statement from other data, that it is taken from.
    fn estimated(
        &self,
        written: &[ast::Estimated],
        column: &SmolStr,
        dataset: &SmolStr,
        at: &[(SmolStr, PointValue)],
        before: ItemId,
    ) -> Result<Vec<crate::hir::Estimated>, String> {
        type DataDeps = std::collections::BTreeMap<(SmolStr, usize), (SmolStr, SmolStr, ItemId)>;
        let columns = self.dataset_columns(dataset)?;
        let tested_key = self.data_source_key(column, dataset);
        let mut out: Vec<crate::hir::Estimated> = Vec::new();
        let mut sources: Vec<(ItemId, SmolStr, DataDeps)> = Vec::new();
        for e in written {
            let order = match &e.order {
                None => None,
                Some(written) => Some(
                    written
                        .parse::<u32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("invalid order `{written}`"))?,
                ),
            };
            let parameter = &e.parameter;
            if columns.iter().any(|c| c.name == *parameter) {
                return Err(format!(
                    "`{parameter}` is a column of `{dataset}` and is taken from an estimate as well"
                ));
            }
            if at.iter().any(|(fixed, _)| fixed == parameter) {
                return Err(format!(
                    "`{parameter}` is fixed by `at` and taken from an estimate as well"
                ));
            }
            if out.iter().any(|seen| seen.parameter == *parameter) {
                return Err(format!("`{parameter}` is taken from two estimates"));
            }
            let found = self
                .module
                .items
                .iter()
                .take_while(|(id, _)| *id != before)
                .find_map(|(id, item)| match item {
                    Item::Infer(infer)
                        if infer.column == e.column
                            && infer.dataset == e.dataset
                            && infer.order == order
                            && infer.targets.contains(parameter) =>
                    {
                        Some((id, infer))
                    }
                    _ => None,
                });
            let Some((infer_id, infer)) = found else {
                return Err(format!(
                    "no earlier statement estimates `{parameter}` with `{} of {}`{}",
                    e.column,
                    e.dataset,
                    order.map_or(String::new(), |n| format!(" through order {n}"))
                ));
            };
            let deps = self.transitive_data_deps(infer_id, infer);
            if let Some(key) = &tested_key
                && let Some((src_col, src_ds, _)) =
                    deps.iter().find(|(k, _)| k.0 == key.0).map(|(_, v)| v)
            {
                return Err(format!(
                    "`{parameter}` was estimated from `{src_col} of {src_ds}`, the same data as `{column} of {dataset}`: the two are not independent"
                ));
            }
            for (prev_id, prev_param, prev_deps) in &sources {
                if *prev_id != infer_id
                    && let Some((shared_col, shared_ds, _)) = deps.iter().find_map(|(k, v)| {
                        prev_deps
                            .iter()
                            .any(|(other, w)| other.0 == k.0 && w.2 != v.2)
                            .then_some(v)
                    })
                {
                    return Err(format!(
                        "`{parameter}` and `{prev_param}` come from separate fits that both depend on `{shared_col} of {shared_ds}`; the same data file cannot be fitted independently twice (fit them jointly or from independent data)"
                    ));
                }
            }
            sources.push((infer_id, parameter.clone(), deps));
            out.push(crate::hir::Estimated {
                parameter: parameter.clone(),
                estimate: SmolStr::new(format!("{parameter} @ {}", infer.label())),
            });
        }
        Ok(out)
    }

    /// The columns of the declared data set `dataset`.
    fn dataset_columns(&self, dataset: &SmolStr) -> Result<&[crate::hir::DataColumn], String> {
        self.module
            .items
            .iter()
            .find_map(|(_, item)| match item {
                Item::Given(given) if given.names.contains(dataset) => match &given.identity {
                    GivenIdentity::Dataset { columns, .. } => Some(columns.as_slice()),
                    _ => None,
                },
                _ => None,
            })
            .ok_or_else(|| format!("`{dataset}` is not a declared data set"))
    }

    /// `gap of D [at J = 1/2] [within 2σ]`: the fixed parameters and the level, once the
    /// column is known to be a measured one.
    fn data_reference(
        &self,
        column: &SmolStr,
        dataset: &SmolStr,
        at: Option<&Vec<ast::Assignment>>,
        tolerance: Option<&SmolStr>,
    ) -> Result<(Vec<(SmolStr, PointValue)>, u32), String> {
        let columns = self.dataset_columns(dataset)?;
        let measured = columns
            .iter()
            .find(|c| c.name == *column)
            .ok_or_else(|| format!("the data set `{dataset}` has no column `{column}`"))?;
        if measured.uncertainty.is_none() {
            return Err(format!(
                "the column `{column}` of `{dataset}` states no uncertainty, so agreement with it cannot be judged; declare it as `{column} ± σ`"
            ));
        }
        let at = optional_point(at).map_err(|why| format!("malformed `at` clause: {why}"))?;
        if let Some((fixed, _)) = at
            .iter()
            .find(|(fixed, _)| columns.iter().any(|c| c.name == *fixed))
        {
            return Err(format!(
                "`{fixed}` is a column of `{dataset}` and is fixed by `at` as well"
            ));
        }
        if at.iter().any(|(_, value)| value.exact().is_none()) {
            return Err("a comparison with data is made at finite parameters".into());
        }
        let sigmas = match tolerance {
            None => 2,
            Some(written) => written
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=8).contains(n))
                .ok_or_else(|| format!("`within {written}σ` is not a level between 1σ and 8σ"))?,
        };
        Ok((at, sigmas))
    }

    /// `estimate (J, h) from Δ with gap of D by least squares`.
    fn infer_decl(&self, inference: &ast::Inference, item_id: ItemId) -> Result<InferDecl, String> {
        let order = match &inference.order {
            None => None,
            Some(written) => Some(
                written
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| format!("invalid order `{written}`"))?,
            ),
        };
        let (at, sigmas) = self.data_reference(
            &inference.column,
            &inference.dataset,
            inference.point.as_ref(),
            inference.tolerance.as_ref(),
        )?;
        let estimated = self.estimated(
            &inference.estimated,
            &inference.column,
            &inference.dataset,
            &at,
            item_id,
        )?;
        let targets = &inference.targets;
        if targets.is_empty() {
            return Err("least squares estimates at least one parameter".into());
        }
        if let Some(twice) = targets
            .iter()
            .enumerate()
            .find_map(|(i, t)| targets[..i].contains(t).then_some(t))
        {
            return Err(format!("`{twice}` is estimated twice"));
        }
        let columns = self.dataset_columns(&inference.dataset)?;
        for target in targets {
            if columns.iter().any(|c| c.name == *target) {
                return Err(format!(
                    "`{target}` is a column of `{}`, so the data give it and it is not estimated",
                    inference.dataset
                ));
            }
            if at.iter().any(|(fixed, _)| fixed == target) {
                return Err(format!("`{target}` is fixed by `at` and estimated as well"));
            }
            if estimated.iter().any(|e| e.parameter == *target) {
                return Err(format!(
                    "`{target}` is estimated and taken from an estimate as well"
                ));
            }
        }
        let backend = if let Some((name, seed, count)) = &inference.backend {
            let samples = count
                .parse::<u64>()
                .ok()
                .filter(|n| (1..=100000).contains(n))
                .ok_or("expected 1..100000 samples")?;
            Some((
                name.to_string(),
                seed.parse().map_err(|_| "expected u64 seed")?,
                samples,
            ))
        } else {
            None
        };
        Ok(InferDecl {
            backend,
            offset: inference.offset,
            targets: targets.clone(),
            source: inference.source.clone(),
            order,
            column: inference.column.clone(),
            dataset: inference.dataset.clone(),
            at,
            estimated,
            sigmas,
        })
    }

    fn elaborate_infer(&mut self, inference: &ast::Inference, span: Span, item_id: ItemId) {
        let decl = match self.infer_decl(inference, item_id) {
            Ok(decl) => decl,
            std::result::Result::Err(why) => {
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0101, why)
                        .with_primary_label(span, "invalid estimate"),
                );
                return;
            }
        };
        let source = self.module.types.named_types.get(&decl.source);
        if !decl.offset && source.is_some_and(|t| t.ty.outside_operators()) {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!(
                        "an estimate by least squares requires a series, a dispersion or a weight, got `{}`",
                        decl.source
                    ),
                )
                .with_primary_label(span, "invalid estimate source"),
            );
            return;
        }
        let mut epi = EpiKind::from_source(
            EpiSource::External(format!(
                "least squares against {} of {}",
                decl.column, decl.dataset
            )),
            EpiMethod::JointEnsemble,
        );
        if let Some((backend, seed, samples)) = &decl.backend {
            epi = epi.join(&EpiKind::from_source(
                EpiSource::ExternalInference {
                    backend: backend.clone(),
                    seed: *seed,
                    samples: *samples,
                },
                EpiMethod::JointEnsemble,
            ));
        }
        if let Some(source) = source {
            epi = epi.join(&source.err.epi);
            let trunc = &source.err.trunc;
            let known = trunc.total_order().or_else(|| trunc.minimum_degree());
            let asked = decl.order.map(|order| order + 1);
            if let Some(order) = known.into_iter().chain(asked).min() {
                let vars = &trunc.vars.vars;
                let var = match &vars[..] {
                    [one] => one.clone(),
                    _ => SmolStr::new(format!("({})", vars.join(", "))),
                };
                epi = epi.join(&EpiKind::from_source(
                    EpiSource::TruncationAt { var, order },
                    EpiMethod::JointEnsemble,
                ));
            }
        }
        for est in &decl.estimated {
            if let Some(input) = self.module.types.named_types.get(&est.estimate) {
                epi = epi.join(&input.err.epi);
            }
        }
        for t in decl.qualified_targets() {
            self.record_type(
                item_id,
                t,
                Typed::new(Ty::Scalar(ScalarTy::Real), Err::epistemic(epi.clone())),
            );
        }
        self.module.items[item_id] = Item::Infer(decl);
    }

    pub(super) fn elaborate_compare(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let Some(comparison) = ast::comparison(stmt) else {
            return;
        };
        match self.compare_decl(&comparison, item_id) {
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
            locus: at.clone(),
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
        Claim::Membership { state, set } => one(ClaimKind::Membership {
            state: state.clone(),
            set: set.clone(),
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
