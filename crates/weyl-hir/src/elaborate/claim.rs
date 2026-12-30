use super::*;

impl Elaborator {
    // =========================================================================
    // Pass 2: Global Rules (`claim`, `expand`, `estimate`, `compare`)
    // =========================================================================

    pub(super) fn elaborate_claim(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let mut clauses = Vec::new();
        for clause in ast::claim::clauses(stmt) {
            if let Some(claim) = clause.claim {
                self.elaborate_clause(claim, span, &mut clauses);
            }
        }
        let operands = match &mut self.module.items[item_id] {
            Item::Claim(decl) => std::mem::take(&mut decl.operands),
            _ => Vec::new(),
        };
        self.module.items[item_id] = Item::Claim(ClaimDecl { clauses, operands });
    }

    fn undecided_claim(&mut self, span: Span, reason: impl Into<String>) {
        let reason = reason.into();
        self.artifacts.undecided_claims.push((span, reason.clone()));
        self.diagnostics.push(
            Diagnostic::warning(DiagCode::E0341, reason)
                .with_primary_label(span, "claim remains unverified"),
        );
    }

    pub(super) fn elaborate_clause(
        &mut self,
        claim: ast::claim::Claim,
        span: Span,
        clauses: &mut Vec<ClaimKind>,
    ) {
        use ast::claim::Claim;
        let mut kinds = statement::claim_kinds(&claim);
        match &claim {
            Claim::Membership { state, set } => {
                let named = &self.module.types.named_types;
                let ty = |name: &SmolStr| named.get(name).map(|t| &t.ty);
                match (ty(state), ty(set)) {
                    (Some(Ty::State(rho)), Some(Ty::States(cone))) => {
                        let mut rho = rho.clone();
                        if let Some(h) = &rho.stationary {
                            rho.algebra = ty(h)
                                .and_then(|t| t.op_in(&self.module.interner))
                                .map(|op| op.alg);
                        }
                        if !rho.refines(cone) {
                            self.diagnostics.push(ClaimFailure::Undecided(ClaimCause::MissingInput)
                                .diagnostic(format!("the declared state `{state}` does not establish membership in `{set}`"))
                                .with_primary_label(span,cone.describe("state")));
                        }
                    }
                    _ => self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            "membership requires a state and a set of states",
                        )
                        .with_primary_label(span, "expected State ∈ States"),
                    ),
                }
            }
            Claim::Irrep {
                target,
                label,
                point,
                group,
            } => {
                let name = written_text(target);
                match point {
                    Some(at) => self.little_irrep_claim(&name, label, at, group, span),
                    None => self.irrep_claim(&name, label, group, span),
                }
            }
            Claim::Node { target, value, .. } => {
                if let Some(ClaimKind::Node { locus, .. }) = kinds.first() {
                    let locus = locus.clone();
                    self.node_claim(&defined_name(target), &value.term, &locus, span);
                }
            }
            Claim::Property { targets, .. } => {
                let mut props = Vec::new();
                for kind in &kinds {
                    match kind {
                        ClaimKind::Conserves { target, charges } => self.deferred_conserves.push((
                            SmolStr::new(target.to_string()),
                            charges.clone(),
                            span,
                        )),
                        ClaimKind::Property { properties, .. } => props = properties.clone(),
                        _ => {}
                    }
                }
                for property in &props {
                    if let Property::Unknown(word) = property {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!("`{word}` is not a property that can be claimed"),
                            )
                            .with_primary_label(span, "unknown property")
                            .with_help(
                                "the properties are Hermitian, anti-Hermitian, Hamiltonian, local, \
                                 exact, unitary, projector, G-injective, allowed, forbidden, \
                                 `invariant under 𝒢`, `depth n unitary` and `conserves Q`",
                            ),
                        );
                    }
                }
                let verdict = props.iter().find_map(|p| match p {
                    Property::Allowed => Some(false),
                    Property::Forbidden => Some(true),
                    _ => None,
                });
                for target in targets {
                    let name = written_text(target);
                    if let Some(wants_zero) = verdict
                        && self.tensor_claim((&target.term, &name), None, wants_zero, span)
                    {
                        continue;
                    }
                    self.property_claim(target, &name, &props, span);
                }
            }
            Claim::Relation { lhs, rhs, .. } => {
                if let Some(ClaimKind::Equation { approx, exprs, .. }) = kinds.first_mut() {
                    let approx = *approx;
                    let (lhs_text, rhs_text) = (written_text(lhs), written_text(rhs));
                    let subtracted =
                        (rhs.term.integer() != Some(0)).then_some((&rhs.term, rhs_text.as_str()));
                    if !approx && self.tensor_claim((&lhs.term, &lhs_text), subtracted, true, span)
                    {
                        kinds = vec![ClaimKind::Vanishing {
                            lhs: lhs.term.clone(),
                            rhs: rhs.term.clone(),
                        }];
                    } else if let (Some(lhs_node), Some(rhs_node)) = (&lhs.node, &rhs.node) {
                        let lhs_id = self.elaborate_expr(lhs_node);
                        let rhs_id = self.elaborate_expr(rhs_node);
                        self.check_claim_equation(lhs_id, rhs_id, approx, span);
                        self.check_equation_indices(lhs_id, rhs_id, span);
                        *exprs = Some((lhs_id, rhs_id));
                    } else {
                        self.undecided_claim(span, "missing expression for a relation");
                    }
                } else {
                    self.undecided_claim(span, "cohomology relation outside a cohomology model");
                }
            }
            Claim::Conservation { target, charges } => {
                self.deferred_conserves
                    .push((written_text(target), charges.clone(), span));
            }
            Claim::Condensation {
                boundary,
                condensate,
                ..
            } => {
                // `T-Bdy` is a global rule: a condensate given by its anyons is checked
                // after every definition is elaborated.
                if let Term::Set(anyons) = &condensate.term
                    && let Some(ClaimKind::Condenses { place, .. }) = kinds.first()
                {
                    self.deferred_condenses.push(DeferredCondense {
                        boundary: written_text(boundary),
                        anyons: anyons.iter().map(|a| SmolStr::new(a.to_string())).collect(),
                        place: place.clone(),
                        span,
                    });
                } else {
                    self.undecided_claim(span, "condensation needs an explicit set of anyons");
                }
            }
            _ => self.undecided_claim(span, "no Hamiltonian checker for this model-specific claim"),
        }
        clauses.extend(kinds);
    }

    /// `H : Hermitian, local, invariant under 𝒢`: the properties of one target.
    pub(super) fn property_claim(
        &mut self,
        target: &ast::statement::Written,
        name: &SmolStr,
        props: &[Property],
        span: Span,
    ) {
        let subject = self.claim_subject(name, target.node.as_ref(), props);
        self.checked_property(name, subject, props, span);
    }

    pub(super) fn checked_property(
        &mut self,
        name: &SmolStr,
        subject: ClaimSubject,
        props: &[Property],
        span: Span,
    ) {
        let hamiltonian_ok = self.check_claim_property(name, subject, props, span);
        if let Some(sym) = props.iter().find_map(|p| match p {
            Property::InvariantUnder(group) => Some(group),
            _ => None,
        }) {
            // A verified group is recorded against the named operator, so that
            // `T-Select` uses it only for that operator's equilibrium state; a
            // bare expression is checked but names no state.
            match subject {
                ClaimSubject::Named => {
                    if let Some(group) = self.check_invariance(name, None, sym, span) {
                        self.verified_symmetries.push((name.clone(), group));
                    }
                }
                ClaimSubject::Expr(root) => {
                    self.check_invariance(name, Some(root), sym, span);
                }
                ClaimSubject::Undefined | ClaimSubject::Unchecked => {}
            }
        }
        // Only a named operator shown Hermitian becomes the model's Hamiltonian:
        // neither an undefined name, a bare expression, a scalar nor a refuted
        // claim displaces the one declared.
        if subject == ClaimSubject::Named
            && hamiltonian_ok
            && props
                .iter()
                .any(|p| matches!(p, Property::Hermitian | Property::Hamiltonian))
        {
            self.hamiltonian = Some(name.clone());
            self.deferred_ham.push((name.clone(), span));
        }
    }

    /// What a property claim is about. Only the properties checked here (`exact`,
    /// `Hermitian`, `local`, `invariant`) need the target resolved; a target that is not a
    /// declared name is then elaborated, and an undeclared name (`Missing`, `Missing₀`,
    /// `Missing_eff`), which as an expression would stand for a free real parameter, is
    /// told apart from an operator expression (`c_0`, `Σ_i S⁺_i`).
    pub(super) fn claim_subject(
        &mut self,
        target: &str,
        lhs_node: Option<&SyntaxNode>,
        props: &[Property],
    ) -> ClaimSubject {
        let checked = props.iter().any(|p| {
            matches!(
                p,
                Property::Exact
                    | Property::GInjective
                    | Property::DepthUnitary(_)
                    | Property::Allowed
                    | Property::Forbidden
                    | Property::AntiHermitian
                    | Property::Unitary
                    | Property::Projector
                    | Property::Hermitian
                    | Property::Hamiltonian
                    | Property::Local
                    | Property::InvariantUnder(_)
            )
        });
        let Some(lhs_node) = lhs_node.filter(|_| checked) else {
            return ClaimSubject::Unchecked;
        };
        // A defined name is claimed by its name, whether or not a type was inferred for it.
        // `B₀` is a subscripted name rather than a `NameRef`, but is as much a name.
        if self.module.types.named_types.contains_key(target)
            || self.define_exprs.contains_key(target)
        {
            return ClaimSubject::Named;
        }
        // A bare name that is neither defined nor declared, nor the imaginary unit, is
        // undefined; a declared one (`i`, a coupling) is elaborated as the expression it is.
        if lhs_node.kind() == SyntaxKind::NameRef
            && self.module.symbols.get(target).is_none()
            && !self.is_imaginary_unit(target)
        {
            return ClaimSubject::Undefined;
        }
        let id = self.elaborate_expr(lhs_node);
        match &self.module.exprs[id] {
            Expr::ScalarRef(name)
                if !self.module.symbols.get(name).is_some() && !self.is_imaginary_unit(name) =>
            {
                ClaimSubject::Undefined
            }
            _ => ClaimSubject::Expr(id),
        }
    }

    /// Check the claimed `exact`, `Hermitian` and `local` of a named operator by its
    /// definition's type, and of an expression target (`Σ_i i Sᶻ_i`) by the type and
    /// normal form of the expression itself. An undefined name is reported as E0101.
    /// Returns whether the target was shown a Hermitian, fermion-parity-even and
    /// charge-neutral operator, the conditions on a model Hamiltonian.
    pub(super) fn check_claim_property(
        &mut self,
        target: &str,
        subject: ClaimSubject,
        props: &[Property],
        span: Span,
    ) -> bool {
        let (typed, body) = match subject {
            ClaimSubject::Unchecked => return false,
            ClaimSubject::Undefined => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{target}` is not defined, so it has no properties to claim"),
                    )
                    .with_primary_label(span, "undefined name"),
                );
                return false;
            }
            ClaimSubject::Named => (
                self.module.types.named_types.get(target).cloned(),
                self.define_exprs.get(target).copied(),
            ),
            ClaimSubject::Expr(id) => (self.module.types.get_expr(id).cloned(), Some(id)),
        };
        let wants_exact = props.contains(&Property::Exact);
        let hamiltonian = props.contains(&Property::Hamiltonian);
        let wants_herm = hamiltonian || props.contains(&Property::Hermitian);
        let wants_local = props.contains(&Property::Local);
        for property in props {
            use weyl_canonical::OperatorAlgebra;
            let valid = match property {
                Property::Unitary | Property::Projector | Property::AntiHermitian => {
                    let poly = body.and_then(|id| self.pauli_normalize(id));
                    match (property, poly) {
                        (Property::Unitary, Some(p)) => super::pauli::bounded_mul(&p.adjoint(), &p)
                            .map(|product| product == super::pauli::PauliPolynomial::identity()),
                        (Property::Projector, Some(p)) => super::pauli::bounded_mul(&p, &p)
                            .map(|product| product == *p && p.adjoint() == *p),
                        (Property::AntiHermitian, Some(p)) => Some(p.adjoint() == p.neg()),
                        (Property::AntiHermitian, None)
                            if typed
                                .as_ref()
                                .and_then(|t| t.ty.op_in(&self.module.interner))
                                .is_some_and(|op| op.herm == weyl_types::Herm::AntiHerm) =>
                        {
                            Some(true)
                        }
                        _ => None,
                    }
                }
                Property::GInjective
                | Property::DepthUnitary(_)
                | Property::Allowed
                | Property::Forbidden => None,
                _ => continue,
            };
            match valid {
                Some(true) => {}
                Some(false) => self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0341,
                        format!("the normal form of `{target}` refutes {property:?}"),
                    )
                    .with_primary_label(span, "false property"),
                ),
                None => self.undecided_claim(
                    span,
                    format!("could not establish {property:?} for `{target}`"),
                ),
            }
        }
        let Some(mut typed) = typed else {
            // An expression no type was inferred for: the claim is undecided, and an
            // undecided claim is not accepted.
            if wants_exact || wants_herm || wants_local {
                let help = if matches!(subject, ClaimSubject::Named) {
                    "fix the errors in its definition, from which its type is inferred"
                } else {
                    "define the operator and claim the property of its name"
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{target}` has no inferred type, so its properties are not decided"
                        ),
                    )
                    .with_primary_label(span, "claim not decided")
                    .with_help(help),
                );
            }
            return false;
        };
        if wants_exact && !typed.err.is_exact() {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "`{target}` carries {} and cannot be claimed exact",
                        typed.err
                    ),
                )
                .with_primary_label(span, "error grades are inferred"),
            );
        }
        if wants_herm || wants_local {
            // A definition's type is refined by its normal form when it is elaborated
            // (overlapping-support clause of T-Mul); an expression target is refined here.
            if let ClaimSubject::Expr(id) = subject
                && typed.ty.is_op()
                && let Some(class) = self.mode_class(id, true, &[])
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    class.herm,
                    class.grade,
                );
            }
            if let Some(body) = body
                && typed.ty.is_op()
                && let Some(poly) = self.pauli_normalize(body)
            {
                typed = weyl_types::refine_herm_grade(
                    &mut self.module.interner,
                    &typed,
                    weyl_types::herm_of(poly.as_ref()),
                    Some(weyl_canonical::Grade::Even),
                );
            }
            let def_span = self.define_spans.get(target).copied();
            let operator = typed.ty.op_in(&self.module.interner);
            let parity_even = operator.is_some_and(|op| op.reps.parity.is_even());
            let hermitian = operator.is_some_and(|op| op.herm == weyl_types::Herm::Herm);
            let locality = operator
                .filter(|_| wants_local)
                .map(|op| (4, self.support_diameter(&op.supp, body)));
            let properties = check_operator_properties(
                &self.module.interner,
                target,
                &typed,
                weyl_types::OperatorClaim {
                    hermitian: wants_herm,
                    hamiltonian,
                    locality,
                },
                span,
                def_span,
            );
            let hermitian = hermitian && properties.is_ok();
            if let Err(diags) = properties {
                self.diagnostics.extend(diags);
            }
            // A ℤ_N-charged term is the parafermion analogue of odd fermion parity, and is
            // refused for the same reason under either claim: a charged operator fails to
            // commute with charged operators arbitrarily far away, so it is not local.
            if !parity_even {
                return false;
            }
            if let Some(body) = body {
                let (message, label) = match self.mode_charge(body) {
                    fermi::ModeCharge::Neutral => return hermitian,
                    _ if !wants_local && !hamiltonian => return false,
                    fermi::ModeCharge::Charged(n) => (
                        format!("`{target}` contains a ℤ_{n}-charged term"),
                        format!("nonzero ℤ_{n} charge"),
                    ),
                    fermi::ModeCharge::Undecided(n) => (
                        format!("`{target}` cannot be shown ℤ_{n}-neutral in every site order"),
                        format!("ℤ_{n} charge undecided"),
                    ),
                };
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0305, message)
                        .with_primary_label(span, label)
                        .with_help(
                            "a Hamiltonian and a local operator are both ℤ_N-neutral: a \
                             charged operator fails to commute with charged operators \
                             arbitrarily far away",
                        ),
                );
                return false;
            }
            return hermitian;
        }
        false
    }

    /// Both sides of an equation carry the same strict indices (`T-Idx-Add`).
    pub(super) fn check_equation_indices(&mut self, lhs: ExprId, rhs: ExprId, span: Span) {
        if matches!(self.module.exprs[rhs], Expr::Number(0)) {
            return;
        }
        let (sl, sr) = (self.strict_of(lhs), self.strict_of(rhs));
        if let Err(d) = weyl_types::check_strict_add(&self.units, &sl, &sr, span) {
            self.diagnostics.push(d);
        }
    }

    pub(super) fn check_claim_equation(
        &mut self,
        lhs: ExprId,
        rhs: ExprId,
        approx: bool,
        span: Span,
    ) {
        if approx {
            if let (Some(l), Some(r)) = (self.pauli_normalize(lhs), self.pauli_normalize(rhs))
                && [lhs, rhs].into_iter().all(|id| {
                    self.module
                        .types
                        .get_expr(id)
                        .is_some_and(|t| t.err.is_exact())
                })
            {
                if l != r {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0341,
                            "different exact values have zero uncertainty",
                        )
                        .with_primary_label(span, "approximate relation refuted"),
                    );
                }
            } else {
                self.undecided_claim(
                    span,
                    "approximate relation requires a certified uncertainty comparison",
                );
            }
        } else {
            // Exact equality `=` forbids non-Exact values (E0330), which then leave
            // nothing for a normal form to decide.
            let mut inexact = false;
            for eid in [lhs, rhs] {
                if let Some(t) = self.module.types.get_expr(eid)
                    && !t.err.is_exact()
                {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0330,
                            "uncertain or truncated value used where an exact value is required",
                        )
                        .with_primary_label(span, format!("value carries error grade {}", t.err))
                        .with_help("write `claim ... ≈ ... within 3σ` for approximate comparisons"),
                    );
                    inexact = true;
                }
            }
            if inexact {
                return;
            }

            if self.check_band_equation(lhs, rhs, span) {
                return;
            }
            // ClaimEq uses the complete set of operator definitions.
            self.deferred_equations.push((lhs, rhs, span));
        }
    }

    pub(super) fn check_numeric_bracket_claim(&mut self, lhs: ExprId, n: i64, span: Span) {
        let BracketJudgment::Typed { anti, zero, value } = &self.brackets[&lhs] else {
            return;
        };
        let decision = if n == 0 { *zero } else { value.equals(n) };
        let Err(failure) = decision else { return };
        let kind = if *anti {
            "anticommutator"
        } else {
            "commutator"
        };
        let diagnostic = match failure {
            ClaimFailure::Refuted(DiagCode::E0306) => failure
                .diagnostic("a commutator of two fermion-odd operators is claimed to vanish")
                .with_primary_label(span, "fermion modes anticommute")
                .with_help("claim the anticommutator instead: `[c_i, c_j]₊ = 0`"),
            ClaimFailure::Refuted(_) => failure
                .diagnostic(format!("the {kind} differs from {n}"))
                .with_primary_label(span, format!("{kind} differs from the claim")),
            ClaimFailure::Undecided(cause) => {
                let reason = match cause {
                    ClaimCause::ExchangePhase => "the exchange phases are not uniform",
                    ClaimCause::SiteOrder => "the relative site orders may not be realizable",
                    ClaimCause::MissingInput => "an operand has no inferred type",
                    _ => "no exact normal form is available",
                };
                failure
                    .diagnostic(format!("{kind} not decided: {reason}"))
                    .with_primary_label(span, "bracket not decided")
            }
        };
        self.diagnostics.push(diagnostic.with_reasoning(
            "T-Comm",
            Some(span),
            format!("compare the {kind} with {n}"),
        ));
    }

    pub(super) fn pcut_term(&self, term: &crate::query::HamTerm) -> Option<PcutTermInfo<ExprId>> {
        let operand = term.body;
        let op_ty = self.expr_op_ty_id(operand)?;
        let non_integer = term
            .coeffs
            .iter()
            .map(|c| self.classify_pcut_scalar(c))
            .find(|(integer, _)| !*integer);
        let (coeff_is_integer, coeff_desc) = if !term.recip_coeffs.is_empty() {
            (false, SmolStr::new("reciprocal"))
        } else {
            non_integer.unwrap_or((true, SmolStr::new("1")))
        };
        Some(PcutTermInfo {
            placements: term.domain.as_ref().and_then(|_| {
                if self.geom.bulk_orbit() {
                    return crate::query::transition_templates(&self.module, term)
                        .placements
                        .into_iter()
                        .map(|(_, grade)| {
                            let g = grade?;
                            let Some((_, label)) = g.factors.keys().next() else {
                                return Some((0, g));
                            };
                            let binder = SmolStr::new(crate::lattice::site_of_label(label));
                            let normalized = crate::query::relabel(
                                &weyl_types::GradeSet::Single(g),
                                &binder,
                                &SmolStr::default(),
                            );
                            Some((0, normalized.as_single()?.clone()))
                        })
                        .collect();
                }
                let rows = crate::query::term_instances(&self.module, &self.catalog, term).ok()?;
                rows.into_iter()
                    .map(|(y, set)| Some((y, set.as_single()?.clone())))
                    .collect()
            }),
            planar: !self.geom.chain
                && (!self.geom.open_y() || matches!(term.domain, Some(DomainExpr::Bonds { .. }))),
            operand,
            name: term.name.clone(),
            op_ty,
            coeff_is_integer,
            coeff_desc,
            span: self
                .module
                .spans
                .exprs
                .get(&operand)
                .copied()
                .unwrap_or(Span::dummy()),
        })
    }

    pub(super) fn classify_pcut_scalar(&self, scalar: &ScalarExpr) -> (bool, SmolStr) {
        match scalar {
            ScalarExpr::Int(n) => (true, SmolStr::new(n.to_string())),
            ScalarExpr::Neg(inner) => self.classify_pcut_scalar(inner),
            ScalarExpr::Var(name) => {
                if let Some(sym) = self.module.symbols.get(name) {
                    if sym.is_integer_param {
                        (true, name.clone())
                    } else if sym.is_real_param || sym.is_small_param {
                        (false, SmolStr::new(format!("{name} (continuous real)")))
                    } else {
                        (true, name.clone())
                    }
                } else {
                    (false, name.clone())
                }
            }
            ScalarExpr::ImagUnit => (false, SmolStr::new("i")),
            ScalarExpr::Expr(_) => (false, SmolStr::new("<expr>")),
        }
    }

    pub(super) fn expr_op_ty_id(&self, expr_id: ExprId) -> Option<OpTyId> {
        self.module.types.get_expr(expr_id)?.ty.as_op()
    }

    pub(super) fn short_term_label(&self, expr_id: ExprId) -> SmolStr {
        match &self.module.exprs[expr_id] {
            Expr::Sum { body, .. } => self.short_term_label(*body),
            Expr::Ref { name, .. } => name.clone(),
            Expr::Gen {
                generator,
                comp,
                site,
            } => SmolStr::new(format!("{generator}^{comp}_{{{}}}", site.display_str())),
            _ => SmolStr::new("term"),
        }
    }

    /// The label of the one-variable slice of `source`'s multivariate table at `at`: the
    /// table's total-order truncation with every small parameter fixed at zero substituted
    /// formally, and a truncation source for each one fixed at a nonzero value, whose
    /// missing orders the slice cannot see. Checks that every name is an integer parameter
    /// at a positive integer or at `∞` (the exact large-parameter limit of its family), or a
    /// small parameter of the table other than `var` at an exact value.
    pub(super) fn estimate_point_err(
        &self,
        source: &str,
        var: &str,
        at: &[(SmolStr, crate::hir::PointValue)],
    ) -> Result<Err, String> {
        // The expansion of `source` itself, else the one multivariate expansion of the
        // program that derived observables such as `Δ ≔ ω(0)` of `H_eff` come from.
        let own = self.module.items.iter().find_map(|(_, item)| match item {
            Item::Expand(e) if e.name == source => Some(e.alt_trunc.clone()),
            _ => None,
        });
        let multi = own.unwrap_or_else(|| {
            let mut all = self.module.items.iter().filter_map(|(_, item)| match item {
                Item::Expand(e) => e.alt_trunc.clone(),
                _ => None,
            });
            match (all.next(), all.next()) {
                (Some(only), None) => Some(only),
                _ => None,
            }
        });
        let Some(multi) = multi else {
            return Err(format!(
                "`{source}` has no multivariate expansion to take a slice of; \
                 an `at` clause needs one expansion with a total-order truncation in several variables"
            ));
        };
        let order = multi.minimum_degree().unwrap_or(0);
        let mut fixed = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (name, value) in at {
            if !seen.insert(name.clone()) {
                return Err(format!("`{name}` is fixed twice"));
            }
            if name == var {
                return Err(format!(
                    "`{name}` is the extrapolation variable; it cannot be fixed"
                ));
            }
            let sym = self.module.symbols.get(name);
            if sym.is_some_and(|s| s.is_integer_param) {
                let Some(value) = value.exact() else {
                    continue;
                };
                if !value.is_integer() || *value <= Rational::zero() {
                    return Err(format!(
                        "`{name}` is a positive integer parameter, got {value}"
                    ));
                }
            } else if sym.is_some_and(|s| s.is_small_param) {
                let Some(value) = value.exact() else {
                    return Err(format!(
                        "`{name}` is a small parameter; only an integer parameter can be taken to `∞`"
                    ));
                };
                if multi.vars.index_of(name).is_none() {
                    return Err(format!(
                        "`{name}` is not a variable of the multivariate expansion of `{source}`"
                    ));
                }
                if !value.is_zero() {
                    fixed.push(name.as_str());
                }
            } else {
                return Err(format!(
                    "`{name}` is neither a positive integer parameter nor a small parameter"
                ));
            }
        }
        if multi.vars.index_of(var).is_none() {
            return Err(format!(
                "`{var}` is not a variable of the multivariate expansion of `{source}`"
            ));
        }
        Ok(Err::sliced_total(Some(var), &fixed, order))
    }
}
