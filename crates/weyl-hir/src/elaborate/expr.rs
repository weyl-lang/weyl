use super::*;

fn coefficient_known(trunc: &weyl_types::Trunc, vars: &[SmolStr], powers: &[u32]) -> bool {
    if powers.len() != vars.len() || vars.len() != trunc.vars.len() {
        return false;
    }
    let mut mono = weyl_types::ExponentVector::zero(vars.len());
    for (var, &power) in vars.iter().zip(powers) {
        let Some(i) = trunc.vars.index_of(var) else {
            return false;
        };
        mono.0[i] = power;
    }
    !trunc.contains(&mono)
}

impl Elaborator {
    pub(super) fn elaborate_expr(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        if let Some(expr) = self.native.plan.expressions.get(&span).cloned() {
            return self.elaborate_native(&expr, span);
        }
        match node.kind() {
            SyntaxKind::CombinatorExpr => self.elaborate_model_morphism(node),
            SyntaxKind::NumberLit => {
                let raw = node.trimmed_text();
                if let Ok(n) = raw.parse::<i64>() {
                    let id = self.alloc_expr(Expr::Number(n), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    id
                } else if let Some((num, den)) = term::term(node).decimal() {
                    let num_id = self.alloc_expr(Expr::Number(num), span);
                    self.module
                        .types
                        .set_expr(num_id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    let den_id = self.alloc_expr(Expr::Number(den), span);
                    self.module
                        .types
                        .set_expr(den_id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                    let id = self.alloc_expr(Expr::Div(num_id, den_id), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                    id
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("numeric literal `{raw}` is out of range or unsupported"),
                        )
                        .with_primary_label(span, "invalid numeric literal"),
                    );
                    let id = self.alloc_expr(Expr::Written(Term::Number(SmolStr::new(raw))), span);
                    self.module
                        .types
                        .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                    id
                }
            }
            SyntaxKind::NameRef => {
                let name = SmolStr::new(node.trimmed_text());
                // A bare field name is its generator at the default site.
                if self.is_site_field(&name) {
                    let elems = [SyntaxElement::Node(node.clone())];
                    return self.elaborate_postfix_head(&elems, name.to_string(), span);
                }
                self.elaborate_name_ref(name, SmallVec::new(), span)
            }
            SyntaxKind::PostfixAtom => self.elaborate_postfix_atom(node),
            SyntaxKind::ParenExpr => {
                let inner_nodes: Vec<SyntaxNode> = node.children();
                if let Some(first) = inner_nodes.first() {
                    self.elaborate_expr(first)
                } else {
                    self.alloc_expr(Expr::Number(0), span)
                }
            }
            SyntaxKind::UnaryExpr => {
                let sig = node.significant_children();
                let is_neg = matches!(
                    sig.first(),
                    Some(SyntaxElement::Token(t)) if t.kind() == TokenKind::Minus
                );
                let operand = sig
                    .iter()
                    .find_map(|e| e.as_node().cloned())
                    .map(|n| self.elaborate_expr(&n))
                    .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
                if !is_neg {
                    return operand;
                }
                self.checked_neg(operand, span)
            }
            SyntaxKind::BinaryExpr => {
                let sig = node.significant_children();
                let (Some(lhs_node), Some(op_tok), Some(rhs_node)) = (
                    sig.first().and_then(|e| e.as_node()),
                    sig.get(1).and_then(|e| e.as_token()),
                    sig.get(2).and_then(|e| e.as_node()),
                ) else {
                    return self
                        .alloc_expr(Expr::Written(weyl_syntax::ast::term::term(node)), span);
                };
                let lhs = self.elaborate_expr(lhs_node);
                let rhs = self.elaborate_expr(rhs_node);
                let lhs_ty = self.module.types.get_expr(lhs).cloned();
                let rhs_ty = self.module.types.get_expr(rhs).cloned();

                match op_tok.kind() {
                    TokenKind::Plus | TokenKind::Minus => {
                        self.checked_add(lhs, rhs, op_tok.kind() == TokenKind::Minus, span)
                    }
                    TokenKind::Slash => {
                        let id = self.alloc_expr(Expr::Div(lhs, rhs), span);
                        if is_literal_zero(&self.module.exprs, rhs) {
                            self.diagnostics.push(
                                Diagnostic::error(DiagCode::E0530, "division by literal zero")
                                    .with_primary_label(span, "divisor is 0"),
                            );
                        }
                        if let Some(lt) = lhs_ty {
                            let typed = if let Some(rt) = &rhs_ty {
                                if let Err(d) = weyl_types::check_div_operand(rt, span) {
                                    self.diagnostics.push(d);
                                }
                                let l_val = self.expr_valuation(lhs, &lt);
                                let r_val = self.expr_valuation(rhs, rt);
                                let l_info = if lt.ty.is_zero() && lt.err.is_exact() {
                                    ValueInfo::exact_zero()
                                } else {
                                    ValueInfo::with_err(lt.err.clone(), l_val.clone())
                                };
                                let r_info = ValueInfo::with_err(rt.err.clone(), r_val.clone());
                                let err = weyl_types::div_err(&l_info, &r_info);

                                match (&lt.ty, &rt.ty) {
                                    (Ty::Scalar(a), Ty::Scalar(b)) => {
                                        Typed::new(Ty::Scalar(promote_scalar(*a, *b)), err)
                                    }
                                    (_, Ty::Scalar(st) | Ty::Series { base: st, .. })
                                        if lt.ty.is_op() =>
                                    {
                                        let sclass = self.scalar_class(rhs, *st);
                                        let mut scaled = synth_scale(
                                            &mut self.module.interner,
                                            sclass,
                                            &r_info,
                                            &lt,
                                        );
                                        scaled.err = err;
                                        let inv_strict = self.strict_of(rhs).inv();
                                        let mut mul_diags = Vec::new();
                                        let scaled = self.with_strict(&scaled, |s| {
                                            strict::strict_mul(&inv_strict, s, span, &mut mul_diags)
                                        });
                                        self.diagnostics.extend(mul_diags);
                                        scaled
                                    }
                                    _ if rt.ty.is_op() => {
                                        let is_scalar_comm = !lt.ty.is_op()
                                            && matches!(self.module.exprs[rhs], Expr::Comm { .. })
                                            && get_op_ty(&self.module, rhs).is_some_and(|op| {
                                                matches!(&op.reps.pauli, weyl_types::GradeSet::Single(g) if g.factors.is_empty())
                                            });
                                        if is_scalar_comm {
                                            Typed::new(lt.ty, err)
                                        } else {
                                            self.diagnostics.push(
                                                Diagnostic::error(
                                                    DiagCode::E0530,
                                                    "cannot divide by an operator; division requires a scalar or series denominator",
                                                )
                                                .with_primary_label(span, "operator denominator"),
                                            );
                                            if lt.ty.is_op() {
                                                let mut combined = self.combine_mul_with_val(
                                                    &lt, l_val, rt, r_val, span,
                                                );
                                                if let Some(op_id) = combined.ty.as_op() {
                                                    let mut op =
                                                        self.module.interner.get_op(op_id).clone();
                                                    op.herm = weyl_types::Herm::Gen;
                                                    combined.ty =
                                                        Ty::op(self.module.interner.intern_op(op));
                                                }
                                                combined.err = err;
                                                combined
                                            } else {
                                                Typed::new(lt.ty, err)
                                            }
                                        }
                                    }
                                    _ => Typed::new(lt.ty, err),
                                }
                            } else {
                                lt
                            };
                            self.module.types.set_expr(id, typed);
                        }
                        id
                    }
                    TokenKind::Star | TokenKind::Cdot => {
                        let id = self.alloc_expr(Expr::Mul(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let l_val = self.expr_valuation(lhs, &lt);
                            let r_val = self.expr_valuation(rhs, &rt);
                            let res = match (&lt.ty, &rt.ty) {
                                (Ty::Scalar(_), _) if rt.ty.is_op() => {
                                    self.scale_op(lhs, &lt, l_val, &rt, r_val, span)
                                }
                                (_, Ty::Scalar(_)) if lt.ty.is_op() => {
                                    self.scale_op(rhs, &rt, r_val, &lt, l_val, span)
                                }
                                _ => self.combine_mul_with_val(&lt, l_val, &rt, r_val, span),
                            };
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                    TokenKind::Act => {
                        let sym = SmolStr::new(lhs_node.trimmed_text());
                        let id = self.alloc_expr(Expr::Act { sym, on: rhs }, span);
                        if let Some(rt) = rhs_ty {
                            self.module.types.set_expr(id, rt);
                        }
                        id
                    }
                    _ => {
                        let id = self.alloc_expr(Expr::Mul(lhs, rhs), span);
                        if let (Some(lt), Some(rt)) = (lhs_ty, rhs_ty) {
                            let res = self.combine_mul(&lt, &rt, span);
                            self.module.types.set_expr(id, res);
                        }
                        id
                    }
                }
            }
            SyntaxKind::SumExpr | SyntaxKind::ProdExpr => self.elaborate_big_op(node),
            SyntaxKind::JuxtaposeExpr => self.elaborate_juxtapose(node),
            SyntaxKind::CommExpr => self.elaborate_comm(node),
            SyntaxKind::BraketExpr => self.elaborate_braket(node),
            _ => self.alloc_expr(Expr::Written(weyl_syntax::ast::term::term(node)), span),
        }
    }

    /// Pass 2 disambiguation of `PostfixAtom`:
    /// - Generator with component & site (`σˣ_l`, `σᶻ_{d_i}`, `σᶻ_{d_{i+1}}`) -> `Expr::Gen`
    /// - Small parameter with numeric superscript (`x¹⁵`, `x²`) -> `Expr::Pow`
    /// - Named symbol (`H₀`, `H_eff`, `κ₁`, `κ₂`, `E_bulk`) -> `Expr::Ref` / `Expr::ScalarRef`
    /// - Indexed operator family (`A_v`, `B_p`, `P_i`) -> `Expr::Ref { indices }`
    ///
    /// Integer powers and daggers that close the atom (`Sˣ_1 ^ 2`, `H₀²`, `χ_1 ^ 2 ^ 2`)
    /// apply in order to the operator named before them, unless the whole atom is a
    /// declared name.
    pub(super) fn elaborate_postfix_atom(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let elems = node.significant_children();
        if let Some(SyntaxElement::Node(paren)) = elems.first()
            && paren.kind() == SyntaxKind::ParenExpr
        {
            return self.elaborate_paren_postfix(node, paren, span);
        }
        let full_name = undaggered_name(&elems);
        if self.module.symbols.get(&full_name).is_some() {
            return self.elaborate_postfix_head(&elems, full_name, span);
        }
        // Strip trailing powers one at a time, stopping at the longest declared
        // prefix: with `A²` declared, `A² ^ 3` is `(A²)³`, not `A⁶`.
        let prefix_name = |cut: usize| undaggered_name(&elems[..cut]);
        let mut cut = elems.len();
        while cut > 1 && Self::is_power_script(&elems[cut - 1]) {
            cut -= 1;
            if self.module.symbols.get(&prefix_name(cut)).is_some() {
                break;
            }
        }
        if cut == elems.len() {
            return self.elaborate_postfix_head(&elems, full_name, span);
        }
        let id = self.elaborate_postfix_head(&elems[..cut], prefix_name(cut), span);
        self.apply_scripts(&elems[cut..], id, span)
    }

    /// A script that is an integer power or a dagger.
    pub(super) fn is_power_script(elem: &SyntaxElement) -> bool {
        match elem {
            SyntaxElement::Token(t) => t.kind() == TokenKind::Dagger,
            SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                let word = script_word(&term::script(n));
                word == "†" || word.parse::<i32>().is_ok()
            }
            SyntaxElement::Node(_) => false,
        }
    }

    /// The atom named by `elems` (no trailing powers split off), as `full_name`.
    pub(super) fn elaborate_postfix_head(
        &mut self,
        elems: &[SyntaxElement],
        full_name: String,
        span: Span,
    ) -> ExprId {
        // Extract base name, superscripts, subscripts, dagger
        let mut base = String::new();
        let mut sups: Vec<String> = Vec::new();
        let mut subs: Vec<Vec<Term>> = Vec::new();
        let mut has_dagger = false;

        for elem in elems.iter().cloned() {
            match elem {
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::NameRef => {
                    base = n.trimmed_text();
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::NumberLit => {
                    base = n.trimmed_text();
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                    match script_word(&term::script(&n)) {
                        // Each dagger adjoins once more: `χ^{†}^{†}` is `χ`.
                        sup if sup == "†" => has_dagger = !has_dagger,
                        sup => sups.push(sup),
                    }
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SubscriptArg => {
                    subs.push(term::script(&n));
                }
                SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => {
                    has_dagger = !has_dagger;
                }
                _ => {}
            }
        }

        let base_sym = self.module.symbols.get(&base).cloned();

        // 1. Indexed operator family (`A_v`, `B_p`, `P_i`) takes priority over full-name alias
        if base_sym.as_ref().is_some_and(|s| s.is_indexed_family) && !subs.is_empty() {
            let mut indices = SmallVec::new();
            for entries in &subs {
                let site = site_of(entries);
                self.note_index_use(&site);
                indices.push(site);
            }
            let mut id = self.elaborate_name_ref(SmolStr::new(&base), indices, span);
            if has_dagger {
                id = self.wrap_adjoint(id, span);
            }
            if let Some(exp) = self.script_power(&sups, &full_name, span) {
                id = self.wrap_pow(id, exp, span);
            }
            return id;
        }

        // 2. Check if the exact full name is a known symbol (e.g. `H₀`, `H_eff`, `κ₁`, `E_bulk`, `e₀`)
        // Its superscripts are part of the name. A field's own name is its generator.
        if self.module.symbols.get(&full_name).is_some() && !self.is_site_field(&full_name) {
            let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
            return if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
        }

        if let Some(info) = &base_sym
            && matches!(info.kind, Kind::Covariant | Kind::State | Kind::Theory)
        {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("no component or power rule is defined for `{full_name}`"),
                )
                .with_primary_label(span, "invalid use of a context carrier"),
            );
            return self.elaborate_name_ref(base.into(), SmallVec::new(), span);
        }

        // 3a. A mode on one site: fermion `c_i` / `c†_i`, boson `a_i`, Majorana `γ_i`,
        // parafermion `χ_i` (a superscript is a power), spin `Sᶻ_i`, `S⁺_i` (a superscript
        // is the component, a second one a power).
        if subs.len() > 1 && self.is_site_field(&base) {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0201,
                    format!("`{full_name}` takes one site subscript, not {}", subs.len()),
                )
                .with_primary_label(span, "a generator acts on one site")
                .with_help("write the site as one subscript, e.g. `σᶻ_{d_i}`"),
            );
        }
        if let Some(species) = self.species_of(base.as_str()) {
            let Some((spec, power)) = species.resolve(self.module.spaces.get(base.as_str()), &sups)
            else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("unknown generator component on `{base}`"),
                    )
                    .with_primary_label(span, "use a component of the declared algebra"),
                );
                return self.elaborate_name_ref(base.into(), SmallVec::new(), span);
            };
            let comp = spec.component.as_str();
            // An explicit power is an integer, never ignored.
            let power = self.script_power(&power, &full_name, span);
            let site = subs
                .first()
                .cloned()
                .unwrap_or_else(|| vec![Term::Name("i".into())]);
            let site_expr = if self.indexed_fermions.contains_key(base.as_str()) {
                SiteExpr::Var(SmolStr::new(spelled_list(&site)))
            } else {
                site_of(&site)
            };
            let split = self.indexed_fermions.get(base.as_str()).and_then(|field| {
                field
                    .split(&site, |v| self.bound_indices.iter().any(|b| b == v))
                    .map(|(k, label)| (SmolStr::new(affine_origin(&k)), label))
            });
            if let Some((k, label)) = split {
                self.note_index_use(&SiteExpr::Var(k));
                if let ModeLabel::Var(v) = label {
                    self.note_index_use(&SiteExpr::Var(v));
                }
            } else {
                self.note_index_use(&site_expr);
            }
            let (offset, label) = site_expr_to_cell_site(&site_expr);
            let id = self.alloc_expr(
                Expr::Gen {
                    generator: SmolStr::new(&base),
                    comp: CompIdx::Named(SmolStr::new(comp)),
                    site: site_expr,
                },
                span,
            );
            let typed = weyl_types::synth_mode_gen(
                &mut self.module.interner,
                AlgId(0),
                spec.reps,
                offset,
                label,
                crate::lattice::BULK,
            );
            let typed = weyl_types::refine_herm_grade(
                &mut self.module.interner,
                &typed,
                spec.herm,
                Some(spec.grade),
            );
            // 𝒯 maps S⁺ to −S⁻: a ladder component has no 𝒯 parity of its own.
            let typed = match (spec.vector_component, self.component_strict(&base)) {
                (true, Some(mut strict)) => {
                    if spec.axis.is_none() {
                        strict.t_parity = None;
                    }
                    self.with_strict(&typed, |_| strict)
                }
                _ => typed,
            };
            self.module.types.set_expr(id, typed);
            let mut id = if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
            if let Some(exp) = power {
                let exp = spec
                    .period
                    .and_then(|n| i32::try_from(n).ok())
                    .map_or(exp, |n| exp.rem_euclid(n));
                id = self.wrap_pow(id, exp, span);
            }
            return id;
        }

        // 3. Generator with component superscript + site subscript (`σˣ_l`, `σᶻ_{d_i}`, `σᶻ_{d_{i+1}}`)
        if base_sym.as_ref().is_some_and(|s| s.is_generator) {
            use weyl_types::AlgebraFamily as _;
            let family = weyl_types::AlgebraKind::Pauli;
            let component = sups.first().map(String::as_str);
            let axis = match component.map(|c| family.generator(c).and_then(|g| g.axis)) {
                None => PauliAxis::Z,
                Some(Some(axis)) => axis,
                Some(None) => {
                    let other = component.unwrap_or_default();
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("unknown Pauli component `{other}` on generator `{base}`"),
                        )
                        .with_primary_label(
                            span,
                            format!("expected {}", family.components().join(", ")),
                        ),
                    );
                    PauliAxis::Z
                }
            };
            let site_expr = subs
                .first()
                .map_or_else(|| SiteExpr::Var("l".into()), |entries| site_of(entries));
            let id = self.checked_pauli(base, axis, site_expr, span);
            let id = if has_dagger {
                self.wrap_adjoint(id, span)
            } else {
                id
            };
            // Superscripts after the axis are powers.
            let power = self.script_power(sups.get(1..).unwrap_or_default(), &full_name, span);
            return match power {
                Some(exp) => self.wrap_pow(id, exp, span),
                None => id,
            };
        }

        // 4. Power of a numeric literal, scalar, small parameter (`2³`, `x¹⁵`, `x²`), or Pauli operator (`A²`)
        if sups.first().is_some_and(|sup| sup.parse::<i32>().is_ok())
            && let Some(exp) = self.script_power(&sups, &full_name, span)
        {
            let base_id = if let Ok(n) = base.parse::<i64>() {
                let lit = self.alloc_expr(Expr::Number(n), span);
                self.module
                    .types
                    .set_expr(lit, Typed::exact(Ty::Scalar(ScalarTy::Real)));
                lit
            } else {
                self.elaborate_name_ref(SmolStr::new(&base), SmallVec::new(), span)
            };
            return self.wrap_pow(base_id, exp, span);
        }

        // A bare numeric literal, whose powers were split off (`2 ^ 3`).
        if sups.is_empty()
            && subs.is_empty()
            && let Ok(n) = base.parse::<i64>()
        {
            let lit = self.alloc_expr(Expr::Number(n), span);
            self.module
                .types
                .set_expr(lit, Typed::exact(Ty::Scalar(ScalarTy::Real)));
            return lit;
        }
        // Fallback: treat full compact name as reference
        let id = self.elaborate_name_ref(SmolStr::new(full_name), SmallVec::new(), span);
        if has_dagger {
            self.wrap_adjoint(id, span)
        } else {
            id
        }
    }

    /// The power of superscripts read as successive integer powers (`χ^{2}^{2}_1` is
    /// `χ⁴_1`); `None` without one. A superscript that is no integer is an error, never
    /// dropped.
    pub(super) fn script_power(
        &mut self,
        sups: &[String],
        full_name: &str,
        span: Span,
    ) -> Option<i32> {
        let mut power: Option<i32> = None;
        for sup in sups {
            let Ok(exp) = sup.parse::<i32>() else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{full_name}`: the superscript `{sup}` is not an integer power"),
                    )
                    .with_primary_label(span, "expected an integer power"),
                );
                return None;
            };
            let Some(total) = power.map_or(Some(exp), |p| p.checked_mul(exp)) else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{full_name}`: the power overflows"),
                    )
                    .with_primary_label(span, "power too large"),
                );
                return None;
            };
            power = Some(total);
        }
        power
    }

    /// `(A B)²`, `(A B)^3`, `(A B)†`: the scripts on a parenthesized expression, applied
    /// left to right. Only powers and daggers attach to a parenthesis.
    pub(super) fn elaborate_paren_postfix(
        &mut self,
        node: &SyntaxNode,
        paren: &SyntaxNode,
        span: Span,
    ) -> ExprId {
        let id = self.elaborate_expr(paren);
        self.apply_paren_scripts(node, id, span)
    }

    /// The powers and daggers that follow the parenthesized primary of `node`, applied
    /// to `id`: the parenthesized expression itself, or the call it is the argument of.
    pub(super) fn apply_paren_scripts(
        &mut self,
        node: &SyntaxNode,
        id: ExprId,
        span: Span,
    ) -> ExprId {
        let elems = node.significant_children();
        self.apply_scripts(elems.get(1..).unwrap_or_default(), id, span)
    }

    /// Powers and daggers applied to `id` left to right. A parafermion generator's power
    /// is its residue (`χᴺ = 1`).
    pub(super) fn apply_scripts(
        &mut self,
        elems: &[SyntaxElement],
        mut id: ExprId,
        span: Span,
    ) -> ExprId {
        for elem in elems {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => {
                    id = self.wrap_adjoint(id, span);
                }
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::SuperscriptArg => {
                    let decoded = script_word(&term::script(n));
                    if decoded == "†" {
                        id = self.wrap_adjoint(id, span);
                    } else if let Ok(exp) = decoded.parse::<i32>() {
                        let exp = self.generator_period(id).map_or(exp, |n| exp.rem_euclid(n));
                        id = self.wrap_pow(id, exp, span);
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0002,
                                format!("`^{decoded}` is not a power: a parenthesized expression takes an integer power or `†`"),
                            )
                            .with_primary_label(n.span(self.file), "expected an integer power"),
                        );
                    }
                }
                _ => {}
            }
        }
        id
    }

    pub(super) fn generator_period(&self, mut id: ExprId) -> Option<i32> {
        loop {
            match &self.module.exprs[id] {
                Expr::Adjoint(inner) | Expr::Pow { base: inner, .. } => id = *inner,
                Expr::Gen {
                    generator,
                    comp: CompIdx::Named(component),
                    ..
                } => {
                    let species = self.species_of(generator)?;
                    let (spec, _) = species
                        .resolve(self.module.spaces.get(generator), &[component.to_string()])?;
                    return i32::try_from(spec.period?).ok();
                }
                _ => return None,
            }
        }
    }

    pub(super) fn wrap_pow(&mut self, base_id: ExprId, exp: i32, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Pow { base: base_id, exp }, span);
        if let Some(mut bt) = self.module.types.get_expr(base_id).cloned() {
            if let Some(op_id) = bt.ty.as_op() {
                let mut op = self.module.interner.get_op(op_id).clone();
                if exp % 2 == 0 && op.herm == weyl_types::Herm::AntiHerm {
                    op.herm = weyl_types::Herm::Herm;
                }
                if exp > 0 && exp % 2 == 0 {
                    if let weyl_types::GradeSet::Single(grade) = &op.reps.pauli {
                        // A Pauli string squares to a scalar; a factor off the Pauli grade
                        // (a spin, mode or parafermion generator) keeps acting on its site.
                        // Only a purely Pauli operator: `σˣ_i Sᶻ_i` squares to `(Sᶻ_i)²`.
                        // A Majorana generator squares to 1 as well. Support keys a site by
                        // its label, the Pauli grade of a secondary qubit field by
                        // `label·field`.
                        let scalar = self.generator_period(base_id) == Some(2)
                            || !op.reps.has_modes()
                                && op.supp.sites.iter().all(|(offset, label)| {
                                    // A secondary qubit field grades `label·field`.
                                    grade.factors.keys().any(|(o, l)| {
                                        o == offset
                                            && l.strip_prefix(label.as_str()).is_some_and(|rest| {
                                                rest.is_empty() || rest.starts_with('·')
                                            })
                                    })
                                });
                        op.reps.pauli =
                            weyl_types::GradeSet::Single(weyl_types::PauliGrade::identity());
                        if scalar {
                            op.supp.sites.clear();
                            op.reps.anyon = weyl_types::ChargeSet::trivial();
                        }
                    } else {
                        op.reps.pauli = weyl_types::GradeSet::unknown();
                    }
                    op.reps.parity = weyl_types::ParitySet::Even;
                }
                if exp == 0 {
                    op.reps = weyl_types::Reps::trivial();
                    op.supp.sites.clear();
                    op.herm = weyl_types::Herm::Herm;
                }
                // T-Idx-Pow: dimension, parities and O(3) character all follow the power.
                if op.reps.spacetime.dim.try_scale(exp).is_some() {
                    op.reps.spacetime = op.reps.spacetime.pow(exp);
                }
                let new_op = self.module.interner.intern_op(op);
                bt.ty = Ty::op(new_op);
            }
            if exp == 0 {
                bt.err.trunc = weyl_types::Trunc::exact();
                match bt.ty {
                    Ty::Zero(weyl_types::ZeroOf::Op { alg, .. }) => {
                        let identity = OpTy {
                            alg,
                            supp: weyl_types::SuppTemplate {
                                region: RegionClassId(0),
                                sites: Default::default(),
                            },
                            herm: weyl_types::Herm::Herm,
                            reps: weyl_types::Reps::trivial(),
                            frame: weyl_types::OpFrame::Bare,
                        };
                        bt.ty = Ty::op(self.module.interner.intern_op(identity));
                    }
                    Ty::Scalar(_) | Ty::Series { .. } | Ty::Zero(_) => {
                        bt.ty = Ty::Scalar(ScalarTy::Int)
                    }
                    _ => {}
                }
            } else if exp < 0 && !self.expr_valuation(base_id, &bt).has_constant_term() {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0530,
                        "negative power of a quantity vanishing at the expansion point",
                    )
                    .with_primary_label(span, "singular inverse"),
                );
            }
            self.module.types.set_expr(id, bt);
        }
        id
    }

    pub(super) fn wrap_adjoint(&mut self, inner: ExprId, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Adjoint(inner), span);
        if let Some(t) = self.module.types.get_expr(inner).cloned() {
            let t = weyl_types::synth_adjoint_in(&mut self.module.interner, &self.topo, &t);
            self.module.types.set_expr(id, t);
        }
        id
    }

    /// `i` is the imaginary unit unless a declaration or an enclosing binder claims it.
    pub(super) fn is_imaginary_unit(&self, name: &str) -> bool {
        name == "i"
            && !self.bound_indices.iter().any(|v| v == name)
            && self.module.symbols.get(name).is_none()
    }

    pub(super) fn elaborate_name_ref(
        &mut self,
        name: SmolStr,
        indices: SmallVec<[SiteExpr; 2]>,
        span: Span,
    ) -> ExprId {
        if self.is_imaginary_unit(&name) {
            let id = self.alloc_expr(Expr::ScalarRef(name), span);
            self.module
                .types
                .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Complex)));
            return id;
        }

        let sym = self.module.symbols.get(&name).cloned();
        if let Some(info) = sym {
            if matches!(
                info.kind,
                Kind::Nat | Kind::Int | Kind::Real | Kind::Complex
            ) {
                let id = self.alloc_expr(Expr::ScalarRef(name.clone()), span);
                let typed = self
                    .module
                    .types
                    .named_types
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| {
                        let st = match info.kind {
                            Kind::Nat => ScalarTy::Nat,
                            Kind::Int => ScalarTy::Int,
                            Kind::Complex => ScalarTy::Complex,
                            _ => ScalarTy::Real,
                        };
                        Typed::exact(Ty::Scalar(st))
                    });
                self.module.types.set_expr(id, typed);
                return id;
            }
            let id = self.alloc_expr(
                Expr::Ref {
                    item: Some(info.item),
                    name: name.clone(),
                    indices,
                },
                span,
            );
            if let Some(typed) = self
                .module
                .types
                .get_item(info.item)
                .or_else(|| self.module.types.named_types.get(&name))
                .cloned()
            {
                self.module.types.set_expr(id, typed);
            }
            id
        } else {
            // A summation index used as a scalar is the integer site it stands for; any
            // other undeclared name (a lattice size `L`) is a real parameter.
            let scalar = if self.bound_indices.contains(&name) {
                ScalarTy::Int
            } else {
                ScalarTy::Real
            };
            let id = self.alloc_expr(Expr::ScalarRef(name), span);
            self.module
                .types
                .set_expr(id, Typed::exact(Ty::Scalar(scalar)));
            id
        }
    }

    /// Consume a function and its argument list as one factor in a juxtaposed product.
    pub(super) fn elaborate_factor(&mut self, factors: &mut &[SyntaxNode]) -> ExprId {
        let (head, tail) = factors.split_first().expect("nonempty product");
        *factors = tail;
        // The argument list, bare or carrying the call's powers (`sin(t)²`).
        let Some((arg_node, rest)) = tail.split_first().filter(|(n, _)| {
            n.kind() == SyntaxKind::ParenExpr || Self::scripted_paren(n).is_some()
        }) else {
            return self.elaborate_expr(head);
        };
        let scripted = (arg_node.kind() == SyntaxKind::PostfixAtom).then_some(arg_node);
        let paren = &scripted
            .and_then(Self::scripted_paren)
            .unwrap_or_else(|| arg_node.clone());
        let name = compact_atom_name(head);
        let symbol = self.module.symbols.get(&name);
        let declared = symbol.is_some_and(|s| s.is_function);
        let trig = symbol.is_none() && strict::TRANSCENDENTALS.contains(&name.as_str());
        let band = if symbol.is_none() {
            self.band_call(&name)
        } else {
            None
        };
        if !declared && !trig && band.is_none() && !crate::hir::is_spin_coefficient(&name) {
            return self.elaborate_expr(head);
        }
        *factors = rest;
        let span = head.span(self.file).merge(paren.span(self.file));
        let args: SmallVec<[_; 2]> = paren
            .children()
            .iter()
            .map(|n| self.elaborate_expr(n))
            .collect();
        if let Some((h, label)) = &band {
            let exact = self
                .module
                .band_structures
                .get(h)
                .and_then(|b| b.band(label))
                .is_some();
            if !exact || !self.is_momentum_argument(&args) {
                let why = if exact {
                    "the argument must be the momentum".to_string()
                } else {
                    format!(
                        "`{label}` lies in a block of {h} larger than 1×1, or is not a label of it"
                    )
                };
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("`{name}` is not an exact band of {h}"),
                    )
                    .with_primary_label(span, "unresolved band")
                    .with_help(why),
                );
            }
        }
        // A series coefficient below the truncation order is exact; at or above
        // it the coefficient is part of the remainder.
        let below = |trunc: &weyl_types::Trunc| match args.last().map(|id| &self.module.exprs[*id])
        {
            _ if matches!(name.as_str(), "spin_manifold" | "spin_wave_dispersion") => false,
            _ if matches!(
                name.as_str(),
                "spin_dimension" | "spin_invariant_dimension" | "spin_multiplicity"
            ) =>
            {
                true
            }
            _ if crate::hir::is_triplet_coefficient(&name)
                || crate::hir::is_projected_coefficient(&name)
                || crate::hir::spin_block_indices(&name).is_some() =>
            {
                // The model fixes the argument order, even for a projected
                // manifold. Truncation ideals store their variables sorted.
                let Some(model) = args
                    .first()
                    .and_then(|id| self.reads_expansion(*id))
                    .and_then(|exp| self.module.operator_model(&exp))
                else {
                    return false;
                };
                let vars = model.vars();
                let first_power = if crate::hir::is_projected_coefficient(&name) {
                    args.len().saturating_sub(vars.len()).max(1)
                } else {
                    1 + crate::hir::spin_block_indices(&name).unwrap_or(0)
                };
                let powers = args
                    .iter()
                    .skip(first_power)
                    .map(|id| match self.module.exprs[*id] {
                        Expr::Number(n) => u32::try_from(n).ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>();
                powers.is_some_and(|p| coefficient_known(trunc, &vars, &p))
            }
            Some(Expr::Number(n))
                if crate::hir::is_spin_coefficient(&name) && *n >= 0 && trunc.vars.len() == 1 =>
            {
                u32::try_from(*n).is_ok_and(|order| {
                    !trunc.contains(&weyl_types::ExponentVector::from_slice(&[order]))
                })
            }
            _ => false,
        };
        let arg_err = args
            .iter()
            .filter_map(|id| self.module.types.get_expr(*id))
            .map(|arg| {
                let mut err = arg.err.clone();
                if !err.trunc.is_exact() && below(&err.trunc) {
                    err.trunc = weyl_types::Trunc::exact();
                }
                err
            })
            .fold(Err::exact(), |acc, arg| acc.join(&arg));
        if name == "sw_expectation" {
            if args.len() != 3 {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`sw_expectation(obs, H_eff, order)` expects 3 arguments, got {}",
                            args.len()
                        ),
                    )
                    .with_primary_label(span, "invalid arity"),
                );
            } else {
                let obs_name = match &self.module.exprs[args[0]] {
                    Expr::Ref { name, .. } => Some(name.clone()),
                    _ => None,
                };
                let exp_name = match &self.module.exprs[args[1]] {
                    Expr::Ref { name, .. } => Some(name.clone()),
                    _ => None,
                };
                if let Some(exp) = exp_name {
                    let obs_frame = self
                        .module
                        .types
                        .get_expr(args[0])
                        .and_then(|t| t.ty.op_in(&self.module.interner))
                        .map(|op| op.frame.clone());
                    let valid = matches!(
                        obs_frame.as_ref(),
                        Some(weyl_types::OpFrame::Effective { expansion }) if *expansion == exp
                    ) || matches!(
                        obs_frame.as_ref(),
                        Some(weyl_types::OpFrame::Projected { base, .. })
                            if matches!(base.as_ref(), weyl_types::OpFrame::Effective { expansion } if *expansion == exp)
                    );
                    if !valid {
                        let obs_label = obs_name.as_deref().unwrap_or("observable");
                        let got = obs_frame
                            .map(|f| f.to_string())
                            .unwrap_or_else(|| "non-operator".to_string());
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0305,
                                format!(
                                    "cannot take ground-state expectation of `{obs_label}` ({got}) in `{exp}`: observable must be dressed in `{exp}`'s frame"
                                ),
                            )
                            .with_primary_label(span, "frame mismatch")
                            .with_reasoning("T-Frame", Some(span), format!("{got} != effective frame of `{exp}`"))
                            .with_help(format!("dress `{obs_label}` first via `define {obs_label}_eff ≔ dress {obs_label} in {exp}`")),
                        );
                    }
                }
            }
        } else if name == "sw_ground_energy" && args.len() != 2 {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!(
                        "`sw_ground_energy(H_eff, order)` expects 2 arguments, got {}",
                        args.len()
                    ),
                )
                .with_primary_label(span, "invalid arity"),
            );
        }
        if trig && args.len() != 1 {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("`{name}` expects exactly 1 argument, got {}", args.len()),
                )
                .with_primary_label(span, "invalid arity"),
            );
        }
        let typed = if name == "spin_manifold" {
            args.first()
                .and_then(|a| self.module.types.get_expr(*a))
                .and_then(|t| t.ty.op_in(&self.module.interner))
                .cloned()
                .map(|mut op| {
                    op.frame = weyl_types::OpFrame::Projected {
                        base: Box::new(op.frame),
                        sector: args
                            .iter()
                            .skip(1)
                            .map(|&a| crate::hir::format_expr(a, &self.module))
                            .collect::<Vec<_>>()
                            .join(",")
                            .into(),
                    };
                    Typed::new(Ty::op(self.module.interner.intern_op(op)), arg_err.clone())
                })
        } else if declared {
            self.module
                .types
                .named_types
                .get(name.as_str())
                .cloned()
                .map(|mut t| {
                    t.err = t.err.join(&arg_err);
                    t
                })
        } else {
            let source = if let Some((h, _)) = &band {
                self.module
                    .types
                    .named_types
                    .get(h.as_str())
                    .map(|t| t.err.clone())
                    .unwrap_or_else(Err::exact)
            } else {
                Err::exact()
            };
            let ret_scalar = if trig
                && args.iter().any(|id| {
                    self.module.types.get_expr(*id).is_some_and(|t| {
                        matches!(
                            t.ty,
                            Ty::Scalar(ScalarTy::Complex)
                                | Ty::Series {
                                    base: ScalarTy::Complex,
                                    ..
                                }
                        )
                    })
                }) {
                ScalarTy::Complex
            } else {
                ScalarTy::Real
            };
            Some(Typed::new(Ty::Scalar(ret_scalar), source.join(&arg_err)))
        };
        let id = self.alloc_expr(
            Expr::Call {
                callee: name.into(),
                args,
            },
            span,
        );
        if let Some(t) = typed {
            self.module.types.set_expr(id, t);
        }
        if trig {
            self.strict_of(id);
        }
        match scripted {
            Some(node) => {
                let span = span.merge(node.span(self.file));
                self.apply_paren_scripts(node, id, span)
            }
            None => id,
        }
    }

    /// The parenthesized primary of a `PostfixAtom` such as `(t)²`.
    pub(super) fn scripted_paren(node: &SyntaxNode) -> Option<SyntaxNode> {
        if node.kind() != SyntaxKind::PostfixAtom {
            return None;
        }
        match node.significant_children().first() {
            Some(SyntaxElement::Node(paren)) if paren.kind() == SyntaxKind::ParenExpr => {
                Some(paren.clone())
            }
            _ => None,
        }
    }

    pub(super) fn elaborate_juxtapose(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let children = node.children();
        let mut factors = children.as_slice();
        if factors.is_empty() {
            return self.alloc_expr(Expr::Number(0), span);
        }
        let mut acc = self.elaborate_factor(&mut factors);
        while !factors.is_empty() {
            let rhs = self.elaborate_factor(&mut factors);
            acc = self.checked_product(acc, rhs, span);
        }
        acc
    }

    /// The domain of a binder written without one: the declared domain of a family it
    /// indexes (`A_v` with `A_v ≔ … for v ∈ vertices(Λ)`), or the boundary owning a site
    /// label it indexes (`d_i` for the dangling edges `d` of `∂Λ`).
    /// The first declared lattice: the host of a domain written without one.
    pub(super) fn declared_lattice(&self) -> Option<SmolStr> {
        self.module.items.iter().find_map(|(_, item)| match item {
            Item::Given(g) if g.kind == Kind::Lattice => g.names.first().cloned(),
            _ => None,
        })
    }

    /// `for v ∈ vertices(L)`, `plaquettes(L)`, `edges(L)`, `cells(∂L)`: the host is the
    /// name written in parentheses, else the declared lattice.
    pub(super) fn family_domain(&self, family: &FamilyIndex) -> DomainExpr {
        let Some(set) = &family.cells else {
            return DomainExpr::Named(family.var.clone());
        };
        let host = || {
            if set.lattice.is_empty() {
                self.declared_lattice().unwrap_or_default()
            } else {
                set.lattice.clone()
            }
        };
        match set.cells {
            Some(CellSet::Vertices) => DomainExpr::Vertices(host()),
            Some(CellSet::Plaquettes) => DomainExpr::Plaquettes(host()),
            Some(CellSet::Edges) => DomainExpr::Edges(host()),
            Some(CellSet::Cells) if set.lattice.is_empty() => DomainExpr::Cells(SmolStr::new(
                format!("∂{}", self.declared_lattice().unwrap_or_default()),
            )),
            Some(CellSet::Cells) => DomainExpr::Cells(set.lattice.clone()),
            Some(CellSet::Sites) => DomainExpr::Sites(host()),
            Some(CellSet::Zone) | None => DomainExpr::Named(set.lattice.clone()),
        }
    }

    pub(super) fn implicit_domain(&self, binder: &str, body: &SyntaxNode) -> Option<DomainExpr> {
        let mut owners = Vec::new();
        let summand = term::term(body);
        subscript_owners(&summand, binder, &mut owners);
        owners
            .iter()
            .find_map(|owner| {
                self.module.items.iter().find_map(|(_, item)| match item {
                    Item::Define(d) if d.name == *owner && d.index_param.is_some() => {
                        d.domain.clone()
                    }
                    _ => None,
                })
            })
            .or_else(|| {
                owners.iter().find_map(|owner| {
                    let region = self.geom.region_of_label(owner)?;
                    let boundary = self.geom.boundary_name(region)?;
                    Some(DomainExpr::Cells(boundary.clone()))
                })
            })
            // The boundary declaration that names its cells by this index.
            .or_else(|| {
                self.geom
                    .boundary_of_index(binder)
                    .map(|b| DomainExpr::Cells(b.clone()))
            })
    }

    pub(super) fn elaborate_big_op(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let is_prod = node.kind() == SyntaxKind::ProdExpr;
        let mut binder = SmolStr::new("i");
        let mut domain = None;
        let mut body_node: Option<SyntaxNode> = None;

        for child in node.children() {
            if child.kind() == SyntaxKind::SubscriptArg {
                let (b, d) = big_op_binder(&term::script(&child));
                binder = b;
                domain = d;
            } else {
                body_node = Some(child);
            }
        }
        // A bare binder ranges over what it indexes in the summand, never over a domain
        // chosen by its spelling.
        let domain = domain.unwrap_or_else(|| {
            body_node
                .as_ref()
                .and_then(|body| self.implicit_domain(&binder, body))
                .unwrap_or_else(|| DomainExpr::Named(binder.clone()))
        });

        self.checked_big_op(is_prod, binder, domain, span, |this| {
            body_node
                .as_ref()
                .map(|n| this.elaborate_expr(n))
                .unwrap_or_else(|| this.alloc_expr(Expr::Number(0), span))
        })
    }

    pub(super) fn checked_neg(&mut self, operand: ExprId, span: Span) -> ExprId {
        let id = self.alloc_expr(Expr::Neg(operand), span);
        if let Some(op_ty) = self.module.types.get_expr(operand).cloned() {
            let scaled = if op_ty.ty.is_op() {
                synth_scale(
                    &mut self.module.interner,
                    ScalarClass::Real,
                    &ValueInfo::exact_nonzero(),
                    &op_ty,
                )
            } else {
                op_ty
            };
            self.module.types.set_expr(id, scaled);
        }
        id
    }

    pub(super) fn checked_add(
        &mut self,
        lhs: ExprId,
        rhs: ExprId,
        subtract: bool,
        span: Span,
    ) -> ExprId {
        let id = self.alloc_expr(
            if subtract {
                Expr::Sub(lhs, rhs)
            } else {
                Expr::Add(lhs, rhs)
            },
            span,
        );
        if let (Some(lt), Some(rt)) = (
            self.module.types.get_expr(lhs).cloned(),
            self.module.types.get_expr(rhs).cloned(),
        ) {
            let res = self.combine_add((lhs, &lt), (rhs, &rt), span);
            self.module.types.set_expr(id, res);
        }
        id
    }

    pub(super) fn checked_pauli(
        &mut self,
        base: String,
        axis: PauliAxis,
        site_expr: SiteExpr,
        span: Span,
    ) -> ExprId {
        self.note_index_use(&site_expr);
        // On a ring of known period a site has one representative (`σʸ_5` is `σʸ_1`
        // on four sites), so grades, charges and normal forms agree on coincidences.
        let site_expr = match self.sites_wrap().period(&base) {
            Some(period) => reduce_ring_site(site_expr, period),
            None => site_expr,
        };
        let (offset, label) = site_expr_to_cell_site(&site_expr);
        let grade_label = self.qubit_site_label(&base, &label);

        let id = self.alloc_expr(
            Expr::Gen {
                generator: SmolStr::new(&base),
                comp: CompIdx::Pauli(axis),
                site: site_expr,
            },
            span,
        );
        // T-Gen: the charge is the local syndrome against the registered stabilizers.
        let region = self.gen_region(&label);
        let charge = self.gen_charge(
            axis,
            offset,
            grade_label.as_ref().unwrap_or(&label),
            region,
            span,
        );
        let mut typed = synth_gen(
            &mut self.module.interner,
            AlgId(0),
            axis,
            offset,
            label,
            region,
            charge,
        );
        if let Some(grade_label) = grade_label
            && let Some(op_id) = typed.ty.as_op()
        {
            let mut op = self.module.interner.get_op(op_id).clone();
            op.reps.pauli = weyl_types::GradeSet::Single(weyl_types::PauliGrade::single(
                offset,
                grade_label,
                axis,
            ));
            typed.ty = Ty::op(self.module.interner.intern_op(op));
        }
        let typed = match self.component_strict(&base) {
            Some(strict) => self.with_strict(&typed, |_| strict),
            None => typed,
        };
        self.module.types.set_expr(id, typed);
        id
    }

    pub(super) fn checked_product(&mut self, acc: ExprId, rhs: ExprId, span: Span) -> ExprId {
        let lhs_ty = self.module.types.get_expr(acc).cloned();
        let rhs_ty = self.module.types.get_expr(rhs).cloned();

        match (&lhs_ty, &rhs_ty) {
            (Some(lt), Some(rt))
                if matches!(lt.ty, Ty::Scalar(_)) && rt.ty.is_op()
                    || lt.ty.is_op() && matches!(rt.ty, Ty::Scalar(_)) =>
            {
                let (scalar, st, op, ot) = if lt.ty.is_op() {
                    (rhs, rt, acc, lt)
                } else {
                    (acc, lt, rhs, rt)
                };
                let scalar_expr = expr_to_scalar(
                    &self.module.exprs[scalar],
                    scalar,
                    matches!(st.ty, Ty::Scalar(ScalarTy::Complex)),
                );
                let id = self.alloc_expr(Expr::Scale(scalar_expr, op), span);
                let scaled = self.scale_op(
                    scalar,
                    st,
                    self.expr_valuation(scalar, st),
                    ot,
                    self.expr_valuation(op, ot),
                    span,
                );
                self.module.types.set_expr(id, scaled);
                id
            }
            (Some(lt), Some(rt)) => {
                // `a† a` is Hermitian for every operator `a`.
                let adjoint_pair = matches!(
                    &self.module.exprs[acc],
                    Expr::Adjoint(inner) if self.module.exprs[*inner] == self.module.exprs[rhs]
                );
                let id = self.alloc_expr(Expr::Mul(acc, rhs), span);
                let mut combined = self.combine_mul_with_val(
                    lt,
                    self.expr_valuation(acc, lt),
                    rt,
                    self.expr_valuation(rhs, rt),
                    span,
                );
                if adjoint_pair && let Some(op_id) = combined.ty.as_op() {
                    let mut op = self.module.interner.get_op(op_id).clone();
                    op.herm = weyl_types::Herm::Herm;
                    let herm_id = self.module.interner.intern_op(op);
                    combined = Typed::new(Ty::op(herm_id), combined.err.clone());
                }
                self.module.types.set_expr(id, combined);
                id
            }
            _ => self.alloc_expr(Expr::Mul(acc, rhs), span),
        }
    }

    pub(super) fn checked_big_op(
        &mut self,
        is_prod: bool,
        binder: SmolStr,
        domain: DomainExpr,
        span: Span,
        body: impl FnOnce(&mut Self) -> ExprId,
    ) -> ExprId {
        let prev_bound_len = self.bound_indices.len();
        let prev_big_op_len = self.big_op_binders.len();
        // Both endpoints of a bond binder are bound indices.
        let partner = match &domain {
            DomainExpr::Bonds { partner } => Some(partner.clone()),
            _ => None,
        };
        for bound in std::iter::once(&binder).chain(partner.as_ref()) {
            if let Some(sym) = self.module.symbols.get(bound)
                && let Item::Given(g) = &self.module.items[sym.item]
                && matches!(
                    g.identity,
                    GivenIdentity::Physical { .. }
                        | GivenIdentity::PositiveInteger
                        | GivenIdentity::Integer
                        | GivenIdentity::RealNumber
                        | GivenIdentity::SmallParameter(_)
                )
            {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0210,
                        format!("bound index `{bound}` shadows declared parameter `{bound}`"),
                    )
                    .with_primary_label(
                        span,
                        format!("index `{bound}` collides with declared scalar `{bound}`"),
                    )
                    .with_help(
                        "use a fresh index variable that does not shadow a `given` parameter",
                    ),
                );
            }
        }
        self.bound_indices.push(binder.clone());
        self.big_op_binders.push(binder.clone());
        if let DomainExpr::Bonds { partner } = &domain {
            self.bound_indices.push(partner.clone());
            self.big_op_binders.push(partner.clone());
        }
        let ctx = match &domain {
            DomainExpr::Cells(b) => self.geom.region_of(b),
            _ => None,
        };
        self.region_ctx.push(ctx);
        let body_id = body(self);
        self.region_ctx.pop();
        self.bound_indices.truncate(prev_bound_len);
        self.big_op_binders.truncate(prev_big_op_len);

        // Specialize symbolic star `∏_{l ∋ v} σˣ_l` and plaquette `∏_{l ∈ ∂p} σᶻ_l`
        // onto canonical 4-edge representative unit-cell supports so T-Comm and T-Pcut
        // verify `[A_v, B_p] = 0` via the genuine Pauli symplectic bicharacter!
        let synth_ty = if is_prod {
            self.synthesize_canonical_product(&binder, &domain, body_id, span)
        } else {
            self.module.types.get_expr(body_id).cloned()
        };

        let expr = if is_prod {
            Expr::Prod {
                binder,
                domain,
                body: body_id,
            }
        } else {
            Expr::Sum {
                binder,
                domain,
                body: body_id,
            }
        };
        let id = self.alloc_expr(expr, span);
        if let Some(t) = synth_ty {
            self.module.types.set_expr(id, t);
        }
        id
    }

    /// Synthesize `∏_{l ∋ v} σˣ_l` (4 star edges) and `∏_{l ∈ ∂p} σᶻ_l` (4 plaquette edges)
    /// using real `synth_gen` + `synth_mul` folds so overlaps (`{h_i, u_i}` -> 2 edges, ω = 0)
    /// are verified algebraically by `weyl-types`!
    /// The Pauli-grade site label of `generator` at `label`: qualified by the field when
    /// it is not the primary qubit field, so two fields at one site are distinct qubits.
    pub(super) fn qubit_site_label(&self, generator: &str, label: &str) -> Option<SmolStr> {
        match &self.primary_qubit {
            Some(primary) if primary.as_str() != generator => {
                Some(SmolStr::new(format!("{label}·{generator}")))
            }
            _ => None,
        }
    }

    pub(super) fn synthesize_canonical_product(
        &mut self,
        binder: &str,
        domain: &DomainExpr,
        body_id: ExprId,
        span: Span,
    ) -> Option<Typed> {
        let (axis, generator) = match &self.module.exprs[body_id] {
            Expr::Gen {
                comp: CompIdx::Pauli(ax),
                site,
                generator,
            } => {
                let uses_binder = match site {
                    SiteExpr::Var(v) | SiteExpr::Raw(v) => v == binder,
                    SiteExpr::Indexed { var, .. } => var == binder,
                };
                if !uses_binder {
                    return self.module.types.get_expr(body_id).cloned();
                }
                (*ax, generator.clone())
            }
            _ => return self.module.types.get_expr(body_id).cloned(),
        };

        let sites: Vec<(CellOffset, &str)> = match domain {
            DomainExpr::IncidentEdges { .. } => vec![
                // Star around vertex v_{0,0}: d_0, h_0, h_{-1}, u_0
                (CellOffset::new(0, 0), "d"),
                (CellOffset::new(0, 0), "h"),
                (CellOffset::new(-1, 0), "h"),
                (CellOffset::new(0, 0), "u"),
            ],
            DomainExpr::BoundaryEdges { .. } => vec![
                // Plaquette p_{0,0}: h_0, u_0, h_{0,1}, u_{1,0}
                // Overlaps with star v_{0,0} on exactly 2 edges {h_0, u_0} -> ω = 2 ≡ 0!
                (CellOffset::new(0, 0), "h"),
                (CellOffset::new(0, 0), "u"),
                (CellOffset::new(0, 1), "h"),
                (CellOffset::new(1, 0), "u"),
            ],
            _ => return self.module.types.get_expr(body_id).cloned(),
        };

        let mut acc: Option<Typed> = None;
        for (off, lbl) in sites {
            let lbl = self
                .qubit_site_label(&generator, lbl)
                .unwrap_or_else(|| SmolStr::new(lbl));
            let factor = synth_gen(
                &mut self.module.interner,
                AlgId(0),
                axis,
                off,
                lbl,
                RegionClassId(0),
                AnyonCharge::trivial(),
            );
            acc = Some(match acc {
                None => factor,
                Some(prev) => synth_mul(&mut self.module.interner, &prev, &factor, span).ok()?,
            });
        }
        acc
    }

    pub(super) fn elaborate_comm(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let anti = node
            .significant_children()
            .iter()
            .any(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::RBracketPlus));
        let before = self.diagnostics.len();
        let operands: Vec<SyntaxNode> = node.children();
        let lhs = operands
            .first()
            .map(|n| self.elaborate_expr(n))
            .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));
        let rhs = operands
            .get(1)
            .map(|n| self.elaborate_expr(n))
            .unwrap_or_else(|| self.alloc_expr(Expr::Number(0), span));

        let id = self.alloc_expr(Expr::Comm { lhs, rhs, anti }, span);
        if self.diagnostics[before..].iter().any(Diagnostic::is_error) {
            self.brackets.insert(id, BracketJudgment::IllTyped);
            return id;
        }
        let (Some(lt), Some(rt)) = (
            self.module.types.get_expr(lhs).cloned(),
            self.module.types.get_expr(rhs).cloned(),
        ) else {
            self.brackets.insert(
                id,
                BracketJudgment::Typed {
                    anti,
                    zero: Err(ClaimFailure::Undecided(ClaimCause::MissingInput)),
                    value: BracketValue::Undecided(ClaimCause::MissingInput),
                },
            );
            return id;
        };
        let (mut ty, phase) =
            match synth_comm_in(&mut self.module.interner, &self.topo, &lt, &rt, anti, span) {
                Ok(result) => result,
                Err(d) => {
                    self.diagnostics.push(d);
                    self.brackets.insert(id, BracketJudgment::IllTyped);
                    return id;
                }
            };
        let modes = [&lt, &rt].iter().any(|t| {
            t.ty.as_op()
                .is_some_and(|op| self.module.interner.get_op(op).reps.has_modes())
        });
        let identical = !anti && operands.len() == 2 && {
            let left = term::term(&operands[0]);
            !left.contains(&|t| matches!(t, Term::Unreadable)) && left == term::term(&operands[1])
        };
        let value = if identical || ty.ty.is_op_zero() {
            BracketValue::Zero
        } else if !modes && let Some(scalar) = self.pauli_bracket_scalar(lhs, rhs, anti) {
            BracketValue::Exact {
                values: vec![scalar],
                approximate: false,
            }
        } else if let Some((class, value)) = self.bracket_class(id) {
            ty = weyl_types::refine_herm_grade(
                &mut self.module.interner,
                &ty,
                class.herm,
                class.grade,
            );
            value
        } else if modes {
            BracketValue::Undecided(ClaimCause::NormalForm)
        } else {
            match phase {
                Some(true) => BracketValue::Zero,
                Some(false) => BracketValue::Nonzero,
                None => BracketValue::Undecided(ClaimCause::ExchangePhase),
            }
        };
        let odd = |id| get_op_ty(&self.module, id).is_some_and(|op| op.reps.parity.is_odd());
        let zero = match value.equals(0) {
            Err(ClaimFailure::Refuted(_)) if !anti && odd(lhs) && odd(rhs) => {
                Err(ClaimFailure::Refuted(DiagCode::E0306))
            }
            decision => decision,
        };
        if zero.is_ok()
            && let Some(op) = ty.ty.as_op()
        {
            let op = self.module.interner.get_op(op);
            ty = Typed::new(Ty::op_zero(op.alg, op.reps.spacetime.clone()), ty.err);
        }
        self.brackets
            .insert(id, BracketJudgment::Typed { anti, zero, value });
        self.module.types.set_expr(id, ty);
        id
    }

    pub(super) fn elaborate_braket(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        let mut bra_parts = String::new();
        let mut ket_parts = String::new();
        let mut op = None;
        let mut pipe_count = 0usize;
        let has_pipes = node
            .children_with_tokens()
            .into_iter()
            .any(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::Pipe));

        for elem in node.children_with_tokens() {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::Pipe => {
                    pipe_count += 1;
                }
                SyntaxElement::Token(t)
                    if has_pipes
                        && !t.kind().is_trivia()
                        && !matches!(t.kind(), TokenKind::LAngle | TokenKind::RAngle) =>
                {
                    if pipe_count == 0 {
                        bra_parts.push_str(t.text());
                    } else if pipe_count >= 2 {
                        ket_parts.push_str(t.text());
                    }
                }
                SyntaxElement::Node(n) => {
                    if !has_pipes {
                        op = Some(self.elaborate_expr(&n));
                    } else if pipe_count == 0 {
                        bra_parts.push_str(n.trimmed_text().trim());
                    } else if pipe_count == 1 {
                        op = Some(self.elaborate_expr(&n));
                    } else if pipe_count >= 2 {
                        ket_parts.push_str(n.trimmed_text().trim());
                    }
                }
                _ => {}
            }
        }
        let bra = (!bra_parts.is_empty()).then(|| SmolStr::new(bra_parts));
        let ket = (!ket_parts.is_empty()).then(|| SmolStr::new(ket_parts));

        let err = op
            .and_then(|o| self.module.types.get_expr(o))
            .map(|t| t.err.clone())
            .unwrap_or_else(Err::exact);
        let id = self.alloc_expr(
            Expr::Braket {
                bra: bra.clone(),
                op,
                ket: ket.clone(),
            },
            span,
        );
        let same_state = pipe_count >= 2 && bra.is_some() && bra == ket;
        // `⟨O⟩` without pipes is the expectation in the equilibrium state; `⟨ψ|O|ψ⟩` names it.
        let expectation_state = if has_pipes { bra.as_deref() } else { None };
        let forbidden = (same_state || !has_pipes)
            && err.epi.is_exact()
            && op.is_some_and(|o| {
                self.module.types.get_expr(o).is_some_and(|t| t.ty.is_op())
                    && self.expectation_is_forbidden(o, expectation_state, span)
            });
        let is_real_expectation = (!has_pipes || same_state)
            && op.is_none_or(|o| match self.module.types.get_expr(o).map(|t| &t.ty) {
                Some(Ty::Scalar(st) | Ty::Series { base: st, .. }) => {
                    self.scalar_class(o, *st) == ScalarClass::Real
                }
                Some(Ty::Zero(_)) => true,
                _ => get_op_ty(&self.module, o)
                    .is_some_and(|op_ty| op_ty.herm == weyl_types::Herm::Herm),
            });
        let base = if is_real_expectation {
            ScalarTy::Real
        } else {
            ScalarTy::Complex
        };
        let ty = if forbidden {
            // T-Select: the symmetry of the state forbids this expectation value.
            // Preserve the operator's strict indices so Zero cannot bypass dimensional/polar checks.
            let strict = op.map(|o| self.strict_of(o)).unwrap_or_default();
            Ty::scalar_zero(strict)
        } else if !err.trunc.is_exact() {
            Ty::Series {
                base,
                vars: err.trunc.vars.clone(),
                val: Valuation::constant(),
            }
        } else {
            Ty::Scalar(base)
        };
        self.module.types.set_expr(id, Typed::new(ty, err));
        id
    }

    /// Reliable lower-bound valuation of an expression (for `mul_err` / `Div` / `log`).
    pub(super) fn expr_valuation(&self, id: ExprId, typed: &Typed) -> Valuation {
        self.valuation_inner(id, typed, &mut FxHashMap::default())
    }

    pub(super) fn valuation_inner(
        &self,
        id: ExprId,
        typed: &Typed,
        memo: &mut FxHashMap<ExprId, Valuation>,
    ) -> Valuation {
        if let Some(value) = memo.get(&id) {
            return value.clone();
        }
        if typed.ty.is_zero() && typed.err.is_exact() {
            return Valuation::zero();
        }
        memo.insert(id, Valuation::constant());
        let mut child = |x: ExprId| {
            self.module
                .types
                .get_expr(x)
                .map_or_else(Valuation::constant, |t| self.valuation_inner(x, t, memo))
        };
        let mut named = |name: &SmolStr| {
            if self
                .module
                .symbols
                .get(name)
                .is_some_and(|sym| sym.is_small_param)
            {
                Valuation::of_var(name, 1)
            } else {
                self.define_exprs
                    .get(name)
                    .copied()
                    .map_or_else(Valuation::constant, &mut child)
            }
        };
        let value = match &self.module.exprs[id] {
            Expr::Number(0) => Valuation::zero(),
            Expr::ScalarRef(name) | Expr::Ref { name, .. }
                if self.define_exprs.contains_key(name)
                    || self
                        .module
                        .symbols
                        .get(name)
                        .is_some_and(|sym| sym.is_small_param) =>
            {
                named(name)
            }
            Expr::Neg(x) | Expr::Adjoint(x) | Expr::Sum { body: x, .. } => child(*x),
            Expr::Mul(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.mul_ideal(&child(*b).support_ideal))
            }
            Expr::Scale(s, b) => {
                let mut scalar = s;
                while let ScalarExpr::Neg(inner) = scalar {
                    scalar = inner;
                }
                let a = match scalar {
                    ScalarExpr::Int(0) => Valuation::zero(),
                    ScalarExpr::Expr(x) => child(*x),
                    ScalarExpr::Var(name) => named(name),
                    _ => Valuation::constant(),
                };
                Valuation::from_ideal(a.support_ideal.mul_ideal(&child(*b).support_ideal))
            }
            Expr::Div(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.div_by_valuation(&child(*b)))
            }
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                Valuation::from_ideal(child(*a).support_ideal.join(&child(*b).support_ideal))
            }
            Expr::Pow { base, exp } if *exp > 0 => {
                let mut n = *exp as u32;
                let mut factor = child(*base).support_ideal;
                let mut result = Valuation::constant().support_ideal;
                while n > 0 {
                    if n & 1 == 1 {
                        result = result.mul_ideal(&factor);
                    }
                    n >>= 1;
                    if n > 0 {
                        factor = factor.mul_ideal(&factor);
                    }
                }
                Valuation::from_ideal(result)
            }
            _ => match &typed.ty {
                Ty::Series { val, .. } => val.clone(),
                _ => Valuation::constant(),
            },
        };
        memo.insert(id, value.clone());
        value
    }

    pub(super) fn combine_add(
        &mut self,
        (lhs, lt): (ExprId, &Typed),
        (rhs, rt): (ExprId, &Typed),
        span: Span,
    ) -> Typed {
        if lt.ty.is_op() && rt.ty.is_op() {
            match synth_add_in_units(&mut self.module.interner, &self.units, lt, rt, span) {
                Ok(t) => t,
                Err(d) => {
                    self.diagnostics.push(d);
                    lt.clone()
                }
            }
        } else if let Some((op_id, alg, spacetime)) = match (&lt.ty, &rt.ty) {
            (
                Ty::Ham(weyl_types::HamTy::Op(op_id)),
                Ty::Zero(weyl_types::ZeroOf::Op { alg, spacetime }),
            )
            | (
                Ty::Zero(weyl_types::ZeroOf::Op { alg, spacetime }),
                Ty::Ham(weyl_types::HamTy::Op(op_id)),
            ) => Some((*op_id, *alg, spacetime)),
            _ => None,
        } {
            let op = self.module.interner.get_op(op_id);
            if op.alg != alg {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        "cannot add operators from incompatible algebras",
                    )
                    .with_primary_label(span, "algebra mismatch"),
                );
            } else if let Err(d) =
                weyl_types::check_strict_add(&self.units, &op.reps.spacetime, spacetime, span)
            {
                self.diagnostics.push(d);
            }
            let err = weyl_types::add_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            Typed::new(Ty::op(op_id), err)
        } else if let Some((op, scalar, written, base)) = match (&lt.ty, &rt.ty) {
            (_, Ty::Scalar(base) | Ty::Series { base, .. }) if lt.ty.is_op() => {
                Some((lt, rt, rhs, *base))
            }
            (Ty::Scalar(base) | Ty::Series { base, .. }, _) if rt.ty.is_op() => {
                Some((rt, lt, lhs, *base))
            }
            _ => None,
        } {
            let multiple = self.identity_multiple(op, scalar, written, base);
            match synth_add_in_units(&mut self.module.interner, &self.units, op, &multiple, span) {
                Ok(t) => t,
                Err(d) => {
                    self.diagnostics.push(d);
                    op.clone()
                }
            }
        } else {
            let err = weyl_types::add_err(
                &ValueInfo::with_err(lt.err.clone(), Valuation::constant()),
                &ValueInfo::with_err(rt.err.clone(), Valuation::constant()),
            );
            // A vanishing scalar summand still has to match the operator it is added to.
            for (op, zero) in [(lt, rt), (rt, lt)] {
                if let (Some(id), Some(strict)) = (op.ty.as_op(), zero.ty.zero_strict()) {
                    let spacetime = self.module.interner.get_op(id).reps.spacetime.clone();
                    if let Err(d) =
                        weyl_types::check_strict_add(&self.units, &spacetime, strict, span)
                    {
                        self.diagnostics.push(d);
                    }
                }
            }
            let ty = if lt.ty.is_op() {
                lt.ty.clone()
            } else if rt.ty.is_op() {
                rt.ty.clone()
            } else if matches!(lt.ty, Ty::Series { .. }) {
                lt.ty.clone()
            } else if matches!(rt.ty, Ty::Series { .. }) || lt.ty.is_zero() {
                rt.ty.clone()
            } else if rt.ty.is_zero() {
                lt.ty.clone()
            } else if let (Ty::Scalar(a), Ty::Scalar(b)) = (&lt.ty, &rt.ty) {
                Ty::Scalar(promote_scalar(*a, *b))
            } else {
                lt.ty.clone()
            };
            Typed::new(ty, err)
        }
    }

    /// The scalar summand `c` of `A + c`, written as `written`, as the operator `c · 𝟙` in
    /// the algebra of `A`: trivial in every grading, with the strict indices of `c`. It is
    /// Hermitian when `c` is real and anti-Hermitian when `c` is imaginary; time reversal
    /// conjugates `c`, so an imaginary `c` has the opposite 𝒯 parity and a general complex
    /// one has none.
    pub(super) fn identity_multiple(
        &mut self,
        op: &Typed,
        scalar: &Typed,
        written: ExprId,
        base: ScalarTy,
    ) -> Typed {
        let Some(id) = op.ty.as_op() else {
            return scalar.clone();
        };
        let of = self.module.interner.get_op(id).clone();
        let mut spacetime = self.strict_of(written);
        let herm = match self.scalar_class(written, base) {
            ScalarClass::Real => weyl_types::Herm::Herm,
            ScalarClass::PureImaginary => {
                spacetime.t_parity = Some(match spacetime.t_parity {
                    None | Some(weyl_types::Parity::Even) => weyl_types::Parity::Odd,
                    Some(weyl_types::Parity::Odd) => weyl_types::Parity::Even,
                    Some(weyl_types::Parity::Mixed) => weyl_types::Parity::Mixed,
                });
                weyl_types::Herm::AntiHerm
            }
            ScalarClass::Complex => {
                spacetime.t_parity = Some(weyl_types::Parity::Mixed);
                weyl_types::Herm::Gen
            }
        };
        let identity = OpTy {
            alg: of.alg,
            supp: weyl_types::SuppTemplate {
                region: of.supp.region,
                sites: Default::default(),
            },
            herm,
            reps: weyl_types::Reps {
                spacetime,
                ..weyl_types::Reps::trivial()
            },
            frame: of.frame.clone(),
        };
        Typed::new(
            Ty::op(self.module.interner.intern_op(identity)),
            scalar.err.clone(),
        )
    }

    pub(super) fn scalar_class(&self, scalar_id: ExprId, scalar_ty: ScalarTy) -> ScalarClass {
        match scalar_ty {
            ScalarTy::Complex => match self.imaginary_parity(scalar_id, 0) {
                Some(true) => ScalarClass::PureImaginary,
                Some(false) => ScalarClass::Real,
                None => ScalarClass::Complex,
            },
            _ => ScalarClass::Real,
        }
    }

    /// Whether scalar `id` is real (`Some(false)`) or purely imaginary (`Some(true)`):
    /// a product, quotient or integer power of real factors and the imaginary unit `i`.
    /// `None` for a general complex number.
    pub(super) fn imaginary_parity(&self, id: ExprId, depth: u32) -> Option<bool> {
        if depth > 64 {
            return None;
        }
        let d = depth + 1;
        match &self.module.exprs[id] {
            Expr::ScalarRef(s) if self.is_imaginary_unit(s) => Some(true),
            Expr::Number(_) => Some(false),
            Expr::Neg(x) => self.imaginary_parity(*x, d),
            Expr::Mul(a, b) | Expr::Div(a, b) => {
                Some(self.imaginary_parity(*a, d)? ^ self.imaginary_parity(*b, d)?)
            }
            Expr::Pow { base, exp } => Some(self.imaginary_parity(*base, d)? && exp % 2 != 0),
            _ => match self.module.types.get_expr(id).map(|t| &t.ty) {
                Some(Ty::Scalar(ScalarTy::Complex)) | None => None,
                Some(Ty::Scalar(_)) => Some(false),
                Some(_) => None,
            },
        }
    }

    pub(super) fn scale_op(
        &mut self,
        scalar_id: ExprId,
        scalar_typed: &Typed,
        scalar_val: Valuation,
        op_typed: &Typed,
        op_val: Valuation,
        span: Span,
    ) -> Typed {
        let scalar_ty = match scalar_typed.ty {
            Ty::Scalar(st) => st,
            _ => ScalarTy::Real,
        };
        let sclass = self.scalar_class(scalar_id, scalar_ty);
        let s_info = if scalar_typed.ty.is_zero() && scalar_typed.err.is_exact() {
            ValueInfo::exact_zero()
        } else {
            ValueInfo::with_err(scalar_typed.err.clone(), scalar_val)
        };
        let mut scaled = synth_scale(&mut self.module.interner, sclass, &s_info, op_typed);
        scaled.err =
            weyl_types::mul_err(&s_info, &ValueInfo::with_err(op_typed.err.clone(), op_val));
        let coeff_strict = self.strict_of(scalar_id);
        let numeric_or_unit = self.is_numeric_scalar(scalar_id, true);
        let mut mul_diags = Vec::new();
        let scaled = self.with_strict(&scaled, |s| {
            let coeff = if numeric_or_unit {
                strict::fill_neutral_parity(coeff_strict.clone(), s)
            } else {
                coeff_strict.clone()
            };
            strict::strict_mul(&coeff, s, span, &mut mul_diags)
        });
        self.diagnostics.extend(mul_diags);
        scaled
    }

    pub(super) fn combine_mul(&mut self, lt: &Typed, rt: &Typed, span: Span) -> Typed {
        self.combine_mul_with_val(lt, Valuation::constant(), rt, Valuation::constant(), span)
    }

    pub(super) fn combine_mul_with_val(
        &mut self,
        lt: &Typed,
        l_val: Valuation,
        rt: &Typed,
        r_val: Valuation,
        span: Span,
    ) -> Typed {
        if lt.ty.is_op() && rt.ty.is_op() {
            match synth_mul_in(&mut self.module.interner, &self.topo, lt, rt, span) {
                Ok(mut t) => {
                    t.err = weyl_types::mul_err(
                        &ValueInfo::with_err(lt.err.clone(), l_val),
                        &ValueInfo::with_err(rt.err.clone(), r_val),
                    );
                    t
                }
                Err(d) => {
                    self.diagnostics.push(d);
                    lt.clone()
                }
            }
        } else {
            let l_info = if lt.ty.is_zero() && lt.err.is_exact() {
                ValueInfo::exact_zero()
            } else {
                ValueInfo::with_err(lt.err.clone(), l_val)
            };
            let r_info = if rt.ty.is_zero() && rt.err.is_exact() {
                ValueInfo::exact_zero()
            } else {
                ValueInfo::with_err(rt.err.clone(), r_val)
            };
            let err = weyl_types::mul_err(&l_info, &r_info);
            let ty = if rt.ty.is_op() {
                rt.ty.clone()
            } else if lt.ty.is_op() {
                lt.ty.clone()
            } else if let (Ty::Scalar(a), Ty::Scalar(b)) = (&lt.ty, &rt.ty) {
                Ty::Scalar(promote_scalar(*a, *b))
            } else {
                lt.ty.clone()
            };
            Typed::new(ty, err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_powers_follow_the_model_even_for_an_asymmetric_ideal() {
        let trunc = weyl_types::Trunc::box_trunc(&[("t", 5), ("g", 3)]);
        let vars = ["t".into(), "g".into()];
        assert!(!coefficient_known(&trunc, &vars, &[0, 3]));
        assert!(coefficient_known(&trunc, &vars, &[3, 0]));
    }
}
