use super::*;

impl Expansion {
    pub(crate) fn model_names(&self) -> Vec<SmolStr> {
        self.models
            .iter()
            .map(|(name, _, _)| name.clone())
            .collect()
    }

    /// Core nodes use source positions. Only parameterized macros change them.
    pub fn remap(&self, span: Span) -> Span {
        remap_span_through(&self.macro_chunks, span)
    }

    /// Move every span of a diagnostic from the expansion back to the user's source.
    pub fn remap_diagnostic(&self, mut d: Diagnostic) -> Diagnostic {
        for label in &mut d.labels {
            label.span = self.remap(label.span);
        }
        for step in &mut d.reasoning {
            step.span = step.span.map(|s| self.remap(s));
        }
        d
    }

    /// Theorem 6: give every model definition its `Model[…]` type and compare the erased type
    /// with the type the core rules assigned to the expansion.
    pub fn check_admissibility(&self, hir: &mut HirModule, diagnostics: &mut Vec<Diagnostic>) {
        // A model or Dual-Op whose erasure was never typed cannot pass
        // Theorem 6. Avoid a secondary diagnostic if core checking already
        // failed, but never silently discard a missing operator judgement.
        let checked_op = |name: &str, span: Span, diagnostics: &mut Vec<Diagnostic>| {
            let op = query::define_body(hir, name).and_then(|b| get_op_ty(hir, b));
            if op.is_none() && !diagnostics.iter().any(Diagnostic::is_error) {
                diagnostics.push(
                    Diagnostic::error(DiagCode::E0001,
                        format!("internal compiler error: the expansion of `{name}` has no core operator type"))
                    .with_primary_label(span,"missing core judgement")
                    .with_reasoning("Theorem-6",Some(span),"the expansion must have an operator type before erasure can be checked".to_string())
                );
            }
            op
        };
        let mut infos = Vec::new();
        for (name, model, span) in &self.models {
            let Some(expansion) = checked_op(name, *span, diagnostics) else {
                continue;
            };
            let mut ty = match model.product_type(*span) {
                Ok(ty) => ty,
                Err(d) => {
                    diagnostics.push(*d);
                    continue;
                }
            };
            ty.op = predicted_op(hir, &model.terms, &expansion);
            let admissible = match check_admissible(model.kind, &ty, &expansion, *span) {
                Ok(()) => true,
                Err(d) => {
                    diagnostics.push(*d);
                    false
                }
            };
            infos.push(ModelInfo {
                name: name.clone(),
                ty,
                admissible,
            });
        }
        // `Dual-Op` concludes an operator type directly; it is checked without erasure.
        for (name, op, span) in &self.ops {
            let Some(expansion) = checked_op(name, *span, diagnostics) else {
                continue;
            };
            // A core operand is typed only now: the rule is applied to its type here.
            let concluded = match &op.operand_def {
                Some(src) => {
                    let Some(operand) = checked_op(src, *span, diagnostics) else {
                        continue;
                    };
                    match rule_dual_op("dual", true, &operand, *span) {
                        Ok(ty) => ty,
                        Err(d) => {
                            diagnostics.push(*d);
                            continue;
                        }
                    }
                }
                None => op.ty.clone(),
            };
            let mut predicted = predicted_op(hir, &op.terms, &expansion);
            predicted.herm = concluded.herm;
            predicted.reps.parity = concluded.reps.parity;
            if let Err(d) = check_op_admissible("dual", &predicted, &expansion, *span) {
                diagnostics.push(*d);
            }
        }
        // `Duality(𝔅 → 𝔅′)`: the declared map must be a bond-algebra isomorphism.
        for (name, d, span) in &self.dualities {
            let strings = |fams: Vec<&String>| -> Result<Vec<PauliString>, String> {
                fams.into_iter()
                    .map(|f| family_pauli_string(hir, f).ok_or_else(|| f.clone()))
                    .collect()
            };
            let labels: Vec<(String, String)> = d
                .pairs
                .iter()
                .map(|p| (p.source.clone(), p.image.clone()))
                .collect();
            let generators = strings(d.pairs.iter().map(|p| &p.src_family).collect());
            let images = strings(d.pairs.iter().map(|p| &p.img_family).collect());
            let (generators, images) = match (generators, images) {
                (Ok(g), Ok(i)) => (g, i),
                (Err(f), _) | (_, Err(f)) => {
                    let shown = d
                        .pairs
                        .iter()
                        .find_map(|p| {
                            (p.src_family == f)
                                .then_some(&p.source)
                                .or((p.img_family == f).then_some(&p.image))
                        })
                        .cloned()
                        .unwrap_or_else(|| f.clone());
                    // An ill-typed family already has its core diagnostic.
                    if family_body(hir, &f).is_some_and(|b| get_op_ty(hir, b).is_some()) {
                        diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "cannot check that `{name}` is a bond-algebra isomorphism: `{shown}` is not a single Pauli string"
                                ),
                            )
                            .with_primary_label(*span, "`Duality` is ill-typed here")
                            .with_reasoning(
                                "Duality",
                                Some(*span),
                                "the generators and their images must be products of Pauli operators".to_string(),
                            ),
                        );
                    }
                    continue;
                }
            };
            let translations = if normalise(&d.domain).starts_with("cells(∂") {
                Translations::Chain
            } else {
                Translations::Plane
            };
            if let Err(e) =
                check_bond_isomorphism(name, &labels, &generators, &images, translations, *span)
            {
                diagnostics.push(*e);
            }
        }
        hir.models = infos;
        hir.constructs = self.constructs.clone();
        hir.topo_defs = self.topo_defs.clone();
        hir.modular_orders = self.modular_orders.clone();
        hir.expanded_source = Some(self.source.clone());
    }
}

/// The conclusion of a combinator rule as an operator type: Hermitian, graded by the families
/// its terms sum over. Fields the rule does not fix are taken from the expansion.
fn predicted_op(hir: &HirModule, terms: &[MTerm], expansion: &OpTy) -> OpTy {
    let mut predicted = expansion.clone();
    predicted.herm = Herm::Herm;
    let family_grades: Option<Vec<GradeSet>> = terms
        .iter()
        .map(|t| {
            let fam = t.family.as_ref()?;
            let base = fam.split('_').next().unwrap_or(fam);
            let body = query::define_body(hir, fam).or_else(|| query::define_body(hir, base))?;
            get_op_ty(hir, body).map(|op| op.reps.pauli)
        })
        .collect();
    if let Some(grades) = family_grades
        && let Some((first, rest)) = grades.split_first()
    {
        predicted.reps.pauli = rest.iter().fold(first.clone(), |acc, g| acc.union(g));
    }
    predicted
}

/// Body of a family definition (`D_i ≔ … for i ∈ X`), by full or base name.
fn family_body(hir: &HirModule, family: &str) -> Option<crate::hir::ExprId> {
    let base = family.split('_').next().unwrap_or(family);
    query::define_body(hir, family).or_else(|| query::define_body(hir, base))
}

/// A family member as a phased Pauli string at the reference cell, unfolding references to
/// other families (whose translation the core already accounts for in the grade).
fn family_pauli_string(hir: &HirModule, family: &str) -> Option<PauliString> {
    fn go(hir: &HirModule, id: crate::hir::ExprId, depth: u32) -> Option<PauliString> {
        if depth > 16 {
            return None;
        }
        if let Some(found) = query::pauli_expr_phase(hir, id) {
            return Some(found);
        }
        // A reference to another family: its factors at this placement come from the core
        // type of the reference, its phase from the family's own body.
        if let crate::hir::Expr::Ref { name, .. } = &hir.exprs[id]
            && let Some(fam) = query::family(hir, name)
        {
            let op = get_op_ty(hir, id)?;
            let GradeSet::Single(g) = &op.reps.pauli else {
                return None;
            };
            let body = query::define_body(hir, &fam.base)
                .or_else(|| query::define_body(hir, &fam.name))?;
            let (phase, _) = go(hir, body, depth + 1)?;
            return Some((phase, g.factors.clone()));
        }
        None
    }
    go(hir, family_body(hir, family)?, 0)
}
