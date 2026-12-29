//! Theorem 6. Interpret expansion recipes with the same constructors as written
//! expressions. In particular, generated definitions participate in both passes,
//! and every generated assertion is checked before global rules finish.
use super::*;
use crate::expand_model::native::{Core, Plan, Step};

#[derive(Default)]
pub(super) struct Native {
    pub plan: Plan,
    pub sw: BTreeSet<SmolStr>,
    pub nodes: FxHashMap<Span, SyntaxNode>,
    pub definitions: FxHashMap<ItemId, Core>,
    integrations: FxHashMap<ItemId, ast::statement::Expansion>,
    claims: FxHashMap<ItemId, Step>,
}

impl Native {
    /// Keep the structured declaration view available to downstream consumers.
    /// This view is never used to synthesize the type of a generated expression.
    fn term(&self, expr: &Core) -> Term {
        use crate::hir::{Operator, Relation};
        let indexed = |name: &SmolStr, index: Term| Term::Scripted {
            base: Box::new(Term::Name(name.clone())),
            scripts: vec![Script::Sub(vec![index])],
        };
        match expr {
            Core::Written(span) => self.plan.expressions.get(span).map_or_else(
                || self.nodes.get(span).map_or(Term::Unreadable, term::term),
                |expr| self.term(expr),
            ),
            Core::At(_, inner) => self.term(inner),
            Core::Zero => Term::Number("0".into()),
            Core::Ref(name) => Term::Name(name.clone()),
            Core::Member(name, index) => indexed(name, Term::Name(index.clone())),
            Core::Gen(field, axis, site) => {
                let site = match site {
                    SiteExpr::Var(i) | SiteExpr::Raw(i) => Term::Name(i.clone()),
                    SiteExpr::Indexed { prefix, var, delta } => {
                        let mut idx = Term::Name(var.clone());
                        if *delta != 0 {
                            idx = Term::Binary {
                                operator: if *delta > 0 {
                                    Operator::Add
                                } else {
                                    Operator::Subtract
                                },
                                lhs: Box::new(idx),
                                rhs: Box::new(Term::Number(
                                    delta.unsigned_abs().to_string().into(),
                                )),
                            };
                        }
                        indexed(prefix, idx)
                    }
                };
                let axis = match axis {
                    PauliAxis::X => "x",
                    PauliAxis::Y => "y",
                    PauliAxis::Z => "z",
                };
                Term::Scripted {
                    base: Box::new(Term::Name(field.clone())),
                    scripts: vec![
                        Script::Sup(vec![Term::Name(axis.into())]),
                        Script::Sub(vec![site]),
                    ],
                }
            }
            Core::Big {
                product,
                index,
                domain,
                body,
            } => {
                let index = Term::Name(index.clone());
                let binder = match domain {
                    Some(DomainExpr::IncidentEdges { vertex }) => Term::Relation {
                        relation: Relation::Contains,
                        lhs: Box::new(index),
                        rhs: Box::new(Term::Name(vertex.clone())),
                    },
                    Some(DomainExpr::BoundaryEdges { plaquette }) => Term::Relation {
                        relation: Relation::In,
                        lhs: Box::new(index),
                        rhs: Box::new(Term::Name(format!("∂{plaquette}").into())),
                    },
                    Some(DomainExpr::Vertices(lattice)) => Term::Relation {
                        relation: Relation::In,
                        lhs: Box::new(index),
                        rhs: Box::new(Term::Apply {
                            head: Box::new(Term::Name("vertices".into())),
                            square: false,
                            args: vec![Term::Name(lattice.clone())],
                        }),
                    },
                    _ => index,
                };
                Term::Big {
                    product: *product,
                    binders: vec![binder],
                    body: Some(Box::new(self.term(body))),
                }
            }
            Core::Neg(inner) => Term::Negate(Box::new(self.term(inner))),
            Core::Mul(lhs, rhs) => Term::Product(vec![self.term(lhs), self.term(rhs)]),
            Core::Add(lhs, rhs, subtract) => Term::Binary {
                operator: if *subtract {
                    Operator::Subtract
                } else {
                    Operator::Add
                },
                lhs: Box::new(self.term(lhs)),
                rhs: Box::new(self.term(rhs)),
            },
        }
    }
}

impl Elaborator {
    pub(super) fn check_expansion(
        root: &SyntaxNode,
        file: FileId,
        host: Host,
        expansion: &mut crate::expand_model::Expansion,
        without_pcut: &BTreeSet<SmolStr>,
    ) -> Self {
        let mut elab = Elaborator::new(
            file,
            host,
            expansion.model_names(),
            std::mem::take(&mut expansion.morphisms),
        );
        elab.integrations = expansion.integrations.clone();
        elab.native.plan = std::mem::take(&mut expansion.plan);
        elab.native.sw = without_pcut.clone();
        let root = expansion.macro_root.as_ref().unwrap_or(root);
        for node in root.descendants() {
            // A grammar slot and its contents can cover precisely the same bytes.
            // An Operand in the expansion always denotes the inner expression.
            if node.kind() == SyntaxKind::Operand {
                continue;
            }
            elab.native.nodes.entry(node.span(file)).or_insert(node);
        }
        elab.run(root, None);
        elab
    }

    pub(super) fn collect_native(&mut self, stmt: &SyntaxNode, steps: Vec<(Span, Step)>) {
        for (span, step) in steps {
            match step {
                Step::Given(decl) => {
                    if self.primary_qubit.is_none()
                        && matches!(&decl.identity, GivenIdentity::QubitField { .. })
                    {
                        self.primary_qubit = decl.names.first().cloned();
                    }
                    let id = self.alloc_item(Item::Given(*decl), span);
                    self.register_given_symbols(id, span);
                    // Qubit and topology declarations have no second-pass response.
                }
                Step::Define { name, family, expr } => {
                    let index_param = family.as_ref().map(|f| f.var.clone());
                    let domain = family.as_ref().map(|f| self.family_domain(f));
                    let mut head = Term::Name(name.clone());
                    let mut full_name = name.clone();
                    if let Some(index) = &index_param {
                        full_name = SmolStr::new(format!("{name}_{index}"));
                        head = Term::Scripted {
                            base: Box::new(head),
                            scripts: vec![Script::Sub(vec![Term::Name(index.clone())])],
                        };
                    }
                    let body = self.module.exprs.alloc(Expr::Number(0));
                    let decl = DefineDecl {
                        name,
                        index_param,
                        domain,
                        is_function: false,
                        fn_params: Vec::new(),
                        body,
                        heads: vec![head],
                        form: DefinitionForm::Expression(self.native.term(&expr)),
                        family,
                        written: None,
                    };
                    let id = self.bind_define(stmt, decl, full_name, span);
                    self.native.definitions.insert(id, expr);
                }
                Step::Integrate { name, source } => {
                    let method = if self.native.sw.contains(&name) {
                        ExpansionMethod::SchriefferWolff
                    } else {
                        ExpansionMethod::Pcut
                    };
                    let Some(input) = self.native.nodes.get(&source).and_then(|node| {
                        ast::statement::integration_expr(node, name.clone(), method)
                    }) else {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                "expected an integration with a remainder order O(xⁿ)",
                            )
                            .with_primary_label(source, "malformed integration"),
                        );
                        continue;
                    };
                    let id = self.bind_expansion(stmt, name, span);
                    self.native.integrations.insert(id, input);
                }
                Step::Coupling(_) | Step::Condenses { .. } => {
                    let id = self.alloc_item(
                        Item::Claim(ClaimDecl {
                            clauses: Vec::new(),
                            operands: Vec::new(),
                        }),
                        span,
                    );
                    self.native.claims.insert(id, step);
                    self.stmt_item_ids.push((stmt.clone(), Some(id)));
                }
            }
        }
    }

    pub(super) fn check_native_item(&mut self, id: ItemId) -> bool {
        let span = self.module.spans.items[&id];
        if let Some(input) = self.native.integrations.remove(&id) {
            self.elaborate_expansion(input, span, id);
            return true;
        }
        let Some(step) = self.native.claims.remove(&id) else {
            return false;
        };
        let clause = match step {
            Step::Coupling(name) => {
                let props = vec![Property::Hermitian, Property::Local];
                let subject = if self.module.types.named_types.contains_key(&name)
                    || self.define_exprs.contains_key(&name)
                {
                    ClaimSubject::Named
                } else {
                    self.claim_subject(
                        &name,
                        self.native.nodes.get(&span).cloned().as_ref(),
                        &props,
                    )
                };
                self.checked_property(&name, subject, &props, span);
                ClaimKind::Property {
                    targets: vec![Term::Name(name)],
                    properties: props,
                }
            }
            Step::Condenses {
                boundary,
                anyons,
                place,
            } => {
                self.deferred_condenses.push(DeferredCondense {
                    boundary: boundary.clone(),
                    anyons: anyons.clone(),
                    place: Some(place.clone()),
                    span,
                });
                ClaimKind::Condenses {
                    boundary: Term::Name(boundary),
                    condensate: Term::Set(anyons.into_iter().map(Term::Name).collect()),
                    lagrangian_of: None,
                    place: Some(place),
                    under: None,
                }
            }
            _ => unreachable!("only generated claims are queued"),
        };
        self.module.items[id] = Item::Claim(ClaimDecl {
            clauses: vec![clause],
            operands: Vec::new(),
        });
        true
    }

    pub(super) fn elaborate_native(&mut self, expr: &Core, span: Span) -> ExprId {
        match expr {
            Core::At(origin, e) => self.elaborate_native(e, *origin),
            Core::Written(origin) => {
                let Some(node) = self.native.nodes.get(origin).cloned() else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0001,
                            "internal error: missing source expression in native expansion",
                        )
                        .with_primary_label(*origin, "missing syntax node"),
                    );
                    return self.alloc_expr(Expr::Number(0), span);
                };
                self.elaborate_expr(&node)
            }
            Core::Ref(name) => self.elaborate_name_ref(name.clone(), SmallVec::new(), span),
            Core::Zero => {
                let id = self.alloc_expr(Expr::Number(0), span);
                self.module
                    .types
                    .set_expr(id, Typed::exact(Ty::Scalar(ScalarTy::Int)));
                id
            }
            Core::Gen(field, axis, site) => {
                let is_qubit=self.module.symbols.get(field).is_some_and(|s| {
                    matches!(&self.module.items[s.item],Item::Given(g) if matches!(g.identity,GivenIdentity::QubitField{..}))
                });
                if !is_qubit {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!("expected a qubit generator `{field}`"),
                        )
                        .with_primary_label(span, "invalid generated operator"),
                    );
                }
                self.checked_pauli(field.to_string(), *axis, site.clone(), span)
            }
            Core::Member(name, index) => {
                let site = SiteExpr::Var(index.clone());
                self.note_index_use(&site);
                self.elaborate_name_ref(name.clone(), smallvec::smallvec![site], span)
            }
            Core::Big {
                product,
                index,
                domain,
                body,
            } => {
                let domain = domain
                    .clone()
                    .or_else(|| {
                        let Core::Member(name, _) = body.as_ref() else {
                            return None;
                        };
                        let sym = self.module.symbols.get(name)?;
                        let Item::Define(d) = &self.module.items[sym.item] else {
                            return None;
                        };
                        d.domain.clone()
                    })
                    .unwrap_or_else(|| DomainExpr::Named(index.clone()));
                self.checked_big_op(*product, index.clone(), domain, span, |this| {
                    this.elaborate_native(body, span)
                })
            }
            Core::Neg(arg) => {
                let id = self.elaborate_native(arg, span);
                self.checked_neg(id, span)
            }
            Core::Mul(lhs, rhs) => {
                let lhs = self.elaborate_native(lhs, span);
                let rhs = self.elaborate_native(rhs, span);
                self.checked_product(lhs, rhs, span)
            }
            Core::Add(lhs, rhs, subtract) => {
                let lhs = self.elaborate_native(lhs, span);
                let rhs = self.elaborate_native(rhs, span);
                self.checked_add(lhs, rhs, *subtract, span)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_written_node_is_diagnosed() {
        let file = FileId(0);
        let mut elab = Elaborator::new(file, Host::default(), Vec::new(), BTreeMap::new());
        let span = Span::new(file, 0, 0);
        let written = Core::Written(span);
        assert!(matches!(elab.native.term(&written), Term::Unreadable));
        let id = elab.elaborate_native(&written, span);
        assert!(matches!(elab.module.exprs[id], Expr::Number(0)));
        assert!(elab.diagnostics.iter().any(|d| d.code == DiagCode::E0001));
    }

    #[test]
    fn theorem_six_checks_the_tree_independently_of_explain() {
        let file = FileId(0);
        let source = "given Λ : square lattice on a torus (L by L)
define B ≔ gauge ℤ₂ in (paramagnet on vertices(Λ))
";
        let root = weyl_syntax::parse(source, file).syntax();
        let declared = declarations(&root, file).module;
        let sw = BTreeSet::new();
        let plan = crate::expand_model::expand(source, file, &declared, &sw);
        assert_eq!(plan.plan.expressions.len(), 1);
        for corrupt in [false, true] {
            let mut expansion = plan.clone();
            // A blank rendering must preserve both a valid derivation and
            // the error for a deliberately anti-Hermitian expansion.
            expansion.source.clear();
            if corrupt {
                let rhs = expansion.plan.expressions.values_mut().next().unwrap();
                *rhs = Core::Mul(Box::new(Core::Ref("i".into())), Box::new(rhs.clone()));
            }
            let mut checked =
                Elaborator::check_expansion(&root, file, Host::default(), &mut expansion, &sw)
                    .into_result();
            expansion.check_admissibility(&mut checked.module, &mut checked.diagnostics);
            assert_eq!(checked.module.models.len(), 1);
            assert_eq!(checked.module.models[0].admissible, !corrupt);
            if corrupt {
                assert!(checked.diagnostics.iter().any(|d| d.code == DiagCode::E0001
                    && d.reasoning.iter().any(|step| step.rule == "Theorem-6")));
            } else {
                assert!(checked.diagnostics.is_empty(), "{:?}", checked.diagnostics);
            }
        }
    }
}
