use super::*;

impl Expander {
    pub(super) fn flush_lines(&mut self, lines: Vec<String>) {
        if lines.is_empty() {
            return;
        }
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        for line in lines {
            self.out.push_str(&line);
            self.out.push('\n');
        }
    }

    /// Explain view of `span`. Resolution uses the expression plan keyed by the
    /// original operand span, independent of the printed names and spacing.
    fn respelled(&self, span: Span, hoisted: &[(Span, String)]) -> String {
        let mut inside: Vec<&(Span, String)> = hoisted
            .iter()
            .filter(|(at, _)| span.start <= at.start && at.end <= span.end)
            .collect();
        inside.sort_by_key(|(at, _)| at.start);
        let mut text = String::new();
        let mut cursor = span.start as usize;
        for (at, name) in inside {
            text.push_str(&self.source[cursor..at.start as usize]);
            text.push_str(name);
            cursor = at.end as usize;
        }
        text.push_str(&self.source[cursor..span.end as usize]);
        text
    }

    /// `integrate out` written inside a larger expression: the expansion is bound to a
    /// name of its own ahead of the statement, and the expression reads that name.
    fn hoist_integrations(
        &mut self,
        node: &Operand,
        outermost: bool,
        hoisted: &mut Vec<(Span, String)>,
    ) -> Operand {
        let parts: Vec<Operand> = node
            .parts
            .iter()
            .map(|part| self.hoist_integrations(part, false, hoisted))
            .collect();
        if parts == node.parts && outermost {
            return node.clone();
        }
        let mut written = Operand {
            parts,
            ..node.clone()
        };
        if written.parts != node.parts {
            written.text = self.respelled(node.span, hoisted).trim().to_string();
        }
        let integration =
            matches!(&node.shape, OperandShape::Construction { head, .. } if head == "integrate");
        if outermost || !integration {
            return written;
        }
        let name = self.fresh_name("Heff");
        let statement = std::mem::replace(&mut self.current_name, SmolStr::new(&name));
        let value = self.eval(&written);
        self.current_name = statement;
        let Val::Integrate {
            method,
            around,
            of,
            order,
        } = value
        else {
            return written;
        };
        self.before(
            node.span,
            Step::Integrate {
                name: SmolStr::new(&name),
                source: node.span,
            },
        );
        self.plan
            .expressions
            .insert(node.span, Core::Ref(SmolStr::new(&name)));
        self.pre_lines.push(format!(
            "expand {name} ≔ {method} of {of} around {around} to {order}"
        ));
        hoisted.retain(|(at, _)| !(node.span.start <= at.start && at.end <= node.span.end));
        hoisted.push((node.span, name.clone()));
        Operand {
            text: name.clone(),
            span: node.span,
            shape: OperandShape::Name,
            parts: Vec::new(),
            words: vec![SmolStr::new(&name)],
        }
    }

    /// Keep a stretch of the source, reading every bound `integrate out` by its name.
    fn keep_text(&mut self, span: Span, hoisted: &[(Span, String)]) {
        let within = |at: &Span| span.start <= at.start && at.end <= span.end;
        if hoisted.iter().any(|(at, _)| within(at)) {
            let text = self.respelled(span, hoisted);
            self.out.push_str(&text);
        } else {
            let text = self.source[span.start as usize..span.end as usize].to_string();
            self.out.push_str(&text);
        }
    }

    /// Keep a statement as written, reading every bound `integrate out` by its name.
    fn keep_stmt(&mut self, stmt: Span, hoisted: &[(Span, String)]) {
        if hoisted.is_empty() {
            self.copy_stmt(stmt);
            return;
        }
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre);
        let text = self.respelled(stmt, hoisted);
        self.replace_stmt(stmt, text.trim_end());
    }

    /// Replace a statement by generated text, keeping its trailing line break.
    pub(super) fn replace_stmt(&mut self, stmt: Span, text: &str) {
        let original = &self.source[stmt.start as usize..stmt.end as usize];
        let trailing = &original[original.trim_end().len()..];
        let replaced = format!("{text}{trailing}");
        self.out.push_str(&replaced);
    }

    fn copy_stmt(&mut self, stmt: Span) {
        let text = self.source[stmt.start as usize..stmt.end as usize].to_string();
        self.out.push_str(&text);
    }

    /// The condensation claim a model type makes about its own definition, if its fixed
    /// point can be stated as parameter values.
    fn refinement_claims(&mut self, name: &str, m: &ModelVal) -> Vec<String> {
        let Some(topo) = &m.ty.topo else {
            return Vec::new();
        };
        if topo
            .fixed_point
            .iter()
            .any(|c| !matches!(c, FixedPointCondition::ParameterZero(_)))
        {
            return Vec::new();
        }
        m.ty.condensates
            .iter()
            .map(|c| {
                let (bdy, anyons) = (&c.boundary, &c.anyons);
                let place = if topo.fixed_point.is_empty() {
                    CondensationPlace::FixedPoint(name.into())
                } else {
                    let point = topo
                        .fixed_point
                        .iter()
                        .filter_map(|c| match c {
                            FixedPointCondition::ParameterZero(p) => Some((
                                p.clone(),
                                crate::hir::PointValue::Exact(weyl_num::Rational::zero()),
                            )),
                            _ => None,
                        })
                        .collect();
                    CondensationPlace::Point {
                        point,
                        within: Some(name.into()),
                    }
                };
                self.after(
                    self.statement,
                    Step::Condenses {
                        boundary: bdy.clone(),
                        anyons: anyons.clone(),
                        place,
                    },
                );
                if topo.fixed_point.is_empty() {
                    format!(
                        "claim  {bdy} condenses {} at fixed point of {name}",
                        anyon_set_text(anyons)
                    )
                } else {
                    format!(
                        "claim  {bdy} condenses {} at {} in {name}",
                        anyon_set_text(anyons),
                        topo.conditions_text()
                    )
                }
            })
            .collect()
    }

    fn define_stmt(&mut self, decl: &DefineDecl, stmt: Span) {
        let span = stmt;
        let (Some(written), [_]) = (&decl.written, decl.heads.as_slice()) else {
            self.copy_stmt(stmt);
            return;
        };
        let lhs = written.head.as_str();
        let name = written.head.clone();
        self.current_name = name.clone();
        let mut hoisted = Vec::new();
        let body = self.hoist_integrations(&written.body, true, &mut hoisted);
        let rhs = &body;
        let constructed = rhs.has_construction();
        let before = self.diagnostics.len();
        let outer = matches!(rhs.shape, OperandShape::Construction { .. });
        if matches!(&rhs.shape, OperandShape::Construction { head, .. } if head == "duality") {
            self.plan.omit.insert(stmt.start);
            self.declare_duality(lhs, rhs, decl.family.as_ref(), span);
            return;
        }
        if !outer && nested_duality(rhs) {
            self.error(
                span,
                "Duality",
                format!(
                    "`{lhs}`: each generator and each image of a duality is a single Pauli string, \
                     not a sum or other compound expression"
                ),
            );
            self.plan.omit.insert(stmt.start);
            self.replace_stmt(stmt, &format!("-- {lhs} : duality rejected"));
            return;
        }
        let map = match &decl.form {
            DefinitionForm::Expression(term) => model_morphism(term, rhs),
            _ => None,
        };
        // The core elaborator resolves abstract models. Concrete models must still
        // pass the gauge or bond-algebra rule and produce their microscopic terms.
        if let Some(parsed) = &map
            && !parsed.requires_expansion
            && let Some(src) = parsed.map.source_name()
            && !self.models.contains_key(src)
            && !self.matters.contains_key(src)
            && !self.ops.contains_key(src)
            && !self.uses_declared_duality(parsed)
        {
            self.keep_stmt(stmt, &hoisted);
            return;
        }
        let val = self.eval(rhs);
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre);
        match val {
            Val::Model(m) => {
                if let Some(parsed) = map {
                    self.morphisms.insert(stmt.start, parsed.map);
                }
                if constructed {
                    self.plan
                        .expressions
                        .insert(rhs.span, Core::terms(&m.terms));
                    self.replace_stmt(stmt, &format!("define {lhs} ≔ {}", render_terms(&m.terms)));
                } else {
                    self.keep_stmt(stmt, &hoisted);
                }
                // A composite definition states its own fixed point; a single construction
                // already queued the claim for its refinement.
                if m.kind == "sum" {
                    let claims = self.refinement_claims(lhs, &m);
                    self.post_lines.extend(claims);
                }
                self.models.insert(name.clone(), m.clone());
                self.model_order.push((name, m, span));
            }
            // An operator of a bond algebra: core terms, an `Op` type, no model registration.
            Val::Op(o) => {
                // The provenance `dual of X under D` is kept: the map is the same bond-algebra
                // isomorphism, only its conclusion is an operator rather than a model.
                if let Some(parsed) = map {
                    self.morphisms.insert(stmt.start, parsed.map);
                }
                if constructed {
                    self.plan
                        .expressions
                        .insert(rhs.span, Core::terms(&o.terms));
                    self.replace_stmt(stmt, &format!("define {lhs} ≔ {}", render_terms(&o.terms)));
                } else {
                    self.keep_stmt(stmt, &hoisted);
                }
                self.ops.insert(name.clone(), o.clone());
                self.op_order.push((name, o, span));
            }
            Val::Matter(m) => {
                self.plan.omit.insert(stmt.start);
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- {lhs} : matter model on {} with on-site ℤ₂ symmetry (realised on the lattice after gauging)",
                        m.ty.algebra.on(&m.ty.lattice)
                    ),
                );
                self.matters.insert(name, m);
            }
            Val::Modular(t) => {
                self.plan.omit.insert(stmt.start);
                let desc = t.description();
                self.replace_stmt(stmt, &format!("-- {lhs} : topological order {desc}"));
                self.topo_defs.push(TopoDef {
                    name: name.clone(),
                    description: desc,
                    anyons: (0..t.rank()).map(|a| SmolStr::new(t.label(a))).collect(),
                });
                self.modular_orders.insert(name, t);
            }
            Val::Topo(t) => {
                self.plan.omit.insert(stmt.start);
                let anyons: Vec<SmolStr> = t
                    .anyons()
                    .iter()
                    .map(|&a| SmolStr::new(t.anyon_name(a)))
                    .collect();
                let listed: Vec<&str> = anyons.iter().map(SmolStr::as_str).collect();
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- {lhs} : topological order {} with anyons {{{}}}",
                        t.name,
                        listed.join(", ")
                    ),
                );
                self.topo_defs.push(TopoDef {
                    name: name.clone(),
                    description: t.name.to_string(),
                    anyons,
                });
                self.topos.insert(name, t);
            }
            Val::Integrate {
                method,
                around,
                of,
                order,
            } => {
                self.plan.omit.insert(stmt.start);
                self.before(
                    stmt,
                    Step::Integrate {
                        name: name.clone(),
                        source: rhs.span,
                    },
                );
                self.replace_stmt(
                    stmt,
                    &format!("expand {lhs} ≔ {method} of {of} around {around} to {order}"),
                );
            }
            Val::Core(_) | Val::Failed => {
                if constructed && self.diagnostics.len() == before {
                    self.error(
                        span,
                        "Construct",
                        "this construction cannot be used inside a larger core expression"
                            .to_string(),
                    );
                }
                if constructed {
                    self.plan.omit.insert(stmt.start);
                    self.plan.after.remove(&stmt.start);
                    self.post_lines.clear();
                    self.replace_stmt(stmt, &format!("-- {lhs} : construction rejected"));
                } else {
                    self.keep_stmt(stmt, &hoisted);
                }
            }
        }
    }

    /// Rewrite the constructions inside a claim; an equation between two topological orders
    /// is decided here.
    fn claim_stmt(&mut self, decl: &ClaimDecl, stmt: Span) {
        let span = stmt;
        self.current_name = SmolStr::new("claim");
        let before = self.diagnostics.len();
        let mut hoisted = Vec::new();
        let sides: Vec<Operand> = decl
            .operands
            .iter()
            .map(|side| self.hoist_integrations(side, false, &mut hoisted))
            .collect();
        let vals: Vec<(&Operand, Val)> = sides
            .iter()
            .filter(|side| side.has_construction())
            .map(|side| {
                let v = self.eval(side);
                (side, v)
            })
            .collect();
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre);

        // `claim 𝒞₁ = 𝒞₂` between topological orders: equality up to relabelling of anyons.
        let all_sides: Vec<Val> = sides
            .iter()
            .map(|side| {
                match vals
                    .iter()
                    .find(|(evaluated, _)| evaluated.span == side.span)
                {
                    Some((_, v)) => v.clone(),
                    None => self.eval(side),
                }
            })
            .collect();
        if let [Val::Topo(a), Val::Topo(b)] = all_sides.as_slice() {
            self.plan.omit.insert(stmt.start);
            if a.is_isomorphic(b) {
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- verified: {} ≅ {} as braided fusion categories",
                        a.name, b.name
                    ),
                );
            } else {
                self.diagnostics.push(
                    weyl_syntax::ClaimFailure::Refuted(DiagCode::E0341).diagnostic(
                        format!(
                            "{} and {} are different topological orders ({} and {} anyons; fusion rules or spins differ)",
                            a.name,
                            b.name,
                            a.dim(),
                            b.dim()
                        ),
                    )
                    .with_primary_label(span, "not equivalent"),
                );
                self.replace_stmt(stmt, "-- claim rejected");
            }
            return;
        }
        if self.diagnostics.len() > before {
            self.plan.omit.insert(stmt.start);
            self.plan.after.remove(&stmt.start);
            self.post_lines.clear();
            self.replace_stmt(stmt, "-- claim rejected");
            return;
        }

        // Splice the expansions into the statement text.
        let mut cursor = stmt.start;
        for (node, val) in &vals {
            let terms = match val {
                Val::Model(m) => &m.terms,
                Val::Op(o) => &o.terms,
                _ => continue,
            };
            self.plan.expressions.insert(node.span, Core::terms(terms));
            self.keep_text(Span::new(self.file, cursor, node.span.start), &hoisted);
            let node_text = &self.source[node.span.start as usize..node.span.end as usize];
            let kept = node_text.trim_end().len();
            let spliced = format!("({}){}", render_terms(terms), &node_text[kept..]);
            self.out.push_str(&spliced);
            cursor = node.span.end;
        }
        self.keep_text(Span::new(self.file, cursor, stmt.end), &hoisted);
    }

    pub(super) fn run(mut self, declared: &HirModule) -> Expansion {
        self.declare(declared);
        self.scan(declared);
        let mut statements: Vec<(Span, Option<&Item>)> = Vec::new();
        for (item, span) in declared.statements() {
            if statements.last().is_none_or(|(last, _)| *last != span) {
                statements.push((span, Some(item)));
            }
        }
        for stray in &declared.stray_constructions {
            if !statements.iter().any(|(span, _)| span == stray) {
                statements.push((*stray, None));
            }
        }
        statements.sort_by_key(|(span, _)| span.start);
        let mut cursor = 0u32;
        for (span, item) in statements {
            if span.start < cursor {
                continue;
            }
            if span.start > cursor {
                let between = self.source[cursor as usize..span.start as usize].to_string();
                self.out.push_str(&between);
            }
            cursor = span.end;
            self.statement = span;
            self.origin = span;
            let post = std::mem::take(&mut self.post_lines);
            self.flush_lines(post);
            match item {
                Some(Item::Define(decl)) => self.define_stmt(decl, span),
                Some(Item::Claim(decl)) => self.claim_stmt(decl, span),
                _ if declared.stray_constructions.contains(&span) => {
                    self.error(
                        span,
                        "Construct",
                        "high-level constructions are written in `define` and `claim` statements"
                            .to_string(),
                    );
                    self.copy_stmt(span);
                }
                _ => self.copy_stmt(span),
            }
        }
        let rest = self.source[cursor as usize..].to_string();
        if !rest.is_empty() {
            self.out.push_str(&rest);
        }
        let post = std::mem::take(&mut self.post_lines);
        self.flush_lines(post);

        // The excitation map the constructions carry in their types.
        if !self.has_topo_given && !self.gauge_fields.is_empty() {
            let count = self.gauge_fields.len();
            let theory = format!("D({})", vec!["ℤ₂"; count].join(" × "));
            let mut by_anyon: Vec<(String, Vec<String>)> = Vec::new();
            for (index, label, family) in &self.excitation_map {
                let anyon = if count == 1 {
                    label.clone()
                } else {
                    AbelianDouble::layer_label(label, *index)
                };
                match by_anyon.iter_mut().find(|(a, _)| a == &anyon) {
                    Some((_, fams)) => fams.push(family.clone()),
                    None => by_anyon.push((anyon, vec![family.clone()])),
                }
            }
            let map: Vec<String> = by_anyon
                .iter()
                .map(|(a, fams)| {
                    format!(
                        "{a} ↔ {}",
                        fams.iter()
                            .map(|f| format!("{f} = −1"))
                            .collect::<Vec<_>>()
                            .join(" or ")
                    )
                })
                .collect();
            let name = self.fresh_name("𝒞");
            let excitations = by_anyon
                .into_iter()
                .map(|(a, families)| crate::hir::Excitation {
                    anyon: SmolStr::new(a),
                    detectors: families
                        .into_iter()
                        .map(|f| crate::hir::Detector {
                            family: SmolStr::new(f),
                            value: Some("-1".into()),
                        })
                        .collect(),
                })
                .collect();
            let origin = self
                .constructs
                .iter()
                .find(|c| c.kind == "gauge")
                .map_or(self.statement, |c| c.span);
            self.after(
                origin,
                Step::Given(Box::new(crate::hir::GivenDecl {
                    kind: weyl_types::Kind::Topo,
                    names: vec![SmolStr::new(&name)],
                    identity: GivenIdentity::TopoOrder {
                        group: vec!["ℤ₂".into(); count],
                        excitations,
                    },
                })),
            );
            self.flush_lines(vec![format!(
                "given  {name} : topological order {theory} with {}",
                map.join(", ")
            )]);
        }

        Expansion {
            source: self.out,
            constructs: self.constructs,
            topo_defs: self.topo_defs,
            modular_orders: self.modular_orders,
            diagnostics: self.diagnostics,
            plan: self.plan,
            macro_root: None,
            macro_chunks: Vec::new(),
            models: self.model_order,
            ops: self.op_order,
            dualities: self.duality_order,
            morphisms: self.morphisms,
            integrations: self.integrations,
        }
    }
}
