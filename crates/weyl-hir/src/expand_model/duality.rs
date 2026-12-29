use super::*;

impl Expander {
    /// Whether the map is `dual of … under D` for a duality `D` declared in this file.
    pub(super) fn uses_declared_duality(&self, parsed: &ParsedModelMorphism) -> bool {
        matches!(&parsed.map, TheoryMorphism::Dual { duality, .. }
            if self.dualities.contains_key(duality.as_str()))
    }

    /// Summand of a generator with its index renamed to `#`, unfolding family references
    /// (`P_i` → its body), and the domain of the unfolded family, if any.
    fn canon(&self, summand: &str, index: &str) -> (String, Option<String>) {
        let mut text = rename_index(summand, index, "#");
        let mut domain = None;
        for _ in 0..8 {
            let compact: String = text.split_whitespace().collect();
            let Some((base, arg)) = compact.split_once('_') else {
                break;
            };
            if arg != "#" && arg != "{#}" {
                break;
            }
            let Some((fi, body, dom)) = self.family_bodies.get(base) else {
                break;
            };
            text = rename_index(body, fi, "#");
            domain = Some(normalise(dom));
        }
        (
            normalise_shift(&text.split_whitespace().collect::<String>()),
            domain,
        )
    }

    /// Whether a coefficient is a scalar: a number or a parameter, never an operator.
    fn is_scalar_text(&self, text: &str) -> bool {
        let t = text.trim();
        !t.is_empty()
            && !t.contains(['_', 'Σ', '∏', '^'])
            && !self
                .field
                .as_ref()
                .is_some_and(|f| t.starts_with(f.as_str()))
            && !self.models.contains_key(t)
            && !self.ops.contains_key(t)
            && !self.core_defs.contains_key(t)
    }

    /// Decompose an operand into `± coeff · Σ_i body` terms. `false` if some part is not a
    /// scalar multiple of a summed family.
    fn split_terms(
        &self,
        node: &Operand,
        sign: i64,
        coeff: &[Factor],
        out: &mut Vec<MTerm>,
        depth: u32,
    ) -> bool {
        if depth > 32 {
            return false;
        }
        let children = &node.parts;
        match &node.shape {
            OperandShape::Paren if children.len() == 1 => {
                self.split_terms(&children[0], sign, coeff, out, depth + 1)
            }
            OperandShape::Signed { negative } => {
                let Some(inner) = children.first() else {
                    return false;
                };
                let sign = if *negative { -sign } else { sign };
                self.split_terms(inner, sign, coeff, out, depth + 1)
            }
            OperandShape::Binary(op) => {
                let [lhs, rhs] = children.as_slice() else {
                    return false;
                };
                match op {
                    Some(Operator::Add) => {
                        self.split_terms(lhs, sign, coeff, out, depth + 1)
                            && self.split_terms(rhs, sign, coeff, out, depth + 1)
                    }
                    Some(Operator::Subtract) => {
                        self.split_terms(lhs, sign, coeff, out, depth + 1)
                            && self.split_terms(rhs, -sign, coeff, out, depth + 1)
                    }
                    Some(Operator::Dot | Operator::Star) => {
                        let (scalar, rest) = if self.is_scalar_text(&lhs.text) {
                            (lhs, rhs)
                        } else if self.is_scalar_text(&rhs.text) {
                            (rhs, lhs)
                        } else {
                            return false;
                        };
                        let mut c = coeff.to_vec();
                        c.push(scalar.into());
                        self.split_terms(rest, sign, &c, out, depth + 1)
                    }
                    _ => false,
                }
            }
            OperandShape::Juxtaposed => {
                let Some((last, scalars)) = children.split_last() else {
                    return false;
                };
                let texts: Vec<Factor> = scalars.iter().map(Factor::from).collect();
                if !texts.iter().all(|t| self.is_scalar_text(&t.text)) {
                    return false;
                }
                let mut c = coeff.to_vec();
                c.extend(texts);
                self.split_terms(last, sign, &c, out, depth + 1)
            }
            OperandShape::Sum => {
                out.push(MTerm {
                    sign,
                    coeff: coeff.to_vec(),
                    fam: Fam::Core,
                    expr: Core::Written(node.span),
                    text: node.text.clone(),
                    family: None,
                });
                true
            }
            OperandShape::Name => {
                let name = SmolStr::new(&node.text);
                let named = self
                    .models
                    .get(&name)
                    .map(|m| m.terms.clone())
                    .or_else(|| self.ops.get(&name).map(|o| o.terms.clone()));
                if let Some(terms) = named {
                    out.extend(terms.into_iter().map(|mut t| {
                        t.sign *= sign;
                        t.coeff.splice(0..0, coeff.iter().cloned());
                        t
                    }));
                    return true;
                }
                match self.core_defs.get(&name).cloned() {
                    Some(def) => self.split_terms(&def, sign, coeff, out, depth + 1),
                    None => false,
                }
            }
            _ => false,
        }
    }

    /// `dual of a under D` for a declared duality: each summed generator is replaced by its
    /// image, coefficient by coefficient. What `D` does to a topological order is not part of
    /// its declaration, so the conclusion is `Dual-Op` even for a model operand.
    pub(super) fn eval_declared_dual(
        &mut self,
        operand: &Operand,
        name: &str,
        d: &DualityVal,
        span: Span,
    ) -> Val {
        let mut terms = Vec::new();
        let (decomposed, text) = if operand.has_construction() {
            match self.eval(operand) {
                Val::Model(m) => {
                    terms = m.terms;
                    (true, render_terms(&terms))
                }
                Val::Op(o) => {
                    terms = o.terms;
                    (true, render_terms(&terms))
                }
                Val::Failed => return Val::Failed,
                _ => {
                    self.error(
                        span,
                        "Dual",
                        format!(
                            "`{}` is not an operator of a bond algebra",
                            operand.text.clone()
                        ),
                    );
                    return Val::Failed;
                }
            }
        } else {
            let ok = self.split_terms(operand, 1, &[], &mut terms, 0);
            (ok, operand.text.clone())
        };
        let mut image = Vec::with_capacity(terms.len());
        let mut in_domain = decomposed;
        let domain = normalise(&d.domain);
        for t in &terms {
            let Some((index, body)) = split_sum(&t.text) else {
                in_domain = false;
                continue;
            };
            let (key, fam_domain) = self.canon(&body, &index);
            let pair = d.pairs.iter().find(|p| p.key == key);
            match pair {
                Some(p) if fam_domain.as_ref().is_none_or(|f| *f == domain) => {
                    image.push(MTerm {
                        sign: t.sign,
                        coeff: t.coeff.clone(),
                        fam: Fam::Core,
                        expr: Core::family(&p.img_family, &d.index).at(span),
                        text: format!("Σ_{} {}", d.index, p.img_family),
                        family: Some(SmolStr::new(&p.img_family)),
                    });
                }
                _ => in_domain = false,
            }
        }
        // The operand's type is that of its core expression: a named definition, or a hidden
        // one carrying the operand.
        let core = operand.unparenthesized();
        let named = SmolStr::new(&core.text);
        let operand_def = if core.shape == OperandShape::Name
            && (self.models.contains_key(&named)
                || self.ops.contains_key(&named)
                || self.core_defs.contains_key(&named))
        {
            named
        } else {
            self.hidden_counter += 1;
            let hidden = self.fresh_name(&format!("DualSrc{}", self.hidden_counter));
            let expr = if operand.has_construction() {
                Core::terms(&terms)
            } else {
                Core::Written(operand.span)
            };
            self.before(
                operand.span,
                Step::Define {
                    name: SmolStr::new(&hidden),
                    family: None,
                    expr,
                },
            );
            self.pre_lines.push(format!("define {hidden} ≔ {text}"));
            SmolStr::new(hidden)
        };
        let lattice = self
            .lattices
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| SmolStr::new("Λ"));
        // The operand type is read from the core after expansion; the rule is applied again
        // there with it.
        match rule_dual_op(name, in_domain, &hermitian_op_skeleton(), span) {
            Ok(ty) => Val::Op(OpVal {
                terms: image,
                ty,
                lattice,
                operand_def: Some(operand_def),
            }),
            Err(e) => {
                self.diagnostics.push(*e);
                Val::Failed
            }
        }
    }

    /// `define D ≔ duality g₁ ↦ g₁′, … for i ∈ X`: generate the generator and image families and
    /// register `D`. That it is an isomorphism is checked once the families are typed.
    pub(super) fn declare_duality(
        &mut self,
        lhs: &str,
        rhs: &Operand,
        binder: Option<&FamilyIndex>,
        span: Span,
    ) {
        let reject = |this: &mut Self, msg: String| {
            this.error(span, "Duality", msg);
            this.pre_lines.clear();
            this.replace_stmt(span, &format!("-- {lhs} : duality rejected"));
        };
        let operands = rhs.parts.as_slice();
        let seps: &[Link] = match &rhs.shape {
            OperandShape::Construction { links, .. } => links,
            _ => &[],
        };
        let well_formed = !operands.is_empty()
            && operands.len().is_multiple_of(2)
            && seps.len() + 1 == operands.len()
            && seps.iter().enumerate().all(|(k, s)| {
                *s == if k % 2 == 0 {
                    Link::MapsTo
                } else {
                    Link::Comma
                }
            });
        if !well_formed {
            return reject(
                self,
                "expected `duality g₁ ↦ D(g₁), g₂ ↦ D(g₂), … for i ∈ cells(∂Λ)`".to_string(),
            );
        }
        if operands
            .iter()
            .any(|o| matches!(o.shape, OperandShape::Binary(_)))
        {
            return reject(
                self,
                format!(
                    "`{lhs}`: each generator and each image of a duality is a single Pauli string, \
                     not a sum or other compound expression"
                ),
            );
        }
        let Some(binder) = binder else {
            return reject(
                self,
                "a duality needs the index domain of its generators: `… for i ∈ cells(∂Λ)`"
                    .to_string(),
            );
        };
        let (index, domain) = (binder.var.to_string(), domain_text(binder));
        let base: String = lhs.chars().filter(|c| c.is_alphanumeric()).collect();
        let base = if base.is_empty() {
            "D".to_string()
        } else {
            base
        };
        let mut pairs: Vec<DualPair> = Vec::new();
        for (k, pair) in operands.chunks(2).enumerate() {
            let (source, image) = (pair[0].text.clone(), pair[1].text.clone());
            if pair[0].has_construction() || pair[1].has_construction() {
                return reject(
                    self,
                    format!("the generator `{source} ↦ {image}` must be a core operator"),
                );
            }
            let (key, fam_domain) = self.canon(&source, &index);
            if let Some(f) = fam_domain
                && f != normalise(&domain)
            {
                return reject(
                    self,
                    format!("the generator `{source}` is not indexed by `{domain}`"),
                );
            }
            if pairs.iter().any(|p| p.key == key) {
                return reject(self, format!("the generator `{source}` is mapped twice"));
            }
            let src_family = self.ensure_family(
                &format!("{base}src{}", k + 1),
                &index,
                &source,
                binder.clone(),
                Core::Written(pair[0].span),
            );
            let img_family = self.ensure_family(
                &format!("{base}img{}", k + 1),
                &index,
                &image,
                binder.clone(),
                Core::Written(pair[1].span),
            );
            pairs.push(DualPair {
                key,
                source,
                image,
                src_family,
                img_family,
            });
        }
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre);
        let listed: Vec<String> = pairs
            .iter()
            .map(|p| format!("{} ↦ {}", p.src_family, p.img_family))
            .collect();
        self.constructs.push(Construct {
            name: SmolStr::new(lhs),
            kind: SmolStr::new("duality"),
            source: rhs.text.clone(),
            expansion: format!("{} for {index} ∈ {domain}", listed.join(", ")),
            span: rhs.span,
        });
        self.replace_stmt(
            span,
            &format!(
                "-- {lhs} : bond-algebra duality {} for {index} ∈ {domain}",
                listed.join(", ")
            ),
        );
        let val = DualityVal {
            pairs,
            index,
            domain,
        };
        let name = SmolStr::new(lhs);
        self.dualities.insert(name.clone(), val.clone());
        self.duality_order.push((name, val, span));
    }

    pub(super) fn eval_couple(&mut self, operands: &[Operand], span: Span) -> Val {
        let Some((v_node, model_nodes)) = operands.split_last() else {
            self.error(span, "Couple", "expected `couple M₁, M₂ by V`".to_string());
            return Val::Failed;
        };
        if model_nodes.is_empty() {
            self.error(span, "Couple", "expected `couple M₁, M₂ by V`".to_string());
            return Val::Failed;
        }
        let mut acc: Option<ModelVal> = None;
        for node in model_nodes {
            let m = match self.eval(node) {
                Val::Model(m) => m,
                Val::Failed => return Val::Failed,
                _ => {
                    self.error(
                        span,
                        "Couple",
                        format!("`{}` is not a model", node.text.clone()),
                    );
                    return Val::Failed;
                }
            };
            acc = Some(match acc {
                None => m,
                // One system carrying the terms of both models.
                Some(a) => self.add_model(a, m, 1),
            });
        }
        let model = acc.expect("at least one model operand");
        let coupling = self
            .models
            .get(v_node.text.as_str())
            .filter(|v| {
                v.ty.lattice == model.ty.lattice
                    && v.terms.iter().all(|term| {
                        matches!(
                            term.fam,
                            Fam::Star(_) | Fam::Plaquette(_) | Fam::Polarized(..)
                        ) && model.terms.iter().any(|t| t.fam == term.fam)
                    })
            })
            .cloned();
        // The coupling is hoisted into a definition so T-Ham checks its premises.
        let Some(v_text) = self.core_text(v_node) else {
            return Val::Failed;
        };
        let hoisted = v_node.shape == OperandShape::Paren || v_text.contains(' ');
        let v_name = if hoisted {
            self.hidden_counter += 1;
            let name = self.fresh_name(&format!("Vc{}", self.hidden_counter));
            self.before(
                v_node.span,
                Step::Define {
                    name: SmolStr::new(&name),
                    family: None,
                    expr: Core::Written(v_node.span),
                },
            );
            self.pre_lines.push(format!("define {name} ≔ {v_text}"));
            name
        } else {
            v_text.clone()
        };
        self.after(v_node.span, Step::Coupling(SmolStr::new(&v_name)));
        self.post_lines
            .push(format!("claim  {v_name} : Hermitian, local"));
        let ty = match rule_couple(
            &model.ty,
            &hermitian_op_skeleton(),
            &v_name,
            coupling.as_ref().and(model.ty.symmetry.clone()),
            i32::MAX,
            span,
        ) {
            Ok(ty) => ty,
            Err(d) => {
                self.diagnostics.push(*d);
                return Val::Failed;
            }
        };
        let mut terms = model.terms;
        if let Some(v) = coupling {
            terms.extend(v.terms);
        } else {
            terms.push(MTerm {
                sign: 1,
                coeff: Vec::new(),
                fam: Fam::Core,
                expr: if hoisted {
                    Core::Ref(SmolStr::new(&v_name)).at(v_node.span)
                } else {
                    Core::Written(v_node.span)
                },
                text: v_name,
                family: None,
            });
        }
        Val::Model(ModelVal {
            terms,
            ty,
            layers: model.layers,
            kind: "couple",
        })
    }
}
