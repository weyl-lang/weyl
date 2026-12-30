use super::*;

impl Expander {
    pub(super) fn error(&mut self, span: Span, rule: &str, message: String) {
        self.diagnostics.push(
            Diagnostic::error(DiagCode::E0101, message.clone())
                .with_primary_label(span, format!("`{rule}` cannot be applied here"))
                .with_reasoning(rule, Some(span), message),
        );
    }

    pub(super) fn fresh_name(&mut self, base: &str) -> String {
        if !self.used_names.iter().any(|n| n == base) {
            let name = base.to_string();
            self.used_names.push(name.clone());
            return name;
        }
        let mut suffix = 1usize;
        loop {
            let candidate = format!("{base}{suffix}");
            if !self.used_names.iter().any(|n| n == &candidate) {
                self.used_names.push(candidate.clone());
                return candidate;
            }
            suffix += 1;
        }
    }

    // ---- environment ----------------------------------------------------------------

    pub(super) fn declare(&mut self, declared: &HirModule) {
        for (decl, _) in declared.givens() {
            self.used_names
                .extend(decl.names.iter().map(SmolStr::to_string));
            let Some(first) = decl.names.first().cloned() else {
                continue;
            };
            match &decl.identity {
                GivenIdentity::Lattice(spec) => {
                    let torus = matches!(
                        spec.geometry,
                        LatticeGeometry::Extended {
                            surface: Some(LatticeSurface::Torus),
                            ..
                        }
                    );
                    self.lattices.insert(first, torus);
                }
                GivenIdentity::Boundary {
                    dangling_edge_prefix,
                    dangling_cell_index,
                    ..
                } => {
                    let dangling = dangling_edge_prefix
                        .as_ref()
                        .zip(dangling_cell_index.as_ref())
                        .map(|(prefix, index)| (prefix.to_string(), index.to_string()));
                    self.boundaries.insert(first, BoundaryGiven { dangling });
                }
                GivenIdentity::QubitField { on_sites, .. }
                    if on_sites.cells == Some(crate::hir::CellSet::Edges) =>
                {
                    self.field = Some(first)
                }
                GivenIdentity::TopoOrder { .. } => self.has_topo_given = true,
                GivenIdentity::SmallParameter(_) => {
                    self.small_params.extend(decl.names.iter().cloned());
                }
                _ => {}
            }
        }
    }

    pub(super) fn scan(&mut self, declared: &HirModule) {
        for (item, _) in declared.statements() {
            let Item::Define(decl) = item else {
                continue;
            };
            let Some(written) = &decl.written else {
                continue;
            };
            let lhs = written.head.to_string();
            let base = lhs.split('_').next().unwrap_or(&lhs).to_string();
            let body_text = written.body.text.clone();
            let rhs = match &decl.family {
                Some(family) => {
                    let domain = domain_text(family);
                    let rhs = format!("{body_text} for {} ∈ {domain}", family.var);
                    if lhs
                        .split_once('_')
                        .is_some_and(|(_, index)| index == family.var.as_str())
                    {
                        self.family_bodies
                            .insert(base.clone(), (family.var.to_string(), body_text, domain));
                    }
                    rhs
                }
                None => {
                    if !written.body.has_construction() {
                        self.core_defs
                            .insert(SmolStr::new(&lhs), written.body.clone());
                    }
                    body_text
                }
            };
            self.used_names.push(base);
            self.used_names.push(lhs.clone());
            self.family_defs.entry(normalise(&rhs)).or_insert(lhs);
        }
    }

    fn ensure_field(&mut self) -> SmolStr {
        if let Some(f) = &self.field {
            return f.clone();
        }
        let lattice = self
            .lattices
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| SmolStr::new("Λ"));
        let name = SmolStr::new(self.fresh_name("σ"));
        self.qubit(&name, CellSet::Edges, &lattice);
        self.pre_lines
            .push(format!("given  {name} : qubit on edges({lattice})"));
        self.field = Some(name.clone());
        name
    }

    /// Full name (`A_v`) of the family with this definition, generating it if needed.
    pub(super) fn ensure_family(
        &mut self,
        base: &str,
        index: &str,
        body: &str,
        index_domain: FamilyIndex,
        expr: Core,
    ) -> String {
        let domain = domain_text(&index_domain);
        let rhs = format!("{body} for {index} ∈ {domain}");
        if let Some(existing) = self.family_defs.get(&normalise(&rhs)) {
            return existing.clone();
        }
        let base = self.fresh_name(base);
        let full = format!("{base}_{index}");
        let origin = match &expr {
            Core::Written(span) => *span,
            _ => self.origin,
        };
        self.before(
            origin,
            Step::Define {
                name: base.as_str().into(),
                family: Some(index_domain),
                expr,
            },
        );
        self.pre_lines.push(format!("define {full} ≔ {rhs}"));
        self.family_bodies.insert(
            base.clone(),
            (index.to_string(), body.to_string(), domain.to_string()),
        );
        self.family_defs.insert(normalise(&rhs), full.clone());
        full
    }

    /// Pick an index binder name (`v`, `p`, `l`) that does not collide with any user-declared
    /// symbol in `self.used_names` (hygienic expansion).
    fn fresh_index(&self, preferred: &str) -> String {
        if !self.used_names.iter().any(|u| u == preferred) {
            return preferred.to_string();
        }
        let mut n = 1usize;
        loop {
            let cand = format!("{preferred}{n}");
            if !self.used_names.iter().any(|u| u == &cand) {
                return cand;
            }
            n += 1;
        }
    }

    fn family_term(&mut self, fam: Fam, sign: i64, coeff: Vec<Factor>, lattice: &str) -> MTerm {
        let l_idx = self.fresh_index("l");
        let (full, index) = match &fam {
            Fam::Star(field) => {
                let v_idx = self.fresh_index("v");
                let full = self.ensure_family(
                    "A",
                    &v_idx,
                    &format!("∏_{{{l_idx} ∋ {v_idx}}} {field}ˣ_{l_idx}"),
                    family_index(&v_idx, CellSet::Vertices, lattice),
                    Core::generator(field, PauliAxis::X, &l_idx).big(
                        true,
                        &l_idx,
                        Some(DomainExpr::IncidentEdges {
                            vertex: v_idx.as_str().into(),
                        }),
                    ),
                );
                (full, v_idx)
            }
            Fam::Plaquette(field) => {
                let p_idx = self.fresh_index("p");
                let full = self.ensure_family(
                    "B",
                    &p_idx,
                    &format!("∏_{{{l_idx} ∈ ∂{p_idx}}} {field}ᶻ_{l_idx}"),
                    family_index(&p_idx, CellSet::Plaquettes, lattice),
                    Core::generator(field, PauliAxis::Z, &l_idx).big(
                        true,
                        &l_idx,
                        Some(DomainExpr::BoundaryEdges {
                            plaquette: p_idx.as_str().into(),
                        }),
                    ),
                );
                (full, p_idx)
            }
            Fam::Polarized(field, electric) => {
                let axis = if *electric { "ᶻ" } else { "ˣ" };
                let full = self.ensure_family(
                    "F",
                    &l_idx,
                    &format!("{field}{axis}_{l_idx}"),
                    family_index(&l_idx, CellSet::Edges, lattice),
                    Core::generator(
                        field,
                        if *electric {
                            PauliAxis::Z
                        } else {
                            PauliAxis::X
                        },
                        &l_idx,
                    ),
                );
                (full, l_idx)
            }
            _ => unreachable!("only bulk stabilizers are generated here"),
        };
        MTerm {
            sign,
            coeff,
            fam,
            expr: Core::family(&full, &index).at(self.origin),
            text: format!("Σ_{index} {full}"),
            family: Some(SmolStr::new(full)),
        }
    }

    // ---- evaluation -----------------------------------------------------------------

    pub(super) fn eval(&mut self, node: &Operand) -> Val {
        let text = node.text.clone();
        match &node.shape {
            OperandShape::Construction { head, .. } => {
                let before = self.diagnostics.len();
                let parent = std::mem::replace(&mut self.origin, node.span);
                let val = self.eval_combinator(node);
                self.origin = parent;
                let expansion = match &val {
                    Val::Model(m) => render_terms(&m.terms),
                    Val::Op(o) => render_terms(&o.terms),
                    Val::Matter(m) => format!(
                        "{}{} Σ_v τˣ_v  (matter on vertices; realised on the lattice after gauging)",
                        if m.sign < 0 { "− " } else { "" },
                        m.coeff
                            .iter()
                            .map(|c| c.text.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                    Val::Modular(t) => format!("{} with {} anyons", t.description(), t.rank()),
                    Val::Topo(t) => format!("topological order {} with {} anyons", t.name, t.dim()),
                    Val::Integrate {
                        method,
                        around,
                        of,
                        order,
                    } => {
                        format!("{method} of {of} around {around} to {order}")
                    }
                    Val::Core(t) => t.text.clone(),
                    Val::Failed => "⟨rejected⟩".to_string(),
                };
                self.constructs.push(Construct {
                    name: self.current_name.clone(),
                    kind: head.clone(),
                    source: text,
                    expansion,
                    span: node.span,
                });
                if self.diagnostics.len() > before {
                    Val::Failed
                } else {
                    val
                }
            }
            OperandShape::Paren => {
                let children = &node.parts;
                if children.len() == 1 {
                    match self.eval(&children[0]) {
                        Val::Core(_) => Val::Core(node.into()),
                        other => other,
                    }
                } else {
                    Val::Core(node.into())
                }
            }
            OperandShape::Signed { negative } => {
                let negative = *negative;
                let Some(inner) = node.parts.first() else {
                    return Val::Core(node.into());
                };
                match self.eval(inner) {
                    Val::Model(mut m) if negative => {
                        m.terms.iter_mut().for_each(|t| t.sign = -t.sign);
                        Val::Model(m)
                    }
                    Val::Op(mut o) if negative => {
                        o.terms.iter_mut().for_each(|t| t.sign = -t.sign);
                        Val::Op(o)
                    }
                    Val::Matter(mut m) if negative => {
                        m.sign = -m.sign;
                        Val::Matter(m)
                    }
                    Val::Core(_) => Val::Core(node.into()),
                    other => other,
                }
            }
            OperandShape::Binary(_) => self.eval_binary(node),
            OperandShape::Juxtaposed => {
                if let Some(theory) = parse_double(&text) {
                    return Val::Topo(theory);
                }
                let compact: String = text.split_whitespace().collect();
                if let Some(g) = compact
                    .strip_prefix("D(")
                    .and_then(|t| t.strip_suffix(')'))
                    .and_then(FinGroup::named)
                {
                    return match ModularOrder::double(g) {
                        Ok(t) => Val::Modular(t),
                        Err(e) => {
                            self.error(node.span, "Double", e);
                            Val::Failed
                        }
                    };
                }
                let Some((last, scalars)) = node.parts.split_last() else {
                    return Val::Core(node.into());
                };
                let scalar_texts: Vec<Factor> = scalars.iter().map(Factor::from).collect();
                // Only `scalar … scalar model` is a scaled model.
                if scalars.iter().any(Operand::has_construction) {
                    return Val::Core(node.into());
                }
                match self.eval(last) {
                    Val::Model(m) => Val::Model(self.scale_model(m, &scalar_texts)),
                    Val::Op(o) => Val::Op(scale_op(o, &scalar_texts)),
                    Val::Matter(mut m) => {
                        m.coeff.splice(0..0, scalar_texts);
                        Val::Matter(m)
                    }
                    Val::Failed => Val::Failed,
                    _ => Val::Core(node.into()),
                }
            }
            OperandShape::Name => {
                let name = SmolStr::new(&text);
                if let Some(m) = self.models.get(&name) {
                    Val::Model(m.clone())
                } else if let Some(o) = self.ops.get(&name) {
                    Val::Op(o.clone())
                } else if let Some(m) = self.matters.get(&name) {
                    Val::Matter(m.clone())
                } else if let Some(t) = self.modular_orders.get(&name) {
                    Val::Modular(t.clone())
                } else if let Some(t) = self.topos.get(&name) {
                    Val::Topo(t.clone())
                } else {
                    Val::Core(node.into())
                }
            }
            _ => Val::Core(node.into()),
        }
    }

    /// Multiply a model by scalar factors. Away from unit coefficient a boundary refinement
    /// is no longer claimed: it only holds where the term dominates.
    fn scale_model(&self, mut m: ModelVal, scalars: &[Factor]) -> ModelVal {
        for t in &mut m.terms {
            t.coeff.splice(0..0, scalars.iter().cloned());
        }
        if !scalars.is_empty() {
            m.kind = "scaled";
        }
        m
    }

    fn eval_binary(&mut self, node: &Operand) -> Val {
        let (OperandShape::Binary(Some(op)), [lhs, rhs]) = (&node.shape, node.parts.as_slice())
        else {
            return Val::Core(node.into());
        };
        let span = node.span;
        let (l, r) = (self.eval(lhs), self.eval(rhs));
        if matches!(l, Val::Failed) || matches!(r, Val::Failed) {
            return Val::Failed;
        }
        match op {
            Operator::Add | Operator::Subtract => {
                let sign = if *op == Operator::Subtract { -1 } else { 1 };
                match (l, r) {
                    (Val::Model(a), Val::Model(b)) => Val::Model(self.add_model(a, b, sign)),
                    (Val::Model(a), Val::Core(_)) => Val::Model(self.add_core(a, rhs, sign, false)),
                    (Val::Core(_), Val::Model(b)) => {
                        let mut flipped = b;
                        flipped.terms.iter_mut().for_each(|t| t.sign *= sign);
                        Val::Model(self.add_core(flipped, lhs, 1, true))
                    }
                    // A sum with a bond-algebra operator is an operator: no phase is claimed.
                    (Val::Op(a), b @ (Val::Op(_) | Val::Model(_) | Val::Core(_))) => {
                        Val::Op(add_op(a, b, sign))
                    }
                    (a @ (Val::Model(_) | Val::Core(_)), Val::Op(b)) => {
                        let lhs = OpVal {
                            terms: Vec::new(),
                            ty: b.ty.clone(),
                            lattice: b.lattice.clone(),
                            operand_def: b.operand_def.clone(),
                        };
                        Val::Op(add_op(add_op(lhs, a, 1), Val::Op(b), sign))
                    }
                    _ => Val::Core(node.into()),
                }
            }
            Operator::Dot | Operator::Star => match (l, r) {
                (Val::Core(s), Val::Model(m)) | (Val::Model(m), Val::Core(s)) => {
                    Val::Model(self.scale_model(m, &[s]))
                }
                (Val::Core(s), Val::Op(o)) | (Val::Op(o), Val::Core(s)) => {
                    Val::Op(scale_op(o, &[s]))
                }
                (Val::Core(s), Val::Matter(mut m)) | (Val::Matter(mut m), Val::Core(s)) => {
                    m.coeff.insert(0, s);
                    Val::Matter(m)
                }
                _ => Val::Core(node.into()),
            },
            Operator::BoxTimes => match (l, r) {
                (Val::Topo(a), Val::Topo(b)) => Val::Topo(a.deligne(&b)),
                (Val::Modular(a), Val::Modular(b)) => self.deligne(a, b, span),
                (Val::Topo(a), Val::Modular(b)) => self.deligne(ModularOrder::Abelian(a), b, span),
                (Val::Modular(a), Val::Topo(b)) => self.deligne(a, ModularOrder::Abelian(b), span),
                (a @ (Val::Model(_) | Val::Matter(_)), b @ (Val::Model(_) | Val::Matter(_))) => {
                    self.stack_layers(a, b, span)
                }
                _ => {
                    self.error(
                        span,
                        "Stack",
                        "`⊠` combines two models or two topological orders".to_string(),
                    );
                    Val::Failed
                }
            },
            _ => Val::Core(node.into()),
        }
    }

    /// The fixed-point condition that switches a term off: `p = 0` for a small parameter in
    /// its coefficient, otherwise the term itself set to zero.
    fn zero_parameter(&self, node: &Operand) -> Option<SmolStr> {
        match node.shape {
            OperandShape::Name => self
                .small_params
                .iter()
                .find(|p| p.as_str() == node.text)
                .cloned(),
            OperandShape::Paren
            | OperandShape::Signed { .. }
            | OperandShape::Juxtaposed
            | OperandShape::Binary(Some(Operator::Dot | Operator::Star)) => node
                .parts
                .iter()
                .find_map(|child| self.zero_parameter(child)),
            _ => None,
        }
    }

    pub(super) fn add_model(&mut self, mut a: ModelVal, b: ModelVal, sign: i64) -> ModelVal {
        let scaled = b.terms.iter().any(|t| !t.coeff.is_empty());
        for boundary in &b.ty.condensates {
            let existing =
                a.ty.condensates
                    .iter()
                    .find(|c| c.boundary == boundary.boundary);
            match existing {
                // A unit-strength fixed-point term on a boundary without one refines the type.
                None if !scaled => a.ty.condensates.push(boundary.clone()),
                Some(same) if same == boundary && !scaled => {}
                // A competing or weak boundary term: the phase is claimed only where it is off.
                _ => {
                    if let Some(topo) = &mut a.ty.topo {
                        let parameter = self.small_params.iter().find(|p| {
                            b.terms
                                .iter()
                                .all(|t| t.coeff.iter().any(|c| c.text == p.as_str()))
                        });
                        topo.require(match parameter {
                            Some(p) => FixedPointCondition::ParameterZero(p.clone()),
                            None => FixedPointCondition::TermZero(render_terms(&b.terms).into()),
                        });
                    }
                }
            }
        }
        if a.ty.topo.is_none() {
            a.layers = b.layers;
            a.ty.topo = b.ty.topo;
        }
        a.terms.extend(b.terms.into_iter().map(|mut t| {
            t.sign *= sign;
            t
        }));
        a.kind = "sum";
        a
    }

    fn add_core(&mut self, mut a: ModelVal, node: &Operand, sign: i64, front: bool) -> ModelVal {
        let core = node.text.as_str();
        if let Some(topo) = &mut a.ty.topo {
            topo.require(match self.zero_parameter(node) {
                Some(p) => FixedPointCondition::ParameterZero(p),
                None => FixedPointCondition::TermZero(core.into()),
            });
        }
        // The symmetry shrinks to the stabilizer of the added term, which is not computed.
        a.ty.symmetry = None;
        let term = MTerm {
            sign,
            coeff: Vec::new(),
            fam: Fam::Core,
            expr: Core::Written(node.span),
            text: format!("({core})"),
            family: None,
        };
        if front {
            a.terms.insert(0, term);
        } else {
            a.terms.push(term);
        }
        a.kind = "sum";
        a
    }

    fn sublattices(&self, m: &ModelVal) -> Vec<String> {
        let mut out = Vec::new();
        for t in &m.terms {
            let subs: Vec<String> = match &t.fam {
                Fam::Star(f) | Fam::Plaquette(f) | Fam::Polarized(f, _) | Fam::Matter(f, _) => {
                    vec![f.to_string()]
                }
                Fam::Rough(b) => vec![
                    format!("dangling({b})"),
                    self.field.clone().unwrap_or_default().to_string(),
                ],
                Fam::DanglingX(b) => vec![format!("dangling({b})")],
                Fam::Core => vec![self.field.clone().unwrap_or_default().to_string()],
            };
            for s in subs {
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    fn layer(&mut self, value: Val) -> ModelVal {
        match value {
            Val::Model(model) => model,
            Val::Matter(m) => {
                let field = self.fresh_name("τ");
                self.qubit(&field, CellSet::Vertices, &m.ty.lattice);
                self.pre_lines.push(format!(
                    "given {field} : qubit on vertices({})",
                    m.ty.lattice
                ));
                let i = self.fresh_index("i");
                let term = MTerm {
                    sign: m.sign,
                    coeff: m.coeff,
                    expr: Core::generator(&field, PauliAxis::X, &i)
                        .big(false, &i, Some(DomainExpr::Vertices(m.ty.lattice.clone())))
                        .at(self.origin),
                    text: format!("Σ_{{{i} ∈ vertices({})}} {field}ˣ_{i}", m.ty.lattice),
                    fam: Fam::Matter(field.into(), Box::new(m.ty.clone())),
                    family: None,
                };
                ModelVal {
                    terms: vec![term],
                    layers: Vec::new(),
                    ty: m.ty,
                    kind: "paramagnet",
                }
            }
            _ => unreachable!(),
        }
    }

    fn stack_layers(&mut self, a: Val, b: Val, span: Span) -> Val {
        let a = self.layer(a);
        let b = self.layer(b);
        self.stack_models(a, b, span)
    }

    fn stack_models(&mut self, a: ModelVal, b: ModelVal, span: Span) -> Val {
        // A tensor product needs independent degrees of freedom.
        let (sa, sb) = (self.sublattices(&a), self.sublattices(&b));
        if let Some(shared) = sa.iter().find(|s| sb.contains(s)) {
            self.error(
                span,
                "Stack",
                format!(
                    "the stacked models share the degrees of freedom on `{shared}`, so their algebras do not form a tensor product; candidates: `couple … by …` for one system with both sets of terms, or models on different site sets"
                ),
            );
            return Val::Failed;
        }
        match rule_stack(&a.ty, &b.ty, span) {
            Ok(mut ty) => {
                if b.only_matter() {
                    ty = a.ty.clone();
                } else if a.only_matter() {
                    ty = b.ty.clone();
                }
                let mut terms = a.terms;
                terms.extend(b.terms);
                let layers = if a.ty.topo.is_some() && b.ty.topo.is_some() {
                    ToricLayer::product(a.layers, b.layers)
                } else {
                    a.layers.into_iter().chain(b.layers).collect()
                };
                Val::Model(ModelVal {
                    terms,
                    layers,
                    ty,
                    kind: "stack",
                })
            }
            Err(d) => {
                self.diagnostics.push(*d);
                Val::Failed
            }
        }
    }

    fn eval_combinator(&mut self, node: &Operand) -> Val {
        let span = node.span;
        let operands = node.parts.as_slice();
        let head = match &node.shape {
            OperandShape::Construction { head, .. } => head.as_str(),
            _ => "",
        };
        match head {
            "paramagnet" => {
                let site_set = operands.first().map(|n| n.text.clone()).unwrap_or_default();
                let compact: String = site_set.split_whitespace().collect();
                let Some(lattice) = compact
                    .strip_prefix("vertices(")
                    .and_then(|s| s.strip_suffix(')'))
                else {
                    self.error(
                        span,
                        "Paramagnet",
                        format!("a paramagnet lives on `vertices(Λ)`, not on `{site_set}`"),
                    );
                    return Val::Failed;
                };
                if !self.lattices.contains_key(lattice) {
                    self.error(span, "Paramagnet", format!("unknown lattice `{lattice}`"));
                    return Val::Failed;
                }
                Val::Matter(MatterVal {
                    sign: -1,
                    coeff: Vec::new(),
                    ty: ModelTy {
                        lattice: SmolStr::new(lattice),
                        algebra: ModelAlgebra::VertexQubit,
                        symmetry: Some(ModelSymmetry::OnSite(ModelGroup::Z2)),
                        topo: None,
                        condensates: Vec::new(),
                        op: hermitian_op_skeleton(),
                    },
                })
            }
            "gauge" => self.eval_gauge(operands, span),
            "boundary" => self.eval_boundary(operands, span),
            "dual" => self.eval_dual(operands, span),
            "duality" => {
                self.error(
                    span,
                    "Duality",
                    "a duality is declared on its own: `define D ≔ duality g₁ ↦ D(g₁), g₂ ↦ D(g₂) for i ∈ cells(∂Λ)`".to_string(),
                );
                Val::Failed
            }
            "stack" => {
                let args = operands
                    .first()
                    .map(|n| n.parts.as_slice())
                    .unwrap_or_default();
                let mut vals: Vec<Val> = args.iter().map(|n| self.eval(n)).collect();
                if vals.len() < 2 {
                    self.error(
                        span,
                        "Stack",
                        "`stack` takes at least two arguments".to_string(),
                    );
                    return Val::Failed;
                }
                let mut acc = vals.remove(0);
                for next in vals {
                    acc = match (acc, next) {
                        (Val::Topo(a), Val::Topo(b)) => Val::Topo(a.deligne(&b)),
                        (Val::Modular(a), Val::Modular(b)) => self.deligne(a, b, span),
                        (Val::Topo(a), Val::Modular(b)) => {
                            self.deligne(ModularOrder::Abelian(a), b, span)
                        }
                        (Val::Modular(a), Val::Topo(b)) => {
                            self.deligne(a, ModularOrder::Abelian(b), span)
                        }
                        (
                            a @ (Val::Model(_) | Val::Matter(_)),
                            b @ (Val::Model(_) | Val::Matter(_)),
                        ) => self.stack_layers(a, b, span),
                        (Val::Failed, _) | (_, Val::Failed) => Val::Failed,
                        _ => {
                            self.error(
                                span,
                                "Stack",
                                "`stack` combines models with models, or topological orders with topological orders".to_string(),
                            );
                            Val::Failed
                        }
                    };
                }
                acc
            }
            "couple" => self.eval_couple(operands, span),
            "condense" => {
                let [set, theory] = operands else {
                    self.error(span, "Condense", "expected `condense A in 𝒞`".to_string());
                    return Val::Failed;
                };
                let algebra = parse_anyon_set(&set.text.clone());
                let order = match self.eval(theory) {
                    Val::Model(m) => return self.condense_model(m, &algebra, span),
                    Val::Topo(t) if !set.text.clone().trim_start().starts_with('{') => {
                        Val::Modular(ModularOrder::Abelian(t))
                    }
                    other => other,
                };
                match order {
                    Val::Modular(t) => match t.condense(&set.text.clone()) {
                        Ok(result) => Val::Modular(result),
                        Err(e) => {
                            self.diagnostics.push(
                                Diagnostic::error(DiagCode::E0360, e)
                                    .with_primary_label(span, "condensation"),
                            );
                            Val::Failed
                        }
                    },
                    Val::Topo(t) => match t.condense(&algebra) {
                        Ok(result) => Val::Topo(result),
                        Err(e) => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0360,
                                    format!(
                                        "{} is not a condensable algebra of {}: {e}",
                                        anyon_set_text(&algebra),
                                        t.name
                                    ),
                                )
                                .with_primary_label(span, "cannot be condensed"),
                            );
                            Val::Failed
                        }
                    },
                    Val::Failed => Val::Failed,
                    _ => {
                        self.error(
                            span,
                            "Condense",
                            format!("`{}` is not a topological order", theory.text.clone()),
                        );
                        Val::Failed
                    }
                }
            }
            "integrate" => {
                let [around, of, order] = operands else {
                    self.error(
                        span,
                        "Expand",
                        "expected `integrate out S in M to O(xⁿ)`".to_string(),
                    );
                    return Val::Failed;
                };
                // pCUT where its preconditions hold on the unperturbed part, SW otherwise:
                // the type checker decides, and the refused names come back in `without_pcut`.
                let method = if self.without_pcut.contains(&self.current_name) {
                    "SW"
                } else {
                    "pCUT"
                };
                self.integrations.insert(self.current_name.clone());
                let (Some(around), Some(of)) = (self.core_text(around), self.core_text(of)) else {
                    return Val::Failed;
                };
                Val::Integrate {
                    method,
                    around,
                    of,
                    order: order.text.clone(),
                }
            }
            other => {
                self.error(span, "Construct", format!("unknown construction `{other}`"));
                Val::Failed
            }
        }
    }

    /// The core terms of an operand of `integrate out`: its text, or the expansion of the
    /// constructions written in it.
    pub(super) fn core_text(&mut self, operand: &Operand) -> Option<String> {
        if !operand.has_construction() {
            return Some(operand.text.clone());
        }
        match self.eval(operand) {
            Val::Model(ModelVal { terms, .. }) | Val::Op(OpVal { terms, .. }) => {
                self.plan
                    .expressions
                    .insert(operand.span, Core::terms(&terms));
                Some(format!("({})", render_terms(&terms)))
            }
            Val::Failed => None,
            _ => {
                self.error(
                    operand.span,
                    "Expand",
                    format!("`{}` is not a Hamiltonian or an operator", operand.text),
                );
                None
            }
        }
    }

    fn deligne(&mut self, a: ModularOrder, b: ModularOrder, span: Span) -> Val {
        match a.deligne(b) {
            Ok(t) => Val::Modular(t),
            Err(e) => {
                self.error(span, "Stack", e);
                Val::Failed
            }
        }
    }

    fn condense_model(&mut self, mut model: ModelVal, algebra: &[SmolStr], span: Span) -> Val {
        let (ty, target) =
            match weyl_types::rule_condense(&model.ty, &mut model.layers, algebra, span) {
                Ok(result) => result,
                Err(d) => {
                    self.diagnostics.push(*d);
                    return Val::Failed;
                }
            };
        if let Some((field, electric)) = target {
            if !model
                .terms
                .iter()
                .any(|t| matches!(&t.fam, Fam::Star(f) if f == &field))
                || !model
                    .terms
                    .iter()
                    .any(|t| matches!(&t.fam, Fam::Plaquette(f) if f == &field))
                || model
                    .terms
                    .iter()
                    .any(|t| matches!(t.fam, Fam::Core | Fam::Rough(_) | Fam::DanglingX(_)))
            {
                self.error(
                    span,
                    "Condense",
                    "the condensed layer requires a bulk star and plaquette Hamiltonian".into(),
                );
                return Val::Failed;
            }
            model
                .terms
                .retain(|t| !matches!(&t.fam, Fam::Star(f) | Fam::Plaquette(f) if f == &field));
            model.terms.push(self.family_term(
                Fam::Polarized(field, electric),
                -1,
                Vec::new(),
                &ty.lattice,
            ));
        }
        model.ty = ty;
        model.kind = "condense";
        Val::Model(model)
    }

    fn eval_gauge(&mut self, operands: &[Operand], span: Span) -> Val {
        let (Some(group), Some(matter)) = (operands.first(), operands.get(1)) else {
            self.error(span, "Gauge", "expected `gauge G in M`".to_string());
            return Val::Failed;
        };
        let group_text: String = group.text.clone().split_whitespace().collect();
        if !matches!(group_text.as_str(), "ℤ₂" | "Z₂" | "Z2" | "ℤ_2") {
            self.error(
                span,
                "Gauge",
                format!(
                    "gauging `{group_text}` needs an oriented square lattice for `Qudit⟨{group_text}⟩` on edges"
                ),
            );
            return Val::Failed;
        }
        let mut rest = None;
        let matter_val = match self.eval(matter) {
            Val::Matter(m) => m,
            Val::Failed => return Val::Failed,
            Val::Model(mut m) => {
                let Some(index) = m
                    .terms
                    .iter()
                    .position(|t| matches!(t.fam, Fam::Matter(..)))
                else {
                    self.error(
                        span,
                        "Gauge",
                        "the model has no independent on-site ℤ₂ matter layer".into(),
                    );
                    return Val::Failed;
                };
                let t = m.terms.remove(index);
                let Fam::Matter(_, ty) = t.fam else {
                    unreachable!()
                };
                rest = Some(m);
                MatterVal {
                    sign: t.sign,
                    coeff: t.coeff,
                    ty: *ty,
                }
            }
            _ => {
                self.error(
                    span,
                    "Gauge",
                    format!(
                        "`{}` is not a model with an on-site ℤ₂ symmetry",
                        matter.text.clone()
                    ),
                );
                return Val::Failed;
            }
        };
        let ty = match rule_gauge(
            &matter_val.ty,
            &ModelGroup::Z2,
            hermitian_op_skeleton(),
            span,
        ) {
            Ok(ty) => ty,
            Err(d) => {
                self.diagnostics.push(*d);
                return Val::Failed;
            }
        };
        let lattice = ty.lattice.to_string();
        let flux: Vec<Factor> = operands.get(2).map(|n| vec![n.into()]).unwrap_or_default();
        let field = if let Some(m) = rest.as_ref().filter(|m| !m.only_matter()) {
            if let Some(field) = self
                .gauge_fields
                .iter()
                .find(|f| m.layers.iter().all(|l| l.field != **f))
            {
                field.clone()
            } else {
                let field = self.fresh_name("σ");
                self.qubit(&field, CellSet::Edges, &lattice);
                self.pre_lines
                    .push(format!("given {field} : qubit on edges({lattice})"));
                SmolStr::new(field)
            }
        } else {
            self.ensure_field()
        };
        let star = self.family_term(
            Fam::Star(field.clone()),
            matter_val.sign,
            matter_val.coeff.clone(),
            &lattice,
        );
        let plaquette = self.family_term(Fam::Plaquette(field.clone()), -1, flux, &lattice);
        let (a, b) = (
            star.family.clone().unwrap_or_default(),
            plaquette.family.clone().unwrap_or_default(),
        );
        self.note_excitation(&field, "e", &a);
        self.note_excitation(&field, "m", &b);
        let gauged = ModelVal {
            terms: vec![star, plaquette],
            layers: vec![ToricLayer::gauged(field)],
            ty,
            kind: "gauge",
        };
        match rest {
            Some(m) => self.stack_models(m, gauged, span),
            None => Val::Model(gauged),
        }
    }

    fn note_excitation(&mut self, field: &SmolStr, anyon: &str, family: &str) {
        let index = self
            .gauge_fields
            .iter()
            .position(|f| f == field)
            .unwrap_or_else(|| {
                self.gauge_fields.push(field.clone());
                self.gauge_fields.len() - 1
            });
        let entry = (index, anyon.to_string(), family.to_string());
        if !self.excitation_map.contains(&entry) {
            self.excitation_map.push(entry);
        }
    }

    fn eval_boundary(&mut self, operands: &[Operand], span: Span) -> Val {
        let [bulk_node, bdy_node, set_node] = operands else {
            self.error(
                span,
                "BoundaryTerms",
                "expected `boundary terms of M at ∂Λ condensing A`".to_string(),
            );
            return Val::Failed;
        };
        let bulk = match self.eval(bulk_node) {
            Val::Model(m) => m,
            Val::Failed => return Val::Failed,
            _ => {
                self.error(
                    span,
                    "BoundaryTerms",
                    format!("`{}` is not a model", bulk_node.text.clone()),
                );
                return Val::Failed;
            }
        };
        let boundary = SmolStr::new(bdy_node.text.clone());
        let Some(given) = self.boundaries.get(&boundary).cloned() else {
            let known: Vec<&str> = self.boundaries.keys().map(SmolStr::as_str).collect();
            self.error(
                span,
                "BoundaryTerms",
                format!(
                    "`{boundary}` is not a declared boundary (declared: {})",
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ),
            );
            return Val::Failed;
        };
        let algebra = parse_anyon_set(&set_node.text.clone());
        let ty =
            match rule_boundary_terms(&bulk.ty, &boundary, &algebra, hermitian_op_skeleton(), span)
            {
                Ok(ty) => ty,
                Err(d) => {
                    self.diagnostics.push(*d);
                    return Val::Failed;
                }
            };
        if let Some(index) = &ty.topo
            && !matches!(index.theory, weyl_types::ModelOrder::Double(ModelGroup::Z2))
        {
            self.error(
                span,
                "BoundaryTerms",
                format!(
                    "no lattice convention is fixed for boundaries of {}; write the boundary stabilizers term by term",
                    index.theory
                ),
            );
            return Val::Failed;
        }
        let field = self.ensure_field();
        let condenses_e = algebra.iter().any(|a| a == "e");
        let dangling = given.dangling.map(|(d, i)| (d, self.fresh_index(&i)));
        let term = match (&dangling, condenses_e) {
            (Some((d, i)), true) => {
                let full = self.ensure_family(
                    "P",
                    i,
                    &format!("{field}ᶻ_{{{d}_{i}}} {field}ᶻ_{{h_{i}}} {field}ᶻ_{{{d}_{{{i}+1}}}}"),
                    family_index(i, CellSet::Cells, &boundary),
                    Core::rough(&field, d, i),
                );
                self.note_excitation(&field, "m", &full);
                MTerm {
                    sign: 1,
                    coeff: Vec::new(),
                    fam: Fam::Rough(boundary.clone()),
                    expr: Core::family(&full, i).at(span),
                    text: format!("Σ_{i} {full}"),
                    family: Some(SmolStr::new(full)),
                }
            }
            (Some((d, i)), false) => MTerm {
                sign: 1,
                coeff: Vec::new(),
                fam: Fam::DanglingX(boundary.clone()),
                expr: Core::dangling(&field, d, i, &boundary).at(span),
                text: format!("Σ_{i} {field}ˣ_{{{d}_{i}}}"),
                family: None,
            },
            (None, true) => {
                self.error(
                    span,
                    "BoundaryTerms",
                    format!(
                        "`{boundary}` has no dangling edges, so the terms condensing {} are not determined; candidates: declare it `with dangling edges d_i`, or write the truncated plaquettes term by term",
                        anyon_set_text(&algebra)
                    ),
                );
                return Val::Failed;
            }
            (None, false) => {
                // A smooth termination is already the m-condensing fixed point: the truncated
                // stars of the bulk are its boundary terms, and nothing has to be added.
                let lattice = bulk.ty.lattice.to_string();
                self.family_term(
                    Fam::Star(field),
                    1,
                    vec![Factor {
                        text: "0".into(),
                        expr: Core::Zero,
                    }],
                    &lattice,
                )
            }
        };

        // Theorem 6 for the refinement: T-Bdy derives the condensate of the expansion.
        self.hidden_counter += 1;
        let fix = self.fresh_name(&format!("Hfix{}", self.hidden_counter));
        let bulk_text = if self.models.contains_key(bulk_node.text.clone().as_str()) {
            bulk_node.text.clone()
        } else {
            format!("({})", render_terms(&bulk.terms))
        };
        let bulk_expr = if self.models.contains_key(bulk_node.text.as_str()) {
            Core::Written(bulk_node.span)
        } else {
            Core::terms(&bulk.terms).at(bulk_node.span)
        };
        self.after(
            span,
            Step::Define {
                name: SmolStr::new(&fix),
                family: None,
                expr: bulk_expr.plus(Core::terms(std::slice::from_ref(&term)), true),
            },
        );
        self.after(
            span,
            Step::Condenses {
                boundary: boundary.clone(),
                anyons: algebra.clone(),
                place: CondensationPlace::FixedPoint(SmolStr::new(&fix)),
            },
        );
        self.post_lines.push(format!(
            "define {fix} ≔ {bulk_text} − ({})",
            render_terms(std::slice::from_ref(&term))
        ));
        self.post_lines.push(format!(
            "claim  {boundary} condenses {} at fixed point of {fix}",
            anyon_set_text(&algebra)
        ));
        Val::Model(ModelVal {
            terms: vec![term],
            layers: bulk.layers,
            ty,
            kind: "boundary",
        })
    }

    fn eval_dual(&mut self, operands: &[Operand], span: Span) -> Val {
        let [model_node, duality_node] = operands else {
            self.error(span, "Dual", "expected `dual of M under D`".to_string());
            return Val::Failed;
        };
        let declared = SmolStr::new(duality_node.text.clone().trim());
        if let Some(d) = self.dualities.get(&declared).cloned() {
            return self.eval_declared_dual(model_node, &declared, &d, span);
        }
        // `Dual` maps a model with its topological order; `Dual-Op` maps a general element of
        // the bond algebra. An operand built only from boundary-chain terms is such an element:
        // the topological order its pieces inherit from the bulk is not a property of their sum.
        let (operand_terms, lattice, operand_ty, model) = match self.eval(model_node) {
            Val::Model(m) if m.terms.iter().all(|t| is_boundary_term(&t.fam)) => {
                let ty = m.ty.op.clone();
                (m.terms, m.ty.lattice.to_string(), ty, None)
            }
            Val::Model(m) => (
                m.terms.clone(),
                m.ty.lattice.to_string(),
                m.ty.op.clone(),
                Some(m),
            ),
            Val::Op(o) => (o.terms, o.lattice.to_string(), o.ty, None),
            Val::Failed => return Val::Failed,
            _ => {
                self.error(
                    span,
                    "Dual",
                    format!(
                        "`{}` is neither a model nor an operator of a bond algebra",
                        model_node.text.clone()
                    ),
                );
                return Val::Failed;
            }
        };
        let duality: String = duality_node.text.clone().split_whitespace().collect();
        let arg = duality
            .split_once('(')
            .and_then(|(_, rest)| rest.strip_suffix(')'))
            .unwrap_or("");
        let mut terms = Vec::with_capacity(operand_terms.len());
        let mut in_domain = true;
        if duality.starts_with("KW(") {
            // Kramers–Wannier on the boundary chain: bond terms ↔ site terms.
            let boundary = SmolStr::new(arg);
            let Some(given) = self.boundaries.get(&boundary).cloned() else {
                self.error(span, "Dual", format!("`{arg}` is not a declared boundary"));
                return Val::Failed;
            };
            let Some((d, i)) = given.dangling else {
                self.error(
                    span,
                    "Dual",
                    format!("`{arg}` carries no boundary chain: it has no dangling edges"),
                );
                return Val::Failed;
            };
            let i = self.fresh_index(&i);
            let field = self.ensure_field();
            for t in &operand_terms {
                match &t.fam {
                    Fam::Rough(b) if *b == boundary => terms.push(MTerm {
                        fam: Fam::DanglingX(boundary.clone()),
                        expr: Core::dangling(&field, &d, &i, &boundary).at(span),
                        text: format!("Σ_{i} {field}ˣ_{{{d}_{i}}}"),
                        family: None,
                        ..t.clone()
                    }),
                    Fam::DanglingX(b) if *b == boundary => {
                        let full = self.ensure_family(
                            "P",
                            &i,
                            &format!(
                                "{field}ᶻ_{{{d}_{i}}} {field}ᶻ_{{h_{i}}} {field}ᶻ_{{{d}_{{{i}+1}}}}"
                            ),
                            family_index(&i, CellSet::Cells, &boundary),
                            Core::rough(&field, &d, &i),
                        );
                        terms.push(MTerm {
                            fam: Fam::Rough(boundary.clone()),
                            expr: Core::family(&full, &i).at(span),
                            text: format!("Σ_{i} {full}"),
                            family: Some(SmolStr::new(full)),
                            ..t.clone()
                        });
                    }
                    _ => in_domain = false,
                }
            }
        } else if duality.starts_with("EM(") {
            // Electric–magnetic duality: stars ↔ plaquettes, on a lattice without boundary.
            if arg != lattice || self.lattices.get(arg).copied() != Some(true) {
                self.error(
                    span,
                    "Dual",
                    format!(
                        "`EM({arg})` needs a self-dual lattice: `{arg}` is not a torus, and its boundaries are not exchanged by e ↔ m"
                    ),
                );
                return Val::Failed;
            }
            for t in &operand_terms {
                match &t.fam {
                    Fam::Star(field) => terms.push(self.family_term(
                        Fam::Plaquette(field.clone()),
                        t.sign,
                        t.coeff.clone(),
                        &lattice,
                    )),
                    Fam::Plaquette(field) => terms.push(self.family_term(
                        Fam::Star(field.clone()),
                        t.sign,
                        t.coeff.clone(),
                        &lattice,
                    )),
                    Fam::Polarized(field, electric) => terms.push(self.family_term(
                        Fam::Polarized(field.clone(), !electric),
                        t.sign,
                        t.coeff.clone(),
                        &lattice,
                    )),
                    Fam::Matter(..) => terms.push(t.clone()),
                    _ => in_domain = false,
                }
            }
        } else {
            self.error(
                span,
                "Dual",
                format!(
                    "unknown duality `{duality}`; candidates: `KW(∂Λ)` on a boundary chain, `EM(Λ)` on a torus"
                ),
            );
            return Val::Failed;
        }
        let Some(model) = model else {
            return match rule_dual_op(&duality, in_domain, &operand_ty, span) {
                Ok(ty) => Val::Op(OpVal {
                    terms,
                    ty,
                    lattice: SmolStr::new(lattice),
                    operand_def: None,
                }),
                Err(d) => {
                    self.diagnostics.push(*d);
                    Val::Failed
                }
            };
        };
        match rule_dual(
            &model.ty,
            &duality,
            in_domain,
            hermitian_op_skeleton(),
            model.ty.topo.clone(),
            span,
        ) {
            Ok(ty) => Val::Model(ModelVal {
                terms,
                ty,
                layers: model.layers,
                kind: "dual",
            }),
            Err(d) => {
                self.diagnostics.push(*d);
                Val::Failed
            }
        }
    }
}

fn family_index(index: &str, cells: CellSet, lattice: &str) -> FamilyIndex {
    FamilyIndex {
        var: index.into(),
        cells: Some(SiteSet::new(cells, lattice)),
        labels: Vec::new(),
    }
}
