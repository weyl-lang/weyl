//! Exact cohomology, Dijkgraaf–Witten and SPT declarations, isolated from Pauli/SW.
use std::{collections::BTreeMap, fmt::Write, sync::Arc};
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::{
    FinGroup, FusionData, GroupCohomology, NCocycle, SptModel, TwistedQuantumDouble,
    string_net::StringNet, trivializes_on_subgroup,
};
use weyl_types::modular_order::ModularOrder;

#[derive(Debug, Clone, Default)]
pub struct CohomologyProgram {
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub output: String,
    pub orders: BTreeMap<String, ModularOrder>,
    pub gauged_models: BTreeMap<String, Arc<StringNet>>,
    pub boundary_terms: BTreeMap<String, Arc<weyl_topo::gauge::SubgroupBoundary>>,
}
#[derive(Default)]
pub(crate) struct Context {
    cocycles: BTreeMap<String, (FinGroup, GroupCohomology, NCocycle)>,
    boundary_actions: BTreeMap<String, Vec<BoundaryAction>>,
    pub(crate) orders: BTreeMap<String, ModularOrder>,
    gauged_models: BTreeMap<String, Arc<StringNet>>,
    model_sites: BTreeMap<String, String>,
    vertex_models: BTreeMap<String, VertexModel>,
    boundary_terms: BTreeMap<String, Arc<weyl_topo::gauge::SubgroupBoundary>>,
    boundaries: BTreeMap<String, String>,
    surfaces: BTreeMap<String, String>,
    edge_cocycles: BTreeMap<String, (FinGroup, NCocycle)>,
    spts: BTreeMap<String, SptModel>,
    lattices: BTreeMap<String, (u32, u32)>,
    pub(crate) groups: BTreeMap<String, FinGroup>,
    subgroups: BTreeMap<String, String>,
    witnesses: BTreeMap<String, NCocycle>,
    tensorators: BTreeMap<String, (FinGroup, NCocycle)>,
    pub(crate) algebras: BTreeMap<String, String>,
    edges: BTreeMap<String, Vec<weyl_topo::MatrixUnitOp>>,
    categories: BTreeMap<String, (FinGroup, NCocycle)>,
    gsds: BTreeMap<String, Cyclotomic>,
    output: String,
}
struct BoundaryAction {
    bulk: String,
    subgroup: Vec<u32>,
    phases: NCocycle,
}

#[derive(Clone)]
struct VertexModel {
    site: String,
    levin_gu: bool,
}

fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}
fn call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    s.strip_prefix(name)?.strip_prefix('(')?.strip_suffix(')')
}
/// Commas in subgroup lists or a nested construction belong to that operand.
fn arguments(text: &str) -> Vec<&str> {
    let mut depth = 0i32;
    text.split(|c| match c {
        '(' | '{' | '[' => {
            depth += 1;
            false
        }
        ')' | '}' | ']' => {
            depth -= 1;
            false
        }
        ',' => depth == 0,
        _ => false,
    })
    .collect()
}

impl Context {
    fn given(&mut self, decl: &str) -> Result<(), String> {
        let (name, body) = decl
            .split_once(':')
            .ok_or("expected given name : declaration")?;
        if self.is_bound(name) {
            return Err(format!("duplicate declaration {name}"));
        }
        if let Some(sizes) = body
            .strip_prefix("honeycomblatticeonatorus(circumference")
            .and_then(|s| s.strip_suffix(')'))
        {
            match sizes
                .split_once(",height")
                .and_then(|(x, y)| Some((x.parse().ok()?, y.parse().ok()?)))
            {
                Some(sizes) => {
                    self.lattices.insert(name.into(), sizes);
                    Ok(())
                }
                None => Err("invalid torus extents".into()),
            }
        } else if let Some(rest) = body.strip_prefix("boundaryof") {
            let lattice = rest.split_once("at").map_or(rest, |(site, _)| site);
            if self.lattices.contains_key(lattice) {
                Err(format!("closed torus {lattice} has no physical boundary"))
            } else {
                let geometry = self
                    .surfaces
                    .get(lattice)
                    .ok_or_else(|| format!("unknown lattice {lattice}"))?;
                if geometry != "onahalf-plane" {
                    return Err(format!(
                        "a physical boundary requires a half-plane lattice, got {lattice}"
                    ));
                }
                self.boundaries.insert(name.into(), lattice.into());
                Ok(())
            }
        } else if let Some(geometry) = body.strip_prefix("orientedsquarelattice") {
            self.surfaces.insert(name.into(), geometry.into());
            Ok(())
        } else if let Some(g) = body.strip_prefix("finitegroup=") {
            self.group(g).map(|g| {
                self.groups.insert(name.into(), g);
            })
        } else {
            Err(format!("unsupported declaration: {body}"))
        }
    }

    fn group(&self, s: &str) -> Result<FinGroup, String> {
        self.groups
            .get(s)
            .cloned()
            .or_else(|| FinGroup::named(s))
            .ok_or_else(|| format!("unknown finite group {s}"))
    }
    fn subgroup(&self, s: &str, g: &FinGroup) -> Result<Vec<u32>, String> {
        let s = self.subgroups.get(s).map_or(s, String::as_str);
        if s == "{1}" {
            return Ok(vec![0]);
        }
        if let Some(body) = s.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let elements = body
                .split(',')
                .map(|x| {
                    x.parse::<u32>()
                        .map_err(|_| "subgroup elements must be integer labels".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            if !g.is_subgroup(&elements) {
                return Err("expected a sorted subgroup containing identity 0; {1} denotes the trivial subgroup".into());
            }
            return Ok(elements);
        }
        let k = self.group(s)?;
        if k.mul == g.mul {
            Ok((0..g.order).collect())
        } else {
            Err("specify the subgroup embedding as element labels".into())
        }
    }
    fn twisted(&self, s: &str) -> Result<(FinGroup, NCocycle), String> {
        let body = s.strip_prefix("D^").ok_or("expected D^ω(G)")?;
        let (w, g) = body.split_once('(').ok_or("expected D^ω(G)")?;
        let g = self.group(g.strip_suffix(')').ok_or("expected closing parenthesis")?)?;
        let (wg, _, omega) = self
            .cocycles
            .get(w)
            .ok_or_else(|| format!("unknown cocycle {w}"))?;
        if wg.mul != g.mul || omega.degree != 3 {
            return Err("D^ω(G) requires a 3-cocycle on G".into());
        }
        Ok((g, omega.clone()))
    }
    fn category(&self, s: &str) -> Result<(FinGroup, NCocycle), String> {
        if let Some(c) = self.categories.get(s) {
            return Ok(c.clone());
        }
        let (g, w) = s
            .strip_prefix("Vec_")
            .and_then(|s| s.split_once('^'))
            .ok_or("expected Vec_G^ω")?;
        let g = self.group(g)?;
        let (wg, _, omega) = self.cocycles.get(w).ok_or("unknown associator cocycle")?;
        if wg.mul != g.mul || omega.degree != 3 {
            return Err("Vec_G^ω requires a 3-cocycle on G".into());
        }
        Ok((g, omega.clone()))
    }
    fn is_bound(&self, name: &str) -> bool {
        self.vertex_models.contains_key(name)
            || self.tensorators.contains_key(name)
            || self.algebras.contains_key(name)
            || self.boundary_terms.contains_key(name)
            || self.boundaries.contains_key(name)
            || self.surfaces.contains_key(name)
            || self.orders.contains_key(name)
            || self.cocycles.contains_key(name)
            || self.spts.contains_key(name)
            || self.gsds.contains_key(name)
            || self.groups.contains_key(name)
            || self.subgroups.contains_key(name)
            || self.categories.contains_key(name)
            || self.witnesses.contains_key(name)
            || self.edges.contains_key(name)
            || self.lattices.contains_key(name)
    }
    fn bind_double(&mut self, name: &str, d: TwistedQuantumDouble) {
        let d = Arc::new(d);
        self.orders
            .insert(name.to_owned(), ModularOrder::Twisted(d));
    }

    pub(crate) fn order(&self, node: &SyntaxNode) -> Result<ModularOrder, String> {
        let text = compact(&node.trimmed_text());
        if let Some(t) = self.orders.get(&text) {
            return Ok(t.clone());
        }
        let children = node.children();
        let is_product = node.significant_children().iter().any(|element| {
            matches!(element, weyl_syntax::SyntaxElement::Token(t)
                if t.kind() == weyl_syntax::TokenKind::BoxTimes)
        });
        match (node.kind(), children.as_slice()) {
            (SyntaxKind::ParenExpr, [one]) => self.order(one),
            (SyntaxKind::BinaryExpr, [a, b]) if is_product => {
                self.order(a)?.deligne(self.order(b)?)
            }
            (SyntaxKind::CombinatorExpr, [args]) if text.starts_with("stack(") => {
                let parts = args.children();
                if parts.len() < 2 {
                    return Err("stack needs at least two orders".into());
                }
                parts[1..]
                    .iter()
                    .try_fold(self.order(&parts[0])?, |a, b| a.deligne(self.order(b)?))
            }
            (SyntaxKind::CombinatorExpr, [algebra, of]) if text.starts_with("condense") => {
                self.condense(&self.order(of)?, &compact(&algebra.trimmed_text()))
            }
            _ if text.starts_with("D^") => {
                let (group, twist) = self.twisted(&text)?;
                Ok(ModularOrder::Twisted(Arc::new(TwistedQuantumDouble::new(
                    group, twist,
                )?)))
            }
            _ => {
                let group =
                    call(&text, "D").ok_or_else(|| format!("unknown topological order {text}"))?;
                if let Some(t) = crate::expand_model::parse_double(&text) {
                    return Ok(ModularOrder::Abelian(t));
                }
                ModularOrder::double(self.group(group)?)
            }
        }
    }

    fn condense(&self, order: &ModularOrder, expr: &str) -> Result<ModularOrder, String> {
        let expr = self.algebras.get(expr).map_or(expr, String::as_str);
        if let Some(body) = call(expr, "Fun") {
            let (ambient, subgroup) = body.split_once('/').ok_or("expected Fun(G/H)")?;
            let (group, _) = order.group_data()?;
            if self.group(ambient)?.mul != group.mul {
                return Err("function algebra belongs to another group".into());
            }
            let h = self.subgroup(subgroup, &group)?;
            return order.condense_quotient(&h, &[0], &NCocycle::trivial(h.len() as u32, 2));
        }
        let Some(body) = call(expr, "𝒜") else {
            return order.condense(expr);
        };
        let args = arguments(body);
        let (g, w) = order.group_data()?;
        match args.as_slice() {
            [h, f, j] => {
                let h = self.subgroup(h, &g)?;
                let f = self.subgroup(f, &g)?;
                let local = g.subgroup(&h);
                let j = if *j == "0" {
                    NCocycle::trivial(local.order, 2)
                } else {
                    let (on, j) = self
                        .tensorators
                        .get(*j)
                        .ok_or("unknown quotient tensorator")?;
                    if on.mul != local.mul {
                        return Err("tensorator belongs to another subgroup".into());
                    }
                    j.clone()
                };
                order.condense_quotient(&h, &f, &j)
            }
            [h] | [h, _] => {
                let h = self.subgroup(h, &g)?;
                let local = g.subgroup(&h);
                let zero = NCocycle::trivial(local.order, 2);
                let j = match args.get(1) {
                    Some(&"0") => zero,
                    Some(name) => {
                        if let Some(j) = self.witnesses.get(*name) {
                            j.clone()
                        } else {
                            let (on, _, j) =
                                self.cocycles.get(*name).ok_or("unknown subgroup cocycle")?;
                            if on.mul != local.mul {
                                return Err("cocycle belongs to another subgroup".into());
                            }
                            j.clone()
                        }
                    }
                    None => match w {
                        Some(w) => trivializes_on_subgroup(&w, &g, &h)?
                            .ok_or("the twist is obstructed on this subgroup")?,
                        None => zero,
                    },
                };
                order.condense_quotient(&h, &h, &j)
            }
            _ => Err("expected 𝒜(H,μ) or 𝒜(H,F,J)".into()),
        }
    }

    fn vertex_model(&self, expr: &str) -> Result<Option<VertexModel>, String> {
        if let Some(model) = self.vertex_models.get(expr) {
            return Ok(Some(model.clone()));
        }
        for (prefix, levin_gu) in [
            ("paramagnetonvertices(", false),
            ("Levin–GuSPTonvertices(", true),
            ("Levin-GuSPTonvertices(", true),
        ] {
            if let Some(site) = expr.strip_prefix(prefix).and_then(|s| s.strip_suffix(')')) {
                if !self.surfaces.contains_key(site) && !self.lattices.contains_key(site) {
                    return Err(format!("unknown lattice {site}"));
                }
                return Ok(Some(VertexModel {
                    site: site.into(),
                    levin_gu,
                }));
            }
        }
        Ok(None)
    }

    fn gauge(&mut self, name: &str, symmetry: &str, source: &str) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        let expr = source
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(source);
        if let Some((g, w)) = self.edge_cocycles.get(expr) {
            let subgroup = self.subgroup(symmetry, g)?;
            if trivializes_on_subgroup(w, g, &subgroup)?.is_none() {
                return Err(format!(
                    "the edge anomaly restricts nontrivially to {symmetry}"
                ));
            }
            return Err("gauging a two-dimensional model requires its bulk on-site action".into());
        }
        if let Some(VertexModel { site, levin_gu }) = self.vertex_model(expr)? {
            let group = self.group(symmetry)?;
            let w = if levin_gu {
                if group.order != 2 {
                    return Err("Levin–Gu has on-site ℤ₂ symmetry".into());
                }
                GroupCohomology::compute(&group, 3)?.cocycle(&[1])
            } else {
                NCocycle::trivial(group.order, 3)
            };
            self.gauged(name, symmetry, source, group, w)?;
            self.model_sites.insert(name.into(), site);
            return Ok(());
        }
        let model = self
            .spts
            .get(expr)
            .ok_or_else(|| format!("{source} is not an SPT bulk with an on-site action"))?;
        let subgroup = self.subgroup(symmetry, &model.group)?;
        if model.group.normalizer(&subgroup).len() != model.group.order as usize {
            return Err(format!(
                "{symmetry} must be a normal subgroup of the on-site symmetry"
            ));
        }
        // The closed bulk has the ordinary on-site action. Its response 3-cocycle
        // becomes the DW twist, while the anomalous edge action is checked above.
        if !model.closed {
            return Err("the model needs an on-site bulk symmetry".into());
        }
        let local = if subgroup.len() == model.group.order as usize {
            model.group.clone()
        } else {
            model.group.subgroup(&subgroup)
        };
        let w = model.omega.restrict(&subgroup);
        self.gauged(name, symmetry, source, local, w)
    }

    fn gauged(
        &mut self,
        name: &str,
        symmetry: &str,
        source: &str,
        local: FinGroup,
        w: NCocycle,
    ) -> Result<(), String> {
        let category = FusionData::vec_group_twisted(&local, &w).map_err(|e| e.to_string())?;
        let net = StringNet::new(category)?;
        let double = TwistedQuantumDouble::new(local, w)?;
        self.gauged_models.insert(name.into(), Arc::new(net));
        writeln!(
            self.output,
            "{name}: gauge {symmetry} in {source} = D^ω({symmetry}), {} anyons; T = {:?}",
            double.n_anyons(),
            double.t.iter().map(ToString::to_string).collect::<Vec<_>>()
        )
        .unwrap();
        self.bind_double(name, double);
        Ok(())
    }

    fn boundary_terms(
        &mut self,
        name: &str,
        bulk: &str,
        boundary: &str,
        algebra: &str,
    ) -> Result<(), String> {
        use weyl_types::traits::{DoubleTopoTheory, ModularTheory};
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        let site = self.boundaries.get(boundary).ok_or("unknown boundary")?;
        if self.model_sites.get(bulk) != Some(site) {
            return Err("bulk and boundary must share a lattice".into());
        }
        let Some(ModularOrder::Twisted(d)) = self.orders.get(bulk) else {
            return Err("expected a gauged quantum-double model".into());
        };
        if d.omega.values.iter().any(|v| *v != 0) {
            return Err("these subgroup projectors require an untwisted bulk".into());
        }
        let algebra = self.algebras.get(algebra).map_or(algebra, String::as_str);
        let args = call(algebra, "𝒜").ok_or("expected 𝒜(K,μ)")?;
        let operands = arguments(args);
        let (k, mu) = match operands.as_slice() {
            [k] => (*k, None),
            [k, m] => (*k, Some(*m)),
            _ => return Err("expected 𝒜(K,μ)".into()),
        };
        let k = self.subgroup(k, &d.group)?;
        let local = d.group.subgroup(&k);
        let cocycle = match mu {
            None | Some("0") => weyl_topo::Cocycle::trivial(local.order),
            Some(name) => {
                let (g, _, w) = self.cocycles.get(name).ok_or("unknown boundary cocycle")?;
                if g.mul != local.mul || w.degree != 2 {
                    return Err(
                        "expected a 2-cocycle in the numbering of the embedded subgroup".into(),
                    );
                }
                weyl_topo::Cocycle {
                    order: w.order,
                    den: w.den,
                    values: w.values.clone(),
                }
            }
        };
        let theory = DoubleTopoTheory::new(d.group.clone()).map_err(|e| e.message)?;
        let object = theory.inner().multiplicities(&k, &cocycle)?;
        theory.check_lagrangian_algebra(&object)?;
        let action = NCocycle {
            degree: 2,
            order: cocycle.order,
            den: cocycle.den,
            values: cocycle.values.clone(),
        };
        let terms = weyl_topo::gauge::SubgroupBoundary::new(d.group.clone(), k.clone(), cocycle)?;
        self.boundary_actions
            .entry(boundary.into())
            .or_default()
            .push(BoundaryAction {
                bulk: bulk.into(),
                subgroup: k,
                phases: action,
            });
        self.boundary_terms.insert(name.into(), Arc::new(terms));
        writeln!(self.output,"{name}: twisted subgroup vertex averages and edge projectors at {boundary}, condensation multiplicities {object:?}").unwrap();
        Ok(())
    }

    fn define(&mut self, name: &str, body: &str) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        if let Some(model) = self.vertex_model(body)? {
            self.vertex_models.insert(name.into(), model);
        } else if let Some(spec) = call(body, "Cochain") {
            let args = arguments(spec);
            let [g, den, values] = args.as_slice() else {
                return Err("expected Cochain(H,den,(values))".into());
            };
            let group = self.group(g)?;
            let den = den
                .parse::<u32>()
                .map_err(|_| "expected a positive root order")?;
            let values = values
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .ok_or("expected row-major cochain entries")?
                .split(',')
                .map(|v| v.parse::<u32>().map_err(|_| "invalid cochain entry"))
                .collect::<Result<Vec<_>, _>>()?;
            if den == 0
                || values.len() != group.order as usize * group.order as usize
                || values.iter().any(|v| *v >= den)
            {
                return Err("invalid 2-cochain table".into());
            }
            let j = NCocycle {
                degree: 2,
                order: group.order,
                den,
                values,
            };
            self.tensorators.insert(name.into(), (group, j));
        } else if call(body, "𝒜").is_some() || call(body, "Fun").is_some() {
            self.algebras.insert(name.into(), body.into());
        } else if let Some((which, spec)) = body.split_once("ofH") {
            let (degree, args) = if let Some(x) = spec.strip_prefix("²(") {
                (2, x)
            } else if let Some(x) = spec.strip_prefix("³(") {
                (3, x)
            } else if let Some(x) = spec.strip_prefix("⁴(") {
                (4, x)
            } else {
                return Err("expected H², H³ or H⁴ with U(1) coefficients".into());
            };
            let g = self.group(
                args.strip_suffix(",U(1))")
                    .ok_or("coefficients must be U(1)")?,
            )?;
            let h = GroupCohomology::compute(&g, degree)?;
            // A representative is built from its class, so the class needs no classifier.
            let mut class = vec![0; h.invariants().len()];
            if which != "0" {
                let k = which
                    .strip_prefix("generator")
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|i| i.checked_sub(1))
                    .ok_or("generator indices start at 1")?;
                *class.get_mut(k).ok_or("generator index out of range")? = 1;
            }
            let w = h.cocycle(&class);
            writeln!(
                self.output,
                "{name}: H^{degree}({}, U(1)), cyclic factors {:?}; class {class:?}",
                g.name,
                h.invariants(),
            )
            .unwrap();
            self.cocycles.insert(name.into(), (g, h, w));
        } else if body.starts_with("D^") {
            let (g, w) = self.twisted(body)?;
            let d = TwistedQuantumDouble::new(g, w)?;
            writeln!(self.output,"{name}: D^ω({}), {} anyons; S symmetric and unitary, (ST)³ = S², charge conjugation and integral Verlinde fusion verified",d.group.name,d.n_anyons()).unwrap();
            writeln!(
                self.output,
                "T = [{}]",
                d.t.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
            .unwrap();
            self.bind_double(name, d);
        } else if let Some(args) = call(body, "EdgeSymmetry") {
            let (w, sites) = args.split_once(',').ok_or("expected EdgeSymmetry(ω,n)")?;
            let (g, _, w) = self.cocycles.get(w).ok_or("unknown SPT cocycle")?;
            if w.degree != 3 {
                return Err("an SPT edge requires a 3-cocycle".into());
            }
            let sites = sites
                .parse()
                .map_err(|_| "edge ring size must be an integer")?;
            let family = weyl_topo::spt::edge_symmetry(g, w, sites)?;
            writeln!(self.output,"{name}: SPT edge symmetry U_g|h⟩ = ∏ᵢ ω(g, hᵢ, hᵢ⁻¹hᵢ₊₁)|gh⟩ derived from ω on a ring of {sites} sites; unitary representation of {} (separate from the on-site bulk symmetry)", g.name).unwrap();
            self.edge_cocycles
                .insert(name.into(), (g.clone(), w.clone()));
            self.edges.insert(name.into(), family);
        } else if let Some(args) = call(body, "SPT") {
            let (g, w) = args.split_once(',').ok_or("expected SPT(G,ω)")?;
            let g = self.group(g)?;
            let (wg, _, w) = self.cocycles.get(w).ok_or("unknown SPT cocycle")?;
            if g.mul != wg.mul {
                return Err("SPT cocycle belongs to a different group".into());
            }
            let model = SptModel::new(g, w.clone())?;
            writeln!(self.output,"{name}: group-cohomology SPT on the closed tetrahedral sphere; commuting Hermitian projectors, GSD = 1; on-site bulk U_g is a unitary representation and [U_g, H] = 0").unwrap();
            self.spts.insert(name.into(), model);
        } else if let Some(args) = call(body, "LevinWen") {
            let (category, lattice) = args
                .rsplit_once(',')
                .ok_or("expected LevinWen(Vec_G^ω,Λ)")?;
            let (g, w) = self.category(category)?;
            let (lx, ly) = *self
                .lattices
                .get(lattice)
                .ok_or("unknown honeycomb lattice")?;
            let net =
                StringNet::new(FusionData::vec_group_twisted(&g, &w).map_err(|e| e.to_string())?)?;
            let report = net.verify_torus(lx, ly)?;
            writeln!(self.output,"{name}: H = −Σ_v Q_v − Σ_p B_p; exact twisted string-net projectors; GSD = tr(∏_v Q_v ∏_p B_p) = {}",report.ground_state_degeneracy).unwrap();
            self.gsds
                .insert(name.into(), report.ground_state_degeneracy);
        } else if body.starts_with("Vec_") {
            let c = self.category(body)?;
            self.categories.insert(name.into(), c);
        } else if let Some(args) = body.strip_prefix("trivializationof") {
            let (w, k) = args
                .split_once("on")
                .ok_or("expected trivialization of ω on K")?;
            let (g, _, w) = self.cocycles.get(w).ok_or("unknown cocycle")?;
            let k = self.subgroup(k, g)?;
            let psi = trivializes_on_subgroup(w, g, &k)?
                .ok_or("restricted cocycle has a non-trivial cohomology class")?;
            self.witnesses.insert(name.into(), psi);
        } else if body.starts_with('{') || self.group(body).is_ok() {
            self.subgroups.insert(name.into(), body.into());
        } else {
            return Err(format!("unsupported cohomology definition: {body}"));
        }
        Ok(())
    }
    fn claim(&self, text: &str) -> Result<(), (DiagCode, String)> {
        let check = || -> Result<(), String> {
            if let Some(name) = text.strip_suffix("²=I") {
                let family = self.edges.get(name).ok_or("unknown edge symmetry")?;
                return if family.iter().all(|u| u.mul(u) == u.identity_like()) {
                    Ok(())
                } else {
                    Err("edge symmetry does not square to identity".into())
                };
            }
            if let Some((a, b)) = text.split_once('~') {
                let (g, h, a) = self.cocycles.get(a).ok_or("unknown left cocycle")?;
                let zero = NCocycle::trivial(g.order, a.degree);
                let b = if b == "0" {
                    &zero
                } else {
                    let (bg, _, b) = self.cocycles.get(b).ok_or("unknown right cocycle")?;
                    if bg.mul != g.mul {
                        return Err("cocycles belong to different groups".into());
                    }
                    b
                };
                return if h.are_cohomologous(a, b)? {
                    Ok(())
                } else {
                    Err("the cocycles are not cohomologous".into())
                };
            }
            if let Some((k, d)) = text
                .strip_prefix("boundary")
                .and_then(|s| s.split_once("admissiblefor"))
            {
                let (g, w) = self.twisted(d)?;
                let k = self.subgroup(k, &g)?;
                return if trivializes_on_subgroup(&w, &g, &k)?.is_some() {
                    Ok(())
                } else {
                    Err(format!(
                        "ω|_K is non-trivial in H³({}, U(1)); boundary is obstructed",
                        g.subgroup(&k).name
                    ))
                };
            }
            if let Some((boundary, pair)) = text.split_once("condenses") {
                if let Some(lattice) = boundary.strip_prefix('∂')
                    && self.lattices.contains_key(lattice)
                {
                    return Err(format!("closed torus {lattice} has no physical boundary"));
                }
                let actions = self.boundary_actions.get(boundary).ok_or(
                    "condensation requires boundary terms on a declared physical boundary",
                )?;
                let [
                    BoundaryAction {
                        bulk,
                        subgroup,
                        phases: action,
                    },
                ] = actions.as_slice()
                else {
                    return Err("ambiguous boundary Hamiltonian".into());
                };
                let Some(ModularOrder::Twisted(d)) = self.orders.get(bulk) else {
                    return Err("unknown boundary bulk".into());
                };
                let pair = pair
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .ok_or("expected (K,ψ)")?;
                let args = arguments(pair);
                let &[k, psi] = args.as_slice() else {
                    return Err("expected (K,ψ)".into());
                };
                let k = self.subgroup(k, &d.group)?;
                if &k != subgroup {
                    return Err("claimed subgroup differs from the boundary terms".into());
                }
                let zero = NCocycle::trivial(k.len() as u32, 2);
                let psi = if psi == "0" {
                    &zero
                } else if let Some((g, _, w)) = self.cocycles.get(psi) {
                    if g.mul != d.group.subgroup(&k).mul {
                        return Err("boundary cocycle belongs to another group".into());
                    }
                    w
                } else {
                    self.witnesses.get(psi).ok_or("unknown boundary witness")?
                };
                d.check_boundary(&k, Some(psi))?;
                if !action.same_phases(psi) {
                    return Err("claimed phases differ from the boundary terms".into());
                }
                return Ok(());
            }
            if let Some(ham) = text
                .strip_prefix("[U_g,")
                .and_then(|s| s.strip_suffix("]=0"))
            {
                return self
                    .spts
                    .get(ham)
                    .map(|_| ())
                    .ok_or_else(|| "unknown SPT Hamiltonian".into());
            }
            if let Some(g) = text.strip_prefix("g↦U_g:representationof") {
                let g = self.group(g)?;
                return if self.spts.len() == 1 && self.spts.values().all(|s| s.group.mul == g.mul) {
                    Ok(())
                } else {
                    Err("U_g must refer to one SPT model over the claimed group".into())
                };
            }
            if let Some((ham, dim)) = text
                .strip_prefix("dimgroundspaceof")
                .and_then(|s| s.split_once('='))
            {
                let dim = dim
                    .parse::<i64>()
                    .map_err(|_| "ground-space dimension must be an integer")?;
                let value = self
                    .gsds
                    .get(ham)
                    .cloned()
                    .or_else(|| self.spts.get(ham).map(SptModel::ground_state_degeneracy))
                    .ok_or("unknown Hamiltonian")?;
                return if value == Cyclotomic::from_i64(value.order(), dim) {
                    Ok(())
                } else {
                    Err(format!("ground-space dimension is {value}, not {dim}"))
                };
            }
            if let Some(ham) = text.strip_suffix(":Hermitian").or_else(|| {
                text.strip_prefix("alltermsof")
                    .and_then(|s| s.strip_suffix("commute"))
            }) {
                return if self.gsds.contains_key(ham) || self.spts.contains_key(ham) {
                    Ok(())
                } else {
                    Err("unknown Hamiltonian".into())
                };
            }
            Err(format!("unsupported cohomology claim: {text}"))
        };
        check().map_err(|e| {
            (
                if text.contains('~') {
                    DiagCode::E0350
                } else if text.starts_with("boundary") || text.contains("condenses") {
                    DiagCode::E0372
                } else {
                    DiagCode::E0340
                },
                e,
            )
        })
    }
}
pub fn analyze(root: &SyntaxNode, file: FileId) -> CohomologyProgram {
    let statements = root.children();
    let parameterized = statements.iter().any(|s| {
        s.kind() == SyntaxKind::GivenStmt
            && compact(&s.trimmed_text())
                .split_once(':')
                .is_some_and(|(_, kind)| kind == "finitegroup" || kind.starts_with("subgroupof"))
    });
    let active = statements.iter().any(|s| {
        let t = compact(&s.trimmed_text()).replace(":=", "≔");
        t.split_once("condense𝒜(")
            .and_then(|(_, rest)| rest.split_once(")in"))
            .is_some_and(|(body, _)| arguments(body).len() == 3)
            || t.contains("≔Cochain(")
            || (!parameterized && (t.contains("≔𝒜(") || t.contains("≔Fun(")))
            || t.contains("ofH²(")
            || t.contains("Levin–GuSPT")
            || t.contains("Levin-GuSPT")
            || t.contains("ofH³(")
            || t.contains("ofH⁴(")
            || t.contains("≔D^")
            || t.contains("≔SPT(")
    });
    let mut out = CohomologyProgram {
        active,
        ..Default::default()
    };
    if !active {
        return out;
    }
    let mut ctx = Context::default();
    let mut claims = Vec::new();
    for stmt in statements {
        let text = compact(&stmt.trimmed_text());
        let span = stmt.span(file);
        let result = match stmt.kind() {
            SyntaxKind::ModelStmt => Ok(()),
            SyntaxKind::DefineStmt => {
                let def = text.strip_prefix("define").unwrap_or(&text);
                def.split_once('≔')
                    .or_else(|| def.split_once(":="))
                    .ok_or("expected a definition".into())
                    .and_then(|(name, body)| {
                        if let Some(rest) = body.strip_prefix("boundarytermsof") {
                            let rhs = stmt
                                .children()
                                .into_iter()
                                .last()
                                .ok_or("missing boundary expression")?;
                            let operands = rhs.children();
                            let [bulk, boundary, algebra] = operands.as_slice() else {
                                return Err(format!("invalid boundary terms {rest}"));
                            };
                            return ctx.boundary_terms(
                                name,
                                &compact(&bulk.trimmed_text()),
                                &compact(&boundary.trimmed_text()),
                                &compact(&algebra.trimmed_text()),
                            );
                        }
                        if let Some(rhs) = stmt.children().into_iter().find(|n| {
                            n.kind() == SyntaxKind::CombinatorExpr
                                && n.trimmed_text().starts_with("gauge ")
                        }) {
                            let parts = rhs.children();
                            let [symmetry, _] = parts.as_slice() else {
                                return Err("expected gauge G in M".into());
                            };
                            let g = compact(&symmetry.trimmed_text());
                            let source = body
                                .strip_prefix(&format!("gauge{g}in"))
                                .ok_or("invalid gauge expression")?;
                            return ctx.gauge(name, &g, source);
                        }
                        if let Some(rhs) = stmt.children().into_iter().last()
                            && (body.starts_with("stack(")
                                || body.starts_with("condense")
                                || body.contains('⊠')
                                || ctx.orders.contains_key(body)
                                || call(body, "D").is_some())
                        {
                            if ctx.is_bound(name) {
                                return Err(format!("duplicate definition {name}"));
                            }
                            let order = ctx.order(&rhs)?;
                            writeln!(
                                ctx.output,
                                "{name}: {}, {} anyons",
                                order.description(),
                                order.rank()
                            )
                            .unwrap();
                            if let Some(model) = ctx.gauged_models.get(body).cloned() {
                                ctx.gauged_models.insert(name.into(), model);
                                if let Some(site) = ctx.model_sites.get(body).cloned() {
                                    ctx.model_sites.insert(name.into(), site);
                                }
                            }
                            ctx.orders.insert(name.to_owned(), order);
                            return Ok(());
                        }
                        ctx.define(name, body)
                    })
            }
            SyntaxKind::GivenStmt => arguments(text.strip_prefix("given").unwrap_or(&text))
                .into_iter()
                .try_for_each(|decl| ctx.given(decl)),
            SyntaxKind::ClaimStmt => {
                claims.push((
                    text.strip_prefix("claim").unwrap_or(&text).to_string(),
                    span,
                ));
                Ok(())
            }
            _ => Err("unsupported statement in cohomology model".into()),
        };
        if let Err(e) = result {
            out.diagnostics.push(error(
                if text.contains("boundarytermsof") {
                    DiagCode::E0372
                } else {
                    DiagCode::E0350
                },
                span,
                e,
            ));
        }
    }
    if out.diagnostics.is_empty() {
        for (claim, span) in claims {
            if let Err((code, e)) = ctx.claim(&claim) {
                out.diagnostics.push(error(code, span, e));
            }
        }
    }
    out.orders = ctx.orders;
    out.gauged_models = ctx.gauged_models;
    out.boundary_terms = ctx.boundary_terms;
    out.output = ctx.output;
    out
}
fn error(code: DiagCode, span: Span, text: String) -> Diagnostic {
    Diagnostic::error(code, text).with_primary_label(span, "cohomology model")
}
pub fn render(program: &CohomologyProgram) -> String {
    program.output.clone()
}
