//! Exact cohomology, Dijkgraaf–Witten and SPT declarations, isolated from Pauli/SW.
use crate::modular_order::ModularOrder;
use std::{collections::BTreeMap, fmt::Write, sync::Arc};
use weyl_canonical::OperatorAlgebra;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::cohomology::CohomologyWitness;
use weyl_topo::fusion::coordinates::Coordinates;
use weyl_topo::{
    FusionData, GroupCohomology, NCocycle, SptModel, TwistedQuantumDouble, string_net::StringNet,
    trivializes_on_subgroup,
};

use crate::hir::Extent;
use crate::hir::{
    ClaimKind, Declarations, DefineDecl, DefinitionForm, GivenDecl, GivenIdentity, Item, ItemId,
    LatticeGeometry, LatticeSpec, LatticeSurface, Operator, Property, Script, Term,
};
use crate::steps::ModelSteps;

#[derive(Debug, Clone, Default)]
pub struct CohomologyProgram {
    pub cocycles: BTreeMap<String, (FinGroup, NCocycle)>,
    pub groups: BTreeMap<String, FinGroup>,
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub output: String,
    pub orders: BTreeMap<String, ModularOrder>,
    pub torus_equations: BTreeMap<u32, Arc<Coordinates>>,
    pub gauged_models: BTreeMap<String, Arc<StringNet>>,
    pub witnesses: Vec<CohomologyWitness>,
    pub spts: BTreeMap<String, Arc<SptModel>>,
    pub edge_actions: BTreeMap<String, (FinGroup, Vec<weyl_topo::MatrixUnitOp>)>,
    pub boundary_actions: Vec<BoundaryAction>,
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
    surfaces: BTreeMap<String, Option<LatticeSurface>>,
    edge_cocycles: BTreeMap<String, (FinGroup, NCocycle)>,
    spts: BTreeMap<String, Arc<SptModel>>,
    lattices: BTreeMap<String, (u32, u32)>,
    pub(crate) groups: BTreeMap<String, FinGroup>,
    subgroups: BTreeMap<String, Term>,
    witnesses: BTreeMap<String, NCocycle>,
    tensorators: BTreeMap<String, (FinGroup, NCocycle)>,
    pub(crate) algebras: BTreeMap<String, Term>,
    edges: BTreeMap<String, Vec<weyl_topo::MatrixUnitOp>>,
    categories: BTreeMap<String, (FinGroup, NCocycle)>,
    torus_equations: BTreeMap<u32, Arc<Coordinates>>,
    gsds: BTreeMap<String, Cyclotomic>,
    /// The models that carry the edge field of the lattice.
    pub(crate) edge_models: std::collections::BTreeSet<String>,
    output: String,
}

#[derive(Debug, Clone)]
pub struct BoundaryAction {
    pub multiplicities: Vec<u32>,
    pub bulk: String,
    pub subgroup: Vec<u32>,
    pub phases: NCocycle,
}

#[derive(Clone)]
struct VertexModel {
    site: String,
    levin_gu: bool,
}

/// A term as one word, the way a group or an algebra is named: `ℤ₂×ℤ₂`.
fn spelled(term: &Term) -> String {
    term.to_string().split_whitespace().collect()
}

/// The arguments of `name(…)`.
pub(crate) fn applied<'t>(term: &'t Term, name: &str) -> Option<&'t [Term]> {
    match term {
        Term::Apply {
            head,
            square: false,
            args,
        } if head.is_name(name) => Some(args),
        _ => None,
    }
}

/// The words and operands that follow the head word of a construction.
pub fn construction<'t>(term: &'t Term, head: &str) -> Option<&'t [Term]> {
    match term {
        Term::Construction(parts) if parts.first().is_some_and(|part| part.is_word(head)) => {
            Some(&parts[1..])
        }
        _ => None,
    }
}

/// `gauge G in M`: the symmetry and the matter model.
pub(crate) fn gauging(term: &Term) -> Option<(&Term, &Term)> {
    match construction(term, "gauge")? {
        [symmetry, word, source] if word.is_word("in") => Some((symmetry, source)),
        _ => None,
    }
}

/// `boundary terms of M at ∂Λ condensing A`: the bulk, the boundary and the algebra.
pub(crate) fn boundary_construction(term: &Term) -> Option<Result<[&Term; 3], String>> {
    let rest = construction(term, "boundary")?;
    Some(match rest {
        [terms, of, bulk, at, boundary, condensing, algebra]
            if terms.is_word("terms")
                && of.is_word("of")
                && at.is_word("at")
                && condensing.is_word("condensing") =>
        {
            Ok([bulk, boundary, algebra])
        }
        _ => Err(format!("invalid boundary terms {term}")),
    })
}

/// `paramagnet on vertices(Λ)` or `Levin–Gu SPT on vertices(Λ)`: whether it is the
/// Levin–Gu model, and the lattice.
pub(crate) fn vertex_construction(term: &Term) -> Option<(bool, &str)> {
    let Term::Construction(parts) = term else {
        return None;
    };
    let (levin_gu, cells) = match parts.as_slice() {
        [head, on, cells] if head.is_word("paramagnet") && on.is_word("on") => (false, cells),
        [head, spt, on, cells]
            if (head.is_word("Levin–Gu") || head.is_word("Levin-Gu"))
                && spt.is_word("SPT")
                && on.is_word("on") =>
        {
            (true, cells)
        }
        _ => return None,
    };
    match applied(cells, "vertices")? {
        [site] => Some((levin_gu, site.name()?)),
        _ => None,
    }
}

/// `D^ω(G)`: the cocycle and the group.
fn twisted_double(term: &Term) -> Option<(&str, &Term)> {
    let Term::Apply {
        head,
        square: false,
        args,
    } = term
    else {
        return None;
    };
    let (Term::Scripted { base, scripts }, [group]) = (head.as_ref(), args.as_slice()) else {
        return None;
    };
    match scripts.as_slice() {
        [Script::Sup(twist)] if base.is_name("D") => match twist.as_slice() {
            [twist] => Some((twist.name()?, group)),
            _ => None,
        },
        _ => None,
    }
}

/// `Vec_G^ω`: the group and the cocycle.
fn twisted_vec(term: &Term) -> Option<(&Term, &str)> {
    let Term::Scripted { base, scripts } = term else {
        return None;
    };
    match scripts.as_slice() {
        [Script::Sub(group), Script::Sup(twist)] if base.is_name("Vec") => {
            match (group.as_slice(), twist.as_slice()) {
                ([group], [twist]) => Some((group, twist.name()?)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn label(term: &Term) -> Option<u32> {
    term.integer().and_then(|n| u32::try_from(n).ok())
}

impl Context {
    fn given(&mut self, decl: &GivenDecl) -> Result<(), String> {
        for name in &decl.names {
            self.declare(name, &decl.identity)?;
        }
        Ok(())
    }

    fn declare(&mut self, name: &str, identity: &GivenIdentity) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate declaration {name}"));
        }
        match identity {
            GivenIdentity::Lattice(spec)
                if !spec.oriented
                    && let Some((ref circumference, ref height)) = spec.trivalent_torus() =>
            {
                let fixed = |extent: &Option<Extent>| match extent {
                    Some(Extent::Fixed(n)) => u32::try_from(*n).ok(),
                    _ => None,
                };
                let sizes = fixed(circumference)
                    .zip(fixed(height))
                    .ok_or("invalid torus extents")?;
                self.lattices.insert(name.into(), sizes);
                Ok(())
            }
            GivenIdentity::Lattice(LatticeSpec {
                oriented: true,
                cell,
                geometry: LatticeGeometry::Extended { surface, .. },
                ..
            }) if cell
                .as_deref()
                .is_none_or(|c| c == &crate::hir::LatticeCell::square()) =>
            {
                self.surfaces.insert(name.into(), *surface);
                Ok(())
            }
            GivenIdentity::Boundary { host, .. } => {
                let lattice = host.as_str();
                if self.lattices.contains_key(lattice) {
                    return Err(format!("closed torus {lattice} has no physical boundary"));
                }
                let surface = self
                    .surfaces
                    .get(lattice)
                    .ok_or_else(|| format!("unknown lattice {lattice}"))?;
                if *surface != Some(LatticeSurface::HalfPlane) {
                    return Err(format!(
                        "a physical boundary requires a half-plane lattice, got {lattice}"
                    ));
                }
                self.boundaries.insert(name.into(), lattice.into());
                Ok(())
            }
            GivenIdentity::FiniteGroup {
                instance: Some(factors),
            } => self
                .group(&GivenIdentity::topo_group_name(factors))
                .map(|g| {
                    self.groups.insert(name.into(), g);
                }),
            _ => Err(format!("unsupported declaration of {name}")),
        }
    }

    fn group(&self, s: &str) -> Result<FinGroup, String> {
        self.groups
            .get(s)
            .cloned()
            .or_else(|| FinGroup::named(s))
            .ok_or_else(|| format!("unknown finite group {s}"))
    }
    fn group_of(&self, term: &Term) -> Result<FinGroup, String> {
        self.group(&spelled(term))
    }
    fn subgroup(&self, term: &Term, g: &FinGroup) -> Result<Vec<u32>, String> {
        let term = self.subgroups.get(&spelled(term)).unwrap_or(term);
        if let Term::Set(elements) = term {
            if let [one] = elements.as_slice()
                && one.integer() == Some(1)
            {
                return Ok(vec![0]);
            }
            let elements = elements
                .iter()
                .map(|x| {
                    label(x).ok_or_else(|| "subgroup elements must be integer labels".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            if !g.is_subgroup(&elements) {
                return Err("expected a sorted subgroup containing identity 0; {1} denotes the trivial subgroup".into());
            }
            return Ok(elements);
        }
        let k = self.group_of(term)?;
        if k.mul == g.mul {
            Ok((0..g.order).collect())
        } else {
            Err("specify the subgroup embedding as element labels".into())
        }
    }
    fn twisted(&self, term: &Term) -> Result<(FinGroup, NCocycle), String> {
        let (w, g) = twisted_double(term).ok_or("expected D^ω(G)")?;
        let g = self.group_of(g)?;
        let (wg, _, omega) = self
            .cocycles
            .get(w)
            .ok_or_else(|| format!("unknown cocycle {w}"))?;
        if wg.mul != g.mul || omega.degree != 3 {
            return Err("D^ω(G) requires a 3-cocycle on G".into());
        }
        Ok((g, omega.clone()))
    }
    fn category(&self, term: &Term) -> Result<(FinGroup, NCocycle), String> {
        if let Some(c) = self.categories.get(&spelled(term)) {
            return Ok(c.clone());
        }
        let (g, w) = twisted_vec(term).ok_or("expected Vec_G^ω")?;
        let g = self.group_of(g)?;
        let (wg, _, omega) = self.cocycles.get(w).ok_or("unknown associator cocycle")?;
        if wg.mul != g.mul || omega.degree != 3 {
            return Err("Vec_G^ω requires a 3-cocycle on G".into());
        }
        Ok((g, omega.clone()))
    }
    /// `U_g`: a family over a group element whose name the program does not define,
    /// which stands for the on-site action of the symmetry. Returns the element.
    fn onsite_action<'t>(&self, term: &'t Term) -> Option<&'t str> {
        let Term::Scripted { base, scripts } = term else {
            return None;
        };
        let [Script::Sub(index)] = scripts.as_slice() else {
            return None;
        };
        let [element] = index.as_slice() else {
            return None;
        };
        let free = base.name().is_some_and(|name| !self.is_bound(name))
            && !self.edges.contains_key(&term.to_string());
        element.name().filter(|_| free)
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

    pub(crate) fn order(&self, term: &Term) -> Result<ModularOrder, String> {
        if let Some(t) = self.orders.get(&spelled(term)) {
            return Ok(t.clone());
        }
        match term {
            Term::Paren(inner) => match inner.as_slice() {
                [one] => self.order(one),
                _ => Err(format!("unknown topological order {term}")),
            },
            Term::Binary {
                operator: Operator::BoxTimes,
                lhs,
                rhs,
            } => self.order(lhs)?.deligne(self.order(rhs)?),
            _ => {
                if let Some(rest) = construction(term, "stack") {
                    let parts = match rest {
                        [Term::Paren(parts)] if parts.len() >= 2 => parts,
                        _ => return Err("stack needs at least two orders".into()),
                    };
                    let on_edges = |part: &Term| {
                        part.name().is_some_and(|n| {
                            self.edge_models.contains(n) || self.gauged_models.contains_key(n)
                        })
                    };
                    if parts.iter().filter(|part| on_edges(part)).count() >= 2 {
                        return Err("the stacked models share the degrees of freedom on the edges, so their algebras do not form a tensor product; candidates: `stack` of their topological orders, or models on different site sets".into());
                    }
                    return parts[1..]
                        .iter()
                        .try_fold(self.order(&parts[0])?, |a, b| a.deligne(self.order(b)?));
                }
                if let Some(rest) = construction(term, "condense") {
                    return match rest {
                        [algebra, word, of] if word.is_word("in") => {
                            self.condense(&self.order(of)?, algebra)
                        }
                        _ => Err("expected condense A in 𝒞".into()),
                    };
                }
                if twisted_double(term).is_some() {
                    let (group, twist) = self.twisted(term)?;
                    return Ok(ModularOrder::Twisted(Arc::new(TwistedQuantumDouble::new(
                        group, twist,
                    )?)));
                }
                let unknown = || format!("unknown topological order {term}");
                let [group] = applied(term, "D").ok_or_else(unknown)? else {
                    return Err(unknown());
                };
                if let Some(t) = crate::hir::parse_double(&spelled(term)) {
                    return Ok(ModularOrder::Abelian(t));
                }
                ModularOrder::double(self.group_of(group)?)
            }
        }
    }

    fn condense(&self, order: &ModularOrder, expr: &Term) -> Result<ModularOrder, String> {
        let expr = self.algebras.get(&spelled(expr)).unwrap_or(expr);
        if let Some(args) = applied(expr, "Fun") {
            let [
                Term::Binary {
                    operator: Operator::Divide,
                    lhs: ambient,
                    rhs: subgroup,
                },
            ] = args
            else {
                return Err("expected Fun(G/H)".into());
            };
            let (group, _) = order.group_data()?;
            if self.group_of(ambient)?.mul != group.mul {
                return Err("function algebra belongs to another group".into());
            }
            let h = self.subgroup(subgroup, &group)?;
            return order.condense_quotient(&h, &[0], &NCocycle::trivial(h.len() as u32, 2));
        }
        let Some(args) = applied(expr, "𝒜") else {
            return order.condense(&spelled(expr));
        };
        let (g, w) = order.group_data()?;
        match args {
            [h, f, j] => {
                let h = self.subgroup(h, &g)?;
                let f = self.subgroup(f, &g)?;
                let local = g.subgroup(&h);
                let j = if j.integer() == Some(0) {
                    NCocycle::trivial(local.order, 2)
                } else {
                    let (on, j) = self
                        .tensorators
                        .get(&spelled(j))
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
                    Some(mu) if mu.integer() == Some(0) => zero,
                    Some(mu) => {
                        let name = spelled(mu);
                        let name = name.as_str();
                        if let Some(j) = self.witnesses.get(name) {
                            j.clone()
                        } else {
                            let (on, _, j) =
                                self.cocycles.get(name).ok_or("unknown subgroup cocycle")?;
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

    fn vertex_model(&self, expr: &Term) -> Result<Option<VertexModel>, String> {
        if let Some(model) = self.vertex_models.get(&spelled(expr)) {
            return Ok(Some(model.clone()));
        }
        let Some((levin_gu, site)) = vertex_construction(expr) else {
            return Ok(None);
        };
        if !self.surfaces.contains_key(site) && !self.lattices.contains_key(site) {
            return Err(format!("unknown lattice {site}"));
        }
        Ok(Some(VertexModel {
            site: site.into(),
            levin_gu,
        }))
    }

    fn gauge(&mut self, name: &str, symmetry: &Term, source: &Term) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        let expr = source.unparenthesized();
        if let Some((g, w)) = self.edge_cocycles.get(&spelled(expr)) {
            let subgroup = self.subgroup(symmetry, g)?;
            if trivializes_on_subgroup(w, g, &subgroup)?.is_none() {
                return Err(format!(
                    "the edge anomaly restricts nontrivially to {symmetry}"
                ));
            }
            return Err("gauging a two-dimensional model requires its bulk on-site action".into());
        }
        if let Some(VertexModel { site, levin_gu }) = self.vertex_model(expr)? {
            let group = self.group_of(symmetry)?;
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
            .get(&spelled(expr))
            .ok_or_else(|| format!("{source} is not an SPT bulk with an on-site action"))?;
        let subgroup = self.subgroup(symmetry, &model.group)?;
        if !model.group.is_normal_subgroup(&subgroup) {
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
        symmetry: &Term,
        source: &Term,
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
        bulk: &Term,
        boundary: &Term,
        algebra: &Term,
    ) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        let boundary = spelled(boundary);
        let boundary = boundary.as_str();
        let site = self.boundaries.get(boundary).ok_or("unknown boundary")?;
        let bulk = spelled(bulk);
        let bulk = bulk.as_str();
        if self.model_sites.get(bulk) != Some(site) {
            return Err("bulk and boundary must share a lattice".into());
        }
        let Some(ModularOrder::Twisted(d)) = self.orders.get(bulk) else {
            return Err("expected a gauged quantum-double model".into());
        };
        let algebra = self.algebras.get(&spelled(algebra)).unwrap_or(algebra);
        let (k, mu) = match applied(algebra, "𝒜").ok_or("expected 𝒜(K,μ)")? {
            [k] => (k, None),
            [k, m] => (k, Some(m)),
            _ => return Err("expected 𝒜(K,μ)".into()),
        };
        let k = self.subgroup(k, &d.group)?;
        let local = d.group.subgroup(&k);
        let cocycle = match mu {
            None => weyl_topo::Cocycle::trivial(local.order),
            Some(mu) if mu.integer() == Some(0) => weyl_topo::Cocycle::trivial(local.order),
            Some(mu) => {
                let (g, _, w) = self
                    .cocycles
                    .get(&spelled(mu))
                    .ok_or("unknown boundary cocycle")?;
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
        let object = d.multiplicities(&k, &cocycle)?;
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
                multiplicities: object.clone(),
                bulk: bulk.into(),
                subgroup: k,
                phases: action,
            });
        self.boundary_terms.insert(name.into(), Arc::new(terms));
        writeln!(self.output,"{name}: twisted subgroup vertex averages and edge projectors at {boundary}, condensation multiplicities {object:?}").unwrap();
        Ok(())
    }

    fn define(&mut self, name: &str, form: &DefinitionForm) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        let body = match form {
            DefinitionForm::Expression(body) => body,
            DefinitionForm::Cocycle {
                generator,
                cohomology,
            } => {
                let degree = match cohomology.degree {
                    degree @ 2..=4 => degree as usize,
                    _ => return Err("expected H², H³ or H⁴ with U(1) coefficients".into()),
                };
                let g = self.group(&cohomology.group_name())?;
                let h = GroupCohomology::compute(&g, degree)?;
                // A representative is built from its class, so the class needs no classifier.
                let mut class = vec![0; h.invariants().len()];
                if let Some(index) = generator {
                    let k = index
                        .parse::<usize>()
                        .ok()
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
                return Ok(());
            }
            DefinitionForm::Trivialization { cocycle, on } => {
                let (g, _, w) = self
                    .cocycles
                    .get(cocycle.as_str())
                    .ok_or("unknown cocycle")?;
                let k = self.subgroup(&Term::Name(on.clone()), g)?;
                let psi = trivializes_on_subgroup(w, g, &k)?
                    .ok_or("restricted cocycle has a non-trivial cohomology class")?;
                self.witnesses.insert(name.into(), psi);
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unsupported cohomology definition: {}",
                    other.written()
                ));
            }
        };
        if let Some(model) = self.vertex_model(body)? {
            self.vertex_models.insert(name.into(), model);
        } else if let Some(args) = applied(body, "Cochain") {
            let [g, den, values] = args else {
                return Err("expected Cochain(H,den,(values))".into());
            };
            let group = self.group_of(g)?;
            let den = label(den).ok_or("expected a positive root order")?;
            let Term::Paren(values) = values else {
                return Err("expected row-major cochain entries".into());
            };
            let values = values
                .iter()
                .map(|v| label(v).ok_or("invalid cochain entry"))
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
        } else if applied(body, "𝒜").is_some() || applied(body, "Fun").is_some() {
            self.algebras.insert(name.into(), body.clone());
        } else if twisted_double(body).is_some() {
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
        } else if let Some(args) = applied(body, "EdgeSymmetry") {
            let [w, sites] = args else {
                return Err("expected EdgeSymmetry(ω,n)".into());
            };
            let (g, _, w) = self
                .cocycles
                .get(&spelled(w))
                .ok_or("unknown SPT cocycle")?;
            if w.degree != 3 {
                return Err("an SPT edge requires a 3-cocycle".into());
            }
            let sites = sites
                .integer()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("edge ring size must be an integer")?;
            let family = weyl_topo::spt::edge_symmetry(g, w, sites)?;
            writeln!(self.output,"{name}: SPT edge symmetry U_g|h⟩ = ∏ᵢ ω(g, hᵢ, hᵢ⁻¹hᵢ₊₁)|gh⟩ derived from ω on a ring of {sites} sites; action of {} (separate from the on-site bulk symmetry)", g.name).unwrap();
            self.edge_cocycles
                .insert(name.into(), (g.clone(), w.clone()));
            self.edges.insert(name.into(), family);
        } else if let Some(args) = applied(body, "SPT") {
            let [g, w] = args else {
                return Err("expected SPT(G,ω)".into());
            };
            let g = self.group_of(g)?;
            let (wg, _, w) = self
                .cocycles
                .get(&spelled(w))
                .ok_or("unknown SPT cocycle")?;
            if g.mul != wg.mul {
                return Err("SPT cocycle belongs to a different group".into());
            }
            let model = SptModel::new(g, w.clone())?;
            writeln!(
                self.output,
                "{name}: group-cohomology SPT on the closed tetrahedral sphere"
            )
            .unwrap();
            self.spts.insert(name.into(), Arc::new(model));
        } else if let Some(args) = applied(body, "LevinWen") {
            let [category, lattice] = args else {
                return Err("expected LevinWen(Vec_G^ω,Λ)".into());
            };
            let (g, w) = self.category(category)?;
            let (lx, ly) = *self
                .lattices
                .get(&spelled(lattice))
                .ok_or("unknown honeycomb lattice")?;
            let net =
                StringNet::new(FusionData::vec_group_twisted(&g, &w).map_err(|e| e.to_string())?)?;
            let n = net.category.n;
            let equations = Arc::make_mut(self.torus_equations.entry(n).or_default());
            let report = net.torus_contractions(lx, ly, equations.record_steps(n))?;
            writeln!(self.output,"{name}: H = −Σ_v Q_v − Σ_p B_p; exact twisted string-net projectors; GSD = tr(∏_v Q_v ∏_p B_p) = {}",report.ground_state_degeneracy).unwrap();
            self.gsds
                .insert(name.into(), report.ground_state_degeneracy);
        } else if twisted_vec(body).is_some() {
            let c = self.category(body)?;
            self.categories.insert(name.into(), c);
        } else if matches!(body, Term::Set(_)) || self.group_of(body).is_ok() {
            self.subgroups.insert(name.into(), body.clone());
        } else {
            return Err(format!("unsupported cohomology definition: {body}"));
        }
        Ok(())
    }

    fn hamiltonian_known(&self, name: &str) -> Result<(), String> {
        if self.gsds.contains_key(name) || self.spts.contains_key(name) {
            Ok(())
        } else {
            Err("unknown Hamiltonian".into())
        }
    }

    fn claim(&self, claim: &ClaimKind) -> Result<Option<CohomologyWitness>, Diagnostic> {
        let mut witness = None;
        use weyl_syntax::{ClaimCause, ClaimFailure};
        let mut failure = ClaimFailure::Undecided(ClaimCause::MissingInput);
        let mut check = || -> Result<(), String> {
            match claim {
                ClaimKind::Equation {
                    lhs,
                    rhs,
                    approx: false,
                    ..
                } => {
                    if let (Term::Scripted { base, scripts }, true) = (lhs, rhs.is_name("I"))
                        && let Some((Script::Sup(power), rest)) = scripts.split_last()
                        && let [power] = power.as_slice()
                        && power.integer() == Some(2)
                    {
                        let name = if rest.is_empty() {
                            base.to_string()
                        } else {
                            Term::Scripted {
                                base: base.clone(),
                                scripts: rest.to_vec(),
                            }
                            .to_string()
                        };
                        let family = self.edges.get(&name).ok_or("unknown edge symmetry")?;
                        return if family.iter().all(|u| u.mul(u) == u.identity_like()) {
                            Ok(())
                        } else {
                            failure = ClaimFailure::Refuted(DiagCode::E0341);
                            Err("edge symmetry does not square to identity".into())
                        };
                    }
                    if let (Term::Bracket { args, anti: false }, Some(0)) = (lhs, rhs.integer())
                        && let [action, ham] = args.as_slice()
                        && self.onsite_action(action).is_some()
                    {
                        return self
                            .spts
                            .get(&spelled(ham))
                            .map(|_| ())
                            .ok_or_else(|| "unknown SPT Hamiltonian".into());
                    }
                }
                ClaimKind::Cohomologous { lhs, rhs } => {
                    let (g, h, a) = self
                        .cocycles
                        .get(&spelled(lhs))
                        .ok_or("unknown left cocycle")?;
                    let zero = NCocycle::trivial(g.order, a.degree);
                    let b = if rhs.integer() == Some(0) {
                        &zero
                    } else {
                        let (bg, _, b) = self
                            .cocycles
                            .get(&spelled(rhs))
                            .ok_or("unknown right cocycle")?;
                        if bg.mul != g.mul {
                            return Err("cocycles belong to different groups".into());
                        }
                        b
                    };
                    return if let Some(p) = h.equivalence_witness(a, b)? {
                        witness = Some(CohomologyWitness::Equivalent(
                            g.clone(),
                            a.clone(),
                            b.clone(),
                            p,
                        ));
                        Ok(())
                    } else {
                        Err("the cocycles are not cohomologous".into())
                    };
                }
                ClaimKind::Admissibility { boundary, phase } => {
                    let (g, w) = self.twisted(phase)?;
                    let k = self.subgroup(&Term::Name(boundary.clone()), &g)?;
                    return if let Some(p) = trivializes_on_subgroup(&w, &g, &k)? {
                        witness = Some(CohomologyWitness::Admissible(g, w, k, p));
                        Ok(())
                    } else {
                        Err(format!(
                            "ω|_K is non-trivial in H³({}, U(1)); boundary is obstructed",
                            g.subgroup(&k).name
                        ))
                    };
                }
                ClaimKind::Condenses {
                    boundary,
                    condensate,
                    lagrangian_of: None,
                    place: None,
                    under: None,
                } => {
                    let boundary = spelled(boundary);
                    if let Some(lattice) = boundary.strip_prefix('∂')
                        && self.lattices.contains_key(lattice)
                    {
                        return Err(format!("closed torus {lattice} has no physical boundary"));
                    }
                    let actions = self.boundary_actions.get(&boundary).ok_or(
                        "condensation requires boundary terms on a declared physical boundary",
                    )?;
                    let [
                        BoundaryAction {
                            bulk,
                            subgroup,
                            phases: action,
                            ..
                        },
                    ] = actions.as_slice()
                    else {
                        return Err("ambiguous boundary Hamiltonian".into());
                    };
                    let Some(ModularOrder::Twisted(d)) = self.orders.get(bulk) else {
                        return Err("unknown boundary bulk".into());
                    };
                    let (k, psi) = match condensate {
                        Term::Paren(pair) => match pair.as_slice() {
                            [k, psi] => (k, psi),
                            _ => return Err("expected (K,ψ)".into()),
                        },
                        _ => return Err("expected (K,ψ)".into()),
                    };
                    let k = self.subgroup(k, &d.group)?;
                    if &k != subgroup {
                        return Err("claimed subgroup differs from the boundary terms".into());
                    }
                    let zero = NCocycle::trivial(k.len() as u32, 2);
                    let witness = spelled(psi);
                    let witness = witness.as_str();
                    let psi = if psi.integer() == Some(0) {
                        &zero
                    } else if let Some((g, _, w)) = self.cocycles.get(witness) {
                        if g.mul != d.group.subgroup(&k).mul {
                            return Err("boundary cocycle belongs to another group".into());
                        }
                        w
                    } else {
                        self.witnesses
                            .get(witness)
                            .ok_or("unknown boundary witness")?
                    };
                    // The kernel checks dψ = ω|K on the action itself. Here bind
                    // the claimed witness to that exact action.
                    if psi.degree != 2 || psi.order != k.len() as u32 {
                        return Err("invalid boundary 2-cochain".into());
                    }
                    if !action.same_phases(psi) {
                        return Err("claimed phases differ from the boundary terms".into());
                    }
                    return Ok(());
                }
                ClaimKind::Representation {
                    element,
                    family,
                    group,
                } if self.onsite_action(family) == Some(element.as_str()) => {
                    let g = self.group(&group.join("×"))?;
                    return if self.spts.len() == 1
                        && self.spts.values().all(|s| s.group.mul == g.mul)
                    {
                        Ok(())
                    } else {
                        Err("U_g must refer to one SPT model over the claimed group".into())
                    };
                }
                ClaimKind::GroundSpace { of, dimension } => {
                    let dim = dimension
                        .integer()
                        .and_then(|n| i64::try_from(n).ok())
                        .ok_or("ground-space dimension must be an integer")?;
                    let value = self
                        .gsds
                        .get(of.as_str())
                        .cloned()
                        .or_else(|| {
                            self.spts
                                .get(of.as_str())
                                .map(|s| s.ground_state_degeneracy())
                        })
                        .ok_or("unknown Hamiltonian")?;
                    return if value == Cyclotomic::from_i64(value.order(), dim) {
                        Ok(())
                    } else {
                        failure = ClaimFailure::Refuted(DiagCode::E0341);
                        Err(format!("ground-space dimension is {value}, not {dim}"))
                    };
                }
                ClaimKind::Property {
                    targets,
                    properties,
                } if properties.as_slice() == [Property::Hermitian] => {
                    return targets
                        .iter()
                        .try_for_each(|target| self.hamiltonian_known(&spelled(target)));
                }
                ClaimKind::Commutation { of, under: None } => {
                    return self.hamiltonian_known(of);
                }
                _ => {}
            }
            failure = ClaimFailure::Undecided(ClaimCause::Unsupported);
            Err(format!("unsupported cohomology claim: {claim}"))
        };
        check().map(|()| witness).map_err(|e| match claim {
            ClaimKind::Cohomologous { .. } => Diagnostic::error(DiagCode::E0350, e),
            ClaimKind::Admissibility { .. } | ClaimKind::Condenses { .. } => {
                Diagnostic::error(DiagCode::E0372, e)
            }
            _ => failure.diagnostic(e),
        })
    }

    /// One definition, by the construction its right-hand side is written as.
    fn definition(&mut self, decl: &DefineDecl) -> Result<(), String> {
        let name = decl.heads.iter().map(spelled).collect::<Vec<_>>().join(",");
        let DefinitionForm::Expression(body) = &decl.form else {
            return self.define(&name, &decl.form);
        };
        if let Some(operands) = boundary_construction(body) {
            let [bulk, boundary, algebra] = operands?;
            return self.boundary_terms(&name, bulk, boundary, algebra);
        }
        if construction(body, "gauge").is_some() {
            let (symmetry, source) = gauging(body).ok_or("expected gauge G in M")?;
            return self.gauge(&name, symmetry, source);
        }
        let named = body.name();
        if construction(body, "stack").is_some()
            || construction(body, "condense").is_some()
            || matches!(
                body.unparenthesized(),
                Term::Binary {
                    operator: Operator::BoxTimes,
                    ..
                }
            )
            || named.is_some_and(|other| self.orders.contains_key(other))
            || applied(body, "D").is_some()
        {
            if self.is_bound(&name) {
                return Err(format!("duplicate definition {name}"));
            }
            let order = self.order(body)?;
            writeln!(
                self.output,
                "{name}: {}, {} anyons",
                order.description(),
                order.rank()
            )
            .unwrap();
            if let Some(other) = named
                && let Some(model) = self.gauged_models.get(other).cloned()
            {
                self.gauged_models.insert(name.clone(), model);
                if let Some(site) = self.model_sites.get(other).cloned() {
                    self.model_sites.insert(name.clone(), site);
                }
            }
            self.orders.insert(name, order);
            return Ok(());
        }
        self.define(&name, &decl.form)
    }
}

/// Whether a definition is one only this module reads.
fn cohomological(form: &DefinitionForm, parameterized: bool) -> bool {
    let body = match form {
        DefinitionForm::Cocycle { .. } => return true,
        DefinitionForm::Expression(body) => body,
        _ => return false,
    };
    applied(body, "Cochain").is_some()
        || applied(body, "SPT").is_some()
        || twisted_double(body).is_some()
        || (!parameterized && (applied(body, "𝒜").is_some() || applied(body, "Fun").is_some()))
        || body.contains(&|term| {
            vertex_construction(term).is_some_and(|(levin_gu, _)| levin_gu)
                || matches!(
                    construction(term, "condense"),
                    Some([algebra, ..]) if applied(algebra, "𝒜").is_some_and(|args| args.len() == 3)
                )
        })
}

/// Whether a program defines a cochain, an SPT phase, a twisted double or a condensation
/// of one.
pub(crate) fn selected(declared: &Declarations) -> bool {
    let parameterized = parameterized(declared);
    declared.statements().any(|(item, _)| match item {
        Item::Define(decl) => cohomological(&decl.form, parameterized),
        _ => false,
    })
}

/// Whether the group of the program is a parameter.
fn parameterized(declared: &Declarations) -> bool {
    declared.givens().any(|(decl, _)| {
        matches!(
            decl.identity,
            GivenIdentity::FiniteGroup { instance: None } | GivenIdentity::Subgroup { .. }
        )
    })
}

/// The cohomology program of `declared`: one step reads the declarations, which build one
/// context, and one step per claim checks it against that context. A claim may consult
/// any part of the context, so its step reads every declaration the context is built
/// from.
pub(crate) fn analyze(declared: &Declarations, steps: &mut ModelSteps) -> CohomologyProgram {
    let mut out = CohomologyProgram {
        active: true,
        ..Default::default()
    };
    let parameterized = parameterized(declared);
    let reads: Vec<ItemId> = declared
        .items_in_order()
        .filter(|(_, item, _)| !matches!(item, Item::Claim(_)))
        .map(|(id, _, _)| id)
        .collect();
    let read = steps.step(
        ("cohomology", None, 0),
        &reads,
        true,
        format!("{reads:?}{parameterized}"),
        || Arc::new(read_declarations(declared)),
    );
    let (ctx, diagnostics) = &*read;
    out.diagnostics.clone_from(diagnostics);
    if out.diagnostics.is_empty() {
        let context = {
            use std::hash::{Hash, Hasher};
            let mut h = std::hash::DefaultHasher::new();
            for id in &reads {
                format!("{:?}", declared.items[*id]).hash(&mut h);
            }
            h.finish()
        };
        let mut seen = BTreeMap::new();
        for (id, item, span) in declared.items_in_order() {
            let Item::Claim(decl) = item else { continue };
            for clause in &decl.clauses {
                let nth = seen.entry(id).or_insert(0usize);
                let key = ("cohomology", Some(id), *nth);
                *nth += 1;
                let checked = steps.step(key, &[id], false, format!("{clause:?}{context}"), || {
                    ctx.claim(clause)
                });
                match checked {
                    Ok(Some(w)) => out.witnesses.push(w),
                    Ok(None) => {}
                    Err(diagnostic) => out
                        .diagnostics
                        .push(diagnostic.with_primary_label(span, "cohomology model")),
                }
            }
        }
    }
    out.spts = ctx.spts.clone();
    out.edge_actions = ctx
        .edges
        .iter()
        .map(|(name, ops)| {
            (
                name.clone(),
                (ctx.edge_cocycles[name].0.clone(), ops.clone()),
            )
        })
        .collect();
    out.orders = ctx.orders.clone();
    out.boundary_actions = ctx.boundary_actions.values().flatten().cloned().collect();
    out.cocycles = ctx
        .cocycles
        .iter()
        .map(|(name, (group, _, omega))| (name.clone(), (group.clone(), omega.clone())))
        .collect();
    out.groups = ctx.groups.clone();
    out.gauged_models = ctx.gauged_models.clone();
    out.torus_equations = ctx.torus_equations.clone();
    out.boundary_terms = ctx.boundary_terms.clone();
    out.output = ctx.output.clone();
    out
}

/// The context the declarations of `declared` other than claims build, with what they
/// report.
fn read_declarations(declared: &Declarations) -> (Context, Vec<Diagnostic>) {
    let mut ctx = Context::default();
    let mut diagnostics = Vec::new();
    for (item, span) in declared.statements() {
        let (result, code) = match item {
            Item::Given(decl) => (ctx.given(decl), DiagCode::E0350),
            Item::Define(decl) => (
                ctx.definition(decl),
                match &decl.form {
                    DefinitionForm::Expression(body)
                        if construction(body, "boundary").is_some() =>
                    {
                        DiagCode::E0372
                    }
                    _ => DiagCode::E0350,
                },
            ),
            Item::Claim(_) => (Ok(()), DiagCode::E0350),
            _ => (
                Err("unsupported statement in cohomology model".into()),
                DiagCode::E0350,
            ),
        };
        if let Err(e) = result {
            diagnostics.push(error(code, span, e));
        }
    }
    (ctx, diagnostics)
}
fn error(code: DiagCode, span: Span, text: String) -> Diagnostic {
    Diagnostic::error(code, text).with_primary_label(span, "cohomology model")
}
pub fn render(program: &CohomologyProgram) -> String {
    program.output.clone()
}
