//! Exact cohomology, Dijkgraaf–Witten and SPT declarations, isolated from Pauli/SW.
use std::{collections::BTreeMap, fmt::Write};
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::{
    FinGroup, FusionData, GroupCohomology, NCocycle, SptModel, TwistedQuantumDouble,
    string_net::StringNet, trivializes_on_subgroup,
};

#[derive(Debug, Clone, Default)]
pub struct CohomologyProgram {
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub output: String,
}
#[derive(Default)]
struct Context {
    cocycles: BTreeMap<String, (FinGroup, GroupCohomology, NCocycle)>,
    doubles: BTreeMap<String, TwistedQuantumDouble>,
    spts: BTreeMap<String, SptModel>,
    lattices: BTreeMap<String, (u32, u32)>,
    groups: BTreeMap<String, FinGroup>,
    subgroups: BTreeMap<String, String>,
    witnesses: BTreeMap<String, NCocycle>,
    edges: BTreeMap<String, Vec<weyl_topo::MatrixUnitOp>>,
    categories: BTreeMap<String, (FinGroup, NCocycle)>,
    gsds: BTreeMap<String, Cyclotomic>,
    output: String,
}
fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}
fn call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    s.strip_prefix(name)?.strip_prefix('(')?.strip_suffix(')')
}
impl Context {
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
        self.cocycles.contains_key(name)
            || self.doubles.contains_key(name)
            || self.spts.contains_key(name)
            || self.gsds.contains_key(name)
            || self.groups.contains_key(name)
            || self.subgroups.contains_key(name)
            || self.categories.contains_key(name)
            || self.witnesses.contains_key(name)
            || self.edges.contains_key(name)
            || self.lattices.contains_key(name)
    }
    fn define(&mut self, name: &str, body: &str) -> Result<(), String> {
        if self.is_bound(name) {
            return Err(format!("duplicate definition {name}"));
        }
        if let Some((which, spec)) = body.split_once("ofH") {
            let (degree, args) = if let Some(x) = spec.strip_prefix("³(") {
                (3, x)
            } else if let Some(x) = spec.strip_prefix("⁴(") {
                (4, x)
            } else {
                return Err("expected H³(G,U(1)) or H⁴(G,U(1))".into());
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
            self.doubles.insert(name.into(), d);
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
                let lattice = boundary.strip_prefix('∂').ok_or("expected ∂Λ")?;
                if !self.lattices.contains_key(lattice) {
                    return Err("unknown boundary lattice".into());
                }
                let (k, psi) = pair
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .and_then(|s| s.split_once(','))
                    .ok_or("expected (K,ψ)")?;
                if self.doubles.len() != 1 {
                    return Err("condensation requires one declared D^ω(G)".into());
                }
                let d = self.doubles.values().next().unwrap();
                let k = self.subgroup(k, &d.group)?;
                let zero = NCocycle::trivial(k.len() as u32, 2);
                let psi = if psi == "0" {
                    &zero
                } else {
                    self.witnesses.get(psi).ok_or("unknown boundary witness")?
                };
                return d.check_boundary(&k, Some(psi));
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
    let active = statements.iter().any(|s| {
        let t = compact(&s.trimmed_text());
        t.contains("ofH³(") || t.contains("ofH⁴(") || t.contains("≔D^") || t.contains("≔SPT(")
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
                    .and_then(|(name, body)| ctx.define(name, body))
            }
            SyntaxKind::GivenStmt => {
                if let Some((name, body)) =
                    text.strip_prefix("given").and_then(|s| s.split_once(':'))
                {
                    if let Some(sizes) = body
                        .strip_prefix("honeycomblatticeonatorus(circumference")
                        .and_then(|s| s.strip_suffix(')'))
                    {
                        match sizes
                            .split_once(",height")
                            .and_then(|(x, y)| Some((x.parse().ok()?, y.parse().ok()?)))
                        {
                            Some(sizes) => {
                                if ctx.is_bound(name) {
                                    Err(format!("duplicate declaration {name}"))
                                } else {
                                    ctx.lattices.insert(name.into(), sizes);
                                    Ok(())
                                }
                            }
                            None => Err("invalid torus extents".into()),
                        }
                    } else if let Some(g) = body.strip_prefix("finitegroup=") {
                        if ctx.is_bound(name) {
                            Err(format!("duplicate declaration {name}"))
                        } else {
                            ctx.group(g).map(|g| {
                                ctx.groups.insert(name.into(), g);
                            })
                        }
                    } else {
                        Err(format!("unsupported declaration: {body}"))
                    }
                } else {
                    Err("expected given name : declaration".into())
                }
            }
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
            out.diagnostics.push(error(DiagCode::E0350, span, e));
        }
    }
    if out.diagnostics.is_empty() {
        for (claim, span) in claims {
            if let Err((code, e)) = ctx.claim(&claim) {
                out.diagnostics.push(error(code, span, e));
            }
        }
    }
    out.output = ctx.output;
    out
}
fn error(code: DiagCode, span: Span, text: String) -> Diagnostic {
    Diagnostic::error(code, text).with_primary_label(span, "cohomology model")
}
pub fn render(program: &CohomologyProgram) -> String {
    program.output.clone()
}
