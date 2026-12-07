//! Exact tensor-network declarations and finite-depth LU witnesses.
use std::{collections::BTreeMap, fmt::Write};
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, FileId, SyntaxKind, SyntaxNode};
use weyl_topo::{
    ExactTensor, FinGroup, FusionData, GInjectivePeps, GaugeLattice, GroupCohomology, LuCircuit,
    LuGate, LuLayer, MatrixUnitOp, NCocycle, PhaseInvariant, QuantumDouble, StringNetPeps,
    TwistedQuantumDouble, check_lu_inequivalent, check_mpo_pulls_through, string_net::StringNet,
};

#[derive(Debug, Clone, Default)]
pub struct TensorProgram {
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub output: String,
}
#[derive(Default)]
struct Context {
    /// Category aliases, each bound to its defining expression.
    categories: BTreeMap<String, String>,
    peps: BTreeMap<String, StringNetPeps>,
    families: BTreeMap<String, StringNetPeps>,
    mpos: BTreeMap<String, ExactTensor>,
    groups: BTreeMap<String, GInjectivePeps>,
    subgroups: BTreeMap<String, Vec<u32>>,
    circuits: BTreeMap<String, LuCircuit>,
    operators: BTreeMap<String, MatrixUnitOp>,
    lattices: BTreeMap<String, (u32, u32)>,
}
fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}
fn call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    s.strip_prefix(name)?.strip_prefix('(')?.strip_suffix(')')
}
fn split(s: &str, separator: char) -> Vec<&str> {
    let mut depth = 0;
    let mut start = 0;
    let mut out = vec![];
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if c == separator && depth == 0 {
            out.push(&s[start..i]);
            start = i + c.len_utf8();
        }
    }
    out.push(&s[start..]);
    out
}
fn integer(s: &str) -> Result<usize, String> {
    s.parse()
        .map_err(|_| format!("expected nonnegative integer, got {s}"))
}
/// Closed-lattice contractions enumerate at most this many edge configurations.
const CONFIGURATION_BUDGET: u128 = 1 << 24;
impl Context {
    fn bound(&self, name: &str) -> bool {
        self.categories.contains_key(name)
            || self.peps.contains_key(name)
            || self.families.contains_key(name)
            || self.mpos.contains_key(name)
            || self.groups.contains_key(name)
            || self.subgroups.contains_key(name)
            || self.circuits.contains_key(name)
            || self.operators.contains_key(name)
            || self.lattices.contains_key(name)
    }
    fn bind(&self, name: &str) -> Result<(), String> {
        if name.is_empty() || self.bound(name) {
            Err(format!("duplicate or empty definition {name:?}"))
        } else {
            Ok(())
        }
    }
    /// The defining expression of a category, through aliases.
    fn resolve<'a>(&'a self, mut text: &'a str) -> &'a str {
        for _ in 0..=self.categories.len() {
            match self.categories.get(text) {
                Some(defined) => text = defined,
                None => break,
            }
        }
        text
    }
    fn is_category(&self, text: &str) -> bool {
        let text = self.resolve(text);
        text == "Fibonacci"
            || call(text, "Vec").is_some()
            || (text.starts_with("Vec_") && text.ends_with("^ω"))
    }
    fn category(&self, text: &str) -> Result<FusionData, String> {
        let text = self.resolve(text);
        if text == "Fibonacci" {
            return Ok(FusionData::fibonacci());
        }
        let (name, twisted) = if let Some(g) = call(text, "Vec") {
            (g, false)
        } else if let Some(g) = text.strip_prefix("Vec_").and_then(|s| s.strip_suffix("^ω")) {
            (g.trim_matches(['{', '}']), true)
        } else {
            return Err(format!("unknown fusion category {text}"));
        };
        let g = FinGroup::named(name).ok_or_else(|| format!("unknown group {name}"))?;
        let omega = if twisted {
            GroupCohomology::compute(&g, 3)?.generator(0)?
        } else {
            NCocycle::trivial(g.order, 3)
        };
        FusionData::vec_group_twisted(&g, &omega).map_err(|e| e.to_string())
    }
    /// The Levin–Wen Hamiltonian of a category. Fibonacci, in the gauge of
    /// [`FusionData::fibonacci`], needs its √φ vertex metric to be Hermitian.
    fn levin_wen(&self, text: &str) -> Result<StringNet, String> {
        if self.resolve(text) == "Fibonacci" {
            Ok(StringNet::fibonacci())
        } else {
            StringNet::new(self.category(text)?)
        }
    }
    fn mpo(&self, text: &str) -> Result<ExactTensor, String> {
        if let Some(t) = self.mpos.get(text) {
            return Ok(t.clone());
        }
        let (family, label) = text
            .strip_suffix(']')
            .and_then(|s| s.split_once('['))
            .or_else(|| text.rsplit_once('_'))
            .ok_or("write an MPO as O[label]")?;
        let p = self
            .families
            .get(family)
            .ok_or_else(|| format!("unknown MPO family {family}"))?;
        let a = p
            .data
            .names
            .iter()
            .position(|s| s == label)
            .or_else(|| label.parse().ok())
            .ok_or_else(|| format!("unknown simple {label}"))?;
        p.mpos
            .get(a)
            .cloned()
            .ok_or_else(|| format!("unknown MPO index {a}"))
    }
    fn op(&self, text: &str) -> Result<MatrixUnitOp, String> {
        if let Some(op) = self.operators.get(text) {
            return Ok(op.clone());
        }
        let terms = split(text, '+');
        if terms.len() > 1 {
            return terms
                .iter()
                .try_fold(MatrixUnitOp::zero(8, 2), |sum, t| Ok(sum.add(&self.op(t)?)));
        }
        let factors = split(text, '*');
        if factors.len() > 1 {
            return factors
                .iter()
                .try_fold(MatrixUnitOp::identity(8, 2), |product, factor| {
                    Ok(product.mul(&self.op(factor)?))
                });
        }
        if let Some(body) = call(text, "scale") {
            let args = split(body, ',');
            if args.len() != 2 {
                return Err("scale(coefficient, operator) expects two arguments".into());
            }
            let c = args[0]
                .parse::<i64>()
                .map_err(|_| "scale coefficient must be an integer")?;
            return Ok(self.op(args[1])?.scale(&Cyclotomic::from_i64(8, c)));
        }
        let (name, body) = text
            .strip_suffix(')')
            .and_then(|s| s.split_once('('))
            .ok_or_else(|| format!("unknown local operator {text}"))?;
        let sites: Vec<_> = split(body, ',')
            .into_iter()
            .map(|s| s.parse::<u32>().map_err(|_| format!("invalid site {s}")))
            .collect::<Result<_, _>>()?;
        if name == "CNOT" && sites.len() == 2 && sites[0] != sites[1] {
            return Ok(MatrixUnitOp::from_terms(
                8,
                2,
                sites,
                (0..2).flat_map(|a| {
                    (0..2).map(move |b| (vec![(a, a), (b ^ a, b)], Cyclotomic::one(8)))
                }),
            ));
        }
        if sites.len() != 1 {
            return Err("one-site gate requires one site; CNOT requires two distinct sites".into());
        }
        let s = sites[0];
        let x = MatrixUnitOp::ket_bra(8, 2, s, 0, 1).add(&MatrixUnitOp::ket_bra(8, 2, s, 1, 0));
        let z = MatrixUnitOp::diag(8, 2, s, &[Cyclotomic::one(8), Cyclotomic::from_i64(8, -1)]);
        match name {
            "X" => Ok(x),
            "Z" => Ok(z),
            "I" => Ok(MatrixUnitOp::identity(8, 2)),
            "S" => Ok(MatrixUnitOp::diag(
                8,
                2,
                s,
                &[Cyclotomic::one(8), Cyclotomic::root(8, 2)],
            )),
            "H" => Ok(x.add(&z).scale(
                &(&Cyclotomic::root(8, 1) + &Cyclotomic::root(8, -1))
                    .inv()
                    .unwrap(),
            )),
            _ => Err(format!("unknown local gate {name}")),
        }
    }
    fn define(&mut self, name: &str, value: &str) -> Result<String, String> {
        if let Some(c) = call(value, "StringNetPEPS") {
            let names = split(name, ',');
            if names.len() != 2 || names[0] == names[1] {
                return Err("write define A, O ≔ StringNetPEPS(category)".into());
            }
            for name in &names {
                self.bind(name)?;
            }
            let p = StringNetPeps::from_fusion(self.category(c)?)?;
            self.peps.insert(names[0].into(), p.clone());
            self.families.insert(names[1].into(), p);
            return Ok(format!("{name}: exact F-symbol PEPS/MPO cells"));
        }
        if name.contains(',') {
            return Err("only StringNetPEPS binds two names".into());
        }
        self.bind(name)?;
        if let Some(g) = call(value, "GInjectivePEPS") {
            let group = FinGroup::named(g).ok_or_else(|| format!("unknown group {g}"))?;
            if u64::from(group.order).saturating_pow(4) > 4_000_000 {
                return Err(format!(
                    "G-injective PEPS for `{g}` (order {}) exceeds the projector entry budget",
                    group.order
                ));
            }
            self.groups.insert(name.into(), GInjectivePeps::new(group));
            return Ok(format!("{name}: G-injective tensor"));
        }
        if let Some(body) = call(value, "perturb") {
            let args = split(body, ',');
            if args.len() != 2 {
                return Err("write perturb(O[label], integer scale)".into());
            }
            let tensor = self.mpo(args[0])?;
            let scale = args[1]
                .parse::<i64>()
                .map_err(|_| "MPO scale must be an integer")?;
            self.mpos.insert(
                name.into(),
                tensor.scale(&Cyclotomic::from_i64(tensor.n, scale)),
            );
            return Ok(format!("{name}: perturbed MPO"));
        }
        if let Some(body) = call(value, "LUCircuit") {
            let mut layers = vec![];
            if !body.is_empty() {
                for layer in split(body, ';') {
                    let layer = layer
                        .strip_prefix('[')
                        .and_then(|s| s.strip_suffix(']'))
                        .ok_or("write LUCircuit([gates]; [gates])")?;
                    let mut gates = vec![];
                    if !layer.is_empty() {
                        for gate in split(layer, ',') {
                            let op = self.op(gate)?;
                            let mut sites = op.sites().to_vec();
                            if let Some(site) = call(gate, "I") {
                                sites.push(site.parse().map_err(|_| "invalid identity site")?);
                            }
                            gates.push(LuGate { sites, op });
                        }
                    }
                    layers.push(LuLayer { gates });
                }
            }
            self.circuits.insert(name.into(), LuCircuit { layers });
            return Ok(format!("{name}: LU circuit declared"));
        }
        if let Some(body) = value.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let elements = split(body, ',')
                .iter()
                .map(|s| {
                    s.parse::<u32>()
                        .map_err(|_| "subgroup labels must be integers".to_string())
                })
                .collect::<Result<_, _>>()?;
            self.subgroups.insert(name.into(), elements);
            return Ok(format!("{name}: boundary subgroup"));
        }
        if self.is_category(value) {
            self.category(value)?;
            self.categories.insert(name.into(), value.into());
            return Ok(format!("{name}: fusion category"));
        }
        let op = self.op(value)?;
        self.operators.insert(name.into(), op);
        Ok(format!("{name}: exact local operator"))
    }
    fn phase(&self, text: &str) -> Result<Vec<PhaseInvariant>, String> {
        if let Some(g) = call(text, "D") {
            let d = QuantumDouble::new(FinGroup::named(g).ok_or("unknown double group")?)?;
            return Ok(vec![
                PhaseInvariant::TorusGsd(d.t.len()),
                PhaseInvariant::TSpectrum(d.t),
            ]);
        }
        if let Some(g) = call(text, "D^ω") {
            let g = FinGroup::named(g).ok_or("unknown twisted-double group")?;
            let w = GroupCohomology::compute(&g, 3)?.generator(0)?;
            let d = TwistedQuantumDouble::new(g, w)?;
            return Ok(vec![
                PhaseInvariant::TorusGsd(d.t.len()),
                PhaseInvariant::TSpectrum(d.t),
            ]);
        }
        Err(format!("unknown phase {text}"))
    }
    fn claim(&self, text: &str) -> Result<String, String> {
        if let Some((o, a)) = text.split_once("pullsthrough") {
            let p = self
                .peps
                .get(a)
                .ok_or_else(|| format!("unknown PEPS {a}"))?;
            if let Some(family) = o
                .strip_suffix("_a")
                .and_then(|name| self.families.get(name))
            {
                for mpo in &family.mpos {
                    check_mpo_pulls_through(&p.a, mpo).map_err(|e| e.to_string())?;
                }
            } else {
                check_mpo_pulls_through(&p.a, &self.mpo(o)?).map_err(|e| e.to_string())?;
            }
            return Ok(format!("{o} pulls through {a}: exact tensor identity"));
        }
        if let Some(a) = text.strip_suffix(":G-injective") {
            self.groups
                .get(a)
                .ok_or("unknown G-injective PEPS")?
                .check_g_injective()?;
            return Ok(format!("{a}: G-invariant; rank(A) = rank(P_G)"));
        }
        for (o, p) in &self.families {
            if text == format!("{o}_a{o}_b=Σ_cN_ab^c{o}_c") {
                p.check_mpo_fusion()?;
                return Ok(format!(
                    "{o}: MPO fusion algebra verified by exact contractions"
                ));
            }
        }
        if let Some((left, right)) = text.split_once("isgroundstateof") {
            let c = call(left, "PEPS").ok_or("expected PEPS(category)")?;
            let args = split(
                call(right, "LevinWen").ok_or("expected LevinWen(category, lattice)")?,
                ',',
            );
            if args.len() != 2 {
                return Err("expected LevinWen(category, lattice)".into());
            }
            let &(lx, ly) = self
                .lattices
                .get(args[1])
                .ok_or_else(|| format!("unknown honeycomb torus {}", args[1]))?;
            if lx < 2 || ly < 2 {
                return Err(format!(
                    "honeycomb torus requires circumference and height >= 2, got {lx}×{ly}"
                ));
            }
            let cells = u64::from(lx).saturating_mul(u64::from(ly));
            if cells > 1024 {
                return Err(format!(
                    "honeycomb torus {lx}×{ly} ({cells} cells) exceeds the 1024-cell geometric budget"
                ));
            }
            let peps = StringNetPeps::from_fusion(self.category(c)?)?;
            let net = self.levin_wen(args[0])?;
            let configurations = 3u32
                .checked_mul(lx)
                .and_then(|n| n.checked_mul(ly))
                .and_then(|exp| (net.category.simples() as u128).checked_pow(exp));
            if configurations.is_none_or(|n| n > CONFIGURATION_BUDGET) {
                return Err(format!(
                    "closed PEPS contraction on a {lx}×{ly} torus exceeds the budget of {CONFIGURATION_BUDGET} edge configurations"
                ));
            }
            let lattice = GaugeLattice::honeycomb_torus(lx, ly);
            let state = peps.check_ground_state_of_string_net(&net, &lattice)?;
            return Ok(format!(
                "PEPS({c}): Q_v Ψ = Ψ and B_p Ψ = Ψ of LevinWen({}) on {lx}×{ly} torus ({} nonzero amplitudes)",
                args[0],
                state.entries.len()
            ));
        }
        if let Some(body) = text.strip_prefix("classof") {
            let (mpo, body) = body
                .split_once("inH³(")
                .ok_or("expected class of MPO(category) in H³(G, U(1)) = [k]")?;
            let (g, class) = body
                .split_once(",U(1))=")
                .ok_or("expected H³(G, U(1)) = [k]")?;
            let c = call(mpo, "MPO").ok_or("expected MPO(category)")?;
            let class = class
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or("class must be [k]")?;
            let expected = split(class, ',')
                .iter()
                .map(|s| {
                    s.parse::<u32>()
                        .map_err(|_| "invalid class coordinate".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let p = StringNetPeps::from_fusion(self.category(c)?)?;
            let group = FinGroup::named(g).ok_or("unknown cohomology group")?;
            if p.pointed_group()?.mul != group.mul {
                return Err("MPO fusion group differs from claimed cohomology group".into());
            }
            let actual = p.three_cocycle_class()?;
            if actual != expected {
                return Err(format!(
                    "extracted MPO class is {actual:?}, expected {expected:?}"
                ));
            }
            return Ok(format!(
                "MPO({c}): extracted associator class {actual:?} in H³({g}, U(1))"
            ));
        }
        for (prefix, full) in [("cylinderdegeneracyof", true), ("doublecosetrankof", false)] {
            if let Some(body) = text.strip_prefix(prefix) {
                let (a, body) = body
                    .split_once("withboundaries")
                    .ok_or("expected with boundaries K, K′ = n")?;
                let (boundaries, expected) = body
                    .split_once('=')
                    .ok_or("expected cylinder dimension = n")?;
                let names = split(boundaries, ',');
                if names.len() != 2 {
                    return Err("expected two boundary subgroup names".into());
                }
                let p = self.groups.get(a).ok_or("unknown G-injective PEPS")?;
                let left = self
                    .subgroups
                    .get(names[0])
                    .ok_or("unknown left boundary subgroup")?;
                let right = self
                    .subgroups
                    .get(names[1])
                    .ok_or("unknown right boundary subgroup")?;
                let actual = if full {
                    p.cylinder_degeneracy(left, right)?
                } else {
                    p.double_coset_boundary_rank(left, right)?
                };
                if actual != integer(expected)? {
                    return Err(format!(
                        "contracted boundary-space rank is {actual}, expected {expected}"
                    ));
                }
                return Ok(if full {
                    format!("{a}: cylinder contraction rank = {actual}, matches D(G)")
                } else {
                    format!("{a}: double-coset boundary rank = {actual}, matches |K\\G/K′|")
                });
            }
        }
        if let Some((left, right)) = text.split_once("≁_LU") {
            return check_lu_inequivalent(&self.phase(left)?, &self.phase(right)?);
        }
        if let Some((u, depth)) = text.split_once(":depth") {
            let d = integer(
                depth
                    .strip_suffix("unitary")
                    .ok_or("expected depth d unitary")?,
            )?;
            let circuit = self.circuits.get(u).ok_or("unknown LU circuit")?;
            let summary = circuit.verify(None)?;
            if d != summary.depth {
                return Err(format!("circuit depth is {}, expected {d}", summary.depth));
            }
            return Ok(format!(
                "{u}: unitary, depth {d}, max support {}",
                summary.max_support
            ));
        }
        if let Some((lhs, rhs)) = text.split_once('=') {
            for (u, circuit) in &self.circuits {
                if let Some(h) = lhs
                    .strip_prefix(u)
                    .and_then(|s| s.strip_suffix(&format!("{u}†")))
                {
                    circuit.verify_hamiltonian_equivalence(
                        &[self.op(h)?],
                        &[self.op(rhs)?],
                        None,
                    )?;
                    return Ok(format!("{u} {h} {u}† = {rhs}: exact LU equivalence"));
                }
            }
        }
        Err(format!("unsupported tensor-network claim: {text}"))
    }
}
pub fn analyze(root: &SyntaxNode, file: FileId) -> TensorProgram {
    let mut out = TensorProgram::default();
    let statements = root.children();
    out.active = statements.iter().any(|s| {
        let t = compact(&s.trimmed_text());
        t.contains("StringNetPEPS(")
            || t.contains("GInjectivePEPS(")
            || t.contains("LUCircuit(")
            || t.contains("≁_LU")
    });
    if !out.active {
        return out;
    }
    let mut context = Context::default();
    for stmt in statements {
        let text = compact(&stmt.trimmed_text());
        let result = match stmt.kind() {
            SyntaxKind::ModelStmt => continue,
            SyntaxKind::GivenStmt => {
                if let Some((name, body)) =
                    text.strip_prefix("given").and_then(|s| s.split_once(':'))
                {
                    if let Err(e) = context.bind(name) {
                        Err(e)
                    } else if let Some(c) = body.strip_prefix("fusioncategory") {
                        let canonical = context.resolve(c).to_string();
                        if name == canonical {
                            Err(format!("cyclic fusion category alias `{name}`"))
                        } else {
                            context.category(&canonical).map(|_| {
                                context.categories.insert(name.into(), canonical);
                                format!("{name}: fusion category")
                            })
                        }
                    } else if let Some(body) = body
                        .strip_prefix("honeycomblatticeonatorus(circumference")
                        .and_then(|s| s.strip_suffix(')'))
                    {
                        body.split_once(",height")
                            .ok_or("expected torus circumference and height".into())
                            .and_then(|(x, y)| {
                                let lx = u32::try_from(integer(x)?)
                                    .map_err(|_| format!("torus circumference {x} exceeds u32"))?;
                                let ly = u32::try_from(integer(y)?)
                                    .map_err(|_| format!("torus height {y} exceeds u32"))?;
                                Ok((lx, ly))
                            })
                            .and_then(|(x, y)| {
                                if x == 0 || y == 0 {
                                    Err("torus circumference and height must be positive".into())
                                } else {
                                    Ok((x, y))
                                }
                            })
                            .map(|size| {
                                context.lattices.insert(name.into(), size);
                                format!("{name}: honeycomb torus")
                            })
                    } else {
                        Err(format!("unsupported tensor declaration {body}"))
                    }
                } else {
                    Err("malformed tensor declaration".into())
                }
            }
            SyntaxKind::DefineStmt => {
                let body = text.strip_prefix("define").unwrap_or(&text);
                match body.split_once('≔').or_else(|| body.split_once(":=")) {
                    Some((name, value)) => context.define(name, value),
                    None => Err("expected a tensor definition using ≔ or :=".into()),
                }
            }
            SyntaxKind::ClaimStmt => context.claim(text.strip_prefix("claim").unwrap_or(&text)),
            _ => Err(format!("unsupported tensor-network statement {text}")),
        };
        match result {
            Ok(line) => {
                let _ = writeln!(out.output, "{line}");
            }
            Err(reason) => out.diagnostics.push(
                Diagnostic::error(DiagCode::E0373, reason)
                    .with_primary_label(stmt.span(file), "exact tensor/LU check"),
            ),
        }
    }
    out
}
pub fn render(program: &TensorProgram) -> String {
    program.output.clone()
}
