//! Exact tensor-network contractions and finite-depth LU witnesses for the statements
//! [`weyl_models::tensor_model`] reads.
use std::{
    cell::OnceCell,
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    sync::Arc,
};
use weyl_canonical::OperatorAlgebra;
use weyl_group::FinGroup;
use weyl_hir::hir::HirModule;
use weyl_models::tensor_model::{LocalOperator, Mpo, Phase, Pulled, TensorClaim, TensorStatement};
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_topo::lu::CheckedLuCircuit;
use weyl_topo::{
    ExactTensor, FusionData, GInjectivePeps, GaugeLattice, GroupCohomology, LuCircuit, LuGate,
    LuLayer, MatrixUnitOp, PhaseInvariant, StringNetPeps, check_lu_inequivalent,
    condensation::ModularCategory, string_net::StringNet,
};
use weyl_types::{FusionCat, FusionCatRef};

#[derive(Debug, Clone, Default)]
pub struct TensorProgram {
    pub contractions: weyl_lean::fusion::Contractions,
    pub(crate) obligations: weyl_lean::tensor::Obligations,
    pub categories: Vec<FusionData>,
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub output: String,
}
struct CircuitDeclaration {
    raw: Arc<LuCircuit>,
    checked: OnceCell<Result<CheckedLuCircuit, String>>,
}

#[derive(Default)]
struct Context {
    /// FusionCatRef aliases, each bound to its defining category.
    categories: BTreeMap<String, FusionCatRef>,
    /// Each PEPS names the family generated with it.
    peps: BTreeMap<String, String>,
    families: BTreeMap<String, StringNetPeps>,
    mpos: BTreeMap<String, ExactTensor>,
    groups: BTreeMap<String, GInjectivePeps>,
    injectivity_recorded: BTreeSet<String>,
    subgroups: BTreeMap<String, Vec<u32>>,
    circuits: BTreeMap<String, CircuitDeclaration>,
    operators: BTreeMap<String, MatrixUnitOp>,
    lattices: BTreeMap<String, (u32, u32)>,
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
    /// The defining category of an alias.
    fn resolve<'a>(&'a self, mut category: &'a FusionCatRef) -> &'a FusionCatRef {
        for _ in 0..=self.categories.len() {
            match category {
                FusionCatRef::Named(name) => match self.categories.get(name.as_str()) {
                    Some(defined) => category = defined,
                    None => break,
                },
                _ => break,
            }
        }
        category
    }
    fn known<'a>(&'a self, category: &'a FusionCatRef) -> Result<&'a FusionCat, String> {
        match self.resolve(category) {
            FusionCatRef::Known(category) => Ok(category),
            FusionCatRef::Named(name) => Err(format!("unknown fusion category {name}")),
        }
    }
    fn category(&self, category: &FusionCatRef) -> Result<FusionData, String> {
        weyl_symtft::fusion_data(self.known(category)?)
    }
    /// The Levin–Wen Hamiltonian of a category.
    fn levin_wen(&self, category: &FusionCatRef) -> Result<StringNet, String> {
        weyl_symtft::string_net(self.known(category)?)
    }
    fn mpo(&self, mpo: &Mpo) -> Result<ExactTensor, String> {
        let (family, label) = match mpo {
            Mpo::Named(name) => {
                return self
                    .mpos
                    .get(name.as_str())
                    .cloned()
                    .ok_or_else(|| format!("unknown MPO {name}"));
            }
            Mpo::Member { family, label } => (family, label),
        };
        if let Some(t) = self.mpos.get(&mpo.to_string()) {
            return Ok(t.clone());
        }
        let p = self
            .families
            .get(family.as_str())
            .ok_or_else(|| format!("unknown MPO family {family}"))?;
        let a = p
            .data
            .resolve_simple(label.as_str())
            .or_else(|| label.parse().ok())
            .ok_or_else(|| format!("unknown simple {label}"))?;
        p.mpos
            .get(a)
            .cloned()
            .ok_or_else(|| format!("unknown MPO index {a}"))
    }
    fn op(&self, operator: &LocalOperator) -> Result<MatrixUnitOp, String> {
        match operator {
            LocalOperator::Named(name) => self
                .operators
                .get(name.as_str())
                .cloned()
                .ok_or_else(|| format!("unknown local operator {name}")),
            LocalOperator::Sum(terms) => terms
                .iter()
                .try_fold(MatrixUnitOp::zero(8, 2), |sum, t| Ok(sum.add(&self.op(t)?))),
            LocalOperator::Product(factors) => factors
                .iter()
                .try_fold(MatrixUnitOp::identity(8, 2), |product, factor| {
                    Ok(product.mul(&self.op(factor)?))
                }),
            LocalOperator::Scale(by, operator) => {
                Ok(self.op(operator)?.scale(&Cyclotomic::from_i64(8, *by)))
            }
            LocalOperator::Gate { name, sites } => {
                if name == "CNOT" && sites.len() == 2 && sites[0] != sites[1] {
                    return Ok(MatrixUnitOp::from_terms(
                        8,
                        2,
                        sites.clone(),
                        (0..2).flat_map(|a| {
                            (0..2).map(move |b| (vec![(a, a), (b ^ a, b)], Cyclotomic::one(8)))
                        }),
                    ));
                }
                let [s] = sites.as_slice() else {
                    return Err(
                        "one-site gate requires one site; CNOT requires two distinct sites".into(),
                    );
                };
                let s = *s;
                let x =
                    MatrixUnitOp::ket_bra(8, 2, s, 0, 1).add(&MatrixUnitOp::ket_bra(8, 2, s, 1, 0));
                let z =
                    MatrixUnitOp::diag(8, 2, s, &[Cyclotomic::one(8), Cyclotomic::from_i64(8, -1)]);
                match name.as_str() {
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
        }
    }
    fn statement(&mut self, statement: &TensorStatement) -> Result<String, String> {
        match statement {
            TensorStatement::Category { name, category } => {
                self.bind(name)?;
                if matches!(self.resolve(category), FusionCatRef::Named(other) if other == name) {
                    return Err(format!("cyclic fusion category alias `{name}`"));
                }
                self.category(category)?;
                self.categories.insert(name.to_string(), category.clone());
                Ok(format!("{name}: fusion category"))
            }
            TensorStatement::Torus {
                name,
                circumference,
                height,
            } => {
                self.bind(name)?;
                self.lattices
                    .insert(name.to_string(), (*circumference, *height));
                Ok(format!("{name}: honeycomb torus"))
            }
            TensorStatement::Peps {
                tensor,
                mpos,
                category,
            } => {
                self.bind(tensor)?;
                self.bind(mpos)?;
                let p = StringNetPeps::from_fusion(self.category(category)?)?;
                self.peps.insert(tensor.to_string(), mpos.to_string());
                self.families.insert(mpos.to_string(), p);
                Ok(format!("{tensor},{mpos}: exact F-symbol PEPS/MPO cells"))
            }
            TensorStatement::GInjective { name, group } => {
                self.bind(name)?;
                let g = FinGroup::named(group).ok_or_else(|| format!("unknown group {group}"))?;
                if u64::from(g.order).saturating_pow(4) > 4_000_000 {
                    return Err(format!(
                        "G-injective PEPS for `{group}` (order {}) exceeds the projector entry budget",
                        g.order
                    ));
                }
                self.groups.insert(name.to_string(), GInjectivePeps::new(g));
                Ok(format!("{name}: G-injective tensor"))
            }
            TensorStatement::Perturbed { name, mpo, scale } => {
                self.bind(name)?;
                let tensor = self.mpo(mpo)?;
                self.mpos.insert(
                    name.to_string(),
                    tensor.scale(&Cyclotomic::from_i64(tensor.n, *scale)),
                );
                Ok(format!("{name}: perturbed MPO"))
            }
            TensorStatement::Circuit { name, layers } => {
                self.bind(name)?;
                let mut built = vec![];
                for layer in layers {
                    let mut gates = vec![];
                    for gate in layer {
                        let op = self.op(gate)?;
                        let mut sites = op.sites().to_vec();
                        if let LocalOperator::Gate { name, sites: on } = gate
                            && name == "I"
                        {
                            sites.extend(on);
                        }
                        gates.push(LuGate { sites, op });
                    }
                    built.push(LuLayer { gates });
                }
                self.circuits.insert(
                    name.to_string(),
                    CircuitDeclaration {
                        raw: Arc::new(LuCircuit { layers: built }),
                        checked: OnceCell::new(),
                    },
                );
                Ok(format!("{name}: LU circuit declared"))
            }
            TensorStatement::Subgroup { name, elements } => {
                self.bind(name)?;
                self.subgroups.insert(name.to_string(), elements.clone());
                Ok(format!("{name}: boundary subgroup"))
            }
            TensorStatement::Operator { name, operator } => {
                self.bind(name)?;
                let op = self.op(operator)?;
                self.operators.insert(name.to_string(), op);
                Ok(format!("{name}: exact local operator"))
            }
            TensorStatement::Claim(_) => unreachable!(),
        }
    }
    fn phase(&self, phase: &Phase) -> Result<ModularCategory, String> {
        match phase {
            Phase::Double(g) => ModularCategory::from_quantum_double(
                FinGroup::named(g).ok_or("unknown double group")?,
            ),
            Phase::TwistedDouble(g) => {
                let g = FinGroup::named(g).ok_or("unknown twisted-double group")?;
                let mut coords = vec![0; GroupCohomology::compute(&g, 3)?.invariants().len()];
                *coords.first_mut().ok_or("group has no nontrivial twist")? = 1;
                ModularCategory::from_twisted_double(g, &coords)
            }
        }
    }
    /// A context emits to one certificate batch. Record unitarity at
    /// the first claim and reuse that circuit for every conjugation.
    fn circuit(
        &self,
        name: &str,
        obligations: &mut weyl_lean::tensor::Obligations,
        cert: &mut weyl_lean::fusion::Contractions,
    ) -> Result<&CheckedLuCircuit, String> {
        let declaration = self.circuits.get(name).ok_or("unknown LU circuit")?;
        declaration
            .checked
            .get_or_init(|| {
                let checked = CheckedLuCircuit::new(&declaration.raw)?;
                obligations.circuit(&declaration.raw, checked.summary());
                cert.unitaries(&declaration.raw);
                Ok(checked)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn injective(
        &mut self,
        name: &str,
        cert: &mut weyl_lean::fusion::Contractions,
    ) -> Result<(), String> {
        let p = self.groups.get(name).ok_or("unknown G-injective PEPS")?;
        // Lean checks AP = A and AᵀA = |G|P, which give both rank inequalities.
        if self.injectivity_recorded.insert(name.to_string()) {
            cert.injective(p);
        }
        Ok(())
    }

    fn claim(
        &mut self,
        claim: &TensorClaim,
        obligations: &mut weyl_lean::tensor::Obligations,
        cert: &mut weyl_lean::fusion::Contractions,
    ) -> Result<String, String> {
        match claim {
            TensorClaim::PullsThrough { operator, tensor } => {
                let p = self
                    .peps
                    .get(tensor.as_str())
                    .and_then(|family| self.families.get(family))
                    .ok_or_else(|| format!("unknown PEPS {tensor}"))?;
                match operator {
                    Pulled::Family(family) => {
                        let family = self
                            .families
                            .get(family.as_str())
                            .ok_or_else(|| format!("unknown MPO family {family}"))?;
                        for mpo in &family.mpos {
                            cert.pulling(p, mpo)?;
                        }
                    }
                    Pulled::One(mpo) => {
                        let m = self.mpo(mpo)?;
                        cert.pulling(p, &m)?;
                    }
                }
                Ok(format!(
                    "{operator} pulls through {tensor}: exact tensor identity"
                ))
            }
            TensorClaim::GInjective(a) => {
                self.injective(a, cert)?;
                Ok(format!("{a}: G-invariant; rank(A) = rank(P_G)"))
            }
            TensorClaim::MpoFusion(o) => {
                let p = self
                    .families
                    .get(o.as_str())
                    .ok_or_else(|| format!("unknown MPO family {o}"))?;
                p.mpo_products(|a, b, rhs| {
                    cert.multiplication(a, b, rhs);
                    Ok(())
                })?;
                for m in &p.mpos {
                    cert.pulling(p, m)?;
                }
                Ok(format!(
                    "{o}: MPO fusion algebra verified by exact contractions"
                ))
            }
            TensorClaim::GroundState {
                state,
                hamiltonian,
                lattice,
            } => {
                let &(lx, ly) = self
                    .lattices
                    .get(lattice.as_str())
                    .ok_or_else(|| format!("unknown honeycomb torus {lattice}"))?;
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
                let peps = StringNetPeps::from_fusion(self.category(state)?)?;
                let net = self.levin_wen(hamiltonian)?;
                let configurations = 3u32
                    .checked_mul(lx)
                    .and_then(|n| n.checked_mul(ly))
                    .and_then(|exp| (net.category.simples() as u128).checked_pow(exp));
                if configurations.is_none_or(|n| n > CONFIGURATION_BUDGET) {
                    return Err(format!(
                        "closed PEPS contraction on a {lx}×{ly} torus exceeds the budget of {CONFIGURATION_BUDGET} edge configurations"
                    ));
                }
                let torus = GaugeLattice::honeycomb_torus(lx, ly);
                let ground = peps.ground_state_equations(
                    &net,
                    &torus,
                    self.known(state)? != self.known(hamiltonian)?,
                    cert.record_steps(net.category.n),
                )?;
                Ok(format!(
                    "PEPS({state}): Q_v Ψ = Ψ and B_p Ψ = Ψ of LevinWen({hamiltonian}) on {lx}×{ly} torus ({} nonzero amplitudes)",
                    ground.entries.len()
                ))
            }
            TensorClaim::Class {
                category,
                group,
                class,
            } => {
                let p = StringNetPeps::from_fusion(self.category(category)?)?;
                let g = FinGroup::named(group).ok_or("unknown cohomology group")?;
                if p.pointed_group()?.mul != g.mul {
                    return Err("MPO fusion group differs from claimed cohomology group".into());
                }
                let h3 = GroupCohomology::compute(&g, 3)?;
                let omega = p.extract_three_cocycle()?;
                let actual = h3.class_of(&omega)?;
                if actual != *class {
                    return Err(format!(
                        "extracted MPO class is {actual:?}, expected {class:?}"
                    ));
                }
                obligations.associator(&p, &h3, &omega, class)?;
                Ok(format!(
                    "MPO({category}): extracted associator class {actual:?} in H³({group}, U(1))"
                ))
            }
            TensorClaim::BoundaryRank {
                degeneracy,
                tensor,
                boundaries: [left, right],
                expected,
            } => {
                let left = self
                    .subgroups
                    .get(left.as_str())
                    .ok_or("unknown left boundary subgroup")?;
                let right = self
                    .subgroups
                    .get(right.as_str())
                    .ok_or("unknown right boundary subgroup")?;
                let p = self
                    .groups
                    .get(tensor.as_str())
                    .ok_or("unknown G-injective PEPS")?;
                // Lean checks the projector columns and the independent D(G) count.
                let actual = p.boundary_rank(left, right, *degeneracy)?;
                if actual != *expected {
                    return Err(format!(
                        "contracted boundary-space rank is {actual}, expected {expected}"
                    ));
                }
                obligations.boundary(&p.group, left, right, *degeneracy, *expected);
                self.injective(tensor, cert)?;
                Ok(if *degeneracy {
                    format!("{tensor}: cylinder contraction rank = {actual}, matches D(G)")
                } else {
                    format!("{tensor}: double-coset boundary rank = {actual}, matches |K\\G/K′|")
                })
            }
            TensorClaim::Inequivalent(left, right) => {
                let (left, right) = (self.phase(left)?, self.phase(right)?);
                let invariants = |c: &ModularCategory| {
                    [
                        PhaseInvariant::TorusGsd(c.t.len()),
                        PhaseInvariant::TSpectrum(c.t.clone()),
                    ]
                };
                let message = check_lu_inequivalent(&invariants(&left), &invariants(&right))?;
                obligations.separate(&left, &right)?;
                Ok(message)
            }
            TensorClaim::Depth { circuit: u, depth } => {
                let circuit = self.circuit(u, obligations, cert)?;
                let summary = circuit.summary();
                if *depth as usize != summary.depth {
                    return Err(format!(
                        "circuit depth is {}, expected {depth}",
                        summary.depth
                    ));
                }
                Ok(format!(
                    "{u}: unitary, depth {depth}, max support {}",
                    summary.max_support
                ))
            }
            TensorClaim::Conjugation {
                circuit: u,
                operator,
                image,
            } => {
                let circuit = self.circuit(u, obligations, cert)?;
                let h = self.op(operator)?;
                let target = self.op(image)?;
                circuit.verify_hamiltonian_equivalence(
                    std::slice::from_ref(&h),
                    std::slice::from_ref(&target),
                    |a, b, product| cert.multiplication(a, b, &[product]),
                )?;
                Ok(format!(
                    "{u} {operator} {u}† = {image}: exact LU equivalence"
                ))
            }
        }
    }
}
/// Run the exact contractions of the tensor-network statements of a module.
pub fn analyze(declared: &HirModule) -> TensorProgram {
    let weyl_hir::ModelFamily::Tensor(model) = &declared.family else {
        return TensorProgram::default();
    };
    if !model.active {
        return TensorProgram::default();
    };
    let mut out = TensorProgram {
        active: true,
        ..Default::default()
    };
    let mut context = Context::default();
    for (statement, span) in &model.statements {
        let result = match statement {
            TensorStatement::Claim(claim) => {
                context.claim(claim, &mut out.obligations, &mut out.contractions)
            }
            _ => context.statement(statement),
        };
        match result {
            Ok(line) => {
                let _ = writeln!(out.output, "{line}");
            }
            Err(reason) => out.diagnostics.push(
                Diagnostic::error(DiagCode::E0373, reason)
                    .with_primary_label(*span, "exact tensor/LU check"),
            ),
        }
    }
    out.categories = context.families.into_values().map(|p| p.data).collect();
    out
}
pub fn render(program: &TensorProgram) -> String {
    program.output.clone()
}

pub(crate) fn export(
    model: &weyl_models::tensor_model::TensorModel,
    data: &mut crate::model_data::Data,
) -> Result<(), String> {
    let mut ctx = Context::default();
    for (statement, _) in &model.statements {
        if !matches!(statement, TensorStatement::Claim(_)) {
            ctx.statement(statement)?;
        }
    }
    for (name, category) in &ctx.categories {
        data.fusion(name, &ctx.category(category)?);
    }
    for (name, family) in ctx.peps {
        data.tensor(&name, &ctx.families[&family].a);
    }
    for (name, p) in ctx.families {
        for (label, m) in p.data.names.iter().zip(&p.mpos) {
            data.tensor(&format!("{name}[{label}]"), m);
        }
    }
    for (name, p) in ctx.groups {
        data.group(&name, &p.group);
        data.tensor(&name, &p.a);
    }
    for (name, m) in ctx.mpos {
        data.tensor(&name, &m);
    }
    for (name, op) in ctx.operators {
        data.operator(&name, &op);
    }
    for (name, circuit) in ctx.circuits {
        for (i, layer) in circuit.raw.layers.iter().enumerate() {
            for (j, g) in layer.gates.iter().enumerate() {
                data.operator(&format!("{name}[{i},{j}]"), &g.op);
            }
        }
    }
    for (name, elements) in ctx.subgroups {
        data.emit(&name, &format!("def elements : List Nat := {elements:?}"));
    }
    for (name, size) in ctx.lattices {
        data.emit(&name, &format!("def torus : Nat × Nat := {size:?}"));
    }
    Ok(())
}
