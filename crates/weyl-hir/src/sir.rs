//! Symbolic Intermediate Representation (SIR): translation-invariant operator templates
//! (`SirModel`) and derivation dataflow DAG (`DeriveGraph`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{
    BoseFactor, BoseWord, CRational, FermiPoly, FermiWord, OperatorAlgebra, PauliAxis, Poly, Tensor,
};
use weyl_num::Rational;
use weyl_types::{CellOffset, Err, Herm, OpTy, RegionClassId};

use crate::arena::{Arena, Idx};

pub type NodeId = Idx<PassNode>;

/// Lattice geometry metadata carried in [`SirModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Geometry {
    pub lattice_name: SmolStr,
    pub description: String,
    pub boundaries: Vec<BoundarySpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundarySpec {
    pub name: SmolStr,
    pub kind: SmolStr,
    pub description: String,
}

/// Rational polynomial in symbolic parameters (e.g., `J`, `x`, `κ₁`, `κ₂`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamPoly {
    /// Monomials: sorted map from `param_name -> exponent`, paired with exact rational coefficient.
    pub terms: Vec<(BTreeMap<SmolStr, u32>, Rational)>,
}

impl ParamPoly {
    pub fn constant(c: Rational) -> Self {
        Self {
            terms: vec![(BTreeMap::new(), c)],
        }
    }

    pub fn linear(var: impl Into<SmolStr>, coeff: Rational) -> Self {
        let mut mono = BTreeMap::new();
        mono.insert(var.into(), 1);
        Self {
            terms: vec![(mono, coeff)],
        }
    }

    pub fn format_human(&self) -> String {
        if self.terms.is_empty() {
            return "0".to_string();
        }
        let parts: Vec<String> = self
            .terms
            .iter()
            .map(|(mono, coeff)| {
                if mono.is_empty() {
                    coeff.to_string()
                } else {
                    let vars: Vec<String> = mono
                        .iter()
                        .map(|(v, &e)| {
                            if e == 1 {
                                v.to_string()
                            } else {
                                format!("{v}^{e}")
                            }
                        })
                        .collect();
                    let vstr = vars.join("·");
                    if *coeff == Rational::one() {
                        vstr
                    } else if *coeff == Rational::from_i64(-1) {
                        format!("-{vstr}")
                    } else {
                        format!("{coeff}·{vstr}")
                    }
                }
            })
            .collect();
        parts.join(" + ")
    }
}

/// Single Pauli generator factor inside a unit-cell [`LocalOp`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalFactor {
    pub offset: CellOffset,
    pub sublattice: SmolStr,
    pub axis: PauliAxis,
}

/// Unit-cell local operator pattern `(offset, sublattice, generator)` list.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LocalOp {
    pub factors: Vec<LocalFactor>,
}

/// Translation orbit specification restricting a template to bulk/boundary/etc.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrbitSpec {
    pub region_name: SmolStr,
    pub region_class: RegionClassId,
    pub translation_axes: Vec<SmolStr>,
}

/// Type and perturbation tags copied from HIR `OpTy` into SIR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TermTags {
    pub herm: Herm,
    pub is_unperturbed: bool,
    pub op_ty: Option<OpTy>,
    /// Allowed quasiparticle-number changes when every one is a fixed integer.
    pub allowed_delta_q: Vec<i32>,
    /// The same selection rule with costs symbolic in the model parameters (`{−J, J}`).
    #[serde(default)]
    pub allowed_delta_q_sym: Vec<ParamPoly>,
}

/// Translation-invariant Hamiltonian term template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TermTemplate {
    pub name: SmolStr,
    pub coeff: ParamPoly,
    pub local: LocalOp,
    pub orbit: OrbitSpec,
    pub tags: TermTags,
}

/// Topological-order metadata attached to a [`SirModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopoData {
    pub theory_name: SmolStr,
    pub group_name: SmolStr,
    pub lagrangian_subgroups: Vec<Vec<String>>,
    pub excitations: Vec<(SmolStr, String)>,
}

/// One normal-ordered monomial `coeff · c†_{create…} c_{annihilate…} · Π_b a_b†^{n} a_b^{m}`
/// (fermion lists ascending, boson factors by ascending mode) on the numbered fermion and
/// boson modes of a [`FermiSwModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermiTerm {
    pub re: Rational,
    pub im: Rational,
    pub create: Vec<u32>,
    pub annihilate: Vec<u32>,
    /// Boson factors `a_mode†^create a_mode^annihilate`, one per mode, ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose: Vec<BosePower>,
}

/// The normal-ordered boson factor `a_mode†^create a_mode^annihilate` of a [`FermiTerm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BosePower {
    pub mode: u32,
    pub create: u16,
    pub annihilate: u16,
}

/// A monomial of fermion and boson modes: the operator algebra of a mixed cluster.
pub type MixedWord = Tensor<FermiWord, BoseWord>;
/// An operator on a mixed cluster.
pub type MixedPoly = Poly<MixedWord>;

/// A fermion model on a finite cluster prepared for a Schrieffer–Wolff expansion:
/// `H = H₀ + Σ_j x_j V_j` with numeric `H₀`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermiSwModel {
    /// The name the `expand` statement gives the effective Hamiltonian.
    pub name: SmolStr,
    /// Readable name of each mode (`c↑_1`), indexed by mode number.
    pub modes: Vec<SmolStr>,
    pub h0: Vec<FermiTerm>,
    /// The perturbation attached to each small parameter.
    pub perturbations: Vec<(SmolStr, Vec<FermiTerm>)>,
    /// Highest total degree in the small parameters that is kept.
    pub order: u32,
    /// A symmetry group of `H₀` and of every `V_j`, declared with explicit generator
    /// actions: `H_eff` is then reduced onto the invariant operators of the group.
    #[serde(default)]
    pub symmetry: Option<ClusterSymmetry>,
    /// Spin rotations of `H₀` and of every `V_j`, as `(up, down)` mode pairs.
    #[serde(default)]
    pub spin: Option<SpinRotations>,
    /// Readable name of each boson mode (`a_1`), indexed by boson mode number.
    #[serde(default)]
    pub bose_modes: Vec<SmolStr>,
    /// The bonds of the cluster as pairs of 0-based site numbers, and the fermion and
    /// boson modes of each site: the geometry the footprint criterion reads.
    #[serde(default)]
    pub geometry: ClusterGeometry,
}

/// Sites, bonds and the modes on each site of a finite cluster.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterGeometry {
    pub sites: u32,
    pub bonds: Vec<(u32, u32)>,
    /// The site of each fermion mode.
    pub fermion_site: Vec<u32>,
    /// The site of each boson mode.
    pub boson_site: Vec<u32>,
}

/// SU(2) acting on the cluster through spin doublets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpinRotations {
    pub group: SmolStr,
    pub doublets: Vec<(u32, u32)>,
}

/// One generator of a [`ClusterSymmetry`]: the images of the annihilators it moves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryGenerator {
    pub name: SmolStr,
    pub antilinear: bool,
    pub images: Vec<(u32, Vec<FermiTerm>)>,
}

/// A finite symmetry group acting on the modes of a cluster, as plain data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterSymmetry {
    pub group: SmolStr,
    pub generators: Vec<SymmetryGenerator>,
}

impl ClusterSymmetry {
    /// Close the generators into the group they generate.
    pub fn group(&self) -> Result<weyl_rep::SymmetryGroup<FermiWord>, String> {
        let gens = self
            .generators
            .iter()
            .map(|g| {
                let images = g.images.iter().map(|(m, img)| (*m, fermi_poly(img)));
                weyl_rep::Auto::new(images, g.antilinear).map(|a| (g.name.to_string(), a))
            })
            .collect::<Result<Vec<_>, _>>()?;
        weyl_rep::SymmetryGroup::generate(self.group.to_string(), gens)
    }
}

/// One order of `H_eff` in a reduced basis: `(basis index, coefficient)` pairs.
pub type ReducedRow = Vec<(usize, Rational)>;

/// `H_eff` written in a basis of operators of definite symmetry:
/// `terms[e] = Σ_k c_{e,k} · basis[k]`. Each basis element transforms by a one-dimensional
/// representation; when every perturbation is invariant, all of them are invariants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReducedForm {
    pub group: SmolStr,
    pub group_order: usize,
    /// Hermitian operators, each transforming by a one-dimensional representation,
    /// linearly independent over ℚ.
    pub basis: Vec<Vec<FermiTerm>>,
    /// The representation of each basis element, `χ(P)=−1, …`; empty for invariants.
    #[serde(default)]
    pub labels: Vec<String>,
    /// `(exponent vector, [(basis index, coefficient)])`, in the order of `terms`.
    pub coefficients: Vec<(Vec<u8>, ReducedRow)>,
    /// The couplings on the ground space `P₀` of `H₀`, when `H₀` is diagonal in the
    /// occupation basis.
    #[serde(default)]
    pub ground_space: Option<GroundSpaceCouplings>,
    /// When the expansion ran on orbit representatives of the group: the largest number
    /// of terms it stored for one operator.
    #[serde(default)]
    pub seed_peak: Option<usize>,
}

/// Couplings of `H_eff` on the ground space `P₀` of `H₀`. `allowed` comes from the
/// character of the group on `P₀` before any expansion is done; `used ≤ allowed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundSpaceCouplings {
    pub states: usize,
    /// `dim End_G(P₀) = |G|⁻¹ Σ_g |χ_{P₀}(g)|²`.
    pub allowed: u64,
    /// The real rank of the invariants `H_eff` uses, restricted to `P₀`.
    pub used: usize,
    /// With spin rotations: their group and the multiplets of `P₀` (`2·0 ⊕ 2·½ ⊕ 1`);
    /// `allowed` is then `dim End_{SU(2) × H}(P₀)`.
    #[serde(default)]
    pub spin: Option<(SmolStr, String)>,
    /// The non-trivial representations orders of `H_eff` transform by.
    #[serde(default)]
    pub covariant: Vec<CovariantCouplings>,
}

/// The couplings on `P₀` that transform by one non-trivial one-dimensional representation
/// `ψ`: at most `allowed = |G|⁻¹ Σ_g ψ(g)* |χ_{P₀}(g)|²` of them. With `allowed = 0` every
/// order in `orders` vanishes on `P₀` (a selection rule).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CovariantCouplings {
    pub label: String,
    pub allowed: u64,
    pub used: usize,
    /// The orders of `H_eff` that transform by `ψ`.
    pub orders: Vec<Vec<u8>>,
}

/// The operator a list of normal-ordered terms denotes.
pub fn fermi_poly(terms: &[FermiTerm]) -> FermiPoly {
    let mut out = FermiPoly::zero();
    for term in terms {
        let mut op = FermiPoly::scalar(CRational::new(term.re.clone(), term.im.clone()));
        for &m in &term.create {
            op = op.mul(&FermiPoly::create(m));
        }
        for &m in &term.annihilate {
            op = op.mul(&FermiPoly::annihilate(m));
        }
        out = out.add(&op);
    }
    out
}

/// The normal-ordered terms of an operator.
pub fn fermi_terms(poly: &FermiPoly) -> Vec<FermiTerm> {
    poly.terms()
        .map(|(word, c): (&FermiWord, &CRational)| FermiTerm {
            re: c.re.clone(),
            im: c.im.clone(),
            create: word.creators().to_vec(),
            annihilate: word.annihilators().to_vec(),
            bose: Vec::new(),
        })
        .collect()
}

/// The operator a list of normal-ordered fermion and boson terms denotes.
pub fn mixed_poly(terms: &[FermiTerm]) -> MixedPoly {
    let mut out = MixedPoly::zero();
    for term in terms {
        let fermi = fermi_poly(&[FermiTerm {
            bose: Vec::new(),
            ..term.clone()
        }]);
        let bose = BoseWord::from_factors(term.bose.iter().map(|b| BoseFactor {
            mode: b.mode,
            cre: b.create,
            ann: b.annihilate,
        }))
        .expect("boson factors of a term are on distinct modes");
        for (w, c) in fermi.terms() {
            out = out.add(&MixedPoly::monomial(
                Tensor(w.clone(), bose.clone()),
                c.clone(),
            ));
        }
    }
    out
}

/// The normal-ordered terms of an operator on a mixed cluster.
pub fn mixed_terms(poly: &MixedPoly) -> Vec<FermiTerm> {
    poly.terms()
        .map(|(Tensor(fermi, bose), c)| FermiTerm {
            re: c.re.clone(),
            im: c.im.clone(),
            create: fermi.creators().to_vec(),
            annihilate: fermi.annihilators().to_vec(),
            bose: bose
                .factors()
                .iter()
                .map(|f| BosePower {
                    mode: f.mode,
                    create: f.cre,
                    annihilate: f.ann,
                })
                .collect(),
        })
        .collect()
}

/// `t c↑†_1 c↑_2 − g c†_1 c_1 a†_1 …` with the fermion and boson modes named; `0` for no
/// terms.
pub fn format_fermi_terms(
    terms: &[FermiTerm],
    modes: &[SmolStr],
    bose_modes: &[SmolStr],
) -> String {
    if terms.is_empty() {
        return "0".to_string();
    }
    let body: Vec<String> = terms
        .iter()
        .map(|t| {
            let op = t.format_operator(modes, bose_modes);
            match (t.format_coeff().as_str(), op.as_str()) {
                (c, "1") => c.to_string(),
                ("1", _) => op,
                ("-1", _) => format!("−{op}"),
                (c, _) => format!("{c} {op}"),
            }
        })
        .collect();
    let line = body.join(" + ").replace("+ −", "− ").replace("+ -", "− ");
    match line.strip_prefix('-') {
        Some(rest) => format!("−{rest}"),
        None => line,
    }
}

impl FermiTerm {
    /// `c†_a c†_b c_c a†_b²` with the modes named, e.g. `c↑†_1 c↑_2 b†_1`.
    pub fn format_operator(&self, modes: &[SmolStr], bose_modes: &[SmolStr]) -> String {
        const SUP: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
        fn name(names: &[SmolStr], fallback: char, m: u32, dagger: bool) -> String {
            let full = names
                .get(m as usize)
                .map_or_else(|| format!("{fallback}_{m}"), |n| n.to_string());
            match (dagger, full.split_once('_')) {
                (true, Some((field, site))) => format!("{field}†_{site}"),
                (true, None) => format!("{full}†"),
                (false, _) => full,
            }
        }
        let power = |base: String, k: u16| {
            if k == 1 {
                base
            } else {
                let sup: String = k
                    .to_string()
                    .chars()
                    .map(|d| SUP[d.to_digit(10).unwrap_or(0) as usize])
                    .collect();
                format!("{base}{sup}")
            }
        };
        let mut parts: Vec<String> = self
            .create
            .iter()
            .map(|&m| name(modes, 'c', m, true))
            .chain(self.annihilate.iter().map(|&m| name(modes, 'c', m, false)))
            .collect();
        for b in &self.bose {
            if b.create > 0 {
                parts.push(power(name(bose_modes, 'a', b.mode, true), b.create));
            }
            if b.annihilate > 0 {
                parts.push(power(name(bose_modes, 'a', b.mode, false), b.annihilate));
            }
        }
        if parts.is_empty() {
            "1".to_string()
        } else {
            parts.join(" ")
        }
    }

    pub fn format_coeff(&self) -> String {
        match (self.re.is_zero(), self.im.is_zero()) {
            (_, true) => format!("{}", self.re),
            (true, false) => format!("{}i", self.im),
            (false, false) => format!("({} + {}i)", self.re, self.im),
        }
    }
}

/// The result of a Schrieffer–Wolff expansion as plain data: `H_eff = H₀ + Σ_e x^e ·
/// terms[e]`, block diagonal with respect to `H₀`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveHamiltonian {
    pub name: SmolStr,
    pub vars: Vec<SmolStr>,
    pub order: u32,
    pub modes: Vec<SmolStr>,
    /// Readable name of each boson mode, as in [`FermiSwModel::bose_modes`].
    #[serde(default)]
    pub bose_modes: Vec<SmolStr>,
    /// `(exponent vector, operator)` for every monomial of total degree `1..=order`.
    pub terms: Vec<(Vec<u8>, Vec<FermiTerm>)>,
    /// The energy transfers of each perturbation under `H₀`, as text.
    pub transfers: Vec<Vec<String>>,
    /// `terms` in a basis of operators invariant under the model's symmetry group.
    #[serde(default)]
    pub reduced: Option<ReducedForm>,
}

impl EffectiveHamiltonian {
    /// The monomial `x^e` as written, e.g. `t²` or `t_a·t_b`.
    pub fn format_monomial(&self, exponent: &[u8]) -> String {
        const SUP: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
        let parts: Vec<String> = self
            .vars
            .iter()
            .zip(exponent)
            .filter(|(_, k)| **k > 0)
            .map(|(v, k)| {
                if *k == 1 {
                    v.to_string()
                } else {
                    let digits: String = k
                        .to_string()
                        .chars()
                        .map(|c| SUP[c as usize - '0' as usize])
                        .collect();
                    format!("{v}{digits}")
                }
            })
            .collect();
        parts.join("·")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Duality {
    Hadamard,
}

/// Complete SIR symbolic model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SirModel {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duality: Option<Duality>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conserved_axes: Vec<PauliAxis>,
    pub name: String,
    pub geometry: Geometry,
    pub terms: Vec<TermTemplate>,
    pub topo: Option<TopoData>,
    /// Fermion cluster models of the program's `expand … ≔ SW of …` statements.
    #[serde(default)]
    pub fermi: Vec<FermiSwModel>,
}

/// Kind of value flowing along an edge in [`DeriveGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValueKind {
    Model,
    EffectiveOp,
    Series,
    Estimate,
    Verdict,
    /// Edge from a threshold gate to the node that runs when the gate is violated.
    Fallback,
}

/// Execution state of a pass node in [`DeriveGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NodeState {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
}

/// A single node in the derivation dataflow DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassNode {
    pub pass: SmolStr,
    pub label: SmolStr,
    pub params: serde_json::Value,
    pub out_err: Err,
    pub state: NodeState,
}

/// Topologically ordered derivation DAG over `expand`, `estimate`, and `compare` statements.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeriveGraph {
    pub nodes: Arena<PassNode>,
    pub edges: Vec<(NodeId, NodeId, ValueKind)>,
}

impl DeriveGraph {
    pub fn add_node(&mut self, node: PassNode) -> NodeId {
        self.nodes.alloc(node)
    }

    pub fn add_edge(&mut self, from: NodeId, to: NodeId, kind: ValueKind) {
        self.edges.push((from, to, kind));
    }
}

/// Format [`SirModel`] and [`DeriveGraph`] for `weylc dump-ir --emit sir`.
pub fn dump_sir(model: &SirModel, graph: &DeriveGraph) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "SirModel: {}", model.name);
    let _ = writeln!(
        out,
        "  geometry: {} ({})",
        model.geometry.lattice_name, model.geometry.description
    );
    for b in &model.geometry.boundaries {
        let _ = writeln!(
            out,
            "    boundary {} [{}]: {}",
            b.name, b.kind, b.description
        );
    }
    if let Some(topo) = &model.topo {
        let lags: Vec<String> = topo
            .lagrangian_subgroups
            .iter()
            .map(|l| format!("{{{}}}", l.join(", ")))
            .collect();
        let _ = writeln!(
            out,
            "  topo: {} (group={}, lagrangians=[{}])",
            topo.theory_name,
            topo.group_name,
            lags.join(", ")
        );
    }
    for f in &model.fermi {
        let _ = writeln!(
            out,
            "  fermion cluster for `{}`: {} mode(s) [{}], H₀ {} term(s), order {}",
            f.name,
            f.modes.len(),
            f.modes
                .iter()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            f.h0.len(),
            f.order
        );
        for (var, terms) in &f.perturbations {
            let _ = writeln!(out, "    perturbation in {var}: {} term(s)", terms.len());
        }
    }
    let _ = writeln!(out, "  term_templates ({}):", model.terms.len());
    for t in &model.terms {
        let factors: Vec<String> = t
            .local
            .factors
            .iter()
            .map(|f| {
                format!(
                    "{}@({},{})[{}]",
                    f.axis, f.offset.0[0], f.offset.0[1], f.sublattice
                )
            })
            .collect();
        let kind = if t.tags.is_unperturbed { "H0" } else { "V" };
        let dq = if t.tags.is_unperturbed {
            String::new()
        } else {
            let values: Vec<String> = t
                .tags
                .allowed_delta_q_sym
                .iter()
                .map(ParamPoly::format_human)
                .collect();
            format!(" ΔQ∈{{{}}}", values.join(", "))
        };
        let _ = writeln!(
            out,
            "    [{kind}] {}: coeff=({}) orbit={} herm={}{dq} local=[{}]",
            t.name,
            t.coeff.format_human(),
            t.orbit.region_name,
            t.tags.herm,
            factors.join(" · ")
        );
    }
    let _ = writeln!(
        out,
        "DeriveGraph ({} nodes, {} edges):",
        graph.nodes.len(),
        graph.edges.len()
    );
    for (id, node) in graph.nodes.iter() {
        let _ = writeln!(
            out,
            "  [{id:?}] pass={} label={} state={:?} err={} params={}",
            node.pass, node.label, node.state, node.out_err, node.params
        );
    }
    for (from, to, kind) in &graph.edges {
        let _ = writeln!(out, "  edge {from:?} --({kind:?})--> {to:?}");
    }
    out
}
