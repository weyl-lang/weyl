//! Symbolic Intermediate Representation (SIR): translation-invariant operator templates
//! (`SirModel`) and derivation dataflow DAG (`DeriveGraph`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{
    BoseFactor, BoseWord, CRational, Coefficient, FermiPoly, FermiWord, OperatorAlgebra, PauliAxis,
    Poly, SpinWord, Tensor,
};
use weyl_num::Rational;
use weyl_types::{CellOffset, Herm, OpTy, RegionClassId};

pub use crate::plan::{DeriveGraph, NodeId, NodeState, PassNode, ValueKind};
pub use weyl_canonical::{LinearForm, MultiPoly, SymRatFunc};

/// Lattice geometry metadata carried in [`SirModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Geometry {
    pub lattice_name: SmolStr,
    pub description: String,
    pub boundaries: Vec<BoundarySpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice: Option<crate::Lattice>,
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

/// One normal-ordered monomial
/// `coeff · c†_{create…} c_{annihilate…} · Π_b a_b†^{n} a_b^{m} · Π_s E_s` (fermion lists
/// ascending, boson and spin factors by ascending mode) on the numbered fermion modes,
/// boson modes and spins of a [`FermiSwModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermiTerm<C = CRational> {
    #[serde(flatten)]
    pub coeff: C,
    pub create: Vec<u32>,
    pub annihilate: Vec<u32>,
    /// Boson factors `a_mode†^create a_mode^annihilate`, one per mode, ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose: Vec<BosePower>,
    /// Spin factors, one per spin, ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin: Vec<SpinPower>,
}

/// The normal-ordered boson factor `a_mode†^create a_mode^annihilate` of a [`FermiTerm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BosePower {
    pub mode: u32,
    pub create: u16,
    pub annihilate: u16,
}

/// The factor `E_{shift, m} = (S^±)^{|shift|} Π_m` of a [`FermiTerm`] on the spin numbered
/// `spin`: it takes the weight `m = m2 / 2` to `m + shift`. `Π_{−S}` never appears; it is
/// `1 − Σ_{m > −S} Π_m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpinPower {
    pub spin: u32,
    pub shift: i16,
    pub m2: i16,
}

/// A spin of a cluster: its name (`S_1`), `2S`, and whether the program writes it with
/// Pauli matrices (a qubit, `σ = 2S`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpinSite {
    pub name: SmolStr,
    pub two_s: u16,
    #[serde(default)]
    pub pauli: bool,
}

/// A monomial of fermion modes, boson modes and spins: the operator algebra of a mixed
/// cluster.
pub type MixedWord = Tensor<FermiWord, Tensor<BoseWord, SpinWord>>;
/// An operator on a mixed cluster.
pub type MixedPoly<C = CRational> = Poly<MixedWord, C>;

/// Perturbative operator series indexed by small-parameter exponent vector.
pub type SwTermSeries<C = CRational> = Vec<(Vec<u8>, Vec<FermiTerm<C>>)>;

/// Whether an operator-level cluster expansion uses Schrieffer–Wolff or pCUT flow coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwExpansionKind {
    #[default]
    SchriefferWolff,
    Pcut,
}

impl SwExpansionKind {
    pub fn method(self) -> &'static str {
        match self {
            Self::SchriefferWolff => "Schrieffer–Wolff",
            Self::Pcut => "pCUT",
        }
    }
    pub fn rule(self) -> &'static str {
        match self {
            Self::SchriefferWolff => "T-SW",
            Self::Pcut => "T-Pcut",
        }
    }
}

/// A map with integer keys, read from their text: an untagged enum hands its variants the
/// keys of a JSON object as strings.
fn integer_keys<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<u32, usize>, D::Error> {
    BTreeMap::<String, usize>::deserialize(d)?
        .into_iter()
        .map(|(key, value)| Ok((key.parse().map_err(serde::de::Error::custom)?, value)))
        .collect()
}

/// A fermion model on a finite cluster prepared for a Schrieffer–Wolff or pCUT expansion:
/// `H = H₀ + Σ_j x_j V_j + Σ_e x^e V_e` with coefficients in `C`: numbers, or rational
/// functions of the energy scales `H₀` leaves symbolic (see [`SwModel`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FermiSwModel<C = CRational> {
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "integer_keys"
    )]
    pub physical: BTreeMap<u32, usize>,
    #[serde(default)]
    pub kind: SwExpansionKind,
    /// The name the `expand` statement gives the effective Hamiltonian.
    pub name: SmolStr,
    /// Readable name of each mode (`c↑_1`), indexed by mode number.
    pub modes: Vec<SmolStr>,
    pub h0: Vec<FermiTerm<C>>,
    /// The perturbation attached to each small parameter.
    pub perturbations: Vec<(SmolStr, Vec<FermiTerm<C>>)>,
    /// The terms of total degree two and more in the parameters, by exponent over
    /// `perturbations`; a parameter that occurs in these only has no terms there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub higher: SwTermSeries<C>,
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
    /// Optional explicit occupation cutoff (`> 0`) per boson mode; `0` means untruncated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose_max_occ: Vec<u16>,
    /// Name of the host lattice declaration this model lives on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<SmolStr>,
    /// The spins of the cluster, indexed by spin number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spins: Vec<SpinSite>,
    /// The bonds of the cluster as pairs of 0-based site numbers, and the fermion and
    /// boson modes of each site: the geometry the footprint criterion reads.
    #[serde(default)]
    pub geometry: ClusterGeometry,
    /// The periodic box of a translation-invariant lattice: the model is one period of
    /// the lattice Hamiltonian and its expansion is a sum over linked clusters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice: Option<SwLattice>,
    /// Observables written on the cluster, by name, that the expansion carries into the
    /// frame of the effective Hamiltonian.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probes: Vec<(SmolStr, Vec<FermiTerm>)>,
    /// Observables explicitly dressed via `dress O in H_eff` (including optional small-parameter
    /// monomial weights `x^e O_e`), transformed with the exact same generator `S` as `H_eff`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dressed_probes: Vec<(SmolStr, SwTermSeries)>,
}

/// A periodic box of `dims.0 × dims.1` unit cells with `per_cell` sites each. Site
/// `per_cell · (x + dims.0 · y) + s` is the site `s` of the cell `(x, y)`; a chain has
/// `dims.1 = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwLattice {
    pub dims: (u32, u32),
    pub per_cell: u32,
}

impl<C> FermiSwModel<C> {
    /// The terms of `op` between states of the finite factors' physical dimensions.
    pub fn physical_terms<D: Coefficient>(&self, op: &MixedPoly<D>) -> Vec<FermiTerm<D>> {
        let mut terms = mixed_terms(op);
        if !self.physical.is_empty() {
            // An absent spin factor is the identity, not a spin-down
            // projector. Resolve spectator bits of each changing local
            // level before restricting its incoming and outgoing indices.
            for (&first, &dimension) in &self.physical {
                if dimension > 1 && dimension.is_power_of_two() {
                    continue;
                }
                let bits = dimension.next_power_of_two().trailing_zeros().max(1);
                let block = first..first + bits;
                for spin in block.clone() {
                    for i in 0..terms.len() {
                        let t = &mut terms[i];
                        if !t
                            .spin
                            .iter()
                            .any(|s| block.contains(&s.spin) && s.shift != 0)
                            || t.spin.iter().any(|s| s.spin == spin)
                        {
                            continue;
                        }
                        let at = t.spin.partition_point(|s| s.spin < spin);
                        t.spin.insert(
                            at,
                            SpinPower {
                                spin,
                                shift: 0,
                                m2: -1,
                            },
                        );
                        let mut up = t.clone();
                        up.spin[at].m2 = 1;
                        terms.push(up);
                    }
                }
            }
            terms.retain(|t| {
                [0, 1].into_iter().all(|step| {
                    self.is_physical(|k| {
                        t.spin
                            .iter()
                            .any(|s| s.spin as usize == k && s.m2 + 2 * step * s.shift == 1)
                    })
                })
            });
            // Restore the canonical spin basis Π↓ = 1 − Π↑. Combine
            // coincident words before exposing coefficients to consumers.
            let mut canonical = BTreeMap::new();
            while let Some(mut term) = terms.pop() {
                if let Some(at) = term.spin.iter().position(|s| {
                    s.shift == 0
                        && s.m2 == -1
                        && self
                            .spins
                            .get(s.spin as usize)
                            .is_some_and(|spin| spin.two_s == 1)
                }) {
                    term.spin[at].m2 = 1;
                    let mut up = term.clone();
                    up.coeff = term.coeff.negated();
                    term.spin.remove(at);
                    terms.extend([term, up]);
                } else {
                    let key = (term.create, term.annihilate, term.bose, term.spin);
                    let c = canonical.entry(key).or_insert_with(D::zero);
                    *c = c.plus(&term.coeff);
                }
            }
            return canonical
                .into_iter()
                .filter(|(_, c)| !c.is_zero())
                .map(|((create, annihilate, bose, spin), coeff)| FermiTerm {
                    create,
                    annihilate,
                    bose,
                    spin,
                    coeff,
                })
                .collect();
        }
        terms
    }

    pub fn is_physical(&self, up: impl Fn(usize) -> bool) -> bool {
        self.physical.iter().all(|(&first, &dimension)| {
            let bits = dimension.next_power_of_two().trailing_zeros().max(1);
            let state = (0..bits).fold(0usize, |v, k| {
                v | (usize::from(up((first + k) as usize)) << k)
            });
            state < dimension
        })
    }
}

impl SwLattice {
    /// The cell `(x, y)` and the sublattice of a 0-based site.
    pub fn cell(&self, site: u32) -> (i32, i32, u32) {
        let index = site / self.per_cell;
        (
            (index % self.dims.0) as i32,
            (index / self.dims.0) as i32,
            site % self.per_cell,
        )
    }
}

/// Where the modes of a per-cell effective Hamiltonian sit: for each fermion mode,
/// boson mode and spin the cell `(x, y)`, the sublattice, and its place among the modes
/// of that kind on one site.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellModes {
    pub fermion_at: Vec<(i32, i32, u32, u32)>,
    pub boson_at: Vec<(i32, i32, u32, u32)>,
    pub spin_at: Vec<(i32, i32, u32, u32)>,
    /// Whether the lattice has a second direction.
    pub planar: bool,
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
    /// The site of each spin.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin_site: Vec<u32>,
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

/// The operator a list of normal-ordered fermion terms denotes.
pub fn fermi_poly<C: Coefficient>(terms: &[FermiTerm<C>]) -> Poly<FermiWord, C> {
    let mut out = Poly::zero();
    for term in terms {
        out += fermi_word(&term.create, &term.annihilate).times_coefficient(&term.coeff);
    }
    out
}

/// `c†_{create[0]} … c_{annihilate[0]} …`, in any order of the modes.
fn fermi_word(create: &[u32], annihilate: &[u32]) -> FermiPoly {
    create
        .iter()
        .map(|&m| FermiPoly::create(m))
        .chain(annihilate.iter().map(|&m| FermiPoly::annihilate(m)))
        .fold(FermiPoly::identity(), |op, factor| op.mul(&factor))
}

/// The normal-ordered terms of an operator.
pub fn fermi_terms<C: Coefficient>(poly: &Poly<FermiWord, C>) -> Vec<FermiTerm<C>> {
    poly.terms()
        .map(|(word, c)| FermiTerm {
            coeff: c.clone(),
            create: word.creators().to_vec(),
            annihilate: word.annihilators().to_vec(),
            bose: Vec::new(),
            spin: Vec::new(),
        })
        .collect()
}

/// The operator a list of normal-ordered terms denotes on the cluster with `spins`;
/// `None` when a term names a spin the cluster does not have or a weight outside its
/// range.
pub fn mixed_poly<C: Coefficient>(
    terms: &[FermiTerm<C>],
    spins: &[SpinSite],
) -> Option<MixedPoly<C>> {
    mixed_poly_with_bose_caps(terms, spins, &[])
}

/// [`mixed_poly`] with an occupation cutoff per boson mode.
pub fn mixed_poly_with_bose_caps<C: Coefficient>(
    terms: &[FermiTerm<C>],
    spins: &[SpinSite],
    bose_max_occ: &[u16],
) -> Option<MixedPoly<C>> {
    let mut out = MixedPoly::zero();
    for term in terms {
        if term.bose.iter().any(|b| {
            let cap = bose_max_occ.get(b.mode as usize).copied().unwrap_or(0);
            cap > 0 && (b.create > cap || b.annihilate > cap)
        }) {
            continue;
        }
        let fermi = fermi_word(&term.create, &term.annihilate);
        let mut spin = Poly::<SpinWord>::scalar(CRational::one());
        for f in &term.spin {
            let two_s = spins.get(f.spin as usize)?.two_s;
            let word = SpinWord::single(f.spin, two_s, f.shift, f.m2)?;
            spin = spin.mul(&Poly::monomial(word, CRational::one()));
        }
        let bose = BoseWord::from_factors(term.bose.iter().map(|b| BoseFactor {
            mode: b.mode,
            cre: b.create,
            ann: b.annihilate,
            max_occ: bose_max_occ.get(b.mode as usize).copied().unwrap_or(0),
        }))
        .expect("boson factors of a term are on distinct modes");
        for (w, c) in fermi.terms() {
            for (s, k) in spin.terms() {
                out.add_term(
                    Tensor(w.clone(), Tensor(bose.clone(), s.clone())),
                    &term.coeff.times_scalar(&(c * k)),
                );
            }
        }
    }
    Some(out)
}

/// The normal-ordered terms of an operator on a mixed cluster.
pub fn mixed_terms<C: Coefficient>(poly: &MixedPoly<C>) -> Vec<FermiTerm<C>> {
    poly.terms()
        .map(|(Tensor(fermi, Tensor(bose, spin)), c)| FermiTerm {
            coeff: c.clone(),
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
            spin: spin
                .factors()
                .iter()
                .map(|f| SpinPower {
                    spin: f.site,
                    shift: f.shift,
                    m2: f.m2,
                })
                .collect(),
        })
        .collect()
}

/// `t c↑†_1 c↑_2 − g c†_1 c_1 a†_1 …` with the fermion modes, boson modes and spins named;
/// `0` for no terms.
pub fn format_fermi_terms(
    terms: &[FermiTerm],
    modes: &[SmolStr],
    bose_modes: &[SmolStr],
    spins: &[SpinSite],
) -> String {
    if terms.is_empty() {
        return "0".to_string();
    }
    let body: Vec<String> = terms
        .iter()
        .map(|t| {
            let op = t.format_operator(modes, bose_modes, spins);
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

impl<C> FermiTerm<C> {
    /// The same operator with another coefficient.
    pub fn with_coeff<D>(&self, coeff: D) -> FermiTerm<D> {
        FermiTerm {
            coeff,
            create: self.create.clone(),
            annihilate: self.annihilate.clone(),
            bose: self.bose.clone(),
            spin: self.spin.clone(),
        }
    }

    /// `c†_a c†_b c_c a†_b²` with the modes named, e.g. `c↑†_1 c↑_2 b†_1`. A spin factor
    /// `(S^±)^a Π_m` is written `S⁺²_1 Π(0)_1`, the projector left out where the ladder
    /// power admits one weight only; a qubit is written with `σ^± = (σˣ ± iσʸ)/2`.
    pub fn format_operator(
        &self,
        modes: &[SmolStr],
        bose_modes: &[SmolStr],
        spins: &[SpinSite],
    ) -> String {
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
        for f in &self.spin {
            let site = spins.get(f.spin as usize);
            let full = site.map_or_else(|| format!("S_{}", f.spin), |s| s.name.to_string());
            let (field, at) = match full.find(['_', '[']) {
                Some(i) => (full[..i].to_string(), full[i..].to_string()),
                None => (full, String::new()),
            };
            if f.shift != 0 {
                let ladder = if f.shift > 0 { '⁺' } else { '⁻' };
                parts.push(format!(
                    "{}{at}",
                    power(format!("{field}{ladder}"), f.shift.unsigned_abs())
                ));
            }
            let single = site.is_some_and(|s| f.shift.unsigned_abs() == s.two_s);
            if !single {
                let weight = if f.m2 % 2 == 0 {
                    format!("{}", f.m2 / 2)
                } else {
                    format!("{}/2", f.m2)
                };
                parts.push(format!("Π{field}({weight}){at}"));
            }
        }
        if parts.is_empty() {
            "1".to_string()
        } else {
            parts.join(" ")
        }
    }
}

impl FermiTerm {
    pub fn format_coeff(&self) -> String {
        let CRational { re, im } = &self.coeff;
        match (re.is_zero(), im.is_zero()) {
            (_, true) => format!("{re}"),
            (true, false) => format!("{im}i"),
            (false, false) => format!("({re} + {im}i)"),
        }
    }
}

/// The result of a Schrieffer–Wolff expansion as plain data: `H_eff = H₀ + Σ_e x^e ·
/// terms[e]`, block diagonal with respect to `H₀`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveHamiltonian<C = CRational> {
    pub name: SmolStr,
    pub vars: Vec<SmolStr>,
    pub order: u32,
    pub modes: Vec<SmolStr>,
    /// Readable name of each boson mode, as in [`FermiSwModel::bose_modes`].
    #[serde(default)]
    pub bose_modes: Vec<SmolStr>,
    /// The spins, as in [`FermiSwModel::spins`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spins: Vec<SpinSite>,
    /// `(exponent vector, operator)` for every monomial of total degree `1..=order`.
    pub terms: SwTermSeries<C>,
    /// Observables dressed into this expansion's frame using the exact same generator `S`:
    /// `observable_name ↦ [(exponent vector, e^S O e^{-S} component)]` for `0 ≤ |e| ≤ order`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dressed: BTreeMap<SmolStr, SwTermSeries<C>>,
    /// Linear energy-scale denominators that appear in the SW transformation generator `S`
    /// (including poles that cancel or do not yet appear in `terms` at the retained order).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generator_poles: Vec<weyl_canonical::LinearForm>,
    /// The energy transfers of each perturbation under `H₀`, as text.
    pub transfers: Vec<Vec<String>>,
    /// `terms` in a basis of operators invariant under the model's symmetry group.
    #[serde(default)]
    pub reduced: Option<ReducedForm>,
    /// On a lattice: `terms` is the part of `H_eff` attached to one unit cell,
    /// `H_eff = H₀ + Σ_R T_R(Σ_e x^e · terms[e])` over the lattice translations `T_R`,
    /// each monomial placed with the corner of its bounding box in the cell `(0, 0)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<CellModes>,
}

/// Data over the rational functions of `h0_params`, the energy scales `H₀` leaves symbolic.
/// Variable `a` of every coefficient is `h0_params[a]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Symbolic<T> {
    pub h0_params: Vec<SmolStr>,
    #[serde(flatten)]
    pub data: T,
}

/// An operator model over the coefficient field its `H₀` needs. What reads numbers takes a
/// [`FermiSwModel`] and so cannot be handed a symbolic one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(clippy::large_enum_variant)]
pub enum SwModel {
    Symbolic(Symbolic<FermiSwModel<SymRatFunc>>),
    Numeric(FermiSwModel),
}

/// The effective Hamiltonian of a [`SwModel`], over the same field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(clippy::large_enum_variant)]
pub enum SwEffective {
    Symbolic(Symbolic<EffectiveHamiltonian<SymRatFunc>>),
    Numeric(EffectiveHamiltonian),
}

/// The fields that do not depend on the coefficient field.
macro_rules! common_fields {
    ($($owner:ident { $($field:ident: $ty:ty),* $(,)? })*) => {$(
        impl $owner {$(
            pub fn $field(&self) -> &$ty {
                match self {
                    Self::Symbolic(s) => &s.data.$field,
                    Self::Numeric(n) => &n.$field,
                }
            }
        )*}
    )*};
}

common_fields! {
    SwModel {
        name: SmolStr,
        kind: SwExpansionKind,
        order: u32,
        modes: Vec<SmolStr>,
        bose_modes: Vec<SmolStr>,
        bose_max_occ: Vec<u16>,
        spins: Vec<SpinSite>,
        lattice: Option<SwLattice>,
        probes: Vec<(SmolStr, Vec<FermiTerm>)>,
        dressed_probes: Vec<(SmolStr, SwTermSeries)>,
    }
    SwEffective {
        name: SmolStr,
        vars: Vec<SmolStr>,
        order: u32,
        modes: Vec<SmolStr>,
        bose_modes: Vec<SmolStr>,
        spins: Vec<SpinSite>,
        transfers: Vec<Vec<String>>,
        reduced: Option<ReducedForm>,
        cell: Option<CellModes>,
    }
}

impl SwModel {
    /// The small parameters.
    pub fn vars(&self) -> Vec<SmolStr> {
        match self {
            Self::Symbolic(s) => s.data.vars(),
            Self::Numeric(n) => n.vars(),
        }
    }

    pub fn probes_mut(&mut self) -> &mut Vec<(SmolStr, Vec<FermiTerm>)> {
        match self {
            Self::Symbolic(s) => &mut s.data.probes,
            Self::Numeric(n) => &mut n.probes,
        }
    }

    pub fn dressed_probes_mut(&mut self) -> &mut Vec<(SmolStr, SwTermSeries)> {
        match self {
            Self::Symbolic(s) => &mut s.data.dressed_probes,
            Self::Numeric(n) => &mut n.dressed_probes,
        }
    }

    /// The model over numbers, or the names of its symbolic energy scales.
    pub fn numeric(&self) -> Result<&FermiSwModel, &[SmolStr]> {
        match self {
            Self::Symbolic(s) => Err(&s.h0_params),
            Self::Numeric(n) => Ok(n),
        }
    }

    /// The model at values of its symbolic energy scales, one for each; `None` at a pole.
    pub fn at(&self, values: &[Rational]) -> Option<FermiSwModel> {
        match self {
            Self::Symbolic(s) if s.h0_params.len() != values.len() => None,
            Self::Symbolic(s) => s.data.try_map(&|c| c.eval(values)),
            Self::Numeric(n) => Some(n.clone()),
        }
    }
}

impl SwEffective {
    /// The effective Hamiltonian over numbers, or the names of its symbolic energy scales.
    pub fn numeric(&self) -> Result<&EffectiveHamiltonian, &[SmolStr]> {
        match self {
            Self::Symbolic(s) => Err(&s.h0_params),
            Self::Numeric(n) => Ok(n),
        }
    }

    /// The effective Hamiltonian, dressed observables included, at values of its symbolic
    /// energy scales, one for each; `None` at a pole.
    pub fn at(&self, values: &[Rational]) -> Option<EffectiveHamiltonian> {
        match self {
            Self::Symbolic(s) if s.h0_params.len() != values.len() => None,
            Self::Symbolic(s) => {
                if s.data
                    .generator_poles
                    .iter()
                    .any(|f| f.eval(values).is_zero())
                {
                    return None;
                }
                s.data.try_map(&|c| c.eval(values))
            }
            Self::Numeric(n) => Some(n.clone()),
        }
    }

    /// Only the orders up to `order`, of the Hamiltonian and of every dressed observable.
    #[must_use]
    pub fn through_order(&self, order: u32) -> Self {
        match self {
            Self::Symbolic(s) => Self::Symbolic(Symbolic {
                h0_params: s.h0_params.clone(),
                data: s.data.through_order(order),
            }),
            Self::Numeric(n) => Self::Numeric(n.through_order(order)),
        }
    }

    /// The number of terms of the largest order.
    pub fn largest_order(&self) -> usize {
        fn largest<C>(terms: &SwTermSeries<C>) -> usize {
            terms.iter().map(|(_, t)| t.len()).max().unwrap_or(0)
        }
        match self {
            Self::Symbolic(s) => largest(&s.data.terms),
            Self::Numeric(n) => largest(&n.terms),
        }
    }

    pub fn format_monomial(&self, exponent: &[u8]) -> String {
        match self {
            Self::Symbolic(s) => s.data.format_monomial(exponent),
            Self::Numeric(n) => n.format_monomial(exponent),
        }
    }
}

fn map_terms<C, D: Coefficient>(
    terms: &[FermiTerm<C>],
    f: &impl Fn(&C) -> Option<D>,
) -> Option<Vec<FermiTerm<D>>> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        let coeff = f(&term.coeff)?;
        if !coeff.is_zero() {
            out.push(term.with_coeff(coeff));
        }
    }
    Some(out)
}

fn map_series<C, D: Coefficient>(
    series: &SwTermSeries<C>,
    f: &impl Fn(&C) -> Option<D>,
) -> Option<SwTermSeries<D>> {
    series
        .iter()
        .map(|(e, terms)| Some((e.clone(), map_terms(terms, f)?)))
        .collect()
}

impl<C> FermiSwModel<C> {
    /// The small parameters.
    pub fn vars(&self) -> Vec<SmolStr> {
        self.perturbations.iter().map(|(v, _)| v.clone()).collect()
    }

    /// The same model with `f` applied to every coefficient; `None` where `f` is undefined.
    pub fn try_map<D: Coefficient>(&self, f: &impl Fn(&C) -> Option<D>) -> Option<FermiSwModel<D>> {
        Some(FermiSwModel {
            h0: map_terms(&self.h0, f)?,
            perturbations: self
                .perturbations
                .iter()
                .map(|(v, terms)| Some((v.clone(), map_terms(terms, f)?)))
                .collect::<Option<_>>()?,
            higher: map_series(&self.higher, f)?,
            physical: self.physical.clone(),
            kind: self.kind,
            name: self.name.clone(),
            modes: self.modes.clone(),
            order: self.order,
            symmetry: self.symmetry.clone(),
            spin: self.spin.clone(),
            bose_modes: self.bose_modes.clone(),
            bose_max_occ: self.bose_max_occ.clone(),
            host: self.host.clone(),
            spins: self.spins.clone(),
            geometry: self.geometry.clone(),
            lattice: self.lattice,
            probes: self.probes.clone(),
            dressed_probes: self.dressed_probes.clone(),
        })
    }
}

impl<C: Clone> EffectiveHamiltonian<C> {
    /// Only the orders up to `order`, of the Hamiltonian and of every dressed observable.
    #[must_use]
    pub fn through_order(&self, order: u32) -> Self {
        let kept = |series: &SwTermSeries<C>| -> SwTermSeries<C> {
            series
                .iter()
                .filter(|(e, _)| e.iter().map(|&k| u32::from(k)).sum::<u32>() <= order)
                .cloned()
                .collect()
        };
        Self {
            order: self.order.min(order),
            terms: kept(&self.terms),
            dressed: self
                .dressed
                .iter()
                .map(|(o, s)| (o.clone(), kept(s)))
                .collect(),
            ..self.clone()
        }
    }
}

impl<C> EffectiveHamiltonian<C> {
    /// The same operators with `f` applied to every coefficient; `None` where `f` is
    /// undefined.
    pub fn try_map<D: Coefficient>(
        &self,
        f: &impl Fn(&C) -> Option<D>,
    ) -> Option<EffectiveHamiltonian<D>> {
        Some(EffectiveHamiltonian {
            terms: map_series(&self.terms, f)?,
            dressed: self
                .dressed
                .iter()
                .map(|(o, series)| Some((o.clone(), map_series(series, f)?)))
                .collect::<Option<_>>()?,
            generator_poles: self.generator_poles.clone(),
            name: self.name.clone(),
            vars: self.vars.clone(),
            order: self.order,
            modes: self.modes.clone(),
            bose_modes: self.bose_modes.clone(),
            spins: self.spins.clone(),
            transfers: self.transfers.clone(),
            reduced: self.reduced.clone(),
            cell: self.cell.clone(),
        })
    }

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

/// Projectors on group edges with a fixed rough top rim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CylinderModel {
    pub group: weyl_group::FinGroup,
    pub subgroup: Vec<u32>,
    pub bulk_gap: u32,
    pub x: SmolStr,
    pub kappa: SmolStr,
}

/// Kind of exact-layer algebraic model carried in [`SirSystem::Exact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExactSystemKind {
    Gauge,
    Tensor,
    StringNet,
    Cohomology,
}

/// Unified algebra-parametric subsystem descriptor carried in [`SirModel::systems`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "system", rename_all = "snake_case")]
pub enum SirSystem {
    PauliLattice,
    MixedCluster {
        #[serde(default)]
        index: usize,
        name: SmolStr,
        method: SwExpansionKind,
        order: u32,
    },
    QuantumDoubleCylinder(CylinderModel),
    Exact {
        kind: ExactSystemKind,
        summary: String,
    },
    CoreTheory {
        name: SmolStr,
        generators: usize,
        rules: usize,
        derives: usize,
    },
}

/// Complete SIR symbolic model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SirModel {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub systems: Vec<SirSystem>,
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
    pub fermi: Vec<SwModel>,
}

impl SirModel {
    /// The lattice geometry attached to this model, if declared.
    pub fn lattice(&self) -> Option<&crate::Lattice> {
        self.geometry.lattice.as_ref()
    }

    /// Lookup the [`SwModel`] referenced by a [`SirSystem::MixedCluster`] descriptor.
    pub fn mixed_cluster(&self, index: usize) -> Option<&SwModel> {
        self.fermi.get(index)
    }

    /// The quantum-double cylinder subsystem, if present in [`Self::systems`].
    pub fn cylinder(&self) -> Option<&CylinderModel> {
        self.systems.iter().find_map(|s| match s {
            SirSystem::QuantumDoubleCylinder(c) => Some(c),
            _ => None,
        })
    }

    pub fn has_cylinder(&self) -> bool {
        self.cylinder().is_some()
    }

    /// Every exact-layer algebraic subsystem recorded in [`Self::systems`].
    pub fn exact_systems(&self) -> impl Iterator<Item = (ExactSystemKind, &str)> {
        self.systems.iter().filter_map(|s| match s {
            SirSystem::Exact { kind, summary } => Some((*kind, summary.as_str())),
            _ => None,
        })
    }
}

/// The per-cell effective Hamiltonian and the cluster expansions it was assembled from.
#[derive(Debug, Clone)]
pub struct CompletedLatticeExpansion {
    pub effective: EffectiveHamiltonian,
    /// Every cluster with a perturbation inside, as a finite model and its expansion.
    pub clusters: Vec<(FermiSwModel, EffectiveHamiltonian)>,
    /// The clusters in the order their weights were formed, with what each subtracts.
    pub plan: serde_json::Value,
    /// The model of one unit cell with the constant `H₀` has per cell, when a cell is one
    /// site that `H₀` ties to no other.
    pub cell: Option<FermiSwModel>,
    /// The local part of each observable of the model, placed on the cell at the origin,
    /// in the frame of the effective Hamiltonian.
    pub probes: Vec<(SmolStr, EffectiveHamiltonian)>,
    pub peak_terms: usize,
}

fn dump_cluster<C>(out: &mut String, f: &FermiSwModel<C>, h0_params: &[SmolStr]) {
    let scales = if h0_params.is_empty() {
        String::new()
    } else {
        format!(", symbolic in {}", h0_params.join(", "))
    };
    let _ = writeln!(
        out,
        "  {} cluster for `{}`: {} fermion mode(s) [{}], {} boson mode(s), {} spin(s), H₀ {} term(s), order {}{scales}",
        f.kind.method(),
        f.name,
        f.modes.len(),
        f.modes
            .iter()
            .map(SmolStr::as_str)
            .collect::<Vec<_>>()
            .join(", "),
        f.bose_modes.len(),
        f.spins.len(),
        f.h0.len(),
        f.order
    );
    for (var, terms) in &f.perturbations {
        let _ = writeln!(out, "    perturbation in {var}: {} term(s)", terms.len());
    }
    for (exponent, terms) in &f.higher {
        let monomial: Vec<String> = f
            .perturbations
            .iter()
            .zip(exponent)
            .filter(|(_, k)| **k > 0)
            .map(|((var, _), k)| format!("{var}^{k}"))
            .collect();
        let _ = writeln!(
            out,
            "    perturbation in {}: {} term(s)",
            monomial.join("·"),
            terms.len()
        );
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
    if !model.systems.is_empty() {
        let _ = writeln!(out, "  systems ({}):", model.systems.len());
        for s in &model.systems {
            match s {
                SirSystem::PauliLattice => {
                    let _ = writeln!(
                        out,
                        "    pauli_lattice ({} term template(s))",
                        model.terms.len()
                    );
                }
                SirSystem::MixedCluster {
                    index,
                    name,
                    method,
                    order,
                } => {
                    let _ = writeln!(
                        out,
                        "    mixed_cluster[{index}] `{name}` ({}, order {order})",
                        method.method()
                    );
                }
                SirSystem::QuantumDoubleCylinder(c) => {
                    let _ = writeln!(
                        out,
                        "    quantum_double_cylinder D({}) subgroup={:?} J={}",
                        c.group.name, c.subgroup, c.bulk_gap
                    );
                }
                SirSystem::Exact { kind, summary } => {
                    let _ = writeln!(out, "    exact [{kind:?}]: {summary}");
                }
                SirSystem::CoreTheory {
                    name,
                    generators,
                    rules,
                    derives,
                } => {
                    let _ = writeln!(
                        out,
                        "    core_theory `{name}` ({generators} gen(s), {rules} rule(s), {derives} derive(s))"
                    );
                }
            }
        }
    }
    for f in &model.fermi {
        match f {
            SwModel::Symbolic(s) => dump_cluster(&mut out, &s.data, &s.h0_params),
            SwModel::Numeric(n) => dump_cluster(&mut out, n, &[]),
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

type Monomial = BTreeMap<SmolStr, u32>;

pub fn poly_normalize(terms: impl IntoIterator<Item = (Monomial, Rational)>) -> ParamPoly {
    let mut map: BTreeMap<Monomial, Rational> = BTreeMap::new();
    for (mono, c) in terms {
        let slot = map.entry(mono).or_insert_with(Rational::zero);
        *slot = slot.clone() + c;
    }
    ParamPoly {
        terms: map
            .into_iter()
            .filter(|(_, c)| *c != Rational::zero())
            .collect(),
    }
}

/// Sum of two parameter polynomials, in canonical form.
pub fn poly_add(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    poly_normalize(a.terms.iter().chain(&b.terms).cloned())
}

/// Difference of two parameter polynomials, in canonical form.
pub fn poly_sub(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    poly_add(a, &poly_scale(b, -1))
}

/// Fallible product of two parameter polynomials, returning `None` on exponent overflow.
pub fn try_poly_mul(a: &ParamPoly, b: &ParamPoly) -> Option<ParamPoly> {
    accumulate_product(a, b, usize::MAX, u64::MAX)
}

/// `a·b` accumulated straight into canonical form, so memory follows the distinct
/// monomials rather than the `|a|·|b|` raw products. `None` on exponent overflow, once
/// more than `max_terms` distinct monomials appear, or once a coefficient's numerator or
/// denominator passes `max_bits` bits.
pub fn accumulate_product(
    a: &ParamPoly,
    b: &ParamPoly,
    max_terms: usize,
    max_bits: u64,
) -> Option<ParamPoly> {
    let fits = |c: &Rational| c.numer().bits().max(c.denom().bits()) <= max_bits;
    let mut map: BTreeMap<Monomial, Rational> = BTreeMap::new();
    for (ma, ca) in &a.terms {
        for (mb, cb) in &b.terms {
            let mut mono = ma.clone();
            for (v, e) in mb {
                let slot = mono.entry(v.clone()).or_insert(0);
                *slot = slot.checked_add(*e)?;
            }
            let product = ca.clone() * cb.clone();
            if !fits(&product) {
                return None;
            }
            match map.get_mut(&mono) {
                Some(slot) => {
                    *slot = slot.clone() + product;
                    if !fits(slot) {
                        return None;
                    }
                }
                None => {
                    if map.len() >= max_terms {
                        return None;
                    }
                    map.insert(mono, product);
                }
            }
        }
    }
    Some(ParamPoly {
        terms: map
            .into_iter()
            .filter(|(_, c)| *c != Rational::zero())
            .collect(),
    })
}

/// Product of two parameter polynomials, in canonical form.
pub fn poly_mul(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    try_poly_mul(a, b).expect("parameter polynomial exponent overflow")
}

/// Integer multiple of a parameter polynomial, in canonical form.
pub fn poly_scale(a: &ParamPoly, k: i64) -> ParamPoly {
    poly_normalize(
        a.terms
            .iter()
            .map(|(m, c)| (m.clone(), c.clone() * Rational::from_i64(k))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_system_kind_serializes_as_plain_string() {
        let sys = SirSystem::Exact {
            kind: ExactSystemKind::Gauge,
            summary: "s".into(),
        };
        let v = serde_json::to_value(&sys).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "system": "exact",
                "kind": "gauge",
                "summary": "s"
            })
        );
        let roundtrip: SirSystem = serde_json::from_value(v).unwrap();
        assert_eq!(roundtrip, sys);
    }
}
