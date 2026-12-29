//! High-Level Intermediate Representation (HIR) corresponding 1-to-1 with typed surface declarations
//!.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_num::Rational;
use weyl_syntax::Span;
pub use weyl_syntax::ast::claim::{Locus, LocusSign, LocusValue};
pub use weyl_syntax::ast::statement::{
    Arithmetic, Equation, EstimateMethod, ExpansionMethod, Fallback, ModuloDecl, ModuloGenerator,
    ParamKind, ProjectionConstraint, TheoremClaim, TheoremParam,
};
pub use weyl_syntax::ast::term::{Binder, Operator, Relation, Script, Term};
pub use weyl_syntax::ast::{
    Axis, CellSet, DataColumn, LatticeSurface, SiteSet, Uncertainty, UncertaintySource,
};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, Kind, Trunc};

use crate::arena::{Arena, Idx};
use weyl_syntax::ast;
use weyl_types::AbelianTheory;
pub type ItemId = Idx<Item>;
pub type ExprId = Idx<Expr>;

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoundaryTermination {
    Rough,
    Smooth,
}

/// A linear size: a symbol such as `L`, or a literal fixed in the declaration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Extent {
    Symbol(SmolStr),
    Fixed(i32),
}

impl std::fmt::Display for Extent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Symbol(name) => write!(f, "{name}"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

/// All 11 top-level HIR item variants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Item {
    Units(UnitsDecl),
    Given(GivenDecl),
    Define(DefineDecl),
    Claim(ClaimDecl),
    Check(CheckDecl),
    Require(RequireDecl),
    Expand(ExpandDecl),
    Solve(SolveDecl),
    Estimate(EstimateDecl),
    Infer(InferDecl),
    Compare(CompareDecl),
    Theorem(TheoremDecl),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitsDecl {
    /// The quantities set to one.
    pub names: Vec<SmolStr>,
}

/// A state, set of states, or functional on states built from a Hamiltonian-context
/// term. Operands are references into the module: an expression, or the name of a
/// declared sector or state. Its type (`Ty::State`/`States`/`Functional`) records
/// the refinement: invariance group, the Hamiltonian it is stationary for, sector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateExpr {
    /// `moment_cone of H in sector S`: states stationary under H in sector S.
    MomentCone {
        hamiltonian: ExprId,
        sector: SmolStr,
    },
    /// `response of J to F in ρ`: a linear-response functional of the state ρ.
    Response {
        observable: ExprId,
        field: ExprId,
        state: SmolStr,
    },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FourierDirection {
    ToMomentum,
    ToReal,
}

/// Kind of symmetry generator participating in a group homomorphism `φ : G_UV → G_IR`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymmetryGenKind {
    Internal,
    FermionParity,
    AntiUnitary,
    LatticeTranslation { axis: SmolStr },
}

/// Group homomorphism `φ : G_UV → G_IR` carried by a [`TheoryMorphism`].
///
/// `G_UV` and `G_IR` unify internal symmetries, fermion parity, anti-unitary elements
/// (e.g. time reversal), and lattice translations (so staggered observables map translation
/// charge onto IR internal symmetry charge). IR generators outside `im(φ)` are recorded
/// explicitly as `emergent_ir_generators` and cannot constrain the UV full spectrum.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryHom {
    pub uv_group: SmolStr,
    pub ir_group: SmolStr,
    pub uv_generators: BTreeMap<SmolStr, SymmetryGenKind>,
    pub ir_generators: BTreeMap<SmolStr, SymmetryGenKind>,
    /// `uv_gen ↦ Some(ir_gen)` (or `None` when mapped to the identity of `G_IR`).
    pub generator_images: BTreeMap<SmolStr, Option<SmolStr>>,
    /// Generators of `G_IR` outside `im(φ)`.
    pub emergent_ir_generators: Vec<SmolStr>,
}

/// Support / locality class used as a veto anchor across a [`TheoryMorphism`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SupportClass {
    OnSite,
    Local,
    String,
    BulkBoundary,
}

/// One field term inside the IR expansion `O_UV ↔ Σ_α c_α O_α^IR` of a UV operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrFieldTerm {
    pub name: SmolStr,
    /// Multiplicative charge (`+1` even / `-1` odd) under each IR symmetry generator.
    pub ir_charges: BTreeMap<SmolStr, i8>,
    pub support: SupportClass,
    pub herm: weyl_types::Herm,
    pub scaling_dim: Option<weyl_types::RatExp>,
}

/// Veto-only semantic anchor mapping a gauge-invariant UV operator to a sum of IR fields.
///
/// Anchors can only reject incompatible correspondences; passing every anchor never
/// upgrades `Err` or discharges `EpiSource::ScalingLimit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorAnchor {
    pub uv_name: SmolStr,
    /// Admission precondition: non-gauge-invariant operators cannot cross a theory morphism.
    pub gauge_invariant: bool,
    /// Multiplicative charge (`+1` even / `-1` odd) under each UV symmetry generator.
    pub uv_charges: BTreeMap<SmolStr, i8>,
    pub support: SupportClass,
    pub herm: weyl_types::Herm,
    /// Explicit IR operator expansion `Σ_α c_α O_α^IR` (not restricted to a single field).
    pub ir_expansion: Vec<IrFieldTerm>,
}

/// Numerical fit or diagnostic check attached to a [`TheoryMorphism`].
/// Always stands as [`weyl_types::BudgetStanding::Diagnostic`] and never removes
/// [`weyl_types::EpiSource::ScalingLimit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticEvidence {
    pub label: SmolStr,
    pub residual: f64,
}

/// Pulled-back 't Hooft anomaly `φ*ω ∈ H^{d+1}(G_UV, U(1))` transported along a
/// [`TheoryMorphism`].
///
/// The obstruction status depends on `uv_pullback_class` (which may trivialize even when
/// `ir_class` is nontrivial) and on whether the IR symmetry is emergent; the conclusion's
/// error grade strictly follows `premise_grade` and is never auto-promoted to `Exact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnomalyPullback {
    pub uv_group: SmolStr,
    pub ir_group: SmolStr,
    pub degree: usize,
    pub ir_class: Vec<u32>,
    pub uv_pullback_class: Vec<u32>,
    pub emergent_in_ir: bool,
    pub premise_grade: Err,
}

impl AnomalyPullback {
    /// Whether the pulled-back anomaly obstructs a symmetric gapped unique UV ground state.
    pub fn obstructs_uv_gapped_unique_gs(&self) -> bool {
        !self.emergent_in_ir && self.uv_pullback_class.iter().any(|&c| c != 0)
    }

    /// The grade of the transported obstruction conclusion is determined by its premise.
    pub fn conclusion_grade(&self) -> Err {
        self.premise_grade.clone()
    }
}

/// A theory morphism with a premise and an error contract (the family of `dual`,
/// `gauge`, `scaling_limit`, `fourier`, `dress`, and the Schrieffer–Wolff `expand`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TheoryMorphism {
    Fourier {
        source: SmolStr,
        direction: FourierDirection,
    },
    /// `scaling_limit of M [by theorem T]`: lattice critical point → continuum CFT.
    ScalingLimit {
        model: SmolStr,
        theorem: Option<SmolStr>,
    },
    Gauge {
        group: SmolStr,
        model: SmolStr,
    },
    Dual {
        model: SmolStr,
        duality: SmolStr,
    },
    SchriefferWolff {
        target: ExprId,
        around: ExprId,
        trunc: Trunc,
        alt_trunc: Option<Trunc>,
        sector: Option<SmolStr>,
    },
    /// `dress O in H_eff`: carry a bare observable into `H_eff`'s canonical frame using
    /// the exact same anti-Hermitian generator `S` (`O ↦ e^S O e^{-S}`).
    Dress {
        observable: SmolStr,
        expansion: SmolStr,
    },
}

impl TheoryMorphism {
    /// The input symbol name when this morphism acts directly on a named source.
    /// Returns `None` for `SchriefferWolff`, whose `target` is an arbitrary `ExprId`.
    pub fn source_name(&self) -> Option<&str> {
        match self {
            Self::Fourier { source, .. } => Some(source),
            Self::Gauge { model, .. }
            | Self::Dual { model, .. }
            | Self::ScalingLimit { model, .. } => Some(model),
            Self::Dress { observable, .. } => Some(observable),
            Self::SchriefferWolff { .. } => None,
        }
    }

    /// Transport the input grade and add the error introduced by this map.
    /// Verification discharges the cited scaling theorem's contribution only.
    pub fn error_contract(&self, input_err: &Err, verified: bool) -> Err {
        let mut err = input_err.clone();
        match self {
            Self::ScalingLimit { theorem, .. } if theorem.is_none() || !verified => {
                err.epi = err.epi.join(&EpiKind::from_source(
                    EpiSource::ScalingLimit,
                    EpiMethod::ConservativeBound,
                ));
            }
            Self::SchriefferWolff { trunc, .. } => err.trunc = err.trunc.join(trunc),
            _ => {}
        }
        err
    }

    /// Compose two cascaded expansions using explicit small-parameter substitution laws
    /// (rejecting negative powers such as `h/J` with `J ~ t²`).
    pub fn compose_with_substitution(
        &self,
        stage1_err: &Err,
        stage2_trunc: &Trunc,
        substitutions: &[weyl_types::ScaleLaw],
        joint_scaling: &[weyl_types::ScaleLaw],
    ) -> Result<Err, weyl_types::NegativePowerError> {
        let composed_trunc = weyl_types::compose_trunc_with_substitution(
            &stage1_err.trunc,
            stage2_trunc,
            substitutions,
            joint_scaling,
        )?;
        Ok(Err {
            trunc: composed_trunc,
            epi: stage1_err.epi.clone(),
        })
    }

    /// Run veto-only semantic anchor checks along `φ : G_UV → G_IR`.
    ///
    /// - Admission gate: non-gauge-invariant UV operators are immediately rejected.
    /// - Veto checks: every term in `ir_expansion` must be `φ`-equivariant across every UV
    ///   generator (internal, fermion parity, anti-unitary, and lattice translation),
    ///   preserve support class (unless `Dual`), and match Hermiticity.
    /// - Passing anchors NEVER upgrades `Err` or removes `EpiSource::ScalingLimit`.
    pub fn validate_anchors(
        &self,
        hom: &SymmetryHom,
        anchors: &[OperatorAnchor],
    ) -> Result<(), Vec<String>> {
        let allows_support_change = matches!(self, Self::Dual { .. } | Self::Gauge { .. });
        let mut errors = Vec::new();
        for anchor in anchors {
            if !anchor.gauge_invariant {
                errors.push(format!(
                    "operator `{}` is not gauge-invariant and cannot cross morphism",
                    anchor.uv_name
                ));
                continue;
            }
            if anchor.ir_expansion.is_empty() {
                errors.push(format!(
                    "operator `{}` declares an empty IR field expansion",
                    anchor.uv_name
                ));
                continue;
            }
            for term in &anchor.ir_expansion {
                if !allows_support_change && anchor.support != term.support {
                    errors.push(format!(
                        "anchor `{}` -> `{}` violates support compatibility ({:?} vs {:?})",
                        anchor.uv_name, term.name, anchor.support, term.support
                    ));
                }
                if anchor.herm != weyl_types::Herm::Gen
                    && term.herm != weyl_types::Herm::Gen
                    && anchor.herm != term.herm
                {
                    errors.push(format!(
                        "anchor `{}` -> `{}` violates Hermiticity ({} vs {})",
                        anchor.uv_name, term.name, anchor.herm, term.herm
                    ));
                }
                // Check equivariance across EVERY declared UV generator in φ (defaulting omitted
                // charges to neutral +1), as well as any extra UV charges named by the anchor.
                let mut checked_uv = std::collections::BTreeSet::new();
                for uv_gen in hom.uv_generators.keys().chain(anchor.uv_charges.keys()) {
                    if !checked_uv.insert(uv_gen.clone()) {
                        continue;
                    }
                    let uv_charge = *anchor.uv_charges.get(uv_gen).unwrap_or(&1);
                    let Some(mapped) = hom.generator_images.get(uv_gen) else {
                        errors.push(format!(
                            "anchor `{}` uses UV symmetry `{uv_gen}` missing from homomorphism φ : {} -> {}",
                            anchor.uv_name, hom.uv_group, hom.ir_group
                        ));
                        continue;
                    };
                    let expected_ir_charge = match mapped {
                        None => 1i8,
                        Some(ir_gen) => {
                            if !hom.ir_generators.contains_key(ir_gen) {
                                errors.push(format!(
                                    "homomorphism φ maps UV generator `{uv_gen}` to undeclared IR generator `{ir_gen}` of `{}`",
                                    hom.ir_group
                                ));
                                continue;
                            }
                            *term.ir_charges.get(ir_gen).unwrap_or(&1)
                        }
                    };
                    if uv_charge != expected_ir_charge {
                        errors.push(format!(
                            "anchor `{}` -> `{}` breaks φ-equivariance on UV generator `{uv_gen}` (UV charge {uv_charge} != IR charge {expected_ir_charge} under φ({uv_gen}) = {:?})",
                            anchor.uv_name, term.name, mapped
                        ));
                    }
                }
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Attach numerical diagnostic evidence strictly as [`weyl_types::BudgetStanding::Diagnostic`],
    /// preserving the morphism's error grade (never clearing `EpiSource::ScalingLimit`).
    pub fn diagnostic_budget(
        &self,
        input_err: &Err,
        verified: bool,
        diagnostics: &[DiagnosticEvidence],
    ) -> (Err, Vec<weyl_types::BudgetEntry>) {
        let grade = self.error_contract(input_err, verified);
        let mut entries = grade.budget();
        for ev in diagnostics {
            entries.push(weyl_types::BudgetEntry {
                source: weyl_types::BudgetSource::Extrapolation,
                detail: format!("diagnostic fit: {}", ev.label),
                standing: weyl_types::BudgetStanding::Diagnostic(ev.residual),
            });
        }
        (grade, entries)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bond {
    pub source: usize,
    pub target: usize,
    pub shift: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatticeCell {
    pub vertex_labels: Vec<SmolStr>,
    pub edge_labels: Vec<SmolStr>,
    pub name: SmolStr,
    pub vectors: Vec<Vec<i32>>,
    pub positions: Vec<Vec<i32>>,
    pub vertices: usize,
    pub bonds: Vec<Bond>,
    pub faces: Vec<Vec<i32>>,
    pub hyperedges: Vec<Vec<usize>>,
    pub boundary: Vec<usize>,
    pub patch: Vec<i32>,
}

/// The outline of a finite cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClusterShape {
    Chain,
    Ring,
    Dimer,
    Trimer,
    Tetramer,
    /// A patch of a two-dimensional lattice.
    Patch,
    /// A patch periodic along its first direction.
    Cylinder,
    /// A patch periodic along both directions.
    Torus,
    /// A patch open along both directions.
    Strip,
}

impl ClusterShape {
    /// The number of sites the name itself fixes.
    pub fn named_sites(self) -> Option<i64> {
        match self {
            Self::Dimer => Some(2),
            Self::Trimer => Some(3),
            Self::Tetramer => Some(4),
            _ => None,
        }
    }
}

/// How far a lattice reaches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatticeGeometry {
    /// A lattice on a surface: `square lattice on a cylinder (circumference L, height W)`.
    Extended {
        surface: Option<LatticeSurface>,
        circumference: Option<Extent>,
        height: Option<Extent>,
        width: Option<Extent>,
        length: Option<Extent>,
        /// `(L by M)`.
        size: Option<(Extent, Extent)>,
    },
    /// A finite cluster: `open chain of 4 sites`, `periodic triangular cluster of 3×3 sites`.
    Cluster {
        /// `open` (`Some(false)`) or `periodic` (`Some(true)`), if written.
        periodic: Option<bool>,
        shape: ClusterShape,
        size: Option<(Extent, Option<Extent>)>,
        /// Whether the size counts unit cells rather than sites.
        in_cells: bool,
    },
}

/// `lattice constant a : length`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatticeConstant {
    pub name: SmolStr,
    pub strict: Option<weyl_types::StrictIndices>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatticeSpec {
    pub oriented: bool,
    /// The unit cell; a chain has none.
    pub cell: Option<Box<LatticeCell>>,
    pub geometry: LatticeGeometry,
    /// The primitive vectors of `with basis (a₁, a₂)`, if written.
    pub basis: Option<Vec<SmolStr>>,
    pub constant: Option<LatticeConstant>,
}

impl LatticeSpec {
    /// Whether the lattice may close on itself: anything not declared open, or declared
    /// periodic in some direction.
    pub fn may_close(&self) -> bool {
        match &self.geometry {
            LatticeGeometry::Extended { .. } => true,
            LatticeGeometry::Cluster {
                periodic, shape, ..
            } => {
                *periodic != Some(false)
                    || matches!(
                        shape,
                        ClusterShape::Ring | ClusterShape::Cylinder | ClusterShape::Torus
                    )
            }
        }
    }
}

impl std::fmt::Display for LatticeSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.oriented {
            write!(f, "oriented ")?;
        }
        match &self.geometry {
            LatticeGeometry::Extended {
                surface,
                circumference,
                height,
                width,
                length,
                size,
            } => {
                let cell = self.cell.as_ref().map_or("square", |c| c.name.as_str());
                write!(f, "{cell} lattice")?;
                match surface {
                    Some(LatticeSurface::Torus) => write!(f, " on a torus")?,
                    Some(LatticeSurface::Cylinder) => write!(f, " on a cylinder")?,
                    Some(LatticeSurface::Strip) => write!(f, " on a strip")?,
                    Some(LatticeSurface::Plane) => write!(f, " on a plane")?,
                    Some(LatticeSurface::HalfPlane) => write!(f, " on a half-plane")?,
                    None => {}
                }
                let mut params = Vec::new();
                if let Some(c) = circumference {
                    params.push(format!("circumference {c}"));
                }
                if let Some(h) = height {
                    params.push(format!("height {h}"));
                }
                if let Some(w) = width {
                    params.push(format!("width {w}"));
                }
                if let Some(l) = length {
                    params.push(format!("length {l}"));
                }
                if let Some((l, m)) = size {
                    params.push(format!("{l} by {m}"));
                }
                if let Some(constant) = &self.constant {
                    params.push(format!("lattice constant {}", constant.name));
                }
                if !params.is_empty() {
                    write!(f, " ({})", params.join(", "))?;
                }
            }
            LatticeGeometry::Cluster {
                periodic,
                shape,
                size,
                in_cells,
            } => {
                match periodic {
                    Some(true) => write!(f, "periodic ")?,
                    Some(false) => write!(f, "open ")?,
                    None => {}
                }
                if let Some(cell) = &self.cell {
                    write!(f, "{} ", cell.name)?;
                }
                let shape = match shape {
                    ClusterShape::Chain => "chain",
                    ClusterShape::Ring => "ring",
                    ClusterShape::Dimer => "dimer",
                    ClusterShape::Trimer => "trimer",
                    ClusterShape::Tetramer => "tetramer",
                    ClusterShape::Patch => "cluster",
                    ClusterShape::Cylinder => "cylinder",
                    ClusterShape::Torus => "torus",
                    ClusterShape::Strip => "strip",
                };
                write!(f, "{shape}")?;
                let unit = if *in_cells { "cells" } else { "sites" };
                match size {
                    Some((x, Some(y))) => write!(f, " of {x}×{y} {unit}")?,
                    Some((n, None)) => write!(f, " of {n} {unit}")?,
                    None => {}
                }
            }
        }
        if let Some(basis) = &self.basis {
            write!(f, " with basis ({})", basis.join(", "))?;
        }
        Ok(())
    }
}

/// `[z-spin conductivity,] response of J to F in ρ [, T-odd part]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseSpec {
    pub observable: SmolStr,
    pub field: SmolStr,
    pub state: SmolStr,
    pub part: weyl_types::ResponsePart,
}

impl std::fmt::Display for ResponseSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "response of {} to {} in {}",
            self.observable, self.field, self.state
        )?;
        match self.part {
            weyl_types::ResponsePart::TOdd => write!(f, ", T-odd part"),
            weyl_types::ResponsePart::TEven => write!(f, ", T-even part"),
            weyl_types::ResponsePart::Full => Ok(()),
        }
    }
}

/// One way to detect an anyon: an operator family and the value it takes on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Detector {
    pub family: SmolStr,
    /// The value as written (`−1`), if one is.
    pub value: Option<SmolStr>,
}

/// `e ↔ A_v = −1 or P_j = −1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Excitation {
    pub anyon: SmolStr,
    pub detectors: Vec<Detector>,
}

impl Excitation {
    /// The detectors as written: `A_v = −1 or P_j = −1`.
    pub fn detectors_text(&self) -> String {
        self.detectors
            .iter()
            .map(|d| match &d.value {
                Some(value) => format!("{} = {value}", d.family),
                None => d.family.to_string(),
            })
            .collect::<Vec<_>>()
            .join(" or ")
    }
}

/// `F[a, b, c, d, e, f] = r`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FSymbolEntry {
    pub labels: Vec<SmolStr>,
    pub value: Rational,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GivenIdentity {
    /// A carrier declared directly: a covariant object, a state, or a functional.
    Carrier(weyl_types::Ty),
    /// An operator known only by name (`O : operator`).
    Operator,
    /// A symmetry sector (`S : sector`).
    Sector,
    /// External correlator family of a lattice model or critical point.
    LatticeModel {
        family: Option<SmolStr>,
    },
    /// Response operands resolve after physical indices and operators are available.
    Response(ResponseSpec),
    /// A tensor quantity the selection rules speak about (`σ : conductivity in ρ`),
    /// by its physical name.
    TensorQuantity {
        label: SmolStr,
        state: Option<SmolStr>,
        part: weyl_types::ResponsePart,
    },
    /// A physical observable by its name (`J : electric current`).
    Observable {
        label: SmolStr,
    },
    Lattice(LatticeSpec),
    Boundary {
        host: SmolStr,
        termination: BoundaryTermination,
        dangling_edge_prefix: Option<SmolStr>,
        /// The cell index written on the dangling edges (`i` of `d_i`).
        dangling_cell_index: Option<SmolStr>,
        /// `at y = 0`: the coordinate and its value.
        position: Option<(Axis, Extent)>,
    },
    /// Fermion modes `c_i`, `c†_i` (`c : fermion on vertices(Λ)`).
    FermionField {
        on_sites: SiteSet,
    },
    /// Boson modes `a_i`, `a†_i` (`a : boson on vertices(Λ) [with max occupation N]`).
    BosonField {
        on_sites: SiteSet,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_occupation: Option<u16>,
    },
    /// Majorana modes `γ_i = γ†_i` (`γ : Majorana on vertices(Λ)`).
    MajoranaField {
        on_sites: SiteSet,
    },
    SpaceField {
        on_sites: SiteSet,
        space: weyl_syntax::ast::Space,
    },
    /// Spin-`S` operators `Sᵃ_i` (`a = x, y, z, +, −`) for `S ≥ 1`
    /// (`S : spin-1 on vertices(Λ)`); spin-½ fields are qubits.
    SpinField {
        on_sites: SiteSet,
        /// `2S`.
        two_s: u16,
        /// Physical identity of the field (axial, 𝒯-odd, 𝒫-even unless declared).
        identity: Option<weyl_types::StrictIndices>,
    },
    /// ℤ_N parafermions `χ_i`, `χ_j χ_k = ω χ_k χ_j` (`χ : ℤ_3 parafermion on vertices(Λ)`).
    ParafermionField {
        on_sites: SiteSet,
        n: u32,
    },
    QubitField {
        on_sites: SiteSet,
        /// Physical identity of the field (e.g. a spin: axial, 𝒯-odd, 𝒫-even), if declared.
        identity: Option<weyl_types::StrictIndices>,
    },
    /// A scalar or vector quantity with declared strict indices (`t : energy`).
    Physical {
        strict: weyl_types::StrictIndices,
        uncertainty: Option<Uncertainty>,
    },
    /// A symmetry group (`𝒢 : symmetry group with inversion, time reversal`).
    Symmetry(weyl_types::SymmetrySpec),
    /// A signature-registered strict index (`valley : strict index ℤ₂`): a superselection
    /// label that adds on multiplication and must match across addition.
    StrictIndex {
        kind: weyl_types::IndexKind,
    },
    /// A new base dimension (`Θ : base dimension`), extending `ℤᵏ`.
    BaseDimension {
        slot: usize,
    },
    PositiveInteger,
    Integer,
    RealNumber,
    SmallParameter(Option<SmolStr>),
    /// `topological order D(ℤ₂ × ℤ₂) with e ↔ A_v = −1`.
    TopoOrder {
        /// The factors of the gauge group written inside `D(…)`.
        group: Vec<SmolStr>,
        excitations: Vec<Excitation>,
    },
    /// `G : finite group`, or the instance `G : finite group = ℤ₂ × ℤ₂` by its factors.
    FiniteGroup {
        instance: Option<Vec<SmolStr>>,
    },
    /// `K : subgroup of G`.
    Subgroup {
        of: SmolStr,
    },
    /// `D : data from "gap.csv" with columns J, Δ ± σ`: measured values in a file beside
    /// the source, one row per line, the columns in the order written.
    Dataset {
        file: SmolStr,
        columns: Vec<DataColumn>,
    },
    /// `J_perp : omitted interaction "interchain coupling" at scale 1/5 on H`; without
    /// targets, left out of every result of the program.
    ModelOmission {
        description: Option<SmolStr>,
        scale: Option<Rational>,
        targets: Vec<SmolStr>,
    },
    /// `𝒞 : fusion category Fibonacci`, `Vec(G)`, with the declared F-symbols.
    FusionCategory {
        category: weyl_types::FusionCatRef,
        f_symbols: Vec<FSymbolEntry>,
    },
    /// `|g⟩ : basis of ℂ[G] on edges(Λ) for g ∈ G`.
    EdgeBasis {
        group: SmolStr,
        on_sites: SiteSet,
        index: Option<SmolStr>,
    },
    /// `q : Qudit<G> on edges(Λ)`.
    Qudit {
        group: SmolStr,
        on_sites: Option<SiteSet>,
    },
    /// `s : StringNet<𝒞> on edges(Λ)`.
    StringNet {
        category: SmolStr,
        on_sites: SiteSet,
    },
    /// `c : unknown coefficients of Ribbon(G)`.
    RibbonCoefficients {
        group: SmolStr,
        /// The product multiplies ribbons at their endpoints rather than at a fixed site.
        endpoint: bool,
    },
    /// A description that matches no production; it has been reported.
    Unrecognized,
}

impl Item {
    /// What a statement of this kind is called in a message.
    pub fn noun(&self) -> &'static str {
        match self {
            Self::Units(_) => "a `units` statement",
            Self::Given(_) => "a `given` declaration",
            Self::Define(_) => "a definition",
            Self::Claim(_) => "a claim",
            Self::Check(_) => "a `check` statement",
            Self::Require(_) => "a `require` statement",
            Self::Expand(_) => "an `expand` statement",
            Self::Solve(_) => "a `solve` statement",
            Self::Estimate(_) | Self::Infer(_) => "an `estimate` statement",
            Self::Compare(_) => "a `compare` statement",
            Self::Theorem(_) => "a theorem",
        }
    }
}

impl GivenIdentity {
    /// What a declaration of this kind is called in a message.
    pub fn noun(&self) -> &'static str {
        match self {
            Self::Carrier(_) => "a carrier",
            Self::Operator => "an operator",
            Self::Sector => "a sector",
            Self::LatticeModel { .. } => "a lattice model",
            Self::Response(_) => "a response",
            Self::TensorQuantity { .. } => "a tensor quantity",
            Self::Observable { .. } => "an observable",
            Self::Lattice(_) => "a lattice",
            Self::Boundary { .. } => "a boundary",
            Self::FermionField { .. } => "a fermion field",
            Self::BosonField { .. } => "a boson field",
            Self::MajoranaField { .. } => "a Majorana field",
            Self::SpaceField { .. } => "a finite local space",
            Self::SpinField { .. } => "a spin field",
            Self::ParafermionField { .. } => "a parafermion field",
            Self::QubitField { .. } => "a qubit field",
            Self::Physical { .. } => "a physical quantity",
            Self::Symmetry(_) => "a symmetry",
            Self::StrictIndex { .. } => "a strict index",
            Self::BaseDimension { .. } => "a base dimension",
            Self::PositiveInteger => "a positive integer",
            Self::Integer => "an integer",
            Self::RealNumber => "a real number",
            Self::SmallParameter(_) => "a small parameter",
            Self::TopoOrder { .. } => "a topological order",
            Self::FiniteGroup { .. } => "a finite group",
            Self::Subgroup { .. } => "a subgroup",
            Self::Dataset { .. } => "a data set",
            Self::ModelOmission { .. } => "a model assumption",
            Self::FusionCategory { .. } => "a fusion category",
            Self::EdgeBasis { .. } => "an edge basis",
            Self::Qudit { .. } => "a qudit space",
            Self::StringNet { .. } => "a string-net space",
            Self::RibbonCoefficients { .. } => "ribbon coefficients",
            Self::Unrecognized => "an unrecognized declaration",
        }
    }

    /// The gauge group of a topological order as one name: `ℤ₂×ℤ₂`.
    pub fn topo_group_name(group: &[SmolStr]) -> SmolStr {
        if group.is_empty() {
            SmolStr::new("G")
        } else {
            SmolStr::new(group.join("×"))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GivenDecl {
    pub names: Vec<SmolStr>,
    pub kind: Kind,
    pub identity: GivenIdentity,
}

/// `H³(G, U(1))`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CohomologyGroup {
    pub degree: i32,
    /// The factors of the group: `ℤ₂ × ℤ₂` is `[ℤ₂, ℤ₂]`.
    pub group: Vec<SmolStr>,
}

impl CohomologyGroup {
    /// The group as one name: `ℤ₂×ℤ₂`.
    pub fn group_name(&self) -> String {
        self.group.join("×")
    }
}

/// What a definition gives its names, as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DefinitionForm {
    Expression(Term),
    /// `projector onto holonomy(∂p) = 1`.
    Projector {
        onto: Term,
        value: Term,
    },
    /// `one-particle dispersion of H_eff`.
    Dispersion {
        of: SmolStr,
    },
    /// `one-particle weight of M in H_eff`, or the cross weight `… of M with N in H_eff`.
    Weight {
        observable: SmolStr,
        partner: Option<SmolStr>,
        of: SmolStr,
    },
    /// `structure factor of M in H_eff` or `structure factor of (M₁, M₂, …) in H_eff`.
    StructureFactor {
        observables: Vec<SmolStr>,
        of: SmolStr,
    },
    /// `project H to S_z = M` or `project H to no double occupancy`.
    Project {
        operator: SmolStr,
        constraint: ProjectionConstraint,
    },
    /// `dress D in H_eff`: carry `D` into `H_eff`'s canonical frame `e^S D e^{-S}`.
    Dress {
        observable: SmolStr,
        of: SmolStr,
    },
    /// `generator 1 of H³(G, U(1))`.
    Cocycle {
        /// `None` for the trivial class `0 of H³(G, U(1))`.
        generator: Option<SmolStr>,
        cohomology: CohomologyGroup,
    },
    /// `trivialization of ω on K`.
    Trivialization {
        cocycle: SmolStr,
        on: SmolStr,
    },
    /// `LUCircuit([H(0)]; [CNOT(0, 1)])`: the gates of each layer.
    Circuit {
        layers: Vec<Vec<Term>>,
    },
}

/// What stands between two operands of a construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Link {
    MapsTo,
    Comma,
}

/// How an operand is put together, as far as a high-level construction looks into it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperandShape {
    /// `gauge G in M`, `duality g ↦ g′, h ↦ h′`: the head word, and what separates the
    /// operands.
    Construction {
        head: SmolStr,
        links: Vec<Link>,
    },
    Paren,
    Signed {
        negative: bool,
    },
    /// `None` where the operator is not one of a term.
    Binary(Option<Operator>),
    Juxtaposed,
    Name,
    Sum,
    Other,
}

/// An expression of a definition or claim where it was written: its text, its place, and
/// the expressions written directly inside it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Operand {
    /// The text without the surrounding blanks and comments.
    pub text: String,
    pub span: Span,
    pub shape: OperandShape,
    pub parts: Vec<Operand>,
    /// The tokens written directly in it, in order.
    pub words: Vec<SmolStr>,
}

impl Operand {
    /// Whether a high-level construction is written here or inside.
    pub fn has_construction(&self) -> bool {
        self.contains(&|operand| matches!(operand.shape, OperandShape::Construction { .. }))
    }

    /// Whether this operand or one written inside it satisfies `found`.
    pub fn contains(&self, found: &impl Fn(&Operand) -> bool) -> bool {
        found(self) || self.parts.iter().any(|part| part.contains(found))
    }

    /// The operand inside redundant parentheses.
    pub fn unparenthesized(&self) -> &Operand {
        match (&self.shape, self.parts.as_slice()) {
            (OperandShape::Paren, [inner]) => inner.unparenthesized(),
            _ => self,
        }
    }
}

/// The first name and the expression of `A ≔ BODY`, where they were written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenDefinition {
    pub head: SmolStr,
    pub body: Operand,
}

/// `for v ∈ vertices(Λ)`, `for σ ∈ {↑, ↓}`: the index of a family and what it ranges over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyIndex {
    pub var: SmolStr,
    /// `None` for a set of labels.
    pub cells: Option<SiteSet>,
    pub labels: Vec<SmolStr>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefineDecl {
    pub name: SmolStr,
    pub index_param: Option<SmolStr>,
    pub domain: Option<DomainExpr>,
    pub is_function: bool,
    pub fn_params: Vec<SmolStr>,
    pub body: ExprId,
    /// The names defined, as written: `A_v^g`, `ω(k)`, or `A, O`.
    pub heads: Vec<Term>,
    pub form: DefinitionForm,
    pub family: Option<FamilyIndex>,
    /// `None` unless the body is an expression.
    pub written: Option<WrittenDefinition>,
}

/// One property of a property claim.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Property {
    Hermitian,
    AntiHermitian,
    Hamiltonian,
    Local,
    Exact,
    Unitary,
    Projector,
    GInjective,
    Allowed,
    Forbidden,
    /// `invariant under 𝒢`.
    InvariantUnder(SmolStr),
    /// `depth 2 unitary`.
    DepthUnitary(u32),
    /// A word that names no property.
    Unknown(SmolStr),
}

impl Property {
    /// The property a word names, in any capitalization.
    pub fn named(word: &str) -> Self {
        match word.to_lowercase().as_str() {
            "hermitian" => Self::Hermitian,
            "anti-hermitian" | "antihermitian" => Self::AntiHermitian,
            "hamiltonian" => Self::Hamiltonian,
            "local" => Self::Local,
            "exact" => Self::Exact,
            "unitary" => Self::Unitary,
            "projector" => Self::Projector,
            "g-injective" => Self::GInjective,
            "allowed" => Self::Allowed,
            "forbidden" => Self::Forbidden,
            _ => Self::Unknown(SmolStr::new(word)),
        }
    }
}

impl CohomologyGroup {
    /// `H³(G, U(1))` as written.
    pub fn written(&self) -> Term {
        let name = |text: &str| Term::Name(SmolStr::new(text));
        Term::Apply {
            head: Box::new(Term::Scripted {
                base: Box::new(name("H")),
                scripts: vec![Script::Sup(vec![Term::Number(SmolStr::new(
                    self.degree.to_string(),
                ))])],
            }),
            square: false,
            args: vec![
                name(&self.group_name()),
                Term::Apply {
                    head: Box::new(name("U")),
                    square: false,
                    args: vec![Term::Number(SmolStr::new("1"))],
                },
            ],
        }
    }
}

impl DefinitionForm {
    /// The right-hand side of the definition as written.
    pub fn written(&self) -> Term {
        let word = |text: &str| Term::Word(SmolStr::new(text));
        let name = |text: &SmolStr| Term::Name(text.clone());
        match self {
            Self::Expression(term) => term.clone(),
            Self::Projector { onto, value } => Term::Construction(vec![
                word("projector"),
                word("onto"),
                onto.clone(),
                word("="),
                value.clone(),
            ]),
            Self::Dispersion { of } => Term::Construction(vec![
                word("one-particle"),
                word("dispersion"),
                word("of"),
                name(of),
            ]),
            Self::Weight {
                observable,
                partner,
                of,
            } => {
                let mut parts = vec![
                    word("one-particle"),
                    word("weight"),
                    word("of"),
                    name(observable),
                ];
                if let Some(partner) = partner {
                    parts.extend([word("with"), name(partner)]);
                }
                parts.extend([word("in"), name(of)]);
                Term::Construction(parts)
            }
            Self::StructureFactor { observables, of } => {
                let mut parts = vec![word("structure"), word("factor"), word("of")];
                for obs in observables {
                    parts.push(name(obs));
                }
                parts.extend([word("in"), name(of)]);
                Term::Construction(parts)
            }
            Self::Project {
                operator,
                constraint,
            } => {
                let mut parts = vec![word("project"), name(operator), word("to")];
                match constraint {
                    ProjectionConstraint::NoDoubleOccupancy => {
                        parts.extend([word("no"), word("double"), word("occupancy")]);
                    }
                    ProjectionConstraint::SpinZ { two_m } => {
                        let rhs = if two_m % 2 == 0 {
                            format!("{}", two_m / 2)
                        } else {
                            format!("{two_m}/2")
                        };
                        parts.extend([word("Sᶻ"), word("="), Term::Number(SmolStr::new(rhs))]);
                    }
                    ProjectionConstraint::ParticleNumber { n } => {
                        parts.extend([
                            word("N"),
                            word("="),
                            Term::Number(SmolStr::new(n.to_string())),
                        ]);
                    }
                    ProjectionConstraint::Other {
                        operator: op,
                        value,
                    } => {
                        parts.extend([op.clone(), word("="), value.clone()]);
                    }
                }
                Term::Construction(parts)
            }
            Self::Dress { observable, of } => {
                Term::Construction(vec![word("dress"), name(observable), word("in"), name(of)])
            }
            Self::Cocycle {
                generator,
                cohomology,
            } => {
                let mut parts = match generator {
                    Some(index) => vec![word("generator"), Term::Number(index.clone())],
                    None => vec![Term::Number(SmolStr::new("0"))],
                };
                parts.extend([word("of"), cohomology.written()]);
                Term::Construction(parts)
            }
            Self::Trivialization { cocycle, on } => Term::Construction(vec![
                word("trivialization"),
                word("of"),
                name(cocycle),
                word("on"),
                name(on),
            ]),
            Self::Circuit { layers } => Term::Apply {
                head: Box::new(Term::Name(SmolStr::new("LUCircuit"))),
                square: false,
                args: layers
                    .iter()
                    .map(|gates| Term::Bracket {
                        args: gates.clone(),
                        anti: false,
                    })
                    .collect(),
            },
        }
    }
}

impl std::fmt::Display for Property {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hermitian => f.write_str("Hermitian"),
            Self::AntiHermitian => f.write_str("anti-Hermitian"),
            Self::Hamiltonian => f.write_str("Hamiltonian"),
            Self::Local => f.write_str("local"),
            Self::Exact => f.write_str("exact"),
            Self::Unitary => f.write_str("unitary"),
            Self::Projector => f.write_str("projector"),
            Self::GInjective => f.write_str("G-injective"),
            Self::Allowed => f.write_str("allowed"),
            Self::Forbidden => f.write_str("forbidden"),
            Self::InvariantUnder(group) => write!(f, "invariant under {group}"),
            Self::DepthUnitary(depth) => write!(f, "depth {depth} unitary"),
            Self::Unknown(word) => f.write_str(word),
        }
    }
}

/// Where a condensation is claimed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CondensationPlace {
    /// `at x = 0, κ₁ = 0 [in K]`.
    Point {
        point: Vec<(SmolStr, PointValue)>,
        within: Option<SmolStr>,
    },
    /// `at fixed point of K`.
    FixedPoint(SmolStr),
}

/// One clause of a claim. Expressions the Hamiltonian elaborator checks are held by
/// their `ExprId`; every other expression is held as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimKind {
    /// `A_v, B_p : Hermitian, local`.
    Property {
        targets: Vec<Term>,
        properties: Vec<Property>,
    },
    /// `LHS = RHS`, `LHS ≈ RHS`.
    Equation {
        lhs: Term,
        rhs: Term,
        approx: bool,
        /// `within 3σ`: the number of standard deviations the two sides may differ by.
        tolerance: Option<u32>,
        /// The two sides as elaborated expressions, once the claim is checked.
        exprs: Option<(ExprId, ExprId)>,
    },
    /// `σ_xx = σ_yy`: a linear relation among the components of a tensor, decided by
    /// the symmetry of the state it is taken in.
    Vanishing {
        lhs: Term,
        rhs: Term,
    },
    /// `ω ~ ω′`.
    Cohomologous {
        lhs: Term,
        rhs: Term,
    },
    /// `∂Λ condenses {1, e} at x = 0`.
    Condenses {
        boundary: Term,
        condensate: Term,
        lagrangian_of: Option<SmolStr>,
        place: Option<CondensationPlace>,
        under: Option<SmolStr>,
    },
    /// `H conserves N, Sᶻ`.
    Conserves {
        target: Term,
        charges: Vec<SmolStr>,
    },
    /// `all terms of H commute`.
    Commutation {
        of: SmolStr,
        under: Option<SmolStr>,
    },
    /// `dim ground space of H = 4`.
    GroundSpace {
        of: SmolStr,
        dimension: Term,
    },
    /// `dim ground space on a cylinder with boundaries K, K′ = …`.
    CylinderSpace {
        boundaries: [SmolStr; 2],
        dimension: Term,
        under: Option<SmolStr>,
    },
    /// `boundary K admissible for D^ω(ℤ₂)`.
    Admissibility {
        boundary: SmolStr,
        phase: Term,
    },
    /// `class of MPO(𝒞) in H³(G, U(1)) = [1]`.
    Class {
        of: Term,
        cohomology: CohomologyGroup,
        class: Vec<SmolStr>,
    },
    /// `cylinder degeneracy of A with boundaries K, K′ = 3`.
    Degeneracy {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    /// `double coset rank of A with boundaries K, K′ = 1`.
    CosetRank {
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        value: SmolStr,
    },
    Membership {
        state: SmolStr,
        set: SmolStr,
    },
    /// `PEPS(𝒞) is ground state of LevinWen(𝒞, Λ)`.
    GroundState {
        state: Term,
        of: Term,
    },
    /// `O[τ] pulls through A`.
    PullThrough {
        operator: Term,
        tensor: SmolStr,
    },
    /// `D(ℤ₂) ≁_LU D^ω(ℤ₂)`.
    Inequivalence {
        lhs: Term,
        rhs: Term,
    },
    /// `g ↦ A_v^g : representation of G`.
    Representation {
        element: SmolStr,
        family: Term,
        group: Vec<SmolStr>,
    },
    /// `Δ : B₁g [at M] of 4/mmm`.
    Irrep {
        target: Term,
        label: SmolStr,
        point: Option<Term>,
        group: SmolStr,
    },
    /// `Δ(k) = 0 on k_x = ± k_y`.
    Node {
        target: Term,
        value: Term,
        locus: Locus,
    },
}

impl std::fmt::Display for CondensationPlace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Point { point, within } => {
                let pinned: Vec<String> = point
                    .iter()
                    .map(|(name, value)| format!("{name} = {value}"))
                    .collect();
                write!(f, "at {}", pinned.join(", "))?;
                match within {
                    Some(phase) => write!(f, " in {phase}"),
                    None => Ok(()),
                }
            }
            Self::FixedPoint(of) => write!(f, "at fixed point of {of}"),
        }
    }
}

impl std::fmt::Display for ClaimKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let under = |f: &mut std::fmt::Formatter<'_>, under: &Option<SmolStr>| match under {
            Some(name) => write!(f, " under {name}"),
            None => Ok(()),
        };
        match self {
            Self::Property {
                targets,
                properties,
            } => write!(
                f,
                "{} : {}",
                join_displayed(targets),
                join_displayed(properties)
            ),
            Self::Equation {
                lhs,
                rhs,
                approx,
                tolerance,
                ..
            } => {
                write!(f, "{lhs} {} {rhs}", if *approx { "≈" } else { "=" })?;
                match tolerance {
                    Some(sigmas) => write!(f, " within {sigmas}σ"),
                    None => Ok(()),
                }
            }
            Self::Vanishing { lhs, rhs } => write!(f, "{lhs} = {rhs}"),
            Self::Cohomologous { lhs, rhs } => write!(f, "{lhs} ~ {rhs}"),
            Self::Condenses {
                boundary,
                condensate,
                lagrangian_of,
                place,
                under: hamiltonian,
            } => {
                write!(f, "{boundary} condenses {condensate}")?;
                if let Some(order) = lagrangian_of {
                    write!(f, " : Lagrangian algebra of {order}")?;
                }
                if let Some(place) = place {
                    write!(f, " {place}")?;
                }
                under(f, hamiltonian)
            }
            Self::Conserves { target, charges } => {
                write!(f, "{target} conserves {}", charges.join(" and "))
            }
            Self::Commutation {
                of,
                under: hamiltonian,
            } => {
                write!(f, "all terms of {of} commute")?;
                under(f, hamiltonian)
            }
            Self::GroundSpace { of, dimension } => {
                write!(f, "dim ground space of {of} = {dimension}")
            }
            Self::CylinderSpace {
                boundaries: [a, b],
                dimension,
                under: hamiltonian,
            } => {
                write!(
                    f,
                    "dim ground space on a cylinder with boundaries {a}, {b} = {dimension}"
                )?;
                under(f, hamiltonian)
            }
            Self::Admissibility { boundary, phase } => {
                write!(f, "boundary {boundary} admissible for {phase}")
            }
            Self::Class {
                of,
                cohomology,
                class,
            } => write!(
                f,
                "class of {of} in {} = [{}]",
                cohomology.written(),
                class.join(", ")
            ),
            Self::Degeneracy {
                tensor,
                boundaries: [a, b],
                value,
            } => write!(
                f,
                "cylinder degeneracy of {tensor} with boundaries {a}, {b} = {value}"
            ),
            Self::CosetRank {
                tensor,
                boundaries: [a, b],
                value,
            } => write!(
                f,
                "double coset rank of {tensor} with boundaries {a}, {b} = {value}"
            ),
            Self::Membership { state, set } => write!(f, "{state} ∈ {set}"),
            Self::GroundState { state, of } => write!(f, "{state} is ground state of {of}"),
            Self::PullThrough { operator, tensor } => {
                write!(f, "{operator} pulls through {tensor}")
            }
            Self::Inequivalence { lhs, rhs } => write!(f, "{lhs} ≁_LU {rhs}"),
            Self::Representation {
                element,
                family,
                group,
            } => write!(
                f,
                "{element} ↦ {family} : representation of {}",
                group.join(" × ")
            ),
            Self::Irrep {
                target,
                label,
                point,
                group,
            } => {
                write!(f, "{target} : {label}")?;
                if let Some(point) = point {
                    write!(f, " at {point}")?;
                }
                write!(f, " of {group}")
            }
            Self::Node {
                target,
                value,
                locus,
            } => write!(f, "{target} = {value} on {}", locus.text),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimDecl {
    pub clauses: Vec<ClaimKind>,
    /// The expressions the claim relates or qualifies, in the order written.
    pub operands: Vec<Operand>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckDecl {
    /// `for G = S₃, K ∈ subgroups(S₃)`: the instances the claims are checked on.
    pub instances: Vec<GroupBinding>,
}

/// What a bound group name ranges over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupRange {
    /// `G = S₃`.
    One(String),
    /// `G ∈ {ℤ₂, S₃}`.
    AnyOf(Vec<String>),
    /// `K ∈ subgroups(S₃)`.
    SubgroupsOf(String),
}

/// `G = S₃`, `G ∈ {ℤ₂, S₃}`, `K ∈ subgroups(S₃)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupBinding {
    pub name: SmolStr,
    pub range: GroupRange,
}

impl GroupBinding {
    /// The finite groups `group` is bound to, in the order written; `None` when the
    /// binding is of another name or of subgroups.
    pub fn groups_of(&self, group: &str) -> Option<&[String]> {
        if self.name != group {
            return None;
        }
        match &self.range {
            GroupRange::One(name) => Some(std::slice::from_ref(name)),
            GroupRange::AnyOf(names) => Some(names),
            GroupRange::SubgroupsOf(_) => None,
        }
    }
}

impl std::fmt::Display for GroupBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.range {
            GroupRange::One(name) => write!(f, "{} = {name}", self.name),
            GroupRange::AnyOf(names) => write!(f, "{} ∈ {{{}}}", self.name, names.join(", ")),
            GroupRange::SubgroupsOf(name) => write!(f, "{} ∈ subgroups({name})", self.name),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequireDecl {
    pub kind: RequireKind,
}

/// The two gate forms of `require`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequireKind {
    Known {
        target: SmolStr,
        trunc: Trunc,
    },
    /// `require uncertainty of x_c < 10⁻³ [otherwise …]`: a runtime threshold gate.
    Uncertainty {
        target: SmolStr,
        /// For a Cartesian component `F_x`: the vector `F` and the axis, counted from 0.
        component: Option<(SmolStr, u8)>,
        threshold: Threshold,
        otherwise: Option<Fallback>,
    },
}

/// `2.5 × 10⁻⁴ eV/atom`: the exact value `mantissa · 10^exponent`, in `unit` when one is
/// written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Threshold {
    pub mantissa: Rational,
    pub exponent: i32,
    pub unit: Option<SmolStr>,
}

impl Threshold {
    pub fn value(&self) -> f64 {
        self.mantissa.to_f64() * 10f64.powi(self.exponent)
    }
}

impl std::fmt::Display for Threshold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.exponent, self.mantissa == Rational::one()) {
            (0, _) => write!(f, "{}", self.mantissa)?,
            (e, true) => write!(f, "10^{e}")?,
            (e, false) => write!(f, "{} × 10^{e}", self.mantissa)?,
        }
        match &self.unit {
            Some(unit) => write!(f, " {unit}"),
            None => Ok(()),
        }
    }
}

impl std::fmt::Display for RequireKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Known { target, trunc } => write!(f, "{target} known to {trunc}"),
            Self::Uncertainty {
                target,
                threshold,
                otherwise,
                ..
            } => {
                write!(f, "uncertainty of {target} < {threshold}")?;
                match otherwise {
                    Some(fallback) => write!(f, " otherwise {fallback}"),
                    None => Ok(()),
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpansionSector {
    ConservedPlus(Vec<SmolStr>),
    Named(SmolStr),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandDecl {
    #[serde(default)]
    pub start_order: Option<u32>,
    pub name: SmolStr,
    pub method: ExpansionMethod,
    pub target: ExprId,
    pub around: ExprId,
    pub primary_trunc: Trunc,
    pub zeroed: Vec<SmolStr>,
    pub point: Vec<(SmolStr, Rational)>,
    pub integers: std::collections::BTreeMap<SmolStr, i64>,
    pub alt_trunc: Option<Trunc>,
    pub sector: Option<ExpansionSector>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveDecl {
    pub unknown: SmolStr,
    pub equations: Vec<Equation>,
    pub modulo: Option<ModuloDecl>,
    /// `for G = S₃`: the finite groups to solve on.
    pub instances: Vec<GroupBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstimateDecl {
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    pub method: EstimateMethod,
    pub var: SmolStr,
    /// `at J = 1, κ₁ = 1/100`: the integer parameters selecting a computed table and the
    /// exact values of the small parameters fixed in it, as written. Empty for an estimate
    /// from the Stage A series itself.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<(SmolStr, PointValue)>,
}

/// The value a parameter is fixed at in an `at` clause: an exact number, or `∞` for the
/// exact limit of a positive-integer parameter of `H₀`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointValue {
    Exact(weyl_num::Rational),
    Infinity,
}

impl PointValue {
    pub fn exact(&self) -> Option<&weyl_num::Rational> {
        match self {
            PointValue::Exact(v) => Some(v),
            PointValue::Infinity => None,
        }
    }
}

impl std::fmt::Display for PointValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PointValue::Exact(v) => write!(f, "{v}"),
            PointValue::Infinity => write!(f, "∞"),
        }
    }
}

impl EstimateDecl {
    /// `J = 1, κ₁ = 1/100`, or `None` without an `at` clause.
    pub fn point_label(&self) -> Option<String> {
        (!self.at.is_empty()).then(|| estimate_point_label(&self.at))
    }

    /// The names the estimate binds: `x_c`, or `x_c @ J = 1, κ₁ = 1/100` at a point.
    pub fn qualified_targets(&self) -> Vec<SmolStr> {
        match self.point_label() {
            None => self.targets.clone(),
            Some(label) => self
                .targets
                .iter()
                .map(|t| SmolStr::new(format!("{t} @ {label}")))
                .collect(),
        }
    }
}

/// `J = 1, κ₁ = 1/100`: the written `at` clause with canonical exact values. Estimates
/// taken at a point are named `x_c @ J = 1, κ₁ = 1/100`.
pub fn estimate_point_label(at: &[(SmolStr, PointValue)]) -> String {
    at.iter()
        .map(|(n, v)| format!("{n} = {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `estimate (J, h) from Δ with gap of D at g = 1/2 within 2σ by least squares`: the
/// values of the parameters `J`, `h` of the prediction `Δ` at which it fits a measured
/// column best.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferDecl {
    #[serde(default)]
    pub backend: Option<(String, u64, u64)>,
    #[serde(default)]
    pub offset: bool,
    pub targets: Vec<SmolStr>,
    pub source: SmolStr,
    /// The total order the prediction is truncated at; the whole series when absent.
    pub order: Option<u32>,
    pub column: SmolStr,
    pub dataset: SmolStr,
    /// Parameters fixed for every row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<(SmolStr, PointValue)>,
    /// Parameters taken from earlier least-squares estimates on other data.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub estimated: Vec<Estimated>,
    /// The number of standard deviations of the interval and of the test of the fit.
    pub sigmas: u32,
}

impl InferDecl {
    /// `gap of D`, or `gap of D through order 4` for a prediction truncated as written.
    pub fn label(&self) -> String {
        match self.order {
            Some(order) => format!("{} of {} through order {order}", self.column, self.dataset),
            None => format!("{} of {}", self.column, self.dataset),
        }
    }

    /// The names the inference binds: `J @ gap of D`.
    pub fn qualified_targets(&self) -> Vec<SmolStr> {
        let label = self.label();
        self.targets
            .iter()
            .map(|t| SmolStr::new(format!("{t} @ {label}")))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareDecl {
    pub target: SmolStr,
    pub order: Option<u32>,
    pub reference: Reference,
}

/// What a `compare` statement compares with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reference {
    ExactSpectrum,
    ExactDiagonalization(Diagonalization),
    /// The free-fermion solution, with these auxiliary small parameters at zero.
    FreeFermions {
        zero_couplings: Vec<SmolStr>,
    },
    /// A method named in words, which no oracle implements.
    Method {
        name: String,
        at: Vec<(SmolStr, PointValue)>,
    },
    /// A column of a declared data set, with the parameters no column gives fixed by `at`
    /// and agreement judged at `sigmas` standard deviations. With a `rival` the data weigh
    /// the target against it instead of testing the target alone.
    Data {
        column: SmolStr,
        dataset: SmolStr,
        at: Vec<(SmolStr, PointValue)>,
        sigmas: u32,
        rival: Option<Rival>,
        extra: Vec<Rival>,
        /// The parameters taken from estimates made earlier in the program.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        estimated: Vec<Estimated>,
    },
}

/// `J estimated with E of K`: a parameter of a prediction set to an estimate, which
/// brings its uncertainty with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Estimated {
    pub parameter: SmolStr,
    /// The name the estimate is bound to: `J @ E of K`.
    pub estimate: SmolStr,
}

/// `against Δ' through order 4`: the second prediction of a comparison of two.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rival {
    pub target: SmolStr,
    pub order: Option<u32>,
}

/// `exact diagonalization at t = 1/20 on L = 12, W = 2 by vacuum sector (…) …`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagonalization {
    pub at: Vec<(SmolStr, PointValue)>,
    pub sizes: Vec<(SmolStr, u32)>,
    pub sectors: Vec<ComparedSector>,
    pub precision: Option<Arithmetic>,
}

/// A sector a comparison is made in, as the statement states it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparedSector {
    /// The one-particle sector, rather than the vacuum sector.
    pub particle: bool,
    /// Each stated momentum; `None` for a bare `k`, every momentum.
    pub momenta: Vec<Option<SectorValue>>,
    /// The symmetries the sector fixes, with the stated eigenvalues.
    pub symmetries: Vec<(SmolStr, SectorValue)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SectorValue {
    Pi,
    Exact(Rational),
}

impl std::fmt::Display for SectorValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pi => f.write_str("π"),
            Self::Exact(value) => write!(f, "{value}"),
        }
    }
}

impl std::fmt::Display for Reference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let at = |f: &mut std::fmt::Formatter<'_>, at: &[(SmolStr, PointValue)]| {
            if at.is_empty() {
                Ok(())
            } else {
                write!(f, " at {}", estimate_point_label(at))
            }
        };
        match self {
            Self::ExactSpectrum => f.write_str("exact spectrum"),
            Self::ExactDiagonalization(ed) => {
                f.write_str("exact diagonalization")?;
                at(f, &ed.at)?;
                if !ed.sizes.is_empty() {
                    let sizes: Vec<_> =
                        ed.sizes.iter().map(|(n, v)| format!("{n} = {v}")).collect();
                    write!(f, " on {}", sizes.join(", "))?;
                }
                Ok(())
            }
            Self::FreeFermions { zero_couplings } => {
                f.write_str("free fermions")?;
                if !zero_couplings.is_empty() {
                    write!(f, " at {} = 0", zero_couplings.join(" = "))?;
                }
                Ok(())
            }
            Self::Method { name, at: point } => {
                f.write_str(name)?;
                at(f, point)
            }
            Self::Data {
                column,
                dataset,
                at: point,
                sigmas,
                rival: _,
                extra: _,
                estimated,
            } => {
                write!(f, "{column} of {dataset}")?;
                at(f, point)?;
                for (index, e) in estimated.iter().enumerate() {
                    let (parameter, source) = e
                        .estimate
                        .split_once(" @ ")
                        .unwrap_or((e.parameter.as_str(), e.estimate.as_str()));
                    let lead = if index == 0 { " using" } else { "," };
                    write!(f, "{lead} {parameter} estimated with {source}")?;
                }
                write!(f, " within {sigmas}σ")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TheoremDecl {
    pub name: Option<SmolStr>,
    pub params: Vec<TheoremParam>,
    /// The definitions and claims, in the order written: a claim sees the definitions
    /// before it.
    pub steps: Vec<TheoremStep>,
    pub proof: Option<ProofSource>,
    /// `falsify on G ∈ {S₃, D₄}`.
    pub falsify: Option<GroupBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TheoremStep {
    /// `define A ≔ …`.
    Define(SmolStr, Term),
    Claim(TheoremClaim),
}

impl TheoremDecl {
    pub fn claims(&self) -> impl Iterator<Item = &TheoremClaim> {
        self.steps.iter().filter_map(|step| match step {
            TheoremStep::Claim(claim) => Some(claim),
            TheoremStep::Define(..) => None,
        })
    }
}

/// How a theorem is to be established.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProofSource {
    /// `prove automatically [within 2 h]`, the budget in minutes.
    Automatic { minutes: Option<u32> },
    /// `by axiom cite("…")`.
    Axiom { cite: String },
    /// `by lean "path/Proof.lean"`.
    Lean { path: String },
}

/// Symbolic site/index expression (kept symbolic in HIR).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SiteExpr {
    Var(SmolStr),
    Indexed {
        prefix: SmolStr,
        var: SmolStr,
        delta: i32,
    },
    Raw(SmolStr),
}

impl SiteExpr {
    pub fn display_str(&self) -> String {
        match self {
            Self::Var(v) => v.to_string(),
            Self::Indexed { prefix, var, delta } => {
                if *delta == 0 {
                    format!("{prefix}_{var}")
                } else if *delta > 0 {
                    format!("{prefix}_{{{var}+{delta}}}")
                } else {
                    format!("{prefix}_{{{var}{delta}}}")
                }
            }
            Self::Raw(s) => s.to_string(),
        }
    }
}

/// Symbolic summation / product domain expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomainExpr {
    Vertices(SmolStr),
    Edges(SmolStr),
    Plaquettes(SmolStr),
    Cells(SmolStr),
    IncidentEdges {
        vertex: SmolStr,
    },
    BoundaryEdges {
        plaquette: SmolStr,
    },
    /// `Σ_{⟨i,j⟩}`: the nearest-neighbour bonds of a finite cluster, each once, with the
    /// binder at one end and `partner` at the other.
    Bonds {
        partner: SmolStr,
    },
    /// `Σ_{i ∈ sites(Λ)}`: every site of the lattice.
    Sites(SmolStr),
    /// `Σ_{i ∈ {1, 3, 4}}`: the sites listed.
    Listed(Vec<i64>),
    /// `Σ_{i ∈ {1..4}}`, `Σ_{i ∈ {1..=4}}`: the sites from `start` up to `end`.
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
    },
    Named(SmolStr),
}

impl std::fmt::Display for DomainExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vertices(host) => write!(f, "vertices({host})"),
            Self::Edges(host) => write!(f, "edges({host})"),
            Self::Plaquettes(host) => write!(f, "plaquettes({host})"),
            Self::Cells(host) => write!(f, "cells({host})"),
            Self::IncidentEdges { vertex } => write!(f, "∋ {vertex}"),
            Self::BoundaryEdges { plaquette } => write!(f, "∂{plaquette}"),
            Self::Bonds { partner } => write!(f, "⟨·, {partner}⟩"),
            Self::Sites(host) => write!(f, "sites({host})"),
            Self::Listed(sites) => {
                let sites: Vec<String> = sites.iter().map(i64::to_string).collect();
                write!(f, "{{{}}}", sites.join(", "))
            }
            Self::Range {
                start,
                end,
                inclusive,
            } => write!(f, "{{{start}..{}{end}}}", if *inclusive { "=" } else { "" }),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// Component index for a generator (e.g. Pauli `X`, `Y`, `Z`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompIdx {
    Pauli(PauliAxis),
    Named(SmolStr),
}

impl std::fmt::Display for CompIdx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pauli(ax) => write!(f, "{ax}"),
            Self::Named(s) => write!(f, "{s}"),
        }
    }
}

/// Scalar expression used in [`Expr::Scale`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarExpr {
    Int(i64),
    Var(SmolStr),
    Neg(Box<ScalarExpr>),
    ImagUnit,
    Expr(ExprId),
}

/// Physical expression AST in HIR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Expr {
    Sum {
        binder: SmolStr,
        domain: DomainExpr,
        body: ExprId,
    },
    Prod {
        binder: SmolStr,
        domain: DomainExpr,
        body: ExprId,
    },
    Mul(ExprId, ExprId),
    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Div(ExprId, ExprId),
    Neg(ExprId),
    Scale(ScalarExpr, ExprId),
    Comm {
        lhs: ExprId,
        rhs: ExprId,
        anti: bool,
    },
    Adjoint(ExprId),
    Act {
        sym: SmolStr,
        on: ExprId,
    },
    Gen {
        generator: SmolStr,
        comp: CompIdx,
        site: SiteExpr,
    },
    Ref {
        item: Option<ItemId>,
        name: SmolStr,
        indices: SmallVec<[SiteExpr; 2]>,
    },
    Call {
        callee: SmolStr,
        args: SmallVec<[ExprId; 2]>,
    },
    Pow {
        base: ExprId,
        exp: i32,
    },
    Braket {
        bra: Option<SmolStr>,
        op: Option<ExprId>,
        ket: Option<SmolStr>,
    },
    Number(i64),
    ScalarRef(SmolStr),
    State(StateExpr),
    Morphism(TheoryMorphism),
    /// An expression the Hamiltonian elaborator gives no meaning, as written.
    Written(Term),
}

#[derive(Clone, Copy)]
pub struct Declarations<'a> {
    pub items: &'a Arena<Item>,
    pub spans: &'a FxHashMap<ItemId, Span>,
}
impl<'a> Declarations<'a> {
    /// Every item in source order, with the span of its statement.
    pub fn statements(self) -> impl Iterator<Item = (&'a Item, Span)> + 'a {
        self.items_in_order().map(|(_, item, span)| (item, span))
    }

    /// [`Self::statements`] with the id of each.
    pub fn items_in_order(self) -> impl Iterator<Item = (ItemId, &'a Item, Span)> + 'a {
        let spans = self.spans;
        self.items
            .iter()
            .filter_map(move |(id, item)| Some((id, item, spans.get(&id).copied()?)))
    }

    /// The `given` declarations in source order, each with the span of its statement.
    pub fn givens(self) -> impl Iterator<Item = (&'a GivenDecl, Span)> + 'a {
        self.items_in_order()
            .filter_map(|(_, item, span)| match item {
                Item::Given(decl) => Some((decl, span)),
                _ => None,
            })
    }
}
/// One high-level construction of the source and what it expands to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Construct {
    /// Name it is bound to, or the statement it appears in.
    pub name: SmolStr,
    /// `gauge`, `boundary`, `dual`, `stack`, `couple`, `condense`, `integrate`, `paramagnet`.
    pub kind: SmolStr,
    /// The construction as written.
    pub source: String,
    /// The core terms it stands for.
    pub expansion: String,
    pub span: Span,
}

/// `D(ℤ₂)`, `D(ℤ₂ × ℤ₄)`: the quantum double of a finite abelian group.
pub fn parse_double(text: &str) -> Option<AbelianTheory> {
    let compact: String = text.split_whitespace().collect();
    let inner = compact.strip_prefix("D(")?.strip_suffix(')')?;
    use weyl_types::TopoTheory;
    let double = weyl_types::AbelianTopoTheory::from_declaration(inner)?;
    Some(AbelianTheory::from_theory(compact, &double))
}

pub fn cohomology_group(cohomology: &ast::statement::Cohomology) -> CohomologyGroup {
    CohomologyGroup {
        degree: cohomology.degree,
        group: cohomology.group.factors.clone(),
    }
}

pub fn definition_form(body: &ast::statement::DefinitionBody) -> DefinitionForm {
    use ast::statement::DefinitionBody;
    match body {
        DefinitionBody::Expression(written) => DefinitionForm::Expression(written.term.clone()),
        DefinitionBody::Projector { onto, value } => DefinitionForm::Projector {
            onto: onto.term.clone(),
            value: value.term.clone(),
        },
        DefinitionBody::Dispersion { of } => DefinitionForm::Dispersion { of: of.clone() },
        DefinitionBody::Weight {
            observable,
            partner,
            of,
        } => DefinitionForm::Weight {
            observable: observable.clone(),
            partner: partner.clone(),
            of: of.clone(),
        },
        DefinitionBody::StructureFactor { observables, of } => DefinitionForm::StructureFactor {
            observables: observables.clone(),
            of: of.clone(),
        },
        DefinitionBody::Project {
            operator,
            constraint,
        } => DefinitionForm::Project {
            operator: operator.clone(),
            constraint: constraint.clone(),
        },
        DefinitionBody::Dress { observable, of } => DefinitionForm::Dress {
            observable: observable.clone(),
            of: of.clone(),
        },
        DefinitionBody::Cocycle {
            generator,
            cohomology,
        } => DefinitionForm::Cocycle {
            generator: generator.clone(),
            cohomology: cohomology_group(cohomology),
        },
        DefinitionBody::Trivialization { cocycle, on } => DefinitionForm::Trivialization {
            cocycle: cocycle.clone(),
            on: on.clone(),
        },
        DefinitionBody::Circuit { layers } => DefinitionForm::Circuit {
            layers: layers.clone(),
        },
    }
}

pub fn family_index(binding: &ast::IndexBinding) -> FamilyIndex {
    match &binding.domain {
        ast::IndexDomain::Sites(set) => FamilyIndex {
            var: binding.var.clone(),
            cells: Some(set.clone()),
            labels: Vec::new(),
        },
        ast::IndexDomain::Labels(labels) => FamilyIndex {
            var: binding.var.clone(),
            cells: None,
            labels: labels.clone(),
        },
    }
}
pub fn join_displayed<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(T::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
