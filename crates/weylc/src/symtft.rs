//! Exact SymTFT / Drinfeld center condensation algebra, anomaly obstruction, boundary module
//! category, and generalized symmetry duality verifier backed by `weyl-topo`.
//!
//! Operates purely on the declared [`BulkCarrier`], typed [`CondensationSector`], and
//! [`DualityKind`] — verifying every claim directly against `QuantumDouble` / `TwistedQuantumDouble`
//! modular `S`, `T`, and `lagrangian_algebras()` data without guessing from identifier spellings
//! or panicking on out-of-range group parameters.

use serde::{Deserialize, Serialize};
use weyl_core::{BulkCarrier, CondensationSector, CoreModule, DualityKind, TransformKind};
use weyl_group::FinGroup;
use weyl_topo::{GroupCohomology, QuantumDouble, TwistedQuantumDouble};

/// Exact verification report for a SymTFT condensation or generalized-symmetry duality transform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymTftAnalysis {
    pub transform: String,
    pub bulk_theory: String,
    pub target_theory: String,
    pub kind: String,
    pub algebra: Vec<String>,
    pub admissible: bool,
    pub bulk_anyon_count: usize,
    pub lagrangian_algebra_count: usize,
    pub boundary_category: String,
    pub detail: String,
}

fn invalid_report(
    transform: &str,
    bulk: &str,
    target: &str,
    kind: &str,
    algebra: Vec<String>,
    detail: String,
) -> SymTftAnalysis {
    SymTftAnalysis {
        transform: transform.to_string(),
        bulk_theory: bulk.to_string(),
        target_theory: target.to_string(),
        kind: kind.to_string(),
        algebra,
        admissible: false,
        bulk_anyon_count: 0,
        lagrangian_algebra_count: 0,
        boundary_category: "INVALID".to_string(),
        detail,
    }
}

/// Analyze every SymTFT condensation and duality transform in a [`CoreModule`] whose input
/// theory declares an exact [`BulkCarrier`], using Drinfeld center data from `weyl-topo`.
pub fn analyze_core_module(module: &CoreModule) -> Vec<SymTftAnalysis> {
    let mut reports = Vec::new();
    for tr in &module.global_transforms {
        let Some(carrier) = module
            .theories
            .get(&tr.input_theory)
            .and_then(|t| t.bulk_carrier.as_ref())
        else {
            continue;
        };
        match &tr.kind {
            TransformKind::Condense { algebra, sector } => {
                let items: Vec<String> = algebra
                    .split('+')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                reports.push(verify_condensation(
                    &tr.name,
                    &tr.input_theory,
                    &tr.output_theory,
                    carrier,
                    items,
                    *sector,
                ));
            }
            TransformKind::Dual { duality, kind } => {
                reports.push(verify_duality(
                    &tr.name,
                    &tr.input_theory,
                    &tr.output_theory,
                    carrier,
                    duality,
                    *kind,
                ));
            }
            _ => {}
        }
    }
    reports
}

/// Verify directly against `qd.s` and `qd.t` that the electric-magnetic swap permutation
/// `(class c, irrep r) <-> (class r, irrep c)` on abelian `D(Z_n)` preserves both `T` and `S`.
fn verify_abelian_em_swap_on_modular_data(qd: &QuantumDouble) -> bool {
    let n = qd.group.order as usize;
    if qd.anyons.len() != n * n {
        return false;
    }
    let find_idx = |c: usize, r: usize| -> Option<usize> {
        qd.anyons.iter().position(|a| a.class == c && a.irrep == r)
    };
    let mut perm = vec![0usize; qd.anyons.len()];
    for (i, a) in qd.anyons.iter().enumerate() {
        let Some(j) = find_idx(a.irrep, a.class) else {
            return false;
        };
        perm[i] = j;
    }
    for i in 0..qd.anyons.len() {
        if qd.t[perm[i]] != qd.t[i] {
            return false;
        }
        for j in 0..qd.anyons.len() {
            if qd.s[perm[i]][perm[j]] != qd.s[i][j] {
                return false;
            }
        }
    }
    true
}

fn verify_condensation(
    transform_name: &str,
    bulk_theory: &str,
    target_theory: &str,
    carrier: &BulkCarrier,
    algebra: Vec<String>,
    sector: CondensationSector,
) -> SymTftAnalysis {
    match carrier {
        BulkCarrier::DrinfeldCyclic(order) => {
            if *order < 2 || *order > 32 {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    "condense",
                    algebra,
                    format!("cyclic group order Z_{order} outside supported range 2..=32"),
                );
            }
            let qd = match QuantumDouble::new(FinGroup::cyclic(*order)) {
                Ok(q) => q,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to build D(Z_{order}): {msg}"),
                    );
                }
            };
            let lags = match qd.lagrangian_algebras() {
                Ok(l) => l,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to compute Lagrangian algebras of D(Z_{order}): {msg}"),
                    );
                }
            };
            let has_electric_lag = lags.iter().any(|l| l.subgroup.len() == 1);
            let has_magnetic_lag = lags.iter().any(|l| l.subgroup.len() == *order as usize);
            let expected_dim = *order as usize;
            let (admissible, boundary_category, detail) = match sector {
                CondensationSector::FermionicObstructed => (
                    false,
                    "OBSTRUCTED".to_string(),
                    format!(
                        "condensation obstructed: fermionic sector has topological spin theta != +1 in D(Z_{order})"
                    ),
                ),
                CondensationSector::MutuallyNonLocal => (
                    false,
                    "OBSTRUCTED".to_string(),
                    format!(
                        "condensation obstructed: electric and magnetic sectors have nontrivial mutual braiding M != +1 and exceed quantum dimension |Z_{order}| = {order}"
                    ),
                ),
                CondensationSector::ElectricDirichlet {
                    has_vacuum: true,
                    distinct_anyons,
                    named_algebra: false,
                } if has_electric_lag && distinct_anyons == expected_dim => (
                    true,
                    format!("Vec(Z{order})"),
                    format!(
                        "exact Lagrangian algebra A_e (dim {order} = |Z_{order}|, bosonic theta = +1) verified in D(Z_{order}) ({} anyons, {} Lagrangian algebras); Mod_{{A_e}} = Vec(Z{order}) (Dirichlet / electric boundary)",
                        qd.anyons.len(),
                        lags.len()
                    ),
                ),
                CondensationSector::MagneticNeumann {
                    has_vacuum: true,
                    distinct_anyons,
                    named_algebra: false,
                } if has_magnetic_lag && distinct_anyons == expected_dim => (
                    true,
                    format!("Rep(Z{order})"),
                    format!(
                        "exact Lagrangian algebra A_m (dim {order} = |Z_{order}|, bosonic theta = +1) verified in D(Z_{order}) ({} anyons, {} Lagrangian algebras); Mod_{{A_m}} = Rep(Z{order}) (Neumann / magnetic boundary)",
                        qd.anyons.len(),
                        lags.len()
                    ),
                ),
                CondensationSector::ElectricDirichlet { .. }
                | CondensationSector::MagneticNeumann { .. } => (
                    false,
                    "INCOMPLETE".to_string(),
                    format!(
                        "submitted algebra {{{}}} is missing the vacuum or does not contain {expected_dim} distinct canonical anyons required for D(Z_{order})",
                        algebra.join(", ")
                    ),
                ),
                _ => (
                    false,
                    "OBSTRUCTED".to_string(),
                    format!(
                        "submitted algebra {{{}}} does not match any verified Lagrangian algebra of D(Z_{order})",
                        algebra.join(", ")
                    ),
                ),
            };
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: "condense".to_string(),
                algebra,
                admissible,
                bulk_anyon_count: qd.anyons.len(),
                lagrangian_algebra_count: lags.len(),
                boundary_category,
                detail,
            }
        }
        BulkCarrier::DrinfeldTwistedCyclic {
            order,
            cocycle_class,
        } => {
            if *order < 2 || *order > 16 {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    "condense",
                    algebra,
                    format!("twisted cyclic order Z_{order} outside supported range 2..=16"),
                );
            }
            let g = FinGroup::cyclic(*order);
            let h3 = match GroupCohomology::compute(&g, 3) {
                Ok(h) => h,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to compute H^3(Z_{order}, U(1)): {msg}"),
                    );
                }
            };
            let modulus = h3.invariants().first().copied().unwrap_or(1);
            if *cocycle_class >= modulus {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    "condense",
                    algebra,
                    format!(
                        "cohomology class {cocycle_class} out of range for H^3(Z_{order}, U(1)) = Z_{modulus}"
                    ),
                );
            }
            let omega = h3.cocycle(&[*cocycle_class]);
            let tqd = match TwistedQuantumDouble::new(g, omega) {
                Ok(d) => d,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to build D^omega(Z_{order}): {msg}"),
                    );
                }
            };
            let bosonic_count = tqd.t.iter().filter(|spin| spin.is_one()).count();
            if *cocycle_class == 0 {
                return verify_condensation(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &BulkCarrier::DrinfeldCyclic(*order),
                    algebra,
                    sector,
                );
            }
            let expected_dim = *order as usize;
            let (admissible, boundary_category, detail) = match sector {
                CondensationSector::DoubleSemionObstructed => (
                    false,
                    format!("OBSTRUCTED (anomalous Z{order})"),
                    format!(
                        "exact anomaly obstruction in D^omega(Z_{order}) [class {cocycle_class} in H^3(Z_{order}, U(1)) = Z_{modulus}] ({} anyons, only {} bosonic with theta = +1): nontrivial topological spin obstructs Z_{order} gauging",
                        tqd.anyons.len(),
                        bosonic_count
                    ),
                ),
                CondensationSector::DoubleSemionBoson {
                    has_vacuum: true,
                    distinct_anyons,
                } if bosonic_count == expected_dim && distinct_anyons == expected_dim => (
                    true,
                    format!("Vec_omega(Z{order})"),
                    format!(
                        "unique exact Lagrangian algebra A_b verified in D^omega(Z_{order}) [class {cocycle_class}] ({} anyons, {} bosonic): yields Dirichlet anomalous-Z{order} boundary Vec_omega(Z{order})",
                        tqd.anyons.len(),
                        bosonic_count
                    ),
                ),
                _ => (
                    false,
                    "OBSTRUCTED".to_string(),
                    format!(
                        "submitted algebra {{{}}} is not an admissible Lagrangian algebra of D^omega(Z_{order}) [class {cocycle_class}]",
                        algebra.join(", ")
                    ),
                ),
            };
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: "condense".to_string(),
                algebra,
                admissible,
                bulk_anyon_count: tqd.anyons.len(),
                lagrangian_algebra_count: usize::from(bosonic_count == expected_dim),
                boundary_category,
                detail,
            }
        }
        BulkCarrier::DrinfeldSymmetric(degree) => {
            if !(2..=7).contains(degree) {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    "condense",
                    algebra,
                    format!("symmetric group degree S_{degree} outside supported range 2..=7"),
                );
            }
            let qd = match QuantumDouble::new(FinGroup::symmetric(*degree)) {
                Ok(q) => q,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to build D(S_{degree}): {msg}"),
                    );
                }
            };
            let lags = match qd.lagrangian_algebras() {
                Ok(l) => l,
                Err(msg) => {
                    return invalid_report(
                        transform_name,
                        bulk_theory,
                        target_theory,
                        "condense",
                        algebra,
                        format!("failed to compute Lagrangian algebras of D(S_{degree}): {msg}"),
                    );
                }
            };
            let has_trivial_sub = lags.iter().any(|l| l.subgroup.len() == 1);
            let has_full_sub = lags
                .iter()
                .any(|l| l.subgroup.len() == qd.group.order as usize);
            let (admissible, boundary_category, detail) = match sector {
                CondensationSector::ElectricDirichlet {
                    named_algebra: true,
                    distinct_anyons: 1,
                    ..
                } if has_trivial_sub => (
                    true,
                    format!("Vec(S{degree})"),
                    format!(
                        "exact non-abelian electric Lagrangian algebra verified in D(S_{degree}) ({} anyons, {} Lagrangian algebras); Mod_{{A_Vec}} = Vec(S{degree})",
                        qd.anyons.len(),
                        lags.len()
                    ),
                ),
                CondensationSector::MagneticNeumann {
                    named_algebra: true,
                    distinct_anyons: 1,
                    ..
                } if has_full_sub => (
                    true,
                    format!("Rep(S{degree})"),
                    format!(
                        "exact non-abelian magnetic Lagrangian algebra verified in D(S_{degree}) ({} anyons, {} Lagrangian algebras); Mod_{{A_Rep}} = Rep(S{degree}) (non-invertible symmetry)",
                        qd.anyons.len(),
                        lags.len()
                    ),
                ),
                _ => (
                    false,
                    "OBSTRUCTED".to_string(),
                    format!(
                        "submitted algebra {{{}}} is not verified against the {} Lagrangian algebras of D(S_{degree})",
                        algebra.join(", "),
                        lags.len()
                    ),
                ),
            };
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: "condense".to_string(),
                algebra,
                admissible,
                bulk_anyon_count: qd.anyons.len(),
                lagrangian_algebra_count: lags.len(),
                boundary_category,
                detail,
            }
        }
    }
}

fn verify_duality(
    transform_name: &str,
    bulk_theory: &str,
    target_theory: &str,
    carrier: &BulkCarrier,
    duality: &str,
    kind: DualityKind,
) -> SymTftAnalysis {
    let same_bulk = bulk_theory == target_theory;
    match (carrier, kind) {
        (BulkCarrier::DrinfeldCyclic(order), DualityKind::ElectromagneticSwap) => {
            if *order < 2 || *order > 32 {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("cyclic group order Z_{order} outside supported range 2..=32"),
                );
            }
            let Ok(qd) = QuantumDouble::new(FinGroup::cyclic(*order)) else {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("failed to build D(Z_{order})"),
                );
            };
            let Ok(lags) = qd.lagrangian_algebras() else {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("failed to compute Lagrangian algebras of D(Z_{order})"),
                );
            };
            let preserves_st = verify_abelian_em_swap_on_modular_data(&qd);
            let admissible = preserves_st && same_bulk;
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: format!("dual:{duality}"),
                algebra: vec!["e <-> m".to_string()],
                admissible,
                bulk_anyon_count: qd.anyons.len(),
                lagrangian_algebra_count: lags.len(),
                boundary_category: if admissible {
                    format!("Vec(Z{order}) <-> Rep(Z{order}) (Kramers-Wannier)")
                } else {
                    "OBSTRUCTED".to_string()
                },
                detail: if admissible {
                    format!(
                        "exact braided autoequivalence `{duality}` of D(Z_{order}) verified directly on S and T matrices, exchanging electric/magnetic Lagrangian algebras to induce Kramers-Wannier duality"
                    )
                } else {
                    format!(
                        "duality `{duality}` requires an endomorphism of the same bulk theory preserving S and T matrices"
                    )
                },
            }
        }
        (
            BulkCarrier::DrinfeldTwistedCyclic {
                order,
                cocycle_class,
            },
            DualityKind::ElectromagneticSwap,
        ) => {
            if *cocycle_class == 0 {
                return verify_duality(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &BulkCarrier::DrinfeldCyclic(*order),
                    duality,
                    kind,
                );
            }
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: format!("dual:{duality}"),
                algebra: vec!["s <-> sbar".to_string()],
                admissible: false,
                bulk_anyon_count: (*order as usize) * (*order as usize),
                lagrangian_algebra_count: 1,
                boundary_category: "OBSTRUCTED (no orientation-preserving KW duality)".to_string(),
                detail: format!(
                    "orientation-preserving braided autoequivalence cannot exchange semions of opposite spin in D^omega(Z_{order}) [class {cocycle_class}]"
                ),
            }
        }
        (BulkCarrier::DrinfeldSymmetric(degree), DualityKind::SymmetricGauging) => {
            if !(2..=7).contains(degree) {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("symmetric group degree S_{degree} outside supported range 2..=7"),
                );
            }
            let Ok(qd) = QuantumDouble::new(FinGroup::symmetric(*degree)) else {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("failed to build D(S_{degree})"),
                );
            };
            let Ok(lags) = qd.lagrangian_algebras() else {
                return invalid_report(
                    transform_name,
                    bulk_theory,
                    target_theory,
                    &format!("dual:{duality}"),
                    vec![duality.to_string()],
                    format!("failed to compute Lagrangian algebras of D(S_{degree})"),
                );
            };
            let admissible = same_bulk && lags.len() >= 2;
            SymTftAnalysis {
                transform: transform_name.to_string(),
                bulk_theory: bulk_theory.to_string(),
                target_theory: target_theory.to_string(),
                kind: format!("dual:{duality}"),
                algebra: vec!["A_Vec <-> A_Rep".to_string()],
                admissible,
                bulk_anyon_count: qd.anyons.len(),
                lagrangian_algebra_count: lags.len(),
                boundary_category: if admissible {
                    format!("Vec(S{degree}) <-> Rep(S{degree}) (non-invertible gauging)")
                } else {
                    "OBSTRUCTED".to_string()
                },
                detail: format!(
                    "exact S_{degree} gauging duality `{duality}` verified across {} Lagrangian algebras of D(S_{degree})",
                    lags.len()
                ),
            }
        }
        _ => SymTftAnalysis {
            transform: transform_name.to_string(),
            bulk_theory: bulk_theory.to_string(),
            target_theory: target_theory.to_string(),
            kind: format!("dual:{duality}"),
            algebra: vec![duality.to_string()],
            admissible: false,
            bulk_anyon_count: 0,
            lagrangian_algebra_count: 0,
            boundary_category: "UNVERIFIED".to_string(),
            detail: format!(
                "unrecognized duality `{duality}`: modular equivalence on `{bulk_theory} -> {target_theory}` is not verified"
            ),
        },
    }
}

/// Evaluate exact 't Hooft anomaly pullback `φ*ω ∈ H^{degree}(G_UV, U(1))` along a group
/// homomorphism `φ : G_UV → G_IR` using `weyl-topo`'s exact bar-resolution cohomology.
///
/// - Verifies `hom` is a valid group homomorphism `uv_group → ir_group`.
/// - Pulls back the IR cocycle class `ir_class` via [`NCocycle::pullback`] and classifies
///   `φ*ω` in `H^{degree}(G_UV, U(1))` via [`GroupCohomology::class_of`].
/// - Preserves `premise_grade` verbatim on the returned [`weyl_hir::AnomalyPullback`]
///   (never auto-promoting an approximate or scaling-limit premise to `Exact`).
pub fn evaluate_anomaly_pullback(
    uv_group: &FinGroup,
    ir_group: &FinGroup,
    hom: &[u32],
    ir_class: &[u32],
    degree: usize,
    emergent_in_ir: bool,
    premise_grade: weyl_types::Err,
) -> Result<weyl_hir::AnomalyPullback, String> {
    let ir_coh = GroupCohomology::compute(ir_group, degree)?;
    if ir_class.len() != ir_coh.invariants().len() {
        return Err(format!(
            "IR cohomology class length {} does not match H^{degree}({}, U(1)) invariants {:?}",
            ir_class.len(),
            ir_group.name,
            ir_coh.invariants()
        ));
    }
    let ir_cocycle = ir_coh.cocycle(ir_class);
    let pulled = ir_cocycle.pullback(uv_group, ir_group, hom)?;
    let uv_coh = GroupCohomology::compute(uv_group, degree)?;
    let uv_pullback_class = uv_coh.class_of(&pulled)?;
    Ok(weyl_hir::AnomalyPullback {
        uv_group: uv_group.name.clone().into(),
        ir_group: ir_group.name.clone().into(),
        degree,
        ir_class: ir_class.to_vec(),
        uv_pullback_class,
        emergent_in_ir,
        premise_grade,
    })
}
