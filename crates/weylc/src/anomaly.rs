//! Lean-checked anomaly transport across a symmetry homomorphism.

use weyl_group::FinGroup;
use weyl_hir::AnomalyPullback;
use weyl_symtft::anomaly::Pullback;

/// Return the pullback only after kernel verification. The physical premise
/// and its grade are independent of the cohomology calculation.
pub fn evaluate_anomaly_pullback(
    uv_group: &FinGroup,
    ir_group: &FinGroup,
    hom: &[u32],
    ir_class: &[u32],
    degree: usize,
    emergent_in_ir: bool,
    premise_grade: weyl_types::Err,
) -> Result<AnomalyPullback, String> {
    let p = Pullback::compute(
        uv_group,
        ir_group,
        hom,
        ir_class,
        degree,
        emergent_in_ir,
        premise_grade,
    )?;
    weyl_lean::anomaly::check(
        &p.uv,
        &p.ir,
        hom,
        &p.result.ir_class,
        &p.result.uv_pullback_class,
        &p.pulled,
    )?;
    Ok(p.result)
}
