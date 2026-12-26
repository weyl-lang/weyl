//! Pullback of 't Hooft anomaly classes.

use weyl_group::FinGroup;
use weyl_sir::hir::AnomalyPullback;
use weyl_topo::{GroupCohomology, NCocycle};

/// Retain the exact tables used to compute the class for a downstream checker.
pub struct Pullback {
    pub uv: GroupCohomology,
    pub ir: GroupCohomology,
    pub pulled: NCocycle,
    pub result: AnomalyPullback,
}

impl Pullback {
    pub fn compute(
        uv_group: &FinGroup,
        ir_group: &FinGroup,
        hom: &[u32],
        ir_class: &[u32],
        degree: usize,
        emergent_in_ir: bool,
        premise_grade: weyl_types::Err,
    ) -> Result<Self, String> {
        let ir = GroupCohomology::compute(ir_group, degree)?;
        if ir_class.len() != ir.invariants().len() {
            return Err(format!(
                "IR cohomology class length {} does not match H^{degree}({}, U(1)) invariants {:?}",
                ir_class.len(),
                ir_group.name,
                ir.invariants()
            ));
        }
        let pulled = ir.cocycle(ir_class).pullback(uv_group, ir_group, hom)?;
        let uv = GroupCohomology::compute(uv_group, degree)?;
        let result = AnomalyPullback {
            uv_group: uv_group.name.clone().into(),
            ir_group: ir_group.name.clone().into(),
            degree,
            ir_class: ir_class.to_vec(),
            uv_pullback_class: uv.class_of(&pulled)?,
            emergent_in_ir,
            premise_grade,
        };
        Ok(Self {
            uv,
            ir,
            pulled,
            result,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_types::Err;

    #[test]
    fn symmetry_extension_preserves_cochain_data_and_trivializes_the_class() {
        let z2 = FinGroup::cyclic(2);
        let z4 = FinGroup::cyclic(4);
        let compute = |hom: &[u32]| Pullback::compute(&z4, &z2, hom, &[1], 3, false, Err::exact());
        let p = compute(&[0, 1, 0, 1]).unwrap();
        assert!(p.pulled.values.iter().any(|&x| x != 0));
        assert_eq!(p.result.uv_pullback_class, [0]);
        assert!(!p.result.obstructs_uv_gapped_unique_gs());
        assert!(compute(&[0, 1, 1, 1]).is_err());
    }
}
