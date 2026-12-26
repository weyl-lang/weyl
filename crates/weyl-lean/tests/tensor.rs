use weyl_group::FinGroup;
use weyl_lean::{lean::LeanProject, tensor::Obligations};
use weyl_topo::{FusionData, GroupCohomology, StringNetPeps, condensation::ModularCategory};

#[test]
fn kernel_rejects_wrong_mpo_entries_rank_and_indistinguishable_phases() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let g = FinGroup::cyclic(2);
    let h3 = GroupCohomology::compute(&g, 3).unwrap();
    let omega = h3.generator(0).unwrap();
    let data = FusionData::vec_group_twisted(&g, &omega).unwrap();
    let mut peps = StringNetPeps::from_fusion(data).unwrap();
    let extracted = peps.extract_three_cocycle().unwrap();
    let mut good = Obligations::default();
    good.associator(&peps, &h3, &extracted, &[1]).unwrap();
    good.boundary(&g, &[0, 1], &[0, 1], true, 2);
    good.verify().unwrap();

    // Keep both the cocycle and the class witness intact. Only change the
    // physical MPO entry, forcing the associator reconstruction to disagree.
    let x = peps.mpos[1]
        .entries
        .get_mut(&vec![1, 1, 1, 1, 0, 0])
        .unwrap();
    *x = weyl_num::Cyclotomic::one(x.order());
    let mut bad = Obligations::default();
    bad.associator(&peps, &h3, &extracted, &[1]).unwrap();
    rejects(&bad);

    // The full cylinder has two sectors, its trivial holonomy block only one.
    let mut cosets = Obligations::default();
    cosets.boundary(&g, &[0, 1], &[0, 1], false, 1);
    cosets.verify().unwrap();
    let mut bad = Obligations::default();
    bad.boundary(&g, &[0, 1], &[0, 1], false, 2);
    rejects(&bad);

    let phase = ModularCategory::from_quantum_double(g).unwrap();
    let mut bad = Obligations::default();
    bad.separate(&phase, &phase).unwrap();
    rejects(&bad);
}

fn rejects(claims: &Obligations) {
    let reason = claims.verify().unwrap_err();
    assert!(reason.contains("decide"), "{reason}");
}
