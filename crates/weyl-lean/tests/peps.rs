use weyl_group::FinGroup;
use weyl_lean::{fusion::Contractions, lean::LeanProject};
use weyl_num::Cyclotomic;
use weyl_topo::{FusionData, GInjectivePeps, StringNetPeps};

#[test]
fn kernel_rejects_corrupt_generated_peps_data() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut p = StringNetPeps::from_fusion(FusionData::fibonacci()).unwrap();
    let mut g = GInjectivePeps::new(FinGroup::cyclic(2));
    let mut cert = Contractions::default();
    cert.pulling(&p, &p.mpos[1]).unwrap();
    cert.injective(&g);
    cert.verify().unwrap();

    // Corrupt a generated family member itself so it follows the trusted
    // construction path, bypassing the diagnostic for a user-supplied MPO.
    p.mpos[1] = p.mpos[1].scale(&Cyclotomic::from_i64(p.data.n, 2));
    let mut bad_mpo = Contractions::default();
    bad_mpo.pulling(&p, &p.mpos[1]).unwrap();
    let error = bad_mpo.verify().unwrap_err();
    assert!(error.contains("is false"), "{error}");

    // A zero map still satisfies AP = A. The second equation AᵀA = |G|P
    // is needed to detect the missing injection on the invariant space.
    g.a.entries.clear();
    let mut bad_injection = Contractions::default();
    bad_injection.injective(&g);
    let error = bad_injection.verify().unwrap_err();
    assert!(error.contains("is false"), "{error}");
}
