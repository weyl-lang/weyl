//! What a [`FusionCat`] stands for.

use smol_str::SmolStr;
use weyl_core::MpoLoop;
use weyl_group::FinGroup;
use weyl_topo::{
    FusionData, GroupCohomology, NCocycle, fusion::ascii_label, string_net::StringNet,
};
use weyl_types::FusionCat;

pub(super) fn group(name: &str) -> Result<FinGroup, String> {
    FinGroup::named(name).ok_or_else(|| format!("unknown group {name}"))
}

/// The representation categories with built-in symbols.
fn is_rep_s3(name: &str) -> bool {
    weyl_group::canonical_group_name(name) == "S3"
}

/// The exact fusion data of a category.
pub fn fusion_data(category: &FusionCat) -> Result<FusionData, String> {
    let (name, twisted) = match category {
        FusionCat::Fibonacci => return Ok(FusionData::fibonacci()),
        FusionCat::Ising => return Ok(FusionData::ising()),
        FusionCat::Semion => return Ok(FusionData::semion()),
        FusionCat::Rep(name) if is_rep_s3(name) => return Ok(FusionData::rep_s3()),
        FusionCat::Rep(name) => return Err(format!("unsupported Rep({name}) fusion category")),
        FusionCat::Vec(name) => (name, false),
        FusionCat::TwistedVec(name) => (name, true),
    };
    let g = group(name)?;
    let omega = if twisted {
        GroupCohomology::compute(&g, 3)?.generator(0)?
    } else {
        NCocycle::trivial(g.order, 3)
    };
    FusionData::vec_group_twisted(&g, &omega).map_err(|e| e.to_string())
}

/// The Levin–Wen string net of a category. Fibonacci, Ising and `Rep(S₃)` carry explicit
/// diagonal vertex metrics so their plaquette projectors are Hermitian in exact arithmetic.
pub fn string_net(category: &FusionCat) -> Result<StringNet, String> {
    match category {
        FusionCat::Fibonacci => Ok(StringNet::fibonacci()),
        FusionCat::Ising => Ok(StringNet::ising()),
        FusionCat::Rep(name) if is_rep_s3(name) => Ok(StringNet::rep_s3()),
        FusionCat::Vec(name) => Ok(StringNet::pointed(&group(name)?)),
        other => StringNet::new(fusion_data(other)?),
    }
}

/// The closed MPO symmetry loops `O_a`, one for every simple object: `O_a† = O_{a*}`, and
/// `O_a` is unitary iff `d_a = 1`.
pub fn mpo_loops(category: &FusionCat) -> Result<Vec<MpoLoop>, String> {
    if let FusionCat::Vec(name) | FusionCat::TwistedVec(name) = category {
        let g = group(name)?;
        return Ok((0..g.order)
            .map(|a| MpoLoop {
                name: match a {
                    0 => SmolStr::new("O_1"),
                    _ if g.order == 2 => SmolStr::new("O_g"),
                    _ => SmolStr::new(format!("O_g{a}")),
                },
                simple_index: a as usize,
                hermitian: g.inverse(a) == a,
                unitary: true,
            })
            .collect());
    }
    let data = fusion_data(category)?;
    let dims = data.quantum_dimensions()?;
    Ok(dims
        .iter()
        .enumerate()
        .map(|(a, dim)| MpoLoop {
            name: SmolStr::new(format!("O_{}", ascii_label(&data.names[a]))),
            simple_index: a,
            hermitian: data.dual(a) == a,
            unitary: dim.is_one(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_come_from_the_category_and_not_from_a_table() {
        let names = |cat: &FusionCat| -> Vec<(String, bool, bool)> {
            mpo_loops(cat)
                .unwrap()
                .into_iter()
                .map(|l| (l.name.to_string(), l.hermitian, l.unitary))
                .collect()
        };
        let of = |head: &str, group: Option<&str>| FusionCat::from_spelling(head, group).unwrap();
        assert_eq!(
            names(&of("Rep", Some("S3"))),
            [
                ("O_1".into(), true, true),
                ("O_eps".into(), true, true),
                ("O_sigma".into(), true, false)
            ]
        );
        assert_eq!(names(&of("Vec", Some("Z2")))[1], ("O_g".into(), true, true));
        let z4 = names(&of("Vec", Some("Z4")));
        assert_eq!(z4.len(), 4);
        assert_eq!(z4[1], ("O_g1".into(), false, true));
        assert_eq!(z4[2], ("O_g2".into(), true, true));
        assert_eq!(names(&of("Vec", Some("S3"))).len(), 6);
    }
}
