use super::*;
use crate::condensation::{ModularCategory, ModularOrigin};
use std::collections::BTreeSet;

#[test]
fn complete_automorphism_lists_and_exact_caps() {
    for (g, count) in [
        (FinGroup::symmetric(3), 6),
        (FinGroup::dihedral(4), 8),
        (FinGroup::quaternion(), 24),
        (FinGroup::alternating(4), 24),
    ] {
        let maps = automorphisms(&g, count, |_, _, _, _| true).found().unwrap();
        assert_eq!(maps.len(), count);
        assert_eq!(maps.iter().collect::<BTreeSet<_>>().len(), count);
        for f in maps {
            assert_eq!(f.iter().collect::<BTreeSet<_>>().len(), g.order as usize);
            for a in 0..g.order {
                for b in 0..g.order {
                    assert_eq!(
                        f[g.multiply(a, b) as usize],
                        g.multiply(f[a as usize], f[b as usize])
                    );
                }
            }
        }
        assert_eq!(
            automorphisms(&g, count - 1, |_, _, _, _| true),
            Search::Skipped(SkipReason::AutomorphismLimit(count - 1))
        );
        assert_eq!(
            automorphisms(&g, 1, |a, b, x, y| a == b && x == y),
            Search::Found(vec![(0..g.order).collect()])
        );
        assert_eq!(automorphisms(&g, 1, |_, _, _, _| false), Search::Exhausted);
    }
}

#[test]
fn s3_gauge_duality_and_complete_stabilizer_conflicts() {
    let category = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[3]).unwrap();
    let ModularOrigin::Twisted(d) = &category.origin else {
        unreachable!()
    };
    let roots: Vec<_> = (0..d.n).map(|k| Cyclotomic::root(d.n, k.into())).collect();
    let mono = monomial::induce(d, &roots).unwrap().unwrap();
    let matrix = Matrix::induce(d).unwrap();
    let id: Vec<_> = (0..d.n_anyons()).collect();
    let two = d
        .anyons
        .iter()
        .position(|a| a.class == 0 && a.dim == 2)
        .unwrap();
    let flux = id
        .iter()
        .copied()
        .find(|&i| d.anyons[i].class != 0 && d.anyons[i].dim == 2 && category.t[i].is_one())
        .unwrap();
    let sign = id
        .iter()
        .copied()
        .find(|&i| i != 0 && d.anyons[i].class == 0 && d.anyons[i].dim == 1)
        .unwrap();
    let mut exchange = id.clone();
    exchange.swap(two, flux);
    let mut bad = id.clone();
    bad.swap(sign, two);
    let gauge = GaugeSearch::new(d).unwrap();
    let identity: Vec<_> = (0..d.group.order).collect();
    assert!(matches!(
        matrix.gauge_action(d, &id, &identity, &[0; 36], 2),
        Search::Skipped(SkipReason::RootExtensionUnsupported { step: 2 })
    ));
    assert!(matches!(gauge.find(&mono, &id), Ok(Search::Found(_))));
    assert!(matches!(gauge.find(&matrix, &id), Ok(Search::Found(_))));
    assert!(matches!(
        gauge.find(&mono, &exchange),
        Ok(Search::Exhausted)
    ));
    assert!(matches!(refusal(d, &mono, &id), Search::Exhausted));
    assert!(matches!(refusal(d, &matrix, &exchange), Search::Exhausted));
    let conflicts = refusal(d, &mono, &bad).found().unwrap().conflicts;
    assert_eq!(conflicts.len(), 36);
    assert!(
        conflicts
            .iter()
            .any(|c| matches!(c, Conflict::Trace { .. }))
    );
    assert_eq!(
        conflicts,
        refusal(d, &matrix, &bad).found().unwrap().conflicts
    );
    let mono_results = dualities(d, &mono, &[&exchange, &bad]).unwrap();
    assert!(matches!(
        &mono_results[..],
        [Search::Found(_), Search::Exhausted]
    ));
    // Swapping the sign and standard charges changes the electric vector.
    // The nontrivial kernel has order 3, so the second step is 3 * |S3|.
    let results = dualities(d, &matrix, &[&exchange, &bad]).unwrap();
    assert!(matches!(
        &results[..],
        [
            Search::Found(_),
            Search::Skipped(SkipReason::RootExtensionUnsupported { step: 18 })
        ]
    ));
}
