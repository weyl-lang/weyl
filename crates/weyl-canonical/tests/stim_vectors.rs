//! The Pauli and stabilizer algebra against Stim-generated reference data.
//!
//! `tests/data/stim_vectors.json` holds products of signed Pauli strings and stabilizer
//! generating sets computed by Stim (`tools/gen_stim_vectors.py`). Every one of them must
//! come out the same here: the product's string and phase, commutation, the rank of a
//! generating set, which generators are products of which, and with what sign.

use serde_json::Value;
use weyl_canonical::symplectic::{SymplecticVec, f2_gaussian_elimination};
use weyl_canonical::{PauliAxis, Phase};

const VECTORS: &str = include_str!("data/stim_vectors.json");

/// A string in Stim's notation: a sign `+`, `-`, `+i` or `-i`, then `_XYZ` per qubit.
fn parse(text: &str) -> SymplecticVec {
    let (phase, body) = if let Some(rest) = text.strip_prefix("+i") {
        (Phase::I, rest)
    } else if let Some(rest) = text.strip_prefix("-i") {
        (Phase::MinusI, rest)
    } else if let Some(rest) = text.strip_prefix('-') {
        (Phase::MinusOne, rest)
    } else {
        (Phase::One, text.strip_prefix('+').unwrap_or(text))
    };
    let n = body.chars().count();
    let mut out = SymplecticVec::identity(n);
    for (site, c) in body.chars().enumerate() {
        let axis = match c {
            '_' | 'I' => continue,
            'X' => PauliAxis::X,
            'Y' => PauliAxis::Y,
            'Z' => PauliAxis::Z,
            other => panic!("unexpected `{other}` in {text}"),
        };
        // Hermitian single-site factors on different sites: the product is the string.
        out = out.mul(&SymplecticVec::single(n, site, axis).unwrap());
    }
    out.with_phase(phase)
}

fn vectors() -> Value {
    let data: Value = serde_json::from_str(VECTORS).unwrap();
    assert!(data["stim_version"].is_string());
    data
}

#[test]
fn products_and_commutation_agree_with_stim() {
    let data = vectors();
    let products = data["products"].as_array().unwrap();
    assert!(products.len() >= 200);
    let mut phases_seen = [false; 4];
    let mut word_boundaries = 0;
    for case in products {
        let text = |key: &str| case[key].as_str().unwrap();
        let (a, b, expected) = (parse(text("a")), parse(text("b")), parse(text("product")));
        let product = a.mul(&b);
        assert_eq!(product, expected, "{} · {}", text("a"), text("b"));
        assert_eq!(
            a.commutes_with(&b),
            case["commute"].as_bool().unwrap(),
            "{case}"
        );
        // The same through the canonical word representation.
        let (pa, wa) = a.to_phased_pauli_word();
        let (pb, wb) = b.to_phased_pauli_word();
        let (pw, word) = wa.mul_word(&wb);
        let total =
            Phase::from_quarter_turns(pa.quarter_turns() + pb.quarter_turns() + pw.quarter_turns());
        assert_eq!(
            (total, word.clone()),
            expected.to_phased_pauli_word(),
            "{case}"
        );
        assert_eq!(wa.commutes_with(&wb), case["commute"].as_bool().unwrap());
        // P† P = 1.
        assert!(a.adjoint().mul(&a).is_identity());
        phases_seen[product.phase.quarter_turns() as usize] = true;
        word_boundaries += usize::from(a.n_qubits() > 64);
    }
    assert_eq!(
        phases_seen, [true; 4],
        "every phase occurs among the products"
    );
    assert!(
        word_boundaries >= 90,
        "registers beyond one machine word are covered"
    );
}

#[test]
fn stabilizer_eliminations_agree_with_stim() {
    let data = vectors();
    let groups = data["groups"].as_array().unwrap();
    let (mut consistent, mut inconsistent) = (0, 0);
    for group in groups {
        let generators: Vec<SymplecticVec> = group["generators"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| parse(g.as_str().unwrap()))
            .collect();
        let rank = group["rank"].as_u64().unwrap() as usize;
        let n = group["n"].as_u64().unwrap() as usize;
        let elimination = f2_gaussian_elimination(&generators).unwrap();
        assert_eq!(elimination.rank(), rank);
        assert_eq!(elimination.logical_qubits(), n - rank);
        // The Clifford outputs come first and are independent: they are the basis.
        assert_eq!(
            elimination.independent_indices,
            (0..rank).collect::<Vec<_>>()
        );
        let dependent = group["dependent"].as_array().unwrap();
        assert_eq!(elimination.redundant_relations().count(), dependent.len());
        for d in dependent {
            let index = d["index"].as_u64().unwrap() as usize;
            let relation = &elimination.relations[index];
            assert_eq!(relation.generator_index, index);
            assert!(!relation.is_independent());
            let subset: Vec<usize> = d["subset"]
                .as_array()
                .unwrap()
                .iter()
                .map(|j| j.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(
                relation.active_stabilizers().collect::<Vec<_>>(),
                subset,
                "{d}"
            );
            assert_eq!(relation.sign_flip, d["sign_flip"].as_bool().unwrap(), "{d}");
        }
        let expected = group["consistent"].as_bool().unwrap();
        assert_eq!(elimination.is_consistent_all_plus_one(), expected);
        if expected {
            consistent += 1;
        } else {
            inconsistent += 1;
        }
    }
    assert!(
        consistent >= 6 && inconsistent >= 6,
        "{consistent} / {inconsistent}"
    );
}
