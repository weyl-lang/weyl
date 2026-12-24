//! Stabilizer selection rules exported as instances of the Lean theorem.
//!
//! Tests that need Lean run only where the pinned project is built; elsewhere they say so
//! and pass vacuously.

use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_group::stabilizer::{DeltaQRule, HamiltonianTerm, StabilizerState};
use weyl_lean::lean::LeanProject;
use weyl_lean::stabilizer::SelectionRuleInstance;

fn lean() -> Option<LeanProject> {
    let project = LeanProject::discover();
    match project.unavailable() {
        None => Some(project),
        Some(reason) => {
            eprintln!("skipped: {reason}");
            None
        }
    }
}

fn word(factors: &[(u32, PauliAxis)]) -> PauliWord {
    let (phase, word) = PauliWord::from_factors(factors.iter().copied());
    assert_eq!(phase, Phase::One);
    word
}

fn term(phase: Phase, weight: u64, factors: &[(u32, PauliAxis)]) -> HamiltonianTerm {
    HamiltonianTerm {
        phase,
        word: word(factors),
        weight,
    }
}

fn ising_chain() -> Vec<HamiltonianTerm> {
    vec![
        term(Phase::One, 1, &[(0, PauliAxis::Z), (1, PauliAxis::Z)]),
        term(Phase::MinusOne, 2, &[(1, PauliAxis::Z), (2, PauliAxis::Z)]),
        term(Phase::One, 1, &[(2, PauliAxis::Z), (3, PauliAxis::Z)]),
    ]
}

fn torus_code() -> Vec<HamiltonianTerm> {
    let edge = |x: u32, y: u32, d: u32| 2 * (2 * (y % 2) + (x % 2)) + d;
    let mut terms = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            terms.push(term(
                Phase::One,
                1,
                &[
                    (edge(x, y, 0), PauliAxis::X),
                    (edge(x, y, 1), PauliAxis::X),
                    (edge(x + 1, y, 1), PauliAxis::X),
                    (edge(x, y + 1, 0), PauliAxis::X),
                ],
            ));
        }
    }
    for y in 0..2 {
        for x in 0..2 {
            terms.push(term(
                Phase::One,
                3,
                &[
                    (edge(x, y, 0), PauliAxis::Z),
                    (edge(x, y, 1), PauliAxis::Z),
                    (edge(x + 1, y, 0), PauliAxis::Z),
                    (edge(x, y + 1, 1), PauliAxis::Z),
                ],
            ));
        }
    }
    terms
}

fn all_states(rule: &DeltaQRule) -> Vec<StabilizerState> {
    let rank = rule.tableau().rank();
    (0..1u32 << rank)
        .map(|mask| {
            let mut state = rule.zero_state();
            for (j, bit) in state.syndrome.iter_mut().enumerate() {
                *bit = mask >> j & 1 == 1;
            }
            state
        })
        .collect()
}

fn agrees_with_delta_q(n_qubits: usize, terms: &[HamiltonianTerm], perturbation: &PauliWord) {
    let instance = SelectionRuleInstance::new(n_qubits, terms, perturbation).unwrap();
    let transfers = instance.transfers();
    let rule = DeltaQRule::from_weighted_terms(n_qubits, terms).unwrap();
    let unit = i128::from(rule.epsilon_0() / 2);
    for state in all_states(&rule) {
        let (_, _, delta_q) = rule.step(&state, perturbation);
        assert!(
            transfers.contains(&(unit * i128::from(delta_q))),
            "ΔQ = {delta_q} is outside {transfers:?}"
        );
    }
}

#[test]
fn instance_records_the_anticommuting_terms() {
    let flip = word(&[(1, PauliAxis::X)]);
    let instance = SelectionRuleInstance::new(4, &ising_chain(), &flip).unwrap();
    assert_eq!(instance.anticommuting, vec![0, 1]);
    assert_eq!(instance.anticommuting_weight, 3);
    assert_eq!(
        instance.transfers().into_iter().collect::<Vec<_>>(),
        vec![-3, -1, 1, 3]
    );
    assert!(instance.stabilizers[1].negative);
    assert_eq!(instance.stabilizers[1].z, vec![false, true, true, false]);

    let field = word(&[(0, PauliAxis::Z)]);
    let instance = SelectionRuleInstance::new(4, &ising_chain(), &field).unwrap();
    assert!(instance.anticommuting.is_empty());
    assert_eq!(
        instance.transfers().into_iter().collect::<Vec<_>>(),
        vec![0]
    );
}

#[test]
fn instance_refuses_terms_outside_the_theorem() {
    let p = word(&[(0, PauliAxis::X)]);
    let anticommuting = vec![
        term(Phase::One, 1, &[(0, PauliAxis::Z)]),
        term(Phase::One, 1, &[(0, PauliAxis::X)]),
    ];
    let err = SelectionRuleInstance::new(1, &anticommuting, &p).unwrap_err();
    assert!(err.contains("terms 0 and 1 anticommute"), "{err}");
    let phased = vec![term(Phase::I, 1, &[(0, PauliAxis::Z)])];
    let err = SelectionRuleInstance::new(1, &phased, &p).unwrap_err();
    assert!(err.contains("not Hermitian"), "{err}");
    let weightless = vec![term(Phase::One, 0, &[(0, PauliAxis::Z)])];
    let err = SelectionRuleInstance::new(1, &weightless, &p).unwrap_err();
    assert!(err.contains("zero weight"), "{err}");
}

#[test]
fn transfers_contain_every_delta_q_of_the_tableau() {
    for site in 0..4 {
        for axis in [PauliAxis::X, PauliAxis::Y, PauliAxis::Z] {
            agrees_with_delta_q(4, &ising_chain(), &word(&[(site, axis)]));
        }
    }
    for site in 0..8 {
        for axis in [PauliAxis::X, PauliAxis::Y, PauliAxis::Z] {
            agrees_with_delta_q(8, &torus_code(), &word(&[(site, axis)]));
        }
    }
}

#[test]
fn lean_accepts_the_instances() {
    let Some(project) = lean() else { return };
    let cases = [
        (4, ising_chain(), word(&[(1, PauliAxis::X)]), "ising_flip"),
        (4, ising_chain(), word(&[(0, PauliAxis::Z)]), "ising_field"),
        (4, ising_chain(), word(&[(2, PauliAxis::Y)]), "ising_y"),
        (8, torus_code(), word(&[(3, PauliAxis::Y)]), "torus_y"),
        (
            8,
            torus_code(),
            word(&[(0, PauliAxis::X), (5, PauliAxis::Z)]),
            "torus_pair",
        ),
        (2, Vec::new(), word(&[(0, PauliAxis::X)]), "no_terms"),
    ];
    for (n_qubits, terms, perturbation, name) in cases {
        let instance = SelectionRuleInstance::new(n_qubits, &terms, &perturbation).unwrap();
        instance
            .check(&project, name)
            .unwrap_or_else(|e| panic!("{name}: {e}\n{}", instance.lean_source(name)));
    }
}

#[test]
fn lean_refuses_a_wrong_anticommuting_set() {
    let Some(project) = lean() else { return };
    let flip = word(&[(1, PauliAxis::X)]);
    let mut instance = SelectionRuleInstance::new(4, &ising_chain(), &flip).unwrap();
    instance.anticommuting = vec![0];
    instance.anticommuting_weight = 1;
    assert!(instance.check(&project, "wrong_set").is_err());
}

#[test]
fn affine_weights_must_reproduce_the_weights_of_the_instance() {
    let flip = word(&[(1, PauliAxis::X)]);
    let instance = SelectionRuleInstance::new(4, &ising_chain(), &flip).unwrap();
    assert!(
        instance
            .clone()
            .with_affine_weights(vec![(1, vec![0]), (0, vec![2])])
            .unwrap_err()
            .contains("one affine weight per term")
    );
    assert!(
        instance
            .clone()
            .with_affine_weights(vec![(1, vec![0]), (0, vec![3]), (1, vec![0])])
            .unwrap_err()
            .contains("term 1")
    );
    let stated = instance
        .with_affine_weights(vec![(1, vec![0, 0]), (-1, vec![2, 1]), (3, vec![0, -2])])
        .unwrap();
    assert_eq!(
        stated.affine_transfers().into_iter().collect::<Vec<_>>(),
        [
            (-2i128, vec![2i128, 1]),
            (0, vec![-2, -1]),
            (0, vec![2, 1]),
            (2, vec![-2, -1])
        ]
    );
    let source = stated.lean_source("affine");
    assert!(source.contains("theorem affine (n0 n1 : ℂ) :"), "{source}");
    assert!(
        source.contains("![1, 2 * n0 + n1 + (-1), (-2) * n1 + 3]"),
        "{source}"
    );
    assert!(source.contains("(2 * n0 + n1 - 2 * ∑"), "{source}");
}

#[test]
fn lean_accepts_an_instance_with_symbolic_weights() {
    let Some(project) = lean() else { return };
    let flip = word(&[(1, PauliAxis::X)]);
    SelectionRuleInstance::new(4, &ising_chain(), &flip)
        .unwrap()
        .with_affine_weights(vec![(1, vec![0, 0]), (-1, vec![2, 1]), (3, vec![0, -2])])
        .unwrap()
        .check(&project, "affine_ising")
        .unwrap();
}
