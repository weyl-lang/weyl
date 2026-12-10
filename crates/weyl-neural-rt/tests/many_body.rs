//! Angular (three-body) symmetry functions: exact forces and invariances.

use weyl_neural_rt::{
    Activation, Angular, Atomic, Committee, Configuration, Descriptor, DescriptorCommittee, Network,
};

fn descriptor() -> Descriptor {
    Descriptor {
        cutoff: 3.5,
        radial: vec![(1.5, 1.0), (0.8, 1.8)],
        angular: vec![
            Angular {
                eta: 0.3,
                zeta: 1.0,
                lambda: 1.0,
                wide: false,
            },
            Angular {
                eta: 0.1,
                zeta: 4.0,
                lambda: -1.0,
                wide: false,
            },
            Angular {
                eta: 0.2,
                zeta: 2.0,
                lambda: 1.0,
                wide: true,
            },
        ],
    }
}

/// A deterministic network of the given widths.
fn network(inputs: usize, salt: f64) -> Network {
    let widths = [inputs, 6, 1];
    let mut weights = Vec::new();
    let mut biases = Vec::new();
    let mut t = salt;
    for pair in widths.windows(2) {
        weights.push(
            (0..pair[1])
                .map(|_| {
                    (0..pair[0])
                        .map(|_| {
                            t += 1.0;
                            0.7 * (1.3 * t).sin()
                        })
                        .collect()
                })
                .collect(),
        );
        biases.push((0..pair[1]).map(|o| 0.1 * o as f64).collect());
    }
    Network {
        activation: Activation::Tanh,
        weights,
        biases,
    }
}

fn committee() -> DescriptorCommittee {
    let descriptor = descriptor();
    let width = descriptor.width(2);
    let committee = DescriptorCommittee {
        name: "three-body".to_string(),
        species: vec!["A".to_string(), "B".to_string()],
        descriptor,
        ranges: vec![vec![(0.0, 2.0); width]; 2],
        members: vec![
            vec![
                Atomic::Dense(network(width, 0.0)),
                Atomic::Dense(network(width, 50.0)),
            ],
            vec![
                Atomic::Dense(network(width, 7.0)),
                Atomic::Dense(network(width, 90.0)),
            ],
        ],
    };
    committee.check().unwrap();
    committee
}

fn cluster() -> Configuration {
    Configuration::new(
        vec![0, 1, 0, 1, 0],
        vec![
            [0.0, 0.0, 0.0],
            [1.1, 0.2, -0.1],
            [-0.3, 1.2, 0.4],
            [0.5, -0.4, 1.3],
            [1.4, 1.3, 0.9],
        ],
    )
    .unwrap()
}

#[test]
fn the_width_counts_species_pairs() {
    // 2 species × 2 radial + 3 angular × 3 unordered pairs.
    assert_eq!(descriptor().width(2), 4 + 9);
    assert_eq!(descriptor().width(3), 6 + 18);
}

#[test]
fn angular_components_resolve_angles_that_radial_ones_do_not() {
    let d = Descriptor {
        angular: vec![],
        ..descriptor()
    };
    // Two configurations of one central atom with the same pair distances to it but a
    // different bond angle: the radial-only descriptor of the centre cannot tell them
    // apart; the angular one can.
    let bent = Configuration::new(
        vec![0, 0, 0],
        vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    .unwrap();
    let wide = Configuration::new(
        vec![0, 0, 0],
        vec![[0.0; 3], [1.0, 0.0, 0.0], [-0.6, 0.8, 0.0]],
    )
    .unwrap();
    let (a, b) = (&d.of(&bent, 1)[0], &d.of(&wide, 1)[0]);
    assert_eq!(a, b);
    let full = descriptor();
    let (a, b) = (&full.of(&bent, 1)[0], &full.of(&wide, 1)[0]);
    assert_ne!(a, b);
}

#[test]
fn forces_are_the_exact_gradient_of_the_energy() {
    let committee = committee();
    let configuration = cluster();
    let prediction = committee.predict(&configuration).unwrap();
    let h = 1e-6;
    for atom in 0..configuration.atoms() {
        for axis in 0..3 {
            let mut plus = configuration.clone();
            plus.positions[atom][axis] += h;
            let mut minus = configuration.clone();
            minus.positions[atom][axis] -= h;
            let numeric = -(committee.predict(&plus).unwrap().energy
                - committee.predict(&minus).unwrap().energy)
                / (2.0 * h);
            let analytic = prediction.forces[atom][axis];
            assert!(
                (numeric - analytic).abs() < 1e-7 * (1.0 + analytic.abs()),
                "atom {atom} axis {axis}: {numeric} vs {analytic}"
            );
        }
    }
    // Newton's third law: the forces sum to zero.
    for axis in 0..3 {
        let total: f64 = prediction.forces.iter().map(|f| f[axis]).sum();
        assert!(total.abs() < 1e-12, "net force {total}");
    }
}

#[test]
fn the_energy_is_invariant_under_rotations_translations_and_permutations() {
    let committee = committee();
    let configuration = cluster();
    let energy = committee.predict(&configuration).unwrap().energy;
    let (c, s) = (0.6f64.cos(), 0.6f64.sin());
    let moved = Configuration::new(
        configuration.species.clone(),
        configuration
            .positions
            .iter()
            .map(|p| {
                [
                    c * p[0] - s * p[1] + 0.3,
                    s * p[0] + c * p[1] - 1.1,
                    p[2] + 2.0,
                ]
            })
            .collect(),
    )
    .unwrap();
    let rotated = committee.predict(&moved).unwrap().energy;
    assert!((rotated - energy).abs() < 1e-12 * (1.0 + energy.abs()));
    // Swap the two atoms of species B (indices 1 and 3) and two of species A.
    let order = [4, 3, 2, 1, 0];
    let permuted = Configuration::new(
        order.iter().map(|&i| configuration.species[i]).collect(),
        order.iter().map(|&i| configuration.positions[i]).collect(),
    )
    .unwrap();
    let swapped = committee.predict(&permuted).unwrap().energy;
    assert!((swapped - energy).abs() < 1e-12 * (1.0 + energy.abs()));
}

#[test]
fn models_round_trip_and_bad_angular_functions_are_rejected() {
    let committee = committee();
    let back = Committee::from_json(&committee.to_json()).unwrap();
    assert_eq!(back, Committee::Descriptor(committee.clone()));
    let mut bad = committee.clone();
    bad.descriptor.angular[0].zeta = 0.5;
    assert!(Committee::from_json(&bad.to_json()).is_err());
    let mut bad = committee;
    bad.descriptor.angular[0].lambda = 0.5;
    assert!(Committee::from_json(&bad.to_json()).is_err());
}

#[test]
fn onnx_networks_without_runtime_are_errors() {
    let mut committee = committee();
    committee.members[0][0] =
        Atomic::Onnx(weyl_neural_rt::OnnxNetwork::new("/nonexistent/model.onnx"));
    // The file does not exist (and without the `onnx` feature there is no runtime at
    // all): loading fails rather than falling back.
    assert!(Committee::from_json(&committee.to_json()).is_err());
}
