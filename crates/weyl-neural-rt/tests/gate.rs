//! A committee fitted to a Morse trimer: accurate and accepted where it was trained,
//! caught by the gate where it extrapolates, and never graded exact.

use weyl_neural_rt::train::{TrainOptions, fit};
use weyl_neural_rt::{
    Activation, Atomic, Committee, Configuration, Descriptor, Gate, NeuralError, Provenance,
    Reference, Runtime, Violation,
};
use weyl_num::DetRng;
use weyl_types::{EpiSource, Err};

/// A sum of Morse pair potentials with depth 1, width 1.5 and equilibrium distance 1.
struct Morse;

fn morse(r: f64) -> (f64, f64) {
    let x = (-1.5 * (r - 1.0)).exp();
    ((1.0 - x) * (1.0 - x) - 1.0, 2.0 * (1.0 - x) * 1.5 * x)
}

impl Reference for Morse {
    fn name(&self) -> &str {
        "morse"
    }

    fn evaluate(&self, c: &Configuration) -> Result<(f64, Vec<[f64; 3]>), String> {
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; c.atoms()];
        for i in 0..c.atoms() {
            for j in 0..i {
                let d: Vec<f64> = (0..3)
                    .map(|a| c.positions[i][a] - c.positions[j][a])
                    .collect();
                let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                let (e, slope) = morse(r);
                energy += e;
                for a in 0..3 {
                    forces[i][a] -= slope * d[a] / r;
                    forces[j][a] += slope * d[a] / r;
                }
            }
        }
        Ok((energy, forces))
    }
}

/// A triangle with the given side lengths, rotated and shifted arbitrarily.
fn triangle(a: f64, b: f64, c: f64, shift: [f64; 3], angle: f64) -> Configuration {
    // Atom 0 at the origin, atom 1 along x at distance a, atom 2 by the cosine rule.
    let x = (a * a + b * b - c * c) / (2.0 * a);
    let y = (b * b - x * x).max(0.0).sqrt();
    let rotate = |p: [f64; 3]| {
        [
            p[0] * angle.cos() - p[1] * angle.sin() + shift[0],
            p[0] * angle.sin() + p[1] * angle.cos() + shift[1],
            p[2] + shift[2],
        ]
    };
    Configuration::new(
        vec![0, 0, 0],
        vec![rotate([0.0; 3]), rotate([a, 0.0, 0.0]), rotate([x, y, 0.0])],
    )
    .unwrap()
}

fn sides(rng: &mut DetRng, low: f64, high: f64) -> (f64, f64, f64) {
    loop {
        let mut side = || low + (high - low) * rng.next_f64();
        let (a, b, c) = (side(), side(), side());
        // Keep clear of degenerate triangles.
        if a + b > 1.05 * c && a + c > 1.05 * b && b + c > 1.05 * a {
            return (a, b, c);
        }
    }
}

fn fit_now() -> (Committee, Vec<f64>) {
    let mut rng = DetRng::from_u64(7).derive("training set");
    let data: Vec<(Configuration, f64)> = (0..160)
        .map(|_| {
            let (a, b, c) = sides(&mut rng, 0.85, 1.6);
            let configuration = triangle(a, b, c, [0.0; 3], 0.0);
            let energy = Morse.evaluate(&configuration).unwrap().0;
            (configuration, energy)
        })
        .collect();
    let options = TrainOptions {
        name: "morse-trimer".to_string(),
        species: vec!["X".to_string()],
        descriptor: Descriptor {
            cutoff: 4.0,
            radial: vec![
                (4.0, 0.8),
                (4.0, 1.0),
                (4.0, 1.2),
                (4.0, 1.4),
                (4.0, 1.6),
                (1.0, 1.0),
            ],
            angular: vec![],
        },
        hidden: vec![10, 10],
        activation: Activation::Tanh,
        members: 4,
        epochs: 700,
        learning_rate: 0.02,
        seed: 2026,
    };
    fit(&data, &options).unwrap()
}

/// The fit, done once for all tests.
fn trained() -> (Committee, Vec<f64>) {
    static FIT: std::sync::OnceLock<(Committee, Vec<f64>)> = std::sync::OnceLock::new();
    FIT.get_or_init(fit_now).clone()
}

#[test]
fn a_committee_is_accurate_inside_and_gated_outside() {
    let (committee, errors) = trained();
    assert!(
        errors.iter().all(|e| *e < 0.05),
        "training errors {errors:?}"
    );
    let gate = Gate {
        max_energy_sigma_per_atom: 0.02,
        max_force_sigma: 0.25,
        domain_margin: 0.0,
        hard_energy: false,
        hard_force: false,
        hard_energy_sigma_per_atom: None,
        soft_energy_sigma_per_atom: None,
        hard_force_sigma: None,
        soft_force_sigma: None,
        hard_force_axis_sigma: [None; 3],
        soft_force_axis_sigma: [None; 3],
    };
    let runtime = Runtime {
        committee: committee.clone(),
        gate,
        fallback: Some(Box::new(Morse)),
    };

    // Inside the training range: mostly answered by the network, and accurately.
    let mut rng = DetRng::from_u64(99).derive("test set");
    let inside: Vec<Configuration> = (0..60)
        .map(|k| {
            let (a, b, c) = sides(&mut rng, 0.95, 1.5);
            triangle(a, b, c, [0.3 * k as f64, -1.0, 2.0], 0.1 * k as f64)
        })
        .collect();
    let (results, tally) = runtime.evaluate_all(&inside);
    assert_eq!(tally.rejected, 0);
    assert!(tally.neural >= 45, "{tally:?}");
    let mut worst = 0.0f64;
    for (configuration, result) in inside.iter().zip(&results) {
        let evaluation = result.as_ref().unwrap();
        let exact = Morse.evaluate(configuration).unwrap().0;
        if evaluation.provenance == Provenance::Neural {
            worst = worst.max((evaluation.energy - exact).abs());
            // The grade names the network and is not exact; the spread is reported.
            assert!(!evaluation.err.is_exact());
            assert_eq!(
                evaluation.err.epi.sources,
                [EpiSource::NeuralPotential {
                    model: "morse-trimer".to_string()
                }]
            );
            assert!(evaluation.err.trunc.is_exact());
            assert_eq!(evaluation.uncertainty.ensemble.as_ref().unwrap().len(), 4);
            assert!(
                evaluation.uncertainty.sigma2.unwrap().sqrt() / 3.0
                    <= gate.max_energy_sigma_per_atom
            );
        } else {
            assert_eq!(evaluation.energy, exact);
        }
    }
    assert!(worst < 0.12, "worst error inside the domain: {worst}");

    // Outside it (compressed and stretched molecules): the gate sends every one to the
    // fallback and says why; the value is the reference's, graded under its name.
    let outside = [
        triangle(0.55, 0.55, 0.55, [0.0; 3], 0.0),
        triangle(2.6, 2.6, 2.6, [0.0; 3], 0.3),
        triangle(1.0, 1.0, 0.45, [1.0; 3], 0.0),
    ];
    let (results, tally) = runtime.evaluate_all(&outside);
    assert_eq!((tally.neural, tally.fallback, tally.rejected), (0, 3, 0));
    for (configuration, result) in outside.iter().zip(&results) {
        let evaluation = result.as_ref().unwrap();
        let Provenance::Fallback { name, reason } = &evaluation.provenance else {
            panic!("not a fallback")
        };
        assert_eq!(name, "morse");
        assert!(matches!(reason, Violation::OutOfDomain { .. }), "{reason}");
        assert_eq!(evaluation.energy, Morse.evaluate(configuration).unwrap().0);
        assert_eq!(
            evaluation.err.epi.sources,
            [EpiSource::External("morse".to_string())]
        );
        assert!(!evaluation.err.is_exact() && evaluation.err != Err::exact());
    }

    // Without a fallback the same configurations are hard errors, not numbers.
    let strict = Runtime {
        committee: committee.clone(),
        gate,
        fallback: None,
    };
    let error = strict.evaluate(&outside[1]).unwrap_err();
    assert!(
        matches!(&error, NeuralError::Rejected { model, reason: Violation::OutOfDomain { .. } } if model == "morse-trimer"),
        "{error}"
    );
    assert!(error.to_string().contains("no fallback"));

    // With the domain check loosened, the committee's own disagreement is what stops
    // an extrapolation: far outside, the members no longer agree.
    let blind = Runtime {
        committee,
        gate: Gate {
            domain_margin: f64::INFINITY,
            ..gate
        },
        fallback: None,
    };
    let caught = outside
        .iter()
        .filter(|c| {
            matches!(
                blind.evaluate(c),
                Err(NeuralError::Rejected {
                    reason: Violation::EnergySpread { .. } | Violation::ForceSpread { .. },
                    ..
                })
            )
        })
        .count();
    assert!(
        caught >= 2,
        "the committee's spread caught only {caught} of 3 extrapolations"
    );

    // A spread gate declared without `otherwise` is hard even though a fallback exists:
    // the same spread violations are rejected rather than sent to the reference.
    let hard = Runtime {
        committee: blind.committee.clone(),
        gate: Gate {
            hard_energy: true,
            hard_force: true,
            ..blind.gate
        },
        fallback: Some(Box::new(Morse)),
    };
    let soft = Runtime {
        committee: blind.committee.clone(),
        gate: blind.gate,
        fallback: Some(Box::new(Morse)),
    };
    for configuration in &outside {
        if let Err(NeuralError::Rejected {
            reason: reason @ (Violation::EnergySpread { .. } | Violation::ForceSpread { .. }),
            ..
        }) = blind.evaluate(configuration)
        {
            assert!(
                matches!(hard.evaluate(configuration), Err(NeuralError::Rejected { reason: r, .. }) if r == reason)
            );
            assert!(matches!(
                soft.evaluate(configuration).unwrap().provenance,
                Provenance::Fallback { .. }
            ));
        }
    }
}

#[test]
fn forces_are_the_gradient_of_the_energy() {
    let (committee, _) = trained();
    let configuration = triangle(1.05, 1.2, 1.31, [0.2, -0.4, 0.9], 0.7);
    let prediction = committee.predict(&configuration).unwrap();
    let h = 1e-5;
    for atom in 0..3 {
        for axis in 0..3 {
            let mut plus = configuration.clone();
            let mut minus = configuration.clone();
            plus.positions[atom][axis] += h;
            minus.positions[atom][axis] -= h;
            let numeric = -(committee.predict(&plus).unwrap().energy
                - committee.predict(&minus).unwrap().energy)
                / (2.0 * h);
            assert!(
                (numeric - prediction.forces[atom][axis]).abs() < 1e-7,
                "atom {atom} axis {axis}: {numeric} vs {}",
                prediction.forces[atom][axis]
            );
        }
    }
    // The forces sum to zero and the energy does not change under a rigid motion.
    for axis in 0..3 {
        assert!(prediction.forces.iter().map(|f| f[axis]).sum::<f64>().abs() < 1e-12);
    }
    let moved = triangle(1.05, 1.2, 1.31, [-3.0, 5.0, 0.1], 2.1);
    assert!((committee.predict(&moved).unwrap().energy - prediction.energy).abs() < 1e-12);
    // And they are close to the reference's forces inside the domain.
    let reference = Morse.evaluate(&configuration).unwrap().1;
    let worst = (0..3)
        .flat_map(|a| (0..3).map(move |x| (a, x)))
        .map(|(a, x)| (reference[a][x] - prediction.forces[a][x]).abs())
        .fold(0.0, f64::max);
    assert!(worst < 0.5, "{worst}");
}

#[test]
fn models_are_files_and_bad_input_is_refused() {
    let (committee, _) = trained();
    let again = Committee::from_json(&committee.to_json()).unwrap();
    let configuration = triangle(1.1, 1.2, 1.3, [0.0; 3], 0.0);
    assert_eq!(
        again.predict(&configuration).unwrap(),
        committee.predict(&configuration).unwrap()
    );
    // Deterministic: the same seed gives the same model.
    assert_eq!(fit_now().0, committee);
    // Broken files and inputs are errors.
    assert!(matches!(
        Committee::from_json("{}"),
        Err(NeuralError::Format(_))
    ));
    let mut broken = committee.clone();
    let Committee::Descriptor(ref mut desc) = broken else {
        unreachable!("trained committee is descriptor-based")
    };
    let Atomic::Dense(network) = &mut desc.members[0][0] else {
        unreachable!("trained networks are dense")
    };
    network.weights[0].pop();
    assert!(matches!(
        Committee::from_json(&broken.to_json()),
        Err(NeuralError::Format(_))
    ));
    let mut empty = committee.clone();
    let Committee::Descriptor(ref mut desc) = empty else {
        unreachable!("trained committee is descriptor-based")
    };
    desc.members.clear();
    assert!(empty.check().is_err());
    assert!(Configuration::new(vec![0], vec![[0.0; 3], [1.0; 3]]).is_err());
    assert!(Configuration::new(vec![0], vec![[f64::NAN, 0.0, 0.0]]).is_err());
    let unknown = Configuration::new(vec![0, 3], vec![[0.0; 3], [1.0; 3]]).unwrap();
    assert!(matches!(
        committee.predict(&unknown),
        Err(NeuralError::Shape(_))
    ));
    let coincident = Configuration::new(vec![0, 0], vec![[1.0; 3], [1.0; 3]]).unwrap();
    assert!(matches!(
        committee.predict(&coincident),
        Err(NeuralError::Shape(_))
    ));
}

#[test]
fn surface_policies_neither_hide_nor_harden_the_configured_gate() {
    let (committee, _) = trained();
    let configuration = triangle(1.05, 1.2, 1.31, [0.2, -0.4, 0.9], 0.7);
    let prediction = committee.predict(&configuration).unwrap();
    let sigma = prediction.energy_variance.sqrt() / configuration.atoms() as f64;
    assert!(sigma > 0.0);
    let base = Gate {
        max_energy_sigma_per_atom: 2.0 * sigma,
        max_force_sigma: 1e9,
        domain_margin: 1e9,
        hard_energy: false,
        hard_force: false,
        hard_energy_sigma_per_atom: None,
        soft_energy_sigma_per_atom: None,
        hard_force_sigma: None,
        soft_force_sigma: None,
        hard_force_axis_sigma: [None; 3],
        soft_force_axis_sigma: [None; 3],
    };
    let run = |gate: Gate| {
        Runtime {
            committee: committee.clone(),
            gate,
            fallback: Some(Box::new(Morse)),
        }
        .evaluate(&configuration)
    };
    // A hard configured gate stays hard beside a looser hard policy.
    let hidden = run(Gate {
        max_energy_sigma_per_atom: sigma / 2.0,
        hard_energy: true,
        hard_energy_sigma_per_atom: Some(4.0 * sigma),
        ..base
    });
    assert!(
        matches!(&hidden, Err(NeuralError::Rejected { reason: Violation::EnergySpread { threshold, .. }, .. }) if *threshold == sigma / 2.0),
        "{hidden:?}"
    );
    // A tighter soft policy beside a satisfied hard configured gate stays soft.
    let soft = run(Gate {
        hard_energy: true,
        soft_energy_sigma_per_atom: Some(sigma / 2.0),
        ..base
    })
    .unwrap();
    assert!(matches!(soft.provenance, Provenance::Fallback { .. }));
    // A satisfied gate and policy leave the network's answer.
    let neural = run(Gate {
        hard_energy: true,
        soft_energy_sigma_per_atom: Some(4.0 * sigma),
        ..base
    })
    .unwrap();
    assert_eq!(neural.provenance, Provenance::Neural);
}
