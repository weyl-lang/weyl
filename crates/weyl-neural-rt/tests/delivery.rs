use weyl_neural_rt::{Configuration, Provenance, RuntimeSpec, SampleResult};

fn specification() -> RuntimeSpec {
    let mut spec =
        RuntimeSpec::from_json(include_str!("../../../examples/neural_runtime.json")).unwrap();
    let script =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/neural_morse.py");
    spec.fallback.as_mut().unwrap().args = vec![script.to_string_lossy().into_owned()];
    spec
}

#[test]
fn serialized_runtime_delivers_gated_energy_forces_and_provenance() {
    let configurations: Vec<Configuration> =
        serde_json::from_str(include_str!("../../../examples/neural_configurations.json")).unwrap();
    let spec = specification();
    let batch = spec
        .clone()
        .build()
        .unwrap()
        .evaluate_batch(&configurations);
    assert_eq!(
        (
            batch.tally.neural,
            batch.tally.fallback,
            batch.tally.rejected
        ),
        (1, 1, 0)
    );
    let SampleResult::Accepted { evaluation: neural } = &batch.results[0] else {
        panic!("neural result")
    };
    assert_eq!(neural.provenance, Provenance::Neural);
    assert!(!neural.err.is_exact());
    let SampleResult::Accepted {
        evaluation: reference,
    } = &batch.results[1]
    else {
        panic!("reference result")
    };
    assert!(
        matches!(&reference.provenance, Provenance::Fallback { name, .. } if name == "morse-reference")
    );
    assert!(!reference.err.is_exact());
    let x = (-3.0f64).exp();
    assert!((reference.energy - ((1. - x).powi(2) - 1.)).abs() < 1e-14);
    assert!((reference.forces[1][0] + 3. * (1. - x) * x).abs() < 1e-14);
    let serialized = serde_json::to_string(&batch).unwrap();
    let _: weyl_neural_rt::BatchEvaluation = serde_json::from_str(&serialized).unwrap();

    let mut strict = spec.clone();
    strict.fallback = None;
    let rejected = strict.build().unwrap().evaluate_batch(&configurations);
    assert_eq!((rejected.tally.neural, rejected.tally.rejected), (1, 1));

    let mut single = spec.clone();
    let weyl_neural_rt::Committee::Descriptor(model) = &mut single.committee else {
        unreachable!()
    };
    model.members.truncate(1);
    let evaluation = single
        .build()
        .unwrap()
        .evaluate(&configurations[0])
        .unwrap();
    assert!(matches!(evaluation.provenance, Provenance::Fallback { .. }));
    assert_eq!(evaluation.uncertainty.sigma2, None);

    let mut malformed = spec.clone();
    malformed.fallback.as_mut().unwrap().args =
        vec!["-c".into(), "print('{\"energy\":0,\"forces\":[]}')".into()];
    let error = malformed
        .build()
        .unwrap()
        .evaluate(&configurations[1])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("one finite force vector per atom")
    );
}

#[test]
fn a_reference_process_is_cancelled_at_its_deadline() {
    let mut spec = specification();
    let command = spec.fallback.as_mut().unwrap();
    command.args = vec!["-c".into(), "import time; time.sleep(10)".into()];
    command.wall_ms = 10_000;
    let configuration = Configuration::new(vec![0, 0], vec![[0., 0., 0.], [3., 0., 0.]]).unwrap();
    let error = spec
        .build()
        .unwrap()
        .evaluate_until(
            &configuration,
            Some(std::time::Instant::now() + std::time::Duration::from_millis(50)),
        )
        .unwrap_err();
    assert!(error.to_string().contains("wall-time limit"), "{error}");
}
