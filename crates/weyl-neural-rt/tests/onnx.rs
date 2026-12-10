//! ONNX atomic networks: a model built in memory with ONNX Runtime's editor gives the
//! energy `Σ_c w_c x_c²` and its gradient `2 w x`, so its predictions are checked against
//! a closed form, and its forces against finite differences.
#![cfg(feature = "onnx")]

use ort::editor::{Graph, Model, Node, ONNX_DOMAIN, Opset};
use ort::memory::Allocator;
use ort::session::builder::SessionBuilder;
use ort::value::{Outlet, Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType};
use weyl_neural_rt::{
    Angular, Atomic, Configuration, Descriptor, DescriptorCommittee, NeuralError, OnnxNetwork,
};

fn float64(shape: &[i64]) -> ValueType {
    ValueType::Tensor {
        ty: TensorElementType::Float64,
        shape: Shape::new(shape.iter().copied()),
        dimension_symbols: SymbolicDimensions::empty(shape.len()),
    }
}

fn constant(values: &[f64]) -> Tensor<f64> {
    let mut t = Tensor::<f64>::new(&Allocator::default(), [values.len() as i64]).unwrap();
    t.extract_tensor_mut().1.copy_from_slice(values);
    t
}

fn quadratic(w: &[f64]) -> OnnxNetwork {
    let width = w.len() as i64;
    let mut graph = Graph::new().unwrap();
    graph
        .set_inputs([Outlet::new("descriptor", float64(&[-1, width]))])
        .unwrap();
    graph
        .set_outputs([
            Outlet::new("energy", float64(&[-1])),
            Outlet::new("gradient", float64(&[-1, width])),
        ])
        .unwrap();
    graph.add_initializer("w", constant(w), false).unwrap();
    let two_w: Vec<f64> = w.iter().map(|x| 2.0 * x).collect();
    graph
        .add_initializer("two_w", constant(&two_w), false)
        .unwrap();
    let mut axes = Tensor::<i64>::new(&Allocator::default(), [1i64]).unwrap();
    axes.extract_tensor_mut().1[0] = 1;
    graph.add_initializer("axes", axes, false).unwrap();
    for (op, name, inputs, output) in [
        ("Mul", "square", ["descriptor", "descriptor"], "sq"),
        ("Mul", "weigh", ["sq", "w"], "wsq"),
        ("Mul", "slope", ["descriptor", "two_w"], "gradient"),
    ] {
        graph
            .add_node(Node::new(op, ONNX_DOMAIN, name, inputs, [output], []).unwrap())
            .unwrap();
    }
    graph
        .add_node(
            Node::new(
                "ReduceSum",
                ONNX_DOMAIN,
                "sum",
                ["wsq", "axes"],
                ["energy"],
                [ort::operator::Attribute::new("keepdims", 0i64).unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    let mut model = Model::new([Opset::new(ONNX_DOMAIN, 18).unwrap()]).unwrap();
    model.set_graph(graph).unwrap();
    let environment = weyl_neural_rt::onnx::environment().unwrap();
    let session = model
        .into_session(&SessionBuilder::new(environment).unwrap())
        .unwrap();
    OnnxNetwork::from_session(session).unwrap()
}

#[test]
fn onnx_networks_evaluate_batches_with_their_gradient() {
    let w = [0.5, -1.0, 2.0];
    let network = quadratic(&w);
    let inputs: [&[f64]; 2] = [&[1.0, 2.0, 3.0], &[-0.5, 0.0, 0.25]];
    let out = network.evaluate(&inputs).unwrap();
    for (x, (energy, gradient)) in inputs.iter().zip(&out) {
        let expected: f64 = x.iter().zip(&w).map(|(x, w)| w * x * x).sum();
        assert!((energy - expected).abs() < 1e-15);
        for ((g, x), w) in gradient.iter().zip(x.iter()).zip(&w) {
            assert_eq!(*g, 2.0 * w * x);
        }
    }
    assert!(matches!(
        network.evaluate(&[&[1.0, 2.0]]),
        Err(NeuralError::Format(_))
    ));
}

#[test]
fn onnx_committees_predict_exact_forces() {
    let descriptor = Descriptor {
        cutoff: 3.0,
        radial: vec![(1.0, 1.0), (0.5, 2.0)],
        angular: vec![Angular {
            eta: 0.2,
            zeta: 2.0,
            lambda: 1.0,
            wide: false,
        }],
    };
    let width = descriptor.width(1);
    let w: Vec<f64> = (0..width).map(|c| 0.3 + 0.2 * c as f64).collect();
    let committee = DescriptorCommittee {
        name: "onnx".to_string(),
        species: vec!["X".to_string()],
        descriptor,
        ranges: vec![vec![(0.0, 1.5); width]],
        members: vec![vec![Atomic::Onnx(quadratic(&w))]],
    };
    committee.check().unwrap();
    let configuration = Configuration::new(
        vec![0, 0, 0, 0],
        vec![[0.0; 3], [1.0, 0.1, 0.0], [0.2, 1.1, -0.3], [0.9, 0.8, 0.7]],
    )
    .unwrap();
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
}

#[test]
fn onnx_models_with_the_wrong_interface_are_rejected() {
    let mut graph = Graph::new().unwrap();
    graph
        .set_inputs([Outlet::new("x", float64(&[-1, 2]))])
        .unwrap();
    graph
        .set_outputs([Outlet::new("y", float64(&[-1, 2]))])
        .unwrap();
    graph
        .add_node(Node::new("Identity", ONNX_DOMAIN, "id", ["x"], ["y"], []).unwrap())
        .unwrap();
    let mut model = Model::new([Opset::new(ONNX_DOMAIN, 18).unwrap()]).unwrap();
    model.set_graph(graph).unwrap();
    let session = model
        .into_session(&SessionBuilder::new(weyl_neural_rt::onnx::environment().unwrap()).unwrap())
        .unwrap();
    assert!(OnnxNetwork::from_session(session).is_err());
}
