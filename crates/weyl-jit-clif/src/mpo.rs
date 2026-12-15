use super::{CompiledBuffers, compile_tensor};
use std::time::Instant;
use weyl_tir::{
    TirKernel,
    tensor::{Contraction, MpoApply, Tensor, TensorProgram},
};

fn left_first(p: &TensorProgram) -> TensorProgram {
    let step = |left, right, axes: &[usize], name: &str| Contraction {
        left,
        right,
        output: Tensor {
            name: name.into(),
            axes: axes.into(),
        },
    };
    TensorProgram {
        steps: vec![
            step(0, 3, &[0, 3, 5, 7], "left_state"),
            step(4, 1, &[0, 1, 6, 7], "left_state_mpo"),
            step(5, 2, &[0, 1, 2], "result"),
        ],
        ..p.clone()
    }
}

fn exact(m: &MpoApply, input: &[i128]) -> Vec<f64> {
    let (a, b, d, u, h) = (
        m.left_bond,
        m.right_bond,
        m.physical,
        m.mpo_left,
        m.mpo_right,
    );
    let (left, rest) = input.split_at(a * u * a);
    let (mpo, rest) = rest.split_at(u * d * d * h);
    let (right, state) = rest.split_at(b * h * b);
    let mut result = Vec::new();
    for l in 0..a {
        for s in 0..d {
            for r in 0..b {
                let mut sum = 0i128;
                for w in 0..u {
                    for k in 0..a {
                        for t in 0..d {
                            for v in 0..h {
                                for q in 0..b {
                                    sum += left[(l * u + w) * a + k]
                                        * mpo[((w * d + s) * d + t) * h + v]
                                        * right[(r * h + v) * b + q]
                                        * state[(k * d + t) * b + q];
                                }
                            }
                        }
                    }
                }
                result.push(sum as f64 / 2f64.powi(80));
            }
        }
    }
    result
}

fn products(p: &TensorProgram) -> usize {
    p.shapes()
        .unwrap()
        .iter()
        .map(|s| s.output_len * s.reduction_len)
        .sum()
}

fn modeled(p: &TensorProgram) -> u128 {
    p.schedules().unwrap().iter().map(|s| s.cost).sum()
}

fn measurement(k: &CompiledBuffers, input: &[f64], n: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        std::hint::black_box(k.apply(input).unwrap());
    }
    start.elapsed().as_nanos() as f64 / n as f64
}

fn run([left_bond, right_bond, physical, mpo_left, mpo_right]: [usize; 5], timing: bool) {
    let m = MpoApply {
        left_bond,
        right_bond,
        physical,
        mpo_left,
        mpo_right,
    };
    let p = m.program().unwrap();
    let left = left_first(&p);
    let programs = [&left, &p];
    let work = programs.map(products);
    let cost = programs.map(modeled);
    assert!(cost[1] <= cost[0]);
    let kernels =
        programs.map(|program| compile_tensor(&TirKernel::Tensor(program.clone())).unwrap());
    let terms = mpo_left * left_bond * physical * mpo_right * right_bond;
    let checked = p.output_len().unwrap() * terms <= 50_000_000;
    let mut squared = [0.; 2];
    let mut norm = 0.;
    let mut seed = 17u64;
    let mut input = Vec::new();
    for _ in 0..if timing { 2 } else { 4 } {
        let values: Vec<_> = (0..p.input_len().unwrap())
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 43) as i128 - (1 << 20)
            })
            .collect();
        input = values.iter().map(|&x| x as f64 / 2f64.powi(20)).collect();
        let reference = checked.then(|| exact(&m, &values));
        for (i, k) in kernels.iter().enumerate() {
            let out = k.apply(&input).unwrap();
            assert_eq!(out, programs[i].evaluate(&input).unwrap());
            if let Some(reference) = &reference {
                squared[i] += out
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
            }
        }
        if let Some(reference) = &reference {
            norm += reference.iter().map(|x| x * x).sum::<f64>();
        }
    }
    let errors = checked.then(|| squared.map(|x| (x / norm).sqrt()));
    if let Some(errors) = errors {
        assert!(errors.iter().all(|e| *e < 1e-13), "{errors:?}");
    }
    if !timing {
        return;
    }
    let n = (4_000_000 / work[1]).max(10);
    let mut samples = [vec![], vec![]];
    for round in 0..20 {
        for i in [round % 2, 1 - round % 2] {
            samples[i].push(measurement(&kernels[i], &input, n));
        }
    }
    let ns = samples.map(|mut xs| {
        xs.sort_by(f64::total_cmp);
        (xs[9] + xs[10]) / 2.
    });
    let gflops = [0, 1].map(|i| 2. * work[i] as f64 / ns[i]);
    let steps: Vec<_> = p
        .steps
        .iter()
        .zip(p.schedules().unwrap())
        .map(|(s, k)| (s.left, s.right, s.output.axes.clone(), k.row, k.lane))
        .collect();
    println!(
        "{m:?}\n  products={work:?} modeled={cost:?} rel_l2={errors:?} ns={ns:.0?} gflops={gflops:.2?}\n  plan={steps:?}"
    );
}

#[test]
fn mpo_contraction_matches_exact_sum() {
    for shape in [
        [4, 16, 2, 12, 2],
        [3, 5, 3, 2, 3],
        [7, 9, 2, 5, 5],
        [1, 1, 1, 1, 1],
        [5, 1, 3, 1, 4],
    ] {
        run(shape, false);
    }
}

#[test]
#[ignore]
fn mpo_contraction_performance() {
    for shape in [
        [2, 3, 2, 2, 3],
        [4, 32, 2, 4, 4],
        [32, 4, 2, 4, 4],
        [12, 12, 2, 4, 4],
        [8, 24, 2, 3, 5],
        [4, 16, 2, 12, 2],
        [32, 32, 2, 5, 5],
        [64, 64, 2, 5, 5],
        [128, 128, 2, 5, 5],
        [64, 64, 4, 6, 6],
    ] {
        run(shape, true);
    }
}
