//! $O(3)$-equivariant message-passing potentials: spherical harmonics, real Clebsch–Gordan
//! tensors, exact analytical forces and parameter gradients, $E(3)$ symmetry (proper and
//! improper rotations, translations, permutations), multi-hop dihedral sensitivity, and
//! full committee training + confidence-gate + RuntimeSpec round-trip.

use std::f64::consts::PI;

use weyl_neural_rt::train::{EquivariantTrainOptions, fit_equivariant};
use weyl_neural_rt::{
    Activation, Committee, Configuration, EquivariantBasis, EquivariantCommittee, Gate,
    GateQuantity, ModelUnits, NeuralError, Provenance, Reference, Runtime, RuntimeSpec,
    SurfaceGatePolicy, Violation, real_clebsch_gordan, real_spherical_harmonics,
};
use weyl_types::EpiSource;

fn mat_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Arbitrary proper rotation in $SO(3)$ from ZYZ Euler angles.
fn rotation(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
    let rz = |t: f64| {
        let (s, c) = t.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    };
    let ry = |t: f64| {
        let (s, c) = t.sin_cos();
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    };
    mat_mul(rz(alpha), mat_mul(ry(beta), rz(gamma)))
}

fn transform_config(config: &Configuration, rot: [[f64; 3]; 3], shift: [f64; 3]) -> Configuration {
    let positions = config
        .positions
        .iter()
        .map(|&p| {
            let rp = mat_vec(rot, p);
            [rp[0] + shift[0], rp[1] + shift[1], rp[2] + shift[2]]
        })
        .collect();
    Configuration::new(config.species.clone(), positions).unwrap()
}

#[test]
fn real_spherical_harmonics_and_gradients_match_closed_form_and_finite_diff() {
    let vectors = [
        [0.6, -0.8, 1.1],
        [-1.3, 0.4, -0.7],
        // North and south poles: no coordinate singularity.
        [0.0, 0.0, 1.7],
        [0.0, 0.0, -2.3],
    ];
    let l_max: usize = 3;
    let h = 1e-6;

    for v in vectors {
        let (sh, grad) = real_spherical_harmonics(l_max, v);
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let u = [v[0] / r, v[1] / r, v[2] / r];

        // Closed form l = 0, 1, 2.
        assert!((sh[0][0] - (1.0 / (4.0 * PI)).sqrt()).abs() < 1e-14);
        let c1 = (3.0 / (4.0 * PI)).sqrt();
        assert!((sh[1][0] - c1 * u[1]).abs() < 1e-14);
        assert!((sh[1][1] - c1 * u[2]).abs() < 1e-14);
        assert!((sh[1][2] - c1 * u[0]).abs() < 1e-14);

        let c2_xy = (15.0 / (4.0 * PI)).sqrt();
        let c2_0 = (5.0 / (16.0 * PI)).sqrt();
        let c2_x2y2 = (15.0 / (16.0 * PI)).sqrt();
        assert!((sh[2][0] - c2_xy * u[0] * u[1]).abs() < 1e-13);
        assert!((sh[2][1] - c2_xy * u[1] * u[2]).abs() < 1e-13);
        assert!((sh[2][2] - c2_0 * (3.0 * u[2] * u[2] - 1.0)).abs() < 1e-13);
        assert!((sh[2][3] - c2_xy * u[0] * u[2]).abs() < 1e-13);
        assert!((sh[2][4] - c2_x2y2 * (u[0] * u[0] - u[1] * u[1])).abs() < 1e-13);

        // Inversion parity: S_l(-r) = (-1)^l S_l(r).
        let (sh_neg, _) = real_spherical_harmonics(l_max, [-v[0], -v[1], -v[2]]);
        for l in 0..=l_max {
            let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
            for m in 0..(2 * l + 1) {
                assert!((sh_neg[l][m] - sign * sh[l][m]).abs() < 1e-13);
            }
        }

        // Radial derivative is zero (scale invariance of S_l^m(r/|r|)).
        for g in grad.iter().take(l_max + 1).flatten() {
            let radial_dot = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
            assert!(radial_dot.abs() < 1e-13);
        }

        // Finite-difference check on every Cartesian gradient component.
        for axis in 0..3 {
            let mut vp = v;
            let mut vm = v;
            vp[axis] += h;
            vm[axis] -= h;
            let (shp, _) = real_spherical_harmonics(l_max, vp);
            let (shm, _) = real_spherical_harmonics(l_max, vm);
            for l in 0..=l_max {
                for m in 0..(2 * l + 1) {
                    let fd = (shp[l][m] - shm[l][m]) / (2.0 * h);
                    assert!(
                        (fd - grad[l][m][axis]).abs() < 1e-8,
                        "v={v:?} l={l} m={m} axis={axis}: fd={fd} vs {}",
                        grad[l][m][axis]
                    );
                }
            }
        }
    }
}

#[test]
fn real_clebsch_gordan_is_orthonormal_and_so3_equivariant() {
    let l_max: usize = 3;
    // 1. Row-orthonormality for every valid (l1, l2, l3).
    for l1 in 0..=l_max {
        for l2 in 0..=l_max {
            for l3 in l1.abs_diff(l2)..=(l1 + l2).min(l_max) {
                let cg = real_clebsch_gordan(l1, l2, l3);
                let dim3 = 2 * l3 + 1;
                let mut gram = vec![vec![0.0; dim3]; dim3];
                for &(k1, k2, k3, c) in &cg {
                    for &(j1, j2, j3, d) in &cg {
                        if k1 == j1 && k2 == j2 {
                            gram[k3][j3] += c * d;
                        }
                    }
                }
                for (a, row) in gram.iter().enumerate() {
                    for (b, &entry) in row.iter().enumerate() {
                        let target = if a == b { 1.0 } else { 0.0 };
                        assert!(
                            (entry - target).abs() < 1e-12,
                            "({l1},{l2}->{l3}) gram[{a}][{b}] = {entry}"
                        );
                    }
                }
            }
        }
    }

    // 2. Direct SO(3) invariance of triple contractions <C(S_l1(r1), S_l2(r2)), S_l3(r3)>.
    let r1 = [0.7, -0.3, 0.9];
    let r2 = [-0.5, 1.1, 0.2];
    let r3 = [0.4, 0.6, -0.8];
    let rot = rotation(1.13, 0.77, -0.61);

    let (sh1, _) = real_spherical_harmonics(l_max, r1);
    let (sh2, _) = real_spherical_harmonics(l_max, r2);
    let (sh3, _) = real_spherical_harmonics(l_max, r3);
    let (rsh1, _) = real_spherical_harmonics(l_max, mat_vec(rot, r1));
    let (rsh2, _) = real_spherical_harmonics(l_max, mat_vec(rot, r2));
    let (rsh3, _) = real_spherical_harmonics(l_max, mat_vec(rot, r3));

    for l1 in 0..=l_max {
        for l2 in 0..=l_max {
            for l3 in l1.abs_diff(l2)..=(l1 + l2).min(l_max) {
                let cg = real_clebsch_gordan(l1, l2, l3);
                let orig: f64 = cg
                    .iter()
                    .map(|&(k1, k2, k3, c)| c * sh1[l1][k1] * sh2[l2][k2] * sh3[l3][k3])
                    .sum();
                let rotated: f64 = cg
                    .iter()
                    .map(|&(k1, k2, k3, c)| c * rsh1[l1][k1] * rsh2[l2][k2] * rsh3[l3][k3])
                    .sum();
                assert!(
                    (orig - rotated).abs() < 1e-12,
                    "SO(3) mismatch for ({l1},{l2}->{l3}): {orig} vs {rotated}"
                );
            }
        }
    }
}

fn sample_cluster() -> Configuration {
    Configuration::new(
        vec![0, 1, 0, 1, 0],
        vec![
            [0.0, 0.0, 0.0],
            [1.1, 0.2, -0.15],
            [-0.35, 1.15, 0.4],
            [0.55, -0.45, 1.25],
            [-0.85, -0.65, -0.5],
        ],
    )
    .unwrap()
}

fn build_untrained_committee(
    l_max: usize,
    pseudotensors: bool,
    activation: Activation,
    layers: usize,
) -> EquivariantCommittee {
    let config = sample_cluster();
    let opts = EquivariantTrainOptions {
        name: "eq-test".to_string(),
        species: vec!["A".to_string(), "B".to_string()],
        basis: EquivariantBasis {
            cutoff: 3.0,
            radial: vec![(1.0, 0.8), (0.8, 1.6), (0.6, 2.3)],
            l_max,
            pseudotensors,
        },
        channels: 3,
        layers,
        readout_hidden: vec![4],
        activation,
        members: 2,
        epochs: 0,
        learning_rate: 0.01,
        seed: 42,
    };
    let (Committee::Equivariant(c), _) = fit_equivariant(&[(config, -1.5)], &opts).unwrap() else {
        unreachable!("fit_equivariant returns Equivariant")
    };
    c
}

#[test]
fn fitting_rejects_geometry_that_prediction_rejects() {
    let mut coincident = sample_cluster();
    coincident.positions[3] = coincident.positions[1];
    let opts = EquivariantTrainOptions {
        name: "eq-test".to_string(),
        species: vec!["A".to_string(), "B".to_string()],
        basis: EquivariantBasis {
            cutoff: 3.0,
            radial: vec![(1.0, 0.8)],
            l_max: 1,
            pseudotensors: false,
        },
        channels: 2,
        layers: 1,
        readout_hidden: vec![2],
        activation: Activation::Tanh,
        members: 1,
        epochs: 0,
        learning_rate: 0.01,
        seed: 1,
    };
    let err = fit_equivariant(&[(coincident, -1.0)], &opts).unwrap_err();
    assert!(err.to_string().contains("coincide"), "{err}");
}

#[test]
fn equivariant_mpnn_exact_e3_symmetry_forces_and_parameter_gradients() {
    let config = sample_cluster();
    let cases = [
        (2, false, Activation::Silu, 2),
        (2, true, Activation::Tanh, 2),
        (1, true, Activation::Silu, 2),
        (0, false, Activation::Silu, 1),
    ];

    for (l_max, pseudotensors, activation, layers) in cases {
        let committee = build_untrained_committee(l_max, pseudotensors, activation, layers);
        committee.check().unwrap();
        let pred = committee.predict(&config).unwrap();

        // 1. Analytical forces match central finite differences to high precision.
        let h = 1e-6;
        for atom in 0..config.atoms() {
            for axis in 0..3 {
                let mut plus = config.clone();
                let mut minus = config.clone();
                plus.positions[atom][axis] += h;
                minus.positions[atom][axis] -= h;
                let fd = -(committee.predict(&plus).unwrap().energy
                    - committee.predict(&minus).unwrap().energy)
                    / (2.0 * h);
                let analytic = pred.forces[atom][axis];
                assert!(
                    (fd - analytic).abs() < 1e-7 * (1.0 + analytic.abs()),
                    "case ({l_max},{pseudotensors},{activation:?}) force atom {atom} axis {axis}: fd={fd} vs {analytic}"
                );
            }
        }

        // 2. Total force = 0 and total torque = 0.
        for axis in 0..3 {
            let sum_f: f64 = pred.forces.iter().map(|f| f[axis]).sum();
            assert!(sum_f.abs() < 1e-11, "net force[{axis}] = {sum_f}");
        }
        let mut torque = [0.0; 3];
        for (p, f) in config.positions.iter().zip(&pred.forces) {
            torque[0] += p[1] * f[2] - p[2] * f[1];
            torque[1] += p[2] * f[0] - p[0] * f[2];
            torque[2] += p[0] * f[1] - p[1] * f[0];
        }
        for (axis, t) in torque.iter().enumerate() {
            assert!(t.abs() < 1e-11, "net torque[{axis}] = {t}");
        }

        // 3. Exact E(3) symmetry: proper rotation + translation, inversion, and mirror reflection.
        let proper = rotation(0.83, 1.21, -0.47);
        let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let mirror = mat_mul(proper, [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        for (label, rot, shift) in [
            ("SO(3)+T", proper, [2.7, -4.1, 1.3]),
            ("inversion", inversion, [0.0, 0.0, 0.0]),
            ("reflection+T", mirror, [-1.5, 0.9, 3.2]),
        ] {
            let moved = transform_config(&config, rot, shift);
            let moved_pred = committee.predict(&moved).unwrap();
            assert!(
                (moved_pred.energy - pred.energy).abs() < 1e-11 * (1.0 + pred.energy.abs()),
                "{label} energy mismatch: {} vs {}",
                moved_pred.energy,
                pred.energy
            );
            for (atom, (&f_orig, &f_moved)) in
                pred.forces.iter().zip(&moved_pred.forces).enumerate()
            {
                let expected = mat_vec(rot, f_orig);
                for axis in 0..3 {
                    assert!(
                        (f_moved[axis] - expected[axis]).abs()
                            < 1e-11 * (1.0 + expected[axis].abs()),
                        "{label} force atom {atom} axis {axis}: {} vs {}",
                        f_moved[axis],
                        expected[axis]
                    );
                }
            }
            // Domain invariants must also be O(3)-invariant.
            let inv_orig = committee.basis.invariants(&config, committee.species.len());
            let inv_moved = committee.basis.invariants(&moved, committee.species.len());
            for (a, (vo, vm)) in inv_orig.iter().zip(&inv_moved).enumerate() {
                for (c, (xo, xm)) in vo.iter().zip(vm).enumerate() {
                    assert!(
                        (xo - xm).abs() < 1e-11 * (1.0 + xo.abs()),
                        "{label} invariant atom {a} comp {c}: {xo} vs {xm}"
                    );
                }
            }
        }

        // 4. Permutation equivariance (arbitrary atom reordering).
        let perm = [3, 0, 4, 1, 2];
        let permuted = Configuration::new(
            perm.iter().map(|&i| config.species[i]).collect(),
            perm.iter().map(|&i| config.positions[i]).collect(),
        )
        .unwrap();
        let perm_pred = committee.predict(&permuted).unwrap();
        assert!((perm_pred.energy - pred.energy).abs() < 1e-11 * (1.0 + pred.energy.abs()));
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            for axis in 0..3 {
                assert!(
                    (perm_pred.forces[new_idx][axis] - pred.forces[old_idx][axis]).abs()
                        < 1e-11 * (1.0 + pred.forces[old_idx][axis].abs())
                );
            }
        }

        // 5. Exact finite-difference check on EVERY parameter gradient of member 0.
        let mut net = committee.members[0].clone();
        let (_, _, analytic_params) = net.evaluate_with_gradients(&committee.basis, &config, true);
        let base_params = net.parameters();
        assert_eq!(analytic_params.len(), base_params.len());
        let eps = 1e-6;
        for idx in 0..base_params.len() {
            let mut p_plus = base_params.clone();
            let mut p_minus = base_params.clone();
            p_plus[idx] += eps;
            p_minus[idx] -= eps;
            net.set_parameters(&p_plus);
            let (ep, _, _) = net.evaluate_with_gradients(&committee.basis, &config, false);
            net.set_parameters(&p_minus);
            let (em, _, _) = net.evaluate_with_gradients(&committee.basis, &config, false);
            let fd = (ep - em) / (2.0 * eps);
            assert!(
                (fd - analytic_params[idx]).abs() < 1e-7 * (1.0 + analytic_params[idx].abs()),
                "case ({l_max},{pseudotensors}) param {idx}: fd={fd} vs {}",
                analytic_params[idx]
            );
        }

        // 6. Isolated atom (zero neighbors) evaluates cleanly with zero force.
        let single = Configuration::new(vec![0], vec![[1.0, -2.0, 3.0]]).unwrap();
        let single_pred = committee.predict(&single).unwrap();
        assert!(single_pred.energy.is_finite());
        assert_eq!(single_pred.forces, vec![[0.0; 3]]);
    }
}

#[test]
fn multi_hop_message_passing_resolves_dihedral_angles_beyond_cutoff() {
    // 4-atom chain 0-1-2-3 with fixed bond lengths r_01 = r_12 = r_23 = 1.0,
    // fixed bond angles theta_012 = theta_123 = 110 deg, and cutoff = 2.0.
    // Distance r_03 > 2.0 for all three dihedrals (180 deg, 90 deg, -90 deg),
    // so atoms 0 and 3 share no direct edge; only multi-hop equivariant message passing
    // distinguishes trans (180 deg) from gauche (90 deg), while O(3) invariance forces
    // enantiomers (+90 deg and -90 deg) to have identical energy.
    let chain = |dihedral: f64| {
        let theta = 110.0_f64.to_radians();
        let b = 1.0;
        let p1 = [0.0, 0.0, 0.0];
        let p2 = [b, 0.0, 0.0];
        let p0 = [b * theta.cos(), b * theta.sin(), 0.0];
        let p3 = [
            b - b * theta.cos(),
            b * theta.sin() * dihedral.cos(),
            b * theta.sin() * dihedral.sin(),
        ];
        // Verify r_03 > cutoff = 2.0 and r_02 = r_13 < 2.0.
        let dist = |a: [f64; 3], q: [f64; 3]| {
            ((a[0] - q[0]).powi(2) + (a[1] - q[1]).powi(2) + (a[2] - q[2]).powi(2)).sqrt()
        };
        assert!(dist(p0, p3) > 2.0, "r_03 = {}", dist(p0, p3));
        Configuration::new(vec![0, 0, 0, 0], vec![p0, p1, p2, p3]).unwrap()
    };

    let trans = chain(PI);
    let gauche_pos = chain(PI / 2.0);
    let gauche_neg = chain(-PI / 2.0);

    // Train on trans (-1.0) and +90 deg gauche (+1.0), never showing the mirror enantiomer
    // (-90 deg gauche). Multi-hop equivariant message passing fits the 4-body dihedral energy
    // across the 3-bond path even though r_03 > cutoff, while exact O(3) symmetry forces the
    // unseen mirror enantiomer to match +90 deg gauche to machine precision.
    let opts = EquivariantTrainOptions {
        name: "dihedral".to_string(),
        species: vec!["X".to_string()],
        basis: EquivariantBasis {
            cutoff: 2.0,
            radial: vec![(1.5, 1.0), (1.0, 1.6)],
            l_max: 2,
            pseudotensors: true,
        },
        channels: 4,
        layers: 2,
        readout_hidden: vec![6],
        activation: Activation::Silu,
        members: 1,
        epochs: 120,
        learning_rate: 0.03,
        seed: 7,
    };
    let (committee, _) =
        fit_equivariant(&[(trans.clone(), -1.0), (gauche_pos.clone(), 1.0)], &opts).unwrap();
    let e_trans = committee.predict(&trans).unwrap().energy;
    let e_gpos = committee.predict(&gauche_pos).unwrap().energy;
    let e_gneg = committee.predict(&gauche_neg).unwrap().energy;

    assert!(
        (e_trans + 1.0).abs() < 1e-2 && (e_gpos - 1.0).abs() < 1e-2,
        "2-layer equivariant MPNN should fit trans (-1) and gauche (+1): got {e_trans} and {e_gpos}"
    );
    assert!(
        (e_gpos - e_gneg).abs() < 1e-12 * (1.0 + e_gpos.abs()),
        "unseen mirror enantiomer must have identical energy under O(3): {e_gpos} vs {e_gneg}"
    );
}

/// Morse pair potential with equilibrium distance 1.1 and depth 1.0.
struct Morse;

impl Morse {
    fn pair(r: f64) -> (f64, f64) {
        let a = 1.5;
        let x = (-a * (r - 1.1)).exp();
        ((1.0 - x).powi(2) - 1.0, 2.0 * a * (1.0 - x) * x)
    }
}

impl Reference for Morse {
    fn name(&self) -> &str {
        "morse"
    }

    fn evaluate(&self, configuration: &Configuration) -> Result<(f64, Vec<[f64; 3]>), String> {
        let n = configuration.atoms();
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = [
                    configuration.positions[j][0] - configuration.positions[i][0],
                    configuration.positions[j][1] - configuration.positions[i][1],
                    configuration.positions[j][2] - configuration.positions[i][2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let (e, de) = Self::pair(r);
                energy += e;
                for axis in 0..3 {
                    let f = de * d[axis] / r;
                    forces[i][axis] += f;
                    forces[j][axis] -= f;
                }
            }
        }
        Ok((energy, forces))
    }
}

fn trimer(r1: f64, r2: f64, angle: f64) -> Configuration {
    Configuration::new(
        vec![0, 0, 0],
        vec![
            [0.0, 0.0, 0.0],
            [r1, 0.0, 0.0],
            [r2 * angle.cos(), r2 * angle.sin(), 0.0],
        ],
    )
    .unwrap()
}

#[test]
fn equivariant_committee_fits_trimer_gates_extrapolation_and_round_trips() {
    let mut data = Vec::new();
    for i in 0..4 {
        let r1 = 0.95 + 0.12 * i as f64;
        for j in 0..4 {
            let r2 = 0.95 + 0.12 * j as f64;
            for k in 0..3 {
                let angle = 0.9 + 0.45 * k as f64;
                let c = trimer(r1, r2, angle);
                let e = Morse.evaluate(&c).unwrap().0;
                data.push((c, e));
            }
        }
    }

    let options = EquivariantTrainOptions {
        name: "morse-eq".to_string(),
        species: vec!["X".to_string()],
        basis: EquivariantBasis {
            cutoff: 3.5,
            radial: vec![(2.0, 0.9), (2.0, 1.3), (1.5, 1.9), (1.0, 2.6)],
            l_max: 1,
            pseudotensors: false,
        },
        channels: 4,
        layers: 2,
        readout_hidden: vec![6],
        activation: Activation::Silu,
        members: 3,
        epochs: 260,
        learning_rate: 0.02,
        seed: 2026,
    };

    let (committee, errors) = fit_equivariant(&data, &options).unwrap();
    for (m, rmse) in errors.iter().enumerate() {
        assert!(*rmse < 0.08, "member {m} RMSE too high: {rmse}");
    }

    // Deterministic for the same seed & bit-for-bit JSON round-trip.
    let (again, _) = fit_equivariant(&data, &options).unwrap();
    assert_eq!(committee, again);
    let back = Committee::from_json(&committee.to_json()).unwrap();
    assert_eq!(back, committee);

    let in_domain = trimer(1.08, 1.15, 1.25);
    assert_eq!(
        back.predict(&in_domain).unwrap(),
        committee.predict(&in_domain).unwrap()
    );

    // Runtime gate accepts inside domain with Epistemic grade and falls back outside.
    let gate = Gate {
        max_energy_sigma_per_atom: 0.15,
        max_force_sigma: 0.6,
        domain_margin: 0.1,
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

    let eval_in = runtime.evaluate(&in_domain).unwrap();
    assert_eq!(eval_in.provenance, Provenance::Neural);
    assert!(!eval_in.err.is_exact());
    assert_eq!(
        eval_in.err.epi.sources,
        [EpiSource::NeuralPotential {
            model: "morse-eq".to_string()
        }]
    );
    let exact_in = Morse.evaluate(&in_domain).unwrap().0;
    assert!(
        (eval_in.energy - exact_in).abs() < 0.12,
        "in-domain energy {} vs exact {exact_in}",
        eval_in.energy
    );

    // Compressed configuration far outside training domain triggers OutOfDomain -> fallback.
    let compressed = trimer(0.55, 0.55, 1.0);
    let eval_out = runtime.evaluate(&compressed).unwrap();
    assert!(matches!(
        eval_out.provenance,
        Provenance::Fallback {
            ref name,
            reason: Violation::OutOfDomain { .. }
        } if name == "morse"
    ));

    // Without a fallback, out-of-domain is a hard error.
    let strict = Runtime {
        committee: committee.clone(),
        gate,
        fallback: None,
    };
    assert!(matches!(
        strict.evaluate(&compressed),
        Err(NeuralError::Rejected {
            ref model,
            reason: Violation::OutOfDomain { .. }
        }) if model == "morse-eq"
    ));

    // RuntimeSpec serialization + surface `.weyl` gate integration works seamlessly.
    let mut spec = RuntimeSpec {
        committee: committee.clone(),
        gate,
        fallback: None,
        units: Some(ModelUnits {
            energy: "eV".into(),
            length: "Å".into(),
        }),
    };
    spec.apply_surface_gate(&SurfaceGatePolicy {
        target: "E".into(),
        quantity: GateQuantity::Energy,
        component: None,
        threshold: 1e-9,
        unit: Some("eV/atom".into()),
        otherwise: None,
    })
    .unwrap();
    let spec_json = serde_json::to_string(&spec).unwrap();
    let built = RuntimeSpec::from_json(&spec_json).unwrap().build().unwrap();
    // Tight surface hard threshold rejects even in-domain when committee spread > 1e-9.
    assert!(matches!(
        built.evaluate(&in_domain),
        Err(NeuralError::Rejected {
            reason: Violation::EnergySpread { .. },
            ..
        })
    ));

    // Malformed equivariant committee is refused.
    let mut broken = committee;
    let Committee::Equivariant(ref mut eq) = broken else {
        unreachable!()
    };
    eq.members[0].layers[0].radial_weights[0].pop();
    assert!(matches!(
        Committee::from_json(&broken.to_json()),
        Err(NeuralError::Format(_))
    ));
}
