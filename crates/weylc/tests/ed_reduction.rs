//! The stabilizer reduction and sector solver against a brute-force diagonalization of the
//! unreduced microscopic Hamiltonian in the full 2^N computational basis (the
//! unreduced control is confined to small sizes).
//!
//! The reference below shares nothing with the reduction: it applies the microscopic Pauli
//! terms to full state vectors, and selects sectors by projecting with the microscopic
//! symmetry operators themselves.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_oracle::dd::Dd;
use weyl_oracle::ed::{
    BlockHamiltonian, LanczosOpts, LinOp, Momentum, MomentumBasis, MomentumProjector, Reference,
    Sector, SectorHamiltonian, lowest_eigenvalue,
};
use weyl_oracle::micro::{CssType, MicroModel, Reduced, eval_poly};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn toric() -> (weyl_hir::SirModel, weyl_hir::Lattice) {
    let mut sources = weyl_syntax::SourceMap::new();
    let file = sources.add_file("toric_boundary.weyl", TORIC);
    let parsed = weyl_syntax::parse(TORIC, file);
    let elab = weyl_hir::elaborate(&parsed.syntax(), file);
    assert!(
        !elab
            .diagnostics
            .iter()
            .any(weyl_syntax::Diagnostic::is_error),
        "{:?}",
        elab.diagnostics
    );
    let (sir, _) = weyl_hir::lower_to_sir(&elab.module);
    (sir, elab.module.lattice.clone())
}

fn point(j: i64, x: (i64, i64), k1: (i64, i64), k2: (i64, i64)) -> BTreeMap<SmolStr, Rational> {
    let q = |(n, d): (i64, i64)| Rational::new_i64(n, d).unwrap();
    [
        ("J", Rational::from_i64(j)),
        ("x", q(x)),
        ("κ₁", q(k1)),
        ("κ₂", q(k2)),
    ]
    .into_iter()
    .map(|(n, v)| (SmolStr::new(n), v))
    .collect()
}

// ---------------------------------------------------------------------------
// Brute-force reference in the full computational basis
// ---------------------------------------------------------------------------

struct Full {
    n: usize,
    /// `(coefficient, flip mask, sign mask)`.
    terms: Vec<(f64, usize, usize)>,
}

impl Full {
    fn apply(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for &(c, flip, sign) in &self.terms {
            for (b, &amp) in v.iter().enumerate() {
                let s = if (b & sign).count_ones() % 2 == 1 {
                    -c
                } else {
                    c
                };
                out[b ^ flip] += s * amp;
            }
        }
        out
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Lowest eigenvalue of `h` in the range of `project`, by Lanczos with full
/// reorthogonalization and reprojection at every step.
fn reference_lowest(h: &Full, project: &dyn Fn(&[f64]) -> Vec<f64>) -> f64 {
    let dim = 1usize << h.n;
    // A fixed pseudo-random start with weight everywhere.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let start: Vec<f64> = (0..dim)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let mut v = project(&start);
    let norm = dot(&v, &v).sqrt();
    assert!(norm > 1e-9, "empty sector");
    v.iter_mut().for_each(|x| *x /= norm);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut lowest = f64::INFINITY;
    for m in 1..=160 {
        let mut w = project(&h.apply(&v));
        alpha.push(dot(&w, &v));
        basis.push(v);
        for _ in 0..2 {
            for b in &basis {
                let c = dot(&w, b);
                w.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
            }
        }
        let b = dot(&w, &w).sqrt();
        // Lowest eigenvalue of the tridiagonal matrix by bisection on the Sturm count.
        let (mut lo, mut hi) = (-1e3, 1e3);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            let mut count = 0;
            let mut d = 1.0f64;
            for i in 0..m {
                let off = if i == 0 {
                    0.0
                } else {
                    beta[i - 1] * beta[i - 1]
                };
                d = alpha[i] - mid - off / if d == 0.0 { 1e-300 } else { d };
                if d < 0.0 {
                    count += 1;
                }
            }
            if count >= 1 { hi = mid } else { lo = mid }
        }
        let theta = 0.5 * (lo + hi);
        let done = (theta - lowest).abs() < 1e-13 && m > 8;
        lowest = theta;
        if done || b < 1e-12 {
            break;
        }
        beta.push(b);
        v = w.iter().map(|x| x / b).collect();
    }
    lowest
}

struct Setup {
    model: MicroModel,
    full: Full,
    /// Conserved terms as `(is X type, mask, eigenvalue)`.
    conserved: Vec<(bool, usize, f64)>,
    wilson_top: usize,
}

fn setup(l: i32, w: i32, at: &BTreeMap<SmolStr, Rational>) -> Setup {
    let (sir, lattice) = toric();
    let model = MicroModel::place(&sir, &lattice, l, w).unwrap();
    assert_eq!(model.n_qubits as i32, (2 * w + 2) * l);
    let mut terms = Vec::new();
    let mut active = Vec::new();
    for t in &model.terms {
        let c = eval_poly(&t.coeff, at).unwrap();
        if c.is_zero() {
            continue;
        }
        terms.push((c.to_f64(), t.x as usize, t.z as usize));
        active.push((t, c.to_f64()));
    }
    let anti = |a: &weyl_oracle::micro::MicroTerm, b: &weyl_oracle::micro::MicroTerm| {
        ((a.x & b.z).count_ones() + (a.z & b.x).count_ones()) % 2 == 1
    };
    let conserved = active
        .iter()
        .filter(|(t, _)| active.iter().all(|(u, _)| !anti(t, u)))
        .map(|(t, c)| {
            let is_x = t.css_type() == Some(CssType::X);
            (
                is_x,
                (t.x | t.z) as usize,
                if *c < 0.0 { 1.0 } else { -1.0 },
            )
        })
        .collect();
    let wilson_top = (0..l).fold(0usize, |acc, x| {
        acc | 1usize << model.sites[&(x, w, SmolStr::new("h"))]
    });
    Setup {
        full: Full {
            n: model.n_qubits,
            terms,
        },
        model,
        conserved,
        wilson_top,
    }
}

impl Setup {
    /// Projector onto: every conserved term at its lowest-energy eigenvalue, the top Wilson
    /// loop at `wilson`, and momentum `0` or `π`.
    fn projector(&self, wilson: f64, pi: bool) -> impl Fn(&[f64]) -> Vec<f64> + '_ {
        let n = self.full.n;
        let l = self.model.l as usize;
        // Translation as a permutation of basis states.
        let perm: Vec<usize> = (0..1usize << n)
            .map(|b| (0..n).fold(0usize, |acc, q| acc | (b >> q & 1) << self.model.shift[q]))
            .collect();
        move |v: &[f64]| {
            let mut out = v.to_vec();
            for &(is_x, mask, e) in &self.conserved {
                if is_x {
                    out = (0..out.len())
                        .map(|b| 0.5 * (out[b] + e * out[b ^ mask]))
                        .collect();
                } else {
                    for (b, x) in out.iter_mut().enumerate() {
                        let value = if (b & mask).count_ones() % 2 == 1 {
                            -1.0
                        } else {
                            1.0
                        };
                        if value != e {
                            *x = 0.0;
                        }
                    }
                }
            }
            for (b, x) in out.iter_mut().enumerate() {
                let value = if (b & self.wilson_top).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                };
                if value != wilson {
                    *x = 0.0;
                }
            }
            let mut acc = out.clone();
            let mut cur = out;
            for j in 1..l {
                let mut next = vec![0.0; cur.len()];
                for (b, &x) in cur.iter().enumerate() {
                    next[perm[b]] = x;
                }
                cur = next;
                let s = if pi && j % 2 == 1 { -1.0 } else { 1.0 };
                acc.iter_mut().zip(&cur).for_each(|(a, c)| *a += s * c);
            }
            acc.iter_mut().for_each(|a| *a /= l as f64);
            acc
        }
    }
}

/// Reduced-sector energy at `at`: `reference` picks the sector, `momentum` the block.
fn reduced_energy(
    s: &Setup,
    at: &BTreeMap<SmolStr, Rational>,
    reference: &Reference,
    momentum: Momentum,
) -> (f64, i8, f64) {
    let red = Reduced::new(&s.model, at).unwrap();
    let sector = Sector::of(&red, reference, at).unwrap();
    let h = SectorHamiltonian::<Dd>::new(&red, &sector, at).unwrap();
    let perm = sector
        .translation(red.translation.as_ref().expect("translation covariant"))
        .expect("translation preserves the sector");
    let start = sector.reference_state::<Dd>(&red).unwrap();
    // The same eigenvalue two ways: in the basis of translation orbits (what the protocol
    // uses), and in the whole sector with a momentum projector.
    let basis = MomentumBasis::new(&perm, s.model.l as usize, momentum).unwrap();
    let block = BlockHamiltonian::<Dd>::new(&red, &sector, &basis, at).unwrap();
    assert!(block.dim() < h.dim());
    let in_block =
        lowest_eigenvalue(&block, basis.project(&start), None, &LanczosOpts::default()).unwrap();
    let proj = MomentumProjector::new(perm, s.model.l as usize, momentum).unwrap();
    let e = lowest_eigenvalue(&h, start, Some(&proj), &LanczosOpts::default()).unwrap();
    assert!(e.converged && in_block.converged, "{e:?} {in_block:?}");
    assert!(
        (e.value - in_block.value).to_f64().abs() < 1e-24,
        "orbit basis {:?} vs projector {:?}",
        in_block.value,
        e.value
    );
    assert_eq!(sector.symmetry_values.len(), 1, "one Wilson-loop symmetry");
    (e.value.to_f64(), sector.symmetry_values[0], e.error)
}

fn check(l: i32, w: i32, at: &BTreeMap<SmolStr, Rational>) {
    let s = setup(l, w, at);
    let red = Reduced::new(&s.model, at).unwrap();
    // Deep stars and all plaquettes are conserved: W·L of each; two qubits per cell remain.
    assert_eq!(
        (red.rank_x, red.rank_z),
        ((w * l) as usize, (w * l) as usize)
    );
    assert_eq!(red.n_eff, 2 * l as usize);

    let particle = Reference::Particle {
        template: "P".into(),
    };
    let mut cases = vec![
        (Reference::Vacuum, Momentum::Zero, 1.0, false),
        (particle.clone(), Momentum::Zero, -1.0, false),
    ];
    if l % 2 == 0 {
        cases.push((particle, Momentum::Pi, -1.0, true));
    }
    for (reference, momentum, wilson, pi) in cases {
        let (reduced, symmetry, err) = reduced_energy(&s, at, &reference, momentum);
        assert_eq!(
            f64::from(symmetry),
            wilson,
            "{reference:?} sits at W_top = {wilson}"
        );
        let exact = reference_lowest(&s.full, &s.projector(wilson, pi));
        assert!(
            (reduced - exact).abs() < 1e-9,
            "L={l} W={w} {reference:?} {momentum:?}: reduced {reduced} vs full {exact} (solver error {err:e})"
        );
    }
}

#[test]
fn reduced_sectors_match_full_space_small() {
    // 12 qubits; couplings far from small, so nothing perturbative is being relied on.
    check(3, 1, &point(2, (3, 10), (1, 5), (1, 10)));
    check(3, 1, &point(1, (1, 4), (3, 10), (1, 7)));
}

#[test]
fn reduced_sectors_match_full_space_with_momentum_pi() {
    // 16 qubits on an even ring, where momentum π exists.
    check(4, 1, &point(2, (1, 5), (1, 4), (1, 8)));
}

#[test]
fn reduction_is_independent_of_the_height() {
    // The deep rows are frozen, so the reduced spectrum above the bulk constant does not
    // depend on W.
    let at = point(2, (1, 5), (1, 4), (1, 8));
    let bulk = |l: i64, w: i64| -(2.0 * (2 * w + 1) as f64 * l as f64);
    let e1 = reduced_energy(&setup(3, 1, &at), &at, &Reference::Vacuum, Momentum::Zero).0;
    let e2 = reduced_energy(&setup(3, 2, &at), &at, &Reference::Vacuum, Momentum::Zero).0;
    assert!(
        ((e1 - bulk(3, 1)) - (e2 - bulk(3, 2))).abs() < 1e-12,
        "{e1} {e2}"
    );
}

#[test]
fn reduced_sectors_match_full_space_with_negative_couplings() {
    // Signs of the perturbation are not special: a ray with κ₂ < 0, at J = 1 and J = 2.
    check(4, 1, &point(1, (1, 20), (1, 10), (-1, 10)));
    check(4, 1, &point(2, (-1, 8), (1, 6), (-1, 5)));
}
