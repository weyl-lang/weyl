//! The KIR operators on a case small enough to check by hand: one qubit in the
//! computational basis, where `X = (a=1, b=0)`, `Z = (a=0, b=1)` and `Y = i·(a=1, b=1)`
//! in the transition form `P|s⟩ = i^φ (−1)^{b·s} |s ⊕ a⟩`.

use num_bigint::BigUint;
use smol_str::SmolStr;
use weyl_cas::{
    CasError, KirMachine, KirOp, KirValue, Layout, MemBudget, QTerm, Sector, Source, SourceRef,
    SpillDir, Stream, StreamId, TermSink, VecTermSink,
};
use weyl_num::{Fp, PrimeId, Rational};
use weyl_types::Trunc;

const P: [PrimeId; 2] = [PrimeId(0), PrimeId(1)];

fn c(v: i64) -> Vec<Fp> {
    P.iter().map(|&p| Fp::from_i64(v, p)).collect()
}

fn layout() -> Layout {
    Layout {
        vars: vec![SmolStr::new("x"), SmolStr::new("y")],
        state_bytes: 1,
    }
}

/// Template 0: `x·X`, 1: `y·Z`, 2: `Y`, 3: `x·X + y·Z`.
struct Paulis;

impl Source for Paulis {
    fn load(&self, src: &SourceRef, sink: &mut dyn TermSink<Fp>) -> Result<(), CasError> {
        let l = layout();
        let x = (c(1), l.operator_mono(&[1, 0], &[1], &[0]), false);
        let z = (c(1), l.operator_mono(&[0, 1], &[0], &[1]), false);
        let y = (c(1), l.operator_mono(&[0, 0], &[1], &[1]), true);
        let terms = match src.template_index {
            0 => vec![x],
            1 => vec![z],
            2 => vec![y],
            3 => vec![x, z],
            other => return Err(CasError::Source(format!("no template {other}"))),
        };
        for (coeff, mono, imaginary) in terms {
            sink.push_flagged(&coeff, &mono, imaginary);
        }
        Ok(())
    }
}

fn machine(source: &Paulis) -> KirMachine<'_> {
    // Q counts the qubit when it is 1.
    let q = vec![QTerm {
        dep: vec![1],
        sign_flip: false,
        cost: 1,
    }];
    KirMachine::new(
        layout(),
        q,
        source,
        2,
        MemBudget::default(),
        SpillDir::default(),
    )
}

fn load(m: &mut KirMachine<'_>, template: usize) -> StreamId {
    m.run(&KirOp::Load(SourceRef {
        model_name: "paulis".into(),
        template_index: template,
    }))
    .unwrap()
}

fn state(m: &mut KirMachine<'_>, terms: &[(i64, [u8; 2], u8, bool)]) -> StreamId {
    let mut sink = VecTermSink::new(2);
    for (v, exps, bit, imaginary) in terms {
        sink.push_flagged(&c(*v), &layout().state_mono(exps, &[*bit]), *imaginary);
    }
    m.insert(sink.finish()).unwrap()
}

/// `(coefficient, monomial, imaginary)` of every term.
fn terms(s: &Stream<Fp>) -> Vec<(Vec<Fp>, Vec<u8>, bool)> {
    s.iter()
        .map(|r| (r.coeff.to_vec(), r.mono.to_vec(), r.is_imaginary()))
        .collect()
}

#[test]
fn multiply_is_the_pauli_algebra() {
    let source = Paulis;
    let mut m = machine(&source);
    let (x, z, y) = (load(&mut m, 0), load(&mut m, 1), load(&mut m, 2));
    let l = layout();

    // X Z = −i Y: the word (a=1, b=1) with no phase, at the monomial x y.
    let xz = m.run(&KirOp::Multiply(x, z)).unwrap();
    assert_eq!(
        terms(m.stream(xz).unwrap()),
        [(c(1), l.operator_mono(&[1, 1], &[1], &[1]), false)]
    );
    // Z X = −X Z.
    let zx = m.run(&KirOp::Multiply(z, x)).unwrap();
    assert_eq!(
        terms(m.stream(zx).unwrap()),
        [(c(-1), l.operator_mono(&[1, 1], &[1], &[1]), false)]
    );
    // Y² = 1, X² = x², and (xX + yZ)² = x² + y² with the cross terms cancelled.
    let yy = m.run(&KirOp::Multiply(y, y)).unwrap();
    assert_eq!(
        terms(m.stream(yy).unwrap()),
        [(c(1), l.operator_mono(&[0, 0], &[0], &[0]), false)]
    );
    let v = load(&mut m, 3);
    let vv = m.run(&KirOp::Multiply(v, v)).unwrap();
    assert_eq!(
        terms(m.stream(vv).unwrap()),
        [
            (c(1), l.operator_mono(&[0, 2], &[0], &[0]), false),
            (c(1), l.operator_mono(&[2, 0], &[0], &[0]), false),
        ]
    );
    // X Y = i Z: the imaginary component of (a=0, b=1).
    let xy = m.run(&KirOp::Multiply(x, y)).unwrap();
    assert_eq!(
        terms(m.stream(xy).unwrap()),
        [(c(1), l.operator_mono(&[1, 0], &[0], &[1]), true)]
    );
}

#[test]
fn apply_project_truncate_and_reconstruct() {
    let source = Paulis;
    let mut m = machine(&source);
    let l = layout();
    let y = load(&mut m, 2);
    // Y|0⟩ = i|1⟩ and Y|1⟩ = −i|0⟩; on 3|0⟩ + 5i|1⟩: 3i|1⟩ + 5|0⟩.
    let s = state(&mut m, &[(3, [0, 0], 0, false), (5, [0, 0], 1, true)]);
    let ys = m.run(&KirOp::Apply(y, s)).unwrap();
    assert_eq!(
        terms(m.stream(ys).unwrap()),
        [
            (c(5), l.state_mono(&[0, 0], &[0]), false),
            (c(3), l.state_mono(&[0, 0], &[1]), true),
        ]
    );
    // Y is an involution on states too.
    let back = m.run(&KirOp::Apply(y, ys)).unwrap();
    assert_eq!(m.stream(back).unwrap(), m.stream(s).unwrap());

    // (xX + yZ)² |0⟩ = (x² + y²)|0⟩, and T_{+1} then T_{−1} keeps only the x² part.
    let v = load(&mut m, 3);
    let zero = state(&mut m, &[(1, [0, 0], 0, false)]);
    let once = m.run(&KirOp::Apply(v, zero)).unwrap();
    let sector = |q| Sector {
        label: format!("Q = {q}"),
        quasiparticle_number: Some(q),
    };
    let up = m.run(&KirOp::Project(once, sector(1))).unwrap();
    assert_eq!(
        terms(m.stream(up).unwrap()),
        [(c(1), l.state_mono(&[1, 0], &[1]), false)]
    );
    let twice = m.run(&KirOp::Apply(v, up)).unwrap();
    let down = m.run(&KirOp::Project(twice, sector(0))).unwrap();
    assert_eq!(
        terms(m.stream(down).unwrap()),
        [(c(1), l.state_mono(&[2, 0], &[0]), false)]
    );
    assert_eq!(m.amplitude(down, &[2, 0], &[0], &P).unwrap(), (c(1), c(0)));
    assert_eq!(m.amplitude(down, &[0, 2], &[0], &P).unwrap(), (c(0), c(0)));

    // Truncation at total order 3 in (x, y): of the nine terms of V³|0⟩ … none survive,
    // while V²|0⟩ is untouched; a box truncation x² removes the x² term only.
    let v2 = m.run(&KirOp::Apply(v, once)).unwrap();
    let v3 = m.run(&KirOp::Apply(v, v2)).unwrap();
    let total = Trunc::total_trunc(&["x", "y"], 3);
    let cut = m.run(&KirOp::Truncate(v3, total.clone())).unwrap();
    assert!(m.stream(cut).unwrap().is_empty());
    let kept = m.run(&KirOp::Truncate(v2, total)).unwrap();
    assert_eq!(m.stream(kept).unwrap(), m.stream(v2).unwrap());
    let boxed = m
        .run(&KirOp::Truncate(v2, Trunc::box_trunc(&[("x", 2)])))
        .unwrap();
    assert_eq!(
        terms(m.stream(boxed).unwrap()),
        [(c(1), l.state_mono(&[0, 2], &[0]), false)]
    );

    // Reconstruct: the coefficients are residues of D · value.
    m.set_denominator(BigUint::from(4u32));
    let r = state(&mut m, &[(-6, [1, 0], 0, false), (1, [0, 1], 1, true)]);
    let KirValue::Table(table) = m.exec(&KirOp::Reconstruct(r)).unwrap() else {
        panic!("a table");
    };
    assert_eq!(table.len(), 2);
    assert_eq!(
        (table[0].value.clone(), table[0].imaginary),
        (Rational::new_i64(1, 4).unwrap(), true)
    );
    assert_eq!(
        (table[1].value.clone(), table[1].imaginary),
        (Rational::new_i64(-3, 2).unwrap(), false)
    );
    assert!(matches!(
        m.run(&KirOp::Reconstruct(r)),
        Err(CasError::NotAStream)
    ));
}

#[test]
fn misuse_is_an_error() {
    let source = Paulis;
    let mut m = machine(&source);
    let x = load(&mut m, 0);
    let s = state(&mut m, &[(1, [0, 0], 0, false)]);
    // A state where an operator is expected, and the reverse.
    assert!(matches!(
        m.run(&KirOp::Multiply(x, s)),
        Err(CasError::Layout { .. })
    ));
    assert!(matches!(
        m.run(&KirOp::Apply(s, s)),
        Err(CasError::Layout { .. })
    ));
    assert!(matches!(
        m.run(&KirOp::Normalize(StreamId(99))),
        Err(CasError::UnknownStream(99))
    ));
    m.release(x);
    assert!(matches!(
        m.run(&KirOp::Normalize(x)),
        Err(CasError::UnknownStream(_))
    ));
    assert!(matches!(
        m.run(&KirOp::Load(SourceRef {
            model_name: "paulis".into(),
            template_index: 9
        })),
        Err(CasError::Source(_))
    ));
    // Exponents are bytes: x^200 · x^200 does not fit.
    let mut big = VecTermSink::new(2);
    big.push(&c(1), &layout().operator_mono(&[200, 0], &[1], &[0]));
    let big = m.insert(big.finish()).unwrap();
    assert!(matches!(
        m.run(&KirOp::Multiply(big, big)),
        Err(CasError::ExponentOverflow)
    ));
}
