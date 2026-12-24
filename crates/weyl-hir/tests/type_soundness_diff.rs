//! Differential judge for the type checker.
//!
//! Random programs on the 8 qubits of a boundary strip (dangling and bottom-row edges of a
//! cylinder of circumference 4) are sent through `elaborate`;
//! everything the checker claims about them — Hermiticity, vanishing commutators, trivial
//! anyon charge, conserved stabilizers — is compared against exact dense `2⁸ × 2⁸` matrices
//! over the Gaussian integers, built here from the textbook definitions without using any of
//! the compiler's Pauli algebra. A single false positive fails the test.

use weyl_hir::elaborate;
use weyl_num::DetRng;
use weyl_syntax::{DiagCode, FileId, parse};
use weyl_types::{ChargeSet, Herm};

const N: usize = 8;
const DIM: usize = 1 << N;
/// Circumference: wide enough that a two-cell term and a two-cell stabilizer never wrap
/// around and meet twice.
const L: i32 = 4;

/// Gaussian integer.
type C = (i64, i64);

fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// Dense row-major matrix.
#[derive(Clone, PartialEq, Eq)]
struct Mat<const D: usize = DIM>(Vec<C>);

impl<const D: usize> Mat<D> {
    fn zero() -> Self {
        Mat(vec![(0, 0); D * D])
    }

    fn add_scaled(&mut self, other: &Self, c: C) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            let p = cmul(*b, c);
            *a = (a.0 + p.0, a.1 + p.1);
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..D {
            for k in 0..D {
                let a = self.0[i * D + k];
                if a == (0, 0) {
                    continue;
                }
                for j in 0..D {
                    let b = rhs.0[k * D + j];
                    if b != (0, 0) {
                        let p = cmul(a, b);
                        let slot = &mut out.0[i * D + j];
                        *slot = (slot.0 + p.0, slot.1 + p.1);
                    }
                }
            }
        }
        out
    }

    fn dagger(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..D {
            for j in 0..D {
                let (re, im) = self.0[i * D + j];
                out.0[j * D + i] = (re, -im);
            }
        }
        out
    }

    fn neg(&self) -> Self {
        Mat(self.0.iter().map(|&(a, b)| (-a, -b)).collect())
    }

    fn is_zero(&self) -> bool {
        self.0.iter().all(|&c| c == (0, 0))
    }

    fn commutator(&self, rhs: &Self) -> Self {
        let mut out = self.mul(rhs);
        out.add_scaled(&rhs.mul(self), (-1, 0));
        out
    }
}

/// Qubit numbering of the boundary strip: dangling edges, then the bottom row of edges.
fn qubit(sub: &str, x: i32, y: i32) -> usize {
    let x = x.rem_euclid(L) as usize;
    match (sub, y) {
        ("d", 0) => x,
        ("h", 0) => L as usize + x,
        other => panic!("no such site {other:?}"),
    }
}

/// Matrix of an ordered product of single-qubit Paulis, by acting on each basis state.
fn word(factors: &[(char, usize)]) -> Mat {
    let mut out = Mat::zero();
    for col in 0..DIM {
        let mut state = col;
        let mut amp: C = (1, 0);
        // The rightmost factor acts first.
        for &(axis, q) in factors.iter().rev() {
            let bit = (state >> q) & 1;
            match axis {
                'x' => state ^= 1 << q,
                'z' => {
                    if bit == 1 {
                        amp = cmul(amp, (-1, 0));
                    }
                }
                'y' => {
                    // Y|0⟩ = i|1⟩, Y|1⟩ = −i|0⟩.
                    amp = cmul(amp, if bit == 0 { (0, 1) } else { (0, -1) });
                    state ^= 1 << q;
                }
                _ => unreachable!(),
            }
        }
        out.0[state * DIM + col] = amp;
    }
    out
}

/// The stabilizers that meet the strip, from their textbook definitions, restricted to it:
/// `(family, row, matrix)`. A program term `K` acts on the strip only, so `[K, S] = 0` on the
/// full lattice exactly when it holds for the restriction of `S`.
fn stabilizers() -> Vec<(&'static str, i32, Mat)> {
    let mut out = Vec::new();
    for x in 0..L {
        // Bottom star: both horizontal edges, the dangling edge (and the vertical edge above,
        // which is outside the strip).
        out.push((
            "A_v",
            0,
            word(&[
                ('x', qubit("h", x - 1, 0)),
                ('x', qubit("h", x, 0)),
                ('x', qubit("d", x, 0)),
            ]),
        ));
        // Bottom plaquette: of its four edges only the bottom one is in the strip.
        out.push(("B_p", 0, word(&[('z', qubit("h", x, 0))])));
        // Truncated boundary plaquette.
        out.push((
            "P_j",
            0,
            word(&[
                ('z', qubit("d", x, 0)),
                ('z', qubit("h", x, 0)),
                ('z', qubit("d", x + 1, 0)),
            ]),
        ));
    }
    out
}

/// One random boundary term: optional factor `i`, then Pauli factors on sites near cell `j`.
#[derive(Clone, Debug)]
struct Term {
    imaginary: bool,
    factors: Vec<(char, &'static str, i32)>,
}

const SITES: [(&str, i32); 4] = [("d", 0), ("d", 1), ("h", 0), ("h", 1)];

impl Term {
    fn random(rng: &mut DetRng) -> Self {
        let len = 1 + rng.gen_range(3) as usize;
        Term {
            imaginary: rng.gen_range(4) == 0,
            factors: (0..len)
                .map(|_| {
                    let (sub, dx) = SITES[rng.gen_range(SITES.len() as u64) as usize];
                    (['x', 'y', 'z'][rng.gen_range(3) as usize], sub, dx)
                })
                .collect(),
        }
    }

    fn source(&self) -> String {
        let mut out = String::new();
        if self.imaginary {
            out.push_str("i ");
        }
        for (axis, sub, dx) in &self.factors {
            let sup = match axis {
                'x' => 'ˣ',
                'y' => 'ʸ',
                _ => 'ᶻ',
            };
            let site = if *dx == 0 {
                format!("{sub}_j")
            } else {
                format!("{sub}_{{j+{dx}}}")
            };
            out.push_str(&format!("σ{sup}_{{{site}}} "));
        }
        out.trim_end().to_string()
    }

    fn matrix(&self, j: i32) -> Mat {
        let factors: Vec<(char, usize)> = self
            .factors
            .iter()
            .map(|(axis, sub, dx)| (*axis, qubit(sub, j + dx, 0)))
            .collect();
        let mut m = Mat::zero();
        m.add_scaled(
            &word(&factors),
            if self.imaginary { (0, 1) } else { (1, 0) },
        );
        m
    }
}

fn coefficient(rng: &mut DetRng) -> (String, C) {
    if rng.gen_range(5) == 0 {
        ("i".to_string(), (0, 1))
    } else {
        let n = 1 + rng.gen_range(3) as i64;
        (n.to_string(), (n, 0))
    }
}

struct Tally {
    herm: usize,
    anti: usize,
    comm_zero: usize,
    comm_nonzero: usize,
    neutral: usize,
    charged: usize,
    conserved_rows: usize,
    broken_rows: usize,
}

#[test]
fn checker_claims_agree_with_dense_matrices_on_random_programs() {
    let mut rng = DetRng::from_u64(0x5EED_D1FF);
    let stabs = stabilizers();
    // Stars commute with the truncated boundary plaquettes.
    for (fa, _, a) in &stabs {
        for (fb, _, b) in &stabs {
            if *fa != "B_p" && *fb != "B_p" {
                assert!(a.commutator(b).is_zero());
            }
        }
    }

    let mut tally = Tally {
        herm: 0,
        anti: 0,
        comm_zero: 0,
        comm_nonzero: 0,
        neutral: 0,
        charged: 0,
        conserved_rows: 0,
        broken_rows: 0,
    };
    const CASES: usize = 160;
    for case in 0..CASES {
        let (ta, tb) = (Term::random(&mut rng), Term::random(&mut rng));
        let ((ca_src, ca), (cb_src, cb)) = (coefficient(&mut rng), coefficient(&mut rng));
        let sign = if rng.gen_range(2) == 0 { "+" } else { "−" };
        let sign_c: C = if sign == "+" { (1, 0) } else { (-1, 0) };
        let src = format!(
            "\
given  Λ  : square lattice on a cylinder (circumference L, height W)
given  ∂Λ : boundary of Λ at y = 0 with dangling edges d_j
given  σ  : qubit on edges(Λ)
define A_v ≔ ∏_{{l ∋ v}} σˣ_l for v ∈ vertices(Λ)
define B_p ≔ ∏_{{l ∈ ∂p}} σᶻ_l for p ∈ plaquettes(Λ)
define P_j ≔ σᶻ_{{d_j}} σᶻ_{{h_j}} σᶻ_{{d_{{j+1}}}} for j ∈ cells(∂Λ)
given  𝒞 : topological order D(ℤ₂) with e ↔ A_v = −1, m ↔ B_p = −1 or P_j = −1
define Ta_j ≔ {} for j ∈ cells(∂Λ)
define Tb_j ≔ {} for j ∈ cells(∂Λ)
define K ≔ {ca_src} Σ_j Ta_j {sign} {cb_src} Σ_j Tb_j
claim  [Ta_j, Tb_j] = 0
claim  K conserves A_v, B_p, P_j
",
            ta.source(),
            tb.source()
        );
        let parsed = parse(&src, FileId(0));
        assert!(
            parsed.diagnostics.is_empty(),
            "case {case}:\n{src}\n{:?}",
            parsed.diagnostics
        );
        let res = elaborate(&parsed.syntax(), FileId(0));
        let unexpected: Vec<_> = res
            .diagnostics
            .iter()
            .filter(|d| !matches!(d.code, DiagCode::E0341 | DiagCode::E0320))
            .collect();
        assert!(
            unexpected.is_empty(),
            "case {case}:\n{src}\n{unexpected:#?}"
        );
        let hir = &res.module;

        // Exact matrices of the program's operators.
        let (ma, mb): (Vec<Mat>, Vec<Mat>) = (0..L).map(|j| (ta.matrix(j), tb.matrix(j))).unzip();
        let mut k = Mat::zero();
        for j in 0..L as usize {
            k.add_scaled(&ma[j], ca);
            k.add_scaled(&mb[j], cmul(cb, sign_c));
        }

        // 1. Hermiticity claims.
        let op_of = |name: &str| {
            let typed = hir
                .types
                .named_types
                .get(name)
                .unwrap_or_else(|| panic!("case {case}: no type for `{name}`\n{src}"));
            match typed.ty.as_op() {
                Some(id) => hir.interner.get_op(id).clone(),
                None => panic!("case {case}: `{name}` is not an operator: {:?}", typed.ty),
            }
        };
        for (name, mats) in [("Ta", &ma), ("Tb", &mb), ("K", &vec![k.clone()])] {
            match op_of(name).herm {
                Herm::Herm => {
                    tally.herm += 1;
                    for m in mats.iter() {
                        assert!(
                            m.dagger() == *m,
                            "case {case}: `{name}` typed Hermitian but is not\n{src}"
                        );
                    }
                }
                Herm::AntiHerm => {
                    tally.anti += 1;
                    for m in mats.iter() {
                        assert!(
                            m.dagger() == m.neg(),
                            "case {case}: `{name}` typed anti-Hermitian but is not\n{src}"
                        );
                    }
                }
                Herm::Gen => {}
            }
        }

        // 2. `[Ta_j, Tb_j] = 0`: accepted means zero, refuted means non-zero.
        let refuted = res.diagnostics.iter().any(|d| d.code == DiagCode::E0341);
        let zero = (0..L as usize).all(|j| ma[j].commutator(&mb[j]).is_zero());
        assert_eq!(
            !refuted, zero,
            "case {case}: commutator verdict is wrong\n{src}"
        );
        if zero {
            tally.comm_zero += 1;
        } else {
            tally.comm_nonzero += 1;
        }

        // 3. Anyon syndrome: a neutral type commutes with every stabilizer, a charged one
        //    violates at least one.
        for (name, mats) in [("Ta", &ma), ("Tb", &mb)] {
            let neutral = match &op_of(name).reps.anyon {
                ChargeSet::Single(c) => c.terms.is_empty(),
                ChargeSet::Mixed(list) => list.iter().all(|c| c.terms.is_empty()),
            };
            let commutes = stabs
                .iter()
                .all(|(_, _, s)| mats[0].commutator(s).is_zero());
            assert_eq!(
                neutral, commutes,
                "case {case}: syndrome of `{name}` is wrong\n{src}"
            );
            if neutral {
                tally.neutral += 1;
            } else {
                tally.charged += 1;
            }
        }

        // 4. Cons(K): every row the checker calls conserved commutes with K exactly, and a
        //    row it calls broken does not (when no two terms can cancel).
        let distinct = {
            let mut words: Vec<&Mat> = ma.iter().chain(mb.iter()).collect();
            let before = words.len();
            words.dedup_by(|a, b| a == b || **a == b.neg());
            let mut unique = true;
            for (i, a) in words.iter().enumerate() {
                for b in &words[i + 1..] {
                    // Proportional words (up to a unit) could cancel in K.
                    for unit in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let mut scaled = Mat::zero();
                        scaled.add_scaled(b, unit);
                        if **a == scaled {
                            unique = false;
                        }
                    }
                }
            }
            unique && before == words.len()
        };
        // Cons(K) also lists the user families Ta and Tb; the judge covers the stabilizers.
        let summaries: Vec<_> = hir
            .conserved
            .iter()
            .filter(|c| {
                c.hamiltonian == "K" && stabs.iter().any(|(f, _, _)| *f == c.family.as_str())
            })
            .collect();
        assert_eq!(
            summaries.len(),
            3,
            "case {case}: Cons(K) must cover A, B and P\n{src}"
        );
        for summary in summaries {
            // K lives on the boundary strip: it cannot break a stabilizer row away from it.
            assert!(
                summary.broken_rows.iter().all(|r| *r == 0),
                "case {case}: {} rows {:?} called broken by a boundary term\n{src}",
                summary.family,
                summary.broken_rows
            );
            for (family, row, s) in &stabs {
                if *family != summary.family.as_str() {
                    continue;
                }
                let commutes = k.commutator(s).is_zero();
                if summary.conserved_rows.contains(row) {
                    tally.conserved_rows += 1;
                    assert!(
                        commutes,
                        "case {case}: {family} row {row} called conserved but [K, S] ≠ 0\n{src}"
                    );
                } else if summary.broken_rows.contains(row) {
                    tally.broken_rows += 1;
                    if distinct {
                        assert!(
                            !commutes,
                            "case {case}: {family} row {row} called broken but [K, S] = 0\n{src}"
                        );
                    }
                } else {
                    panic!("case {case}: {family} row {row} is in neither list\n{src}");
                }
            }
        }
    }

    // The sample exercises both outcomes of every judgement.
    eprintln!(
        "{CASES} programs: {} Hermitian / {} anti-Hermitian types, {} zero / {} non-zero commutators, {} neutral / {} charged terms, {} conserved / {} broken stabilizer rows",
        tally.herm,
        tally.anti,
        tally.comm_zero,
        tally.comm_nonzero,
        tally.neutral,
        tally.charged,
        tally.conserved_rows,
        tally.broken_rows
    );
    assert!(tally.herm > 20 && tally.anti > 5);
    assert!(tally.comm_zero > 10 && tally.comm_nonzero > 10);
    assert!(tally.neutral > 0 && tally.charged > 20);
    assert!(tally.conserved_rows > 20 && tally.broken_rows > 20);
}

impl<const D: usize> Mat<D> {
    fn diagonal(entries: [i64; D]) -> Self {
        let mut m = Self::zero();
        for (i, v) in entries.into_iter().enumerate() {
            m.0[i * D + i] = (v, 0);
        }
        m
    }

    fn raising() -> Self {
        let mut m = Self::zero();
        for col in 0..D - 1 {
            m.0[(col + 1) * D + col] = (1, 0);
        }
        m
    }

    fn tensor<const R: usize, const OUT: usize>(&self, other: &Mat<R>) -> Mat<OUT> {
        assert_eq!(OUT, D * R);
        let mut product = Mat::zero();
        for (i, &x) in self.0.iter().enumerate() {
            for (j, &y) in other.0.iter().enumerate() {
                let row = i / D * R + j / R;
                let col = i % D * R + j % R;
                product.0[row * OUT + col] = cmul(x, y);
            }
        }
        product
    }

    fn adjoint_in_basis(&self, gram: &Self) -> Self {
        let mut out = self.dagger();
        for (i, z) in out.0.iter_mut().enumerate() {
            let (row, col) = (i / D, i % D);
            let from = gram.0[col * D + col].0;
            let to = gram.0[row * D + row].0;
            *z = (z.0 * from / to, z.1 * from / to);
        }
        assert!(gram.mul(&out) == self.dagger().mul(gram));
        out
    }
}

#[test]
fn mode_types_and_conservation_agree_with_occupation_matrices() {
    const BOSE: usize = 5;
    const SPIN: usize = 3;
    const FERMI: usize = 2 * 2;
    type Modes = Mat<{ FERMI * BOSE * SPIN }>;
    let product = |left: &Mat<2>, right: &Mat<2>, bose: &Mat<BOSE>, spin: &Mat<SPIN>| -> Modes {
        let fermions: Mat<FERMI> = left.tensor(right);
        let rest: Mat<{ BOSE * SPIN }> = bose.tensor(spin);
        fermions.tensor(&rest)
    };
    let unit = Mat::diagonal([1, 1]);
    let ib = Mat::diagonal([1; BOSE]);
    let is = Mat::diagonal([1; SPIN]);
    let sign = Mat::diagonal([1, -1]);
    let destroy = Mat::raising().dagger();
    let c1 = product(&destroy, &unit, &ib, &is);
    let c2 = product(&sign, &destroy, &ib, &is);
    let parity = product(&sign, &sign, &ib, &is);
    let bose_norms = Mat::diagonal(std::array::from_fn(|n| (1..=n as i64).product()));
    let spin_norms = Mat::diagonal(std::array::from_fn(|level| {
        (1..=level).map(|j| (j * (SPIN - j)) as i64).product()
    }));
    let gram = product(&unit, &unit, &bose_norms, &spin_norms);
    let bose_create = Mat::<BOSE>::raising();
    let bose_destroy = bose_create.adjoint_in_basis(&bose_norms);
    let pair = bose_destroy
        .mul(&bose_destroy)
        .commutator(&bose_create.mul(&bose_create));
    let diagonal = |n: usize| pair.0[n * BOSE + n].0;
    let offset = diagonal(0);
    let slope = diagonal(1) - offset;
    for n in 0..BOSE - 2 {
        assert_eq!(diagonal(n), slope * n as i64 + offset);
    }
    let relation = format!(
        "given Λ : dimer\ngiven a : boson on vertices(Λ)\nclaim [a_1 a_1, a†_1 a†_1] = {slope} a†_1 a_1 + {offset}\n"
    );
    let parsed = parse(&relation, FileId(0));
    assert!(parsed.diagnostics.is_empty(), "{relation}");
    let checked = elaborate(&parsed.syntax(), FileId(0));
    assert!(
        checked.diagnostics.is_empty(),
        "{relation}{:?}",
        checked.diagnostics
    );
    let create = product(&unit, &unit, &bose_create, &is);
    let a = create.adjoint_in_basis(&gram);
    let up = product(&unit, &unit, &ib, &Mat::raising());
    let hop = c1.dagger().mul(&c2);
    let mut charge = product(&unit, &unit, &ib, &Mat::diagonal([-1, 0, 1]));
    charge.add_scaled(&c1.dagger().mul(&c1), (1, 0));
    charge.add_scaled(&create.mul(&a), (1, 0));
    for (term, adjoint, matrix) in [
        ("c_2", "c†_2", c2),
        ("c†_1 c_2", "c†_2 c_1", hop.clone()),
        ("a_1", "a†_1", a.clone()),
        ("a_1 a_1", "a†_1 a†_1", a.mul(&a)),
        ("S⁺_1", "S⁻_1", up.clone()),
        ("a_1 S⁺_1", "S⁻_1 a†_1", a.mul(&up)),
        ("c†_1 c_2 a_1", "a†_1 c†_2 c_1", hop.mul(&a)),
        (
            "c†_1 c_2 a_1 S⁺_1",
            "S⁻_1 a†_1 c†_2 c_1",
            hop.mul(&a).mul(&up),
        ),
    ] {
        for (suffix, factor) in [
            (String::new(), (0, 0)),
            (format!(" + {adjoint}"), (1, 0)),
            (format!(" − {adjoint}"), (-1, 0)),
            (format!(" + i {adjoint}"), (0, 1)),
        ] {
            let src = format!(
                "given Λ : dimer
given c : fermion on vertices(Λ)
given a : boson on vertices(Λ)
given S : spin-1 on vertices(Λ)
define Q ≔ c†_1 c_1 + a†_1 a_1 + Sᶻ_1
define K ≔ {term}{suffix}
claim [K, Q] = 0
"
            );
            let parsed = parse(&src, FileId(0));
            assert!(
                parsed.diagnostics.is_empty(),
                "{src}{:?}",
                parsed.diagnostics
            );
            let result = elaborate(&parsed.syntax(), FileId(0));
            let mut k = matrix.clone();
            k.add_scaled(&matrix.adjoint_in_basis(&gram), factor);
            let expected = if k.commutator(&charge).is_zero() {
                vec![]
            } else {
                vec![DiagCode::E0341]
            };
            assert_eq!(
                result
                    .diagnostics
                    .iter()
                    .map(|d| d.code)
                    .collect::<Vec<_>>(),
                expected,
                "{src}{:?}",
                result.diagnostics
            );
            let hir = &result.module;
            let op = hir
                .interner
                .get_op(hir.types.named_types["K"].ty.as_op().unwrap());
            let adjoint_k = k.adjoint_in_basis(&gram);
            let herm = if adjoint_k == k {
                Herm::Herm
            } else if adjoint_k == k.neg() {
                Herm::AntiHerm
            } else {
                Herm::Gen
            };
            assert_eq!(op.herm, herm, "{src}");
            let conjugated = parity.mul(&k).mul(&parity);
            assert_eq!(op.reps.parity.is_even(), conjugated == k, "{src}");
            assert_eq!(op.reps.parity.is_odd(), conjugated == k.neg(), "{src}");
        }
    }
}

#[test]
fn declared_matrices_obey_the_same_identities_as_builtin_operators() {
    let base = "given Λ : dimer\n";
    let fields = [
        ("given a : fermion on vertices(Λ)", "a_1", "a_2"),
        (
            "given T : space basis (empty,occupied) roots 4 statistics 2 grades (0,1) generators (x ((1,2,1)) adjoint y,y ((2,1,1)) adjoint x,z ((2,2,1)) adjoint z) relations ((y,x,z)) on vertices(Λ)",
            "Tˣ_1",
            "Tˣ_2",
        ),
    ];
    for (field, a, b) in fields {
        let src = format!(
            "{base}{field}\nclaim [{a}, {a}†]₊ = 1\nclaim [{a}, {b}]₊ = 0\nclaim [{a}, {b}†]₊ = 0\n"
        );
        let parsed = parse(&src, FileId(0));
        assert!(
            parsed.diagnostics.is_empty(),
            "{src}{:?}",
            parsed.diagnostics
        );
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            result.diagnostics.is_empty(),
            "{src}{:?}",
            result.diagnostics
        );
    }
    let clock = format!(
        "{base}given T : space basis (a,b,c) roots 3 statistics 1 grades (0,0,0) generators (z ((1,1,1),(2,2,1,1,1),(3,3,1,1,2)) adjoint y, y ((1,1,1),(2,2,1,1,2),(3,3,1,1,1)) adjoint z) relations ((z,z,y)) on vertices(Λ)\nclaim Tᶻ_1 Tᶻ_1 Tᶻ_1 = 1\n"
    );
    let parsed = parse(&clock, FileId(0));
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let result = elaborate(&parsed.syntax(), FileId(0));
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    for invalid in [
        clock.replace("(z,z,y)", "(z,z,z)"),
        clock.replace("adjoint y", "adjoint z"),
    ] {
        let parsed = parse(&invalid, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            result.diagnostics.iter().any(|d| d.code == DiagCode::E0101),
            "{invalid}"
        );
    }
    let cyclic = "given T : space basis (a,b,c) roots 4 statistics 3 grades (0,1,2) generators (x ((2,1,1,1,1),(3,2,1),(1,3,1)) adjoint y, y ((1,2,1,1,−1),(2,3,1),(3,1,1)) adjoint x) on vertices(Λ)";
    for (op, neutral) in [
        ("Tˣ_1 + Tʸ_1", false),
        ("Tˣ_1 Tʸ_2 + Tˣ_2 Tʸ_1", true),
        ("Tˣ_1 χ_2† + χ_2 Tʸ_1", true),
        ("Tˣ_1 χ_2 + χ_2† Tʸ_1", false),
    ] {
        let src = format!(
            "{base}{cyclic}\ngiven χ : ℤ_3 parafermion on vertices(Λ)\ndefine H ≔ {op}\nclaim H : Hamiltonian\n"
        );
        let parsed = parse(&src, FileId(0));
        assert!(
            parsed.diagnostics.is_empty(),
            "{src}{:?}",
            parsed.diagnostics
        );
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            if neutral {
                result.diagnostics.is_empty()
            } else {
                result.diagnostics.iter().any(|d| d.code == DiagCode::E0305)
            },
            "{src}{:?}",
            result.diagnostics
        );
    }
}
