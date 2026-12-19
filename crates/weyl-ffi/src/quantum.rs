//! Quantum execution targets for verified numerical tasks (DESIGN 5.4): the Pauli
//! Hamiltonian of a full-basis matvec kernel as JSON, its Trotterized time evolution
//! as an OpenQASM 3 circuit, and a statevector backend that runs the circuit and
//! estimates a Pauli observable.
//!
//! Every job records where its result departs from the exact evolution: the product
//! formula (order, steps, and a rigorous commutator bound on the state error), shot
//! sampling (shots and a Hoeffding half-width), and the noise model (and trajectories).
//! A result's error tag is always epistemic: nothing that comes back from a circuit is
//! `Exact`, and none of it replaces the exact rational judge.
//!
//! Qubit `i` of a circuit is site `i` of the kernel, which is bit `i` of a basis
//! state's index; a computational-basis state is given by that bit pattern.

#[path = "quantum_gpu.rs"]
mod gpu;
use serde::{Deserialize, Serialize};
use weyl_canonical::PauliAxis;
use weyl_num::DetRng;
use weyl_tir::TirKernel;
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err};

use crate::mps::PauliHamiltonian;
use crate::{FfiError, Kernels};

fn failure(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "quantum",
        message: message.into(),
    }
}

/// The largest register the statevector backend holds.
pub const MAX_STATEVECTOR_QUBITS: u32 = 24;

/// One gate of the circuits generated here.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    H(u32),
    S(u32),
    Sdg(u32),
    X(u32),
    Y(u32),
    Z(u32),
    /// Control, target.
    Cx(u32, u32),
    /// `exp(−i φ Z / 2)`.
    Rz(u32, f64),
    /// `exp(i γ)` on the whole register.
    Gphase(f64),
}

/// A gate sequence on `qubits` qubits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    pub qubits: u32,
    pub gates: Vec<Gate>,
}

/// Settings of a product-formula time evolution `exp(−i H time)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evolution {
    pub time: f64,
    pub steps: u32,
    /// 1: Lie–Trotter; 2: symmetric Strang splitting.
    pub order: u32,
}

impl Evolution {
    fn check(&self) -> Result<(), FfiError> {
        if !self.time.is_finite() || self.steps == 0 || !matches!(self.order, 1 | 2) {
            return Err(failure(
                "an evolution needs a finite time, at least one step, and order 1 or 2",
            ));
        }
        Ok(())
    }
}

/// The noise the backend applies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", tag = "model")]
pub enum Noise {
    #[default]
    None,
    /// After every one-qubit gate a uniformly random X, Y or Z with probability
    /// `single`; after every CX a uniformly random non-identity two-qubit Pauli with
    /// probability `two`. Simulated by `trajectories` random Pauli trajectories.
    Depolarizing {
        single: f64,
        two: f64,
        trajectories: u32,
    },
}

/// A complete job: the evolution of a basis state under a Pauli Hamiltonian, the
/// circuit that implements it, and the observable estimated at the end.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantumJob {
    pub format: String,
    /// The kernel the Hamiltonian came from, and its sector.
    pub source: String,
    pub sector: String,
    pub hamiltonian: PauliJson,
    pub observable: PauliJson,
    /// Bit `i` is the starting value of qubit `i`.
    pub initial_state: u64,
    pub evolution: Evolution,
    pub circuit: Circuit,
    /// The circuit as OpenQASM 3.
    pub openqasm: String,
    /// Shots per observable term; zero reads the expectation off the statevector.
    pub shots: u64,
    pub noise: Noise,
    pub seed: u64,
    /// A rigorous bound on `‖ψ_circuit − exp(−i H time) ψ_0‖` from the product
    /// formula alone.
    pub trotter_bound: f64,
}

/// The JSON form of a Pauli operator: `shift + Σ coefficient · word`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliJson {
    pub sites: u32,
    pub shift: f64,
    pub terms: Vec<PauliJsonTerm>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliJsonTerm {
    pub coefficient: f64,
    /// `X`, `Y` or `Z` per listed site, sites increasing: `[[0, "X"], [2, "Z"]]`.
    pub word: Vec<(u32, char)>,
}

impl PauliJson {
    pub fn from_hamiltonian(h: &PauliHamiltonian) -> Result<Self, FfiError> {
        let h = h.checked()?;
        Ok(Self {
            sites: h.sites,
            shift: h.shift.0,
            terms: h
                .terms
                .iter()
                .map(|((re, _), word)| PauliJsonTerm {
                    coefficient: *re,
                    word: word.iter().map(|(s, a)| (*s, axis_char(*a))).collect(),
                })
                .collect(),
        })
    }

    pub fn to_hamiltonian(&self) -> Result<PauliHamiltonian, FfiError> {
        let terms = self
            .terms
            .iter()
            .map(|t| {
                let word = t
                    .word
                    .iter()
                    .map(|(s, a)| Ok((*s, char_axis(*a)?)))
                    .collect::<Result<Vec<_>, FfiError>>()?;
                Ok(((t.coefficient, 0.0), word))
            })
            .collect::<Result<Vec<_>, FfiError>>()?;
        let h = PauliHamiltonian {
            sites: self.sites,
            shift: (self.shift, 0.0),
            terms,
        };
        h.checked()?;
        Ok(h)
    }
}

fn axis_char(axis: PauliAxis) -> char {
    match axis {
        PauliAxis::X => 'X',
        PauliAxis::Y => 'Y',
        PauliAxis::Z => 'Z',
    }
}

fn char_axis(c: char) -> Result<PauliAxis, FfiError> {
    match c {
        'X' => Ok(PauliAxis::X),
        'Y' => Ok(PauliAxis::Y),
        'Z' => Ok(PauliAxis::Z),
        other => Err(failure(format!("`{other}` is not a Pauli axis"))),
    }
}

/// The gates of `exp(−i θ P)` for the Pauli word `P`: rotate every factor to `Z`,
/// collect the parity on the last qubit, rotate it there, and undo.
fn pauli_rotation(gates: &mut Vec<Gate>, word: &[(u32, PauliAxis)], theta: f64) {
    for &(q, axis) in word {
        match axis {
            PauliAxis::X => gates.push(Gate::H(q)),
            // H S† maps Y to Z.
            PauliAxis::Y => gates.extend([Gate::Sdg(q), Gate::H(q)]),
            PauliAxis::Z => {}
        }
    }
    for pair in word.windows(2) {
        gates.push(Gate::Cx(pair[0].0, pair[1].0));
    }
    let last = word.last().expect("non-identity word").0;
    gates.push(Gate::Rz(last, 2.0 * theta));
    for pair in word.windows(2).rev() {
        gates.push(Gate::Cx(pair[0].0, pair[1].0));
    }
    for &(q, axis) in word.iter().rev() {
        match axis {
            PauliAxis::X => gates.push(Gate::H(q)),
            PauliAxis::Y => gates.extend([Gate::H(q), Gate::S(q)]),
            PauliAxis::Z => {}
        }
    }
}

/// The product-formula circuit of `exp(−i H time)` for a Hermitian `h`, the identity
/// part as a global phase.
pub fn trotter_circuit(h: &PauliHamiltonian, evolution: Evolution) -> Result<Circuit, FfiError> {
    evolution.check()?;
    let h = h.checked()?;
    let delta = evolution.time / f64::from(evolution.steps);
    let mut gates = Vec::new();
    if h.shift.0 != 0.0 {
        gates.push(Gate::Gphase(-h.shift.0 * evolution.time));
    }
    for _ in 0..evolution.steps {
        match evolution.order {
            1 => {
                for ((c, _), word) in &h.terms {
                    pauli_rotation(&mut gates, word, c * delta);
                }
            }
            _ => {
                for ((c, _), word) in h.terms.iter().chain(h.terms.iter().rev()) {
                    pauli_rotation(&mut gates, word, c * delta / 2.0);
                }
            }
        }
    }
    Ok(Circuit {
        qubits: h.sites,
        gates,
    })
}

fn anticommute(a: &[(u32, PauliAxis)], b: &[(u32, PauliAxis)]) -> bool {
    let mut odd = false;
    for (site, axis) in a {
        if let Some((_, other)) = b.iter().find(|(s, _)| s == site) {
            odd ^= axis != other;
        }
    }
    odd
}

/// A rigorous bound on the state error `‖S(t/r)^r ψ − exp(−iHt) ψ‖` of the product
/// formula. Order 1: `t²/(2r) Σ_{j<k} ‖[H_j, H_k]‖`. Order 2: `t³/(12 r²) Σ_j
/// ‖[[H_j, H_{>j}], H_{>j}]‖ + t³/(24 r²) Σ_j ‖[[H_j, H_{>j}], H_j]‖` (Childs, Su,
/// Tran, Wiebe and Zhu, 2021), each nested commutator bounded through
/// `‖[A, B]‖ ≤ 2‖A‖‖B‖` over the terms that anticommute with `H_j`.
pub fn trotter_bound(h: &PauliHamiltonian, evolution: Evolution) -> Result<f64, FfiError> {
    evolution.check()?;
    let h = h.checked()?;
    let t = evolution.time.abs();
    let r = f64::from(evolution.steps);
    let terms: Vec<(f64, &[(u32, PauliAxis)])> = h
        .terms
        .iter()
        .map(|((c, _), w)| (c.abs(), w.as_slice()))
        .collect();
    let mut first = 0.0;
    let mut second = 0.0;
    for (j, (cj, wj)) in terms.iter().enumerate() {
        // ‖[H_j, H_{>j}]‖ ≤ 2 |c_j| Σ_{k>j, anticommuting} |c_k|.
        let partners: f64 = terms[j + 1..]
            .iter()
            .filter(|(_, wk)| anticommute(wj, wk))
            .map(|(ck, _)| ck)
            .sum();
        let commutator = 2.0 * cj * partners;
        first += commutator;
        let later: f64 = terms[j + 1..].iter().map(|(ck, _)| ck).sum();
        second += 2.0 * commutator * later / 12.0 + 2.0 * commutator * cj / 24.0;
    }
    Ok(match evolution.order {
        1 => t * t / (2.0 * r) * first,
        _ => t * t * t / (r * r) * second,
    })
}

impl Circuit {
    pub fn statevector_program(
        &self,
        bits: u64,
    ) -> Result<(weyl_tir::tensor::TensorProgram, Vec<f64>), FfiError> {
        use weyl_tir::tensor::{Axis, Contraction, Tensor, TensorProgram};
        let dim = State::dimension(self.qubits, bits)?;
        if self.qubits == 0 || self.gates.is_empty() {
            return Err(failure(
                "statevector contractions require a nonempty circuit",
            ));
        }
        let n = self.qubits as usize;
        let mut axes: Vec<_> = (0..n)
            .map(|i| Axis {
                name: format!("q{i}"),
                dimension: 2,
            })
            .collect();
        axes.push(Axis {
            name: "complex".into(),
            dimension: 2,
        });
        let mut state: Vec<_> = (0..n).rev().chain([n]).collect();
        let mut inputs = vec![Tensor {
            name: "basis".into(),
            axes: state.clone(),
        }];
        let mut data = vec![0.; dim * 2];
        data[bits as usize * 2] = 1.;
        let mut steps = Vec::new();
        for (i, &gate) in self.gates.iter().enumerate() {
            let (q, local) = match gate {
                Gate::H(q) => (q, Gate::H(0)),
                Gate::S(q) => (q, Gate::S(0)),
                Gate::Sdg(q) => (q, Gate::Sdg(0)),
                Gate::X(q) => (q, Gate::X(0)),
                Gate::Y(q) => (q, Gate::Y(0)),
                Gate::Z(q) => (q, Gate::Z(0)),
                Gate::Cx(_, q) => (q, Gate::X(0)),
                Gate::Rz(q, phi) => (q, Gate::Rz(0, phi)),
                Gate::Gphase(_) => (0, gate),
            };
            if q >= self.qubits {
                return Err(failure("target outside statevector"));
            }
            let pos = n - 1 - q as usize;
            let mut matrix = Vec::new();
            if let Gate::Cx(c, _) = gate {
                if c >= self.qubits || c == q {
                    return Err(failure("invalid controlled gate"));
                }
                matrix.push(state[n - 1 - c as usize]);
                data.extend((0..16).map(|j| if j % 5 == 0 { 1. } else { 0. }));
            }
            let out = axes.len();
            axes.extend([
                Axis {
                    name: format!("out{i}"),
                    dimension: 2,
                },
                Axis {
                    name: format!("complex{i}"),
                    dimension: 2,
                },
            ]);
            matrix.extend([out, out + 1, state[pos], state[n]]);
            state[pos] = out;
            state[n] = out + 1;
            let mut block = [0.; 16];
            for col in 0..4 {
                let mut v = State::basis(1, (col / 2) as u64)?;
                if col % 2 == 1 {
                    std::mem::swap(&mut v.re, &mut v.im);
                }
                v.apply(local);
                for row in 0..2 {
                    block[8 * row + col] = v.re[row];
                    block[8 * row + 4 + col] = v.im[row];
                }
            }
            data.extend(block);
            inputs.push(Tensor {
                name: format!("gate{i}"),
                axes: matrix,
            });
            steps.push(Contraction {
                left: if i == 0 { 0 } else { self.gates.len() + i },
                right: i + 1,
                output: Tensor {
                    name: format!("state{i}"),
                    axes: state.clone(),
                },
            });
        }
        let err = Err::epistemic(EpiKind::from_source(
            EpiSource::FloatingPoint {
                input: "FP64".into(),
                accumulation: "FP64".into(),
            },
            EpiMethod::ConservativeBound,
        ));
        Ok((
            TensorProgram {
                name: "statevector".into(),
                axes,
                inputs,
                steps,
                err,
            },
            data,
        ))
    }

    /// The number of CX gates and the circuit depth in layers of gates on disjoint
    /// qubits (global phases take no layer).
    pub fn cost(&self) -> (usize, usize) {
        let mut front = vec![0usize; self.qubits as usize];
        let mut cx = 0;
        for gate in &self.gates {
            match *gate {
                Gate::Cx(a, b) => {
                    cx += 1;
                    let layer = front[a as usize].max(front[b as usize]) + 1;
                    front[a as usize] = layer;
                    front[b as usize] = layer;
                }
                Gate::Gphase(_) => {}
                Gate::H(q)
                | Gate::S(q)
                | Gate::Sdg(q)
                | Gate::X(q)
                | Gate::Y(q)
                | Gate::Z(q)
                | Gate::Rz(q, _) => front[q as usize] += 1,
            }
        }
        (cx, front.into_iter().max().unwrap_or(0))
    }

    /// The circuit as an OpenQASM 3 program over `qubit[n] q`, angles printed so they
    /// read back exactly; `description` heads it as a comment.
    pub fn openqasm3(&self, description: &str) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "// {}", description.replace('\n', " "));
        let _ = writeln!(
            out,
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{}] q;",
            self.qubits
        );
        for gate in &self.gates {
            let _ = match *gate {
                Gate::H(q) => writeln!(out, "h q[{q}];"),
                Gate::S(q) => writeln!(out, "s q[{q}];"),
                Gate::Sdg(q) => writeln!(out, "sdg q[{q}];"),
                Gate::X(q) => writeln!(out, "x q[{q}];"),
                Gate::Y(q) => writeln!(out, "y q[{q}];"),
                Gate::Z(q) => writeln!(out, "z q[{q}];"),
                Gate::Cx(a, b) => writeln!(out, "cx q[{a}], q[{b}];"),
                Gate::Rz(q, phi) => writeln!(out, "rz({phi:?}) q[{q}];"),
                Gate::Gphase(g) => writeln!(out, "gphase({g:?});"),
            };
        }
        out
    }

    /// Read back the OpenQASM 3 subset [`Circuit::openqasm3`] writes.
    pub fn from_openqasm3(source: &str) -> Result<Self, FfiError> {
        let mut qubits = None;
        let mut gates = Vec::new();
        let bad = |line: &str| failure(format!("unsupported OpenQASM line `{line}`"));
        for raw in source.lines() {
            let line = raw.split("//").next().unwrap_or("").trim();
            if line.is_empty()
                || line == "OPENQASM 3.0;"
                || line == "OPENQASM 3;"
                || line == "include \"stdgates.inc\";"
            {
                continue;
            }
            let body = line.strip_suffix(';').ok_or_else(|| bad(line))?;
            if let Some(size) = body
                .strip_prefix("qubit[")
                .and_then(|r| r.strip_suffix("] q"))
            {
                if qubits.is_some() {
                    return Err(failure("the register `q` is declared twice"));
                }
                qubits = Some(size.parse::<u32>().map_err(|_| bad(line))?);
                continue;
            }
            let n = qubits.ok_or_else(|| failure("a gate comes before `qubit[n] q`"))?;
            let qubit = |text: &str| -> Result<u32, FfiError> {
                let q = text
                    .trim()
                    .strip_prefix("q[")
                    .and_then(|r| r.strip_suffix(']'))
                    .and_then(|r| r.parse::<u32>().ok())
                    .ok_or_else(|| bad(line))?;
                if q >= n {
                    return Err(failure(format!("qubit {q} of a {n}-qubit register")));
                }
                Ok(q)
            };
            let angle = |text: &str| -> Result<f64, FfiError> {
                text.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| bad(line))
            };
            let (head, args) = body.split_once(' ').unwrap_or((body, ""));
            let gate =
                if let Some(inner) = head.strip_prefix("rz(").and_then(|r| r.strip_suffix(')')) {
                    Gate::Rz(qubit(args)?, angle(inner)?)
                } else if let Some(inner) = body
                    .strip_prefix("gphase(")
                    .and_then(|r| r.strip_suffix(')'))
                {
                    Gate::Gphase(angle(inner)?)
                } else {
                    match head {
                        "h" => Gate::H(qubit(args)?),
                        "s" => Gate::S(qubit(args)?),
                        "sdg" => Gate::Sdg(qubit(args)?),
                        "x" => Gate::X(qubit(args)?),
                        "y" => Gate::Y(qubit(args)?),
                        "z" => Gate::Z(qubit(args)?),
                        "cx" => {
                            let (a, b) = args.split_once(',').ok_or_else(|| bad(line))?;
                            let (a, b) = (qubit(a)?, qubit(b)?);
                            if a == b {
                                return Err(bad(line));
                            }
                            Gate::Cx(a, b)
                        }
                        _ => return Err(bad(line)),
                    }
                };
            gates.push(gate);
        }
        Ok(Self {
            qubits: qubits.ok_or_else(|| failure("no `qubit[n] q` declaration"))?,
            gates,
        })
    }
}

/// A statevector, `re[k] + i im[k]` the amplitude of basis state `k`.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

impl State {
    fn dimension(qubits: u32, bits: u64) -> Result<usize, FfiError> {
        if qubits > MAX_STATEVECTOR_QUBITS {
            return Err(failure(format!(
                "the statevector backend holds at most {MAX_STATEVECTOR_QUBITS} qubits, not {qubits}"
            )));
        }
        let dim = 1usize << qubits;
        if bits >= dim as u64 {
            return Err(failure(format!(
                "basis state {bits} is outside a {qubits}-qubit register"
            )));
        }
        Ok(dim)
    }
    pub fn basis(qubits: u32, bits: u64) -> Result<Self, FfiError> {
        let dim = Self::dimension(qubits, bits)?;
        let mut re = vec![0.0; dim];
        re[bits as usize] = 1.0;
        Ok(Self {
            re,
            im: vec![0.0; dim],
        })
    }

    fn one(&mut self, q: u32, f: impl Fn((f64, f64), (f64, f64)) -> ((f64, f64), (f64, f64))) {
        let bit = 1usize << q;
        for k in 0..self.re.len() {
            if k & bit == 0 {
                let (a, b) = f(
                    (self.re[k], self.im[k]),
                    (self.re[k | bit], self.im[k | bit]),
                );
                (self.re[k], self.im[k]) = a;
                (self.re[k | bit], self.im[k | bit]) = b;
            }
        }
    }

    pub fn apply(&mut self, gate: Gate) {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        match gate {
            Gate::H(q) => self.one(q, |(a, b), (c, d)| {
                ((r * (a + c), r * (b + d)), (r * (a - c), r * (b - d)))
            }),
            Gate::S(q) => self.one(q, |zero, (c, d)| (zero, (-d, c))),
            Gate::Sdg(q) => self.one(q, |zero, (c, d)| (zero, (d, -c))),
            Gate::X(q) => self.one(q, |zero, one| (one, zero)),
            // Y|0⟩ = i|1⟩, Y|1⟩ = −i|0⟩.
            Gate::Y(q) => self.one(q, |(a, b), (c, d)| ((d, -c), (-b, a))),
            Gate::Z(q) => self.one(q, |zero, (c, d)| (zero, (-c, -d))),
            Gate::Rz(q, phi) => {
                let (cos, sin) = ((phi / 2.0).cos(), (phi / 2.0).sin());
                self.one(q, |(a, b), (c, d)| {
                    // e^{−iφ/2} on |0⟩, e^{iφ/2} on |1⟩.
                    (
                        (a * cos + b * sin, b * cos - a * sin),
                        (c * cos - d * sin, d * cos + c * sin),
                    )
                })
            }
            Gate::Cx(control, target) => {
                let (cbit, tbit) = (1usize << control, 1usize << target);
                for k in 0..self.re.len() {
                    if k & cbit != 0 && k & tbit == 0 {
                        self.re.swap(k, k | tbit);
                        self.im.swap(k, k | tbit);
                    }
                }
            }
            Gate::Gphase(g) => {
                let (cos, sin) = (g.cos(), g.sin());
                for (a, b) in self.re.iter_mut().zip(self.im.iter_mut()) {
                    (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
                }
            }
        }
    }

    /// `⟨ψ|P|ψ⟩` for a Pauli word.
    pub fn pauli_expectation(&self, word: &[(u32, PauliAxis)]) -> f64 {
        let mut flip = 0usize;
        let mut zmask = 0usize;
        let mut ys = 0u32;
        for &(q, axis) in word {
            match axis {
                PauliAxis::X => flip |= 1 << q,
                PauliAxis::Y => {
                    flip |= 1 << q;
                    zmask |= 1 << q;
                    ys += 1;
                }
                PauliAxis::Z => zmask |= 1 << q,
            }
        }
        // P|k⟩ = i^{#Y} (−1)^{popcount(k & zmask)} |k ⊕ flip⟩, so
        // ⟨ψ|P|ψ⟩ = Σ_k conj(ψ_{k⊕flip}) i^{#Y} (−1)^{…} ψ_k.
        let (mut sr, mut si) = (0.0, 0.0);
        for k in 0..self.re.len() {
            let sign = if (k & zmask).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let j = k ^ flip;
            // conj(ψ_j) ψ_k
            let (pr, pi) = (
                self.re[j] * self.re[k] + self.im[j] * self.im[k],
                self.re[j] * self.im[k] - self.im[j] * self.re[k],
            );
            sr += sign * pr;
            si += sign * pi;
        }
        match ys % 4 {
            0 => sr,
            1 => -si,
            2 => -sr,
            _ => si,
        }
    }

    pub fn expectation(&self, h: &PauliHamiltonian) -> f64 {
        h.shift.0
            + h.terms
                .iter()
                .map(|((c, _), w)| c * self.pauli_expectation(w))
                .sum::<f64>()
    }
}

/// What the backend measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QuantumResult {
    pub backend: String,
    /// The estimate of `⟨observable⟩` after the evolution.
    pub expectation: f64,
    /// The standard error of the shot average given the sampled trajectories (zero
    /// without sampling).
    pub standard_error: f64,
    /// With probability at least `1 − 10⁻³`, the shot average lies within this of the
    /// trajectory average's exact expectation (Hoeffding, union bound over terms); zero
    /// without sampling.
    pub sampling_half_width: f64,
    /// The standard error of the trajectory average as an estimate of the noisy
    /// circuit's expectation: the trajectories' sample deviation over `√T`, or the
    /// bound `‖observable‖` for a single trajectory; zero without noise, where the one
    /// trajectory is exact.
    pub trajectory_standard_error: f64,
    /// With probability at least `1 − 10⁻³`, the trajectory average's exact
    /// expectation lies within this of the noisy circuit's (Hoeffding: each
    /// trajectory's value lies within `‖observable‖` of the shift); zero without noise.
    /// The estimate lies within `sampling_half_width + trajectory_half_width` of the
    /// noisy circuit's expectation with probability at least `1 − 2·10⁻³`.
    pub trajectory_half_width: f64,
    /// The product formula's state-error bound; the circuit's exact expectation lies
    /// within `2 ‖observable‖ trotter_bound` (`‖·‖` the sum of absolute coefficients)
    /// of the exact evolution's.
    pub trotter_bound: f64,
    pub expectation_trotter_bound: f64,
    /// Always epistemic: Trotter, sampling, noise and the backend are listed.
    pub err: Err,
}

impl Noise {
    fn check(&self) -> Result<(), FfiError> {
        if let Noise::Depolarizing {
            single,
            two,
            trajectories,
        } = *self
            && (!(0.0..=1.0).contains(&single) || !(0.0..=1.0).contains(&two) || trajectories == 0)
        {
            return Err(failure(
                "noise probabilities must lie in [0, 1] with at least one trajectory",
            ));
        }
        Ok(())
    }
}

impl QuantumJob {
    /// The job for full-basis Hermitian matvec kernels `hamiltonian` and `observable`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kernels: &Kernels,
        hamiltonian: usize,
        observable: usize,
        initial_state: u64,
        evolution: Evolution,
        shots: u64,
        noise: Noise,
        seed: u64,
    ) -> Result<Self, FfiError> {
        let h = kernels.pauli_hamiltonian(hamiltonian)?;
        let o = kernels.pauli_hamiltonian(observable)?;
        if o.sites != h.sites {
            return Err(failure(format!(
                "the observable acts on {} sites, the Hamiltonian on {}",
                o.sites, h.sites
            )));
        }
        noise.check()?;
        let circuit = trotter_circuit(&h, evolution)?;
        let description = kernels.describe(hamiltonian)?;
        let sector = match kernels.get(hamiltonian)? {
            TirKernel::MatVec { basis, .. } => basis.label.clone(),
            _ => unreachable!("pauli_hamiltonian accepts matvec kernels only"),
        };
        // The register only has to hold the bit pattern; the statevector backend's size
        // limit applies when it runs.
        if h.sites < 64 && initial_state >> h.sites != 0 {
            return Err(failure(format!(
                "basis state {initial_state} is outside a {}-qubit register",
                h.sites
            )));
        }
        Ok(Self {
            format: "weyl.quantum-job/1".into(),
            openqasm: circuit.openqasm3(&format!(
                "exp(-i H t) of {description}: t = {:?}, {} order-{} steps",
                evolution.time, evolution.steps, evolution.order
            )),
            source: description,
            sector,
            hamiltonian: PauliJson::from_hamiltonian(&h)?,
            observable: PauliJson::from_hamiltonian(&o)?,
            initial_state,
            evolution,
            circuit,
            shots,
            noise,
            seed,
            trotter_bound: trotter_bound(&h, evolution)?,
        })
    }

    /// The error tag of any result of this job.
    pub fn err(&self, backend: &str) -> Err {
        let mut sources = vec![
            EpiSource::External(format!("quantum backend: {backend}")),
            EpiSource::External(format!(
                "Trotter: order {}, {} steps, state error ≤ {:e}",
                self.evolution.order, self.evolution.steps, self.trotter_bound
            )),
        ];
        if self.shots > 0 {
            sources.push(EpiSource::MonteCarlo {
                samples: self.shots,
            });
        }
        if let Noise::Depolarizing {
            single,
            two,
            trajectories,
        } = self.noise
        {
            sources.push(EpiSource::External(format!(
                "noise: depolarizing p1 = {single:e}, p2 = {two:e}"
            )));
            sources.push(EpiSource::MonteCarlo {
                samples: u64::from(trajectories),
            });
        }
        sources.sort();
        sources.dedup();
        Err::epistemic(EpiKind {
            sources,
            method: EpiMethod::ConservativeBound,
        })
    }

    /// Run the job on the statevector backend: the circuit as read back from its
    /// OpenQASM text, noise trajectories, and shot sampling of every observable term.
    /// A job read from a file is checked as [`QuantumJob::new`] built it: the circuit
    /// and Trotter bound are those of its Hamiltonian and evolution, the observable
    /// acts on the same register, the noise is valid.
    pub fn run_statevector(&self) -> Result<QuantumResult, FfiError> {
        let circuit = Circuit::from_openqasm3(&self.openqasm)?;
        if circuit != self.circuit {
            return Err(failure("the OpenQASM text does not reproduce the circuit"));
        }
        let hamiltonian = self.hamiltonian.to_hamiltonian()?;
        if trotter_circuit(&hamiltonian, self.evolution)? != circuit {
            return Err(failure(
                "the circuit is not the Trotter circuit of the job's Hamiltonian and evolution",
            ));
        }
        let trotter = trotter_bound(&hamiltonian, self.evolution)?;
        if trotter.to_bits() != self.trotter_bound.to_bits() {
            return Err(failure(
                "the recorded Trotter bound is not that of the job's Hamiltonian and evolution",
            ));
        }
        let observable = self.observable.to_hamiltonian()?;
        if observable.sites != circuit.qubits {
            return Err(failure(format!(
                "the observable acts on {} sites, the circuit on {} qubits",
                observable.sites, circuit.qubits
            )));
        }
        self.noise.check()?;
        let root = DetRng::from_u64(self.seed);
        let trajectories = match self.noise {
            Noise::None => 1,
            Noise::Depolarizing { trajectories, .. } => trajectories,
        };
        // Per-term sums over trajectories, and the spread of each trajectory's value;
        // each final state is dropped once measured.
        let mut sums = vec![0.0; observable.terms.len()];
        let mut spread = Spread::default();
        let mut gpu_trajectories = 0;
        let batch = gpu::batch_size(circuit.qubits);
        for first in (0..trajectories).step_by(batch) {
            let runs: Vec<_> = (first..first.saturating_add(batch as u32).min(trajectories))
                .map(|t| {
                    let mut rng = root.derive(&format!("trajectory {t}"));
                    let mut gates = Vec::with_capacity(circuit.gates.len());
                    for &gate in &circuit.gates {
                        gates.push(gate);
                        if let Noise::Depolarizing { single, two, .. } = self.noise {
                            match gate {
                                Gate::Gphase(_) => {}
                                Gate::Cx(a, b) => {
                                    if rng.next_f64() < two {
                                        let k = 1 + rng.gen_range(15) as u32;
                                        for (q, code) in [(a, k % 4), (b, k / 4)] {
                                            if let Some(g) = pauli_gate(q, code) {
                                                gates.push(g);
                                            }
                                        }
                                    }
                                }
                                Gate::H(q)
                                | Gate::S(q)
                                | Gate::Sdg(q)
                                | Gate::X(q)
                                | Gate::Y(q)
                                | Gate::Z(q)
                                | Gate::Rz(q, _) => {
                                    if rng.next_f64() < single {
                                        let code = 1 + rng.gen_range(3) as u32;
                                        gates.push(pauli_gate(q, code).expect("non-identity"));
                                    }
                                }
                            }
                        }
                    }
                    gates
                })
                .collect();
            let rows = if let Some(values) =
                gpu::trajectories(circuit.qubits, self.initial_state, &runs, &observable)
            {
                gpu_trajectories += runs.len() as u32;
                values
            } else {
                runs.into_iter()
                    .map(|gates| {
                        let mut state = State::basis(circuit.qubits, self.initial_state)?;
                        for gate in gates {
                            state.apply(gate);
                        }
                        Ok(observable
                            .terms
                            .iter()
                            .map(|(_, w)| state.pauli_expectation(w))
                            .collect())
                    })
                    .collect::<Result<Vec<_>, FfiError>>()?
            };
            for expectations in rows {
                let mut value = 0.0;
                for ((sum, ((c, _), _)), expectation) in
                    sums.iter_mut().zip(&observable.terms).zip(expectations)
                {
                    *sum += expectation;
                    value += c * expectation;
                }
                spread.push(value);
            }
        }
        // The exact per-term expectation of the (trajectory-averaged) final state.
        let means: Vec<f64> = sums.iter().map(|s| s / f64::from(trajectories)).collect();
        let coefficients: Vec<f64> = observable.terms.iter().map(|((c, _), _)| *c).collect();
        let (expectation, standard_error, half_width) = if self.shots == 0 {
            let value: f64 = coefficients.iter().zip(&means).map(|(c, m)| c * m).sum();
            (observable.shift.0 + value, 0.0, 0.0)
        } else {
            let mut rng = root.derive("shots");
            let n = self.shots as f64;
            let mut value = observable.shift.0;
            let mut variance = 0.0;
            for (c, m) in coefficients.iter().zip(&means) {
                // Each shot measures +1 with probability (1 + ⟨P⟩)/2: a ±1 outcome of
                // mean m and variance 1 − m², known exactly here.
                let m = m.clamp(-1.0, 1.0);
                let up = (1.0 + m) / 2.0;
                let ups = (0..self.shots).filter(|_| rng.next_f64() < up).count() as f64;
                let average = (2.0 * ups - n) / n;
                value += c * average;
                variance += c * c * (1.0 - m * m) / n;
            }
            let terms = coefficients.len().max(1) as f64;
            let epsilon = (2.0 * (2.0 * terms / 1e-3).ln() / n).sqrt();
            let width = coefficients.iter().map(|c| c.abs() * epsilon).sum();
            (value, variance.sqrt(), width)
        };
        let norm: f64 = coefficients.iter().map(|c| c.abs()).sum();
        let (trajectory_standard_error, trajectory_half_width) = match self.noise {
            Noise::None => (0.0, 0.0),
            Noise::Depolarizing { .. } => {
                let t = f64::from(trajectories);
                let deviation = if trajectories > 1 {
                    spread.sample_deviation()
                } else {
                    norm
                };
                (
                    deviation / t.sqrt(),
                    norm * (2.0 * (2.0f64 / 1e-3).ln() / t).sqrt(),
                )
            }
        };
        let backend = match gpu_trajectories {
            0 => "statevector (built in)",
            n if n == trajectories => "statevector (GPU f64)",
            _ => "statevector (GPU f64 and CPU)",
        };
        Ok(QuantumResult {
            backend: backend.into(),
            expectation,
            standard_error,
            sampling_half_width: half_width,
            trajectory_standard_error,
            trajectory_half_width,
            trotter_bound: self.trotter_bound,
            expectation_trotter_bound: 2.0 * norm * self.trotter_bound,
            err: self.err(backend),
        })
    }
}

/// Welford's running mean and sum of squared deviations: the sample deviation without
/// the cancellation between `Σv²` and `n·mean²` that loses a spread small against the
/// mean.
#[derive(Default)]
struct Spread {
    count: f64,
    mean: f64,
    squares: f64,
}

impl Spread {
    fn push(&mut self, value: f64) {
        self.count += 1.0;
        let delta = value - self.mean;
        self.mean += delta / self.count;
        self.squares += delta * (value - self.mean);
    }

    /// The sample standard deviation, for at least two values.
    fn sample_deviation(&self) -> f64 {
        (self.squares / (self.count - 1.0)).sqrt()
    }
}

fn pauli_gate(q: u32, code: u32) -> Option<Gate> {
    match code {
        1 => Some(Gate::X(q)),
        2 => Some(Gate::Y(q)),
        3 => Some(Gate::Z(q)),
        _ => None,
    }
}

/// The exact evolution `exp(−i H time)` of a basis state by the TIR reference
/// interpreter: Taylor series on sub-steps with `‖H‖ δ ≤ 1/2`, to f64 accuracy.
pub fn reference_evolution(
    kernel: &TirKernel,
    initial_state: u64,
    time: f64,
) -> Result<State, FfiError> {
    let TirKernel::MatVec { basis, terms, .. } = kernel else {
        return Err(FfiError::Kind {
            expected: "matvec kernel",
            found: crate::kind(kernel),
        });
    };
    let dim = State::dimension(basis.n_qubits, initial_state)?;
    if dim != basis.dim() || basis.states.iter().enumerate().any(|(i, &s)| s != i as u64) {
        return Err(failure("the reference evolution needs a full-basis kernel"));
    }
    let norm: f64 = terms.iter().map(|t| t.coeff.to_f64().abs()).sum();
    if !time.is_finite() || !norm.is_finite() {
        return Err(failure("the time and coefficients must be finite"));
    }
    let substeps = ((norm * time.abs()) / 0.5).ceil().max(1.0) as usize;
    let delta = time / substeps as f64;
    kernel.validate_numerical_shape().map_err(failure)?;
    if let Some(result) = gpu::evolution(dim, initial_state, terms, substeps, delta) {
        return Ok(result);
    }
    let mut state = State::basis(basis.n_qubits, initial_state)?;
    for _ in 0..substeps {
        // ψ ← Σ_k (−i δ H)^k ψ / k!
        let mut term = state.clone();
        let mut sum = state.clone();
        for k in 1..=40 {
            let (hr, hi) = kernel
                .apply_matvec_complex_f64(&term.re, &term.im)
                .ok_or_else(|| failure("the TIR reference could not apply the kernel"))?;
            // (−i δ / k)(hr + i hi) = (δ/k)(hi − i hr)
            let scale = delta / k as f64;
            term.re = hi.iter().map(|x| scale * x).collect();
            term.im = hr.iter().map(|x| -scale * x).collect();
            let size: f64 = term.re.iter().chain(&term.im).map(|x| x * x).sum();
            for (s, t) in sum.re.iter_mut().zip(&term.re) {
                *s += t;
            }
            for (s, t) in sum.im.iter_mut().zip(&term.im) {
                *s += t;
            }
            if size < 1e-36 {
                break;
            }
        }
        state = sum;
    }
    Ok(state)
}

/// The distance `‖a − b‖` between two states.
pub fn distance(a: &State, b: &State) -> f64 {
    a.re.iter()
        .zip(&b.re)
        .chain(a.im.iter().zip(&b.im))
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

impl Kernels {
    /// The Pauli Hamiltonian of a full-basis Hermitian matvec kernel as JSON.
    pub fn pauli_json(&self, index: usize) -> Result<PauliJson, FfiError> {
        PauliJson::from_hamiltonian(&self.pauli_hamiltonian(index)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_canonical::{PauliWord, Phase};
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, Precision, SectorBasis};

    #[test]
    fn the_trajectory_spread_survives_a_large_mean() {
        // Σv² − T·mean² rounds to zero here; the deviation is √2, the standard error 1.
        let mut spread = Spread::default();
        spread.push(1e8 - 1.0);
        spread.push(1e8 + 1.0);
        assert_eq!(spread.sample_deviation() / 2f64.sqrt(), 1.0);
    }

    fn term(num: i64, den: i64, spec: &[(u32, PauliAxis)]) -> PauliTerm {
        let (phase, word) = PauliWord::from_factors(spec.iter().copied());
        assert_eq!(phase, Phase::default());
        PauliTerm {
            coeff: Rational::new_i64(num, den).unwrap(),
            phase,
            word,
        }
    }

    fn kernel(n: u32, terms: Vec<PauliTerm>) -> TirKernel {
        TirKernel::MatVec {
            basis: SectorBasis::full(n),
            terms,
            precision: Precision::F64,
        }
    }

    /// A Heisenberg-like chain with Y terms, a field and a constant.
    fn chain(n: u32) -> TirKernel {
        let mut terms = vec![term(1, 3, &[])];
        for i in 0..n - 1 {
            terms.push(term(1, 1, &[(i, PauliAxis::X), (i + 1, PauliAxis::X)]));
            terms.push(term(3, 4, &[(i, PauliAxis::Y), (i + 1, PauliAxis::Y)]));
            terms.push(term(-1, 2, &[(i, PauliAxis::Z), (i + 1, PauliAxis::Z)]));
        }
        for i in 0..n {
            terms.push(term(2, 5, &[(i, PauliAxis::Y)]));
            terms.push(term(-3, 5, &[(i, PauliAxis::Z)]));
        }
        kernel(n, terms)
    }

    fn evolve(kernels: &Kernels, evolution: Evolution, initial: u64) -> State {
        let h = kernels.pauli_hamiltonian(0).unwrap();
        let circuit = trotter_circuit(&h, evolution).unwrap();
        let mut state = State::basis(circuit.qubits, initial).unwrap();
        for &g in &circuit.gates {
            state.apply(g);
        }
        state
    }

    #[test]
    fn single_rotations_are_exact() {
        // One term: the product formula is exact, phases included.
        for axis in [PauliAxis::X, PauliAxis::Y, PauliAxis::Z] {
            let k = kernel(
                2,
                vec![
                    term(1, 1, &[]),
                    term(7, 10, &[(0, axis), (1, PauliAxis::X)]),
                ],
            );
            let kernels = Kernels::new(vec![k.clone()]);
            let evolution = Evolution {
                time: 1.3,
                steps: 1,
                order: 1,
            };
            for initial in 0..4 {
                let got = evolve(&kernels, evolution, initial);
                let want = reference_evolution(&k, initial, 1.3).unwrap();
                assert!(distance(&got, &want) < 1e-12, "{axis:?} from {initial}");
            }
        }
    }

    #[test]
    fn trotter_error_is_bounded_and_converges() {
        let k = chain(4);
        let kernels = Kernels::new(vec![k.clone()]);
        let h = kernels.pauli_hamiltonian(0).unwrap();
        let time = 1.0;
        let exact = reference_evolution(&k, 0b0101, time).unwrap();
        let norm: f64 = exact.re.iter().chain(&exact.im).map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-12);
        for order in [1, 2] {
            let mut previous = f64::INFINITY;
            for steps in [4, 8, 16, 32] {
                let evolution = Evolution { time, steps, order };
                let error = distance(&evolve(&kernels, evolution, 0b0101), &exact);
                let bound = trotter_bound(&h, evolution).unwrap();
                assert!(
                    error <= bound,
                    "order {order}, {steps} steps: {error} > {bound}"
                );
                if previous.is_finite() {
                    // Halving the step divides the error by about 2^order.
                    let ratio = previous / error;
                    let want = f64::from(1u32 << order);
                    assert!(ratio > 0.8 * want && ratio < 1.25 * want, "ratio {ratio}");
                }
                previous = error;
            }
        }
    }

    #[test]
    fn openqasm_reads_back_exactly() {
        let kernels = Kernels::new(vec![chain(3)]);
        let h = kernels.pauli_hamiltonian(0).unwrap();
        let mut circuit = trotter_circuit(
            &h,
            Evolution {
                time: 0.7,
                steps: 3,
                order: 2,
            },
        )
        .unwrap();
        circuit.gates.extend([Gate::X(0), Gate::Y(1), Gate::Z(2)]);
        let text = circuit.openqasm3("test\ncircuit");
        assert!(text.starts_with(
            "// test circuit\nOPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\n"
        ));
        assert!(text.contains("gphase("));
        assert_eq!(Circuit::from_openqasm3(&text).unwrap(), circuit);
        let (program, input) = circuit.statevector_program(5).unwrap();
        let actual = program.evaluate(&input).unwrap();
        let mut expected = State::basis(circuit.qubits, 5).unwrap();
        for &gate in &circuit.gates {
            expected.apply(gate);
        }
        for ((&r, &i), amp) in expected
            .re
            .iter()
            .zip(&expected.im)
            .zip(actual.as_chunks::<2>().0)
        {
            assert!((r - amp[0]).hypot(i - amp[1]) < 1e-13);
        }
        let (cx, depth) = circuit.cost();
        assert!(cx > 0 && depth > cx / 3);
        for bad in [
            "qubit[2] q;\ncx q[0], q[0];",
            "qubit[2] q;\nh q[2];",
            "h q[0];",
            "qubit[1] q;\nccx q[0];",
            "qubit[3] q;\nh q[2];\nqubit[1] q;",
        ] {
            assert!(Circuit::from_openqasm3(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn jobs_estimate_with_honest_error_tags() {
        let k = chain(3);
        let observable = kernel(
            3,
            vec![
                term(1, 1, &[(0, PauliAxis::Z)]),
                term(1, 2, &[(1, PauliAxis::X), (2, PauliAxis::Y)]),
            ],
        );
        let kernels = Kernels::new(vec![k.clone(), observable]);
        let evolution = Evolution {
            time: 0.8,
            steps: 40,
            order: 2,
        };
        let exact_state = reference_evolution(&k, 0b011, 0.8).unwrap();
        let o = kernels.pauli_hamiltonian(1).unwrap();
        let exact = exact_state.expectation(&o);

        let job = QuantumJob::new(&kernels, 0, 1, 0b011, evolution, 0, Noise::None, 7).unwrap();
        let serialized = serde_json::to_string(&job).unwrap();
        let back: QuantumJob = serde_json::from_str(&serialized).unwrap();
        assert_eq!(back, job);
        let ideal = job.run_statevector().unwrap();
        assert!((ideal.expectation - exact).abs() <= ideal.expectation_trotter_bound);
        assert!(
            ideal.expectation_trotter_bound < 5e-2,
            "{}",
            ideal.expectation_trotter_bound
        );
        assert!(!ideal.err.is_exact());

        let sampled = QuantumJob {
            shots: 20_000,
            ..job.clone()
        }
        .run_statevector()
        .unwrap();
        assert!((sampled.expectation - ideal.expectation).abs() <= sampled.sampling_half_width);
        assert!(
            (sampled.expectation - ideal.expectation).abs() < 5.0 * sampled.standard_error + 1e-12
        );
        assert!(sampled.sampling_half_width > 0.0);

        let noise = Noise::Depolarizing {
            single: 0.01,
            two: 0.02,
            trajectories: 50,
        };
        let noisy = QuantumJob {
            noise,
            ..job.clone()
        }
        .run_statevector()
        .unwrap();
        let again = QuantumJob {
            noise,
            ..job.clone()
        }
        .run_statevector()
        .unwrap();
        assert_eq!(noisy, again, "trajectories are reproducible from the seed");
        assert_ne!(noisy.expectation, ideal.expectation);
        assert_eq!(
            (ideal.trajectory_standard_error, ideal.trajectory_half_width),
            (0.0, 0.0)
        );
        assert!(noisy.trajectory_standard_error > 0.0);
        assert!(noisy.trajectory_half_width > noisy.trajectory_standard_error);
        // A single noisy trajectory, without shots, still reports its spread.
        let single = QuantumJob {
            noise: Noise::Depolarizing {
                single: 0.01,
                two: 0.02,
                trajectories: 1,
            },
            ..job.clone()
        }
        .run_statevector()
        .unwrap();
        let norm: f64 = o.terms.iter().map(|((c, _), _)| c.abs()).sum();
        assert_eq!(single.standard_error, 0.0);
        assert_eq!(single.trajectory_standard_error, norm);
        assert!(
            QuantumJob::new(&kernels, 0, 1, 0b1000, evolution, 0, Noise::None, 7).is_err(),
            "the initial state must fit the register"
        );
        assert!(noisy.err.epi.sources.len() > ideal.err.epi.sources.len());

        // One shot of a term with ⟨P⟩ ≠ ±1 still has the Bernoulli spread.
        let one = QuantumJob {
            shots: 1,
            ..job.clone()
        }
        .run_statevector()
        .unwrap();
        assert!(one.standard_error > 0.0);

        // Edited jobs are rejected before they run.
        let mut wide = job.clone();
        wide.observable.sites = 4;
        wide.observable.terms[0].word = vec![(3, 'X')];
        assert!(wide.run_statevector().is_err());
        let mut loose = job.clone();
        loose.trotter_bound /= 2.0;
        assert!(loose.run_statevector().is_err());
        let mut retimed = job.clone();
        retimed.evolution.time = 0.4;
        assert!(retimed.run_statevector().is_err());
        let empty = QuantumJob {
            noise: Noise::Depolarizing {
                single: 0.0,
                two: 0.0,
                trajectories: 0,
            },
            ..job.clone()
        };
        assert!(empty.run_statevector().is_err());

        assert!(QuantumJob::new(&kernels, 0, 1, 8, evolution, 0, Noise::None, 7).is_err());
        let bad = Noise::Depolarizing {
            single: 1.5,
            two: 0.0,
            trajectories: 1,
        };
        assert!(QuantumJob::new(&kernels, 0, 1, 0, evolution, 0, bad, 7).is_err());
        assert!(
            QuantumJob::new(
                &kernels,
                0,
                1,
                0,
                Evolution {
                    steps: 0,
                    ..evolution
                },
                0,
                Noise::None,
                7
            )
            .is_err()
        );
    }
}
