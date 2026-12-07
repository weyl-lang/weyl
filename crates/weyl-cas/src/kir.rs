//! Execution of KIR operators on term streams.
//!
//! A [`KirMachine`] holds streams over the reconstruction primes and executes [`KirOp`]s
//! on them. Every operator is streaming: it reads its inputs in order and writes through a
//! [`SortingSink`], so each result is normalized as it is produced and never exists as an
//! unmerged list.
//!
//! Two kinds of stream occur, told apart by the layout of their monomial bytes.
//!
//! * A **state** term is a basis state of the stabilizer coordinates with a
//!   parameter monomial: `[exponents][state bits]`.
//! * An **operator** term is a Pauli word in the same coordinates,
//!   `P|s⟩ = i^φ (−1)^{b·s} |s ⊕ a⟩`: `[exponents][a][b]`. The phase is carried the way
//!   every KIR term carries it: odd `φ` in the imaginary flag, the sign in the coefficient.
//!
//! `T_n`, the part of the perturbation that changes `Q` by `n`, is not a stream: it is
//! [`KirOp::Apply`] followed by [`KirOp::Project`] onto `Q + n`, evaluated on each state
//! (the `T_n` components are selected by the current state).

use std::time::Instant;

use num_bigint::BigUint;
use smol_str::SmolStr;
use weyl_num::{Fp, PrimeId, Rational, reconstruct_with_denominator};
use weyl_types::{ExponentVector, Trunc};

use crate::sort::{SortStats, SortingSink};
use crate::stream::{
    CasError, KirOp, MemBudget, Sector, SourceRef, SpillDir, Stream, StreamId, TermRecord, TermSink,
};

/// Where the parameter exponents and the state bits sit in a monomial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// The expansion variables, one exponent byte each, in this order.
    pub vars: Vec<SmolStr>,
    /// Bytes of a basis state (and of each of an operator's two masks).
    pub state_bytes: usize,
}

impl Layout {
    fn n_vars(&self) -> usize {
        self.vars.len()
    }

    pub fn state_len(&self) -> usize {
        self.n_vars() + self.state_bytes
    }

    pub fn operator_len(&self) -> usize {
        self.n_vars() + 2 * self.state_bytes
    }

    /// The monomial of a state term.
    pub fn state_mono(&self, exponents: &[u8], state: &[u8]) -> Vec<u8> {
        debug_assert!(exponents.len() == self.n_vars() && state.len() == self.state_bytes);
        [exponents, state].concat()
    }

    /// The monomial of an operator term with flip mask `a` and sign mask `b`.
    pub fn operator_mono(&self, exponents: &[u8], flip: &[u8], sign: &[u8]) -> Vec<u8> {
        debug_assert!(flip.len() == self.state_bytes && sign.len() == self.state_bytes);
        [exponents, flip, sign].concat()
    }
}

/// One unperturbed term's contribution to `Q`: `cost` when it is excited, which is when
/// the parity of the state on `dep` differs from `sign_flip`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QTerm {
    pub dep: Vec<u8>,
    pub sign_flip: bool,
    pub cost: i64,
}

fn parity(a: &[u8], b: &[u8]) -> bool {
    a.iter()
        .zip(b)
        .fold(0u32, |acc, (x, y)| acc ^ (x & y).count_ones())
        & 1
        == 1
}

/// Instantiates SIR templates on a concrete cluster for [`KirOp::Load`].
pub trait Source {
    /// Push the operator terms `src` names into `sink`, in the machine's layout.
    fn load(&self, src: &SourceRef, sink: &mut dyn TermSink<Fp>) -> Result<(), CasError>;
}

/// One reconstructed term of a [`KirOp::Reconstruct`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RationalTerm {
    pub mono: Vec<u8>,
    pub imaginary: bool,
    pub value: Rational,
}

/// What executing a [`KirOp`] yields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KirValue {
    Stream(StreamId),
    Table(Vec<RationalTerm>),
}

/// Work counters of a machine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KirStats {
    pub ops: u64,
    /// Largest number of terms one operator generated before merging.
    pub terms_peak: u64,
    pub terms_total: u64,
    pub spill_bytes: u64,
    pub normalize_ms: u64,
}

/// An executor of KIR operators.
pub struct KirMachine<'a> {
    layout: Layout,
    q_terms: Vec<QTerm>,
    source: &'a dyn Source,
    budget: MemBudget,
    spill: SpillDir,
    threads: usize,
    /// Number of coefficient slots of every stream.
    n_primes: usize,
    /// `D`: the coefficients are residues of `D · value` ([`KirOp::Reconstruct`]).
    denominator: BigUint,
    streams: Vec<Option<Stream<Fp>>>,
    stats: KirStats,
}

impl<'a> KirMachine<'a> {
    /// A machine for streams of `n_primes` coefficients in `layout`. `q_terms` defines `Q`
    /// for [`KirOp::Project`], `source` instantiates templates for [`KirOp::Load`].
    pub fn new(
        layout: Layout,
        q_terms: Vec<QTerm>,
        source: &'a dyn Source,
        n_primes: usize,
        budget: MemBudget,
        spill: SpillDir,
    ) -> Self {
        Self {
            layout,
            q_terms,
            source,
            budget,
            spill,
            threads: 1,
            n_primes,
            denominator: BigUint::from(1u32),
            streams: Vec::new(),
            stats: KirStats::default(),
        }
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// The common denominator [`KirOp::Reconstruct`] divides by.
    pub fn set_denominator(&mut self, d: BigUint) {
        self.denominator = d;
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn stats(&self) -> KirStats {
        self.stats
    }

    /// Hand a stream to the machine (it is normalized first).
    pub fn insert(&mut self, stream: Stream<Fp>) -> Result<StreamId, CasError> {
        let mut sink = self.sink();
        for rec in stream.records {
            let imaginary = rec.is_imaginary();
            sink.push_flagged(&rec.coeff, &rec.mono, imaginary);
        }
        self.finish(sink)
    }

    pub fn stream(&self, id: StreamId) -> Result<&Stream<Fp>, CasError> {
        self.streams
            .get(id.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(CasError::UnknownStream(id.0))
    }

    /// Drop a stream the plan no longer needs.
    pub fn release(&mut self, id: StreamId) {
        if let Some(slot) = self.streams.get_mut(id.0 as usize) {
            *slot = None;
        }
    }

    /// `Q` of a basis state, accumulated in `i128` to prevent wrap-around.
    pub fn q_of_i128(&self, state: &[u8]) -> i128 {
        self.q_terms
            .iter()
            .filter(|t| t.sign_flip ^ parity(&t.dep, state))
            .map(|t| i128::from(t.cost))
            .sum()
    }

    /// `Q` of a basis state.
    pub fn q_of(&self, state: &[u8]) -> i64 {
        i64::try_from(self.q_of_i128(state)).expect("quasiparticle number overflow")
    }

    fn sink(&self) -> SortingSink<Fp> {
        SortingSink::new(self.n_primes, &self.budget, &self.spill).with_threads(self.threads)
    }

    fn finish(&mut self, sink: SortingSink<Fp>) -> Result<StreamId, CasError> {
        let t0 = Instant::now();
        let (stream, sort): (Stream<Fp>, SortStats) = sink.finish_with_stats()?;
        self.stats.ops += 1;
        self.stats.terms_peak = self.stats.terms_peak.max(sort.terms_in);
        self.stats.terms_total += sort.terms_in;
        self.stats.spill_bytes += sort.spilled_bytes;
        self.stats.normalize_ms += t0.elapsed().as_millis() as u64;
        self.streams.push(Some(stream));
        Ok(StreamId(self.streams.len() as u32 - 1))
    }

    fn check_len(
        &self,
        rec: &TermRecord<Fp>,
        expected: usize,
        what: &'static str,
    ) -> Result<(), CasError> {
        if rec.mono.len() == expected {
            Ok(())
        } else {
            Err(CasError::Layout {
                what,
                expected,
                got: rec.mono.len(),
            })
        }
    }

    /// The product of two coefficient vectors, times `i^quarter_turns` and the phases of
    /// the two factors: `(coefficients, imaginary)`.
    fn phase_product(
        a: &TermRecord<Fp>,
        b: &TermRecord<Fp>,
        negate: bool,
    ) -> Result<(Vec<Fp>, bool), CasError> {
        if a.coeff.len() != b.coeff.len() {
            return Err(CasError::CoefficientContext {
                slot: a.coeff.len().min(b.coeff.len()),
            });
        }
        // i^{fa} · i^{fb}: both imaginary gives i² = −1.
        let both = a.is_imaginary() && b.is_imaginary();
        let mut coeff = Vec::with_capacity(a.coeff.len());
        for (slot, (x, y)) in a.coeff.iter().zip(&b.coeff).enumerate() {
            if x.p != y.p
                && x.p != weyl_num::PrimeId::UNIVERSAL
                && y.p != weyl_num::PrimeId::UNIVERSAL
            {
                return Err(CasError::CoefficientContext { slot });
            }
            let p = *x * *y;
            coeff.push(if negate ^ both { -p } else { p });
        }
        Ok((coeff, a.is_imaginary() ^ b.is_imaginary()))
    }

    fn add_exponents(&self, a: &[u8], b: &[u8]) -> Result<Vec<u8>, CasError> {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.checked_add(*y).ok_or(CasError::ExponentOverflow))
            .collect()
    }

    fn truncated(&self, trunc: &Trunc, exponents: &[u8]) -> bool {
        // The term's exponent vector in the truncation's own variable order; a variable
        // the layout does not have has exponent zero.
        let mono = ExponentVector(
            trunc
                .vars
                .vars
                .iter()
                .map(|v| {
                    self.layout
                        .vars
                        .iter()
                        .position(|w| w == v)
                        .map_or(0, |i| u32::from(exponents[i]))
                })
                .collect(),
        );
        trunc.generators.iter().any(|g| g.divides(&mono))
    }

    /// Execute one operator.
    pub fn exec(&mut self, op: &KirOp) -> Result<KirValue, CasError> {
        let nv = self.layout.n_vars();
        let sb = self.layout.state_bytes;
        let mut sink = self.sink();
        match op {
            KirOp::Load(src) => self.source.load(src, &mut sink)?,
            KirOp::Normalize(a) => {
                for rec in self.stream(*a)?.iter() {
                    sink.push_flagged(&rec.coeff, &rec.mono, rec.is_imaginary());
                }
            }
            KirOp::Multiply(a, b) => {
                // (a₁, b₁)(a₂, b₂): the right factor acts first, so the left one's sign
                // mask sees the state already flipped by a₂.
                let (left, right) = (self.stream(*a)?, self.stream(*b)?);
                for x in left.iter() {
                    self.check_len(x, self.layout.operator_len(), "operator")?;
                    let (xa, xb) = (&x.mono[nv..nv + sb], &x.mono[nv + sb..]);
                    for y in right.iter() {
                        self.check_len(y, self.layout.operator_len(), "operator")?;
                        let (ya, yb) = (&y.mono[nv..nv + sb], &y.mono[nv + sb..]);
                        let mut mono = self.add_exponents(&x.mono[..nv], &y.mono[..nv])?;
                        mono.extend(xa.iter().zip(ya).map(|(p, q)| p ^ q));
                        mono.extend(xb.iter().zip(yb).map(|(p, q)| p ^ q));
                        let (coeff, imaginary) = Self::phase_product(x, y, parity(xb, ya))?;
                        sink.push_flagged(&coeff, &mono, imaginary);
                    }
                }
            }
            KirOp::Apply(o, s) => {
                let (ops, states) = (self.stream(*o)?, self.stream(*s)?);
                for st in states.iter() {
                    self.check_len(st, self.layout.state_len(), "state")?;
                    let bits = &st.mono[nv..];
                    for x in ops.iter() {
                        self.check_len(x, self.layout.operator_len(), "operator")?;
                        let (xa, xb) = (&x.mono[nv..nv + sb], &x.mono[nv + sb..]);
                        let mut mono = self.add_exponents(&x.mono[..nv], &st.mono[..nv])?;
                        mono.extend(bits.iter().zip(xa).map(|(p, q)| p ^ q));
                        let (coeff, imaginary) = Self::phase_product(x, st, parity(xb, bits))?;
                        sink.push_flagged(&coeff, &mono, imaginary);
                    }
                }
            }
            KirOp::Project(
                a,
                Sector {
                    quasiparticle_number,
                    ..
                },
            ) => {
                for rec in self.stream(*a)?.iter() {
                    self.check_len(rec, self.layout.state_len(), "state")?;
                    let keep = quasiparticle_number
                        .is_none_or(|q| self.q_of_i128(&rec.mono[nv..]) == i128::from(q));
                    if keep {
                        sink.push_flagged(&rec.coeff, &rec.mono, rec.is_imaginary());
                    }
                }
            }
            KirOp::Truncate(a, trunc) => {
                for rec in self.stream(*a)?.iter() {
                    if rec.mono.len() < nv {
                        return Err(CasError::Layout {
                            what: "term",
                            expected: nv,
                            got: rec.mono.len(),
                        });
                    }
                    if !self.truncated(trunc, &rec.mono[..nv]) {
                        sink.push_flagged(&rec.coeff, &rec.mono, rec.is_imaginary());
                    }
                }
            }
            KirOp::Reconstruct(a) => {
                let mut table = Vec::new();
                for rec in self.stream(*a)?.iter() {
                    let residues: Vec<(u64, u64)> =
                        rec.coeff.iter().map(|c| (c.value(), c.modulus())).collect();
                    let value = reconstruct_with_denominator(&residues, &self.denominator)
                        .map_err(|e| CasError::Reconstruct(e.to_string()))?;
                    table.push(RationalTerm {
                        mono: rec.mono.clone(),
                        imaginary: rec.is_imaginary(),
                        value,
                    });
                }
                self.stats.ops += 1;
                return Ok(KirValue::Table(table));
            }
        }
        self.finish(sink).map(KirValue::Stream)
    }

    /// Execute an operator whose result is a stream.
    pub fn run(&mut self, op: &KirOp) -> Result<StreamId, CasError> {
        match self.exec(op)? {
            KirValue::Stream(id) => Ok(id),
            KirValue::Table(_) => Err(CasError::NotAStream),
        }
    }

    /// The coefficient of a state stream on one basis state at one parameter monomial,
    /// real component: zero in every prime if the term is absent.
    pub fn amplitude(
        &self,
        id: StreamId,
        exponents: &[u8],
        state: &[u8],
        primes: &[PrimeId],
    ) -> Result<(Vec<Fp>, Vec<Fp>), CasError> {
        let stream = self.stream(id)?;
        let mono = self.layout.state_mono(exponents, state);
        let zero: Vec<Fp> = primes.iter().map(|&p| Fp::zero_in(p)).collect();
        let find = |imaginary: bool| {
            stream
                .records
                .binary_search_by(|r| {
                    (r.mono.as_slice(), r.is_imaginary()).cmp(&(&mono, imaginary))
                })
                .map_or_else(|_| zero.clone(), |i| stream.records[i].coeff.clone())
        };
        Ok((find(false), find(true)))
    }
}
