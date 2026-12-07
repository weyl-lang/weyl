//! KIR term-stream kernel (`TermHeader`, `TermSink`, `Stream<F>`, `KirOp`, `normalize`)
//! of the term-stream kernel. [`normalize`] is the sort-merge of
//! [`crate::sort`]; [`normalize_naive`] is the hash-table reference it is tested against.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::path::PathBuf;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use weyl_canonical::PauliWord;
use weyl_hir::SirModel;
use weyl_num::Field;
use weyl_types::Trunc;

use crate::sort::WireCoeff;

/// Bit flag in [`TermHeader::flags`] indicating the imaginary (`i`) component of a term.
/// Real (`flags & FLAG_IMAGINARY == 0`) and imaginary (`!= 0`) components of the same Pauli
/// monomial are kept distinct and never merged directly ($i^2 = -1$).
pub const FLAG_IMAGINARY: u16 = 1 << 0;

/// Fixed 8-byte aligned record header for flat KIR term streams.
///
/// Flat wire layout: `[TermHeader][coeff: [u64; K]][mono: mono_len bytes][pad to 8]`.
#[repr(C, align(8))]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TermHeader {
    pub len: u32,
    pub mono_len: u16,
    pub flags: u16,
}

impl TermHeader {
    pub const fn new(n_primes: usize, mono_len: u16, imaginary: bool) -> Self {
        let raw_len = 8 + (n_primes as u32) * 8 + (mono_len as u32);
        let aligned_len = (raw_len + 7) & !7;
        Self {
            len: aligned_len,
            mono_len,
            flags: if imaginary { FLAG_IMAGINARY } else { 0 },
        }
    }

    pub const fn is_imaginary(self) -> bool {
        (self.flags & FLAG_IMAGINARY) != 0
    }
}

/// Errors produced by KIR stream operations.
#[derive(Debug, Error)]
pub enum CasError {
    #[error("coefficient vector width mismatch: expected {expected}, got {got}")]
    WidthMismatch { expected: usize, got: usize },
    #[error("coefficient slot {slot} mixes two fields")]
    CoefficientContext { slot: usize },
    #[error("a monomial of {len} bytes does not fit the 16-bit length of a term header")]
    MonomialTooLong { len: usize },
    #[error("spill I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("no stream {0} in the machine (never created, or released)")]
    UnknownStream(u32),
    #[error("a {what} term has a monomial of {got} bytes; the layout needs {expected}")]
    Layout {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("a parameter exponent exceeds 255")]
    ExponentOverflow,
    #[error("reconstruction: {0}")]
    Reconstruct(String),
    #[error("the operator yields a table, not a stream")]
    NotAStream,
    #[error("load: {0}")]
    Source(String),
}

/// Compact in-memory representation of one KIR term record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TermRecord<F> {
    pub header: TermHeader,
    pub coeff: Vec<F>,
    pub mono: Vec<u8>,
}

impl<F> TermRecord<F> {
    pub fn try_new(coeff: Vec<F>, mono: Vec<u8>, imaginary: bool) -> Result<Self, CasError> {
        let mono_len =
            u16::try_from(mono.len()).map_err(|_| CasError::MonomialTooLong { len: mono.len() })?;
        let header = TermHeader::new(coeff.len(), mono_len, imaginary);
        Ok(Self {
            header,
            coeff,
            mono,
        })
    }

    pub fn new(coeff: Vec<F>, mono: Vec<u8>, imaginary: bool) -> Self {
        Self::try_new(coeff, mono, imaginary).expect("monomial length exceeds u16::MAX")
    }

    pub fn is_imaginary(&self) -> bool {
        self.header.is_imaginary()
    }
}

/// Memory budget configuration for KIR normalization.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemBudget {
    pub max_bytes: usize,
}

impl Default for MemBudget {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024, // 256 MiB default chunk budget
        }
    }
}

/// Where sorted runs beyond the memory budget are written.
/// Without a path nothing is spilled.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpillDir {
    pub path: Option<PathBuf>,
}

/// Handle referencing a stream inside a KIR execution graph.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StreamId(pub u32);

/// Source reference for `KirOp::Load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    pub model_name: String,
    pub template_index: usize,
}

/// Sector filter for `KirOp::Project`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sector {
    pub label: String,
    pub quasiparticle_number: Option<u32>,
}

/// Stream of KIR terms over a coefficient field `F`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stream<F> {
    pub records: Vec<TermRecord<F>>,
    pub sorted: bool,
    pub n_terms: u64,
    pub n_primes: usize,
    _f: PhantomData<F>,
}

impl<F> Default for Stream<F> {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            sorted: true,
            n_terms: 0,
            n_primes: 0,
            _f: PhantomData,
        }
    }
}

impl<F> Stream<F> {
    pub fn empty(n_primes: usize) -> Self {
        Self {
            records: Vec::new(),
            sorted: true,
            n_terms: 0,
            n_primes,
            _f: PhantomData,
        }
    }

    /// A stream of records already in normal form (sorted, merged, no zero terms).
    pub(crate) fn from_sorted(records: Vec<TermRecord<F>>, n_primes: usize) -> Self {
        let n_terms = records.len() as u64;
        Self {
            records,
            sorted: true,
            n_terms,
            n_primes,
            _f: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &TermRecord<F>> {
        self.records.iter()
    }
}

/// Streaming sink interface for emitting KIR terms.
pub trait TermSink<F: Field> {
    fn push(&mut self, coeff: &[F], mono: &[u8]);
    fn push_flagged(&mut self, coeff: &[F], mono: &[u8], imaginary: bool);
    fn finish(self) -> Stream<F>
    where
        Self: Sized;
}

/// In-memory [`TermSink`] collecting terms into a [`Stream<F>`].
#[derive(Debug, Clone)]
pub struct VecTermSink<F> {
    records: Vec<TermRecord<F>>,
    n_primes: usize,
}

impl<F> VecTermSink<F> {
    pub fn new(n_primes: usize) -> Self {
        Self {
            records: Vec::new(),
            n_primes,
        }
    }

    pub fn into_stream(self) -> Stream<F> {
        let n_terms = self.records.len() as u64;
        Stream {
            records: self.records,
            sorted: false,
            n_terms,
            n_primes: self.n_primes,
            _f: PhantomData,
        }
    }
}

impl<F: Field> TermSink<F> for VecTermSink<F> {
    fn push(&mut self, coeff: &[F], mono: &[u8]) {
        self.push_flagged(coeff, mono, false);
    }

    fn push_flagged(&mut self, coeff: &[F], mono: &[u8], imaginary: bool) {
        debug_assert!(
            self.n_primes == 0 || coeff.len() == self.n_primes,
            "coefficient width mismatch"
        );
        if self.n_primes == 0 {
            self.n_primes = coeff.len();
        }
        self.records
            .push(TermRecord::new(coeff.to_vec(), mono.to_vec(), imaginary));
    }

    fn finish(self) -> Stream<F> {
        self.into_stream()
    }
}

/// KIR streaming operators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KirOp {
    Load(SourceRef),
    Multiply(StreamId, StreamId),
    Normalize(StreamId),
    Project(StreamId, Sector),
    Truncate(StreamId, Trunc),
    Apply(StreamId, StreamId),
    Reconstruct(StreamId),
}

/// Helper to build a [`SourceRef`] from a [`SirModel`] template index.
pub fn source_ref_from_sir(model: &SirModel, template_index: usize) -> SourceRef {
    SourceRef {
        model_name: model.name.clone(),
        template_index,
    }
}

/// Encode a canonical [`PauliWord`] into monomial bytes for KIR streams.
pub fn encode_pauli_mono(word: &PauliWord) -> &[u8] {
    word.as_ref()
}

/// KIR `Normalize`: sort by `(mono, imaginary flag)`, merge like
/// terms componentwise, drop terms whose whole coefficient vector is zero.
///
/// Sort-merge over runs of at most half the budget, spilled to `spill` beyond it; the
/// result is byte-identical for every budget, spill setting and thread count.
///
/// # Panics
/// If the stream is malformed (coefficient vectors of different widths or fields) or the
/// spill directory fails; [`crate::sort::normalize_with`] returns those as errors.
pub fn normalize<F: WireCoeff>(s: Stream<F>, budget: &MemBudget, spill: &SpillDir) -> Stream<F> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    match crate::sort::normalize_with(s, budget, spill, threads) {
        Ok((stream, _)) => stream,
        Err(e) => panic!("term-stream normalization failed: {e}"),
    }
}

/// The reference normalization: a hash table keyed by `(mono, imaginary flag)`, written
/// out in key order. Everything in memory, no sorting kernel shared with [`normalize`].
pub fn normalize_naive<F: Field>(s: Stream<F>) -> Stream<F> {
    let n_primes = s.n_primes;
    let mut table: FxHashMap<(Vec<u8>, bool), Vec<F>> = FxHashMap::default();

    for rec in s.records {
        let is_imag = rec.is_imaginary();
        let key = (rec.mono, is_imag);
        match table.get_mut(&key) {
            Some(acc) => {
                for (dst, src) in acc.iter_mut().zip(rec.coeff.iter()) {
                    *dst = *dst + *src;
                }
            }
            None => {
                table.insert(key, rec.coeff);
            }
        }
    }

    // Move surviving non-zero entries into a BTreeMap for strict deterministic total order
    // independent of hash randomization or thread count (Invariant 4).
    let mut ordered: BTreeMap<(Vec<u8>, bool), Vec<F>> = BTreeMap::new();
    for (key, coeff) in table {
        if coeff.iter().any(|c| !c.is_zero()) {
            ordered.insert(key, coeff);
        }
    }

    let records: Vec<TermRecord<F>> = ordered
        .into_iter()
        .map(|((mono, imag), coeff)| TermRecord::new(coeff, mono, imag))
        .collect();
    let n_terms = records.len() as u64;

    Stream {
        records,
        sorted: true,
        n_terms,
        n_primes,
        _f: PhantomData,
    }
}
