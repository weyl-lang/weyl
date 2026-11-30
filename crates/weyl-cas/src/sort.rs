//! Sort-merge normalization of KIR term streams with external-memory runs
//!.
//!
//! Terms are written into a fixed-size buffer in the flat wire layout
//! (`[TermHeader][coeff: [u64; K]][mono][pad to 8]`). A full buffer is sorted by monomial
//! bytes (MSD radix sort, comparison sort on small buckets), like terms are merged and
//! all-zero terms dropped, and the result is kept as a sorted run. Runs beyond the memory
//! budget are spilled to the spill directory; [`SortingSink::finish`] merges all runs with
//! a loser tree, merging like terms across runs on the fly.
//!
//! The byte order of the keys is a total order and coefficient addition is commutative and
//! associative, so the output is a function of the multiset of terms pushed: it does not
//! depend on the buffer size, on where runs were cut, on whether they were spilled, or on
//! the number of sorting threads (results never depend on scheduling). [`crate::normalize_naive`] is the
//! hash-table reference the differential tests compare against.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use weyl_num::{Field, Fp, PrimeId};

use crate::stream::{CasError, FLAG_IMAGINARY, MemBudget, SpillDir, Stream, TermRecord, TermSink};

/// A coefficient with a one-word wire form.
///
/// The word alone does not say which field it lives in; that is the slot's context (for
/// [`Fp`], the prime), which a stream fixes once per coefficient slot.
pub trait WireCoeff: Field + Send + Sync {
    type Ctx: Copy + Eq + Send + Sync + std::fmt::Debug;
    fn ctx(self) -> Self::Ctx;
    /// The context of a slot that has seen both `a` and `b`, or `None` if they conflict.
    fn join_ctx(a: Self::Ctx, b: Self::Ctx) -> Option<Self::Ctx>;
    fn to_word(self) -> u64;
    fn from_word(word: u64, ctx: Self::Ctx) -> Self;
}

impl WireCoeff for Fp {
    type Ctx = PrimeId;

    fn ctx(self) -> PrimeId {
        self.p
    }

    fn join_ctx(a: PrimeId, b: PrimeId) -> Option<PrimeId> {
        if a == PrimeId::UNIVERSAL {
            Some(b)
        } else if b == PrimeId::UNIVERSAL || a == b {
            Some(a)
        } else {
            None
        }
    }

    fn to_word(self) -> u64 {
        self.v
    }

    fn from_word(word: u64, ctx: PrimeId) -> Self {
        Fp { v: word, p: ctx }
    }
}

/// Default size of the term buffer.
pub const DEFAULT_BUFFER_BYTES: usize = 256 << 20;
/// Smallest buffer a budget can ask for.
const MIN_BUFFER_BYTES: usize = 1 << 10;
/// Runs merged at once; more are merged in several passes.
const FAN_IN: usize = 256;
/// Buckets up to this size are finished by a comparison sort.
const SMALL_BUCKET: usize = 48;
/// Deepest radix level; keys that agree this far are finished by a comparison sort.
const MAX_RADIX_DEPTH: usize = 64;
/// Buffers with fewer terms are sorted on one thread.
const PARALLEL_MIN_TERMS: usize = 1 << 12;
const HEADER_BYTES: usize = 8;

fn record_len(k: usize, mono_len: usize) -> usize {
    (HEADER_BYTES + 8 * k + mono_len + 7) & !7
}

fn rec_len(buf: &[u8], off: usize) -> usize {
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes")) as usize
}

fn rec_mono_len(buf: &[u8], off: usize) -> usize {
    u16::from_le_bytes(buf[off + 4..off + 6].try_into().expect("2 bytes")) as usize
}

fn rec_flag(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(buf[off + 6..off + 8].try_into().expect("2 bytes")) & FLAG_IMAGINARY
}

fn rec_coeff(buf: &[u8], off: usize, slot: usize) -> u64 {
    let s = off + HEADER_BYTES + 8 * slot;
    u64::from_le_bytes(buf[s..s + 8].try_into().expect("8 bytes"))
}

fn rec_mono(buf: &[u8], off: usize, k: usize) -> &[u8] {
    let s = off + HEADER_BYTES + 8 * k;
    &buf[s..s + rec_mono_len(buf, off)]
}

/// The sort key: monomial bytes, then the real component before the imaginary one.
fn rec_key(buf: &[u8], off: usize, k: usize) -> (&[u8], u16) {
    (rec_mono(buf, off, k), rec_flag(buf, off))
}

fn write_record(out: &mut Vec<u8>, flag: u16, coeff: &[u64], mono: &[u8]) {
    let len = record_len(coeff.len(), mono.len());
    let start = out.len();
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.extend_from_slice(&(mono.len() as u16).to_le_bytes());
    out.extend_from_slice(&flag.to_le_bytes());
    for c in coeff {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(mono);
    out.resize(start + len, 0);
}

/// MSD radix sort of record offsets by key, bucket `0` holding the keys that end here.
fn radix_sort(buf: &[u8], k: usize, offs: &mut [u32], scratch: &mut [u32], depth: usize) {
    if offs.len() <= SMALL_BUCKET || depth >= MAX_RADIX_DEPTH {
        offs.sort_unstable_by(|&a, &b| {
            rec_key(buf, a as usize, k).cmp(&rec_key(buf, b as usize, k))
        });
        return;
    }
    let bucket = |o: u32| {
        let mono = rec_mono(buf, o as usize, k);
        mono.get(depth).map_or(0, |&b| b as usize + 1)
    };
    let mut starts = [0usize; 258];
    for &o in offs.iter() {
        starts[bucket(o) + 1] += 1;
    }
    for b in 0..257 {
        starts[b + 1] += starts[b];
    }
    let mut next = starts;
    for &o in offs.iter() {
        let b = bucket(o);
        scratch[next[b]] = o;
        next[b] += 1;
    }
    offs.copy_from_slice(scratch);
    // Keys that end here share their monomial: real before imaginary.
    offs[..starts[1]].sort_unstable_by_key(|&o| rec_flag(buf, o as usize));
    for b in 1..257 {
        let (s, e) = (starts[b], starts[b + 1]);
        if e - s > 1 {
            radix_sort(buf, k, &mut offs[s..e], &mut scratch[s..e], depth + 1);
        }
    }
}

fn add_words<F: WireCoeff>(a: u64, b: u64, ctx: F::Ctx) -> u64 {
    (F::from_word(a, ctx) + F::from_word(b, ctx)).to_word()
}

fn is_zero_word<F: WireCoeff>(w: u64, ctx: F::Ctx) -> bool {
    F::from_word(w, ctx).is_zero()
}

/// Sort the records at `offs` and append them to `out` with like terms merged and
/// all-zero terms dropped.
fn sort_and_merge<F: WireCoeff>(buf: &[u8], ctx: &[F::Ctx], offs: &mut [u32], out: &mut Vec<u8>) {
    let k = ctx.len();
    let mut scratch = vec![0u32; offs.len()];
    radix_sort(buf, k, offs, &mut scratch, 0);
    drop(scratch);
    let mut acc = vec![0u64; k];
    let mut i = 0;
    while i < offs.len() {
        let o = offs[i] as usize;
        let key = rec_key(buf, o, k);
        for (slot, a) in acc.iter_mut().enumerate() {
            *a = rec_coeff(buf, o, slot);
        }
        let mut j = i + 1;
        while j < offs.len() && rec_key(buf, offs[j] as usize, k) == key {
            for (slot, a) in acc.iter_mut().enumerate() {
                *a = add_words::<F>(*a, rec_coeff(buf, offs[j] as usize, slot), ctx[slot]);
            }
            j += 1;
        }
        if acc.iter().zip(ctx).any(|(&w, &c)| !is_zero_word::<F>(w, c)) {
            write_record(out, key.1, &acc, key.0);
        }
        i = j;
    }
}

/// A spilled run; the file is removed when the run is dropped.
#[derive(Debug)]
struct SpillFile {
    path: PathBuf,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[derive(Debug)]
enum Run {
    Mem(Vec<u8>),
    File(SpillFile),
}

/// Reads the records of one run in order.
struct Cursor<'a> {
    src: Src<'a>,
    k: usize,
    live: bool,
    flag: u16,
    coeff: Vec<u64>,
    mono: Vec<u8>,
    body: Vec<u8>,
}

enum Src<'a> {
    Mem { data: &'a [u8], pos: usize },
    File(BufReader<File>),
}

impl<'a> Cursor<'a> {
    fn open(run: &'a Run, k: usize) -> io::Result<Self> {
        let src = match run {
            Run::Mem(data) => Src::Mem { data, pos: 0 },
            Run::File(f) => Src::File(BufReader::with_capacity(1 << 16, File::open(&f.path)?)),
        };
        let mut c = Self {
            src,
            k,
            live: true,
            flag: 0,
            coeff: vec![0; k],
            mono: Vec::new(),
            body: Vec::new(),
        };
        c.advance()?;
        Ok(c)
    }

    fn advance(&mut self) -> io::Result<()> {
        let mut header = [0u8; HEADER_BYTES];
        match &mut self.src {
            Src::Mem { data, pos } => {
                if *pos >= data.len() {
                    self.live = false;
                    return Ok(());
                }
                header.copy_from_slice(&data[*pos..*pos + HEADER_BYTES]);
                let len = rec_len(&header, 0);
                self.body.clear();
                self.body
                    .extend_from_slice(&data[*pos + HEADER_BYTES..*pos + len]);
                *pos += len;
            }
            Src::File(reader) => {
                let mut filled = 0;
                while filled < HEADER_BYTES {
                    let n = reader.read(&mut header[filled..])?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    self.live = false;
                    return Ok(());
                }
                if filled < HEADER_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "a spilled run ends inside a record header",
                    ));
                }
                let len = rec_len(&header, 0);
                self.body.resize(len - HEADER_BYTES, 0);
                reader.read_exact(&mut self.body)?;
            }
        }
        self.flag = rec_flag(&header, 0);
        let mono_len = rec_mono_len(&header, 0);
        for (slot, c) in self.coeff.iter_mut().enumerate() {
            *c = u64::from_le_bytes(
                self.body[8 * slot..8 * slot + 8]
                    .try_into()
                    .expect("8 bytes"),
            );
        }
        self.mono.clear();
        self.mono
            .extend_from_slice(&self.body[8 * self.k..8 * self.k + mono_len]);
        Ok(())
    }

    fn key(&self) -> (&[u8], u16) {
        (&self.mono, self.flag)
    }
}

/// Tournament tree of losers over the heads of the runs.
struct LoserTree {
    /// `tree[0]` is the winner, `tree[1..]` the losers of the internal matches.
    tree: Vec<usize>,
}

const NO_SOURCE: usize = usize::MAX;

impl LoserTree {
    /// Whether source `a` is ahead of source `b`: smaller key, ties to the lower index,
    /// exhausted sources last. `NO_SOURCE` is ahead of everything (used while building).
    fn ahead(cursors: &[Cursor<'_>], a: usize, b: usize) -> bool {
        if a == NO_SOURCE {
            return true;
        }
        if b == NO_SOURCE {
            return false;
        }
        match (cursors[a].live, cursors[b].live) {
            (true, false) => true,
            (false, true) => false,
            (false, false) => a < b,
            (true, true) => (cursors[a].key(), a) < (cursors[b].key(), b),
        }
    }

    fn replay(&mut self, cursors: &[Cursor<'_>], mut s: usize) {
        let k = cursors.len();
        let mut t = (s + k) / 2;
        while t > 0 {
            if Self::ahead(cursors, self.tree[t], s) {
                std::mem::swap(&mut s, &mut self.tree[t]);
            }
            t /= 2;
        }
        self.tree[0] = s;
    }

    fn new(cursors: &[Cursor<'_>]) -> Self {
        let mut tree = Self {
            tree: vec![NO_SOURCE; cursors.len().max(1)],
        };
        for s in (0..cursors.len()).rev() {
            tree.replay(cursors, s);
        }
        tree
    }
}

/// Receives one merged term: its component flag, coefficient words and monomial.
type Emit<'a> = dyn FnMut(u16, &[u64], &[u8]) -> io::Result<()> + 'a;

/// k-way merge of sorted runs: `emit(flag, coeff, mono)` for every surviving term in key
/// order, like terms of different runs merged and all-zero terms dropped.
fn merge_runs<F: WireCoeff>(runs: &[Run], ctx: &[F::Ctx], emit: &mut Emit<'_>) -> io::Result<()> {
    let k = ctx.len();
    let mut cursors = Vec::with_capacity(runs.len());
    for run in runs {
        cursors.push(Cursor::open(run, k)?);
    }
    if cursors.is_empty() {
        return Ok(());
    }
    let mut tree = LoserTree::new(&cursors);
    let mut pending = false;
    let mut flag = 0u16;
    let mut acc = vec![0u64; k];
    let mut mono: Vec<u8> = Vec::new();
    let nonzero = |acc: &[u64]| acc.iter().zip(ctx).any(|(&w, &c)| !is_zero_word::<F>(w, c));
    loop {
        let w = tree.tree[0];
        if !cursors[w].live {
            break;
        }
        let head = &cursors[w];
        if pending && head.key() == (mono.as_slice(), flag) {
            for (slot, a) in acc.iter_mut().enumerate() {
                *a = add_words::<F>(*a, head.coeff[slot], ctx[slot]);
            }
        } else {
            if pending && nonzero(&acc) {
                emit(flag, &acc, &mono)?;
            }
            pending = true;
            flag = head.flag;
            acc.copy_from_slice(&head.coeff);
            mono.clear();
            mono.extend_from_slice(&head.mono);
        }
        cursors[w].advance()?;
        tree.replay(&cursors, w);
    }
    if pending && nonzero(&acc) {
        emit(flag, &acc, &mono)?;
    }
    Ok(())
}

/// What a [`SortingSink`] did, for tests and telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SortStats {
    /// Terms pushed.
    pub terms_in: u64,
    /// Terms in the normalized stream.
    pub terms_out: u64,
    /// Sorted runs formed from full buffers (and the last, partial one).
    pub runs: u64,
    /// Runs written to the spill directory, intermediate merge outputs included.
    pub spilled_runs: u64,
    pub spilled_bytes: u64,
    /// Intermediate merge passes (more than [`FAN_IN`] runs).
    pub merge_passes: u64,
}

static SINK_ID: AtomicU64 = AtomicU64::new(0);

/// A [`TermSink`] that normalizes what it is given in bounded memory.
#[derive(Debug)]
pub struct SortingSink<F: WireCoeff> {
    /// Coefficient slots per term; `0` until the first term fixes it.
    n_primes: usize,
    ctx: Vec<F::Ctx>,
    buf: Vec<u8>,
    offsets: Vec<u32>,
    buffer_bytes: usize,
    /// Bytes of sorted runs that may stay in memory.
    run_budget: usize,
    threads: usize,
    spill: Option<PathBuf>,
    id: u64,
    next_file: u64,
    runs: Vec<Run>,
    mem_run_bytes: usize,
    error: Option<CasError>,
    stats: SortStats,
    _f: PhantomData<F>,
}

impl<F: WireCoeff> SortingSink<F> {
    /// A sink for terms of `n_primes` coefficients (`0`: taken from the first term).
    ///
    /// Half the budget, at most [`DEFAULT_BUFFER_BYTES`], is the term buffer; the rest may
    /// hold sorted runs before they are spilled. Without a spill directory the runs stay in
    /// memory whatever the budget says: the budget then only sets the buffer size.
    pub fn new(n_primes: usize, budget: &MemBudget, spill: &SpillDir) -> Self {
        let buffer_bytes = (budget.max_bytes / 2).clamp(
            MIN_BUFFER_BYTES,
            DEFAULT_BUFFER_BYTES.min(u32::MAX as usize),
        );
        Self {
            n_primes,
            ctx: Vec::new(),
            buf: Vec::new(),
            offsets: Vec::new(),
            buffer_bytes,
            run_budget: budget.max_bytes.saturating_sub(buffer_bytes),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            spill: spill.path.clone(),
            id: SINK_ID.fetch_add(1, Ordering::Relaxed),
            next_file: 0,
            runs: Vec::new(),
            mem_run_bytes: 0,
            error: None,
            stats: SortStats::default(),
            _f: PhantomData,
        }
    }

    /// Sort full buffers on `threads` threads. The output does not depend on it.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    fn fail(&mut self, e: CasError) {
        if self.error.is_none() {
            self.error = Some(e);
        }
    }

    fn try_push(&mut self, coeff: &[F], mono: &[u8], imaginary: bool) -> Result<(), CasError> {
        if self.n_primes == 0 && self.ctx.is_empty() {
            self.n_primes = coeff.len();
        }
        if coeff.len() != self.n_primes {
            return Err(CasError::WidthMismatch {
                expected: self.n_primes,
                got: coeff.len(),
            });
        }
        if self.ctx.is_empty() {
            self.ctx = coeff.iter().map(|c| c.ctx()).collect();
        } else {
            for (slot, c) in coeff.iter().enumerate() {
                self.ctx[slot] = F::join_ctx(self.ctx[slot], c.ctx())
                    .ok_or(CasError::CoefficientContext { slot })?;
            }
        }
        if mono.len() > u16::MAX as usize {
            return Err(CasError::MonomialTooLong { len: mono.len() });
        }
        let len = record_len(self.n_primes, mono.len());
        if !self.offsets.is_empty() && self.buf.len() + len > self.buffer_bytes {
            self.flush()?;
        }
        self.offsets.push(self.buf.len() as u32);
        let start = self.buf.len();
        self.buf.extend_from_slice(&(len as u32).to_le_bytes());
        self.buf
            .extend_from_slice(&(mono.len() as u16).to_le_bytes());
        let flag = if imaginary { FLAG_IMAGINARY } else { 0 };
        self.buf.extend_from_slice(&flag.to_le_bytes());
        for c in coeff {
            self.buf.extend_from_slice(&c.to_word().to_le_bytes());
        }
        self.buf.extend_from_slice(mono);
        self.buf.resize(start + len, 0);
        self.stats.terms_in += 1;
        Ok(())
    }

    /// Sort the buffer into a run.
    fn sorted_run(&mut self) -> Vec<u8> {
        let buf = &self.buf;
        let ctx = &self.ctx;
        let k = ctx.len();
        let n = self.offsets.len();
        let mut out = Vec::new();
        if self.threads == 1 || n < PARALLEL_MIN_TERMS {
            sort_and_merge::<F>(buf, ctx, &mut self.offsets, &mut out);
            return out;
        }
        // Sample splitters, then one key range per thread; like terms share a range, so
        // the concatenation of the ranges is the sorted, merged run.
        let threads = self.threads;
        let m = (threads * 32).min(n);
        let mut sample: Vec<u32> = (0..m).map(|i| self.offsets[i * n / m]).collect();
        sample.sort_unstable_by(|&a, &b| {
            rec_key(buf, a as usize, k).cmp(&rec_key(buf, b as usize, k))
        });
        let splitters: Vec<u32> = (1..threads).map(|t| sample[t * m / threads]).collect();
        let mut ranges: Vec<Vec<u32>> = vec![Vec::new(); threads];
        for &o in &self.offsets {
            let key = rec_key(buf, o as usize, k);
            let r = splitters.partition_point(|&s| rec_key(buf, s as usize, k) <= key);
            ranges[r].push(o);
        }
        let parts: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter_mut()
                .map(|range| {
                    scope.spawn(move || {
                        let mut part = Vec::new();
                        sort_and_merge::<F>(buf, ctx, range, &mut part);
                        part
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a sorting thread panicked"))
                .collect()
        });
        out.reserve(parts.iter().map(Vec::len).sum());
        for part in parts {
            out.extend_from_slice(&part);
        }
        out
    }

    fn spill_path(&mut self, dir: &std::path::Path) -> PathBuf {
        let name = format!(
            "weyl-cas-{}-{}-{}.run",
            std::process::id(),
            self.id,
            self.next_file
        );
        self.next_file += 1;
        dir.join(name)
    }

    fn spill_bytes(&mut self, dir: &std::path::Path, bytes: &[u8]) -> Result<Run, CasError> {
        std::fs::create_dir_all(dir)?;
        let path = self.spill_path(dir);
        let file = SpillFile { path };
        File::create(&file.path)?.write_all(bytes)?;
        self.stats.spilled_runs += 1;
        self.stats.spilled_bytes += bytes.len() as u64;
        Ok(Run::File(file))
    }

    fn flush(&mut self) -> Result<(), CasError> {
        if self.offsets.is_empty() {
            return Ok(());
        }
        let run = self.sorted_run();
        self.buf.clear();
        self.offsets.clear();
        self.stats.runs += 1;
        if run.is_empty() {
            return Ok(());
        }
        match self.spill.clone() {
            // Over the budget: every run in memory goes to disk.
            Some(dir) if self.mem_run_bytes + run.len() > self.run_budget => {
                for i in 0..self.runs.len() {
                    if let Run::Mem(bytes) = &mut self.runs[i] {
                        let bytes = std::mem::take(bytes);
                        self.runs[i] = self.spill_bytes(&dir, &bytes)?;
                    }
                }
                self.mem_run_bytes = 0;
                let spilled = self.spill_bytes(&dir, &run)?;
                self.runs.push(spilled);
            }
            _ => {
                self.mem_run_bytes += run.len();
                self.runs.push(Run::Mem(run));
            }
        }
        Ok(())
    }

    /// Merge `runs` into one run, on disk when there is a spill directory.
    fn merge_to_run(&mut self, runs: &[Run]) -> Result<Run, CasError> {
        let ctx = self.ctx.clone();
        match self.spill.clone() {
            Some(dir) => {
                std::fs::create_dir_all(&dir)?;
                let file = SpillFile {
                    path: self.spill_path(&dir),
                };
                let mut writer = BufWriter::with_capacity(1 << 16, File::create(&file.path)?);
                let mut record = Vec::new();
                let mut bytes = 0u64;
                merge_runs::<F>(runs, &ctx, &mut |flag, coeff, mono| {
                    record.clear();
                    write_record(&mut record, flag, coeff, mono);
                    bytes += record.len() as u64;
                    writer.write_all(&record)
                })?;
                writer.flush()?;
                self.stats.spilled_runs += 1;
                self.stats.spilled_bytes += bytes;
                Ok(Run::File(file))
            }
            None => {
                let mut out = Vec::new();
                merge_runs::<F>(runs, &ctx, &mut |flag, coeff, mono| {
                    write_record(&mut out, flag, coeff, mono);
                    Ok(())
                })?;
                Ok(Run::Mem(out))
            }
        }
    }

    /// The normalized stream and what producing it took.
    pub fn finish_with_stats(mut self) -> Result<(Stream<F>, SortStats), CasError> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        self.flush()?;
        self.buf = Vec::new();
        self.offsets = Vec::new();
        while self.runs.len() > FAN_IN {
            let group: Vec<Run> = self.runs.drain(..FAN_IN).collect();
            let merged = self.merge_to_run(&group)?;
            drop(group);
            self.runs.push(merged);
            self.stats.merge_passes += 1;
        }
        let ctx = self.ctx.clone();
        let mut records: Vec<TermRecord<F>> = Vec::new();
        merge_runs::<F>(&self.runs, &ctx, &mut |flag, coeff, mono| {
            let coeff = coeff
                .iter()
                .zip(&ctx)
                .map(|(&w, &c)| F::from_word(w, c))
                .collect();
            records.push(TermRecord::new(coeff, mono.to_vec(), flag != 0));
            Ok(())
        })?;
        self.runs.clear();
        self.stats.terms_out = records.len() as u64;
        Ok((Stream::from_sorted(records, self.n_primes), self.stats))
    }
}

impl<F: WireCoeff> TermSink<F> for SortingSink<F> {
    fn push(&mut self, coeff: &[F], mono: &[u8]) {
        self.push_flagged(coeff, mono, false);
    }

    fn push_flagged(&mut self, coeff: &[F], mono: &[u8], imaginary: bool) {
        if self.error.is_some() {
            return;
        }
        if let Err(e) = self.try_push(coeff, mono, imaginary) {
            self.fail(e);
        }
    }

    /// # Panics
    /// If a term was malformed or the spill directory failed; use
    /// [`SortingSink::finish_with_stats`] to handle those errors.
    fn finish(self) -> Stream<F> {
        match self.finish_with_stats() {
            Ok((stream, _)) => stream,
            Err(e) => panic!("term-stream normalization failed: {e}"),
        }
    }
}

/// [`crate::normalize`] with its errors and statistics, sorting on `threads` threads.
pub fn normalize_with<F: WireCoeff>(
    s: Stream<F>,
    budget: &MemBudget,
    spill: &SpillDir,
    threads: usize,
) -> Result<(Stream<F>, SortStats), CasError> {
    let mut sink = SortingSink::<F>::new(s.n_primes, budget, spill).with_threads(threads);
    for rec in s.records {
        let imaginary = rec.is_imaginary();
        sink.push_flagged(&rec.coeff, &rec.mono, imaginary);
    }
    sink.finish_with_stats()
}

/// The flat wire form of a stream: the records in order, each
/// `[len u32][mono_len u16][flags u16][coeff: [u64; K]][mono][pad to 8]`, little-endian.
pub fn wire_bytes<F: WireCoeff>(s: &Stream<F>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut words = Vec::new();
    for rec in s.iter() {
        words.clear();
        words.extend(rec.coeff.iter().map(|c| c.to_word()));
        let flag = if rec.is_imaginary() {
            FLAG_IMAGINARY
        } else {
            0
        };
        write_record(&mut out, flag, &words, &rec.mono);
    }
    out
}
