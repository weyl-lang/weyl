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
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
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
    /// Per-lane moduli for four canonical residue words, when supported.
    fn four_moduli(_ctx: &[Self::Ctx]) -> Option<[u64; 4]> {
        None
    }
    fn ctx(self) -> Self::Ctx;
    /// The context of a slot that has seen both `a` and `b`, or `None` if they conflict.
    fn join_ctx(a: Self::Ctx, b: Self::Ctx) -> Option<Self::Ctx>;
    fn to_word(self) -> u64;
    fn from_word(word: u64, ctx: Self::Ctx) -> Self;
}

impl WireCoeff for Fp {
    type Ctx = PrimeId;

    fn four_moduli(ctx: &[PrimeId]) -> Option<[u64; 4]> {
        let ids: [PrimeId; 4] = ctx.try_into().ok()?;
        if ids.contains(&PrimeId::UNIVERSAL) {
            return None;
        }
        Some(ids.map(PrimeId::modulus))
    }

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
        Fp::new(word, ctx)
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

fn add_four_residues(lanes: &mut [u64; 4], words: &[u8; 32], p: &[u64; 4]) {
    for i in 0..4 {
        let rhs = u64::from_le_bytes(words[i * 8..i * 8 + 8].try_into().unwrap());
        // The true difference lies in [-p, p), so its top bit indicates underflow.
        let diff = (lanes[i] + rhs).wrapping_sub(p[i]);
        let mask = 0u64.wrapping_sub(diff >> 63);
        lanes[i] = diff.wrapping_add(mask & p[i]);
    }
}

fn accumulate<F: WireCoeff>(
    acc: &mut [u64],
    record: &[u8],
    ctx: &mut [F::Ctx],
    moduli: Option<&[u64; 4]>,
) {
    if let Some(p) = moduli {
        let lanes: &mut [u64; 4] = acc.try_into().expect("four coefficient slots");
        let words: &[u8; 32] = record[HEADER_BYTES..HEADER_BYTES + 32].try_into().unwrap();
        add_four_residues(lanes, words, p);
    } else {
        for (i, lane) in acc.iter_mut().enumerate() {
            let sum = F::from_word(*lane, ctx[i]) + F::from_word(rec_coeff(record, 0, i), ctx[i]);
            ctx[i] = sum.ctx();
            *lane = sum.to_word();
        }
    }
}

fn is_zero_word<F: WireCoeff>(w: u64, ctx: F::Ctx) -> bool {
    F::from_word(w, ctx).is_zero()
}

/// Sort the records at `offs` and append them to `out` with like terms merged and
/// all-zero terms dropped.
fn sort_and_merge<F: WireCoeff>(
    buf: &[u8],
    ctx: &mut [F::Ctx],
    offs: &mut [u32],
    out: &mut Vec<u8>,
) {
    let k = ctx.len();
    let mut scratch = vec![0u32; offs.len()];
    radix_sort(buf, k, offs, &mut scratch, 0);
    drop(scratch);
    let moduli = F::four_moduli(ctx);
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
            accumulate::<F>(&mut acc, &buf[offs[j] as usize..], ctx, moduli.as_ref());
            j += 1;
        }
        if acc
            .iter()
            .zip(ctx.iter())
            .any(|(&w, &c)| !is_zero_word::<F>(w, c))
        {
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

/// Map a finished spill file read-only. `None` when the platform or filesystem cannot map
/// it (or it is empty), in which case the caller falls back to buffered reads.
fn map_spill(path: &std::path::Path) -> io::Result<Option<memmap2::Mmap>> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(None);
    }
    // SAFETY: spill files are private to this process: each is created under a unique
    // name, written completely and closed before it is opened for reading, never written
    // again, and only removed after every reader (and so this mapping) is dropped. The
    // mapping is read-only and every access goes through bounds-checked slicing.
    Ok(unsafe { memmap2::Mmap::map(&file) }.ok())
}

/// Reads the records of one run in order.
struct Cursor<D> {
    src: Src<D>,
    start: usize,
    end: usize,
    k: usize,
    live: bool,
}

enum Src<D> {
    Mem(D),
    Mapped(memmap2::Mmap),
    File {
        reader: BufReader<File>,
        record: Vec<u8>,
    },
}

impl<D: AsRef<[u8]>> Cursor<D> {
    fn new(src: Src<D>, k: usize) -> Self {
        Self {
            src,
            k,
            start: 0,
            end: 0,
            live: false,
        }
    }

    fn advance(&mut self) -> io::Result<()> {
        let truncated = || io::Error::new(io::ErrorKind::UnexpectedEof, "truncated run record");
        let data = match &mut self.src {
            Src::Mem(data) => D::as_ref(data),
            Src::Mapped(map) => &map[..],
            Src::File { reader, record } => {
                self.live = !reader.fill_buf()?.is_empty();
                if self.live {
                    record.resize(HEADER_BYTES, 0);
                    reader.read_exact(record)?;
                    let len = rec_len(record, 0);
                    if len < HEADER_BYTES {
                        return Err(truncated());
                    }
                    record.resize(len, 0);
                    reader.read_exact(&mut record[HEADER_BYTES..])?;
                }
                return Ok(());
            }
        };
        self.start = self.end;
        self.live = self.start < data.len();
        if self.live {
            let rest = &data[self.start..];
            let header = rest.get(..HEADER_BYTES).ok_or_else(truncated)?;
            let len = rec_len(header, 0);
            if len < HEADER_BYTES || len > rest.len() {
                return Err(truncated());
            }
            self.end += len;
        }
        Ok(())
    }

    fn record(&self) -> &[u8] {
        match &self.src {
            Src::Mem(data) => &data.as_ref()[self.start..self.end],
            Src::Mapped(map) => &map[self.start..self.end],
            Src::File { record, .. } => record,
        }
    }

    fn key(&self) -> (&[u8], u16) {
        rec_key(self.record(), 0, self.k)
    }
}

impl<'a> Cursor<&'a [u8]> {
    fn open(run: &'a Run, k: usize) -> io::Result<Self> {
        let src = match run {
            Run::Mem(data) => Src::Mem(data.as_slice()),
            Run::File(file) => file_src(file)?,
        };
        let mut cursor = Cursor::new(src, k);
        cursor.advance()?;
        Ok(cursor)
    }
}

fn file_src<D>(file: &SpillFile) -> io::Result<Src<D>> {
    Ok(match map_spill(&file.path)? {
        Some(map) => Src::Mapped(map),
        None => Src::File {
            reader: BufReader::with_capacity(1 << 16, File::open(&file.path)?),
            record: Vec::new(),
        },
    })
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
    fn ahead(cursors: &[Cursor<&[u8]>], a: usize, b: usize) -> bool {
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

    fn replay(&mut self, cursors: &[Cursor<&[u8]>], mut s: usize) {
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

    fn new(cursors: &[Cursor<&[u8]>]) -> Self {
        let mut tree = Self {
            tree: vec![NO_SOURCE; cursors.len().max(1)],
        };
        for s in (0..cursors.len()).rev() {
            tree.replay(cursors, s);
        }
        tree
    }
}

/// Receives one merged term: its component flag, coefficient words, monomial, and active ctx.
type Emit<'a, C> = dyn FnMut(u16, &[u64], &[u8], &[C]) -> io::Result<()> + 'a;

/// k-way merge of sorted runs: `emit(flag, coeff, mono, ctx)` for every surviving term in key
/// order, like terms of different runs merged and all-zero terms dropped.
fn merge_runs<F: WireCoeff>(
    runs: &[Run],
    ctx: &mut [F::Ctx],
    emit: &mut Emit<'_, F::Ctx>,
) -> io::Result<()> {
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
    let moduli = F::four_moduli(ctx);
    let mut acc = vec![0u64; k];
    let mut mono: Vec<u8> = Vec::new();
    loop {
        let w = tree.tree[0];
        if !cursors[w].live {
            break;
        }
        let head = &cursors[w];
        if pending && head.key() == (mono.as_slice(), flag) {
            accumulate::<F>(&mut acc, head.record(), ctx, moduli.as_ref());
        } else {
            if pending
                && acc
                    .iter()
                    .zip(ctx.iter())
                    .any(|(&w, &c)| !is_zero_word::<F>(w, c))
            {
                emit(flag, &acc, &mono, ctx)?;
            }
            pending = true;
            flag = head.key().1;
            for (slot, a) in acc.iter_mut().enumerate() {
                *a = rec_coeff(head.record(), 0, slot);
            }
            mono.clear();
            mono.extend_from_slice(head.key().0);
        }
        cursors[w].advance()?;
        tree.replay(&cursors, w);
    }
    if pending
        && acc
            .iter()
            .zip(ctx.iter())
            .any(|(&w, &c)| !is_zero_word::<F>(w, c))
    {
        emit(flag, &acc, &mono, ctx)?;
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
    width_locked: bool,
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
            width_locked: n_primes > 0,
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
        if !self.width_locked {
            self.n_primes = coeff.len();
            self.width_locked = true;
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
        let k = self.ctx.len();
        let n = self.offsets.len();
        let mut out = Vec::new();
        if self.threads == 1 || n < PARALLEL_MIN_TERMS {
            sort_and_merge::<F>(buf, &mut self.ctx, &mut self.offsets, &mut out);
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
        let base_ctx = &self.ctx;
        let parts: Vec<(Vec<u8>, Vec<F::Ctx>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter_mut()
                .map(|range| {
                    scope.spawn(move || {
                        let mut part = Vec::new();
                        let mut local_ctx = base_ctx.clone();
                        sort_and_merge::<F>(buf, &mut local_ctx, range, &mut part);
                        (part, local_ctx)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a sorting thread panicked"))
                .collect()
        });
        out.reserve(parts.iter().map(|(p, _)| p.len()).sum());
        for (part, local_ctx) in parts {
            for (slot, c) in self.ctx.iter_mut().zip(local_ctx) {
                if let Some(joined) = F::join_ctx(*slot, c) {
                    *slot = joined;
                }
            }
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
        let mut ctx = self.ctx.clone();
        match self.spill.clone() {
            Some(dir) => {
                std::fs::create_dir_all(&dir)?;
                let file = SpillFile {
                    path: self.spill_path(&dir),
                };
                let mut writer = BufWriter::with_capacity(1 << 16, File::create(&file.path)?);
                let mut record = Vec::new();
                let mut bytes = 0u64;
                merge_runs::<F>(runs, &mut ctx, &mut |flag, coeff, mono, _| {
                    record.clear();
                    write_record(&mut record, flag, coeff, mono);
                    bytes += record.len() as u64;
                    writer.write_all(&record)
                })?;
                self.ctx = ctx;
                writer.flush()?;
                self.stats.spilled_runs += 1;
                self.stats.spilled_bytes += bytes;
                Ok(Run::File(file))
            }
            None => {
                let mut out = Vec::new();
                merge_runs::<F>(runs, &mut ctx, &mut |flag, coeff, mono, _| {
                    write_record(&mut out, flag, coeff, mono);
                    Ok(())
                })?;
                self.ctx = ctx;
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
        let mut ctx = self.ctx.clone();
        let mut raw_records: Vec<(u16, Vec<u64>, Vec<u8>)> = Vec::new();
        merge_runs::<F>(&self.runs, &mut ctx, &mut |flag, coeff, mono, _| {
            raw_records.push((flag, coeff.to_vec(), mono.to_vec()));
            Ok(())
        })?;
        self.ctx = ctx.clone();
        let records: Vec<TermRecord<F>> = raw_records
            .into_iter()
            .map(|(flag, coeff, mono)| {
                let coeff = coeff
                    .iter()
                    .zip(&ctx)
                    .map(|(&w, &c)| F::from_word(w, c))
                    .collect();
                TermRecord::new(coeff, mono, flag != 0)
            })
            .collect();
        self.runs.clear();
        self.stats.terms_out = records.len() as u64;
        Ok((Stream::from_sorted(records, self.n_primes), self.stats))
    }

    /// Merge all runs and stream normalized [`TermRecord`]s directly to `emit` without
    /// materializing the full output in memory.
    pub fn finish_to_callback(
        mut self,
        mut emit: impl FnMut(TermRecord<F>) -> io::Result<()>,
    ) -> Result<SortStats, CasError> {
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
        let mut ctx = self.ctx.clone();
        let mut count = 0u64;
        merge_runs::<F>(&self.runs, &mut ctx, &mut |flag, coeff, mono, cur_ctx| {
            let coeff = coeff
                .iter()
                .zip(cur_ctx)
                .map(|(&w, &c)| F::from_word(w, c))
                .collect();
            count += 1;
            emit(TermRecord::new(coeff, mono.to_vec(), flag != 0))
        })?;
        self.ctx = ctx;
        self.runs.clear();
        self.stats.terms_out = count;
        Ok(self.stats)
    }

    /// Finish external-memory merge into a lazy [`SortedStream`] backed by a single merged
    /// run (kept on disk when a spill directory is active) without materializing a `Vec` of
    /// all output terms in memory.
    pub fn finish_streaming(mut self) -> Result<(SortedStream<F>, SortStats), CasError> {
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

        let mut ctx = self.ctx.clone();
        let mut terms_out = 0u64;
        let final_run = if self.runs.is_empty() {
            Run::Mem(Vec::new())
        } else if self.runs.len() == 1 {
            // Single run already sorted and merged; count records lazily or reuse directly.
            let run = self.runs.pop().unwrap();
            // Count output terms for stats without keeping them in memory.
            let mut cur = Cursor::open(&run, ctx.len())?;
            while cur.live {
                terms_out += 1;
                cur.advance()?;
            }
            run
        } else {
            let runs = std::mem::take(&mut self.runs);
            let merged = match self.spill.clone() {
                Some(dir) => {
                    std::fs::create_dir_all(&dir)?;
                    let file = SpillFile {
                        path: self.spill_path(&dir),
                    };
                    let mut writer = BufWriter::with_capacity(1 << 16, File::create(&file.path)?);
                    let mut record = Vec::new();
                    let mut bytes = 0u64;
                    merge_runs::<F>(&runs, &mut ctx, &mut |flag, coeff, mono, _| {
                        record.clear();
                        write_record(&mut record, flag, coeff, mono);
                        bytes += record.len() as u64;
                        terms_out += 1;
                        writer.write_all(&record)
                    })?;
                    self.ctx = ctx.clone();
                    writer.flush()?;
                    self.stats.spilled_runs += 1;
                    self.stats.spilled_bytes += bytes;
                    Run::File(file)
                }
                None => {
                    let mut out = Vec::new();
                    merge_runs::<F>(&runs, &mut ctx, &mut |flag, coeff, mono, _| {
                        write_record(&mut out, flag, coeff, mono);
                        terms_out += 1;
                        Ok(())
                    })?;
                    self.ctx = ctx.clone();
                    Run::Mem(out)
                }
            };
            drop(runs);
            merged
        };

        self.stats.terms_out = terms_out;
        let stream = SortedStream::open(final_run, ctx, self.n_primes)?;
        Ok((stream, self.stats))
    }
}

/// Lazy iterator over a merged sorted run (either in-memory or disk-backed spill file).
///
/// Dropping a disk-backed [`SortedStream`] automatically removes its temporary spill file.
pub struct SortedStream<F: WireCoeff> {
    /// Kept alive so the spill file stays on disk while `reader` reads it.
    _run: Run,
    disk_backed: bool,
    reader: Cursor<Vec<u8>>,
    ctx: Vec<F::Ctx>,
    n_primes: usize,
    done: bool,
    _marker: PhantomData<F>,
}

impl<F: WireCoeff> SortedStream<F> {
    fn open(run: Run, ctx: Vec<F::Ctx>, n_primes: usize) -> Result<Self, CasError> {
        let (disk_backed, reader, kept_run) = match run {
            Run::Mem(data) => (false, Src::Mem(data), Run::Mem(Vec::new())),
            Run::File(f) => (true, file_src(&f)?, Run::File(f)),
        };
        Ok(Self {
            _run: kept_run,
            disk_backed,
            reader: Cursor::new(reader, ctx.len()),
            ctx,
            n_primes,
            done: false,
            _marker: PhantomData,
        })
    }

    /// Whether this stream is backed by an on-disk spill file rather than an in-memory buffer.
    pub fn is_disk_backed(&self) -> bool {
        self.disk_backed
    }

    pub fn n_primes(&self) -> usize {
        self.n_primes
    }

    /// Materialize the remaining records into an in-memory [`Stream`].
    pub fn collect_stream(self) -> Result<Stream<F>, CasError> {
        let n_primes = self.n_primes;
        let mut records = Vec::new();
        for item in self {
            records.push(item?);
        }
        Ok(Stream::from_sorted(records, n_primes))
    }
}

impl<F: WireCoeff> Iterator for SortedStream<F> {
    type Item = Result<TermRecord<F>, CasError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if let Err(error) = self.reader.advance() {
            self.done = true;
            return Some(Err(CasError::Io(error)));
        }
        if !self.reader.live {
            self.done = true;
            return None;
        }
        let record = self.reader.record();
        let coeff = self
            .ctx
            .iter()
            .enumerate()
            .map(|(slot, &ctx)| F::from_word(rec_coeff(record, 0, slot), ctx))
            .collect();
        let (mono, flag) = self.reader.key();
        let mono = mono.to_vec();
        Some(Ok(TermRecord::new(coeff, mono, flag != 0)))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_spill_reads_records_and_rejects_truncation() {
        let mut buf = Vec::new();
        write_record(&mut buf, 0, &[7], b"ab");
        write_record(&mut buf, 1, &[9], b"c");
        let path = std::env::temp_dir().join(format!("weyl-sort-map-{}", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        let map = map_spill(&path)
            .unwrap()
            .expect("a non-empty spill file maps");
        let mut cursor = Cursor::<&[u8]>::new(Src::Mapped(map), 1);
        cursor.advance().unwrap();
        assert_eq!(cursor.key(), (&b"ab"[..], 0));
        cursor.advance().unwrap();
        assert_eq!(cursor.key(), (&b"c"[..], 1));
        cursor.advance().unwrap();
        assert!(!cursor.live);
        drop(cursor);
        // A damaged file is an error, not a panic.
        std::fs::write(&path, &buf[..buf.len() - 1]).unwrap();
        let map = map_spill(&path).unwrap().unwrap();
        let mut cursor = Cursor::<&[u8]>::new(Src::Mapped(map), 1);
        cursor.advance().unwrap();
        assert!(cursor.advance().is_err());
        drop(cursor);
        std::fs::write(&path, b"").unwrap();
        assert!(map_spill(&path).unwrap().is_none());
        let _ = std::fs::remove_file(&path);
    }
}
