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
    /// Reconstruct from a wire word already guaranteed to be in canonical form.
    #[inline(always)]
    fn from_canonical_word(word: u64, ctx: Self::Ctx) -> Self {
        Self::from_word(word, ctx)
    }
    /// Fast zero test on a canonical wire word.
    #[inline(always)]
    fn is_zero_word(word: u64, ctx: Self::Ctx) -> bool {
        Self::from_canonical_word(word, ctx).is_zero()
    }
}

impl WireCoeff for Fp {
    type Ctx = PrimeId;

    #[inline(always)]
    fn four_moduli(ctx: &[PrimeId]) -> Option<[u64; 4]> {
        let ids: [PrimeId; 4] = ctx.try_into().ok()?;
        if ids.contains(&PrimeId::UNIVERSAL) {
            return None;
        }
        Some(ids.map(PrimeId::modulus))
    }

    #[inline(always)]
    fn ctx(self) -> PrimeId {
        self.p
    }

    #[inline(always)]
    fn join_ctx(a: PrimeId, b: PrimeId) -> Option<PrimeId> {
        if a == b {
            Some(a)
        } else if a == PrimeId::UNIVERSAL {
            Some(b)
        } else if b == PrimeId::UNIVERSAL {
            Some(a)
        } else {
            None
        }
    }

    #[inline(always)]
    fn to_word(self) -> u64 {
        self.v
    }

    #[inline(always)]
    fn from_word(word: u64, ctx: PrimeId) -> Self {
        Fp::new(word, ctx)
    }

    #[inline(always)]
    fn from_canonical_word(word: u64, ctx: PrimeId) -> Self {
        Fp::from_canonical(word, ctx)
    }

    #[inline(always)]
    fn is_zero_word(word: u64, _ctx: PrimeId) -> bool {
        word == 0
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

#[inline(always)]
fn mono_prefix(mono: &[u8]) -> u64 {
    if mono.len() >= 8 {
        u64::from_be_bytes(mono[..8].try_into().unwrap())
    } else {
        let mut bytes = [0u8; 8];
        bytes[..mono.len()].copy_from_slice(mono);
        u64::from_be_bytes(bytes)
    }
}

/// Offset into `buf` paired with the zero-padded first 8 bytes of its monomial in big-endian
/// order. Because `a < b => prefix(a) <= prefix(b)`, radix sorting on `prefix` never touches
/// the 16+ MiB term buffer until tie-breaking equal prefixes.
#[derive(Copy, Clone, Debug, Default)]
struct SortEntry {
    prefix: u64,
    off: u32,
}

#[inline(always)]
fn write_record(out: &mut Vec<u8>, flag: u16, coeff: &[u64], mono: &[u8]) {
    let len = record_len(coeff.len(), mono.len());
    let start = out.len();
    out.resize(start + len, 0);
    let dst = &mut out[start..start + len];
    dst[0..4].copy_from_slice(&(len as u32).to_le_bytes());
    dst[4..6].copy_from_slice(&(mono.len() as u16).to_le_bytes());
    dst[6..8].copy_from_slice(&flag.to_le_bytes());
    for (i, &c) in coeff.iter().enumerate() {
        let off = HEADER_BYTES + i * 8;
        dst[off..off + 8].copy_from_slice(&c.to_le_bytes());
    }
    let m_start = HEADER_BYTES + coeff.len() * 8;
    dst[m_start..m_start + mono.len()].copy_from_slice(mono);
}

#[inline(always)]
fn cmp_entries(buf: &[u8], k: usize, a: SortEntry, b: SortEntry) -> std::cmp::Ordering {
    a.prefix
        .cmp(&b.prefix)
        .then_with(|| rec_key(buf, a.off as usize, k).cmp(&rec_key(buf, b.off as usize, k)))
}

/// Ping-pong MSD radix sort on the inline 8-byte `prefix` (0 accesses to `buf` during radix
/// passes). When `src_in_a` is true, input is in `a` and final sorted output is always written
/// into `a`.
fn radix_sort_entries(
    buf: &[u8],
    k: usize,
    a: &mut [SortEntry],
    b: &mut [SortEntry],
    byte_idx: usize,
    src_in_a: bool,
) {
    let n = a.len();
    if n <= SMALL_BUCKET || byte_idx >= 8 {
        if !src_in_a {
            a.copy_from_slice(b);
        }
        if n > 1 {
            a.sort_unstable_by(|&x, &y| cmp_entries(buf, k, x, y));
        }
        return;
    }
    let shift = (7 - byte_idx) * 8;
    let mut starts = [0usize; 257];
    if src_in_a {
        for &e in a.iter() {
            starts[((e.prefix >> shift) as u8 as usize) + 1] += 1;
        }
        for i in 0..256 {
            starts[i + 1] += starts[i];
        }
        let mut next = starts;
        for &e in a.iter() {
            let bucket = (e.prefix >> shift) as u8 as usize;
            b[next[bucket]] = e;
            next[bucket] += 1;
        }
    } else {
        for &e in b.iter() {
            starts[((e.prefix >> shift) as u8 as usize) + 1] += 1;
        }
        for i in 0..256 {
            starts[i + 1] += starts[i];
        }
        let mut next = starts;
        for &e in b.iter() {
            let bucket = (e.prefix >> shift) as u8 as usize;
            a[next[bucket]] = e;
            next[bucket] += 1;
        }
    }
    let next_in_a = !src_in_a;
    for bucket in 0..256 {
        let (s, e) = (starts[bucket], starts[bucket + 1]);
        let len = e - s;
        if len == 0 {
            continue;
        }
        if len == 1 {
            if !next_in_a {
                a[s] = b[s];
            }
            continue;
        }
        radix_sort_entries(buf, k, &mut a[s..e], &mut b[s..e], byte_idx + 1, next_in_a);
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

#[inline(always)]
fn is_zero_word<F: WireCoeff>(w: u64, ctx: F::Ctx) -> bool {
    F::is_zero_word(w, ctx)
}

/// Sort the records at `entries` and append them to `out` with like terms merged and
/// all-zero terms dropped.
fn sort_and_merge<F: WireCoeff>(
    buf: &[u8],
    ctx: &mut [F::Ctx],
    entries: &mut [SortEntry],
    scratch: &mut Vec<SortEntry>,
    out: &mut Vec<u8>,
) {
    let k = ctx.len();
    scratch.resize(entries.len(), SortEntry::default());
    radix_sort_entries(buf, k, entries, &mut scratch[..entries.len()], 0, true);
    let moduli = F::four_moduli(ctx);
    let mut acc = vec![0u64; k];
    let mut i = 0;
    while i < entries.len() {
        let entry = entries[i];
        let o = entry.off as usize;
        let key = rec_key(buf, o, k);
        for (slot, a) in acc.iter_mut().enumerate() {
            *a = rec_coeff(buf, o, slot);
        }
        let mut j = i + 1;
        while j < entries.len()
            && entries[j].prefix == entry.prefix
            && rec_key(buf, entries[j].off as usize, k) == key
        {
            accumulate::<F>(
                &mut acc,
                &buf[entries[j].off as usize..],
                ctx,
                moduli.as_ref(),
            );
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
    prefix: u64,
    mono_len: u16,
    flag: u16,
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
            prefix: 0,
            mono_len: 0,
            flag: 0,
        }
    }

    #[inline(always)]
    fn cache_head(&mut self) {
        let (mlen, flag, prefix) = {
            let rec = self.record();
            let mlen = rec_mono_len(rec, 0);
            let flag = rec_flag(rec, 0);
            let m_start = HEADER_BYTES + 8 * self.k;
            let prefix = mono_prefix(&rec[m_start..m_start + mlen]);
            (mlen as u16, flag, prefix)
        };
        self.mono_len = mlen;
        self.flag = flag;
        self.prefix = prefix;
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
                    self.cache_head();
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
            self.cache_head();
        }
        Ok(())
    }

    #[inline(always)]
    fn record(&self) -> &[u8] {
        match &self.src {
            Src::Mem(data) => &data.as_ref()[self.start..self.end],
            Src::Mapped(map) => &map[self.start..self.end],
            Src::File { record, .. } => record,
        }
    }

    #[inline(always)]
    fn mono(&self) -> &[u8] {
        let rec = self.record();
        let m_start = HEADER_BYTES + 8 * self.k;
        &rec[m_start..m_start + self.mono_len as usize]
    }

    #[inline(always)]
    fn key(&self) -> (&[u8], u16) {
        (self.mono(), self.flag)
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
            (true, true) => {
                let ca = &cursors[a];
                let cb = &cursors[b];
                match ca.prefix.cmp(&cb.prefix) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => (ca.key(), a) < (cb.key(), b),
                }
            }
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
    let mut cur_prefix = 0u64;
    let moduli = F::four_moduli(ctx);
    let mut acc = vec![0u64; k];
    let mut mono: Vec<u8> = Vec::new();
    loop {
        let w = tree.tree[0];
        if !cursors[w].live {
            break;
        }
        let head = &cursors[w];
        if pending
            && head.prefix == cur_prefix
            && head.flag == flag
            && head.mono() == mono.as_slice()
        {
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
            cur_prefix = head.prefix;
            flag = head.flag;
            let rec = head.record();
            for (slot, a) in acc.iter_mut().enumerate() {
                *a = rec_coeff(rec, 0, slot);
            }
            mono.clear();
            mono.extend_from_slice(head.mono());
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

#[inline(always)]
fn mono_eq_fast(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    if n != b.len() {
        return false;
    }
    match n {
        12 => {
            u64::from_ne_bytes(a[..8].try_into().unwrap())
                == u64::from_ne_bytes(b[..8].try_into().unwrap())
                && u32::from_ne_bytes(a[8..12].try_into().unwrap())
                    == u32::from_ne_bytes(b[8..12].try_into().unwrap())
        }
        8 => {
            u64::from_ne_bytes(a[..8].try_into().unwrap())
                == u64::from_ne_bytes(b[..8].try_into().unwrap())
        }
        4 => {
            u32::from_ne_bytes(a[..4].try_into().unwrap())
                == u32::from_ne_bytes(b[..4].try_into().unwrap())
        }
        16 => {
            u128::from_ne_bytes(a[..16].try_into().unwrap())
                == u128::from_ne_bytes(b[..16].try_into().unwrap())
        }
        _ => a == b,
    }
}

#[derive(Default)]
struct CachedSinkBuffers {
    buf: Vec<u8>,
    entries: Vec<SortEntry>,
    scratch: Vec<SortEntry>,
    ht: Vec<HtSlot>,
}

thread_local! {
    static SINK_BUFFER_CACHE: std::cell::RefCell<CachedSinkBuffers> =
        std::cell::RefCell::new(CachedSinkBuffers::default());
}

/// Minimum buffer size to enable in-buffer open-addressing hash aggregation.
const HASH_AGG_MIN_BUFFER: usize = 1 << 20;

#[derive(Copy, Clone, Debug)]
struct HtSlot {
    hash: u32,
    off: u32,
}

impl HtSlot {
    const EMPTY: Self = Self {
        hash: 0,
        off: u32::MAX,
    };
}

#[inline(always)]
fn hash_key(prefix: u64, mono: &[u8], flag: u16) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (prefix ^ ((flag as u64) << 48) ^ (mono.len() as u64)).wrapping_mul(K);
    if mono.len() > 8 {
        let tail = &mono[8..];
        let mut i = 0;
        while i + 8 <= tail.len() {
            let w = u64::from_le_bytes(tail[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            i += 8;
        }
        if i < tail.len() {
            let mut rem = 0u64;
            for (shift, &b) in tail[i..].iter().enumerate() {
                rem |= (b as u64) << (shift * 8);
            }
            h = (h.rotate_left(5) ^ rem).wrapping_mul(K);
        }
    }
    h ^ (h >> 33)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_four_residues_in_place_avx2(dst: *mut u8, rhs: [u64; 4], p: &[u64; 4]) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `dst` points to 32 valid writable bytes and AVX2 is supported.
    unsafe {
        let a = _mm256_loadu_si256(dst.cast::<__m256i>());
        let b = _mm256_loadu_si256(rhs.as_ptr().cast::<__m256i>());
        let pv = _mm256_loadu_si256(p.as_ptr().cast::<__m256i>());
        let sum = _mm256_add_epi64(a, b);
        let diff = _mm256_sub_epi64(sum, pv);
        // Each prime < 2^63, so `diff` is negative (as signed i64) iff `sum < p`.
        let mask = _mm256_cmpgt_epi64(_mm256_setzero_si256(), diff);
        let res = _mm256_add_epi64(diff, _mm256_and_si256(mask, pv));
        _mm256_storeu_si256(dst.cast::<__m256i>(), res);
    }
}

#[inline(always)]
fn accumulate_words_in_place<F: WireCoeff>(
    buf: &mut [u8],
    off: usize,
    coeff: &[F],
    ctx: &mut [F::Ctx],
    moduli: Option<&[u64; 4]>,
) {
    if let Some(p) = moduli {
        let base = off + HEADER_BYTES;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let rhs = [
                coeff[0].to_word(),
                coeff[1].to_word(),
                coeff[2].to_word(),
                coeff[3].to_word(),
            ];
            debug_assert!(base + 32 <= buf.len());
            // SAFETY: `base + 32 <= buf.len()` for a 4-prime record and AVX2 is detected.
            unsafe { add_four_residues_in_place_avx2(buf.as_mut_ptr().add(base), rhs, p) };
            return;
        }
        for i in 0..4 {
            let s = base + i * 8;
            let cur = u64::from_le_bytes(buf[s..s + 8].try_into().unwrap());
            let rhs = coeff[i].to_word();
            let diff = (cur + rhs).wrapping_sub(p[i]);
            let mask = 0u64.wrapping_sub(diff >> 63);
            let sum = diff.wrapping_add(mask & p[i]);
            buf[s..s + 8].copy_from_slice(&sum.to_le_bytes());
        }
    } else {
        let base = off + HEADER_BYTES;
        for (i, &rhs) in coeff.iter().enumerate() {
            let s = base + i * 8;
            let cur = u64::from_le_bytes(buf[s..s + 8].try_into().unwrap());
            let sum = F::from_canonical_word(cur, ctx[i]) + rhs;
            ctx[i] = sum.ctx();
            buf[s..s + 8].copy_from_slice(&sum.to_word().to_le_bytes());
        }
    }
}

/// A [`TermSink`] that normalizes what it is given in bounded memory.
#[derive(Debug)]
pub struct SortingSink<F: WireCoeff> {
    /// Coefficient slots per term; `0` until the first term fixes it.
    n_primes: usize,
    width_locked: bool,
    ctx: Vec<F::Ctx>,
    four_moduli: Option<[u64; 4]>,
    buf: Vec<u8>,
    entries: Vec<SortEntry>,
    scratch: Vec<SortEntry>,
    /// Optional in-buffer open-addressing hash table for on-the-fly aggregation.
    ht: Vec<HtSlot>,
    ht_mask: usize,
    ht_max_load: usize,
    buf_limit: usize,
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
        let (ht_cap, buf_limit) = if buffer_bytes >= HASH_AGG_MIN_BUFFER {
            let cap = (buffer_bytes / 32).next_power_of_two().clamp(1024, 1 << 19);
            let ht_bytes = cap * std::mem::size_of::<HtSlot>();
            (
                cap,
                buffer_bytes.saturating_sub(ht_bytes).max(MIN_BUFFER_BYTES),
            )
        } else {
            (0, buffer_bytes)
        };
        let (buf, entries, scratch, ht) = SINK_BUFFER_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            let mut buf = std::mem::take(&mut cache.buf);
            buf.clear();
            let mut entries = std::mem::take(&mut cache.entries);
            entries.clear();
            let mut scratch = std::mem::take(&mut cache.scratch);
            scratch.clear();
            let mut ht = std::mem::take(&mut cache.ht);
            if ht_cap > 0 {
                if ht.len() == ht_cap {
                    ht.fill(HtSlot::EMPTY);
                } else {
                    ht.clear();
                    ht.resize(ht_cap, HtSlot::EMPTY);
                }
            } else {
                ht.clear();
            }
            (buf, entries, scratch, ht)
        });
        Self {
            n_primes,
            width_locked: n_primes > 0,
            ctx: Vec::new(),
            four_moduli: None,
            buf,
            entries,
            scratch,
            ht,
            ht_mask: ht_cap.saturating_sub(1),
            ht_max_load: (ht_cap * 7) / 10,
            buf_limit,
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
            self.four_moduli = F::four_moduli(&self.ctx);
        } else if self.four_moduli.is_some()
            && coeff[0].ctx() == self.ctx[0]
            && coeff[1].ctx() == self.ctx[1]
            && coeff[2].ctx() == self.ctx[2]
            && coeff[3].ctx() == self.ctx[3]
        {
            // Fast path: all 4 coefficient slots match the established prime contexts.
        } else {
            for (slot, c) in coeff.iter().enumerate() {
                let prev = self.ctx[slot];
                let joined =
                    F::join_ctx(prev, c.ctx()).ok_or(CasError::CoefficientContext { slot })?;
                if joined != prev {
                    self.ctx[slot] = joined;
                    self.four_moduli = F::four_moduli(&self.ctx);
                }
            }
        }
        if mono.len() > u16::MAX as usize {
            return Err(CasError::MonomialTooLong { len: mono.len() });
        }
        let len = record_len(self.n_primes, mono.len());
        let flag = if imaginary { FLAG_IMAGINARY } else { 0 };
        let prefix = mono_prefix(mono);

        if !self.ht.is_empty() {
            let h64 = hash_key(prefix, mono, flag);
            let tag = (h64 >> 32) as u32;
            let k = self.n_primes;
            let mut idx = (h64 as usize) & self.ht_mask;
            loop {
                let slot = self.ht[idx];
                if slot.off == u32::MAX {
                    break;
                }
                if slot.hash == tag {
                    let off = slot.off as usize;
                    if rec_flag(&self.buf, off) == flag
                        && mono_eq_fast(rec_mono(&self.buf, off, k), mono)
                    {
                        accumulate_words_in_place::<F>(
                            &mut self.buf,
                            off,
                            coeff,
                            &mut self.ctx,
                            self.four_moduli.as_ref(),
                        );
                        self.stats.terms_in += 1;
                        return Ok(());
                    }
                }
                idx = (idx + 1) & self.ht_mask;
            }
            if !self.entries.is_empty()
                && (self.buf.len() + len > self.buf_limit || self.entries.len() >= self.ht_max_load)
            {
                self.flush()?;
                // Re-probe in the cleared table.
                idx = (h64 as usize) & self.ht_mask;
                while self.ht[idx].off != u32::MAX {
                    idx = (idx + 1) & self.ht_mask;
                }
            }
            let start = self.buf.len();
            self.ht[idx] = HtSlot {
                hash: tag,
                off: start as u32,
            };
            self.entries.push(SortEntry {
                prefix,
                off: start as u32,
            });
            self.buf.resize(start + len, 0);
            let dst = &mut self.buf[start..start + len];
            dst[0..4].copy_from_slice(&(len as u32).to_le_bytes());
            dst[4..6].copy_from_slice(&(mono.len() as u16).to_le_bytes());
            dst[6..8].copy_from_slice(&flag.to_le_bytes());
            for (i, c) in coeff.iter().enumerate() {
                let off = HEADER_BYTES + i * 8;
                dst[off..off + 8].copy_from_slice(&c.to_word().to_le_bytes());
            }
            let m_start = HEADER_BYTES + coeff.len() * 8;
            dst[m_start..m_start + mono.len()].copy_from_slice(mono);
            self.stats.terms_in += 1;
            return Ok(());
        }

        if !self.entries.is_empty() && self.buf.len() + len > self.buffer_bytes {
            self.flush()?;
        }
        let start = self.buf.len();
        self.entries.push(SortEntry {
            prefix,
            off: start as u32,
        });
        self.buf.resize(start + len, 0);
        let dst = &mut self.buf[start..start + len];
        dst[0..4].copy_from_slice(&(len as u32).to_le_bytes());
        dst[4..6].copy_from_slice(&(mono.len() as u16).to_le_bytes());
        dst[6..8].copy_from_slice(&flag.to_le_bytes());
        for (i, c) in coeff.iter().enumerate() {
            let off = HEADER_BYTES + i * 8;
            dst[off..off + 8].copy_from_slice(&c.to_word().to_le_bytes());
        }
        let m_start = HEADER_BYTES + coeff.len() * 8;
        dst[m_start..m_start + mono.len()].copy_from_slice(mono);
        self.stats.terms_in += 1;
        Ok(())
    }

    fn push_stream(&mut self, s: &Stream<F>) -> Result<(), CasError> {
        let total = s.len();
        if total == 0 {
            return Ok(());
        }
        if self.ht.is_empty() {
            for i in 0..total {
                let rec = s.get(i);
                self.try_push(rec.coeff, rec.mono, rec.is_imaginary())?;
            }
            return Ok(());
        }

        // Pre-reserve buffer and entries to avoid repeated realloc+memcpy during ingest.
        let est_unique = total.min(self.ht_max_load);
        let first = s.get(0);
        let est_rec = record_len(first.coeff.len(), first.mono.len());
        let want_buf = est_unique.saturating_mul(est_rec).min(self.buf_limit);
        if self.buf.capacity() < want_buf {
            self.buf.reserve(want_buf - self.buf.len());
        }
        if self.entries.capacity() < est_unique {
            self.entries.reserve(est_unique - self.entries.len());
        }

        // Prime the sink with the first term so `ctx` and `four_moduli` are initialized.
        self.try_push(first.coeff, first.mono, first.is_imaginary())?;

        // 2-stage software-pipelined batching (MLP=16):
        // Stage 1: hash 16 keys and prefetch `ht[idx]`.
        // Stage 2: read `ht[idx]` (L1 hit) and prefetch `buf[off]`.
        // Stage 3: accumulate in-place (L1 hit) or fall back to `try_push` on miss/collision.
        const BATCH: usize = 16;
        let ht_mask = self.ht_mask;
        let k = self.n_primes;
        let mut i = 1usize;
        let mut hashes = [0u64; BATCH];
        let mut offs = [u32::MAX; BATCH];

        while i < total {
            let count = (total - i).min(BATCH);
            // Stage 1: hash + prefetch `ht`.
            for (b, hash) in hashes[..count].iter_mut().enumerate() {
                let rec = s.get(i + b);
                let h = hash_key(mono_prefix(rec.mono), rec.mono, rec.flags & FLAG_IMAGINARY);
                *hash = h;
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        self.ht.as_ptr().add((h as usize) & ht_mask).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            // Stage 2: probe first `ht` slot + prefetch `buf[off]`.
            for b in 0..count {
                let h = hashes[b];
                let slot = self.ht[(h as usize) & ht_mask];
                if slot.off != u32::MAX && slot.hash == (h >> 32) as u32 {
                    offs[b] = slot.off;
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            self.buf.as_ptr().add(slot.off as usize).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                } else {
                    offs[b] = u32::MAX;
                }
            }
            // Stage 3: fast-path in-place accumulation or fallback to `try_push`.
            for b in 0..count {
                let off = offs[b];
                let rec = s.get(i + b);
                if off != u32::MAX
                    && self.four_moduli.is_some()
                    && rec.coeff.len() == 4
                    && rec.coeff[0].ctx() == self.ctx[0]
                    && rec.coeff[1].ctx() == self.ctx[1]
                    && rec.coeff[2].ctx() == self.ctx[2]
                    && rec.coeff[3].ctx() == self.ctx[3]
                {
                    let off_u = off as usize;
                    let flag = rec.flags & FLAG_IMAGINARY;
                    if off_u < self.buf.len()
                        && rec_flag(&self.buf, off_u) == flag
                        && mono_eq_fast(rec_mono(&self.buf, off_u, k), rec.mono)
                    {
                        accumulate_words_in_place::<F>(
                            &mut self.buf,
                            off_u,
                            rec.coeff,
                            &mut self.ctx,
                            self.four_moduli.as_ref(),
                        );
                        self.stats.terms_in += 1;
                        continue;
                    }
                }
                let runs = self.stats.runs;
                self.try_push(rec.coeff, rec.mono, rec.is_imaginary())?;
                // A flush rewrote `buf` and cleared `ht`: the offsets probed in stage 2
                // point into the old buffer, so the rest of the batch takes the slow path.
                if self.stats.runs != runs {
                    offs[b + 1..count].fill(u32::MAX);
                }
            }
            i += count;
        }
        Ok(())
    }

    /// Sort the buffer into a run.
    fn sorted_run(&mut self) -> Vec<u8> {
        let buf = &self.buf;
        let k = self.ctx.len();
        let n = self.entries.len();
        let mut out = Vec::with_capacity(buf.len() / 2);
        if self.threads == 1 || n < PARALLEL_MIN_TERMS {
            sort_and_merge::<F>(
                buf,
                &mut self.ctx,
                &mut self.entries,
                &mut self.scratch,
                &mut out,
            );
            return out;
        }
        // Sample splitters, then one key range per thread; like terms share a range, so
        // the concatenation of the ranges is the sorted, merged run.
        let threads = self.threads;
        let m = (threads * 32).min(n);
        let mut sample: Vec<SortEntry> = (0..m).map(|i| self.entries[i * n / m]).collect();
        sample.sort_unstable_by(|&a, &b| cmp_entries(buf, k, a, b));
        let splitters: Vec<SortEntry> = (1..threads).map(|t| sample[t * m / threads]).collect();
        let mut ranges: Vec<Vec<SortEntry>> = vec![Vec::new(); threads];
        for &e in &self.entries {
            let r = splitters
                .partition_point(|&s| cmp_entries(buf, k, s, e) != std::cmp::Ordering::Greater);
            ranges[r].push(e);
        }
        let base_ctx = &self.ctx;
        let parts: Vec<(Vec<u8>, Vec<F::Ctx>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter_mut()
                .map(|range| {
                    scope.spawn(move || {
                        let mut part = Vec::new();
                        let mut local_ctx = base_ctx.clone();
                        let mut local_scratch = Vec::new();
                        sort_and_merge::<F>(
                            buf,
                            &mut local_ctx,
                            range,
                            &mut local_scratch,
                            &mut part,
                        );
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
        if self.entries.is_empty() {
            return Ok(());
        }
        let run = self.sorted_run();
        self.buf.clear();
        self.entries.clear();
        if !self.ht.is_empty() {
            self.ht.fill(HtSlot::EMPTY);
        }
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
        // Fast path: everything fit in the single hash-aggregated buffer (no prior runs).
        if self.runs.is_empty() && !self.ht.is_empty() {
            if self.entries.is_empty() {
                return Ok((Stream::empty(self.n_primes), self.stats));
            }
            let k = self.ctx.len();
            let n = self.entries.len();
            self.scratch.resize(n, SortEntry::default());
            radix_sort_entries(
                &self.buf,
                k,
                &mut self.entries,
                &mut self.scratch[..n],
                0,
                true,
            );
            let mut coeffs: Vec<F> = Vec::with_capacity(n * k);
            let mut monos: Vec<u8> = Vec::with_capacity(self.buf.len() / 4);
            let mut mono_offsets: Vec<u32> = Vec::with_capacity(n + 1);
            mono_offsets.push(0);
            let mut flags: Vec<u8> = Vec::with_capacity(n);
            for &entry in &self.entries {
                let off = entry.off as usize;
                let mut non_zero = false;
                for (slot, &c) in self.ctx.iter().enumerate() {
                    if !is_zero_word::<F>(rec_coeff(&self.buf, off, slot), c) {
                        non_zero = true;
                        break;
                    }
                }
                if non_zero {
                    for (slot, &c) in self.ctx.iter().enumerate() {
                        coeffs.push(F::from_canonical_word(rec_coeff(&self.buf, off, slot), c));
                    }
                    monos.extend_from_slice(rec_mono(&self.buf, off, k));
                    mono_offsets.push(monos.len() as u32);
                    flags.push(rec_flag(&self.buf, off) as u8);
                }
            }
            self.stats.runs += 1;
            self.stats.terms_out = flags.len() as u64;
            // Return large reusable buffers to thread-local cache to avoid mmap/munmap churn.
            let buf = std::mem::take(&mut self.buf);
            let entries = std::mem::take(&mut self.entries);
            let scratch = std::mem::take(&mut self.scratch);
            let ht = std::mem::take(&mut self.ht);
            SINK_BUFFER_CACHE.with(|cell| {
                let mut cache = cell.borrow_mut();
                if buf.capacity() > cache.buf.capacity() {
                    cache.buf = buf;
                }
                if entries.capacity() > cache.entries.capacity() {
                    cache.entries = entries;
                }
                if scratch.capacity() > cache.scratch.capacity() {
                    cache.scratch = scratch;
                }
                if ht.capacity() > cache.ht.capacity() {
                    cache.ht = ht;
                }
            });
            return Ok((
                Stream::from_sorted_parts(coeffs, monos, mono_offsets, flags, self.n_primes),
                self.stats,
            ));
        }
        self.flush()?;
        self.buf = Vec::new();
        self.entries = Vec::new();
        self.scratch = Vec::new();
        self.ht = Vec::new();
        while self.runs.len() > FAN_IN {
            let group: Vec<Run> = self.runs.drain(..FAN_IN).collect();
            let merged = self.merge_to_run(&group)?;
            drop(group);
            self.runs.push(merged);
            self.stats.merge_passes += 1;
        }
        let mut ctx = self.ctx.clone();
        let est_records = self
            .runs
            .iter()
            .filter_map(|r| match r {
                Run::Mem(b) if b.len() >= HEADER_BYTES => Some(b.len() / rec_len(b, 0).max(1)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let mut coeffs: Vec<F> = Vec::with_capacity(est_records * self.n_primes);
        let mut monos: Vec<u8> = Vec::new();
        let mut mono_offsets: Vec<u32> = Vec::with_capacity(est_records + 1);
        mono_offsets.push(0);
        let mut flags: Vec<u8> = Vec::with_capacity(est_records);
        merge_runs::<F>(&self.runs, &mut ctx, &mut |flag, coeff, mono, cur_ctx| {
            for (&w, &c) in coeff.iter().zip(cur_ctx) {
                coeffs.push(F::from_canonical_word(w, c));
            }
            monos.extend_from_slice(mono);
            mono_offsets.push(monos.len() as u32);
            flags.push(flag as u8);
            Ok(())
        })?;
        self.ctx = ctx;
        self.runs.clear();
        self.stats.terms_out = flags.len() as u64;
        Ok((
            Stream::from_sorted_parts(coeffs, monos, mono_offsets, flags, self.n_primes),
            self.stats,
        ))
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
        self.entries = Vec::new();
        self.scratch = Vec::new();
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
                .map(|(&w, &c)| F::from_canonical_word(w, c))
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
        self.entries = Vec::new();
        self.scratch = Vec::new();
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
        let mut coeffs = Vec::new();
        let mut monos = Vec::new();
        let mut mono_offsets = vec![0u32];
        let mut flags = Vec::new();
        for item in self {
            let rec = item?;
            coeffs.extend_from_slice(&rec.coeff);
            monos.extend_from_slice(&rec.mono);
            mono_offsets.push(monos.len() as u32);
            flags.push(rec.header.flags as u8);
        }
        Ok(Stream::from_sorted_parts(
            coeffs,
            monos,
            mono_offsets,
            flags,
            n_primes,
        ))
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
    sink.push_stream(&s)?;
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
        write_record(&mut out, flag, &words, rec.mono);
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
