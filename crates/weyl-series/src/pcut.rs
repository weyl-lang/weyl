//! Memoized, symmetry-reduced Knetter–Uhrig pCUT solver and deterministic binary disk cache.
//!
//! Computes dimensionless effective-Hamiltonian coefficients $C(m) \in \mathbb{Q}$ for
//! sequences $m = (m_1, \dots, m_k)$ over `allowed_delta_q` with $M(m) = \sum m_i = 0$ and
//! $C(m) \neq 0$, using:
//! - Exact 4-way sequence symmetry $\{m, -m, m^{\mathrm{rev}}, -m^{\mathrm{rev}}\}$
//! - Reachability bounding-box pruning & monotone zero-flow pruning
//! - Stack-allocated `FastRat` (`i64`/`u64` with `Rational` fallback), `SeqKey`, `FxHasher`
//! - Canonical little-endian `WEYLPCUT` v1 binary disk cache with FNV-1a checksum.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::hash::{BuildHasher, Hash, Hasher};
use std::io;
use std::path::Path;

use weyl_num::Rational;

use crate::CoeffTable;
use crate::flow::{FlowDivergenceError, sgn_i64};

const CACHE_MAGIC: &[u8; 8] = b"WEYLPCUT";
const CACHE_VERSION: u32 = 1;

/// Errors returned by high-level pCUT generation and cache operations.
#[derive(Debug)]
pub enum PcutError {
    Divergence(FlowDivergenceError),
    Cache(PcutCacheError),
}

impl fmt::Display for PcutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Divergence(e) => write!(f, "{e}"),
            Self::Cache(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PcutError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Divergence(e) => Some(e),
            Self::Cache(e) => Some(e),
        }
    }
}

impl From<FlowDivergenceError> for PcutError {
    fn from(err: FlowDivergenceError) -> Self {
        Self::Divergence(err)
    }
}

impl From<PcutCacheError> for PcutError {
    fn from(err: PcutCacheError) -> Self {
        Self::Cache(err)
    }
}

/// Errors returned when encoding, decoding, reading, or writing the pCUT binary cache.
#[derive(Debug)]
pub enum PcutCacheError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    CorruptChecksum,
    MalformedData(&'static str),
}

impl fmt::Display for PcutCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "pCUT cache I/O error: {e}"),
            Self::InvalidMagic => write!(f, "pCUT cache error: invalid magic header"),
            Self::UnsupportedVersion(v) => {
                write!(f, "pCUT cache error: unsupported format version {v}")
            }
            Self::CorruptChecksum => write!(f, "pCUT cache error: FNV-1a checksum mismatch"),
            Self::MalformedData(msg) => write!(f, "pCUT cache error: malformed data ({msg})"),
        }
    }
}

impl std::error::Error for PcutCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for PcutCacheError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Sort and deduplicate `allowed_delta_q` in ascending order.
pub fn canonical_delta_q(allowed_delta_q: &[i32]) -> Vec<i32> {
    let mut dq = allowed_delta_q.to_vec();
    dq.sort_unstable();
    dq.dedup();
    dq
}

/// Compute the deterministic cache filename for `(sorted_deduped_delta_q, max_order)`.
///
/// Example: `[-2, 0, 2]` at order 14 produces `"pcut_v1_dq_m2_0_p2_ord14.bin"`
/// (or a hash-suffixed name when `allowed_delta_q` is long).
pub fn cache_key(allowed_delta_q: &[i32], max_order: u32) -> String {
    let dq = canonical_delta_q(allowed_delta_q);
    if dq.len() <= 8 {
        let parts: Vec<String> = dq
            .iter()
            .map(|&n| {
                if n < 0 {
                    format!("m{}", n.unsigned_abs())
                } else if n > 0 {
                    format!("p{n}")
                } else {
                    "0".to_string()
                }
            })
            .collect();
        let dq_tag = if parts.is_empty() {
            "empty".to_string()
        } else {
            parts.join("_")
        };
        format!("pcut_v{CACHE_VERSION}_dq_{dq_tag}_ord{max_order}.bin")
    } else {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &n in &dq {
            for b in n.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        format!("pcut_v{CACHE_VERSION}_dq_h{h:016x}_ord{max_order}.bin")
    }
}

/// Physical energy rescaling factor $\varepsilon_0^{1 - k}$ for order $k$.
///
/// - For $k = 0$: $\varepsilon_0^1 = \varepsilon_0$ (the $Q$-operator scale in $H_0 = E_{\mathrm{ref}} + \varepsilon_0 Q$).
/// - For $k = 1$: $\varepsilon_0^0 = 1$.
/// - For $k \ge 2$: $\varepsilon_0^{1 - k} = 1 / \varepsilon_0^{k - 1}$.
///
/// # Panics
/// Panics if `energy_quantum == 0`.
pub fn energy_rescale_factor(energy_quantum: u32, order: u32) -> Rational {
    assert!(
        energy_quantum > 0,
        "energy_quantum (ε₀) must be strictly positive"
    );
    let eps = Rational::from_i64(energy_quantum as i64);
    if order == 0 {
        return eps;
    }
    if order == 1 || energy_quantum == 1 {
        return Rational::one();
    }
    let mut denom = Rational::one();
    for _ in 0..(order - 1) {
        denom = &denom * &eps;
    }
    denom.inv().expect("energy_quantum > 0 implies denom != 0")
}

/// Multiply a dimensionless coefficient $C(m)$ by $\varepsilon_0^{1-k}$.
pub fn apply_energy_scale(coeff: &Rational, energy_quantum: u32, order: u32) -> Rational {
    let scale = energy_rescale_factor(energy_quantum, order);
    coeff * &scale
}

// =============================================================================
// Allocation-free fast rational arithmetic (`FastRat`)
// =============================================================================

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

#[inline]
fn u64_to_rational(d: u64) -> Rational {
    if d <= i64::MAX as u64 {
        Rational::from_i64(d as i64)
    } else {
        let hi = Rational::from_i64((d >> 1) as i64);
        let lo = Rational::from_i64((d & 1) as i64);
        hi * Rational::from_i64(2) + lo
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FastRat {
    Small(i64, u64),
    Big(Box<Rational>),
}

impl FastRat {
    #[inline]
    const fn zero() -> Self {
        Self::Small(0, 1)
    }

    #[inline]
    const fn one() -> Self {
        Self::Small(1, 1)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        match self {
            Self::Small(n, _) => *n == 0,
            Self::Big(r) => r.is_zero(),
        }
    }

    #[inline]
    fn neg(&self) -> Self {
        match self {
            Self::Small(0, _) => Self::zero(),
            Self::Small(n, d) => {
                if let Some(neg_n) = n.checked_neg() {
                    Self::Small(neg_n, *d)
                } else {
                    Self::Big(Box::new(-self.to_rational()))
                }
            }
            Self::Big(r) => Self::Big(Box::new(-(**r).clone())),
        }
    }

    #[inline]
    fn from_i128_u128_unreduced(num: i128, den: u128) -> Option<Self> {
        if num == 0 {
            return Some(Self::zero());
        }
        let sign = num < 0;
        let num_mag = num.unsigned_abs();
        let (rn_mag, rd) = if num_mag <= u64::MAX as u128 && den <= u64::MAX as u128 {
            let n64 = num_mag as u64;
            let d64 = den as u64;
            let g = gcd_u64(n64, d64);
            ((n64 / g) as u128, (d64 / g) as u128)
        } else {
            let g = gcd_u128(num_mag, den);
            (num_mag / g, den / g)
        };
        if rd > u64::MAX as u128 {
            return None;
        }
        if !sign {
            if rn_mag <= i64::MAX as u128 {
                Some(Self::Small(rn_mag as i64, rd as u64))
            } else {
                None
            }
        } else if rn_mag <= (i64::MAX as u128) + 1 {
            let rn = if rn_mag == (i64::MAX as u128) + 1 {
                i64::MIN
            } else {
                -(rn_mag as i64)
            };
            Some(Self::Small(rn, rd as u64))
        } else {
            None
        }
    }

    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(0, _), _) => rhs.clone(),
            (_, Self::Small(0, _)) => self.clone(),
            (Self::Small(n1, d1), Self::Small(n2, d2)) => {
                if *d1 == *d2
                    && let Some(sum) = n1.checked_add(*n2)
                {
                    if sum == 0 {
                        return Self::zero();
                    }
                    let g = gcd_u64(sum.unsigned_abs(), *d1);
                    let q_mag = sum.unsigned_abs() / g;
                    let q = if sum < 0 {
                        if q_mag == (i64::MAX as u64) + 1 {
                            i64::MIN
                        } else {
                            -(q_mag as i64)
                        }
                    } else {
                        q_mag as i64
                    };
                    return Self::Small(q, *d1 / g);
                }
                let g = gcd_u64(*d1, *d2);
                let d1_g = (*d1 / g) as i128;
                let d2_g = (*d2 / g) as i128;
                if let (Some(t1), Some(t2), Some(den)) = (
                    (*n1 as i128).checked_mul(d2_g),
                    (*n2 as i128).checked_mul(d1_g),
                    ((*d1 / g) as u128).checked_mul(*d2 as u128),
                ) && let Some(num) = t1.checked_add(t2)
                    && let Some(res) = Self::from_i128_u128_unreduced(num, den)
                {
                    return res;
                }
                let sum = self.to_rational() + rhs.to_rational();
                if sum.is_zero() {
                    Self::zero()
                } else {
                    Self::Big(Box::new(sum))
                }
            }
            _ => {
                let sum = self.to_rational() + rhs.to_rational();
                if sum.is_zero() {
                    Self::zero()
                } else {
                    Self::Big(Box::new(sum))
                }
            }
        }
    }

    #[inline]
    fn mul_scaled(&self, rhs: &Self, scale: i64) -> Self {
        if scale == 0 {
            return Self::zero();
        }
        let prod = self.mul(rhs);
        match scale {
            1 => prod,
            -1 => prod.neg(),
            2 | -2 => match prod {
                Self::Small(0, _) => prod,
                Self::Small(n, d) => {
                    if d & 1 == 0 {
                        let d2 = d >> 1;
                        if scale < 0 {
                            if let Some(neg_n) = n.checked_neg() {
                                return Self::Small(neg_n, d2);
                            }
                        } else {
                            return Self::Small(n, d2);
                        }
                    } else if let Some(n2) = n.checked_mul(scale) {
                        return Self::Small(n2, d);
                    }
                    prod.mul_i64(scale)
                }
                Self::Big(_) => prod.mul_i64(scale),
            },
            _ => prod.mul_i64(scale),
        }
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(0, _), _) | (_, Self::Small(0, _)) => Self::zero(),
            (Self::Small(n1, d1), Self::Small(n2, d2)) => {
                let g1 = gcd_u64(n1.unsigned_abs(), *d2);
                let g2 = gcd_u64(n2.unsigned_abs(), *d1);
                let rn1 = (*n1 as i128) / (g1 as i128);
                let rn2 = (*n2 as i128) / (g2 as i128);
                let rd1 = (*d1 / g2) as u128;
                let rd2 = (*d2 / g1) as u128;
                if let (Some(num), Some(den)) = (rn1.checked_mul(rn2), rd1.checked_mul(rd2))
                    && num >= i64::MIN as i128
                    && num <= i64::MAX as i128
                    && den <= u64::MAX as u128
                {
                    return Self::Small(num as i64, den as u64);
                }
                Self::Big(Box::new(self.to_rational() * rhs.to_rational()))
            }
            _ => {
                let prod = self.to_rational() * rhs.to_rational();
                if prod.is_zero() {
                    Self::zero()
                } else {
                    Self::Big(Box::new(prod))
                }
            }
        }
    }

    #[inline]
    fn mul_i64(&self, k: i64) -> Self {
        if k == 0 {
            return Self::zero();
        }
        if k == 1 {
            return self.clone();
        }
        if k == -1 {
            return self.neg();
        }
        match self {
            Self::Small(0, _) => Self::zero(),
            Self::Small(n, d) => {
                let g = gcd_u64(k.unsigned_abs(), *d);
                let rk = (k as i128) / (g as i128);
                let rd = *d / g;
                if let Some(num) = (*n as i128).checked_mul(rk)
                    && num >= i64::MIN as i128
                    && num <= i64::MAX as i128
                {
                    return Self::Small(num as i64, rd);
                }
                Self::Big(Box::new(self.to_rational() * Rational::from_i64(k)))
            }
            Self::Big(r) => Self::Big(Box::new((**r).clone() * Rational::from_i64(k))),
        }
    }

    #[inline]
    fn div_i64(&self, k: i64) -> Self {
        debug_assert!(k != 0);
        if k == 1 {
            return self.clone();
        }
        if k == -1 {
            return self.neg();
        }
        match self {
            Self::Small(0, _) => Self::zero(),
            Self::Small(n, d) => {
                let k_abs = k.unsigned_abs();
                let g = gcd_u64(n.unsigned_abs(), k_abs);
                let mut rn = (*n as i128) / (g as i128);
                if k < 0 {
                    rn = -rn;
                }
                let rk = (k_abs / g) as u128;
                if let Some(rd) = (*d as u128).checked_mul(rk)
                    && rn >= i64::MIN as i128
                    && rn <= i64::MAX as i128
                    && rd <= u64::MAX as u128
                {
                    return Self::Small(rn as i64, rd as u64);
                }
                Self::Big(Box::new(self.to_rational() / Rational::from_i64(k)))
            }
            Self::Big(r) => Self::Big(Box::new((**r).clone() / Rational::from_i64(k))),
        }
    }

    fn to_rational(&self) -> Rational {
        match self {
            Self::Small(0, _) => Rational::zero(),
            Self::Small(n, d) => {
                if *d <= i64::MAX as u64 {
                    Rational::new_i64(*n, *d as i64).expect("FastRat denominator is nonzero")
                } else {
                    Rational::from_i64(*n) / u64_to_rational(*d)
                }
            }
            Self::Big(r) => (**r).clone(),
        }
    }
}

// =============================================================================
// FastFlow, SeqKey & FxHasher
// =============================================================================

#[derive(Clone, Debug)]
struct FastTerm {
    p: u32,
    q: u32,
    coeff: FastRat,
}

#[derive(Clone, Debug, Default)]
struct FastFlow {
    terms: Vec<FastTerm>,
}

impl FastFlow {
    #[inline]
    fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    #[inline]
    fn from_single(delta_q: i32) -> Self {
        Self {
            terms: vec![FastTerm {
                p: 0,
                q: delta_q.unsigned_abs(),
                coeff: FastRat::one(),
            }],
        }
    }

    #[inline]
    fn limit_l_inf_fast(&self) -> FastRat {
        for t in &self.terms {
            if t.q == 0 {
                if t.p > 0 {
                    panic!(
                        "pCUT flow diverged: secular term ({}) * l^{} with q = 0 (requires q == 0 => p == 0)",
                        t.coeff.to_rational(),
                        t.p
                    );
                }
                return t.coeff.clone();
            }
        }
        FastRat::zero()
    }
}

#[derive(Clone, PartialEq, Eq)]
enum SeqKey {
    Small { len: u8, buf: [i8; 15] },
    Heap(Vec<i32>),
}

impl SeqKey {
    #[inline]
    fn from_canon_iter(len: usize, mut get: impl FnMut(usize) -> i32) -> Self {
        if len <= 15 {
            let mut buf = [0i8; 15];
            let mut fits_i8 = true;
            for (i, slot) in buf[..len].iter_mut().enumerate() {
                let v = get(i);
                if let Ok(b) = i8::try_from(v) {
                    *slot = b;
                } else {
                    fits_i8 = false;
                    break;
                }
            }
            if fits_i8 {
                return Self::Small {
                    len: len as u8,
                    buf,
                };
            }
        }
        let mut v = Vec::with_capacity(len);
        for i in 0..len {
            v.push(get(i));
        }
        Self::Heap(v)
    }

    #[inline]
    fn write_to_i32<'a>(&'a self, scratch: &'a mut [i32; 16]) -> &'a [i32] {
        match self {
            Self::Small { len, buf } => {
                let n = *len as usize;
                for i in 0..n {
                    scratch[i] = i32::from(buf[i]);
                }
                &scratch[..n]
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl Hash for SeqKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Small { len, buf } => {
                let mut raw = [0u8; 16];
                raw[0] = *len;
                for i in 0..(*len as usize) {
                    raw[i + 1] = buf[i] as u8;
                }
                state.write(&raw);
            }
            Self::Heap(v) => {
                state.write_usize(v.len());
                for &x in v {
                    state.write_i32(x);
                }
            }
        }
    }
}

#[derive(Clone, Default)]
struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher { hash: 0 }
    }
}

struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.add_word(u64::from_le_bytes(*chunk));
        }
        for &b in remainder {
            self.add_word(b as u64);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add_word(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

#[inline]
fn cand_elem(seq: &[i32], idx: usize, kind: u8) -> i64 {
    let k = seq.len();
    match kind {
        0 => i64::from(seq[idx]),
        1 => -i64::from(seq[idx]),
        2 => i64::from(seq[k - 1 - idx]),
        3 => -i64::from(seq[k - 1 - idx]),
        _ => unreachable!(),
    }
}

#[inline]
fn compare_candidates(seq: &[i32], a_kind: u8, b_kind: u8) -> Ordering {
    for idx in 0..seq.len() {
        let va = cand_elem(seq, idx, a_kind);
        let vb = cand_elem(seq, idx, b_kind);
        match va.cmp(&vb) {
            Ordering::Equal => continue,
            ord => return ord,
        }
    }
    Ordering::Equal
}

/// Canonicalize `seq` under the 4-way Knetter–Uhrig symmetry $\{m, -m, m^{\mathrm{rev}}, -m^{\mathrm{rev}}\}$.
///
/// Returns `(canon_key, sign)` where `sign` is `+1`, `-1`, or `0` (meaning $F(l; m) \equiv 0$ by
/// antisymmetry with its own image).
fn canonicalize_seq(seq: &[i32]) -> (SeqKey, i8) {
    let flip_sign: i8 = if (seq.len() & 1) == 1 { 1 } else { -1 };
    let sign_of = [1_i8, flip_sign, flip_sign, 1_i8];
    let mut best_kind = 0_u8;
    let mut best_sign = 1_i8;
    let mut identical_zero = false;

    let has_i32_min = seq.contains(&i32::MIN);
    for kind in 1_u8..4 {
        let ord = compare_candidates(seq, kind, best_kind);
        match ord {
            Ordering::Less => {
                if !has_i32_min || (kind != 1 && kind != 3) {
                    best_kind = kind;
                    best_sign = sign_of[kind as usize];
                    identical_zero = false;
                }
            }
            Ordering::Equal => {
                if sign_of[kind as usize] != best_sign {
                    identical_zero = true;
                }
            }
            Ordering::Greater => {}
        }
    }

    if identical_zero {
        return (
            SeqKey::Small {
                len: 0,
                buf: [0; 15],
            },
            0,
        );
    }

    let len = seq.len();
    let key = SeqKey::from_canon_iter(len, |i| {
        i32::try_from(cand_elem(seq, i, best_kind)).expect("canonicalized delta_q fits i32")
    });
    (key, best_sign)
}

#[inline]
fn all_same_sgn(seq: &[i32]) -> bool {
    let first_sgn = seq[0].signum();
    seq[1..].iter().all(|&x| x.signum() == first_sgn)
}

fn coalesce_rhs_in_place(rhs_raw: &mut Vec<FastTerm>) {
    if rhs_raw.is_empty() {
        return;
    }
    rhs_raw.sort_unstable_by_key(|a| (a.q, a.p));
    let mut write = 0;
    for read in 0..rhs_raw.len() {
        if rhs_raw[read].coeff.is_zero() {
            continue;
        }
        if write > 0
            && rhs_raw[write - 1].q == rhs_raw[read].q
            && rhs_raw[write - 1].p == rhs_raw[read].p
        {
            let sum = rhs_raw[write - 1].coeff.add(&rhs_raw[read].coeff);
            if sum.is_zero() {
                write -= 1;
            } else {
                rhs_raw[write - 1].coeff = sum;
            }
        } else {
            if write != read {
                rhs_raw.swap(write, read);
            }
            write += 1;
        }
    }
    rhs_raw.truncate(write);
}

fn accumulate_splits_rhs(
    seq: &[i32],
    memo: &[FxHashMap<SeqKey, FastFlow>],
    rhs_raw: &mut Vec<FastTerm>,
) {
    rhs_raw.clear();
    let n = seq.len();
    let total_sum: i64 = seq.iter().map(|&x| x as i64).sum();
    let mut left_sum: i64 = 0;

    for split in 1..n {
        left_sum += seq[split - 1] as i64;
        let right_sum = total_sum - left_sum;
        let sgn_diff = sgn_i64(left_sum) - sgn_i64(right_sum);
        if sgn_diff == 0 {
            continue;
        }
        let (left_key, left_sym) = canonicalize_seq(&seq[..split]);
        if left_sym == 0 {
            continue;
        }
        let f_left = memo[split]
            .get(&left_key)
            .expect("left sub-sequence must be present in layered memo");
        if f_left.is_zero() {
            continue;
        }
        let (right_key, right_sym) = canonicalize_seq(&seq[split..]);
        if right_sym == 0 {
            continue;
        }
        let f_right = memo[n - split]
            .get(&right_key)
            .expect("right sub-sequence must be present in layered memo");
        if f_right.is_zero() {
            continue;
        }

        let scale = sgn_diff * (left_sym as i64) * (right_sym as i64);
        for ta in &f_left.terms {
            for tb in &f_right.terms {
                let coeff = ta.coeff.mul_scaled(&tb.coeff, scale);
                if !coeff.is_zero() {
                    rhs_raw.push(FastTerm {
                        p: ta
                            .p
                            .checked_add(tb.p)
                            .expect("fast flow polynomial degree overflow"),
                        q: ta
                            .q
                            .checked_add(tb.q)
                            .expect("fast flow decay rate overflow"),
                        coeff,
                    });
                }
            }
        }
    }
    coalesce_rhs_in_place(rhs_raw);
}

fn integrate_fast_flow(mu: u32, rhs: &[FastTerm], out_raw: &mut Vec<FastTerm>) -> FastFlow {
    if rhs.is_empty() {
        return FastFlow::zero();
    }
    out_raw.clear();
    let mut mu_const = FastRat::zero();
    let mut mu_insert_pos: Option<usize> = None;
    let mut i = 0;
    while i < rhs.len() {
        let q = rhs[i].q;
        let start = i;
        while i < rhs.len() && rhs[i].q == q {
            i += 1;
        }
        if mu_insert_pos.is_none() && q >= mu {
            mu_insert_pos = Some(out_raw.len());
        }
        let group = &rhs[start..i];
        if q == mu {
            for t in group {
                let p_next = t.p + 1;
                let coeff = t.coeff.div_i64(p_next as i64);
                if !coeff.is_zero() {
                    out_raw.push(FastTerm {
                        p: p_next,
                        q: mu,
                        coeff,
                    });
                }
            }
        } else {
            let alpha = (q as i64) - (mu as i64);
            let mut idx = group.len();
            let p_max = group[idx - 1].p;
            let mut c = FastRat::zero();
            let group_out_start = out_raw.len();
            for r in (0..=p_max).rev() {
                let mut b = FastRat::zero();
                if idx > 0 && group[idx - 1].p == r {
                    idx -= 1;
                    b = group[idx].coeff.clone();
                }
                let numer = if c.is_zero() {
                    b
                } else {
                    b.add(&c.mul_i64((r + 1) as i64))
                };
                c = numer.div_i64(alpha);
                if !c.is_zero() {
                    out_raw.push(FastTerm {
                        p: r,
                        q,
                        coeff: c.neg(),
                    });
                }
            }
            out_raw[group_out_start..].reverse();
            if !c.is_zero() {
                mu_const = mu_const.add(&c);
            }
        }
    }
    if !mu_const.is_zero() {
        let pos = mu_insert_pos.unwrap_or(out_raw.len());
        out_raw.insert(
            pos,
            FastTerm {
                p: 0,
                q: mu,
                coeff: mu_const,
            },
        );
    }
    FastFlow {
        terms: out_raw.clone(),
    }
}

fn integrate_zero_mode_fast(rhs: &[FastTerm]) -> Option<FastRat> {
    if rhs.is_empty() {
        return None;
    }
    let mut total = FastRat::zero();
    let mut i = 0;
    while i < rhs.len() {
        let q = rhs[i].q;
        let start = i;
        while i < rhs.len() && rhs[i].q == q {
            i += 1;
        }
        let group = &rhs[start..i];
        if q == 0 {
            if let Some(bad) = group.iter().find(|t| !t.coeff.is_zero()) {
                let p_next = bad.p + 1;
                panic!(
                    "pCUT flow diverged: secular term ({}) * l^{p_next} with q = 0 (requires q == 0 => p == 0)",
                    bad.coeff.div_i64(p_next as i64).to_rational()
                );
            }
            continue;
        }
        let q_i64 = q as i64;
        let mut idx = group.len();
        let p_max = group[idx - 1].p;
        let mut c = FastRat::zero();
        for r in (0..=p_max).rev() {
            let mut b = FastRat::zero();
            if idx > 0 && group[idx - 1].p == r {
                idx -= 1;
                b = group[idx].coeff.clone();
            }
            let numer = if c.is_zero() {
                b
            } else {
                b.add(&c.mul_i64((r + 1) as i64))
            };
            c = numer.div_i64(q_i64);
        }
        total = total.add(&c);
    }
    if total.is_zero() { None } else { Some(total) }
}

struct SolverScratch {
    rhs_raw: Vec<FastTerm>,
    out_raw: Vec<FastTerm>,
}

impl SolverScratch {
    fn new() -> Self {
        Self {
            rhs_raw: Vec::with_capacity(256),
            out_raw: Vec::with_capacity(256),
        }
    }
}

struct LayerDfsContext<'a> {
    dq: &'a [i32],
    min_n: i64,
    max_n: i64,
    max_order: usize,
    first_table: usize,
}

struct LayerDfsState<'a> {
    cur_seq: &'a mut [i32],
    entries: &'a mut Vec<(Vec<i32>, Rational)>,
    scratch: &'a mut SolverScratch,
}

fn dfs_intermediate_layer(
    context: &LayerDfsContext<'_>,
    target_len: usize,
    depth: usize,
    cur_sum: i64,
    memo: &mut [FxHashMap<SeqKey, FastFlow>],
    limit_cache: &mut FxHashMap<SeqKey, Option<FastRat>>,
    state: &mut LayerDfsState<'_>,
) {
    let LayerDfsContext {
        dq,
        min_n,
        max_n,
        max_order,
        first_table,
    } = *context;
    let rem = (max_order - depth) as i64;
    if cur_sum + rem * min_n > 0 || cur_sum + rem * max_n < 0 {
        return;
    }

    if depth == target_len {
        let seq = &state.cur_seq[..target_len];
        let (canon_key, sym_sign) = canonicalize_seq(seq);
        if sym_sign == 0 {
            return;
        }
        let mut newly_computed_limit: Option<Option<FastRat>> = None;
        if !memo[target_len].contains_key(&canon_key) {
            let mut canon_buf = [0i32; 16];
            let canon_slice = canon_key.write_to_i32(&mut canon_buf);
            let flow = if target_len == 1 {
                FastFlow::from_single(canon_slice[0])
            } else if all_same_sgn(canon_slice) {
                FastFlow::zero()
            } else {
                let mu = u32::try_from(
                    canon_slice
                        .iter()
                        .map(|&x| x as i64)
                        .sum::<i64>()
                        .unsigned_abs(),
                )
                .expect("fast flow decay rate overflow");
                accumulate_splits_rhs(canon_slice, memo, &mut state.scratch.rhs_raw);
                integrate_fast_flow(mu, &state.scratch.rhs_raw, &mut state.scratch.out_raw)
            };
            if cur_sum == 0 && target_len >= first_table {
                let val = if flow.is_zero() {
                    None
                } else {
                    let v = flow.limit_l_inf_fast();
                    if v.is_zero() { None } else { Some(v) }
                };
                newly_computed_limit = Some(val);
            }
            memo[target_len].insert(canon_key.clone(), flow);
        }

        if cur_sum == 0 && target_len >= first_table {
            let c_opt = if let Some(val) = newly_computed_limit {
                limit_cache.insert(canon_key, val.clone());
                val
            } else if let Some(cached) = limit_cache.get(&canon_key) {
                cached.clone()
            } else {
                let flow = &memo[target_len][&canon_key];
                let computed = if flow.is_zero() {
                    None
                } else {
                    let val = flow.limit_l_inf_fast();
                    if val.is_zero() { None } else { Some(val) }
                };
                limit_cache.insert(canon_key, computed.clone());
                computed
            };

            if let Some(c_canon) = c_opt {
                let c = if sym_sign < 0 {
                    c_canon.neg().to_rational()
                } else {
                    c_canon.to_rational()
                };
                state.entries.push((seq.to_vec(), c));
            }
        }
        return;
    }

    for &n in dq {
        state.cur_seq[depth] = n;
        dfs_intermediate_layer(
            context,
            target_len,
            depth + 1,
            cur_sum + (n as i64),
            memo,
            limit_cache,
            state,
        );
    }
}

fn dfs_top_layer(
    context: &LayerDfsContext<'_>,
    depth: usize,
    cur_sum: i64,
    memo: &[FxHashMap<SeqKey, FastFlow>],
    top_cache: &mut FxHashMap<SeqKey, Option<FastRat>>,
    state: &mut LayerDfsState<'_>,
) {
    let LayerDfsContext {
        dq,
        min_n,
        max_n,
        max_order,
        ..
    } = *context;
    let rem = (max_order - depth) as i64;
    if cur_sum + rem * min_n > 0 || cur_sum + rem * max_n < 0 {
        return;
    }

    if depth + 1 == max_order {
        let needed = -cur_sum;
        if let Ok(needed_i32) = i32::try_from(needed)
            && dq.binary_search(&needed_i32).is_ok()
        {
            state.cur_seq[depth] = needed_i32;
            let seq = &state.cur_seq[..max_order];
            let (canon_key, sym_sign) = canonicalize_seq(seq);
            if sym_sign == 0 {
                return;
            }
            let c_opt = if let Some(cached) = top_cache.get(&canon_key) {
                cached.clone()
            } else {
                let mut canon_buf = [0i32; 16];
                let canon_slice = canon_key.write_to_i32(&mut canon_buf);
                let computed = if max_order == 1 {
                    Some(FastRat::one())
                } else if all_same_sgn(canon_slice) {
                    None
                } else {
                    accumulate_splits_rhs(canon_slice, memo, &mut state.scratch.rhs_raw);
                    integrate_zero_mode_fast(&state.scratch.rhs_raw)
                };
                top_cache.insert(canon_key, computed.clone());
                computed
            };

            if let Some(c_canon) = c_opt {
                let c = if sym_sign < 0 {
                    c_canon.neg().to_rational()
                } else {
                    c_canon.to_rational()
                };
                state.entries.push((seq.to_vec(), c));
            }
        }
        return;
    }

    for &n in dq {
        state.cur_seq[depth] = n;
        dfs_top_layer(
            context,
            depth + 1,
            cur_sum + (n as i64),
            memo,
            top_cache,
            state,
        );
    }
}

mod mod_pcut {
    use std::cmp::Ordering;

    use weyl_num::{PRIMES_63, Rational, mod_inv_u64};

    use super::{CoeffTable, FxBuildHasher, FxHashMap, gcd_u64, sgn_i64};

    const P0: u64 = PRIMES_63[0]; // 2^63 - 25
    const C0: u64 = 25;
    const P1: u64 = PRIMES_63[1]; // 2^63 - 165
    const C1: u64 = 165;
    const MASK63: u128 = (1u128 << 63) - 1;
    // floor(sqrt((P0 - 1) / 2)) = 2_147_483_647
    const WANG_BOUND: u64 = 2_147_483_647;

    #[inline(always)]
    fn reduce_pm(x: u128, p: u64, c: u64) -> u64 {
        let y = (x >> 63) * (c as u128) + (x & MASK63);
        let z = ((y >> 63) as u64) * c + ((y & MASK63) as u64);
        if z >= p { z - p } else { z }
    }

    #[inline(always)]
    fn add_m(a: u64, b: u64, p: u64) -> u64 {
        let s = a + b;
        if s >= p { s - p } else { s }
    }

    #[inline(always)]
    fn neg_m(a: u64, p: u64) -> u64 {
        if a == 0 { 0 } else { p - a }
    }

    trait ModScalar: Copy + Default {
        const ZERO: Self;
        const ONE: Self;
        fn is_zero(self) -> bool;
        fn neg(self) -> Self;
        fn add(self, rhs: Self) -> Self;
        fn mul(self, rhs: Self) -> Self;
        fn mul_u64(self, k: u64) -> Self;
        fn mul_scaled(self, rhs: Self, scale: i64) -> Self;
        fn div_small(self, inv: &InvLut, d: i64) -> Self;
        fn to_verified_rational(self) -> Option<Rational>;
    }

    /// Single 63-bit prime `P0 = 2^63 - 25` (`WANG_BOUND = 2^31 - 1`, `2 * WANG_BOUND^2 < P0`).
    ///
    /// Soundness requires only a bound on the final reconstructed coefficients `C(m) = n / d`,
    /// not on intermediate flow terms:
    /// 1. Every divisor in `div_small` satisfies `1 <= |d| <= max_abs * max_ord <= 250 << P0`,
    ///    so reduction modulo `P0` is an exact ring homomorphism `Z_(P0) -> F_{P0}`.
    /// 2. Each `C(m)` depends solely on the sequence `m` and not on unused elements of `dq`, so
    ///    certifying the maximal alphabet `U` covers every subset `dq ⊆ U`.
    /// 3. If every exact `C(m) = n / d` in the guarded finite domain satisfies `|n|, d <= B`
    ///    where `B = WANG_BOUND`, then `C(m) == 0 <=> residue == 0 (mod P0)` (since `|n| < P0`)
    ///    and Wang's uniqueness theorem (`2 B^2 < P0`) guarantees `reconstruct_i64_u64` recovers
    ///    the unique exact reduced fraction `(n, d)`.
    ///
    /// Exhaustively certified by unit tests against the exact solver on the maximal domain.
    #[derive(Copy, Clone, Default)]
    struct SingleMod(u64);

    impl ModScalar for SingleMod {
        const ZERO: Self = Self(0);
        const ONE: Self = Self(1);

        #[inline(always)]
        fn is_zero(self) -> bool {
            self.0 == 0
        }

        #[inline(always)]
        fn neg(self) -> Self {
            Self(neg_m(self.0, P0))
        }

        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self(add_m(self.0, rhs.0, P0))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(reduce_pm(self.0 as u128 * rhs.0 as u128, P0, C0))
        }

        #[inline(always)]
        fn mul_u64(self, k: u64) -> Self {
            Self(reduce_pm(self.0 as u128 * k as u128, P0, C0))
        }

        #[inline(always)]
        fn mul_scaled(self, rhs: Self, scale: i64) -> Self {
            let prod = self.mul(rhs);
            match scale {
                1 => prod,
                -1 => prod.neg(),
                2 => prod.add(prod),
                -2 => prod.add(prod).neg(),
                _ => {
                    let m = prod.mul_u64(scale.unsigned_abs());
                    if scale < 0 { m.neg() } else { m }
                }
            }
        }

        #[inline(always)]
        fn div_small(self, inv: &InvLut, d: i64) -> Self {
            let m = Self(reduce_pm(
                self.0 as u128 * inv.inv[d.unsigned_abs() as usize].a as u128,
                P0,
                C0,
            ));
            if d < 0 { m.neg() } else { m }
        }

        fn to_verified_rational(self) -> Option<Rational> {
            if self.0 == 0 {
                return Some(Rational::zero());
            }
            let (n, d) = reconstruct_i64_u64(self.0, P0)?;
            Some(Rational::from_reduced_i64_u64(n, d))
        }
    }

    /// Residues modulo `P0` and `P1`: every coefficient is reconstructed from `P0` by Wang's
    /// algorithm and then certified against `P1`, so an out-of-bound value is rejected (and the
    /// caller falls back to exact arithmetic) instead of silently mis-reconstructed.
    #[derive(Copy, Clone, Default)]
    struct ModRat {
        a: u64,
        b: u64,
    }

    impl ModScalar for ModRat {
        const ZERO: Self = Self { a: 0, b: 0 };
        const ONE: Self = Self { a: 1, b: 1 };

        #[inline(always)]
        fn is_zero(self) -> bool {
            self.a == 0 && self.b == 0
        }

        #[inline(always)]
        fn neg(self) -> Self {
            Self {
                a: neg_m(self.a, P0),
                b: neg_m(self.b, P1),
            }
        }

        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self {
                a: add_m(self.a, rhs.a, P0),
                b: add_m(self.b, rhs.b, P1),
            }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self {
                a: reduce_pm(self.a as u128 * rhs.a as u128, P0, C0),
                b: reduce_pm(self.b as u128 * rhs.b as u128, P1, C1),
            }
        }

        #[inline(always)]
        fn mul_u64(self, k: u64) -> Self {
            Self {
                a: reduce_pm(self.a as u128 * k as u128, P0, C0),
                b: reduce_pm(self.b as u128 * k as u128, P1, C1),
            }
        }

        #[inline(always)]
        fn mul_scaled(self, rhs: Self, scale: i64) -> Self {
            let prod = self.mul(rhs);
            match scale {
                1 => prod,
                -1 => prod.neg(),
                2 => prod.add(prod),
                -2 => prod.add(prod).neg(),
                _ => {
                    let m = prod.mul_u64(scale.unsigned_abs());
                    if scale < 0 { m.neg() } else { m }
                }
            }
        }

        #[inline(always)]
        fn div_small(self, inv: &InvLut, d: i64) -> Self {
            inv.div_i64(self, d)
        }

        fn to_verified_rational(self) -> Option<Rational> {
            if self.a == 0 && self.b == 0 {
                return Some(Rational::zero());
            }
            if self.a == 0 || self.b == 0 {
                return None;
            }
            let (n, d) = reconstruct_i64_u64(self.a, P0)?;
            // Certify against second 63-bit prime P1.
            let lhs = if n >= 0 {
                n as u64
            } else {
                P1 - n.unsigned_abs()
            };
            let rhs = reduce_pm(self.b as u128 * d as u128, P1, C1);
            if lhs != rhs {
                return None;
            }
            Some(Rational::from_reduced_i64_u64(n, d))
        }
    }

    #[inline]
    fn reconstruct_i64_u64(a: u64, p: u64) -> Option<(i64, u64)> {
        let mut r0 = p;
        let mut r1 = a;
        let mut t0 = 0u64;
        let mut t1 = 1u64;
        let mut r1_neg = false;
        while r1 > WANG_BOUND {
            let q = r0 / r1;
            let r2 = r0 - q * r1;
            let t2 = t0 + q * t1;
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
            r1_neg = !r1_neg;
        }
        if t1 == 0 || t1 > WANG_BOUND || gcd_u64(r1, t1) != 1 {
            return None;
        }
        let n = if r1_neg { -(r1 as i64) } else { r1 as i64 };
        Some((n, t1))
    }

    #[derive(Copy, Clone)]
    struct ModTerm<S: ModScalar> {
        p: u16,
        q: u16,
        c: S,
    }

    #[derive(Copy, Clone)]
    struct FlowSpan {
        start: u32,
        len: u32,
    }

    impl FlowSpan {
        const UNCOMPUTED: Self = Self {
            start: u32::MAX,
            len: 0,
        };
        const ZERO: Self = Self { start: 0, len: 0 };

        #[inline(always)]
        fn is_computed(self) -> bool {
            self.start != u32::MAX
        }
    }

    struct InvLut {
        inv: [ModRat; 256],
    }

    impl InvLut {
        fn global() -> &'static Self {
            static LUT: std::sync::OnceLock<InvLut> = std::sync::OnceLock::new();
            LUT.get_or_init(|| {
                let mut inv = [ModRat::ZERO; 256];
                for k in 1..256u64 {
                    inv[k as usize] = ModRat {
                        a: mod_inv_u64(k, P0).unwrap(),
                        b: mod_inv_u64(k, P1).unwrap(),
                    };
                }
                Self { inv }
            })
        }

        #[inline(always)]
        fn div_i64(&self, x: ModRat, d: i64) -> ModRat {
            let m = x.mul(self.inv[d.unsigned_abs() as usize]);
            if d < 0 { m.neg() } else { m }
        }
    }

    #[inline(always)]
    fn cand_digit(digits: &[u8], idx: usize, kind: u8, max_d: u8) -> u8 {
        let k = digits.len();
        match kind {
            0 => digits[idx],
            1 => max_d - digits[idx],
            2 => digits[k - 1 - idx],
            _ => max_d - digits[k - 1 - idx],
        }
    }

    /// Canonicalize symmetric digit sequence under 4-way Knetter–Uhrig symmetry.
    /// Returns `(code, best_kind, sym_sign)` where `sym_sign == 0` means identically zero.
    #[inline]
    fn canonicalize_digits(digits: &[u8], base: u32) -> (u32, u8, i8) {
        let len = digits.len();
        let max_d = (base - 1) as u8;
        let flip_sign: i8 = if (len & 1) == 1 { 1 } else { -1 };
        let sign_of = [1i8, flip_sign, flip_sign, 1i8];
        let mut best_kind = 0u8;
        let mut best_sign = 1i8;
        let mut identical_zero = false;

        for kind in 1u8..4 {
            let mut ord = Ordering::Equal;
            for i in 0..len {
                let va = cand_digit(digits, i, kind, max_d);
                let vb = cand_digit(digits, i, best_kind, max_d);
                if va != vb {
                    ord = va.cmp(&vb);
                    break;
                }
            }
            match ord {
                Ordering::Less => {
                    best_kind = kind;
                    best_sign = sign_of[kind as usize];
                    identical_zero = false;
                }
                Ordering::Equal => {
                    if sign_of[kind as usize] != best_sign {
                        identical_zero = true;
                    }
                }
                Ordering::Greater => {}
            }
        }
        if identical_zero {
            return (0, 0, 0);
        }
        let mut code = 0u32;
        for i in 0..len {
            code = code * base + u32::from(cand_digit(digits, i, best_kind, max_d));
        }
        (code, best_kind, best_sign)
    }

    #[inline]
    fn write_canon_digits(digits: &[u8], kind: u8, max_d: u8, out: &mut [u8; 16]) {
        for (i, slot) in out[..digits.len()].iter_mut().enumerate() {
            *slot = cand_digit(digits, i, kind, max_d);
        }
    }

    fn coalesce_rhs_in_place<S: ModScalar>(rhs_raw: &mut Vec<ModTerm<S>>) {
        if rhs_raw.is_empty() {
            return;
        }
        rhs_raw.sort_unstable_by_key(|a| (a.q, a.p));
        let mut write = 0usize;
        let mut i = 0usize;
        while i < rhs_raw.len() {
            let p = rhs_raw[i].p;
            let q = rhs_raw[i].q;
            let mut acc = rhs_raw[i].c;
            i += 1;
            while i < rhs_raw.len() && rhs_raw[i].q == q && rhs_raw[i].p == p {
                acc = acc.add(rhs_raw[i].c);
                i += 1;
            }
            if !acc.is_zero() {
                rhs_raw[write] = ModTerm { p, q, c: acc };
                write += 1;
            }
        }
        rhs_raw.truncate(write);
    }

    struct RhsAccum<S: ModScalar> {
        // Fast zero-sort 2D accumulator for q < 32 and p < 16.
        grid: [S; 32 * 16],
        used_p: [u16; 32],
        used_q: u32,
        rhs_raw: Vec<ModTerm<S>>,
    }

    impl<S: ModScalar> RhsAccum<S> {
        fn new() -> Self {
            Self {
                grid: [S::ZERO; 32 * 16],
                used_p: [0; 32],
                used_q: 0,
                rhs_raw: Vec::with_capacity(256),
            }
        }
    }

    #[derive(Copy, Clone)]
    struct CanonEntry {
        code: u32,
        kind: u8,
        sign: i8,
    }

    /// Precomputed 4-way canonicalization table for all lengths `1..max_ord` when `base == 3`
    /// (or built on the fly for other bases). Eliminates `canonicalize_digits` in the inner loop.
    fn build_canon_lut(base: u32, max_ord: usize) -> Vec<Vec<CanonEntry>> {
        let mut lut = Vec::with_capacity(max_ord);
        lut.push(Vec::new());
        let mut digits = [0u8; 16];
        let mut sz = 1usize;
        for len in 1..max_ord {
            sz *= base as usize;
            let mut layer = vec![
                CanonEntry {
                    code: 0,
                    kind: 0,
                    sign: 0,
                };
                sz
            ];
            for (code, entry) in layer.iter_mut().enumerate() {
                let mut x = code as u32;
                for i in (0..len).rev() {
                    digits[i] = (x % base) as u8;
                    x /= base;
                }
                let (c_code, kind, sign) = canonicalize_digits(&digits[..len], base);
                *entry = CanonEntry {
                    code: c_code,
                    kind,
                    sign,
                };
            }
            lut.push(layer);
        }
        lut
    }

    fn canon_lut_base3_ord8() -> &'static [Vec<CanonEntry>] {
        static LUT: std::sync::OnceLock<Vec<Vec<CanonEntry>>> = std::sync::OnceLock::new();
        LUT.get_or_init(|| build_canon_lut(3, 8)).as_slice()
    }

    struct SplitContext<'a, S: ModScalar> {
        dq: &'a [i32],
        base: u32,
        pows: &'a [u32; 16],
        canon_lut: &'a [Vec<CanonEntry>],
        memo: &'a [Vec<FlowSpan>],
        arena: &'a [ModTerm<S>],
    }

    fn accumulate_splits_rhs<S: ModScalar>(
        canon: &[u8],
        context: SplitContext<'_, S>,
        acc: &mut RhsAccum<S>,
        use_grid: bool,
    ) {
        let SplitContext {
            dq,
            base,
            pows,
            canon_lut,
            memo,
            arena,
        } = context;
        if !use_grid {
            acc.rhs_raw.clear();
        }
        let n = canon.len();
        let mut total_sum = 0i64;
        let mut right_code = 0u32;
        for &d in canon {
            total_sum += i64::from(dq[d as usize]);
            right_code = right_code * base + u32::from(d);
        }
        let mut left_sum = 0i64;
        let mut left_code = 0u32;
        for split in 1..n {
            let d = canon[split - 1];
            left_sum += i64::from(dq[d as usize]);
            left_code = left_code * base + u32::from(d);
            right_code -= u32::from(d) * pows[n - split];
            let right_sum = total_sum - left_sum;
            let sgn_diff = sgn_i64(left_sum) - sgn_i64(right_sum);
            if sgn_diff == 0 {
                continue;
            }
            let lc = canon_lut[split][left_code as usize];
            if lc.sign == 0 {
                continue;
            }
            let left_span = memo[split][lc.code as usize];
            if left_span.len == 0 {
                continue;
            }
            let rc = canon_lut[n - split][right_code as usize];
            if rc.sign == 0 {
                continue;
            }
            let right_span = memo[n - split][rc.code as usize];
            if right_span.len == 0 {
                continue;
            }
            let f_left =
                &arena[left_span.start as usize..(left_span.start + left_span.len) as usize];
            let f_right =
                &arena[right_span.start as usize..(right_span.start + right_span.len) as usize];
            let scale = sgn_diff * i64::from(lc.sign) * i64::from(rc.sign);
            if use_grid {
                for ta in f_left {
                    for tb in f_right {
                        let c = ta.c.mul_scaled(tb.c, scale);
                        if !c.is_zero() {
                            let q = (ta.q + tb.q) as usize;
                            let p = (ta.p + tb.p) as usize;
                            let slot = (q << 4) | p;
                            let bit = 1u16 << p;
                            if (acc.used_p[q] & bit) == 0 {
                                acc.used_p[q] |= bit;
                                acc.used_q |= 1u32 << q;
                                acc.grid[slot] = c;
                            } else {
                                acc.grid[slot] = acc.grid[slot].add(c);
                            }
                        }
                    }
                }
            } else {
                for ta in f_left {
                    for tb in f_right {
                        let c = ta.c.mul_scaled(tb.c, scale);
                        if !c.is_zero() {
                            acc.rhs_raw.push(ModTerm {
                                p: ta.p + tb.p,
                                q: ta.q + tb.q,
                                c,
                            });
                        }
                    }
                }
            }
        }
        if !use_grid {
            coalesce_rhs_in_place(&mut acc.rhs_raw);
        }
    }

    fn integrate_mod_flow_grid<S: ModScalar>(
        mu: u16,
        acc: &mut RhsAccum<S>,
        inv: &InvLut,
        arena: &mut Vec<ModTerm<S>>,
    ) -> FlowSpan {
        let mut uq = acc.used_q;
        if uq == 0 {
            return FlowSpan::ZERO;
        }
        acc.used_q = 0;
        let start_all = arena.len();
        let mut mu_const = S::ZERO;
        let mut mu_insert_pos: Option<usize> = None;
        while uq != 0 {
            let q = uq.trailing_zeros() as usize;
            uq &= uq - 1;
            let mut up = acc.used_p[q];
            acc.used_p[q] = 0;
            let row_base = q << 4;
            if mu_insert_pos.is_none() && (q as u16) >= mu {
                mu_insert_pos = Some(arena.len());
            }
            if q as u16 == mu {
                while up != 0 {
                    let p = up.trailing_zeros() as usize;
                    up &= up - 1;
                    let val = acc.grid[row_base | p];
                    if !val.is_zero() {
                        let p_next = (p + 1) as u16;
                        let c = val.div_small(inv, i64::from(p_next));
                        if !c.is_zero() {
                            arena.push(ModTerm {
                                p: p_next,
                                q: mu,
                                c,
                            });
                        }
                    }
                }
            } else {
                let p_max = 15 - up.leading_zeros() as usize;
                let alpha = (q as i64) - i64::from(mu);
                let mut c = S::ZERO;
                let group_out_start = arena.len();
                for r in (0..=p_max).rev() {
                    let b = if (up & (1u16 << r)) != 0 {
                        acc.grid[row_base | r]
                    } else {
                        S::ZERO
                    };
                    let numer = if c.is_zero() {
                        b
                    } else {
                        b.add(c.mul_u64((r + 1) as u64))
                    };
                    c = numer.div_small(inv, alpha);
                    if !c.is_zero() {
                        arena.push(ModTerm {
                            p: r as u16,
                            q: q as u16,
                            c: c.neg(),
                        });
                    }
                }
                arena[group_out_start..].reverse();
                if !c.is_zero() {
                    mu_const = mu_const.add(c);
                }
            }
        }
        if !mu_const.is_zero() {
            let pos = mu_insert_pos.unwrap_or(arena.len());
            arena.insert(
                pos,
                ModTerm {
                    p: 0,
                    q: mu,
                    c: mu_const,
                },
            );
        }
        FlowSpan {
            start: start_all as u32,
            len: (arena.len() - start_all) as u32,
        }
    }

    fn integrate_zero_mode_grid<S: ModScalar>(acc: &mut RhsAccum<S>, inv: &InvLut) -> Option<S> {
        let mut uq = acc.used_q;
        if uq == 0 {
            return Some(S::ZERO);
        }
        acc.used_q = 0;
        let mut total = S::ZERO;
        while uq != 0 {
            let q = uq.trailing_zeros() as usize;
            uq &= uq - 1;
            let up = acc.used_p[q];
            acc.used_p[q] = 0;
            let row_base = q << 4;
            if q == 0 {
                let mut tmp = up;
                while tmp != 0 {
                    let p = tmp.trailing_zeros() as usize;
                    tmp &= tmp - 1;
                    if !acc.grid[row_base | p].is_zero() {
                        while uq != 0 {
                            let rq = uq.trailing_zeros() as usize;
                            uq &= uq - 1;
                            acc.used_p[rq] = 0;
                        }
                        return None;
                    }
                }
                continue;
            }
            let p_max = 15 - up.leading_zeros() as usize;
            let q_i64 = q as i64;
            let mut c = S::ZERO;
            for r in (0..=p_max).rev() {
                let b = if (up & (1u16 << r)) != 0 {
                    acc.grid[row_base | r]
                } else {
                    S::ZERO
                };
                let numer = if c.is_zero() {
                    b
                } else {
                    b.add(c.mul_u64((r + 1) as u64))
                };
                c = numer.div_small(inv, q_i64);
            }
            total = total.add(c);
        }
        Some(total)
    }

    fn integrate_mod_flow<S: ModScalar>(
        mu: u16,
        rhs: &[ModTerm<S>],
        inv: &InvLut,
        arena: &mut Vec<ModTerm<S>>,
    ) -> FlowSpan {
        if rhs.is_empty() {
            return FlowSpan::ZERO;
        }
        let start_all = arena.len();
        let mut mu_const = S::ZERO;
        let mut mu_insert_pos: Option<usize> = None;
        let mut i = 0usize;
        while i < rhs.len() {
            let q = rhs[i].q;
            let start = i;
            while i < rhs.len() && rhs[i].q == q {
                i += 1;
            }
            if mu_insert_pos.is_none() && q >= mu {
                mu_insert_pos = Some(arena.len());
            }
            let group = &rhs[start..i];
            if q == mu {
                for t in group {
                    let p_next = t.p + 1;
                    let c = t.c.div_small(inv, i64::from(p_next));
                    if !c.is_zero() {
                        arena.push(ModTerm {
                            p: p_next,
                            q: mu,
                            c,
                        });
                    }
                }
            } else {
                let alpha = i64::from(q) - i64::from(mu);
                let mut idx = group.len();
                let p_max = group[idx - 1].p;
                let mut c = S::ZERO;
                let group_out_start = arena.len();
                for r in (0..=p_max).rev() {
                    let mut b = S::ZERO;
                    if idx > 0 && group[idx - 1].p == r {
                        idx -= 1;
                        b = group[idx].c;
                    }
                    let numer = if c.is_zero() {
                        b
                    } else {
                        b.add(c.mul_u64(u64::from(r) + 1))
                    };
                    c = numer.div_small(inv, alpha);
                    if !c.is_zero() {
                        arena.push(ModTerm {
                            p: r,
                            q,
                            c: c.neg(),
                        });
                    }
                }
                arena[group_out_start..].reverse();
                if !c.is_zero() {
                    mu_const = mu_const.add(c);
                }
            }
        }
        if !mu_const.is_zero() {
            let pos = mu_insert_pos.unwrap_or(arena.len());
            arena.insert(
                pos,
                ModTerm {
                    p: 0,
                    q: mu,
                    c: mu_const,
                },
            );
        }
        FlowSpan {
            start: start_all as u32,
            len: (arena.len() - start_all) as u32,
        }
    }

    fn integrate_zero_mode_mod<S: ModScalar>(rhs: &[ModTerm<S>], inv: &InvLut) -> Option<S> {
        if rhs.is_empty() {
            return Some(S::ZERO);
        }
        let mut total = S::ZERO;
        let mut i = 0usize;
        while i < rhs.len() {
            let q = rhs[i].q;
            let start = i;
            while i < rhs.len() && rhs[i].q == q {
                i += 1;
            }
            let group = &rhs[start..i];
            if q == 0 {
                if group.iter().any(|t| !t.c.is_zero()) {
                    return None;
                }
                continue;
            }
            let q_i64 = i64::from(q);
            let mut idx = group.len();
            let p_max = group[idx - 1].p;
            let mut c = S::ZERO;
            for r in (0..=p_max).rev() {
                let mut b = S::ZERO;
                if idx > 0 && group[idx - 1].p == r {
                    idx -= 1;
                    b = group[idx].c;
                }
                let numer = if c.is_zero() {
                    b
                } else {
                    b.add(c.mul_u64(u64::from(r) + 1))
                };
                c = numer.div_small(inv, q_i64);
            }
            total = total.add(c);
        }
        Some(total)
    }

    fn all_same_sgn_digits(digits: &[u8], dq: &[i32]) -> bool {
        let first = sgn_i64(i64::from(dq[digits[0] as usize]));
        digits[1..]
            .iter()
            .all(|&d| sgn_i64(i64::from(dq[d as usize])) == first)
    }

    struct ModDfsContext<'a> {
        dq: &'a [i32],
        base: u32,
        pows: &'a [u32; 16],
        canon_lut: &'a [Vec<CanonEntry>],
        min_n: i64,
        max_n: i64,
        max_order: usize,
        first_table: usize,
        use_grid: bool,
        inv: &'a InvLut,
    }

    struct ModDfsState<'a, S: ModScalar> {
        cur_digits: &'a mut [u8],
        memo: &'a mut [Vec<FlowSpan>],
        arena: &'a mut Vec<ModTerm<S>>,
        limit_cache: &'a mut [Option<Option<Rational>>],
        entries: &'a mut Vec<(Vec<i32>, Rational)>,
        acc: &'a mut RhsAccum<S>,
    }

    struct ModTopState<'a, S: ModScalar> {
        cur_digits: &'a mut [u8],
        memo: &'a [Vec<FlowSpan>],
        arena: &'a [ModTerm<S>],
        top_cache: &'a mut FxHashMap<u32, Option<Rational>>,
        entries: &'a mut Vec<(Vec<i32>, Rational)>,
        acc: &'a mut RhsAccum<S>,
    }

    fn dfs_intermediate<S: ModScalar>(
        context: &ModDfsContext<'_>,
        target_len: usize,
        depth: usize,
        cur_sum: i64,
        cur_code: u32,
        state: &mut ModDfsState<'_, S>,
    ) -> Option<()> {
        let ModDfsContext {
            dq,
            base,
            pows,
            canon_lut,
            min_n,
            max_n,
            max_order,
            first_table,
            use_grid,
            inv,
        } = *context;
        let rem = (max_order - depth) as i64;
        if cur_sum + rem * min_n > 0 || cur_sum + rem * max_n < 0 {
            return Some(());
        }
        if depth == target_len {
            let digits = &state.cur_digits[..target_len];
            let ce = canon_lut[target_len][cur_code as usize];
            if ce.sign == 0 {
                return Some(());
            }
            let code = ce.code;
            let mut span = state.memo[target_len][code as usize];
            if !span.is_computed() {
                let mut canon_buf = [0u8; 16];
                write_canon_digits(digits, ce.kind, (base - 1) as u8, &mut canon_buf);
                let canon = &canon_buf[..target_len];
                span = if target_len == 1 {
                    let start = state.arena.len() as u32;
                    let q = dq[canon[0] as usize].unsigned_abs() as u16;
                    state.arena.push(ModTerm { p: 0, q, c: S::ONE });
                    FlowSpan { start, len: 1 }
                } else if all_same_sgn_digits(canon, dq) {
                    FlowSpan::ZERO
                } else {
                    let mu = canon
                        .iter()
                        .map(|&d| i64::from(dq[d as usize]))
                        .sum::<i64>()
                        .unsigned_abs() as u16;
                    accumulate_splits_rhs(
                        canon,
                        SplitContext {
                            dq,
                            base,
                            pows,
                            canon_lut,
                            memo: state.memo,
                            arena: state.arena,
                        },
                        state.acc,
                        use_grid,
                    );
                    if use_grid {
                        integrate_mod_flow_grid(mu, state.acc, inv, state.arena)
                    } else {
                        integrate_mod_flow(mu, &state.acc.rhs_raw, inv, state.arena)
                    }
                };
                state.memo[target_len][code as usize] = span;
            }
            if cur_sum == 0 && target_len >= first_table {
                let c_opt = if let Some(cached) = &state.limit_cache[code as usize] {
                    cached.clone()
                } else {
                    let slice = &state.arena[span.start as usize..(span.start + span.len) as usize];
                    let mut val = S::ZERO;
                    for t in slice {
                        if t.q > 0 {
                            break;
                        }
                        if !t.c.is_zero() {
                            if t.p > 0 {
                                return None;
                            }
                            val = t.c;
                        }
                    }
                    let computed = if val.is_zero() {
                        None
                    } else {
                        Some(val.to_verified_rational()?)
                    };
                    state.limit_cache[code as usize] = Some(computed.clone());
                    computed
                };
                if let Some(c_canon) = c_opt {
                    let c = if ce.sign < 0 { -c_canon } else { c_canon };
                    let seq: Vec<i32> = digits.iter().map(|&d| dq[d as usize]).collect();
                    state.entries.push((seq, c));
                }
            }
            return Some(());
        }
        let next_base = cur_code * base;
        for d in 0..(base as u8) {
            state.cur_digits[depth] = d;
            dfs_intermediate(
                context,
                target_len,
                depth + 1,
                cur_sum + i64::from(dq[d as usize]),
                next_base + u32::from(d),
                state,
            )?;
        }
        Some(())
    }

    fn dfs_top<S: ModScalar>(
        context: &ModDfsContext<'_>,
        depth: usize,
        cur_sum: i64,
        state: &mut ModTopState<'_, S>,
    ) -> Option<()> {
        let ModDfsContext {
            dq,
            base,
            pows,
            canon_lut,
            min_n,
            max_n,
            max_order,
            use_grid,
            inv,
            ..
        } = *context;
        let rem = (max_order - depth) as i64;
        if cur_sum + rem * min_n > 0 || cur_sum + rem * max_n < 0 {
            return Some(());
        }
        if depth + 1 == max_order {
            let needed = -cur_sum;
            if let Ok(needed_i32) = i32::try_from(needed)
                && let Ok(d_idx) = dq.binary_search(&needed_i32)
            {
                state.cur_digits[depth] = d_idx as u8;
                let digits = &state.cur_digits[..max_order];
                let (code, kind, sym_sign) = canonicalize_digits(digits, base);
                if sym_sign == 0 {
                    return Some(());
                }
                let c_opt = if let Some(cached) = state.top_cache.get(&code) {
                    cached.clone()
                } else {
                    let mut canon_buf = [0u8; 16];
                    write_canon_digits(digits, kind, (base - 1) as u8, &mut canon_buf);
                    let canon = &canon_buf[..max_order];
                    let computed = if max_order == 1 {
                        Some(Rational::one())
                    } else if all_same_sgn_digits(canon, dq) {
                        None
                    } else {
                        accumulate_splits_rhs(
                            canon,
                            SplitContext {
                                dq,
                                base,
                                pows,
                                canon_lut,
                                memo: state.memo,
                                arena: state.arena,
                            },
                            state.acc,
                            use_grid,
                        );
                        let val = if use_grid {
                            integrate_zero_mode_grid(state.acc, inv)?
                        } else {
                            integrate_zero_mode_mod(&state.acc.rhs_raw, inv)?
                        };
                        if val.is_zero() {
                            None
                        } else {
                            Some(val.to_verified_rational()?)
                        }
                    };
                    state.top_cache.insert(code, computed.clone());
                    computed
                };
                if let Some(c_canon) = c_opt {
                    let c = if sym_sign < 0 { -c_canon } else { c_canon };
                    let seq: Vec<i32> = digits.iter().map(|&d| dq[d as usize]).collect();
                    state.entries.push((seq, c));
                }
            }
            return Some(());
        }
        for d in 0..(base as u8) {
            state.cur_digits[depth] = d;
            dfs_top(
                context,
                depth + 1,
                cur_sum + i64::from(dq[d as usize]),
                state,
            )?;
        }
        Some(())
    }

    #[derive(Default)]
    pub(super) struct ModularWorkspace {
        single: FlowLayers<SingleMod>,
        dual: FlowLayers<ModRat>,
    }

    #[derive(Default)]
    struct FlowLayers<S: ModScalar> {
        memo: Vec<Vec<FlowSpan>>,
        arena: Vec<ModTerm<S>>,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_scalar<S: ModScalar>(
        dq: &[i32],
        max_ord: usize,
        pows: &[u32; 16],
        canon_lut: &[Vec<CanonEntry>],
        use_grid: bool,
        inv: &InvLut,
        first_table: usize,
        layers: &mut FlowLayers<S>,
    ) -> Option<Vec<CoeffTable>> {
        let base = dq.len();
        let min_n = i64::from(dq[0]);
        let max_n = i64::from(dq[base - 1]);
        let mut tables = Vec::with_capacity(max_ord + 1);
        if first_table == 0 {
            tables.push(CoeffTable {
                order: 0,
                entries: vec![(Vec::new(), Rational::one())],
            });
        }
        let FlowLayers { memo, arena } = layers;
        // With a symmetric rule, every sequence through half the previous target
        // could be balanced by its negation. Those intermediate layers are complete.
        let first_layer = first_table.min(memo.len() / 2 + 1).max(1);
        if memo.is_empty() {
            memo.push(Vec::new());
        }
        for r in memo.len()..max_ord {
            memo.push(vec![FlowSpan::UNCOMPUTED; base.pow(r as u32)]);
        }
        let mut acc = RhsAccum::<S>::new();
        let mut cur_digits = [0u8; 16];
        let context = ModDfsContext {
            dq,
            base: base as u32,
            pows,
            canon_lut,
            min_n,
            max_n,
            max_order: max_ord,
            first_table,
            use_grid,
            inv,
        };

        for r in first_layer..max_ord {
            let mut limit_cache: Vec<Option<Option<Rational>>> =
                vec![None; if r >= first_table { memo[r].len() } else { 0 }];
            let mut entries = Vec::new();
            let mut state = ModDfsState {
                cur_digits: &mut cur_digits,
                memo,
                arena,
                limit_cache: &mut limit_cache,
                entries: &mut entries,
                acc: &mut acc,
            };
            dfs_intermediate(&context, r, 0, 0, 0, &mut state)?;
            debug_assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
            if r >= first_table {
                tables.push(CoeffTable {
                    order: r as u32,
                    entries,
                });
            }
        }

        let mut top_cache: FxHashMap<u32, Option<Rational>> = FxHashMap::with_hasher(FxBuildHasher);
        let mut top_entries = Vec::new();
        let mut state = ModTopState {
            cur_digits: &mut cur_digits,
            memo,
            arena,
            top_cache: &mut top_cache,
            entries: &mut top_entries,
            acc: &mut acc,
        };
        dfs_top(&context, 0, 0, &mut state)?;
        debug_assert!(top_entries.windows(2).all(|w| w[0].0 < w[1].0));
        tables.push(CoeffTable {
            order: max_ord as u32,
            entries: top_entries,
        });
        Some(tables)
    }

    /// True when `(dq, max_ord)` lies inside the finite domain exhaustively certified to have
    /// every exact `C(m) = n / d` satisfy `|n|, d <= WANG_BOUND` (and zero secular terms).
    ///
    /// Covers `dq ⊆ g·{-1, 0, 1}` with `g ∈ {1, 2}` (`[-1, 1]`, `[-1, 0, 1]`, `[-2, 2]`,
    /// `[-2, 0, 2]`) and `max_ord <= 8`:
    /// - `[-1, 0, 1]`, order `<= 8`: `max |num| = 2_335`, `max den = 1_728`
    /// - `[-2, 0, 2]`, order `<= 8`: `max |num| = 2_335`, `max den = 221_184` (`1_728 * 2^7`)
    ///
    /// Both are `< 1.1e-4 * WANG_BOUND` (`2^31 - 1 = 2_147_483_647`).
    /// Note that `[-2, -1, 0, 1, 2]` at order 8 reaches denominator `5_529_600` and is kept on
    /// the dual-prime `ModRat` path so the certified domain stays fast to re-verify in debug tests.
    fn can_use_single_prime(dq: &[i32], max_ord: usize) -> bool {
        let max_abs = dq[dq.len() - 1].unsigned_abs();
        max_ord <= 8 && max_abs <= 2 && dq.iter().all(|&x| x == 0 || x.unsigned_abs() == max_abs)
    }

    #[cfg(test)]
    pub(super) const SINGLE_PRIME_WANG_BOUND: u64 = WANG_BOUND;

    #[cfg(test)]
    pub(super) fn uses_single_prime(dq: &[i32], max_ord: usize) -> bool {
        !dq.is_empty() && can_use_single_prime(dq, max_ord)
    }

    #[cfg(test)]
    pub(super) fn try_compute_dual_prime(dq: &[i32], max_ord: usize) -> Option<Vec<CoeffTable>> {
        try_compute_impl(dq, max_ord, false, 0, &mut ModularWorkspace::default())
    }

    #[cfg(test)]
    pub(super) fn try_compute(dq: &[i32], max_ord: usize) -> Option<Vec<CoeffTable>> {
        try_compute_impl(dq, max_ord, true, 0, &mut ModularWorkspace::default())
    }

    pub(super) fn try_compute_impl(
        dq: &[i32],
        max_ord: usize,
        allow_single_prime: bool,
        first_table: usize,
        layers: &mut ModularWorkspace,
    ) -> Option<Vec<CoeffTable>> {
        if max_ord == 0 || max_ord > 12 {
            return None;
        }
        let base = dq.len();
        if !(2..=15).contains(&base) {
            return None;
        }
        // Require symmetric `dq` so `-dq[i] == dq[base - 1 - i]`.
        for i in 0..base {
            if dq[i].checked_neg() != Some(dq[base - 1 - i]) {
                return None;
            }
        }
        let max_abs = dq[base - 1].unsigned_abs() as usize;
        if max_abs.saturating_mul(max_ord) > 250 {
            return None;
        }
        let max_layer_size = base.checked_pow((max_ord - 1) as u32)?;
        if max_layer_size > 200_000 {
            return None;
        }

        let inv = InvLut::global();
        let use_grid = max_abs.saturating_mul(max_ord) < 32 && max_ord < 16;
        let mut pows = [1u32; 16];
        for i in 1..16 {
            pows[i] = pows[i - 1].saturating_mul(base as u32);
        }
        let owned_lut;
        let canon_lut: &[Vec<CanonEntry>] = if base == 3 && max_ord <= 8 {
            canon_lut_base3_ord8()
        } else {
            owned_lut = build_canon_lut(base as u32, max_ord);
            &owned_lut
        };
        if allow_single_prime && can_use_single_prime(dq, max_ord) {
            run_with_scalar::<SingleMod>(
                dq,
                max_ord,
                &pows,
                canon_lut,
                use_grid,
                inv,
                first_table,
                &mut layers.single,
            )
        } else {
            layers.single = FlowLayers::default();
            run_with_scalar::<ModRat>(
                dq,
                max_ord,
                &pows,
                canon_lut,
                use_grid,
                inv,
                first_table,
                &mut layers.dual,
            )
        }
    }
}

/// Compute all dimensionless pCUT [`CoeffTable`]s for orders `0..=max_order` over `allowed_delta_q`.
///
/// Entries in each table satisfy $M(m) = \sum m_i = 0$ and $C(m) \neq 0$, sorted
/// canonically in strict lexicographical order by `m`.
pub fn compute_pcut_tables(allowed_delta_q: &[i32], max_order: u32) -> Vec<CoeffTable> {
    let dq = canonical_delta_q(allowed_delta_q);
    FlowWorkspace::default().extend(&dq, max_order, 0)
}

/// Recurrence layers belong to one canonical selection rule. Extending the target
/// widens the DFS pruning window, so revisit intermediate layers to fill missing flows.
#[derive(Default)]
pub(crate) struct FlowWorkspace {
    modular: mod_pcut::ModularWorkspace,
    exact: Vec<FxHashMap<SeqKey, FastFlow>>,
}

impl FlowWorkspace {
    pub(crate) fn extend(&mut self, dq: &[i32], max_order: u32, first: usize) -> Vec<CoeffTable> {
        if let Some(tables) =
            mod_pcut::try_compute_impl(dq, max_order as usize, true, first, &mut self.modular)
        {
            return tables;
        }
        self.modular = Default::default();
        compute_exact_suffix(dq, max_order, first, &mut self.exact)
    }
}

#[cfg(test)]
fn compute_pcut_tables_exact(dq: &[i32], max_order: u32) -> Vec<CoeffTable> {
    compute_exact_suffix(dq, max_order, 0, &mut Vec::new())
}

fn compute_exact_suffix(
    dq: &[i32],
    max_order: u32,
    first: usize,
    memo: &mut Vec<FxHashMap<SeqKey, FastFlow>>,
) -> Vec<CoeffTable> {
    let max_ord = max_order as usize;
    let mut tables = Vec::new();
    if first == 0 {
        tables.push(CoeffTable {
            order: 0,
            entries: vec![(Vec::new(), Rational::one())],
        });
    }
    if max_ord == 0 {
        return tables;
    }

    if dq.is_empty() || dq[0] > 0 || *dq.last().unwrap() < 0 {
        for ord in first.max(1) as u32..=max_order {
            tables.push(CoeffTable {
                order: ord,
                entries: Vec::new(),
            });
        }
        return tables;
    }

    let min_n = dq[0] as i64;
    let max_n = *dq.last().unwrap() as i64;

    memo.resize_with(max_ord, FxHashMap::default);
    let mut cur_seq = vec![0_i32; max_ord];
    let mut scratch = SolverScratch::new();
    let context = LayerDfsContext {
        dq,
        min_n,
        max_n,
        max_order: max_ord,
        first_table: first,
    };

    for r in 1..max_ord {
        let mut limit_cache: FxHashMap<SeqKey, Option<FastRat>> =
            FxHashMap::with_hasher(FxBuildHasher);
        let mut entries = Vec::new();
        let mut state = LayerDfsState {
            cur_seq: &mut cur_seq,
            entries: &mut entries,
            scratch: &mut scratch,
        };
        dfs_intermediate_layer(&context, r, 0, 0, memo, &mut limit_cache, &mut state);
        debug_assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
        if r >= first {
            tables.push(CoeffTable {
                order: r as u32,
                entries,
            });
        }
    }

    let mut top_cache: FxHashMap<SeqKey, Option<FastRat>> = FxHashMap::with_hasher(FxBuildHasher);
    let mut top_entries = Vec::new();
    let mut state = LayerDfsState {
        cur_seq: &mut cur_seq,
        entries: &mut top_entries,
        scratch: &mut scratch,
    };
    dfs_top_layer(&context, 0, 0, memo, &mut top_cache, &mut state);
    debug_assert!(top_entries.windows(2).all(|w| w[0].0 < w[1].0));
    tables.push(CoeffTable {
        order: max_order,
        entries: top_entries,
    });

    tables
}

// =============================================================================
// Deterministic Binary Disk Cache (`WEYLPCUT` v1 + FNV-1a checksum)
// =============================================================================

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn encode_rational(buf: &mut Vec<u8>, r: &Rational) {
    let num_bytes = r.numer().to_signed_bytes_le();
    let den_bytes = r.denom().to_bytes_le();
    buf.extend_from_slice(&(num_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&num_bytes);
    buf.extend_from_slice(&(den_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&den_bytes);
}

fn is_canonical_signed_le(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if bytes.len() == 1 {
        return true;
    }
    let last = bytes[bytes.len() - 1];
    let prev = bytes[bytes.len() - 2];
    if last == 0x00 && (prev & 0x80) == 0 {
        return false;
    }
    if last == 0xff && (prev & 0x80) != 0 {
        return false;
    }
    true
}

fn is_canonical_unsigned_le(bytes: &[u8]) -> bool {
    !bytes.is_empty() && *bytes.last().unwrap() != 0
}

fn unsigned_bytes_to_rational(bytes: &[u8]) -> Rational {
    // Fold in 56-bit (7-byte) chunks from MSB to LSB so 2^56 fits in i64.
    let base = Rational::from_i64(1_i64 << 56);
    let mut acc = Rational::zero();
    let mut pos = bytes.len();
    let rem = pos % 7;
    if rem > 0 {
        pos -= rem;
        let mut chunk = [0_u8; 8];
        chunk[..rem].copy_from_slice(&bytes[pos..pos + rem]);
        let val = u64::from_le_bytes(chunk) as i64;
        acc = Rational::from_i64(val);
    }
    while pos >= 7 {
        pos -= 7;
        let mut chunk = [0_u8; 8];
        chunk[..7].copy_from_slice(&bytes[pos..pos + 7]);
        let val = u64::from_le_bytes(chunk) as i64;
        acc = &acc * &base + Rational::from_i64(val);
    }
    acc
}

fn signed_bytes_to_rational(bytes: &[u8]) -> Rational {
    let is_neg = (*bytes.last().unwrap() & 0x80) != 0;
    if !is_neg {
        return unsigned_bytes_to_rational(bytes);
    }
    let mut mag = vec![0_u8; bytes.len()];
    let mut carry = 1_u16;
    for (dst, &src) in mag.iter_mut().zip(bytes.iter()) {
        let sum = (!src) as u16 + carry;
        *dst = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
    -unsigned_bytes_to_rational(&mag)
}

fn decode_rational(num_bytes: &[u8], den_bytes: &[u8]) -> Result<Rational, PcutCacheError> {
    if !is_canonical_signed_le(num_bytes) || !is_canonical_unsigned_le(den_bytes) {
        return Err(PcutCacheError::MalformedData(
            "non-canonical rational byte encoding",
        ));
    }
    if num_bytes == [0] {
        return Err(PcutCacheError::MalformedData(
            "zero coefficient cannot appear in CoeffTable",
        ));
    }
    if num_bytes.len() <= 8 && den_bytes.len() <= 8 {
        let fill = if (*num_bytes.last().unwrap() & 0x80) != 0 {
            0xff
        } else {
            0x00
        };
        let mut n_buf = [fill; 8];
        n_buf[..num_bytes.len()].copy_from_slice(num_bytes);
        let n = i64::from_le_bytes(n_buf);

        let mut d_buf = [0_u8; 8];
        d_buf[..den_bytes.len()].copy_from_slice(den_bytes);
        let d = u64::from_le_bytes(d_buf);
        if d == 0 {
            return Err(PcutCacheError::MalformedData("zero rational denominator"));
        }
        if d <= i64::MAX as u64 {
            let r = Rational::new_i64(n, d as i64)
                .map_err(|_| PcutCacheError::MalformedData("invalid rational"))?;
            if r.numer().to_signed_bytes_le() != num_bytes || r.denom().to_bytes_le() != den_bytes {
                return Err(PcutCacheError::MalformedData("unreduced rational in cache"));
            }
            return Ok(r);
        }
    }

    let n_rat = signed_bytes_to_rational(num_bytes);
    let d_rat = unsigned_bytes_to_rational(den_bytes);
    if d_rat.is_zero() {
        return Err(PcutCacheError::MalformedData("zero rational denominator"));
    }
    let r = n_rat / d_rat;
    // Ensure reduced canonical representation matches input bytes.
    if r.numer().to_signed_bytes_le() != num_bytes || r.denom().to_bytes_le() != den_bytes {
        return Err(PcutCacheError::MalformedData("unreduced rational in cache"));
    }
    Ok(r)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], PcutCacheError> {
        if self.remaining() < n {
            return Err(PcutCacheError::MalformedData("unexpected EOF"));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, PcutCacheError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, PcutCacheError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, PcutCacheError> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, PcutCacheError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }
}

/// Encode `(allowed_delta_q, tables)` into the canonical `WEYLPCUT` v1 binary format
/// with trailing 64-bit FNV-1a checksum.
///
/// Re-encoding the output of [`decode_cache`] is guaranteed to produce identical bytes.
pub fn encode_cache(allowed_delta_q: &[i32], tables: &[CoeffTable]) -> Vec<u8> {
    let dq = canonical_delta_q(allowed_delta_q);
    let max_order = tables
        .iter()
        .map(|t| t.order)
        .max()
        .unwrap_or(0)
        .max(tables.len().saturating_sub(1) as u32);
    let indexed_mode = dq.len() <= 256;

    let mut dq_index: Option<FxHashMap<i32, u8>> = if indexed_mode {
        let mut map = FxHashMap::with_hasher(FxBuildHasher);
        for (idx, &val) in dq.iter().enumerate() {
            map.insert(val, idx as u8);
        }
        Some(map)
    } else {
        None
    };

    let estimated_entries: usize = tables.iter().map(|t| t.entries.len()).sum();
    let mut buf = Vec::with_capacity(64 + dq.len() * 4 + estimated_entries * 24);

    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&CACHE_VERSION.to_le_bytes());
    buf.extend_from_slice(&max_order.to_le_bytes());
    buf.extend_from_slice(&(dq.len() as u32).to_le_bytes());
    for &n in &dq {
        buf.extend_from_slice(&n.to_le_bytes());
    }
    buf.push(if indexed_mode { 1 } else { 0 });

    // Index tables by order 0..=max_order.
    let mut by_order: Vec<Option<&CoeffTable>> = vec![None; (max_order as usize) + 1];
    for t in tables {
        if (t.order as usize) < by_order.len() {
            by_order[t.order as usize] = Some(t);
        }
    }

    for (ord, slot) in by_order.iter().enumerate() {
        buf.extend_from_slice(&(ord as u32).to_le_bytes());
        let Some(table) = slot else {
            buf.extend_from_slice(&0_u64.to_le_bytes());
            continue;
        };

        // Ensure canonical strictly-sorted nonzero entries even if caller passed unsorted data.
        let mut clean_refs: Vec<&(Vec<i32>, Rational)> = table
            .entries
            .iter()
            .filter(|(m, c)| m.len() == ord && !c.is_zero())
            .collect();
        let already_sorted = clean_refs.windows(2).all(|w| w[0].0 < w[1].0);
        if !already_sorted {
            clean_refs.sort_by(|a, b| a.0.cmp(&b.0));
            clean_refs.dedup_by(|a, b| a.0 == b.0);
        }

        buf.extend_from_slice(&(clean_refs.len() as u64).to_le_bytes());
        for &(m, c) in &clean_refs {
            if let Some(ref map) = dq_index {
                for &elem in m {
                    let idx = *map
                        .get(&elem)
                        .expect("sequence element must belong to allowed_delta_q");
                    buf.push(idx);
                }
            } else {
                for &elem in m {
                    buf.extend_from_slice(&elem.to_le_bytes());
                }
            }
            encode_rational(&mut buf, c);
        }
    }
    // Silence unused mut warning if indexed_mode wasn't mutated.
    let _ = &mut dq_index;

    let checksum = fnv1a_64(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

/// Decode and verify a `WEYLPCUT` v1 binary cache buffer.
pub fn decode_cache(bytes: &[u8]) -> Result<(Vec<i32>, Vec<CoeffTable>), PcutCacheError> {
    if bytes.len() < 8 + 4 + 4 + 4 + 1 + 8 {
        return Err(PcutCacheError::MalformedData("cache buffer too short"));
    }
    if &bytes[0..8] != CACHE_MAGIC {
        return Err(PcutCacheError::InvalidMagic);
    }

    let payload_len = bytes.len() - 8;
    let stored_checksum = u64::from_le_bytes(bytes[payload_len..].try_into().unwrap());
    let computed_checksum = fnv1a_64(&bytes[..payload_len]);
    if stored_checksum != computed_checksum {
        return Err(PcutCacheError::CorruptChecksum);
    }

    let mut cur = Cursor::new(&bytes[..payload_len]);
    let _magic = cur.take(8)?;
    let version = cur.read_u32()?;
    if version != CACHE_VERSION {
        return Err(PcutCacheError::UnsupportedVersion(version));
    }

    let max_order = cur.read_u32()?;
    let n_allowed = cur.read_u32()? as usize;
    let mut dq = Vec::with_capacity(n_allowed);
    for _ in 0..n_allowed {
        let val = cur.read_i32()?;
        if let Some(&prev) = dq.last()
            && val <= prev
        {
            return Err(PcutCacheError::MalformedData(
                "allowed_delta_q must be strictly increasing",
            ));
        }
        dq.push(val);
    }

    let mode = cur.read_u8()?;
    let indexed_mode = match mode {
        1 => {
            if dq.len() > 256 {
                return Err(PcutCacheError::MalformedData(
                    "indexed mode requires <= 256 allowed_delta_q entries",
                ));
            }
            true
        }
        0 => {
            if dq.len() <= 256 {
                return Err(PcutCacheError::MalformedData(
                    "raw mode is non-canonical when allowed_delta_q has <= 256 entries",
                ));
            }
            false
        }
        _ => {
            return Err(PcutCacheError::MalformedData(
                "invalid sequence encoding mode",
            ));
        }
    };

    let n_orders = (max_order as usize) + 1;
    let mut tables = Vec::with_capacity(n_orders);
    for expected_ord in 0..n_orders {
        let ord = cur.read_u32()?;
        if ord as usize != expected_ord {
            return Err(PcutCacheError::MalformedData("out-of-order table header"));
        }
        let n_entries = cur.read_u64()? as usize;
        // Guard against impossible preallocations on corrupted headers.
        if n_entries > cur.remaining() {
            return Err(PcutCacheError::MalformedData(
                "entry count exceeds remaining bytes",
            ));
        }
        let mut entries = Vec::with_capacity(n_entries);
        for _ in 0..n_entries {
            let mut m = Vec::with_capacity(expected_ord);
            if indexed_mode {
                let raw_idx = cur.take(expected_ord)?;
                for &idx in raw_idx {
                    let val = *dq
                        .get(idx as usize)
                        .ok_or(PcutCacheError::MalformedData("delta_q index out of bounds"))?;
                    m.push(val);
                }
            } else {
                for _ in 0..expected_ord {
                    let val = cur.read_i32()?;
                    if dq.binary_search(&val).is_err() {
                        return Err(PcutCacheError::MalformedData(
                            "sequence element not in allowed_delta_q",
                        ));
                    }
                    m.push(val);
                }
            }
            if let Some((prev_m, _)) = entries.last()
                && m <= *prev_m
            {
                return Err(PcutCacheError::MalformedData(
                    "CoeffTable entries must be strictly sorted",
                ));
            }

            let num_len = cur.read_u32()? as usize;
            let num_bytes = cur.take(num_len)?;
            let den_len = cur.read_u32()? as usize;
            let den_bytes = cur.take(den_len)?;
            let coeff = decode_rational(num_bytes, den_bytes)?;
            entries.push((m, coeff));
        }
        tables.push(CoeffTable {
            order: ord,
            entries,
        });
    }

    if cur.remaining() != 0 {
        return Err(PcutCacheError::MalformedData(
            "trailing bytes before checksum",
        ));
    }

    Ok((dq, tables))
}

/// Atomically save encoded cache bytes to `path` (via temp file + rename in the same directory).
pub fn save_cache_file(
    path: &Path,
    allowed_delta_q: &[i32],
    tables: &[CoeffTable],
) -> Result<(), PcutCacheError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes = encode_cache(allowed_delta_q, tables);
    let pid = std::process::id();
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("pcut_cache");
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));
    fs::write(&tmp_path, &bytes)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Read and decode a `WEYLPCUT` v1 binary cache file from `path`.
pub fn load_cache_file(path: &Path) -> Result<(Vec<i32>, Vec<CoeffTable>), PcutCacheError> {
    let bytes = fs::read(path)?;
    decode_cache(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::solve_flow_sequence;

    #[test]
    fn canonical_delta_q_and_cache_key_normalize_inputs() {
        assert_eq!(canonical_delta_q(&[2, -2, 0, 2, -2]), vec![-2, 0, 2]);
        assert_eq!(cache_key(&[2, 0, -2], 14), "pcut_v1_dq_m2_0_p2_ord14.bin");
        assert_eq!(cache_key(&[2, 0, -2, -2], 14), cache_key(&[-2, 0, 2], 14));
    }

    #[test]
    fn energy_rescale_factor_matches_eps0_one_minus_k() {
        assert_eq!(energy_rescale_factor(2, 0), Rational::from_i64(2));
        assert_eq!(energy_rescale_factor(2, 1), Rational::one());
        assert_eq!(
            energy_rescale_factor(2, 2),
            Rational::new_i64(1, 2).unwrap()
        );
        assert_eq!(
            energy_rescale_factor(2, 3),
            Rational::new_i64(1, 4).unwrap()
        );
        assert_eq!(
            energy_rescale_factor(2, 4),
            Rational::new_i64(1, 8).unwrap()
        );

        let c2 = Rational::new_i64(-1, 2).unwrap();
        assert_eq!(
            apply_energy_scale(&c2, 2, 2),
            Rational::new_i64(-1, 4).unwrap()
        );
    }

    #[test]
    fn order_three_and_four_closed_form_checks() {
        let tables = compute_pcut_tables(&[-2, 0, 2], 4);
        assert_eq!(tables.len(), 5);
        assert_eq!(tables[0].entries, vec![(vec![], Rational::one())]);
        assert_eq!(tables[1].entries, vec![(vec![0], Rational::one())]);
        assert_eq!(
            tables[2].entries,
            vec![
                (vec![-2, 2], Rational::new_i64(-1, 2).unwrap()),
                (vec![2, -2], Rational::new_i64(1, 2).unwrap()),
            ]
        );

        let r_pos_quarter = Rational::new_i64(1, 4).unwrap();
        let r_neg_eighth = Rational::new_i64(-1, 8).unwrap();
        assert_eq!(
            tables[3].entries,
            vec![
                (vec![-2, 0, 2], r_pos_quarter.clone()),
                (vec![-2, 2, 0], r_neg_eighth.clone()),
                (vec![0, -2, 2], r_neg_eighth.clone()),
                (vec![0, 2, -2], r_neg_eighth.clone()),
                (vec![2, -2, 0], r_neg_eighth),
                (vec![2, 0, -2], r_pos_quarter),
            ]
        );

        let lookup4 = |seq: &[i32]| -> Rational {
            tables[4]
                .entries
                .iter()
                .find(|(m, _)| m.as_slice() == seq)
                .map(|(_, c)| c.clone())
                .unwrap_or_else(Rational::zero)
        };
        assert_eq!(lookup4(&[-2, -2, 2, 2]), Rational::new_i64(-1, 16).unwrap());
        assert_eq!(lookup4(&[2, 2, -2, -2]), Rational::new_i64(1, 16).unwrap());
        assert_eq!(lookup4(&[-2, 2, -2, 2]), Rational::new_i64(1, 8).unwrap());
        assert_eq!(lookup4(&[2, -2, 2, -2]), Rational::new_i64(-1, 8).unwrap());
        assert_eq!(lookup4(&[-2, 2, 2, -2]), Rational::zero());
        assert_eq!(lookup4(&[-2, 0, 0, 2]), Rational::new_i64(-1, 8).unwrap());
    }

    #[test]
    fn pruned_solver_matches_brute_force_on_asymmetric_and_stage_b_sets() {
        for dq in [vec![-2, 0, 1], vec![-2, -1, 0, 1, 2]] {
            let max_ord = 5_u32;
            let tables = compute_pcut_tables(&dq, max_ord);
            assert_eq!(tables.len(), (max_ord + 1) as usize);

            // Generate every sequence over dq up to max_ord with M(m) == 0 via brute force.
            for ord in 1..=max_ord {
                let mut expected: Vec<(Vec<i32>, Rational)> = Vec::new();
                fn enum_all(
                    dq: &[i32],
                    ord: usize,
                    cur: &mut Vec<i32>,
                    out: &mut Vec<(Vec<i32>, Rational)>,
                ) {
                    if cur.len() == ord {
                        if cur.iter().map(|&x| x as i64).sum::<i64>() == 0 {
                            let c = solve_flow_sequence(cur).limit_l_inf();
                            if !c.is_zero() {
                                out.push((cur.clone(), c));
                            }
                        }
                        return;
                    }
                    for &x in dq {
                        cur.push(x);
                        enum_all(dq, ord, cur, out);
                        cur.pop();
                    }
                }
                let mut sorted_dq = dq.clone();
                sorted_dq.sort_unstable();
                enum_all(&sorted_dq, ord as usize, &mut Vec::new(), &mut expected);
                assert_eq!(
                    tables[ord as usize].entries, expected,
                    "mismatch for dq={dq:?} at order {ord}"
                );
            }
        }
    }

    #[test]
    fn edge_case_delta_q_sets() {
        let empty = compute_pcut_tables(&[], 3);
        assert_eq!(empty.len(), 4);
        assert_eq!(empty[0].entries, vec![(vec![], Rational::one())]);
        assert!(empty[1].entries.is_empty());
        assert!(empty[3].entries.is_empty());

        let only_pos = compute_pcut_tables(&[1, 2], 3);
        assert_eq!(only_pos[0].entries, vec![(vec![], Rational::one())]);
        assert!(only_pos[1].entries.is_empty());
        assert!(only_pos[2].entries.is_empty());

        let only_zero = compute_pcut_tables(&[0], 3);
        assert_eq!(only_zero[1].entries, vec![(vec![0], Rational::one())]);
        assert!(only_zero[2].entries.is_empty());
        assert!(only_zero[3].entries.is_empty());
    }

    #[test]
    fn large_rational_cache_roundtrip_is_byte_identical() {
        let huge_n = Rational::from_i64(1_i64 << 60) * Rational::from_i64(1_i64 << 60)
            + Rational::from_i64(12345);
        let huge_d = Rational::from_i64(1_i64 << 59) * Rational::from_i64(1_i64 << 59)
            + Rational::from_i64(7);
        let huge_pos = &huge_n / &huge_d;
        let huge_neg = -huge_pos.clone();
        let tables = vec![
            CoeffTable {
                order: 0,
                entries: vec![(vec![], Rational::one())],
            },
            CoeffTable {
                order: 1,
                entries: vec![(vec![0], huge_pos.clone())],
            },
            CoeffTable {
                order: 2,
                entries: vec![(vec![-2, 2], huge_neg.clone()), (vec![2, -2], huge_pos)],
            },
        ];
        let bytes1 = encode_cache(&[-2, 0, 2], &tables);
        let (dq, decoded) = decode_cache(&bytes1).expect("large rational decode");
        assert_eq!(dq, vec![-2, 0, 2]);
        assert_eq!(decoded, tables);
        let bytes2 = encode_cache(&dq, &decoded);
        assert_eq!(bytes1, bytes2);
    }

    #[test]
    fn single_prime_domain_is_exhaustively_certified_within_wang_bound() {
        let bound = mod_pcut::SINGLE_PRIME_WANG_BOUND;
        // `C(m)` depends only on the sequence `m`, so certifying the maximal alphabets
        // `[-1, 0, 1]` and `[-2, 0, 2]` through order 8 covers every subset in the
        // `can_use_single_prime` domain (`[-1, 1]`, `[-1, 0, 1]`, `[-2, 2]`, `[-2, 0, 2]`).
        let maximal_cases: &[([i32; 3], u64, u64)] =
            &[([-1, 0, 1], 2_335, 1_728), ([-2, 0, 2], 2_335, 221_184)];
        for &(dq, expected_max_num, expected_max_den) in maximal_cases {
            assert!(mod_pcut::uses_single_prime(&dq, 8));
            let exact = compute_pcut_tables_exact(&dq, 8);
            let mut max_num = 0u64;
            let mut max_den = 0u64;
            for table in &exact {
                for (seq, coeff) in &table.entries {
                    let (_, num_digits) = coeff.numer().to_u64_digits();
                    let den_digits = coeff.denom().to_u64_digits();
                    assert!(
                        num_digits.len() <= 1 && den_digits.len() <= 1,
                        "coefficient for {seq:?} in {dq:?} exceeds u64: {coeff}"
                    );
                    let n = num_digits.first().copied().unwrap_or(0);
                    let d = den_digits.first().copied().unwrap_or(1);
                    assert!(
                        n <= bound && d <= bound,
                        "coefficient {coeff} for {seq:?} in {dq:?} exceeds Wang bound {bound}"
                    );
                    max_num = max_num.max(n);
                    max_den = max_den.max(d);
                }
            }
            assert_eq!(
                (max_num, max_den),
                (expected_max_num, expected_max_den),
                "unexpected exact maxima for {dq:?} through order 8"
            );
            let single = mod_pcut::try_compute(&dq, 8).expect("single-prime fast path");
            let dual = mod_pcut::try_compute_dual_prime(&dq, 8).expect("dual-prime path");
            assert_eq!(single, exact, "single-prime mismatch on {dq:?}");
            assert_eq!(dual, exact, "dual-prime mismatch on {dq:?}");
        }

        for dq in [vec![-1, 1], vec![-2, 2]] {
            assert!(mod_pcut::uses_single_prime(&dq, 8));
            let single = mod_pcut::try_compute(&dq, 8).expect("single-prime fast path");
            let dual = mod_pcut::try_compute_dual_prime(&dq, 8).expect("dual-prime path");
            assert_eq!(
                single, dual,
                "single-prime vs dual-prime mismatch on {dq:?}"
            );
        }

        // Inputs outside the certified finite domain must stay on the dual-prime path.
        assert!(!mod_pcut::uses_single_prime(&[-2, -1, 0, 1, 2], 8));
        assert!(!mod_pcut::uses_single_prime(&[-2, 0, 2], 9));
        assert!(!mod_pcut::uses_single_prime(&[-3, 0, 3], 8));
    }

    #[test]
    fn corrupt_cache_checksum_and_magic_are_rejected() {
        let tables = compute_pcut_tables(&[-2, 0, 2], 4);
        let bytes = encode_cache(&[-2, 0, 2], &tables);

        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xff;
        assert!(matches!(
            decode_cache(&bad_magic),
            Err(PcutCacheError::InvalidMagic)
        ));

        let mut bad_payload = bytes.clone();
        let mid = bad_payload.len() / 2;
        bad_payload[mid] ^= 0x01;
        assert!(matches!(
            decode_cache(&bad_payload),
            Err(PcutCacheError::CorruptChecksum)
        ));

        let mut bad_checksum = bytes;
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0x01;
        assert!(matches!(
            decode_cache(&bad_checksum),
            Err(PcutCacheError::CorruptChecksum)
        ));
    }
}
