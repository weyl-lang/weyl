//! Exact diagonalization of the reduced Hamiltonian in a symmetry sector.
//!
//! A [`Reduced`] Hamiltonian acts on `n_eff` effective qubits. Its `Z̃`-type symmetries (the
//! words `Z̃^w` commuting with every `X̃`-type term; for the benchmark the single Wilson loop
//! `W_e^top`) split the basis into sectors, each an affine subspace of `𝔽₂^{n_eff}` that is
//! enumerated by its free bits. In a sector the Hamiltonian is a real diagonal plus a sum
//! of bit-flip terms, and translation by one cell is a permutation of the basis.
//!
//! The lowest eigenvalue of a sector, optionally at momentum `0` or `π`, comes from a
//! Lanczos iteration with full reorthogonalization. It starts from the unperturbed
//! eigenstate (the stabilizer state of `H₀` in that sector), so each step adds about one
//! order of perturbation theory and a few dozen steps reach the roundoff floor. All of it
//! is generic over [`Real`]: `f64`, or double-double for high-order residuals.

#[path = "lanczos_gpu.rs"]
mod lanczos_gpu;
use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use smol_str::SmolStr;
use weyl_num::Rational;

use crate::dd::{Dd, Real};
use crate::micro::{Affine, Reduced, ReducedTerm, eval_poly};

/// Elements per unit of parallel work. Fixed, so that sums are grouped the same way for
/// any number of threads and results are bit-identical.
const CHUNK: usize = 1 << 14;

/// Below this many elements a loop runs on the calling thread for cheap `f64` ops.
const PAR_MIN: usize = 1 << 17;

/// Below this many elements a `Dd` loop runs on the calling thread.
const PAR_MIN_DD: usize = 4096;

#[derive(Copy, Clone)]
struct ErasedJob {
    ptr: *const (),
    call: unsafe fn(*const (), usize),
    n_tasks: usize,
}

// SAFETY: `ErasedJob` is only executed while the caller of `WorkPool::parallel_for` is
// blocked waiting for all workers to finish, and `F: Sync`.
unsafe impl Send for ErasedJob {}
unsafe impl Sync for ErasedJob {}

struct PoolShared {
    /// Lock-free job slot written by the caller before releasing `epoch` and read by workers
    /// after acquiring `epoch`.
    active_job: std::cell::UnsafeCell<Option<ErasedJob>>,
    sleep_lock: Mutex<u64>,
    wake: Condvar,
    epoch: AtomicU64,
    next_task: AtomicUsize,
    done_workers: AtomicUsize,
    worker_panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    done_lock: Mutex<()>,
    done_cvar: Condvar,
    num_bg: usize,
}

// SAFETY: `active_job` is written only under `WorkPool::run_lock` before `epoch.store(Release)`
// and read only by workers after `epoch.load(Acquire)` and before `done_workers.fetch_add(AcqRel)`.
unsafe impl Sync for PoolShared {}

/// Persistent worker pool with lock-free atomic job handoff for sub-millisecond kernels.
struct WorkPool {
    run_lock: Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
}

impl WorkPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<WorkPool> = OnceLock::new();
        POOL.get_or_init(|| {
            // Cap at 8 threads to avoid AVX-512 hyperthread port contention on 8-core CPUs.
            let total = std::thread::available_parallelism()
                .map_or(1, |w| w.get())
                .min(8);
            Self::with_num_bg(total.saturating_sub(1))
        })
    }

    fn with_num_bg(num_bg: usize) -> Self {
        let shared = std::sync::Arc::new(PoolShared {
            active_job: std::cell::UnsafeCell::new(None),
            sleep_lock: Mutex::new(0),
            wake: Condvar::new(),
            epoch: AtomicU64::new(0),
            next_task: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            worker_panic: Mutex::new(None),
            done_lock: Mutex::new(()),
            done_cvar: Condvar::new(),
            num_bg,
        });
        for _ in 0..num_bg {
            let s = std::sync::Arc::clone(&shared);
            std::thread::Builder::new()
                .name("weyl-ed-worker".into())
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let mut spins = 0u32;
                        let mut cur = s.epoch.load(Ordering::Acquire);
                        while cur == seen_gen && spins < 8192 {
                            std::hint::spin_loop();
                            spins += 1;
                            cur = s.epoch.load(Ordering::Acquire);
                        }
                        if cur == seen_gen {
                            let mut guard = s.sleep_lock.lock().unwrap();
                            while s.epoch.load(Ordering::Acquire) == seen_gen {
                                guard = s.wake.wait(guard).unwrap();
                            }
                            cur = s.epoch.load(Ordering::Acquire);
                        }
                        seen_gen = cur;
                        // SAFETY: `epoch.load(Acquire)` synchronizes with caller's write.
                        let job = unsafe { *s.active_job.get() };
                        if let Some(job) = job {
                            let outcome =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    loop {
                                        let idx = s.next_task.fetch_add(1, Ordering::Relaxed);
                                        if idx >= job.n_tasks {
                                            break;
                                        }
                                        // SAFETY: `job.ptr` stays valid until every worker has
                                        // finished, including when another worker panics.
                                        unsafe { (job.call)(job.ptr, idx) };
                                    }
                                }));
                            if let Err(payload) = outcome {
                                // Do not issue new work after a panic. Workers already in
                                // `job.call` are still joined before the caller returns.
                                s.next_task.store(job.n_tasks, Ordering::Relaxed);
                                let mut slot = s.worker_panic.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some(payload);
                                }
                            }
                        }
                        let finished = s.done_workers.fetch_add(1, Ordering::AcqRel) + 1;
                        if finished == s.num_bg {
                            let _g = s.done_lock.lock().unwrap();
                            s.done_cvar.notify_one();
                        }
                    }
                })
                .expect("spawn ED worker thread");
        }
        Self {
            run_lock: Mutex::new(()),
            shared,
        }
    }

    fn num_threads(&self) -> usize {
        self.shared.num_bg + 1
    }

    fn parallel_for<F: Fn(usize) + Sync>(&self, n_tasks: usize, f: &F) {
        if n_tasks <= 1 || self.shared.num_bg == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        unsafe fn trampoline<F: Fn(usize) + Sync>(ptr: *const (), idx: usize) {
            // SAFETY: `ptr` points to `f: &F` which stays alive until all workers finish.
            unsafe { (&*(ptr as *const F))(idx) };
        }
        let panic_payload = {
            let _run_guard = self.run_lock.lock().unwrap();
            let s = &self.shared;
            s.next_task.store(0, Ordering::Relaxed);
            s.done_workers.store(0, Ordering::Relaxed);
            let next_gen = s.epoch.load(Ordering::Relaxed) + 1;
            // SAFETY: no worker is running (previous `parallel_for` waited for `done_workers == num_bg`).
            unsafe {
                *s.active_job.get() = Some(ErasedJob {
                    ptr: (f as *const F).cast(),
                    call: trampoline::<F>,
                    n_tasks,
                });
            }
            // Release `active_job` to spinning workers immediately without locking first.
            s.epoch.store(next_gen, Ordering::Release);
            {
                let mut guard = s.sleep_lock.lock().unwrap();
                *guard = next_gen;
                s.wake.notify_all();
            }
            // Calling thread participates as worker 0. A panic is caught so the raw
            // closure and output pointers cannot outlive this stack frame while workers run.
            let caller_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loop {
                    let idx = s.next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_tasks {
                        break;
                    }
                    f(idx);
                }
            }))
            .err();
            if caller_panic.is_some() {
                s.next_task.store(n_tasks, Ordering::Relaxed);
            }
            let mut spins = 0u32;
            while s.done_workers.load(Ordering::Acquire) < s.num_bg {
                if spins < 8192 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    let mut g = s.done_lock.lock().unwrap();
                    while s.done_workers.load(Ordering::Acquire) < s.num_bg {
                        g = s.done_cvar.wait(g).unwrap();
                    }
                }
            }
            // SAFETY: all workers finished (`done_workers == num_bg`), including after panics.
            unsafe { *s.active_job.get() = None };
            let worker_panic = s.worker_panic.lock().unwrap().take();
            caller_panic.or(worker_panic)
        };
        // `_run_guard` has been released normally, so propagating the panic does not
        // poison the pool against subsequent independent calls.
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
    }
}

fn workers_for(len: usize) -> usize {
    if len < PAR_MIN {
        return 1;
    }
    WorkPool::global()
        .num_threads()
        .min(len.div_ceil(CHUNK))
        .max(1)
}

/// Run `f` on every chunk index `0..n` and return the results in chunk order. `len` is the
/// number of elements behind the chunks and decides whether threads are worth starting.
fn par_map<T: Send + Sync>(n: usize, len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if workers_for(len) <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    pooled_map(n, f)
}

/// Each result has one writer; collecting by chunk index preserves reduction order.
fn pooled_map<T: Send + Sync>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let slots: Vec<_> = (0..n).map(|_| OnceLock::new()).collect();
    WorkPool::global().parallel_for(n, &|i| {
        slots[i].get_or_init(|| f(i));
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().expect("completed chunk"))
        .collect()
}

/// Overwrite `out[i] = f(i, out[i])` for every `i`, in place.
fn par_update<T: Send>(out: &mut [T], f: impl Fn(usize, &T) -> T + Sync) {
    let workers = workers_for(out.len());
    if workers <= 1 {
        for (i, x) in out.iter_mut().enumerate() {
            *x = f(i, x);
        }
        return;
    }
    let piece = out.len().div_ceil(workers);
    let f = &f;
    std::thread::scope(|scope| {
        for (k, part) in out.chunks_mut(piece).enumerate() {
            scope.spawn(move || {
                for (i, x) in part.iter_mut().enumerate() {
                    *x = f(k * piece + i, x);
                }
            });
        }
    });
}

/// A new vector with `out[i] = f(i)`.
fn par_fill<T: Send + Copy>(len: usize, zero: T, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![zero; len];
    par_update(&mut out, |i, _| f(i));
    out
}

#[inline(always)]
fn dot_slice_impl<R: Real>(a: &[R], b: &[R]) -> R {
    a.iter().zip(b).fold(R::ZERO, |acc, (&x, &y)| acc + x * y)
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn dot_slice_fma<R: Real>(a: &[R], b: &[R]) -> R {
    dot_slice_impl(a, b)
}

#[inline]
fn dot_slice<R: Real>(a: &[R], b: &[R]) -> R {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified FMA support.
        return unsafe { dot_slice_fma(a, b) };
    }
    dot_slice_impl(a, b)
}

fn dot<R: Real>(a: &[R], b: &[R]) -> R {
    let chunks = a.len().div_ceil(CHUNK);
    let part = |c: usize| {
        let start = c * CHUNK;
        let end = (start + CHUNK).min(a.len());
        dot_slice(&a[start..end], &b[start..end])
    };
    let sums = if R::BYTES > 8 && chunks > 1 {
        pooled_map(chunks, part)
    } else {
        par_map(chunks, a.len(), part)
    };
    sums.into_iter().fold(R::ZERO, |acc, x| acc + x)
}

#[inline(always)]
fn axpy_sub_slice_impl<R: Real>(w: &mut [R], c: R, b: &[R]) {
    for (x, &y) in w.iter_mut().zip(b) {
        *x = *x - c * y;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn axpy_sub_slice_fma<R: Real>(w: &mut [R], c: R, b: &[R]) {
    axpy_sub_slice_impl(w, c, b);
}

#[inline]
fn axpy_sub_slice<R: Real>(w: &mut [R], c: R, b: &[R]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified FMA support.
        return unsafe { axpy_sub_slice_fma(w, c, b) };
    }
    axpy_sub_slice_impl(w, c, b);
}

/// `w ← w − c · b`.
fn axpy_sub<R: Real>(w: &mut [R], c: R, b: &[R]) {
    let parallel_min = if R::BYTES > 8 { PAR_MIN_DD } else { PAR_MIN };
    if w.len() < parallel_min || w.len() <= CHUNK {
        axpy_sub_slice(w, c, b);
        return;
    }
    let count = w.len();
    let output = SendMutPtr(w.as_mut_ptr());
    WorkPool::global().parallel_for(count.div_ceil(CHUNK), &|i| {
        let start = i * CHUNK;
        let end = (start + CHUNK).min(count);
        // SAFETY: each parallel task owns one disjoint chunk and all tasks
        // join before this borrow of w ends.
        let part = unsafe { std::slice::from_raw_parts_mut(output.get().add(start), end - start) };
        axpy_sub_slice(part, c, &b[start..end]);
    });
}

#[inline(always)]
fn scale_slice_impl<R: Real>(w: &mut [R], c: R) {
    for x in w.iter_mut() {
        *x = *x * c;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn scale_slice_fma<R: Real>(w: &mut [R], c: R) {
    scale_slice_impl(w, c);
}

#[inline]
fn scale_slice<R: Real>(w: &mut [R], c: R) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified FMA support.
        return unsafe { scale_slice_fma(w, c) };
    }
    scale_slice_impl(w, c);
}

fn group_flips<R: Real>(flips: &[(usize, R)]) -> Vec<(R, Vec<usize>)> {
    let mut groups: Vec<(R, Vec<usize>)> = Vec::new();
    for &(u, c) in flips {
        let c_dd = c.to_dd();
        if let Some((_, masks)) = groups.iter_mut().find(|(gc, _)| gc.to_dd() == c_dd) {
            masks.push(u);
        } else {
            groups.push((c, vec![u]));
        }
    }
    groups
}

// One reduction chunk needs no worker dispatch or temporary partial sums.
#[inline(always)]
fn reorthogonalize_one_chunk<R: Real>(w: &mut [R], basis: &[Vec<R>]) {
    for _ in 0..2 {
        for b in basis {
            let c = w.iter().zip(b).fold(R::ZERO, |sum, (&x, &y)| sum + x * y);
            for (x, &y) in w.iter_mut().zip(b) {
                *x = *x - c * y;
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn reorthogonalize_fma<R: Real>(w: &mut [R], basis: &[Vec<R>]) {
    reorthogonalize_one_chunk(w, basis);
}

fn reorthogonalize<R: Real>(w: &mut [R], basis: &[Vec<R>]) {
    if w.len() <= CHUNK {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the runtime check enables the FMA used by Dd's two-product.
            return unsafe { reorthogonalize_fma(w, basis) };
        }
        return reorthogonalize_one_chunk(w, basis);
    }
    for _ in 0..2 {
        for b in basis {
            let c = dot(w, b);
            axpy_sub(w, c, b);
        }
    }
}

fn parity64(m: u64) -> bool {
    m.count_ones() & 1 == 1
}

/// Which unperturbed eigenstate a sector is built around.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Reference {
    /// Every `H₀` term satisfied.
    Vacuum,
    /// Every `H₀` term satisfied except the one of this template anchored in cell `0`.
    Particle { template: SmolStr },
}

/// A sector of the reduced basis: fixed eigenvalues of all `Z̃`-type symmetries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sector {
    /// Number of free bits; the sector has `2^nf` basis states.
    pub nf: usize,
    /// Effective-qubit position of each free bit.
    free: Vec<u32>,
    /// One entry per symmetry: its pivot position, its free-bit mask, and its target bit.
    pivots: Vec<(u32, u64, bool)>,
    /// Eigenvalue of each symmetry generator in this sector, in the order found.
    pub symmetry_values: Vec<i8>,
    /// The symmetry generators as `Z̃` words on the effective qubits, in the same order.
    symmetries: Vec<u64>,
    /// Desired eigenvalue of every unperturbed term's effective word in the reference state:
    /// `(is_x_type, index into x_terms / z_terms, eigenvalue)`.
    reference: Vec<(bool, usize, i8)>,
}

/// Basis of the `𝔽₂` nullspace of `rows` in `n` columns, fully reduced so that each basis
/// vector has a pivot bit no other basis vector contains.
fn reduced_nullspace(rows: &[u64], n: usize) -> Vec<u64> {
    // Row-reduce the constraints.
    let mut ech: Vec<u64> = Vec::new();
    for &r in rows {
        let mut v = r;
        for &e in &ech {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
            }
        }
        if v == 0 {
            continue;
        }
        let p = 63 - v.leading_zeros();
        for e in &mut ech {
            if *e >> p & 1 == 1 {
                *e ^= v;
            }
        }
        ech.push(v);
        ech.sort_by_key(|e| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    let pivots: Vec<u32> = ech.iter().map(|e| 63 - e.leading_zeros()).collect();
    let mut basis: Vec<u64> = Vec::new();
    for free in 0..n as u32 {
        if pivots.contains(&free) {
            continue;
        }
        let mut z = 1u64 << free;
        for (e, &p) in ech.iter().zip(&pivots) {
            if e >> free & 1 == 1 {
                z |= 1u64 << p;
            }
        }
        basis.push(z);
    }
    // Reduce the basis itself: highest bit of each vector is its pivot.
    let mut out: Vec<u64> = Vec::new();
    for b in basis {
        let mut v = b;
        for &e in &out {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
            }
        }
        let p = 63 - v.leading_zeros();
        for e in &mut out {
            if *e >> p & 1 == 1 {
                *e ^= v;
            }
        }
        out.push(v);
        out.sort_by_key(|e| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    out
}

/// Solve `rows[i] · f = rhs[i]` over `𝔽₂` (free variables zero), or `None` if inconsistent.
fn solve_f2(rows: &[(u64, bool)]) -> Option<u64> {
    let mut ech: Vec<(u64, bool)> = Vec::new();
    for &(r, b) in rows {
        let (mut v, mut rhs) = (r, b);
        for &(e, eb) in &ech {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
                rhs ^= eb;
            }
        }
        if v == 0 {
            if rhs {
                return None;
            }
            continue;
        }
        let p = 63 - v.leading_zeros();
        for (e, eb) in &mut ech {
            if *e >> p & 1 == 1 {
                *e ^= v;
                *eb ^= rhs;
            }
        }
        ech.push((v, rhs));
        ech.sort_by_key(|(e, _)| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    // Fully reduced: with free variables zero each pivot variable equals its right side.
    Some(
        ech.iter()
            .filter(|(_, b)| *b)
            .fold(0u64, |acc, (e, _)| acc | 1u64 << (63 - e.leading_zeros())),
    )
}

impl Sector {
    /// The sector containing `reference`, given the sign of every coefficient at `at` (any
    /// point of the family; only the signs of the `H₀` coefficients are used).
    pub fn of(
        red: &Reduced,
        reference: &Reference,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        // Eigenvalue of each unperturbed term's effective word in the reference state.
        let particle = |t: &ReducedTerm| match reference {
            Reference::Vacuum => false,
            Reference::Particle { template } => t.template == *template && t.cell == 0,
        };
        let mut wanted: Vec<(bool, usize, i8)> = Vec::new();
        let mut found_particle = matches!(reference, Reference::Vacuum);
        for (is_x, terms) in [(true, &red.x_terms), (false, &red.z_terms)] {
            let mut first_row: Option<i32> = None;
            for (i, t) in terms.iter().enumerate().filter(|(_, t)| t.unperturbed) {
                let c = eval_poly(&t.coeff, at)?;
                if c.is_zero() {
                    return Err(format!("the coefficient of `{}` vanishes", t.template));
                }
                // Word eigenvalue of lowest energy, times the reduction sign.
                let mut e = if c < Rational::zero() { 1 } else { -1 } * t.sign;
                if particle(t) && first_row.is_none_or(|r| r == t.row) {
                    first_row = Some(t.row);
                    found_particle = true;
                    e = -e;
                }
                wanted.push((is_x, i, e));
            }
        }
        if !found_particle {
            return Err(format!(
                "{reference:?}: no unperturbed term of that name acts on the effective qubits"
            ));
        }

        let x_masks: Vec<u64> = red.x_terms.iter().map(|t| t.mask).collect();
        let symmetries = reduced_nullspace(&x_masks, red.n_eff);
        let pivot_of = |w: u64| 63 - w.leading_zeros();
        let pivot_bits: Vec<u32> = symmetries.iter().map(|&w| pivot_of(w)).collect();
        let free: Vec<u32> = (0..red.n_eff as u32)
            .filter(|p| !pivot_bits.contains(p))
            .collect();
        let compact = |mask: u64| -> u64 {
            free.iter()
                .enumerate()
                .fold(0u64, |acc, (i, &p)| acc | (mask >> p & 1) << i)
        };

        // Each symmetry must be a product of unperturbed Z-type terms; its value on the
        // reference state is then the product of their eigenvalues.
        let z_wanted: Vec<(u64, i8)> = wanted
            .iter()
            .filter(|(is_x, _, _)| !*is_x)
            .map(|&(_, i, e)| (red.z_terms[i].mask, e))
            .collect();
        let mut pivots = Vec::new();
        let mut symmetry_values = Vec::new();
        for &w in &symmetries {
            let value = product_value(&z_wanted, w).ok_or_else(|| {
                "a symmetry of the reduced Hamiltonian is not fixed by the unperturbed terms (degenerate reference state)".to_string()
            })?;
            symmetry_values.push(value);
            pivots.push((pivot_of(w), compact(w), value < 0));
        }
        Ok(Self {
            nf: free.len(),
            symmetries,
            free,
            pivots,
            symmetry_values,
            reference: wanted,
        })
    }

    pub fn dim(&self) -> usize {
        1usize << self.nf
    }

    /// The symmetry generators as `Z̃` words on the effective qubits, in the order of
    /// [`Sector::symmetry_values`].
    pub fn symmetries(&self) -> &[u64] {
        &self.symmetries
    }

    /// The unperturbed reference state as conditions: `(is_x_type, mask, eigenvalue)` for
    /// the effective word of every unperturbed term (`X̃^{mask}` or `Z̃^{mask}`), whose joint
    /// eigenstate with these eigenvalues is [`Sector::reference_state`].
    pub fn reference_conditions(&self, red: &Reduced) -> Vec<(bool, u64, i8)> {
        self.reference
            .iter()
            .map(|&(is_x, i, e)| {
                let mask = if is_x {
                    red.x_terms[i].mask
                } else {
                    red.z_terms[i].mask
                };
                (is_x, mask, e)
            })
            .collect()
    }

    /// The eigenvalue in this sector of the effective word `Z̃^{mask}`, if it is a product
    /// of the symmetry generators (otherwise it is not conserved and has none).
    pub fn z_value(&self, mask: u64) -> Option<i8> {
        let mut rest = mask;
        let mut value = 1i8;
        // Fully reduced generators: each pivot bit belongs to one generator only.
        for (&w, &v) in self.symmetries.iter().zip(&self.symmetry_values) {
            if rest >> (63 - w.leading_zeros()) & 1 == 1 {
                rest ^= w;
                value *= v;
            }
        }
        (rest == 0).then_some(value)
    }

    /// The symmetry generators as microscopic `Z`-type words (masks over the qubits of the
    /// cylinder), in the order of [`Sector::symmetry_values`]: the product of the
    /// effective `Z̃` words each generator is made of.
    pub fn symmetry_words(&self, red: &Reduced) -> Vec<u128> {
        self.symmetries
            .iter()
            .map(|&w| {
                (0..red.n_eff)
                    .filter(|a| w >> a & 1 == 1)
                    .fold(0u128, |acc, a| acc ^ red.z_eff[a])
            })
            .collect()
    }

    /// Free-bit mask of an `X̃`-type flip (it never moves a state out of the sector).
    fn flip(&self, mask: u64) -> u64 {
        self.free
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &p)| acc | (mask >> p & 1) << i)
    }

    /// A `Z̃`-type word as `(free-bit mask, constant)`: its sign on state `f` is
    /// `(−1)^{constant ⊕ |mask ∧ f|}`.
    fn sign_form(&self, mask: u64) -> (u64, bool) {
        let mut form = self.flip(mask);
        let mut constant = false;
        for &(p, w_free, target) in &self.pivots {
            if mask >> p & 1 == 1 {
                form ^= w_free;
                constant ^= target;
            }
        }
        (form, constant)
    }

    /// The full effective bit string of the state with free bits `f`.
    fn expand(&self, f: u64) -> u64 {
        let mut b = self
            .free
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &p)| acc | (f >> i & 1) << p);
        for &(p, w_free, target) in &self.pivots {
            if target ^ parity64(w_free & f) {
                b |= 1u64 << p;
            }
        }
        b
    }

    /// Translation by one cell as a permutation of the sector's states: `perm[f]` is where
    /// state `f` goes. `None` if the reduction is not translation covariant or translation
    /// leaves the sector.
    pub fn translation(&self, map: &Affine) -> Option<Vec<u32>> {
        if self.nf > 32 {
            return None;
        }
        let image = |f: u64| -> Option<u64> {
            let b = map.apply(self.expand(f));
            let g = self.flip(b);
            (self.expand(g) == b).then_some(g)
        };
        let constant = image(0)?;
        let columns: Option<Vec<u64>> = (0..self.nf)
            .map(|i| image(1 << i).map(|g| g ^ constant))
            .collect();
        let columns = columns?;
        let affine = Affine { columns, constant };
        Some(par_fill(self.dim(), 0u32, |f| {
            affine.apply(f as u64) as u32
        }))
    }

    /// The unperturbed eigenstate of this sector's reference: the basis state satisfying
    /// the `Z̃`-type conditions, projected onto the `X̃`-type ones, normalized.
    pub fn reference_state<R: Real>(&self, red: &Reduced) -> Result<Vec<R>, String> {
        let conditions: Vec<(u64, bool)> = self
            .reference
            .iter()
            .filter(|(is_x, _, _)| !*is_x)
            .map(|&(_, i, e)| {
                let (form, constant) = self.sign_form(red.z_terms[i].mask);
                (form, constant ^ (e < 0))
            })
            .collect();
        let f0 = solve_f2(&conditions).ok_or_else(|| {
            "the unperturbed Z-type terms cannot all be satisfied in this sector".to_string()
        })?;
        let mut v = vec![R::ZERO; self.dim()];
        v[f0 as usize] = R::ONE;
        for &(_, i, e) in self.reference.iter().filter(|(is_x, _, _)| *is_x) {
            let u = self.flip(red.x_terms[i].mask) as usize;
            let s = if e < 0 { -R::ONE } else { R::ONE };
            let prev = v;
            v = par_fill(prev.len(), R::ZERO, |f| prev[f] + s * prev[f ^ u]);
        }
        normalize(&mut v).ok_or_else(|| {
            "the unperturbed X-type terms cannot all be satisfied in this sector".to_string()
        })?;
        Ok(v)
    }
}

/// The value of `Z̃^w` on a state where each `(mask, eigenvalue)` word has that eigenvalue,
/// if `w` is a product of those words.
fn product_value(words: &[(u64, i8)], w: u64) -> Option<i8> {
    // Echelon form of the words, each row carrying the product of its eigenvalues.
    let mut ech: Vec<(u64, i8)> = Vec::new();
    let reduce = |ech: &[(u64, i8)], mut v: u64, mut e: i8| {
        for &(row, re) in ech {
            if v >> (63 - row.leading_zeros()) & 1 == 1 {
                v ^= row;
                e *= re;
            }
        }
        (v, e)
    };
    for &(mask, e) in words {
        let (v, e) = reduce(&ech, mask, e);
        if v == 0 {
            continue;
        }
        let p = 63 - v.leading_zeros();
        for (row, re) in &mut ech {
            if *row >> p & 1 == 1 {
                *row ^= v;
                *re *= e;
            }
        }
        ech.push((v, e));
        ech.sort_by_key(|(row, _)| std::cmp::Reverse(63 - row.leading_zeros()));
    }
    let (rest, value) = reduce(&ech, w, 1);
    (rest == 0).then_some(value)
}

/// Scale `v` to unit norm; `None` if it vanishes or has non-finite entries.
fn normalize<R: Real>(v: &mut [R]) -> Option<R> {
    let max_abs = v.iter().map(|x| x.to_f64().abs()).fold(0.0f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let s = R::from_f64(max_abs);
    scale(v, R::ONE / s);
    let unit_norm = dot(v, v).sqrt();
    if unit_norm.to_f64() == 0.0 || !unit_norm.to_f64().is_finite() {
        return None;
    }
    scale(v, R::ONE / unit_norm);
    Some(unit_norm * s)
}

fn scale<R: Real>(v: &mut [R], c: R) {
    let workers = workers_for(v.len());
    if workers <= 1 {
        scale_slice(v, c);
        return;
    }
    let piece = v.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for part in v.chunks_mut(piece) {
            scope.spawn(move || scale_slice(part, c));
        }
    });
}

/// A symmetric linear operator the Lanczos iteration can apply.
pub trait LinOp<R: Real>: Sync {
    fn dim(&self) -> usize;
    fn momentum_block(&self) -> Option<&BlockHamiltonian<'_, R>> {
        None
    }
    /// `H · v`.
    fn apply(&self, v: &[R]) -> Vec<R>;
}

/// The terms of a sector's Hamiltonian at one parameter point: a diagonal given by sign
/// forms on the free bits, and bit flips.
struct SectorTerms<R> {
    constant: R,
    /// `(mask, c)`: adds `c · (−1)^{|mask ∧ f|}` to the diagonal entry of state `f`.
    forms: Vec<(u64, R)>,
    /// `(mask, c)`: `c · |f ⊕ mask⟩⟨f|`, one entry per distinct nonzero mask.
    flips: Vec<(usize, R)>,
}

impl<R: Real> SectorTerms<R> {
    fn new(
        red: &Reduced,
        sector: &Sector,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let mut constant = Rational::zero();
        for (poly, eigen) in &red.conserved {
            constant = constant + eval_poly(poly, at)? * Rational::from_i64(i64::from(*eigen));
        }
        let mut forms: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in &red.z_terms {
            let (form, neg) = sector.sign_form(t.mask);
            let mut c = eval_poly(&t.coeff, at)? * Rational::from_i64(i64::from(t.sign));
            if neg {
                c = -c;
            }
            if form == 0 {
                constant = constant + c;
            } else {
                let slot = forms.entry(form).or_insert_with(Rational::zero);
                *slot = slot.clone() + c;
            }
        }
        let mut flips: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in &red.x_terms {
            let c = eval_poly(&t.coeff, at)? * Rational::from_i64(i64::from(t.sign));
            let mask = sector.flip(t.mask);
            if mask == 0 {
                // An X̃ word that is trivial in this sector is a constant.
                constant = constant + c;
            } else {
                let slot = flips.entry(mask).or_insert_with(Rational::zero);
                *slot = slot.clone() + c;
            }
        }
        let convert = |m: BTreeMap<u64, Rational>| -> Vec<(u64, R)> {
            m.into_iter()
                .filter(|(_, c)| !c.is_zero())
                .map(|(m, c)| (m, R::from_rational(&c)))
                .collect()
        };
        Ok(Self {
            constant: R::from_rational(&constant),
            forms: convert(forms),
            flips: convert(flips)
                .into_iter()
                .map(|(m, c)| (m as usize, c))
                .collect(),
        })
    }

    fn diagonal(&self, f: u64) -> R {
        self.forms.iter().fold(self.constant, |acc, &(m, c)| {
            if parity64(m & f) { acc - c } else { acc + c }
        })
    }
}

/// The Hamiltonian of a whole sector at one parameter point.
#[derive(Debug, Clone)]
pub struct SectorHamiltonian<R> {
    diag: Vec<R>,
    flips: Vec<(usize, R)>,
}

impl<R: Real> SectorHamiltonian<R> {
    pub fn new(
        red: &Reduced,
        sector: &Sector,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let terms = SectorTerms::<R>::new(red, sector, at)?;
        let diag = par_fill(sector.dim(), R::ZERO, |f| terms.diagonal(f as u64));
        Ok(Self {
            diag,
            flips: terms.flips,
        })
    }
}

#[inline(always)]
fn sector_apply_slice_impl<R: Real>(
    out: &mut [R],
    start: usize,
    diag: &[R],
    flip_groups: &[(R, Vec<usize>)],
    v: &[R],
) {
    for (local, slot) in out.iter_mut().enumerate() {
        let f = start + local;
        let mut acc = diag[f] * v[f];
        for (c, masks) in flip_groups {
            let mut sum = R::ZERO;
            for &u in masks {
                sum = sum + v[f ^ u];
            }
            acc = acc + *c * sum;
        }
        *slot = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn sector_apply_slice_fma<R: Real>(
    out: &mut [R],
    start: usize,
    diag: &[R],
    flip_groups: &[(R, Vec<usize>)],
    v: &[R],
) {
    sector_apply_slice_impl(out, start, diag, flip_groups, v);
}

fn sector_apply_slice<R: Real>(
    out: &mut [R],
    start: usize,
    diag: &[R],
    flip_groups: &[(R, Vec<usize>)],
    v: &[R],
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified FMA support.
        return unsafe { sector_apply_slice_fma(out, start, diag, flip_groups, v) };
    }
    sector_apply_slice_impl(out, start, diag, flip_groups, v);
}

impl<R: Real> LinOp<R> for SectorHamiltonian<R> {
    fn dim(&self) -> usize {
        self.diag.len()
    }

    /// `H · v`.
    ///
    /// # Panics
    /// If `v.len()` differs from `self.dim()`.
    fn apply(&self, v: &[R]) -> Vec<R> {
        assert_eq!(v.len(), self.dim(), "input length");
        let groups = group_flips(&self.flips);
        let mut out = vec![R::ZERO; v.len()];
        let workers = workers_for(v.len());
        if workers <= 1 {
            sector_apply_slice(&mut out, 0, &self.diag, &groups, v);
            return out;
        }
        let piece = v.len().div_ceil(workers);
        std::thread::scope(|scope| {
            for (k, part) in out.chunks_mut(piece).enumerate() {
                let diag = &self.diag;
                let groups = &groups;
                scope.spawn(move || sector_apply_slice(part, k * piece, diag, groups, v));
            }
        });
        out
    }
}

/// A momentum the solver resolves exactly in real arithmetic.
#[derive(Debug, Copy, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Momentum {
    Zero,
    Pi,
}

/// The projector onto momentum `0` or `π` of a sector.
#[derive(Debug, Clone)]
pub struct MomentumProjector {
    perm: Vec<u32>,
    period: usize,
    momentum: Momentum,
}

impl MomentumProjector {
    /// `perm` is translation by one cell and `period` the number of cells.
    pub fn new(perm: Vec<u32>, period: usize, momentum: Momentum) -> Result<Self, String> {
        if period == 0 {
            return Err("translation period must be positive".to_string());
        }
        if momentum == Momentum::Pi && period % 2 == 1 {
            return Err(format!(
                "momentum π does not exist on a ring of {period} cells"
            ));
        }
        let dim = perm.len();
        let mut hit = vec![false; dim];
        for &target in &perm {
            let t = target as usize;
            if t >= dim || hit[t] {
                return Err("translation of the sector is not a valid permutation".to_string());
            }
            hit[t] = true;
        }
        // T^period must be the identity.
        let ok = par_map(perm.len().div_ceil(CHUNK), perm.len(), |c| {
            let start = c * CHUNK;
            (start..(start + CHUNK).min(perm.len())).all(|f| {
                let mut g = f;
                for _ in 0..period {
                    g = perm[g] as usize;
                }
                g == f
            })
        })
        .into_iter()
        .all(|b| b);
        if !ok {
            return Err("translation of the sector does not close after one turn".to_string());
        }
        Ok(Self {
            perm,
            period,
            momentum,
        })
    }

    /// `(1/L) Σ_j e^{−ikj} T^j v`.
    ///
    /// # Panics
    /// If `v.len()` differs from the sector dimension.
    pub fn apply<R: Real>(&self, v: &[R]) -> Vec<R> {
        assert_eq!(v.len(), self.perm.len(), "input length");
        // inverse[g] = f with perm[f] = g, so (T w)[g] = w[inverse[g]].
        let mut inverse = vec![0u32; self.perm.len()];
        for (f, &g) in self.perm.iter().enumerate() {
            inverse[g as usize] = f as u32;
        }
        let mut acc = v.to_vec();
        let mut cur = v.to_vec();
        for j in 1..self.period {
            let prev = cur;
            cur = par_fill(prev.len(), R::ZERO, |g| prev[inverse[g] as usize]);
            let minus = self.momentum == Momentum::Pi && j % 2 == 1;
            par_update(
                &mut acc,
                |i, a| if minus { *a - cur[i] } else { *a + cur[i] },
            );
        }
        let inv = R::ONE / R::from_f64(self.period as f64);
        scale(&mut acc, inv);
        acc
    }
}

/// The translation orbits of a sector that carry momentum `0` or `π`, as an orthonormal
/// basis: orbit `r` of length `N_r` contributes `|r_k⟩ = N_r^{-1/2} Σ_{j<N_r} χ^j T^j |r⟩`
/// with `χ = e^{ik} = ±1`, provided `χ^{N_r} = 1`.
///
/// Working in this basis divides the dimension by about the ring length, which is what
/// makes reorthogonalized double-double Lanczos affordable at `L = 12`.
#[derive(Debug, Clone)]
pub struct MomentumBasis {
    gpu_basis: OnceLock<Option<(wgpu::Buffer, wgpu::Buffer)>>,
    momentum: Momentum,
    /// The smallest state of each compatible orbit.
    reps: Vec<u32>,
    /// Orbit length of each basis vector.
    lengths: Vec<u8>,
    /// For every sector state: its basis vector in bits `0..31` (with bit 31 set iff
    /// `momentum == Momentum::Pi` and an odd number of translations takes the orbit's
    /// representative to it), or `NONE` if its orbit has no weight.
    index: Vec<u32>,
}

const NONE: u32 = u32::MAX;
const ODD_BIT: u32 = 1u32 << 31;
const INDEX_MASK: u32 = !ODD_BIT;

impl MomentumBasis {
    /// `perm` is translation by one cell and `period` the number of cells.
    pub fn new(perm: &[u32], period: usize, momentum: Momentum) -> Result<Self, String> {
        if period == 0 {
            return Err("translation period must be positive".to_string());
        }
        if momentum == Momentum::Pi && period % 2 == 1 {
            return Err(format!(
                "momentum π does not exist on a ring of {period} cells"
            ));
        }
        if period > 255 {
            return Err(format!(
                "a ring of {period} cells exceeds the 255 the orbit table holds"
            ));
        }
        let dim = perm.len();
        let mut hit = vec![false; dim];
        for &target in perm {
            let t = target as usize;
            if t >= dim || hit[t] {
                return Err("translation of the sector is not a valid permutation".to_string());
            }
            hit[t] = true;
        }
        let mut index = vec![NONE; dim];
        let mut seen = vec![false; dim];
        let (mut reps, mut lengths) = (Vec::new(), Vec::new());
        // Ascending scan: the first unseen state of an orbit is its smallest.
        for f in 0..dim {
            if seen[f] {
                continue;
            }
            let mut length = 0usize;
            let mut g = f;
            loop {
                seen[g] = true;
                length += 1;
                g = perm[g] as usize;
                if g == f {
                    break;
                }
                if seen[g] || length > period {
                    return Err(
                        "translation of the sector is not a permutation of period L".to_string()
                    );
                }
            }
            if !period.is_multiple_of(length) {
                return Err("an orbit length does not divide the ring length".to_string());
            }
            if momentum == Momentum::Pi && length % 2 == 1 {
                continue;
            }
            let id = reps.len() as u32;
            let mut g = f;
            for j in 0..length {
                let sign_bit = if momentum == Momentum::Pi && j % 2 == 1 {
                    ODD_BIT
                } else {
                    0
                };
                index[g] = id | sign_bit;
                g = perm[g] as usize;
            }
            reps.push(f as u32);
            lengths.push(length as u8);
        }
        Ok(Self {
            gpu_basis: Default::default(),
            momentum,
            reps,
            lengths,
            index,
        })
    }

    pub fn dim(&self) -> usize {
        self.reps.len()
    }

    /// The components `⟨r_k|v⟩` of a vector of the whole sector.
    ///
    /// # Panics
    /// If `v.len()` differs from the whole-sector dimension.
    pub fn project<R: Real>(&self, v: &[R]) -> Vec<R> {
        assert_eq!(v.len(), self.index.len(), "input length");
        let mut out = vec![R::ZERO; self.dim()];
        if self.momentum == Momentum::Zero {
            for (f, &x) in v.iter().enumerate() {
                let id = self.index[f];
                if id != NONE {
                    let slot = &mut out[id as usize];
                    *slot = *slot + x;
                }
            }
        } else {
            for (f, &x) in v.iter().enumerate() {
                let entry = self.index[f];
                if entry != NONE {
                    let slot = &mut out[(entry & INDEX_MASK) as usize];
                    *slot = if (entry & ODD_BIT) != 0 {
                        *slot - x
                    } else {
                        *slot + x
                    };
                }
            }
        }
        let mut inv_sqrt_lut = [R::ZERO; 256];
        for &len in &self.lengths {
            let idx = len as usize;
            if inv_sqrt_lut[idx].to_f64() == 0.0 {
                inv_sqrt_lut[idx] = R::ONE / R::from_f64(f64::from(len)).sqrt();
            }
        }
        par_update(&mut out, |i, x| *x * inv_sqrt_lut[self.lengths[i] as usize]);
        out
    }
}

/// The Hamiltonian of one momentum block of a sector at one parameter point.
pub struct BlockHamiltonian<'a, R> {
    device_matrix: OnceLock<Option<lanczos_gpu::Matrix>>,
    standalone: OnceLock<Option<Mutex<lanczos_gpu::Krylov>>>,
    basis: &'a MomentumBasis,
    diag: Vec<R>,
    /// Off-diagonal flips grouped by equal coefficient `c`.
    flip_groups: Vec<(R, Vec<usize>)>,
    /// Maximum orbit length in this basis (for 99%+ of states, `lengths[i] == max_len`).
    max_len: u8,
    /// `√(N_r / max_len)` and `√(max_len / N_r)` indexed by orbit length `0..256`.
    rel_root_lut: [R; 256],
    rel_inv_root_lut: [R; 256],
}

impl<'a, R: Real> BlockHamiltonian<'a, R> {
    pub fn new(
        red: &Reduced,
        sector: &Sector,
        basis: &'a MomentumBasis,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let terms = SectorTerms::<R>::new(red, sector, at)?;
        let diag = par_fill(basis.dim(), R::ZERO, |i| {
            terms.diagonal(u64::from(basis.reps[i]))
        });
        let max_len = basis.lengths.iter().copied().max().unwrap_or(1);
        let mut rel_root_lut = [R::ONE; 256];
        let mut rel_inv_root_lut = [R::ONE; 256];
        let max_f = R::from_f64(f64::from(max_len));
        let mut seen_len = [false; 256];
        seen_len[max_len as usize] = true;
        for &len in &basis.lengths {
            let idx = len as usize;
            if !seen_len[idx] {
                seen_len[idx] = true;
                let r = (R::from_f64(f64::from(len)) / max_f).sqrt();
                rel_root_lut[idx] = r;
                rel_inv_root_lut[idx] = R::ONE / r;
            }
        }
        let flip_groups = group_flips(&terms.flips);
        Ok(Self {
            device_matrix: Default::default(),
            standalone: Default::default(),
            basis,
            diag,
            flip_groups,
            max_len,
            rel_root_lut,
            rel_inv_root_lut,
        })
    }
}

#[derive(Copy, Clone)]
struct BlockApply<'a, R, V> {
    b: &'a MomentumBasis,
    diag: &'a [R],
    flip_groups: &'a [(R, Vec<usize>)],
    max_len: u8,
    rel_root_lut: &'a [R; 256],
    v: &'a [R],
    v_scaled: V,
}

#[inline(always)]
fn block_apply_zero_impl<R: Real>(out: &mut [R], start: usize, ctx: BlockApply<'_, R, &[R]>) {
    let b = ctx.b;
    let diag = ctx.diag;
    let flip_groups = ctx.flip_groups;
    let max_len = ctx.max_len;
    let rel_root_lut = ctx.rel_root_lut;
    let v = ctx.v;
    let v_scaled = ctx.v_scaled;
    let reps = &b.reps;
    let index = &b.index;
    let lengths = &b.lengths;
    for (local, slot) in out.iter_mut().enumerate() {
        let i = start + local;
        let s = reps[i] as usize;
        let mut off = R::ZERO;
        for (c, masks) in flip_groups {
            let mut sum = R::ZERO;
            for &u in masks {
                let j = index[s ^ u];
                if j != NONE {
                    sum = sum + v_scaled[j as usize];
                }
            }
            off = off + *c * sum;
        }
        let len_i = lengths[i];
        if len_i != max_len {
            off = off * rel_root_lut[len_i as usize];
        }
        *slot = diag[i] * v[i] + off;
    }
}

#[inline(always)]
fn block_apply_pi_impl<R: Real>(out: &mut [R], start: usize, ctx: BlockApply<'_, R, &[R]>) {
    let b = ctx.b;
    let diag = ctx.diag;
    let flip_groups = ctx.flip_groups;
    let max_len = ctx.max_len;
    let rel_root_lut = ctx.rel_root_lut;
    let v = ctx.v;
    let v_scaled = ctx.v_scaled;
    let reps = &b.reps;
    let index = &b.index;
    let lengths = &b.lengths;
    for (local, slot) in out.iter_mut().enumerate() {
        let i = start + local;
        let s = reps[i] as usize;
        let mut off = R::ZERO;
        for (c, masks) in flip_groups {
            let mut sum = R::ZERO;
            for &u in masks {
                let entry = index[s ^ u];
                if entry != NONE {
                    let x = v_scaled[(entry & INDEX_MASK) as usize];
                    sum = if (entry & ODD_BIT) != 0 {
                        sum - x
                    } else {
                        sum + x
                    };
                }
            }
            off = off + *c * sum;
        }
        let len_i = lengths[i];
        if len_i != max_len {
            off = off * rel_root_lut[len_i as usize];
        }
        *slot = diag[i] * v[i] + off;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn block_apply_zero_fma<R: Real>(out: &mut [R], start: usize, ctx: BlockApply<'_, R, &[R]>) {
    block_apply_zero_impl(out, start, ctx);
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn block_apply_pi_fma<R: Real>(out: &mut [R], start: usize, ctx: BlockApply<'_, R, &[R]>) {
    block_apply_pi_impl(out, start, ctx);
}

#[inline(always)]
fn prescale_v_impl<R: Real>(
    out: &mut [R],
    v: &[R],
    lengths: &[u8],
    max_len: u8,
    rel_inv_root_lut: &[R; 256],
) {
    for ((dst, &val), &len) in out.iter_mut().zip(v).zip(lengths) {
        *dst = if len == max_len {
            val
        } else {
            val * rel_inv_root_lut[len as usize]
        };
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "fma")]
unsafe fn prescale_v_fma<R: Real>(
    out: &mut [R],
    v: &[R],
    lengths: &[u8],
    max_len: u8,
    rel_inv_root_lut: &[R; 256],
) {
    prescale_v_impl(out, v, lengths, max_len, rel_inv_root_lut);
}

#[cfg(target_arch = "x86_64")]
mod avx512_dd {
    use super::{BlockApply, Dd, INDEX_MASK, NONE, ODD_BIT};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn two_sum(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        let s = _mm512_add_pd(a, b);
        let bb = _mm512_sub_pd(s, a);
        let e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, bb)), _mm512_sub_pd(b, bb));
        (s, e)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn quick_two_sum(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        let s = _mm512_add_pd(a, b);
        let e = _mm512_sub_pd(b, _mm512_sub_pd(s, a));
        (s, e)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn dd_add(
        a_hi: __m512d,
        a_lo: __m512d,
        b_hi: __m512d,
        b_lo: __m512d,
    ) -> (__m512d, __m512d) {
        unsafe {
            let (s1, s2) = two_sum(a_hi, b_hi);
            let (t1, t2) = two_sum(a_lo, b_lo);
            let (s1, s2) = quick_two_sum(s1, _mm512_add_pd(s2, t1));
            quick_two_sum(s1, _mm512_add_pd(s2, t2))
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn dd_mul(
        a_hi: __m512d,
        a_lo: __m512d,
        b_hi: __m512d,
        b_lo: __m512d,
    ) -> (__m512d, __m512d) {
        unsafe {
            let p1 = _mm512_mul_pd(a_hi, b_hi);
            let p2 = _mm512_fmsub_pd(a_hi, b_hi, p1);
            let cross = _mm512_add_pd(_mm512_mul_pd(a_hi, b_lo), _mm512_mul_pd(a_lo, b_hi));
            quick_two_sum(p1, _mm512_add_pd(p2, cross))
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn load_8_dd(ptr: *const Dd) -> (__m512d, __m512d) {
        unsafe {
            let fptr = ptr as *const f64;
            // 8 Dd = 16 f64 = two __m512d vectors: [hi0,lo0,hi1,lo1,hi2,lo2,hi3,lo3] and [hi4..lo7].
            let v0 = _mm512_loadu_pd(fptr);
            let v1 = _mm512_loadu_pd(fptr.add(8));
            let idx_hi = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_lo = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            (
                _mm512_permutex2var_pd(v0, idx_hi, v1),
                _mm512_permutex2var_pd(v0, idx_lo, v1),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn store_8_dd(ptr: *mut Dd, hi: __m512d, lo: __m512d) {
        unsafe {
            let fptr = ptr as *mut f64;
            let idx0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let idx1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
            _mm512_storeu_pd(fptr, _mm512_permutex2var_pd(hi, idx0, lo));
            _mm512_storeu_pd(fptr.add(8), _mm512_permutex2var_pd(hi, idx1, lo));
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    pub(super) unsafe fn prescale_soa(
        v: &[Dd],
        lengths: &[u8],
        max_len: u8,
        rel_inv_root_lut: &[Dd; 256],
        v_hi: *mut f64,
        v_lo: *mut f64,
    ) {
        unsafe {
            let n = v.len();
            let full = n & !7;
            let mut i = 0usize;
            while i < full {
                let (mut hi, mut lo) = load_8_dd(v.as_ptr().add(i));
                if lengths[i..i + 8].iter().any(|&l| l != max_len) {
                    let r_hi = _mm512_setr_pd(
                        rel_inv_root_lut[lengths[i] as usize].hi,
                        rel_inv_root_lut[lengths[i + 1] as usize].hi,
                        rel_inv_root_lut[lengths[i + 2] as usize].hi,
                        rel_inv_root_lut[lengths[i + 3] as usize].hi,
                        rel_inv_root_lut[lengths[i + 4] as usize].hi,
                        rel_inv_root_lut[lengths[i + 5] as usize].hi,
                        rel_inv_root_lut[lengths[i + 6] as usize].hi,
                        rel_inv_root_lut[lengths[i + 7] as usize].hi,
                    );
                    let r_lo = _mm512_setr_pd(
                        rel_inv_root_lut[lengths[i] as usize].lo,
                        rel_inv_root_lut[lengths[i + 1] as usize].lo,
                        rel_inv_root_lut[lengths[i + 2] as usize].lo,
                        rel_inv_root_lut[lengths[i + 3] as usize].lo,
                        rel_inv_root_lut[lengths[i + 4] as usize].lo,
                        rel_inv_root_lut[lengths[i + 5] as usize].lo,
                        rel_inv_root_lut[lengths[i + 6] as usize].lo,
                        rel_inv_root_lut[lengths[i + 7] as usize].lo,
                    );
                    (hi, lo) = dd_mul(hi, lo, r_hi, r_lo);
                }
                _mm512_storeu_pd(v_hi.add(i), hi);
                _mm512_storeu_pd(v_lo.add(i), lo);
                i += 8;
            }
            while i < n {
                let len = lengths[i];
                let d = if len == max_len {
                    v[i]
                } else {
                    v[i] * rel_inv_root_lut[len as usize]
                };
                *v_hi.add(i) = d.hi;
                *v_lo.add(i) = d.lo;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    pub(super) unsafe fn block_apply_zero(
        out: &mut [Dd],
        start: usize,
        ctx: BlockApply<'_, Dd, (&[f64], &[f64])>,
    ) {
        unsafe {
            let b = ctx.b;
            let diag = ctx.diag;
            let flip_groups = ctx.flip_groups;
            let max_len = ctx.max_len;
            let rel_root_lut = ctx.rel_root_lut;
            let v = ctx.v;
            let (v_hi, v_lo) = ctx.v_scaled;
            let reps = b.reps.as_ptr();
            let index = b.index.as_ptr();
            let lengths = &b.lengths;
            let v_hi_ptr = v_hi.as_ptr();
            let v_lo_ptr = v_lo.as_ptr();
            let zero = _mm512_setzero_pd();
            let none_v = _mm256_set1_epi32(NONE as i32);

            let full = out.len() & !7;
            let mut local = 0usize;
            while local < full {
                let i = start + local;
                let s0 = *reps.add(i) as usize;
                let s1 = *reps.add(i + 1) as usize;
                let s2 = *reps.add(i + 2) as usize;
                let s3 = *reps.add(i + 3) as usize;
                let s4 = *reps.add(i + 4) as usize;
                let s5 = *reps.add(i + 5) as usize;
                let s6 = *reps.add(i + 6) as usize;
                let s7 = *reps.add(i + 7) as usize;

                let mut off_hi = zero;
                let mut off_lo = zero;
                if local + 8 < full {
                    let ni = i + 8;
                    let ns0 = *reps.add(ni) as usize;
                    let ns1 = *reps.add(ni + 1) as usize;
                    let ns2 = *reps.add(ni + 2) as usize;
                    let ns3 = *reps.add(ni + 3) as usize;
                    let ns4 = *reps.add(ni + 4) as usize;
                    let ns5 = *reps.add(ni + 5) as usize;
                    let ns6 = *reps.add(ni + 6) as usize;
                    let ns7 = *reps.add(ni + 7) as usize;
                    if let Some((_, first_masks)) = flip_groups.first()
                        && let Some(&u0) = first_masks.first()
                    {
                        _mm_prefetch(index.add(ns0 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns1 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns2 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns3 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns4 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns5 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns6 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns7 ^ u0).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                for (c, masks) in flip_groups {
                    let mut sum_hi = zero;
                    let mut sum_lo = zero;
                    for &u in masks {
                        let j0 = *index.add(s0 ^ u) as i32;
                        let j1 = *index.add(s1 ^ u) as i32;
                        let j2 = *index.add(s2 ^ u) as i32;
                        let j3 = *index.add(s3 ^ u) as i32;
                        let j4 = *index.add(s4 ^ u) as i32;
                        let j5 = *index.add(s5 ^ u) as i32;
                        let j6 = *index.add(s6 ^ u) as i32;
                        let j7 = *index.add(s7 ^ u) as i32;
                        let jv = _mm256_setr_epi32(j0, j1, j2, j3, j4, j5, j6, j7);
                        let mask = _mm256_cmpneq_epi32_mask(jv, none_v);
                        if mask == 0 {
                            continue;
                        }
                        let x_hi = _mm512_mask_i32gather_pd::<8>(zero, mask, jv, v_hi_ptr.cast());
                        let x_lo = _mm512_mask_i32gather_pd::<8>(zero, mask, jv, v_lo_ptr.cast());
                        (sum_hi, sum_lo) = dd_add(sum_hi, sum_lo, x_hi, x_lo);
                    }
                    let c_hi = _mm512_set1_pd(c.hi);
                    let c_lo = _mm512_set1_pd(c.lo);
                    let (p_hi, p_lo) = dd_mul(sum_hi, sum_lo, c_hi, c_lo);
                    (off_hi, off_lo) = dd_add(off_hi, off_lo, p_hi, p_lo);
                }

                if lengths[i..i + 8].iter().any(|&l| l != max_len) {
                    let r_hi = _mm512_setr_pd(
                        rel_root_lut[lengths[i] as usize].hi,
                        rel_root_lut[lengths[i + 1] as usize].hi,
                        rel_root_lut[lengths[i + 2] as usize].hi,
                        rel_root_lut[lengths[i + 3] as usize].hi,
                        rel_root_lut[lengths[i + 4] as usize].hi,
                        rel_root_lut[lengths[i + 5] as usize].hi,
                        rel_root_lut[lengths[i + 6] as usize].hi,
                        rel_root_lut[lengths[i + 7] as usize].hi,
                    );
                    let r_lo = _mm512_setr_pd(
                        rel_root_lut[lengths[i] as usize].lo,
                        rel_root_lut[lengths[i + 1] as usize].lo,
                        rel_root_lut[lengths[i + 2] as usize].lo,
                        rel_root_lut[lengths[i + 3] as usize].lo,
                        rel_root_lut[lengths[i + 4] as usize].lo,
                        rel_root_lut[lengths[i + 5] as usize].lo,
                        rel_root_lut[lengths[i + 6] as usize].lo,
                        rel_root_lut[lengths[i + 7] as usize].lo,
                    );
                    (off_hi, off_lo) = dd_mul(off_hi, off_lo, r_hi, r_lo);
                }

                let (d_hi, d_lo) = load_8_dd(diag.as_ptr().add(i));
                let (vi_hi, vi_lo) = load_8_dd(v.as_ptr().add(i));
                let (dv_hi, dv_lo) = dd_mul(d_hi, d_lo, vi_hi, vi_lo);
                let (res_hi, res_lo) = dd_add(dv_hi, dv_lo, off_hi, off_lo);
                store_8_dd(out.as_mut_ptr().add(local), res_hi, res_lo);
                local += 8;
            }

            // Scalar tail (< 8 elements).
            for (local, slot) in out.iter_mut().enumerate().skip(full) {
                let i = start + local;
                let s = b.reps[i] as usize;
                let mut off = Dd::ZERO;
                for (c, masks) in flip_groups {
                    let mut sum = Dd::ZERO;
                    for &u in masks {
                        let j = b.index[s ^ u];
                        if j != NONE {
                            let ju = j as usize;
                            sum = sum
                                + Dd {
                                    hi: v_hi[ju],
                                    lo: v_lo[ju],
                                };
                        }
                    }
                    off = off + *c * sum;
                }
                let len_i = lengths[i];
                if len_i != max_len {
                    off = off * rel_root_lut[len_i as usize];
                }
                *slot = diag[i] * v[i] + off;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    pub(super) unsafe fn block_apply_pi(
        out: &mut [Dd],
        start: usize,
        ctx: BlockApply<'_, Dd, (&[f64], &[f64])>,
    ) {
        unsafe {
            let b = ctx.b;
            let diag = ctx.diag;
            let flip_groups = ctx.flip_groups;
            let max_len = ctx.max_len;
            let rel_root_lut = ctx.rel_root_lut;
            let v = ctx.v;
            let (v_hi, v_lo) = ctx.v_scaled;
            let reps = b.reps.as_ptr();
            let index = b.index.as_ptr();
            let lengths = &b.lengths;
            let v_hi_ptr = v_hi.as_ptr();
            let v_lo_ptr = v_lo.as_ptr();
            let zero = _mm512_setzero_pd();
            let neg_zero = _mm512_set1_pd(-0.0);
            let none_v = _mm256_set1_epi32(NONE as i32);
            let odd_v = _mm256_set1_epi32(ODD_BIT as i32);
            let idx_mask_v = _mm256_set1_epi32(INDEX_MASK as i32);

            let full = out.len() & !7;
            let mut local = 0usize;
            while local < full {
                let i = start + local;
                let s0 = *reps.add(i) as usize;
                let s1 = *reps.add(i + 1) as usize;
                let s2 = *reps.add(i + 2) as usize;
                let s3 = *reps.add(i + 3) as usize;
                let s4 = *reps.add(i + 4) as usize;
                let s5 = *reps.add(i + 5) as usize;
                let s6 = *reps.add(i + 6) as usize;
                let s7 = *reps.add(i + 7) as usize;

                let mut off_hi = zero;
                let mut off_lo = zero;
                if local + 8 < full {
                    let ni = i + 8;
                    let ns0 = *reps.add(ni) as usize;
                    let ns1 = *reps.add(ni + 1) as usize;
                    let ns2 = *reps.add(ni + 2) as usize;
                    let ns3 = *reps.add(ni + 3) as usize;
                    let ns4 = *reps.add(ni + 4) as usize;
                    let ns5 = *reps.add(ni + 5) as usize;
                    let ns6 = *reps.add(ni + 6) as usize;
                    let ns7 = *reps.add(ni + 7) as usize;
                    if let Some((_, first_masks)) = flip_groups.first()
                        && let Some(&u0) = first_masks.first()
                    {
                        _mm_prefetch(index.add(ns0 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns1 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns2 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns3 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns4 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns5 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns6 ^ u0).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(index.add(ns7 ^ u0).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                for (c, masks) in flip_groups {
                    let mut sum_hi = zero;
                    let mut sum_lo = zero;
                    for &u in masks {
                        let j0 = *index.add(s0 ^ u) as i32;
                        let j1 = *index.add(s1 ^ u) as i32;
                        let j2 = *index.add(s2 ^ u) as i32;
                        let j3 = *index.add(s3 ^ u) as i32;
                        let j4 = *index.add(s4 ^ u) as i32;
                        let j5 = *index.add(s5 ^ u) as i32;
                        let j6 = *index.add(s6 ^ u) as i32;
                        let j7 = *index.add(s7 ^ u) as i32;
                        let jv = _mm256_setr_epi32(j0, j1, j2, j3, j4, j5, j6, j7);
                        let mask = _mm256_cmpneq_epi32_mask(jv, none_v);
                        if mask == 0 {
                            continue;
                        }
                        let idx_v = _mm256_and_si256(jv, idx_mask_v);
                        let sign_mask = _mm256_test_epi32_mask(jv, odd_v) & mask;
                        let mut x_hi =
                            _mm512_mask_i32gather_pd::<8>(zero, mask, idx_v, v_hi_ptr.cast());
                        let mut x_lo =
                            _mm512_mask_i32gather_pd::<8>(zero, mask, idx_v, v_lo_ptr.cast());
                        if sign_mask != 0 {
                            x_hi = _mm512_mask_xor_pd(x_hi, sign_mask, x_hi, neg_zero);
                            x_lo = _mm512_mask_xor_pd(x_lo, sign_mask, x_lo, neg_zero);
                        }
                        (sum_hi, sum_lo) = dd_add(sum_hi, sum_lo, x_hi, x_lo);
                    }
                    let c_hi = _mm512_set1_pd(c.hi);
                    let c_lo = _mm512_set1_pd(c.lo);
                    let (p_hi, p_lo) = dd_mul(sum_hi, sum_lo, c_hi, c_lo);
                    (off_hi, off_lo) = dd_add(off_hi, off_lo, p_hi, p_lo);
                }

                if lengths[i..i + 8].iter().any(|&l| l != max_len) {
                    let r_hi = _mm512_setr_pd(
                        rel_root_lut[lengths[i] as usize].hi,
                        rel_root_lut[lengths[i + 1] as usize].hi,
                        rel_root_lut[lengths[i + 2] as usize].hi,
                        rel_root_lut[lengths[i + 3] as usize].hi,
                        rel_root_lut[lengths[i + 4] as usize].hi,
                        rel_root_lut[lengths[i + 5] as usize].hi,
                        rel_root_lut[lengths[i + 6] as usize].hi,
                        rel_root_lut[lengths[i + 7] as usize].hi,
                    );
                    let r_lo = _mm512_setr_pd(
                        rel_root_lut[lengths[i] as usize].lo,
                        rel_root_lut[lengths[i + 1] as usize].lo,
                        rel_root_lut[lengths[i + 2] as usize].lo,
                        rel_root_lut[lengths[i + 3] as usize].lo,
                        rel_root_lut[lengths[i + 4] as usize].lo,
                        rel_root_lut[lengths[i + 5] as usize].lo,
                        rel_root_lut[lengths[i + 6] as usize].lo,
                        rel_root_lut[lengths[i + 7] as usize].lo,
                    );
                    (off_hi, off_lo) = dd_mul(off_hi, off_lo, r_hi, r_lo);
                }

                let (d_hi, d_lo) = load_8_dd(diag.as_ptr().add(i));
                let (vi_hi, vi_lo) = load_8_dd(v.as_ptr().add(i));
                let (dv_hi, dv_lo) = dd_mul(d_hi, d_lo, vi_hi, vi_lo);
                let (res_hi, res_lo) = dd_add(dv_hi, dv_lo, off_hi, off_lo);
                store_8_dd(out.as_mut_ptr().add(local), res_hi, res_lo);
                local += 8;
            }

            for (local, slot) in out.iter_mut().enumerate().skip(full) {
                let i = start + local;
                let s = b.reps[i] as usize;
                let mut off = Dd::ZERO;
                for (c, masks) in flip_groups {
                    let mut sum = Dd::ZERO;
                    for &u in masks {
                        let entry = b.index[s ^ u];
                        if entry != NONE {
                            let ju = (entry & INDEX_MASK) as usize;
                            let x = Dd {
                                hi: v_hi[ju],
                                lo: v_lo[ju],
                            };
                            sum = if (entry & ODD_BIT) != 0 {
                                sum - x
                            } else {
                                sum + x
                            };
                        }
                    }
                    off = off + *c * sum;
                }
                let len_i = lengths[i];
                if len_i != max_len {
                    off = off * rel_root_lut[len_i as usize];
                }
                *slot = diag[i] * v[i] + off;
            }
        }
    }
}

#[derive(Copy, Clone)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    /// Whole-value accessor, so closures capture the `Sync` wrapper rather than the bare
    /// `*mut T` field (edition-2024 closures capture disjoint fields).
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Default)]
struct SoaScratch {
    v_hi: Vec<f64>,
    v_lo: Vec<f64>,
}

thread_local! {
    static DD_SOA_SCRATCH: std::cell::RefCell<SoaScratch> =
        std::cell::RefCell::new(SoaScratch::default());
}

impl<R: Real> LinOp<R> for BlockHamiltonian<'_, R> {
    fn momentum_block(&self) -> Option<&BlockHamiltonian<'_, R>> {
        Some(self)
    }
    fn dim(&self) -> usize {
        self.diag.len()
    }

    /// `⟨s_k|H|r_k⟩ = Σ_u c_u χ^l √(N_s / N_r)` over the flips `u` with `s ⊕ u = T^l r`
    /// (the matrix is symmetric, so the sum is gathered from the row of `s`).
    ///
    /// # Panics
    /// If `v.len()` differs from `self.dim()`.
    fn apply(&self, v: &[R]) -> Vec<R> {
        assert_eq!(v.len(), self.dim(), "input length");
        // Isolated host-vector calls also pay for both full-vector transfers.
        if v.len() >= PAR_MIN
            && let Some(work) = self
                .standalone
                .get_or_init(|| lanczos_gpu::Krylov::new(self, v, 1).map(Mutex::new))
            && let Ok(mut work) = work.lock()
            && let Some(y) = work.apply(v)
        {
            return y;
        }
        self.apply_cpu(v)
    }
}
impl<R: Real> BlockHamiltonian<'_, R> {
    fn apply_cpu(&self, v: &[R]) -> Vec<R> {
        let b = self.basis;
        let n = v.len();

        #[cfg(target_arch = "x86_64")]
        if TypeId::of::<R>() == TypeId::of::<Dd>()
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: TypeId check guarantees `R == Dd`, and runtime checks verified AVX-512 + FMA.
            let v_dd: &[Dd] = unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), n) };
            let diag_dd: &[Dd] =
                unsafe { std::slice::from_raw_parts(self.diag.as_ptr().cast(), self.diag.len()) };
            let rel_root_dd: &[Dd; 256] =
                unsafe { &*(&self.rel_root_lut as *const [R; 256] as *const [Dd; 256]) };
            let rel_inv_root_dd: &[Dd; 256] =
                unsafe { &*(&self.rel_inv_root_lut as *const [R; 256] as *const [Dd; 256]) };
            let flip_groups_dd: &[(Dd, Vec<usize>)] = unsafe {
                std::slice::from_raw_parts(self.flip_groups.as_ptr().cast(), self.flip_groups.len())
            };

            let (mut v_hi, mut v_lo) = DD_SOA_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let mut hi = std::mem::take(&mut sc.v_hi);
                let mut lo = std::mem::take(&mut sc.v_lo);
                hi.clear();
                lo.clear();
                if hi.capacity() < n {
                    hi.reserve(n);
                }
                if lo.capacity() < n {
                    lo.reserve(n);
                }
                (hi, lo)
            });
            unsafe {
                avx512_dd::prescale_soa(
                    v_dd,
                    &b.lengths,
                    self.max_len,
                    rel_inv_root_dd,
                    v_hi.as_mut_ptr(),
                    v_lo.as_mut_ptr(),
                );
                v_hi.set_len(n);
                v_lo.set_len(n);
            }

            let mut out_dd = Vec::<Dd>::with_capacity(n);
            let ctx = BlockApply {
                b,
                diag: diag_dd,
                flip_groups: flip_groups_dd,
                max_len: self.max_len,
                rel_root_lut: rel_root_dd,
                v: v_dd,
                v_scaled: (v_hi.as_slice(), v_lo.as_slice()),
            };
            if n < PAR_MIN_DD {
                unsafe {
                    let out_slice = std::slice::from_raw_parts_mut(out_dd.as_mut_ptr(), n);
                    if b.momentum == Momentum::Zero {
                        avx512_dd::block_apply_zero(out_slice, 0, ctx);
                    } else {
                        avx512_dd::block_apply_pi(out_slice, 0, ctx);
                    }
                    out_dd.set_len(n);
                }
            } else {
                const TILE: usize = 512;
                let n_tiles = n.div_ceil(TILE);
                let out_ptr = SendMutPtr(out_dd.as_mut_ptr());
                WorkPool::global().parallel_for(n_tiles, &|t| {
                    let start = t * TILE;
                    let len = (n - start).min(TILE);
                    // SAFETY: tiles `[start..start+len)` are valid and pairwise disjoint across `t`.
                    unsafe {
                        let part = std::slice::from_raw_parts_mut(out_ptr.get().add(start), len);
                        if b.momentum == Momentum::Zero {
                            avx512_dd::block_apply_zero(part, start, ctx);
                        } else {
                            avx512_dd::block_apply_pi(part, start, ctx);
                        }
                    }
                });
                // SAFETY: every tile `0..n_tiles` initialized its disjoint slice covering `0..n`.
                unsafe { out_dd.set_len(n) };
            }
            DD_SOA_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.v_hi = v_hi;
                sc.v_lo = v_lo;
            });
            // SAFETY: `R == Dd`, so `Vec<Dd>` and `Vec<R>` have identical layout.
            let mut md = std::mem::ManuallyDrop::new(out_dd);
            return unsafe { Vec::from_raw_parts(md.as_mut_ptr().cast(), md.len(), md.capacity()) };
        }

        let mut v_scaled = vec![R::ZERO; n];
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        let use_fma = std::is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        let use_fma = false;

        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if use_fma {
            // SAFETY: runtime feature check verified FMA support.
            unsafe {
                prescale_v_fma(
                    &mut v_scaled,
                    v,
                    &b.lengths,
                    self.max_len,
                    &self.rel_inv_root_lut,
                );
            }
        } else {
            prescale_v_impl(
                &mut v_scaled,
                v,
                &b.lengths,
                self.max_len,
                &self.rel_inv_root_lut,
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        prescale_v_impl(
            &mut v_scaled,
            v,
            &b.lengths,
            self.max_len,
            &self.rel_inv_root_lut,
        );

        let mut out = vec![R::ZERO; n];
        let workers = workers_for(n);
        let ctx = BlockApply {
            b,
            diag: &self.diag,
            flip_groups: &self.flip_groups,
            max_len: self.max_len,
            rel_root_lut: &self.rel_root_lut,
            v,
            v_scaled: v_scaled.as_slice(),
        };
        let run_part = |part: &mut [R], start: usize| {
            if b.momentum == Momentum::Zero {
                #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
                if use_fma {
                    // SAFETY: runtime feature check verified FMA support.
                    unsafe {
                        block_apply_zero_fma(part, start, ctx);
                    }
                    return;
                }
                block_apply_zero_impl(part, start, ctx);
            } else {
                #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
                if use_fma {
                    // SAFETY: runtime feature check verified FMA support.
                    unsafe {
                        block_apply_pi_fma(part, start, ctx);
                    }
                    return;
                }
                block_apply_pi_impl(part, start, ctx);
            }
        };

        if workers <= 1 {
            run_part(&mut out, 0);
            return out;
        }
        let piece = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let run_part = &run_part;
            for (k, part) in out.chunks_mut(piece).enumerate() {
                scope.spawn(move || run_part(part, k * piece));
            }
        });
        out
    }
}

/// Lowest eigenpair of a small dense symmetric matrix by cyclic Jacobi rotations:
/// `(eigenvalues ascending, eigenvectors as columns in the same order)`.
pub(crate) fn jacobi<R: Real>(mut a: Vec<Vec<R>>) -> (Vec<R>, Vec<Vec<R>>) {
    let n = a.len();
    let mut v: Vec<Vec<R>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { R::ONE } else { R::ZERO })
                .collect()
        })
        .collect();
    let raw_scale: f64 = a
        .iter()
        .flatten()
        .map(|x| x.to_f64().abs())
        .fold(0.0, f64::max);
    if raw_scale == 0.0 || !raw_scale.is_finite() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            a[i][i]
                .partial_cmp(&a[j][j])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let values = order.iter().map(|&i| a[i][i]).collect();
        let vectors = (0..n)
            .map(|r| order.iter().map(|&i| v[r][i]).collect())
            .collect();
        return (values, vectors);
    }
    // Rescale entries into [-1, 1] by direct division so subnormal scales (e.g. 2^-1074)
    // do not overflow `1 / raw_scale` to infinity.
    let scale_r = R::from_f64(raw_scale);
    for row in a.iter_mut() {
        for x in row.iter_mut() {
            *x = *x / scale_r;
        }
    }
    for _sweep in 0..64 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j].to_f64().abs())
            .fold(0.0, f64::max);
        if off <= R::EPSILON {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].to_f64() == 0.0 {
                    continue;
                }
                // Rotation angle from the stable formula t = sgn(θ)/(|θ| + √(θ² + 1)),
                // using the asymptotic 1/(2θ) branch when |θ| is huge so θ² cannot overflow.
                let theta = (a[q][q] - a[p][p]) / (a[p][q] + a[p][q]);
                let t = if theta.abs().to_f64() > 1e150 {
                    R::ONE / (theta + theta)
                } else {
                    let root = (theta * theta + R::ONE).sqrt();
                    let t = R::ONE / (theta.abs() + root);
                    if theta < R::ZERO { -t } else { t }
                };
                let c = R::ONE / (t * t + R::ONE).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[i][i]
            .partial_cmp(&a[j][j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values = order.iter().map(|&i| a[i][i] * scale_r).collect();
    let vectors = (0..n)
        .map(|r| order.iter().map(|&i| v[r][i]).collect())
        .collect();
    (values, vectors)
}

type RitzDecomposition<R> = (Vec<R>, Vec<R>, Vec<R>);

/// Implicit shifted QL on the symmetric tridiagonal Ritz matrix. The last row
/// of its eigenvectors gives the residual and the first row the starting-state weight.
fn tridiagonal_ritz<R: Real>(alpha: &[R], beta: &[R]) -> Result<RitzDecomposition<R>, String> {
    let n = alpha.len();
    let mut last = vec![R::ZERO; n];
    last[n - 1] = R::ONE;
    let mut first = vec![R::ZERO; n];
    first[0] = R::ONE;
    let scale = alpha
        .iter()
        .chain(beta)
        .map(|x| x.to_f64().abs())
        .fold(0.0, f64::max);
    if scale == 0.0 || n == 1 {
        return Ok((alpha.to_vec(), last, first));
    }
    let scale = R::from_f64(scale);
    let mut d: Vec<_> = alpha.iter().map(|&x| x / scale).collect();
    let mut e: Vec<_> = beta.iter().map(|&x| x / scale).collect();
    e.push(R::ZERO);
    let two = R::from_f64(2.0);
    for l in 0..n {
        let mut iterations = 0;
        'sweep: loop {
            let m = (l..n - 1)
                .find(|&i| {
                    // Relative to the neighbouring diagonal, with an absolute floor at the
                    // matrix norm (1 after scaling): near a zero eigenvalue of a chiral
                    // or bipartite Hamiltonian `d_i ≈ d_{i+1} ≈ 0`, and a rounding-level
                    // `e_i` must still deflate.
                    e[i].abs().to_f64()
                        <= R::EPSILON * (d[i].abs() + d[i + 1].abs()).to_f64().max(1.0)
                })
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            iterations += 1;
            if iterations > 64 {
                return Err("Ritz tridiagonal QL iteration did not converge".into());
            }
            // Wilkinson shift in a form that avoids dividing by a small off-diagonal.
            let delta = (d[l + 1] - d[l]) / two;
            let norm = real_hypot(delta, e[l]);
            let denom = if delta < R::ZERO {
                delta - norm
            } else {
                delta + norm
            };
            let mut g = d[m] - d[l] + e[l] * (e[l] / denom);
            let (mut sin, mut cos, mut shift) = (R::ONE, R::ONE, R::ZERO);
            for i in (l..m).rev() {
                let f = sin * e[i];
                let b = cos * e[i];
                let r = real_hypot(f, g);
                e[i + 1] = r;
                if r == R::ZERO {
                    d[i + 1] = d[i + 1] - shift;
                    e[m] = R::ZERO;
                    continue 'sweep;
                }
                // Both components share a denominator. For tiny rotations divide
                // directly so forming the reciprocal cannot overflow.
                if r.to_f64() >= f64::MIN_POSITIVE {
                    let inv = R::ONE / r;
                    sin = f * inv;
                    cos = g * inv;
                } else {
                    sin = f / r;
                    cos = g / r;
                }
                g = d[i + 1] - shift;
                let correction = (d[i] - g) * sin + two * cos * b;
                shift = sin * correction;
                d[i + 1] = g + shift;
                g = cos * correction - b;
                for row in [&mut first, &mut last] {
                    let upper = row[i + 1];
                    row[i + 1] = sin * row[i] + cos * upper;
                    row[i] = cos * row[i] - sin * upper;
                }
            }
            d[l] = d[l] - shift;
            e[l] = g;
            e[m] = R::ZERO;
        }
    }
    for value in &mut d {
        *value = *value * scale;
    }
    Ok((d, last, first))
}

fn real_hypot<R: Real>(a: R, b: R) -> R {
    // The Ritz matrix has already been scaled. In the ordinary exponent
    // range both squares and their sum are representable at working precision.
    let largest = a.to_f64().abs().max(b.to_f64().abs());
    if (1e-130..=1e130).contains(&largest) {
        return (a * a + b * b).sqrt();
    }
    let (a, b) = (a.abs(), b.abs());
    let (hi, lo) = if a < b { (b, a) } else { (a, b) };
    if hi == R::ZERO {
        return R::ZERO;
    }
    let ratio = lo / hi;
    hi * (R::ONE + ratio * ratio).sqrt()
}

/// Limits of one Lanczos run.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LanczosOpts {
    pub max_iterations: usize,
    /// Most Lanczos vectors kept for reorthogonalization (a memory bound).
    pub max_vectors: usize,
    /// Reproject onto the momentum sector every this many steps.
    pub reproject_every: usize,
}

impl Default for LanczosOpts {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            max_vectors: 200,
            reproject_every: 4,
        }
    }
}

/// The lowest eigenvalue found, with what is known about its accuracy.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Eigenvalue<R> {
    pub value: R,
    /// Estimated absolute error: the larger of the roundoff floor and the Ritz error bound
    /// `min(ρ, ρ²/gap)` from the residual norm `ρ` and the gap to the next Ritz value.
    pub error: f64,
    /// Squared projection of the normalized starting vector onto the lowest Ritz level.
    pub start_overlap: f64,
    pub residual: f64,
    pub gap: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Lowest eigenvalue of `h` in the Krylov space of `start`, optionally kept in a momentum
/// sector. `start` must be nonzero (and is projected first when a projector is given).
pub fn lowest_eigenvalue<R: Real>(
    h: &impl LinOp<R>,
    start: Vec<R>,
    projector: Option<&MomentumProjector>,
    opts: &LanczosOpts,
) -> Result<Eigenvalue<R>, String> {
    lowest_eigenvalue_timed(h, start, projector, opts, &mut LanczosTiming::default())
}

/// Time spent in the two vector kernels within the Lanczos solve.
#[derive(Default, Debug)]
pub(crate) struct LanczosTiming {
    pub matvec: std::time::Duration,
    pub reorthogonalize: std::time::Duration,
    pub gpu_iteration: std::time::Duration,
}

pub(crate) fn lowest_eigenvalue_timed<R: Real>(
    h: &impl LinOp<R>,
    start: Vec<R>,
    projector: Option<&MomentumProjector>,
    opts: &LanczosOpts,
    timing: &mut LanczosTiming,
) -> Result<Eigenvalue<R>, String> {
    if start.len() != h.dim() {
        return Err(format!(
            "start vector length {} does not match Hamiltonian dimension {}",
            start.len(),
            h.dim()
        ));
    }
    if let Some(p) = projector
        && p.perm.len() != h.dim()
    {
        return Err(format!(
            "momentum projector dimension {} does not match Hamiltonian dimension {}",
            p.perm.len(),
            h.dim()
        ));
    }
    let mut v = match projector {
        Some(p) => p.apply(&start),
        None => start,
    };
    normalize(&mut v).ok_or_else(|| "the start vector has no weight in the sector".to_string())?;
    let mut basis: Vec<Vec<R>> = Vec::new();
    let mut alpha: Vec<R> = Vec::new();
    let mut beta: Vec<R> = Vec::new();
    let mut best: Option<Eigenvalue<R>> = None;
    let limit = opts.max_iterations.min(opts.max_vectors).max(1);
    let mut gpu = h
        .momentum_block()
        .filter(|_| projector.is_none())
        .and_then(|block| lanczos_gpu::Krylov::new(block, &v, limit));
    let initial = gpu.as_ref().map(|_| v.clone());
    let mut m = 0;
    while m < limit {
        m += 1;
        let (a, b) = if let Some(resident) = gpu.as_mut() {
            let tick = std::time::Instant::now();
            let Some(values) = resident.step(m, limit) else {
                gpu = None;
                v = initial.as_ref().unwrap().clone();
                alpha.clear();
                beta.clear();
                m = 0;
                continue;
            };
            timing.gpu_iteration += tick.elapsed();
            values
        } else {
            let tick = std::time::Instant::now();
            let mut w = h.apply(&v);
            timing.matvec += tick.elapsed();
            let a = dot(&w, &v);
            basis.push(std::mem::take(&mut v));
            // Project back into the sector first: the projection mixes in components along
            // the basis, which the full reorthogonalization (twice: classical Gram–Schmidt
            // needs the second pass) then removes.
            if let Some(p) = projector
                && m % opts.reproject_every.max(1) == 0
            {
                w = p.apply(&w);
            }
            let tick = std::time::Instant::now();
            reorthogonalize(&mut w, &basis);
            timing.reorthogonalize += tick.elapsed();
            // Scaled Euclidean norm so large finite vectors (e.g. entries ~1e200) do not
            // overflow `dot(&w, &w)` to infinity before taking the square root.
            let w_max: f64 = w.iter().map(|x| x.to_f64().abs()).fold(0.0, f64::max);
            if !w_max.is_finite() {
                return Err("non-finite Lanczos residual vector".into());
            }
            let b = if w_max == 0.0 {
                R::ZERO
            } else {
                let s = R::from_f64(w_max);
                let inv_s = R::ONE / s;
                let chunks = w.len().div_ceil(CHUNK);
                let sum_sq = par_map(chunks, w.len(), |c| {
                    let start = c * CHUNK;
                    let end = (start + CHUNK).min(w.len());
                    #[inline(always)]
                    fn scaled_norm_sq<R: Real>(slice: &[R], inv_s: R) -> R {
                        slice.iter().fold(R::ZERO, |acc, &x| {
                            let y = x * inv_s;
                            acc + y * y
                        })
                    }
                    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
                    if std::is_x86_feature_detected!("fma") {
                        #[target_feature(enable = "fma")]
                        unsafe fn scaled_norm_sq_fma<R: Real>(slice: &[R], inv_s: R) -> R {
                            scaled_norm_sq(slice, inv_s)
                        }
                        // SAFETY: runtime feature check verified FMA support.
                        return unsafe { scaled_norm_sq_fma(&w[start..end], inv_s) };
                    }
                    scaled_norm_sq(&w[start..end], inv_s)
                })
                .into_iter()
                .fold(R::ZERO, |acc, x| acc + x);
                sum_sq.sqrt() * s
            };
            v = w;
            (a, b)
        };
        alpha.push(a);
        if !b.to_f64().is_finite() {
            return Err("non-finite Lanczos subdiagonal norm".into());
        }

        if !a.to_f64().is_finite() {
            return Err("non-finite Lanczos tridiagonal matrix".into());
        }
        let (values, last_row, first_row) = tridiagonal_ritz(&alpha, &beta)?;
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite Lanczos Ritz value".into());
        }
        let mut order: Vec<_> = (0..m).collect();
        order.select_nth_unstable_by(1.min(m - 1), |&i, &j| {
            values[i].partial_cmp(&values[j]).unwrap()
        });
        let theta = values[order[0]];
        let residual = (b * last_row[order[0]]).to_f64().abs();
        let gap = if m >= 2 {
            (values[order[1]] - theta).to_f64()
        } else {
            f64::INFINITY
        };
        let spread = values
            .iter()
            .map(|x| x.to_f64().abs())
            .chain(std::iter::once(b.to_f64().abs()))
            .fold(0.0f64, f64::max);
        let floor = 64.0 * R::EPSILON * spread;
        // The quadratic bound is only an a-posteriori estimate once the residual itself is
        // small; stopping on `residual^2 / gap <= floor` while `residual >> floor` can halt
        // prematurely on a nearly-invariant subspace before discovering lower eigenvalues.
        let bound = if gap.is_finite() && gap > residual {
            (residual * (residual / gap)).min(residual)
        } else {
            residual
        };
        let converged = residual.is_finite() && (residual <= floor || b.to_f64() <= floor);
        best = Some(Eigenvalue {
            value: theta,
            start_overlap: values
                .iter()
                .zip(&first_row)
                .filter(|(v, _)| (**v - theta).abs().to_f64() <= floor)
                .map(|(_, weight)| weight.to_f64().powi(2))
                .sum::<f64>()
                .min(1.0),
            error: bound.max(floor),
            residual,
            gap,
            iterations: m,
            converged,
        });
        if converged {
            break;
        }
        beta.push(b);
        if gpu.is_none() {
            scale(&mut v, R::ONE / b);
        }
    }
    best.ok_or_else(|| "no Lanczos step was taken".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dd::Dd;

    #[test]
    fn jacobi_diagonalizes_a_small_matrix() {
        // [[2, 1], [1, 2]] has eigenvalues 1 and 3.
        let (values, vectors) = jacobi(vec![vec![2.0f64, 1.0], vec![1.0, 2.0]]);
        assert!((values[0] - 1.0).abs() < 1e-14);
        assert!((values[1] - 3.0).abs() < 1e-14);
        assert!((vectors[0][0] + vectors[1][0]).abs() < 1e-14);
        let d = |x: f64| Dd::from_f64(x);
        let (values, _) = jacobi(vec![vec![d(2.0), d(1.0)], vec![d(1.0), d(2.0)]]);
        assert!((values[0] - d(1.0)).to_f64().abs() < 1e-30);
        assert!((values[1] - d(3.0)).to_f64().abs() < 1e-30);
    }

    #[test]
    fn ritz_values_and_residual_weights_of_a_three_site_chain() {
        let (values, last, _) = tridiagonal_ritz(&[Dd::ZERO; 3], &[Dd::ONE; 2]).unwrap();
        let mut pairs: Vec<_> = values.into_iter().zip(last).collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let root_two = Dd::from_f64(2.0).sqrt();
        for ((value, component), (expected, weight)) in
            pairs
                .into_iter()
                .zip([(-root_two, 0.25), (Dd::ZERO, 0.5), (root_two, 0.25)])
        {
            assert!((value - expected).to_f64().abs() < 1e-29);
            assert!(
                (component * component - Dd::from_f64(weight))
                    .to_f64()
                    .abs()
                    < 1e-29
            );
        }
    }

    #[test]
    fn nullspace_basis_has_private_pivots() {
        // Constraints x0 ⊕ x1 = 0 and x2 ⊕ x3 = 0 in four variables.
        let ns = reduced_nullspace(&[0b0011, 0b1100], 4);
        assert_eq!(ns.len(), 2);
        for (i, v) in ns.iter().enumerate() {
            assert!(!parity64(v & 0b0011) && !parity64(v & 0b1100));
            let p = 63 - v.leading_zeros();
            for (j, w) in ns.iter().enumerate() {
                assert_eq!(w >> p & 1 == 1, i == j);
            }
        }
    }

    #[test]
    fn f2_systems_solve_or_report_inconsistency() {
        let f = solve_f2(&[(0b011, true), (0b110, false)]).unwrap();
        assert!(parity64(f & 0b011) && !parity64(f & 0b110));
        assert_eq!(solve_f2(&[(0b011, true), (0b011, false)]), None);
    }

    #[test]
    fn product_value_multiplies_eigenvalues() {
        let words = [(0b011u64, -1i8), (0b110, 1), (0b101, -1)];
        assert_eq!(product_value(&words, 0b101), Some(-1));
        assert_eq!(product_value(&words, 0b110), Some(1));
        assert_eq!(product_value(&words, 0b001), None);
    }

    #[test]
    fn work_pool_joins_and_recovers_after_panics() {
        use std::sync::LazyLock;
        use std::sync::atomic::AtomicBool;

        static POOL: LazyLock<WorkPool> = LazyLock::new(|| WorkPool::with_num_bg(1));
        let pool = &*POOL;
        let caller = std::thread::current().id();

        let caller_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(64, &|_| {
                if std::thread::current().id() == caller {
                    panic!("caller panic");
                }
            });
        }));
        assert!(caller_panic.is_err());

        let barrier = std::sync::Barrier::new(2);
        let first_caller_task = AtomicBool::new(true);
        let worker_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(64, &|_| {
                if std::thread::current().id() == caller {
                    if first_caller_task.swap(false, Ordering::Relaxed) {
                        barrier.wait();
                    }
                } else {
                    barrier.wait();
                    panic!("worker panic");
                }
            });
        }));
        assert!(worker_panic.is_err());

        let sum = AtomicUsize::new(0);
        pool.parallel_for(64, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.into_inner(), 64 * 63 / 2);
    }

    #[test]
    fn vector_operators_require_the_declared_dimension() {
        let perm = vec![0, 1, 2];
        let projector = MomentumProjector::new(perm.clone(), 3, Momentum::Zero).unwrap();
        let basis = MomentumBasis::new(&perm, 3, Momentum::Zero).unwrap();
        let sector = SectorHamiltonian {
            diag: vec![1.0, 2.0],
            flips: Vec::new(),
        };
        let block = BlockHamiltonian {
            device_matrix: Default::default(),
            standalone: Default::default(),
            basis: &basis,
            diag: vec![1.0; basis.dim()],
            flip_groups: Vec::new(),
            max_len: 1,
            rel_root_lut: [1.0; 256],
            rel_inv_root_lut: [1.0; 256],
        };
        for v in [vec![1.0], vec![1.0; 4]] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| projector.apply(&v)))
                    .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| basis.project(&v)))
                    .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sector.apply(&v)))
                    .is_err()
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| block.apply(&v))).is_err()
            );
        }

        assert_eq!(projector.apply(&[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);
        assert_eq!(basis.project(&[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);
        assert_eq!(sector.apply(&[1.0, 2.0]), vec![1.0, 4.0]);
        assert_eq!(block.apply(&[1.0, 2.0, 3.0]), vec![1.0, 2.0, 3.0]);
    }
}
