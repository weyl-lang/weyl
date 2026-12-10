//! ARPACK's implicitly restarted Lanczos (`dsaupd` / `dseupd`) through its Fortran ABI:
//! the lowest eigenpairs of a real symmetric operator known only by its action.
//!
//! ARPACK works by reverse communication: it returns to the caller whenever it needs
//! `y = A x`, so the operator is any Rust closure — a matvec kernel here — and no Rust
//! code runs inside Fortran frames.
//!
//! ARPACK keeps its iteration state in Fortran `SAVE` variables, so two factorizations
//! in flight at once corrupt each other: one process-wide lock serializes them, and the
//! operator closure must not start another.

use std::ffi::{c_char, c_int};
use std::sync::Mutex;

use weyl_canonical::Phase;
use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

unsafe extern "C" {
    #[link_name = "dsaupd_"]
    fn dsaupd(
        ido: *mut c_int,
        bmat: *const c_char,
        n: *const c_int,
        which: *const c_char,
        nev: *const c_int,
        tol: *mut f64,
        resid: *mut f64,
        ncv: *const c_int,
        v: *mut f64,
        ldv: *const c_int,
        iparam: *mut c_int,
        ipntr: *mut c_int,
        workd: *mut f64,
        workl: *mut f64,
        lworkl: *const c_int,
        info: *mut c_int,
        bmat_len: usize,
        which_len: usize,
    );
    #[link_name = "dseupd_"]
    fn dseupd(
        rvec: *const c_int,
        howmny: *const c_char,
        select: *mut c_int,
        d: *mut f64,
        z: *mut f64,
        ldz: *const c_int,
        sigma: *const f64,
        bmat: *const c_char,
        n: *const c_int,
        which: *const c_char,
        nev: *const c_int,
        tol: *mut f64,
        resid: *mut f64,
        ncv: *const c_int,
        v: *mut f64,
        ldv: *const c_int,
        iparam: *mut c_int,
        ipntr: *mut c_int,
        workd: *mut f64,
        workl: *mut f64,
        lworkl: *const c_int,
        info: *mut c_int,
        howmny_len: usize,
        bmat_len: usize,
        which_len: usize,
    );
}

/// Held for the whole of one reverse-communication run (see the module note).
static ARPACK: Mutex<()> = Mutex::new(());

fn failure(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "arpack",
        message: message.into(),
    }
}

fn int(x: usize, what: &str) -> Result<c_int, FfiError> {
    c_int::try_from(x).map_err(|_| failure(format!("{what} {x} does not fit ARPACK's integers")))
}

/// The lowest eigenpairs found by Lanczos.
#[derive(Debug, Clone, PartialEq)]
pub struct Eigenpairs {
    /// Increasing.
    pub values: Vec<f64>,
    /// One unit vector per value, in the same order.
    pub vectors: Vec<Vec<f64>>,
    /// Restarts and operator applications ARPACK used.
    pub iterations: usize,
    pub applications: usize,
}

/// The `k` lowest eigenpairs of the symmetric `n × n` operator `apply` (which writes
/// `A x` into its second argument), to relative accuracy `tol` (`0` asks for machine
/// precision). Needs `0 < k < n`. The starting vector is fixed, so the result is
/// reproducible.
pub fn lowest(
    n: usize,
    k: usize,
    tol: f64,
    max_restarts: usize,
    mut apply: impl FnMut(&[f64], &mut [f64]) -> Result<(), FfiError>,
) -> Result<Eigenpairs, FfiError> {
    if k == 0 || k >= n {
        return Err(failure(format!(
            "Lanczos needs 0 < k < n; asked for {k} of {n}"
        )));
    }
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(failure("the tolerance must be finite and non-negative"));
    }
    let ncv_size = n.min((2 * k + 1).max(20));
    let (order, nev, ncv) = (
        int(n, "dimension")?,
        int(k, "count")?,
        int(ncv_size, "subspace")?,
    );
    let lworkl_size = ncv_size
        .checked_mul(ncv_size + 8)
        .ok_or_else(|| failure("the workspace overflows"))?;
    let lworkl = int(lworkl_size, "workspace")?;
    let v_size = n
        .checked_mul(ncv_size)
        .ok_or_else(|| failure("the Lanczos basis overflows"))?;
    // A panic in an earlier operator leaves ARPACK's saved state stale, but every run
    // starts with ido = 0, which reinitializes it, so a poisoned lock is still usable.
    let _serial = ARPACK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut v = vec![0.0f64; v_size];
    let mut workd = vec![0.0f64; 3 * n];
    let mut workl = vec![0.0f64; lworkl_size];
    // A fixed starting vector (info = 1 on entry) with no special symmetry.
    let mut resid: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * ((i as f64) * 0.618_033_988_749_894_9).fract())
        .collect();
    let mut iparam = [0 as c_int; 11];
    iparam[0] = 1; // exact shifts
    iparam[2] = int(max_restarts.max(1), "restart limit")?;
    iparam[6] = 1; // mode 1: A x = λ x
    let mut ipntr = [0 as c_int; 11];
    let (bmat, which) = (b"I", b"SA");
    // `dsaupd` replaces a zero tolerance by the machine precision; the updated value
    // carries through the reverse-communication loop to `dseupd`.
    let mut tol = tol;
    let mut ido: c_int = 0;
    let mut info: c_int = 1;
    let mut applications = 0usize;
    loop {
        // SAFETY: every array has the length ARPACK documents for these arguments
        // (`resid`, `workd`: n and 3n; `v`: n × ncv; `workl`: lworkl; `iparam`,
        // `ipntr`: 11), the character lengths are passed as gfortran expects, and the
        // state lives across the reverse-communication calls.
        unsafe {
            dsaupd(
                &mut ido,
                bmat.as_ptr().cast(),
                &order,
                which.as_ptr().cast(),
                &nev,
                &mut tol,
                resid.as_mut_ptr(),
                &ncv,
                v.as_mut_ptr(),
                &order,
                iparam.as_mut_ptr(),
                ipntr.as_mut_ptr(),
                workd.as_mut_ptr(),
                workl.as_mut_ptr(),
                &lworkl,
                &mut info,
                1,
                2,
            );
        }
        match ido {
            -1 | 1 => {
                let (x, y) = (ipntr[0] as usize - 1, ipntr[1] as usize - 1);
                if x + n > workd.len() || y + n > workd.len() || x.abs_diff(y) < n {
                    return Err(failure("ARPACK returned overlapping work vectors"));
                }
                let input = workd[x..x + n].to_vec();
                let mut output = vec![0.0f64; n];
                apply(&input, &mut output)?;
                if output.iter().any(|value| !value.is_finite()) {
                    return Err(failure("the operator returned a value that is not finite"));
                }
                workd[y..y + n].copy_from_slice(&output);
                applications += 1;
            }
            99 => break,
            other => return Err(failure(format!("unexpected request ido = {other}"))),
        }
    }
    match info {
        0 => {}
        1 => {
            return Err(failure(format!(
                "no convergence within {max_restarts} restarts: {} of {k} values converged",
                iparam[4]
            )));
        }
        3 => return Err(failure("no shifts could be applied; enlarge the subspace")),
        -9 => return Err(failure("the starting vector is zero")),
        -9999 => return Err(failure("the Lanczos factorization could not be built")),
        i => return Err(failure(format!("dsaupd returned info = {i}"))),
    }
    let rvec: c_int = 1;
    let mut select = vec![0 as c_int; ncv_size];
    let mut d = vec![0.0f64; k];
    let mut z = vec![0.0f64; n * k];
    let sigma = 0.0f64;
    let mut info_e: c_int = 0;
    // SAFETY: as above, with `select`: ncv, `d`: nev, `z`: n × nev.
    unsafe {
        dseupd(
            &rvec,
            b"A".as_ptr().cast(),
            select.as_mut_ptr(),
            d.as_mut_ptr(),
            z.as_mut_ptr(),
            &order,
            &sigma,
            bmat.as_ptr().cast(),
            &order,
            which.as_ptr().cast(),
            &nev,
            &mut tol,
            resid.as_mut_ptr(),
            &ncv,
            v.as_mut_ptr(),
            &order,
            iparam.as_mut_ptr(),
            ipntr.as_mut_ptr(),
            workd.as_mut_ptr(),
            workl.as_mut_ptr(),
            &lworkl,
            &mut info_e,
            1,
            1,
            2,
        );
    }
    if info_e != 0 {
        return Err(failure(format!("dseupd returned info = {info_e}")));
    }
    let converged = (iparam[4].max(0) as usize).min(k);
    if converged < k {
        return Err(failure(format!("only {converged} of {k} values converged")));
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..k)
        .map(|j| (d[j], z[j * n..(j + 1) * n].to_vec()))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Eigenpairs {
        values: pairs.iter().map(|p| p.0).collect(),
        vectors: pairs.into_iter().map(|p| p.1).collect(),
        iterations: iparam[2].max(0) as usize,
        applications,
    })
}

impl Kernels {
    /// The `k` lowest eigenpairs of a real symmetric matvec kernel by ARPACK.
    pub fn lowest_eigenpairs(
        &self,
        index: usize,
        k: usize,
        tol: f64,
    ) -> Result<Eigenpairs, FfiError> {
        let n = self.size(index)?;
        let kernel = self.get(index)?;
        let TirKernel::MatVec { terms, .. } = kernel else {
            return Err(FfiError::Kind {
                expected: "matvec kernel",
                found: crate::kind(kernel),
            });
        };
        // Lanczos needs a symmetric operator: every Pauli term Hermitian.
        if terms
            .iter()
            .any(|t| !t.coeff.is_zero() && !matches!(t.phase, Phase::One | Phase::MinusOne))
        {
            return Err(failure("the operator has an anti-Hermitian term"));
        }
        lowest(n, k, tol, 1000, |x, y| {
            y.copy_from_slice(&self.apply(index, x)?);
            Ok(())
        })
    }
}
