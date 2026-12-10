//! ITensor (v3, C++) through `cxx`: the DMRG ground state of a Pauli Hamiltonian, in
//! process, as an independent check of exact diagonalization and of the generated
//! scripts ([`crate::mps`]) at sizes dense methods cannot reach.
//!
//! The operator crosses as flat arrays (the layout of [`Kernels::write_hdf5`]); AutoMPO
//! builds the MPO on the C++ side. ITensor's random number generator is process
//! global, so runs are serialized and each one reseeds it: a seed fixes the result.

use std::sync::Mutex;

use weyl_canonical::PauliAxis;

use crate::mps::{DmrgOptions, PauliHamiltonian};
use crate::{FfiError, Kernels};

#[cxx::bridge(namespace = "weyl")]
mod bridge {
    /// What a DMRG run returns: the energy (identity terms included), the variance
    /// `⟨H²⟩ − ⟨H⟩²` of the final state, and its largest bond dimension. The variance
    /// is the run's own certificate: it vanishes only at an eigenstate, so a run stuck
    /// in a metastable state shows it there.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct DmrgOutcome {
        energy: f64,
        variance: f64,
        max_bond: usize,
    }

    unsafe extern "C++" {
        include!("weyl-ffi/cxx/itensor_bridge.h");

        #[allow(clippy::too_many_arguments)]
        fn itensor_dmrg(
            n_sites: usize,
            coefficients: &[f64],
            offsets: &[u64],
            sites: &[u32],
            axes: &[u8],
            max_bond: usize,
            sweeps: usize,
            cutoff: f64,
            seed: u32,
        ) -> Result<DmrgOutcome>;
    }
}

pub use bridge::DmrgOutcome;

/// Held across one DMRG run (see the module note).
static ITENSOR: Mutex<()> = Mutex::new(());

/// The DMRG ground state of a Hermitian Pauli operator, by ITensor.
pub fn ground_state(
    h: &PauliHamiltonian,
    options: DmrgOptions,
    seed: u32,
) -> Result<DmrgOutcome, FfiError> {
    let h = &h.merged()?;
    options.check()?;
    if let Some((energy, _)) = h.closed_form() {
        // Identity terms only, or a single site: the exact eigenvalue, no DMRG run.
        return Ok(DmrgOutcome {
            energy,
            variance: 0.0,
            max_bond: 1,
        });
    }
    let coefficients: Vec<f64> = h.terms.iter().map(|((re, _), _)| *re).collect();
    let mut offsets = vec![0u64];
    let (mut sites, mut axes) = (Vec::new(), Vec::new());
    for (_, word) in &h.terms {
        for (site, axis) in word {
            sites.push(*site);
            axes.push(match axis {
                PauliAxis::X => 1u8,
                PauliAxis::Y => 2,
                PauliAxis::Z => 3,
            });
        }
        offsets.push(sites.len() as u64);
    }
    let _serial = ITENSOR
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut outcome = bridge::itensor_dmrg(
        h.sites as usize,
        &coefficients,
        &offsets,
        &sites,
        &axes,
        options.max_bond,
        options.sweeps,
        options.cutoff,
        seed,
    )
    .map_err(|e| FfiError::Backend {
        backend: "itensor",
        message: e.what().to_string(),
    })?;
    outcome.energy += h.shift.0;
    Ok(outcome)
}

impl Kernels {
    /// The DMRG ground state of a Hermitian matvec kernel over the full basis, by ITensor.
    pub fn itensor_ground_state(
        &self,
        index: usize,
        options: DmrgOptions,
        seed: u32,
    ) -> Result<DmrgOutcome, FfiError> {
        ground_state(&self.pauli_hamiltonian(index)?, options, seed)
    }
}
