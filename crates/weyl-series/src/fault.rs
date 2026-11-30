//! Fault injection for the mutation tests.
//!
//! A mutation test plants a known error in the kernel and requires an oracle to reject
//! the result and name the order of the damage; an oracle that passes a mutated kernel
//! is decoration. The faults here are the ones the design lists. They are armed for the
//! current thread by [`inject`] and disarmed when the returned guard drops, so nothing
//! outside a test can leave one behind, and a run that arms none pays one thread-local
//! read per kernel construction.

use std::cell::RefCell;

/// A planted kernel error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// The one-particle evaluation leaves out every linked cluster of this many cells or
    /// more.
    DropClusterLength(u32),
    /// One entry of the Pauli phase table is wrong while perturbation operators are
    /// brought to the stabilizer basis: `Z·X` loses its sign relative to `X·Z`.
    PauliPhaseEntry,
    /// The transformation to the stabilizer basis loses one generator: no perturbation
    /// operator flips it any more. The index counts, in tableau order, the generators
    /// that some perturbation operator does flip.
    MissingGenerator(usize),
}

thread_local! {
    static ARMED: RefCell<Option<Fault>> = const { RefCell::new(None) };
    static UNCHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Disarms the fault when dropped.
#[must_use = "the fault is disarmed when the guard drops"]
pub struct FaultGuard(());

impl Drop for FaultGuard {
    fn drop(&mut self) {
        ARMED.with(|f| *f.borrow_mut() = None);
        UNCHECKED.with(|c| c.set(false));
    }
}

/// Arm `fault` for kernels built on this thread until the guard drops.
pub fn inject(fault: Fault) -> FaultGuard {
    ARMED.with(|f| *f.borrow_mut() = Some(fault));
    FaultGuard(())
}

/// Like [`inject`], and also switches off the kernel's own consistency checks (the
/// comparison of ring and chain-segment vacuum energies), so that the fault reaches the
/// oracles. A mutation test uses both forms: one to show the kernel notices by itself, one
/// to show the oracle would notice if it did not.
pub fn inject_past_self_checks(fault: Fault) -> FaultGuard {
    UNCHECKED.with(|c| c.set(true));
    inject(fault)
}

/// Switch off the kernel's own consistency checks without planting a fault here, for a
/// mutation planted elsewhere (a flipped `C(m)` lives in the coefficient tables).
pub fn past_self_checks() -> FaultGuard {
    UNCHECKED.with(|c| c.set(true));
    FaultGuard(())
}

pub(crate) fn self_checks_enabled() -> bool {
    !UNCHECKED.with(std::cell::Cell::get)
}

pub(crate) fn armed() -> Option<Fault> {
    ARMED.with(|f| f.borrow().clone())
}
