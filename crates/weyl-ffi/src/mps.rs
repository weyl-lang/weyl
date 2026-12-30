//! Pauli Hamiltonians handed to matrix-product-state codes: the operator as a flat sum
//! of Pauli strings with `f64` complex coefficients, and from it a runnable TeNPy
//! (Python) or ITensors.jl (Julia) script that finds the DMRG ground state and prints
//! its energy as one line of JSON, `{"energy": …}`.
//!
//! DMRG works on the whole Hilbert space, so only kernels over the full basis are
//! exported: a sector given by an explicit state list has no conserved charge for the
//! MPS code to impose. A [`PauliHamiltonian`] can also be built directly, for chains
//! longer than any explicit basis. Site `i` of the kernel is site `i` of the chain
//! (`i + 1` in Julia), and `X`, `Y`, `Z` are the Pauli matrices.

use weyl_canonical::{PauliAxis, Phase};
use weyl_num::Rational;
use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

/// `Σ_t c_t · P_t + shift` on a chain of `sites` spin-½ sites.
/// A non-identity term: its coefficient `(re, im)` and `[(site, axis)]`.
pub type PauliTermF64 = ((f64, f64), Vec<(u32, PauliAxis)>);

#[derive(Debug, Clone, PartialEq)]
pub struct PauliHamiltonian {
    pub sites: u32,
    /// The identity terms, `(re, im)`.
    pub shift: (f64, f64),
    /// One `(coefficient (re, im), [(site, axis)])` per non-identity term, sites
    /// increasing within a term.
    pub terms: Vec<PauliTermF64>,
}

impl PauliHamiltonian {
    /// Every coefficient real: the operator is Hermitian.
    pub fn is_hermitian(&self) -> bool {
        self.shift.1 == 0.0 && self.terms.iter().all(|((_, im), _)| *im == 0.0)
    }

    /// A Hermitian operator on at least one site, every coefficient finite and every
    /// term on sites of the chain, increasing: what the DMRG codes accept.
    pub fn checked(&self) -> Result<&Self, FfiError> {
        if !self.is_hermitian() {
            return Err(failure(
                "DMRG needs a Hermitian operator; a term has an imaginary coefficient",
            ));
        }
        if self.sites == 0 {
            return Err(failure("the chain has no sites"));
        }
        if !self.shift.0.is_finite() {
            return Err(failure("the identity coefficient is not finite"));
        }
        for ((re, _), word) in &self.terms {
            if !re.is_finite() {
                return Err(failure("a coefficient is not finite"));
            }
            if word.is_empty() {
                return Err(failure("identity terms belong in the shift"));
            }
            if word.iter().any(|(site, _)| *site >= self.sites)
                || word.windows(2).any(|pair| pair[0].0 >= pair[1].0)
            {
                return Err(failure(format!(
                    "a term's sites are not distinct, increasing sites of the {}-site chain",
                    self.sites
                )));
            }
        }
        Ok(self)
    }

    /// The [checked](Self::checked) Hermitian operator with equal strings merged
    /// exactly, in order of first appearance, and zero sums dropped. A directly built
    /// operator may repeat a string; summing in `f64` could cancel `2^53 + 1 − 2^53` to
    /// zero, so each sum is formed in rationals and rounded to `f64` once.
    pub(crate) fn merged(&self) -> Result<Self, FfiError> {
        let h = self.checked()?;
        let exact = |x: f64| Rational::from_f64_exact(x).expect("checked: finite");
        let mut index = std::collections::HashMap::new();
        let mut sums: Vec<(Rational, &Vec<(u32, PauliAxis)>)> = Vec::new();
        for ((re, _), word) in &h.terms {
            let slot = *index.entry(word).or_insert_with(|| {
                sums.push((Rational::zero(), word));
                sums.len() - 1
            });
            sums[slot].0 = &sums[slot].0 + &exact(*re);
        }
        let terms = sums
            .into_iter()
            .filter(|(sum, _)| !sum.is_zero())
            .map(|(sum, word)| {
                let re = sum.to_f64();
                if re.is_finite() {
                    Ok(((re, 0.0), word.clone()))
                } else {
                    Err(failure("a merged coefficient is out of the f64 range"))
                }
            })
            .collect::<Result<_, FfiError>>()?;
        Ok(Self {
            sites: h.sites,
            shift: h.shift,
            terms,
        })
    }

    /// The ground-state energy when no DMRG run is needed, with the reason: an operator
    /// of identity terms only, or one on a single site (which the DMRG codes refuse),
    /// `shift + c_x X + c_y Y + c_z Z` with lowest eigenvalue `shift − |c|`. The
    /// operator is [merged](Self::merged), so a single site has one term per axis.
    pub(crate) fn closed_form(&self) -> Option<(f64, &'static str)> {
        if self.terms.is_empty() {
            return Some((
                self.shift.0,
                "The operator has only identity terms: every state is a ground state",
            ));
        }
        if self.sites == 1 {
            let mut field = [0.0f64; 3];
            for ((re, _), word) in &self.terms {
                for (_, axis) in word {
                    let slot = match axis {
                        PauliAxis::X => 0,
                        PauliAxis::Y => 1,
                        PauliAxis::Z => 2,
                    };
                    field[slot] += re;
                }
            }
            let norm = field[0].hypot(field[1]).hypot(field[2]);
            return Some((
                self.shift.0 - norm,
                "The operator acts on a single site, shift + c·σ with lowest eigenvalue shift − |c|",
            ));
        }
        None
    }

    /// A TeNPy script for the DMRG ground state of the operator, which must be
    /// Hermitian; `description` heads the script.
    pub fn tenpy_script(
        &self,
        description: &str,
        options: DmrgOptions,
    ) -> Result<String, FfiError> {
        options.check()?;
        let h = self.merged()?;
        if let Some((energy, reason)) = h.closed_form() {
            return Ok(format!(
                r#""""Ground-state energy of {description}, generated by weyl.

{reason}, so no DMRG run is needed. Prints {{"energy": E}} as one JSON line."""

import json

print(json.dumps({{"energy": {energy}}}))
"#,
                description = description.replace('"', "'").replace('\n', " "),
                energy = literal(energy),
            ));
        }
        let mut terms = String::new();
        for ((re, _), word) in &h.terms {
            let ops: Vec<String> = word
                .iter()
                .map(|(site, axis)| {
                    format!("({site}, \"Sigma{}\")", axis_name(*axis).to_lowercase())
                })
                .collect();
            terms.push_str(&format!("    ({}, ({},)),\n", literal(*re), ops.join(", ")));
        }
        Ok(format!(
            r#""""DMRG ground state of {description}, generated by weyl.

Prints {{"energy": E}} as one JSON line. Needs TeNPy (physics-tenpy)."""

import json

from tenpy.algorithms import dmrg
from tenpy.models.lattice import Chain
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

N_SITES = {sites}
ENERGY_SHIFT = {shift}
# (coefficient, ((site, Pauli operator), ...)), sites counted from 0.
TERMS = [
{terms}]


class WeylModel(CouplingMPOModel):
    def init_sites(self, model_params):
        return SpinHalfSite(conserve=None)

    def init_lattice(self, model_params):
        return Chain(N_SITES, self.init_sites(model_params), bc="open", bc_MPS="finite")

    def init_terms(self, model_params):
        for strength, ops in TERMS:
            self.add_local_term(strength, [(name, [site, 0]) for site, name in ops])


def main():
    model = WeylModel({{}})
    start = ["up" if i % 2 == 0 else "down" for i in range(N_SITES)]
    psi = MPS.from_product_state(model.lat.mps_sites(), start, bc="finite")
    info = dmrg.run(psi, model, {{
        "mixer": True,
        "max_E_err": 1.0e-12,
        "min_sweeps": 2,
        "max_sweeps": {sweeps},
        "trunc_params": {{"chi_max": {max_bond}, "svd_min": {cutoff}}},
    }})
    print(json.dumps({{"energy": float(info["E"]) + ENERGY_SHIFT}}))


if __name__ == "__main__":
    main()
"#,
            description = description.replace('"', "'").replace('\n', " "),
            sites = h.sites,
            shift = literal(h.shift.0),
            sweeps = options.sweeps,
            max_bond = options.max_bond,
            cutoff = literal(options.cutoff),
        ))
    }

    /// An ITensors.jl script for the DMRG ground state of the operator, which must be
    /// Hermitian; `description` heads the script.
    pub fn itensor_script(
        &self,
        description: &str,
        options: DmrgOptions,
    ) -> Result<String, FfiError> {
        options.check()?;
        let h = self.merged()?;
        if let Some((energy, reason)) = h.closed_form() {
            return Ok(format!(
                r#"# Ground-state energy of {description}, generated by weyl.
# {reason}, so no DMRG run is needed. Prints {{"energy": E}} as one JSON line.

println("{{\"energy\": ", {energy}, "}}")
"#,
                description = description.replace('\n', " "),
                energy = literal(energy),
            ));
        }
        let mut terms = String::new();
        for ((re, _), word) in &h.terms {
            let ops: Vec<String> = word
                .iter()
                .map(|(site, axis)| format!("\"{}\", {}", axis_name(*axis), site + 1))
                .collect();
            terms.push_str(&format!("os += {}, {}\n", literal(*re), ops.join(", ")));
        }
        Ok(format!(
            r#"# DMRG ground state of {description}, generated by weyl.
# Prints {{"energy": E}} as one JSON line. Needs ITensors and ITensorMPS.

using ITensors, ITensorMPS

const N_SITES = {sites}
const ENERGY_SHIFT = {shift}

sites = siteinds("Qubit", N_SITES)
os = OpSum()
# Sites counted from 1; "X", "Y", "Z" are the Pauli matrices.
{terms}H = MPO(os, sites)
psi0 = random_mps(sites; linkdims = 8)
energy, psi = dmrg(H, psi0; nsweeps = {sweeps}, maxdim = {max_bond}, cutoff = {cutoff}, outputlevel = 0)
println("{{\"energy\": ", energy + ENERGY_SHIFT, "}}")
"#,
            description = description.replace('\n', " "),
            sites = h.sites,
            shift = literal(h.shift.0),
            sweeps = options.sweeps,
            max_bond = options.max_bond,
            cutoff = literal(options.cutoff),
        ))
    }
}

/// Settings of the generated DMRG run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmrgOptions {
    /// The largest bond dimension.
    pub max_bond: usize,
    pub sweeps: usize,
    /// Discarded singular values below this are dropped.
    pub cutoff: f64,
}

impl Default for DmrgOptions {
    fn default() -> Self {
        Self {
            max_bond: 200,
            // An upper bound: TeNPy stops once the energy settles; without conserved
            // charges a run may need many sweeps to leave the start's magnetization.
            sweeps: 60,
            cutoff: 1e-12,
        }
    }
}

fn failure(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "mps",
        message: message.into(),
    }
}

/// A finite `f64` as a literal both Python and Julia read back exactly.
fn literal(x: f64) -> String {
    // `{:?}` prints the shortest representation that round-trips, always with a
    // decimal point or an exponent.
    format!("{x:?}")
}

impl DmrgOptions {
    pub(crate) fn check(&self) -> Result<(), FfiError> {
        if self.max_bond == 0 || self.sweeps == 0 {
            return Err(failure(
                "DMRG needs a positive bond dimension and sweep count",
            ));
        }
        if !(self.cutoff.is_finite() && self.cutoff >= 0.0) {
            return Err(failure(
                "the truncation cutoff must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

impl Kernels {
    /// The Pauli operator of a matvec kernel over the full basis, terms on the same
    /// string merged and zero terms dropped.
    pub fn pauli_hamiltonian(&self, index: usize) -> Result<PauliHamiltonian, FfiError> {
        let kernel = self.get(index)?;
        let TirKernel::MatVec {
            basis,
            terms,
            precision,
        } = kernel
        else {
            return Err(FfiError::Kind {
                expected: "matvec kernel",
                found: crate::kind(kernel),
            });
        };
        if *precision != weyl_tir::Precision::F64 {
            return Err(FfiError::Precision);
        }
        let full = u32::try_from(basis.states.len())
            .ok()
            .and_then(|d| d.checked_ilog2())
            == Some(basis.n_qubits)
            && basis.states.len().is_power_of_two()
            && basis.states.iter().enumerate().all(|(i, &s)| s == i as u64);
        if !full {
            return Err(failure(format!(
                "the kernel acts on the sector {:?}; matrix-product-state export needs the full basis",
                basis.label
            )));
        }
        // Equal strings are merged exactly, so a cancellation is never decided by
        // rounding; each final coefficient is rounded to `f64` once.
        type Exact = (Rational, Rational);
        let mut merged: Vec<(Exact, Vec<(u32, PauliAxis)>)> = Vec::new();
        let mut identity: Exact = (Rational::zero(), Rational::zero());
        for term in terms {
            let c = term.coeff.clone();
            let value = match term.phase {
                Phase::One => (c, Rational::zero()),
                Phase::I => (Rational::zero(), c),
                Phase::MinusOne => (-c, Rational::zero()),
                Phase::MinusI => (Rational::zero(), -c),
            };
            let mut word: Vec<(u32, PauliAxis)> = term.word.entries().collect();
            word.sort_by_key(|(site, _)| *site);
            if let Some((site, _)) = word.iter().find(|(site, _)| *site >= basis.n_qubits) {
                return Err(failure(format!(
                    "a term acts on site {site} of a {}-site chain",
                    basis.n_qubits
                )));
            }
            let slot = if word.is_empty() {
                &mut identity
            } else if let Some(index) = merged.iter().position(|(_, w)| *w == word) {
                &mut merged[index].0
            } else {
                merged.push(((Rational::zero(), Rational::zero()), word));
                &mut merged.last_mut().expect("just pushed").0
            };
            slot.0 = &slot.0 + &value.0;
            slot.1 = &slot.1 + &value.1;
        }
        let rounded = |(re, im): &Exact| -> Result<(f64, f64), FfiError> {
            let value = (re.to_f64(), im.to_f64());
            if value.0.is_finite() && value.1.is_finite() {
                Ok(value)
            } else {
                Err(failure("a coefficient is out of the f64 range"))
            }
        };
        let shift = rounded(&identity)?;
        let merged = merged
            .iter()
            .filter(|((re, im), _)| !re.is_zero() || !im.is_zero())
            .map(|(value, word)| Ok((rounded(value)?, word.clone())))
            .collect::<Result<Vec<PauliTermF64>, FfiError>>()?;
        Ok(PauliHamiltonian {
            sites: basis.n_qubits,
            shift,
            terms: merged,
        })
    }

    /// A TeNPy script for the DMRG ground state of a Hermitian matvec kernel.
    pub fn tenpy_script(&self, index: usize, options: DmrgOptions) -> Result<String, FfiError> {
        self.pauli_hamiltonian(index)?
            .tenpy_script(&self.describe(index)?, options)
    }

    /// An ITensors.jl script for the DMRG ground state of a Hermitian matvec kernel.
    pub fn itensor_script(&self, index: usize, options: DmrgOptions) -> Result<String, FfiError> {
        self.pauli_hamiltonian(index)?
            .itensor_script(&self.describe(index)?, options)
    }
}

fn axis_name(axis: PauliAxis) -> &'static str {
    match axis {
        PauliAxis::X => "X",
        PauliAxis::Y => "Y",
        PauliAxis::Z => "Z",
    }
}
