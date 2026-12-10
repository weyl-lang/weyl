// The C++ side of weyl-ffi's bridge to ITensor (v3): a Pauli Hamiltonian as an MPO by
// AutoMPO, and its DMRG ground state. Errors are C++ exceptions, which `cxx` turns into
// `Err` on the Rust side.
#pragma once

#include <cstddef>
#include <cstdint>

#include "rust/cxx.h"

namespace weyl {

struct DmrgOutcome;

// Term t is coefficients[t] · Π_{o in offsets[t]..offsets[t+1]} σ^{axes[o]}_{sites[o]},
// axes 1 = X, 2 = Y, 3 = Z, sites counted from 0.
DmrgOutcome itensor_dmrg(std::size_t n_sites, rust::Slice<const double> coefficients,
                         rust::Slice<const std::uint64_t> offsets,
                         rust::Slice<const std::uint32_t> sites,
                         rust::Slice<const std::uint8_t> axes, std::size_t max_bond,
                         std::size_t sweeps, double cutoff, std::uint32_t seed);

} // namespace weyl
