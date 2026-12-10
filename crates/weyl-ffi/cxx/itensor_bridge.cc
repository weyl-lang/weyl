#include "weyl-ffi/cxx/itensor_bridge.h"
#include "weyl-ffi/src/itensor.rs.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "itensor/all.h"

namespace weyl {

DmrgOutcome itensor_dmrg(std::size_t n_sites, rust::Slice<const double> coefficients,
                         rust::Slice<const std::uint64_t> offsets,
                         rust::Slice<const std::uint32_t> sites,
                         rust::Slice<const std::uint8_t> axes, std::size_t max_bond,
                         std::size_t sweeps, double cutoff, std::uint32_t seed) {
  using namespace itensor;
  if (n_sites == 0 || n_sites > INT_MAX) {
    throw std::invalid_argument("the chain needs between 1 and INT_MAX sites");
  }
  if (max_bond == 0 || max_bond > INT_MAX || sweeps == 0 || sweeps > INT_MAX) {
    throw std::invalid_argument("the bond dimension and sweep count must be positive ints");
  }
  if (!(std::isfinite(cutoff) && cutoff >= 0.0)) {
    throw std::invalid_argument("the cutoff must be finite and non-negative");
  }
  if (offsets.size() != coefficients.size() + 1 || offsets[0] != 0 ||
      offsets[offsets.size() - 1] != sites.size() || sites.size() != axes.size()) {
    throw std::invalid_argument("the term arrays do not describe one another");
  }
  auto chain = SpinHalf(static_cast<int>(n_sites), {"ConserveQNs=", false});
  auto ampo = AutoMPO(chain);
  for (std::size_t t = 0; t < coefficients.size(); ++t) {
    if (offsets[t] > offsets[t + 1]) {
      throw std::invalid_argument("term offsets decrease");
    }
    if (!std::isfinite(coefficients[t])) {
      throw std::invalid_argument("a coefficient is not finite");
    }
    SiteTermProd product;
    // ITensor's spin operators are S = σ / 2.
    double scale = 1.0;
    for (std::uint64_t o = offsets[t]; o < offsets[t + 1]; ++o) {
      if (sites[o] >= n_sites) {
        throw std::invalid_argument("a term acts on site " + std::to_string(sites[o]) +
                                    " of a " + std::to_string(n_sites) + "-site chain");
      }
      const char *name = axes[o] == 1 ? "Sx" : axes[o] == 2 ? "Sy" : axes[o] == 3 ? "Sz" : nullptr;
      if (name == nullptr) {
        throw std::invalid_argument("a Pauli axis is not 1, 2 or 3");
      }
      product.emplace_back(name, static_cast<int>(sites[o]) + 1);
      scale *= 2.0;
    }
    if (product.empty()) {
      throw std::invalid_argument("identity terms are added on the Rust side");
    }
    ampo.add(HTerm(Cplx(coefficients[t] * scale, 0.0), product));
  }
  auto H = toMPO(ampo);
  // `randomMPS(sites, m)` draws from std::random_device; the product-state version
  // draws from the generator `seedRNG` sets, so the seed fixes the run.
  seedRNG(static_cast<int>(seed & 0x7fffffff) | 1);
  auto start = InitState(chain);
  for (int i = 1; i <= static_cast<int>(n_sites); ++i) {
    start.set(i, i % 2 == 1 ? "Up" : "Dn");
  }
  auto psi0 = randomMPS(start);
  auto schedule = Sweeps(static_cast<int>(sweeps));
  schedule.maxdim() = 10, 20, 50, 100, static_cast<int>(max_bond);
  for (int s = 1; s <= schedule.nsweep(); ++s) {
    schedule.setmaxdim(s, std::min(schedule.maxdim(s), static_cast<int>(max_bond)));
  }
  schedule.cutoff() = cutoff;
  // Early noise lets a run without conserved charges leave the magnetization sector
  // of its random start.
  schedule.noise() = 1E-3, 1E-4, 1E-5, 1E-6, 1E-7, 1E-8, 1E-10, 0.0;
  auto [energy, psi] = dmrg(H, psi0, schedule, {"Silent=", true});
  const double h2 = innerC(H, psi, H, psi).real();
  DmrgOutcome out;
  out.energy = energy;
  out.variance = h2 - energy * energy;
  out.max_bond = static_cast<std::size_t>(maxLinkDim(psi));
  return out;
}

} // namespace weyl
