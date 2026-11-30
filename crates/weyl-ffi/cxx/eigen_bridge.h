// The C++ side of weyl-ffi's bridge to Eigen. One opaque handle and three functions;
// errors are C++ exceptions, which `cxx` turns into `Err` on the Rust side, so none
// crosses the boundary.
#pragma once

#include <cstddef>
#include <memory>

#include <Eigen/Dense>

#include "rust/cxx.h"

namespace weyl {

// The eigendecomposition of a real symmetric matrix.
class DenseSolver {
public:
  DenseSolver(std::size_t n, rust::Slice<const double> row_major);
  rust::Vec<double> eigenvalues() const;
  rust::Vec<double> eigenvector(std::size_t k) const;
  std::size_t dim() const;

private:
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver_;
};

std::unique_ptr<DenseSolver> new_dense_solver(std::size_t n, rust::Slice<const double> row_major);
rust::String eigen_version();

} // namespace weyl
