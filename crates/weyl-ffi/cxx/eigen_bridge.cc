#include "weyl-ffi/cxx/eigen_bridge.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace weyl {

DenseSolver::DenseSolver(std::size_t n, rust::Slice<const double> row_major) {
  const std::string shape = std::to_string(n) + " x " + std::to_string(n);
  if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
    throw std::invalid_argument("a " + shape + " matrix has more entries than std::size_t counts");
  }
  if (row_major.size() != n * n) {
    throw std::invalid_argument("expected " + std::to_string(n * n) + " entries for a " + shape +
                                " matrix, got " + std::to_string(row_major.size()));
  }
  if (n == 0) {
    solver_.compute(Eigen::MatrixXd(0, 0));
    return;
  }
  Eigen::MatrixXd a(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double x = row_major[i * n + j];
      if (!std::isfinite(x)) {
        throw std::invalid_argument("the matrix has an entry that is not finite");
      }
      a(i, j) = x;
    }
  }
  const double scale = a.cwiseAbs().maxCoeff();
  if (scale > 0.0 && (a - a.transpose()).cwiseAbs().maxCoeff() > 1e-12 * scale) {
    throw std::invalid_argument("the matrix is not symmetric");
  }
  solver_.compute(a);
  if (solver_.info() != Eigen::Success) {
    throw std::runtime_error("Eigen's self-adjoint eigensolver did not converge");
  }
}

rust::Vec<double> DenseSolver::eigenvalues() const {
  rust::Vec<double> out;
  const auto &values = solver_.eigenvalues();
  out.reserve(values.size());
  for (Eigen::Index i = 0; i < values.size(); ++i) {
    out.push_back(values(i));
  }
  return out;
}

rust::Vec<double> DenseSolver::eigenvector(std::size_t k) const {
  const auto &vectors = solver_.eigenvectors();
  if (k >= static_cast<std::size_t>(vectors.cols())) {
    throw std::out_of_range("there is no eigenvector " + std::to_string(k));
  }
  rust::Vec<double> out;
  out.reserve(vectors.rows());
  for (Eigen::Index i = 0; i < vectors.rows(); ++i) {
    out.push_back(vectors(i, static_cast<Eigen::Index>(k)));
  }
  return out;
}

std::size_t DenseSolver::dim() const { return static_cast<std::size_t>(solver_.eigenvalues().size()); }

std::unique_ptr<DenseSolver> new_dense_solver(std::size_t n, rust::Slice<const double> row_major) {
  return std::make_unique<DenseSolver>(n, row_major);
}

rust::String eigen_version() {
  return rust::String(std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." +
                      std::to_string(EIGEN_MINOR_VERSION));
}

} // namespace weyl
