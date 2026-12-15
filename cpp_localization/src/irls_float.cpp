// Match NumPy's float32 arithmetic and double DGELSD least-squares backend.
#include "sigma5.hpp"
#include <cblas.h>
#include <cmath>
#include <limits>
extern "C" void dgelsd_(const int *, const int *, const int *, double *,
                        const int *, double *, const int *, double *,
                        const double *, int *, double *, const int *, int *,
                        int *);
namespace sigma5 {
V3 irls_float(Eigen::MatrixXd &A, const Eigen::VectorXd &b, int iterations,
              bool &converged, int &k, Eigen::VectorXd &residual,
              Eigen::VectorXd &w) {
  const int m = A.rows(), n = 3, nrhs = 1, ldb = std::max(m, n);
  int rank, info, lwork = -1;
  std::vector<float> Af(m * 3), bf(m), rf(m), weights(m);
  float velocity[3], next[3];
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < 3; ++j)
      Af[3 * i + j] = float(A(i, j));
    bf[i] = float(b(i));
  }
  Eigen::MatrixXd Aw = A;
  Eigen::VectorXd bw = Eigen::VectorXd::Zero(ldb);
  bw.head(m) = b;
  double s[3], query,
      rcond = std::max(m, n) * std::numeric_limits<double>::epsilon();
  std::vector<int> iwork(1000);
  dgelsd_(&m, &n, &nrhs, Aw.data(), &m, bw.data(), &ldb, s, &rcond, &rank,
          &query, &lwork, iwork.data(), &info);
  if (info)
    throw std::runtime_error("DGELSD workspace query failed");
  lwork = int(query);
  std::vector<double> work(lwork);
  auto solve = [&](float *output) {
    dgelsd_(&m, &n, &nrhs, Aw.data(), &m, bw.data(), &ldb, s, &rcond, &rank,
            work.data(), &lwork, iwork.data(), &info);
    if (info)
      throw std::runtime_error("DGELSD failed");
    for (int j = 0; j < 3; ++j)
      output[j] = float(bw(j));
  };
  Aw = A;
  bw.head(m) = b;
  solve(velocity);
  converged = false;
  auto compute_residual = [&]() {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, m, 3, 1.f, Af.data(), 3, velocity,
                1, 0.f, rf.data(), 1);
    for (int i = 0; i < m; ++i) {
      rf[i] = rf[i] - bf[i];
      weights[i] = 1.f / (std::fabs(rf[i]) + 1e-5f);
    }
  };
  for (k = 0; k < iterations; ++k) {
    compute_residual();
    for (int i = 0; i < m; ++i) {
      float root = std::sqrt(weights[i]);
      for (int j = 0; j < 3; ++j)
        Aw(i, j) = float(Af[3 * i + j] * root);
      bw(i) = float(bf[i] * root);
    }
    solve(next);
    float a = next[0] - velocity[0], bb = next[1] - velocity[1],
          c = next[2] - velocity[2];
    float difference = std::sqrt((a * a + bb * bb) + c * c);
    float norm =
        std::sqrt((velocity[0] * velocity[0] + velocity[1] * velocity[1]) +
                  velocity[2] * velocity[2]);
    for (int j = 0; j < 3; ++j)
      velocity[j] = next[j];
    if (difference <= 1e-6 * (1. + double(norm))) {
      converged = true;
      break;
    }
  }
  compute_residual();
  residual.resize(m);
  w.resize(m);
  for (int i = 0; i < m; ++i) {
    residual(i) = rf[i];
    w(i) = weights[i];
  }
  return V3(velocity[0], velocity[1], velocity[2]);
}
} // namespace sigma5
