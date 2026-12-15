#include "sigma5.hpp"
#include <cmath>
#include <limits>

namespace sigma5 {
M3 skew(const V3 &v) {
  M3 m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}
Eigen::Quaterniond expq(const V3 &v) {
  double a = v.norm();
  if (a < 1e-12) {
    Eigen::Quaterniond q(1., v.x() / 2, v.y() / 2, v.z() / 2);
    return q.normalized();
  }
  return Eigen::Quaterniond(Eigen::AngleAxisd(a, v / a));
}
V3 logq(Eigen::Quaterniond q) {
  q.normalize();
  if (q.w() < 0)
    q.coeffs() *= -1;
  double n = q.vec().norm();
  if (n < 1e-12)
    return 2 * q.vec();
  return q.vec() * (2 * std::atan2(n, q.w()) / n);
}
Filter::Filter(const V3 &p_, const V3 &v_, const Eigen::Vector4d &xyzw)
    : p(p_), v(v_), q(xyzw.w(), xyzw.x(), xyzw.y(), xyzw.z()) {
  q.normalize();
  P.setZero();
  double vars[] = {.0001, .0025, std::pow(M_PI / 180, 2), .04, .0004};
  for (int i = 0; i < 5; ++i)
    P.block<3, 3>(3 * i, 3 * i) = M3::Identity() * vars[i];
}
void Filter::propagate(const V3 &accel, const V3 &gyro, double dt) {
  if (dt < 0 || !std::isfinite(dt))
    throw std::runtime_error("Invalid propagation dt");
  V3 a = accel - ba, w = gyro - bg;
  M3 C = (q * expq(w * dt / 2)).toRotationMatrix();
  V3 world_a = C * a + V3(0, 0, -9.81);
  p += v * dt + .5 * world_a * dt * dt;
  v += world_a * dt;
  q = (q * expq(w * dt)).normalized();
  M15 F = M15::Zero();
  F.block<3, 3>(0, 3) = M3::Identity();
  F.block<3, 3>(3, 6) = -C * skew(a);
  F.block<3, 3>(3, 9) = -C;
  F.block<3, 3>(6, 6) = -skew(w);
  F.block<3, 3>(6, 12) = -M3::Identity();
  M15 Phi = M15::Identity() + F * dt + .5 * (F * F) * dt * dt;
  M15 Q = M15::Zero();
  double vars[] = {0, .01, .0001, .000001, .00000001};
  for (int i = 0; i < 5; ++i)
    Q.block<3, 3>(3 * i, 3 * i) = M3::Identity() * vars[i] * dt;
  P = (Phi * P * Phi.transpose() + Q).eval();
}
void Filter::update(const Eigen::VectorXd &residual, const Eigen::MatrixXd &H,
                    const Eigen::MatrixXd &noise) {
  Eigen::MatrixXd S = H * P * H.transpose() + noise;
  Eigen::MatrixXd K = S.partialPivLu().solve(H * P).transpose();
  Vec15 dx = K * residual;
  p += dx.segment<3>(0);
  v += dx.segment<3>(3);
  q = (q * expq(dx.segment<3>(6))).normalized();
  ba += dx.segment<3>(9);
  bg += dx.segment<3>(12);
  M15 A = M15::Identity() - K * H;
  P = (A * P * A.transpose() + K * noise * K.transpose()).eval();
  M15 reset = M15::Identity();
  reset.block<3, 3>(6, 6) -= .5 * skew(dx.segment<3>(6));
  P = (reset * P * reset.transpose()).eval();
  P = ((P + P.transpose()) / 2).eval();
}
void Filter::radar(const V3 &measured, const V3 &gyro, const V3 &lever,
                   const V3 &sigma) {
  M3 C = q.toRotationMatrix();
  V3 vb = C.transpose() * v;
  Eigen::Matrix<double, 3, 15> H = Eigen::Matrix<double, 3, 15>::Zero();
  H.block<3, 3>(0, 3) = C.transpose();
  H.block<3, 3>(0, 6) = skew(vb);
  H.block<3, 3>(0, 12) = skew(lever);
  M3 noise = sigma.array().square().matrix().asDiagonal();
  update(measured - vb - (gyro - bg).cross(lever), H, noise);
  ++updates;
}
static void pose_measurement(const Filter &f, const V3 &p,
                             const Eigen::Vector4d &xyzw, Eigen::VectorXd &r,
                             Eigen::MatrixXd &H, Eigen::MatrixXd &noise) {
  Eigen::Quaterniond q(xyzw.w(), xyzw.x(), xyzw.y(), xyzw.z());
  q.normalize();
  r.resize(6);
  r.head<3>() = p - f.p;
  r.tail<3>() = logq(f.q.conjugate() * q);
  H = Eigen::MatrixXd::Zero(6, 15);
  H.block<3, 3>(0, 0) = M3::Identity();
  H.block<3, 3>(3, 6) = M3::Identity();
  noise = Eigen::MatrixXd::Identity(6, 6);
  noise.block<3, 3>(0, 0) *= .01;
  noise.block<3, 3>(3, 3) *= std::pow(2 * M_PI / 180, 2);
}
Json Filter::pose_gate(const V3 &p, const Eigen::Vector4d &xyzw,
                       const std::string &policy) const {
  Eigen::VectorXd r;
  Eigen::MatrixXd H, noise;
  pose_measurement(*this, p, xyzw, r, H, noise);
  double nis = r.dot((H * P * H.transpose() + noise).partialPivLu().solve(r));
  double angle = r.tail<3>().norm() * 180 / M_PI;
  Json reason = nullptr;
  if (policy != "off" && (!std::isfinite(nis) || nis > 22.4577444848253))
    reason = "innovation_nis";
  else if (policy == "nis_angle15" && angle > 15)
    reason = "large_rotation_linearization_guard";
  return {{"innovation_nis", nis},
          {"innovation_nis_threshold", 22.4577444848253},
          {"innovation_rotation_deg", angle},
          {"innovation_policy", policy},
          {"innovation_accepted", reason.is_null()},
          {"innovation_reject_reason", reason}};
}
void Filter::pose_update(const V3 &p, const Eigen::Vector4d &xyzw) {
  Eigen::VectorXd r;
  Eigen::MatrixXd H, noise;
  pose_measurement(*this, p, xyzw, r, H, noise);
  update(r, H, noise);
}

Json irls(const Eigen::MatrixXd &points, int iterations,
          bool single_precision) {
  auto range = [&](int i) {
    if (!single_precision)
      return points.row(i).head<3>().norm();
    float x = points(i, 0), y = points(i, 1), z = points(i, 2);
    return double(std::sqrt((x * x + y * y) + z * z));
  };
  std::vector<int> ids;
  for (int i = 0; i < points.rows(); ++i) {
    double r = range(i);
    if (points.row(i).allFinite() && r > .5 && r < 30)
      ids.push_back(i);
  }
  Json result = {{"accepted", false}, {"filtered_points", ids.size()}};
  auto reject = [&](const char *s) {
    result["reason"] = s;
    return result;
  };
  if (ids.size() < 8)
    return reject("too_few_points");
  Eigen::MatrixXd A(ids.size(), 3);
  Eigen::VectorXd b(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    A.row(i) = points.row(ids[i]).head<3>().normalized();
    if (single_precision) {
      float r = range(ids[i]);
      for (int j = 0; j < 3; ++j)
        A(i, j) = float(float(points(ids[i], j)) / r);
    }
    b(i) = -points(ids[i], 4);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU |
                                               Eigen::ComputeThinV);
  if (svd.singularValues()(2) <=
      svd.singularValues()(0) * std::max(A.rows(), A.cols()) *
          (single_precision ? std::numeric_limits<float>::epsilon()
                            : std::numeric_limits<double>::epsilon()))
    return reject("rank_deficient");
  V3 v = svd.solve(b);
  Eigen::VectorXd residual, w;
  bool converged = false;
  int k = 0;
  if (single_precision)
    v = irls_float(A, b, iterations, converged, k, residual, w);
  else {
    for (; k < iterations; ++k) {
      residual = A * v - b;
      w = (residual.array().abs() + 1e-5).inverse();
      Eigen::MatrixXd Aw = A.array().colwise() * w.array().sqrt();
      Eigen::VectorXd bw = b.array() * w.array().sqrt();
      V3 next =
          Aw.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(bw);
      if ((next - v).norm() <= 1e-6 * (1 + v.norm())) {
        v = next;
        converged = true;
        break;
      }
      v = next;
    }
    residual = A * v - b;
    w = (residual.array().abs() + 1e-5).inverse();
  }
  std::vector<int> inliers;
  double residual2 = 0;
  for (int i = 0; i < residual.size(); ++i)
    if (std::abs(residual(i)) < (single_precision ? double(.3f) : .3)) {
      inliers.push_back(i);
      residual2 += residual(i) * residual(i);
    }
  result.update({{"radar_velocity", {v.x(), v.y(), v.z()}},
                 {"iterations", std::min(k + 1, iterations)},
                 {"converged", converged},
                 {"inliers", inliers.size()},
                 {"inlier_ratio", double(inliers.size()) / ids.size()},
                 {"l1_cost", residual.array().abs().sum()},
                 {"weight_min", w.minCoeff()},
                 {"weight_max", w.maxCoeff()}});
  if (inliers.size() < 8)
    return reject("too_few_inliers");
  Eigen::MatrixXd Ai(inliers.size(), 3);
  for (size_t i = 0; i < inliers.size(); ++i)
    Ai.row(i) = A.row(inliers[i]);
  Eigen::JacobiSVD<Eigen::MatrixXd> si(Ai, Eigen::ComputeThinV);
  auto s = si.singularValues();
  if (s(2) < 1e-8)
    return reject("rank_deficient_inliers");
  double condition =
      single_precision ? double(float(s(0)) / float(s(2))) : s(0) / s(2);
  auto sw = (A.array().colwise() * w.array().sqrt())
                .matrix()
                .jacobiSvd()
                .singularValues()
                .eval();
  double noise =
      std::max(.15194136 / std::sqrt(12.),
               std::sqrt(residual2 / std::max(1, int(inliers.size()) - 3)));
  M3 cov = si.matrixV() *
           (noise * noise / s.array().square()).matrix().asDiagonal() *
           si.matrixV().transpose();
  M3 inv = (A.transpose() * w.asDiagonal() * A).inverse();
  Json cj = Json::array(), ij = Json::array();
  for (int i = 0; i < 3; ++i) {
    cj.push_back({cov(i, 0), cov(i, 1), cov(i, 2)});
    ij.push_back({inv(i, 0), inv(i, 1), inv(i, 2)});
  }
  result.update({{"condition", condition},
                 {"weighted_design_condition", sw(0) / sw(2)},
                 {"covariance_approx_radar", cj},
                 {"inverse_weighted_information", ij},
                 {"residual_rms_mps", std::sqrt(residual2 / inliers.size())}});
  if (condition > 10)
    return reject("weak_geometry");
  result["accepted"] = true;
  result["reason"] = nullptr;
  return result;
}
} // namespace sigma5
