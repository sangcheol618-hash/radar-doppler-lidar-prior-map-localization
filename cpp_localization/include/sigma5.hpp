#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <memory>
#include <nlohmann/json.hpp>
#include <vector>

namespace sigma5 {
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using M4 = Eigen::Matrix4d;
using M15 = Eigen::Matrix<double, 15, 15>;
using Vec15 = Eigen::Matrix<double, 15, 1>;
using Points = std::vector<V3>;
using Json = nlohmann::json;
M3 skew(const V3 &v);
Eigen::Quaterniond expq(const V3 &v);
V3 logq(Eigen::Quaterniond q);
struct Filter {
  V3 p, v, ba = V3::Zero(), bg = V3::Zero();
  Eigen::Quaterniond q;
  M15 P;
  size_t updates = 0;
  Filter(const V3 &p_, const V3 &v_, const Eigen::Vector4d &xyzw);
  void propagate(const V3 &a, const V3 &w, double dt);
  void radar(const V3 &measured, const V3 &gyro, const V3 &lever,
             const V3 &sigma);
  Json pose_gate(const V3 &p_, const Eigen::Vector4d &xyzw,
                 const std::string &policy = "nis_angle15") const;
  void pose_update(const V3 &p_, const Eigen::Vector4d &xyzw);
  void update(const Eigen::VectorXd &residual, const Eigen::MatrixXd &H,
              const Eigen::MatrixXd &noise);
  Eigen::Vector4d quaternion() const { return q.coeffs(); }
};
Json irls(const Eigen::MatrixXd &points, int iterations = 1000,
          bool single_precision = false);
V3 irls_float(Eigen::MatrixXd &A, const Eigen::VectorXd &b, int iterations,
              bool &converged, int &k, Eigen::VectorXd &residual,
              Eigen::VectorXd &w);
Points voxel(const Points &points, double size = .2);
struct ICPResult {
  M4 T = M4::Identity();
  size_t count = 0;
  double fitness = 0, rmse = 0;
};
class Matcher {
public:
  explicit Matcher(const Points &points, bool downsample = true);
  ~Matcher();
  ICPResult align(const Points &source, const M4 &initial) const;
  const Points &target() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
struct Pose {
  double t;
  V3 p;
  Eigen::Quaterniond q;
};
Pose interpolate(const std::vector<Pose> &history, double t);
Points deskew(const Points &body, const std::vector<double> &times,
              const std::vector<Pose> &history, const Filter &f);
// Experimental map correction; never invoked by the frozen ROS2 baseline.
class RadarCorrespondenceMatcher {
public:
  explicit RadarCorrespondenceMatcher(const Points &map);
  ~RadarCorrespondenceMatcher();
  Json correct(const Points &query, const Points &heldout, const V3 &origin,
               int mode) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace sigma5
