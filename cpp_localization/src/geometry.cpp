#include "sigma5.hpp"
#include <algorithm>
#include <cmath>
#include <nanoflann.hpp>
#include <unordered_map>

namespace sigma5 {
struct Hash {
  size_t operator()(const Eigen::Vector3i &v) const {
    size_t seed = 0;
    for (int i = 0; i < 3; ++i)
      seed ^= std::hash<int>{}(v(i)) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};
Points voxel(const Points &pts, double size) {
  if (pts.empty())
    return {};
  V3 lower = pts.front();
  for (auto &p : pts)
    lower = lower.cwiseMin(p);
  lower -= V3::Constant(size * .5);
  struct Acc {
    V3 sum = V3::Zero();
    int n = 0;
  };
  std::unordered_map<Eigen::Vector3i, Acc, Hash> bins;
  for (auto &p : pts) {
    Eigen::Vector3i key = ((p - lower) / size).array().floor().cast<int>();
    auto &a = bins[key];
    a.sum += p;
    ++a.n;
  }
  Points out;
  out.reserve(bins.size());
  for (auto &kv : bins)
    out.push_back(kv.second.sum / kv.second.n);
  return out;
}
struct Matcher::Impl {
  Points points;
  size_t kdtree_get_point_count() const { return points.size(); }
  double kdtree_get_pt(size_t i, size_t dim) const { return points[i](dim); }
  template <class BBOX> bool kdtree_get_bbox(BBOX &) const { return false; }
  using Tree = nanoflann::KDTreeSingleIndexAdaptor<
      nanoflann::L2_Simple_Adaptor<double, Impl>, Impl, 3, size_t>;
  Tree tree;
  Impl(Points p)
      : points(std::move(p)),
        tree(3, *this, nanoflann::KDTreeSingleIndexAdaptorParams(15)) {
    tree.buildIndex();
  }
};
Matcher::Matcher(const Points &pts, bool downsample)
    : impl(std::make_unique<Impl>(downsample ? voxel(pts) : pts)) {
  if (impl->points.empty())
    throw std::runtime_error("Empty map");
}
Matcher::~Matcher() = default;
const Points &Matcher::target() const { return impl->points; }
ICPResult Matcher::align(const Points &raw, const M4 &initial) const {
  Points src = voxel(raw);
  ICPResult result;
  result.T = initial;
  if (src.empty())
    return result;
  for (auto &p : src)
    p = initial.block<3, 3>(0, 0) * p + initial.block<3, 1>(0, 3);
  std::vector<std::pair<size_t, size_t>> pairs;
  auto associate = [&]() {
    pairs.clear();
    double sum = 0;
    for (size_t i = 0; i < src.size(); ++i) {
      size_t j;
      double d;
      impl->tree.knnSearch(src[i].data(), 1, &j, &d);
      if (d < 1.) {
        pairs.emplace_back(i, j);
        sum += d;
      }
    }
    result.count = pairs.size();
    result.fitness = double(pairs.size()) / src.size();
    result.rmse = pairs.empty() ? 0 : std::sqrt(sum / pairs.size());
  };
  associate();
  for (int it = 0; it < 30; ++it) {
    M4 update = M4::Identity();
    if (!pairs.empty()) {
      Eigen::Matrix<double, 3, Eigen::Dynamic> a(3, pairs.size()),
          b(3, pairs.size());
      for (size_t i = 0; i < pairs.size(); ++i) {
        a.col(i) = src[pairs[i].first];
        b.col(i) = impl->points[pairs[i].second];
      }
      update = Eigen::umeyama(a, b, false);
    }
    result.T = (update * result.T).eval();
    for (auto &p : src)
      p = update.block<3, 3>(0, 0) * p + update.block<3, 1>(0, 3);
    double fitness = result.fitness, rmse = result.rmse;
    associate();
    if (std::abs(result.fitness - fitness) < 1e-6 &&
        std::abs(result.rmse - rmse) < 1e-6)
      break;
  }
  return result;
}
Pose interpolate(const std::vector<Pose> &h, double t) {
  if (h.empty() || t < h.front().t || t > h.back().t)
    throw std::runtime_error("Pose interpolation lacks coverage");
  auto right = std::upper_bound(
      h.begin(), h.end(), t, [](double x, const Pose &p) { return x < p.t; });
  if (right == h.begin())
    return h.front();
  if (right == h.end())
    return h.back();
  auto &b = *right;
  auto &a = *(right - 1);
  double f = (t - a.t) / (b.t - a.t);
  return {t, a.p + f * (b.p - a.p), a.q.slerp(f, b.q).normalized()};
}
Points deskew(const Points &body, const std::vector<double> &times,
              const std::vector<Pose> &h, const Filter &f) {
  Points out;
  out.reserve(body.size());
  for (size_t i = 0; i < body.size(); ++i) {
    Pose p = interpolate(h, times[i]);
    out.push_back(f.q.conjugate() * (p.q * body[i] + p.p - f.p));
  }
  return out;
}
} // namespace sigma5
