#include "voxel_raycaster.hpp"
#include <cmath>
#include <limits>
#include <unordered_set>
namespace sigma5 {
namespace {
struct Key {
  int x, y, z;
  bool operator==(const Key &b) const {
    return x == b.x && y == b.y && z == b.z;
  }
};
struct Hash {
  size_t operator()(const Key &k) const {
    size_t seed = 0;
    for (int v : {k.x, k.y, k.z})
      seed ^= std::hash<int>{}(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};
} // namespace
struct VoxelRaycaster::Impl {
  double resolution;
  std::unordered_set<Key, Hash> occupied;
  Impl(const Points &map, double r) : resolution(r) {
    if (!(r > 0) || !std::isfinite(r))
      throw std::invalid_argument("Invalid voxel size");
    for (const auto &p : map) {
      if (!p.allFinite())
        continue;
      occupied.insert({int(std::floor(p.x() / r)), int(std::floor(p.y() / r)),
                       int(std::floor(p.z() / r))});
    }
  }
};
VoxelRaycaster::VoxelRaycaster(const Points &map, double resolution)
    : impl(std::make_unique<Impl>(map, resolution)) {}
VoxelRaycaster::~VoxelRaycaster() = default;
std::vector<double> VoxelRaycaster::cast(const V3 &origin,
                                         const Points &directions,
                                         double minimum, double maximum) const {
  if (!origin.allFinite() || minimum < 0 || maximum <= minimum)
    throw std::invalid_argument("Invalid ray range");
  std::vector<double> result;
  const double inf = std::numeric_limits<double>::infinity();
  for (const auto &input : directions) {
    double hit = std::numeric_limits<double>::quiet_NaN();
    if (!input.allFinite() || input.norm() < 1e-12) {
      result.push_back(hit);
      continue;
    }
    V3 d = input.normalized(), start = origin + d * minimum;
    Eigen::Vector3i cell =
        (start / impl->resolution).array().floor().cast<int>();
    V3 next, step;
    Eigen::Vector3i sign;
    for (int j = 0; j < 3; ++j) {
      sign(j) = d(j) > 0 ? 1 : d(j) < 0 ? -1 : 0;
      step(j) = sign(j) ? impl->resolution / std::abs(d(j)) : inf;
      double boundary = (cell(j) + (sign(j) > 0 ? 1 : 0)) * impl->resolution;
      next(j) = sign(j) ? (boundary - origin(j)) / d(j) : inf;
    }
    double t = minimum;
    for (int n = 0; n < 10000 && t < maximum; ++n) {
      if (impl->occupied.count({cell.x(), cell.y(), cell.z()})) {
        hit = t;
        break;
      }
      double crossing = next.minCoeff();
      if (!std::isfinite(crossing))
        break;
      // Step all tied axes at edges/corners; do not invent side-cell hits.
      for (int j = 0; j < 3; ++j)
        if (next(j) <= crossing + 1e-10) {
          cell(j) += sign(j);
          next(j) += step(j);
        }
      t = crossing;
    }
    result.push_back(hit);
  }
  return result;
}
} // namespace sigma5
