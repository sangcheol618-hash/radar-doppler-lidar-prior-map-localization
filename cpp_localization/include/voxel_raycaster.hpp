#pragma once
#include "sigma5.hpp"
namespace sigma5 {
class VoxelRaycaster {
public:
  VoxelRaycaster(const Points &map, double resolution);
  ~VoxelRaycaster();
  std::vector<double> cast(const V3 &origin, const Points &unit_directions,
                           double minimum = .5, double maximum = 30.) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace sigma5
