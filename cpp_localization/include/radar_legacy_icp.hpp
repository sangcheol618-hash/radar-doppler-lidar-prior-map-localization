#pragma once
#include "sigma5.hpp"
namespace sigma5 {
class RadarLegacyICP {
public:
  explicit RadarLegacyICP(const Points &map);
  ~RadarLegacyICP();
  std::pair<M4, Json> align(const Points &query, const M4 &prediction) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace sigma5
