#include "radar_legacy_icp.hpp"
#include <iostream>
using namespace sigma5;
int main() {
  Points source, target;
  V3 shift(.03, -.02, .01);
  for (int x=0;x<5;++x)
    for (int y=0;y<5;++y)
      for (int z=0;z<3;++z) {
        source.emplace_back(.6*x,.6*y,.6*z);
        target.push_back(source.back()+shift);
      }
  RadarLegacyICP matcher(target);
  auto [pose,row]=matcher.align(source,M4::Identity());
  if (!row["quality_accepted"].get<bool>() || (pose.block<3,1>(0,3)-shift).norm()>1e-5)
    throw std::runtime_error("Synthetic original ICP correction failed: "+row.dump());
  auto [empty,rejected]=matcher.align({},M4::Identity());
  if (rejected["quality_accepted"].get<bool>() || !empty.isApprox(M4::Identity()))
    throw std::runtime_error("Insufficient query failed");
  std::cout << "PASS: original small_gicp ICP known shift and insufficient query\n";
}
