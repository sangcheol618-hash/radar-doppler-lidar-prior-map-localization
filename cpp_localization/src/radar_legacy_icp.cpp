#include "radar_legacy_icp.hpp"
#include <small_gicp/registration/registration_helper.hpp>
namespace sigma5 {
struct RadarLegacyICP::Impl {
  small_gicp::PointCloud::Ptr target;
  std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> tree;
  explicit Impl(const Points &map) {
    std::tie(target, tree) = small_gicp::preprocess_points(map, .25, 10, 4);
  }
};
RadarLegacyICP::RadarLegacyICP(const Points &map)
    : impl(std::make_unique<Impl>(map)) {}
RadarLegacyICP::~RadarLegacyICP() = default;
std::pair<M4, Json> RadarLegacyICP::align(const Points &query,
                                          const M4 &prediction) const {
  Json row = {{"accepted", false},
              {"reason", "too_few_points"},
              {"raw_points", query.size()},
              {"quality_accepted", false}};
  if (query.size() < 20)
    return {prediction, row};
  auto [source, tree] = small_gicp::preprocess_points(query, .25, 10, 4);
  row["query_points"] = source->size();
  if (source->size() < 20)
    return {prediction, row};
  // Diagnostic-only scores include capped cost over ALL source points so that
  // losing correspondences cannot silently improve the reported cost.
  auto score = [&](const M4 &pose) {
    size_t support = 0;
    double sum = 0., capped_sum = 0.;
    for (size_t i = 0; i < source->size(); ++i) {
      Eigen::Vector4d point = pose * source->point(i);
      size_t index;
      double squared;
      impl->tree->nearest_neighbor_search(point, &index, &squared);
      capped_sum += std::min(squared, .25);
      if (squared <= .25) {
        ++support;
        sum += squared;
      }
    }
    return Json{{"support", support},
                {"fitness", double(support) / source->size()},
                {"supported_rmse_m",
                 support ? Json(std::sqrt(sum / support)) : Json(nullptr)},
                {"all_point_capped_mse_m2", capped_sum / source->size()}};
  };
  row["initial_geometry"] = score(prediction);
  small_gicp::RegistrationSetting settings;
  settings.type = small_gicp::RegistrationSetting::ICP;
  settings.max_correspondence_distance = .5;
  settings.max_iterations = 100;
  settings.num_threads = 4;
  Eigen::Isometry3d initial(prediction);
  auto match =
      small_gicp::align(*impl->target, *source, *impl->tree, initial, settings);
  M4 pose = match.T_target_source.matrix();
  if (pose.allFinite())
    row["final_geometry"] = score(pose);
  double fitness = double(match.num_inliers) / source->size();
  double rmse =
      match.num_inliers
          ? std::sqrt(2 * std::max(0., match.error) / match.num_inliers)
          : 0.;
  bool quality = pose.allFinite() && std::isfinite(match.error) &&
                 match.converged && match.num_inliers >= 20 && fitness >= .3 &&
                 rmse <= .3;
  row.update(
      {{"inliers", match.num_inliers},
       {"inlier_fraction", fitness},
       {"converged", match.converged},
       {"objective", match.error},
       {"icp_rmse_m", rmse},
       {"quality_accepted", quality},
       {"reason", quality ? "awaiting_innovation_gate" : "quality_gate"}});
  return {pose, row};
}
} // namespace sigma5
