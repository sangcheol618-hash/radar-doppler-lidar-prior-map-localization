#include "sigma5.hpp"
#include <cmath>
#include <map>
#include <nanoflann.hpp>
#include <tuple>

namespace sigma5 {
namespace {
using X6 = Eigen::Matrix<double, 6, 1>;
struct TreeCloud {
  Points points;
  size_t kdtree_get_point_count() const { return points.size(); }
  double kdtree_get_pt(size_t i, size_t d) const { return points[i](d); }
  template <class B> bool kdtree_get_bbox(B &) const { return false; }
  using Tree = nanoflann::KDTreeSingleIndexAdaptor<
      nanoflann::L2_Simple_Adaptor<double, TreeCloud>, TreeCloud, 3, size_t>;
  Tree tree;
  explicit TreeCloud(const Points &p)
      : points(p),
        tree(3, *this, nanoflann::KDTreeSingleIndexAdaptorParams(15)) {
    tree.buildIndex();
  }
  std::pair<size_t, double> nearest(const V3 &p) const {
    size_t j;
    double d;
    tree.knnSearch(p.data(), 1, &j, &d);
    return {j, d};
  }
};
struct Pair {
  size_t source, target;
  double weight = 1.;
};
// Freeze up to eight spatial candidates at the prediction. A candidate is
// supported by a different source point only when both the inter-point length
// and the displacement direction agree. Each neighbour gets at most one vote.
// This is a local compatibility heuristic, not a calibrated probability.
std::vector<Pair> coherent_pairs(const Points &p, const TreeCloud &map,
                                 Json &diagnostics) {
  std::vector<std::vector<size_t>> candidates(p.size());
  size_t candidate_count = 0;
  for (size_t i = 0; i < p.size(); ++i) {
    std::array<size_t, 8> ids;
    std::array<double, 8> distances;
    size_t n = map.tree.knnSearch(p[i].data(), 8, ids.data(), distances.data());
    for (size_t k = 0; k < n; ++k)
      if (distances[k] <= .25) {
        candidates[i].push_back(ids[k]);
        ++candidate_count;
      }
  }
  std::vector<Pair> out;
  size_t supported_votes = 0, tested_neighbours = 0, non_nearest = 0;
  for (size_t i = 0; i < p.size(); ++i) {
    std::vector<size_t> neighbours;
    for (size_t j = 0; j < p.size(); ++j) {
      double d = (p[j] - p[i]).norm();
      if (j != i && !candidates[j].empty() && d >= .25 && d <= 1.5)
        neighbours.push_back(j);
    }
    if (neighbours.size() < 3)
      continue;
    size_t best_target = 0, best_votes = 0;
    double best_distance = INFINITY;
    for (size_t target : candidates[i]) {
      size_t votes = 0;
      V3 displacement = map.points[target] - p[i];
      for (size_t j : neighbours) {
        double source_distance = (p[j] - p[i]).norm();
        for (size_t other : candidates[j]) {
          if (other == target)
            continue;
          double length_error =
              std::abs((map.points[other] - map.points[target]).norm() -
                       source_distance);
          double motion_error =
              (map.points[other] - p[j] - displacement).norm();
          if (length_error <= .1 &&
              motion_error <=
                  .12 + std::sin(5 * M_PI / 180) * source_distance) {
            ++votes;
            break;
          }
        }
      }
      double distance = displacement.squaredNorm();
      if (votes > best_votes ||
          (votes == best_votes && distance < best_distance)) {
        best_votes = votes;
        best_distance = distance;
        best_target = target;
      }
    }
    if (!candidates[i].empty() && best_votes >= 3 &&
        double(best_votes) / neighbours.size() >= .5) {
      out.push_back({i, best_target, 1.});
      non_nearest += best_target != candidates[i].front();
      supported_votes += best_votes;
      tested_neighbours += neighbours.size();
    }
  }
  // Balance the influence of dense map regions, using the same normalization
  // as the reciprocal variant. Do not delete or move map observations.
  std::map<std::tuple<int, int, int>, int> cells;
  auto key = [&](size_t j) {
    auto v = (map.points[j] / .5).array().floor().cast<int>().eval();
    return std::make_tuple(v.x(), v.y(), v.z());
  };
  for (auto &pair : out)
    ++cells[key(pair.target)];
  for (auto &pair : out)
    pair.weight = double(out.size()) / cells.size() / cells[key(pair.target)];
  diagnostics.update({{"spatial_candidate_count", candidate_count},
                      {"selected_non_nearest", non_nearest},
                      {"compatibility_votes", supported_votes},
                      {"compatibility_neighbours", tested_neighbours}});
  return out;
}
Points move(const Points &p, const V3 &origin, const X6 &x) {
  Points out;
  M3 R = expq(x.tail<3>()).toRotationMatrix();
  for (auto &v : p)
    out.push_back(R * (v - origin) + origin + x.head<3>());
  return out;
}
std::vector<Pair> pairs(const Points &p, const TreeCloud &map,
                        bool reciprocal) {
  std::vector<Pair> out;
  if (p.empty())
    return out;
  std::unique_ptr<TreeCloud> query;
  if (reciprocal)
    query = std::make_unique<TreeCloud>(p);
  for (size_t i = 0; i < p.size(); ++i) {
    auto [j, d] = map.nearest(p[i]);
    if (d > .25)
      continue;
    if (reciprocal && query->nearest(map.points[j]).first != i)
      continue;
    out.push_back({i, j, 1.});
  }
  if (reciprocal) {
    std::map<std::tuple<int, int, int>, int> cells;
    auto key = [&](size_t j) {
      auto v = (map.points[j] / .5).array().floor().cast<int>().eval();
      return std::make_tuple(v.x(), v.y(), v.z());
    };
    for (auto &pair : out)
      ++cells[key(pair.target)];
    for (auto &pair : out)
      pair.weight = double(out.size()) / cells.size() / cells[key(pair.target)];
  }
  return out;
}
struct Score {
  size_t count = 0;
  double fitness = 0, rmse = 0, cost = 0;
};
Score score(const Points &p, const TreeCloud &map) {
  Score s;
  double sum = 0;
  for (auto &v : p) {
    double d = map.nearest(v).second;
    s.cost += std::log1p(std::min(d, .25) / (.15 * .15));
    if (d <= .25) {
      ++s.count;
      sum += d;
    }
  }
  if (!p.empty()) {
    s.fitness = double(s.count) / p.size();
    s.cost /= p.size();
  }
  if (s.count)
    s.rmse = std::sqrt(sum / s.count);
  return s;
}
} // namespace
struct RadarCorrespondenceMatcher::Impl {
  TreeCloud map;
  explicit Impl(const Points &p) : map(p) {}
};
RadarCorrespondenceMatcher::RadarCorrespondenceMatcher(const Points &map)
    : impl(std::make_unique<Impl>(map)) {
  if (map.empty())
    throw std::runtime_error("Empty Radar map");
}
RadarCorrespondenceMatcher::~RadarCorrespondenceMatcher() = default;
Json RadarCorrespondenceMatcher::correct(const Points &query,
                                         const Points &heldout,
                                         const V3 &origin, int mode) const {
  if (mode < 0 || mode > 4)
    throw std::invalid_argument("Radar correction mode must be 0/1/2/3/4");
  auto vector_json = [](const X6 &x) {
    Json a = Json::array();
    for (double v : x)
      a.push_back(v);
    return a;
  };
  X6 x = X6::Zero();
  Json row = {{"accepted", false},
              {"reason", "too_few_points"},
              {"correction", vector_json(x)}};
  if (query.size() < 20)
    return row;
  auto fixed = mode >= 3 ? coherent_pairs(query, impl->map, row)
                         : pairs(query, impl->map, mode != 0);
  auto initial = score(query, impl->map);
  row.update({{"initial_correspondences", fixed.size()},
              {"initial_raw_support", initial.count},
              {"initial_fitness", initial.fitness}});
  row["selected_pairs"] = Json::array();
  for (const auto &pair : fixed)
    row["selected_pairs"].push_back(
        {pair.source, pair.target, pair.weight});
  if (fixed.size() < 20) {
    row["reason"] = "insufficient_selected_correspondences";
    return row;
  }
  X6 precision;
  precision.head<3>().setConstant(1. / (.3 * .3));
  precision.tail<3>().setConstant(1. / std::pow(5 * M_PI / 180, 2));
  auto objective = [&](const X6 &candidate) {
    Points moved = move(query, origin, candidate);
    double geo = 0;
    if (mode == 0)
      return score(moved, impl->map).cost +
             (precision.array() * candidate.array().square()).sum();
    for (auto &pair : fixed) {
      double d =
          (moved[pair.source] - impl->map.points[pair.target]).squaredNorm();
      geo += pair.weight * std::log1p(d / (.15 * .15));
    }
    return geo / query.size() +
           (precision.array() * candidate.array().square()).sum();
  };
  bool converged = false;
  int iterations = 0;
  for (; iterations < 60; ++iterations) {
    Points moved = move(query, origin, x);
    auto selected = mode == 0 ? pairs(moved, impl->map, false) : fixed;
    if (selected.size() < 20)
      break;
    double denominator = query.size();
    Eigen::Matrix<double, 6, 6> H = precision.asDiagonal();
    X6 g = precision.cwiseProduct(x);
    std::array<M3, 3> derivative;
    M3 R = expq(x.tail<3>()).toRotationMatrix();
    for (int j = 0; j < 3; ++j) {
      V3 theta = x.tail<3>();
      theta(j) += 1e-6;
      derivative[j] = (expq(theta).toRotationMatrix() - R) / 1e-6;
    }
    for (auto &pair : selected) {
      V3 residual = moved[pair.source] - impl->map.points[pair.target];
      Eigen::Matrix<double, 3, 6> J;
      J.leftCols<3>() = M3::Identity();
      for (int j = 0; j < 3; ++j)
        J.col(j + 3) = derivative[j] * (query[pair.source] - origin);
      double w =
          pair.weight / (denominator * (.15 * .15 + residual.squaredNorm()));
      H += w * J.transpose() * J;
      g += w * J.transpose() * residual;
    }
    H.diagonal().array() += 1e-8;
    X6 step = -H.ldlt().solve(g);
    if (!step.allFinite())
      break;
    double old = objective(x);
    bool advanced = false;
    for (double factor : {1., .5, .25, .125, .0625, .03125, .015625}) {
      X6 candidate = x + factor * step;
      if (candidate.head<3>().norm() > .3 ||
          candidate.tail<3>().norm() > 5 * M_PI / 180)
        continue;
      if (objective(candidate) <= old + 1e-12) {
        x = candidate;
        advanced = true;
        converged = (factor * step.head<3>()).norm() < 1e-4 &&
                    (factor * step.tail<3>()).norm() < 1e-4;
        break;
      }
    }
    if (!advanced || converged)
      break;
  }
  Points moved = move(query, origin, x);
  auto final = score(moved, impl->map);
  double fixed2 = 0, weights = 0;
  for (auto &pair : fixed) {
    fixed2 +=
        pair.weight *
        (moved[pair.source] - impl->map.points[pair.target]).squaredNorm();
    weights += pair.weight;
  }
  double selected_rmse = std::sqrt(fixed2 / weights);
  bool quality =
      converged && final.count >= 20 && final.fitness >= .3 && final.rmse <= .3;
  row.update({{"accepted", quality},
              {"reason", quality ? "accepted" : "quality_or_convergence_gate"},
              {"converged", converged},
              {"iterations", iterations + 1},
              {"correspondences", final.count},
              {"fitness", final.fitness},
              {"residual_m", final.rmse},
              {"selected_weighted_residual_m", selected_rmse},
              {"proposed_correction", vector_json(x)},
              {"proposed_shift_m", x.head<3>().norm()},
              {"proposed_rotation_deg", x.tail<3>().norm() * 180 / M_PI}});
  if ((mode == 2 || mode == 4) && quality) {
    if (heldout.size() < 20) {
      quality = false;
      row["reason"] = "insufficient_heldout_points";
    } else {
      auto before = score(heldout, impl->map),
           after = score(move(heldout, origin, x), impl->map);
      row.update({{"heldout_before_cost", before.cost},
                  {"heldout_after_cost", after.cost},
                  {"heldout_before_support", before.count},
                  {"heldout_after_support", after.count}});
      // A disjoint, newer observation must support the proposed correction.
      if (after.count < 20 || after.fitness < before.fitness ||
          after.cost >= before.cost * .99) {
        quality = false;
        row["reason"] = "heldout_not_supporting_correction";
      }
    }
  }
  row["accepted"] = quality;
  row["correction"] = vector_json(quality ? x : X6::Zero());
  return row;
}
} // namespace sigma5
