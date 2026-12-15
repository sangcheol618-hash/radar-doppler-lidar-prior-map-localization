#include "radar_legacy_icp.hpp"
#include "sigma5.hpp"
#include "voxel_raycaster.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
PYBIND11_MODULE(sigma5_cpp, m) {
  using namespace sigma5;
  py::class_<Filter>(m, "Filter")
      .def(py::init<const V3 &, const V3 &, const Eigen::Vector4d &>())
      .def_readwrite("p", &Filter::p)
      .def_readwrite("v", &Filter::v)
      .def_readwrite("ba", &Filter::ba)
      .def_readwrite("bg", &Filter::bg)
      .def_readwrite("P", &Filter::P)
      .def_readonly("updates", &Filter::updates)
      .def_property_readonly("q", &Filter::quaternion)
      .def("propagate", &Filter::propagate)
      .def("radar", &Filter::radar)
      .def("pose_update", &Filter::pose_update)
      .def("pose_gate",
           [](const Filter &f, const V3 &p, const Eigen::Vector4d &q,
              const std::string &policy) {
             return py::module_::import("json").attr("loads")(
                 f.pose_gate(p, q, policy).dump());
           });
  m.def(
      "irls",
      [](const Eigen::MatrixXd &p, int n, bool single) {
        return py::module_::import("json").attr("loads")(
            irls(p, n, single).dump());
      },
      py::arg("points"), py::arg("iterations") = 1000,
      py::arg("single_precision") = false);
  m.def("voxel", &voxel, py::arg("points"), py::arg("size") = .2);
  py::class_<VoxelRaycaster>(m, "VoxelRaycaster")
      .def(py::init<const Points &, double>())
      .def("cast", &VoxelRaycaster::cast, py::arg("origin"),
           py::arg("directions"), py::arg("minimum") = .5,
           py::arg("maximum") = 30.);
  py::class_<RadarLegacyICP>(m, "RadarLegacyICP")
      .def(py::init<const Points &>())
      .def("align", [](const RadarLegacyICP &matcher, const Points &points,
                       const M4 &initial) {
        auto [pose, metrics] = matcher.align(points, initial);
        return py::make_tuple(
            pose, py::module_::import("json").attr("loads")(metrics.dump()));
      });
  py::class_<Matcher>(m, "Matcher")
      .def(py::init<const Points &, bool>(), py::arg("points"),
           py::arg("downsample") = true)
      .def("align", [](const Matcher &m, const Points &p, const M4 &T) {
        auto r = m.align(p, T);
        return py::make_tuple(r.T, r.count, r.fitness, r.rmse);
      });
  py::class_<RadarCorrespondenceMatcher>(m, "RadarCorrespondenceMatcher")
      .def(py::init<const Points &>())
      .def("correct",
           [](const RadarCorrespondenceMatcher &m, const Points &query,
              const Points &heldout, const V3 &origin, int mode) {
             return py::module_::import("json").attr("loads")(
                 m.correct(query, heldout, origin, mode).dump());
           });
  m.def("deskew", [](const Points &pts, const std::vector<double> &times,
                     const Eigen::MatrixXd &history, const Filter &f) {
    std::vector<Pose> h;
    for (int i = 0; i < history.rows(); ++i)
      h.push_back({history(i, 0), history.row(i).segment<3>(1).transpose(),
                   Eigen::Quaterniond(history(i, 7), history(i, 4),
                                      history(i, 5), history(i, 6))});
    return deskew(pts, times, h, f);
  });
}
