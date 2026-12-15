#include "radar_legacy_icp.hpp"
#include "sigma5.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <nav_msgs/msg/odometry.hpp>
#include <queue>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

using namespace sigma5;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static V3 vec(const Json &j) { return V3(j[0], j[1], j[2]); }
static Eigen::Vector4d quat(const Json &j) {
  return Eigen::Vector4d(j[0], j[1], j[2], j[3]);
}
static M3 rotation(const Json &j) {
  M3 m;
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k)
      m(i, k) = j[i][k];
  return m;
}
static double seconds(const builtin_interfaces::msg::Time &t) {
  return t.sec + t.nanosec * 1e-9;
}
static void save(const fs::path &p, const Json &j) {
  std::ofstream f(p);
  f << j.dump(2) << '\n';
}
static Points load_points(const fs::path &file) {
  std::ifstream f(file, std::ios::binary);
  if (!f)
    throw std::runtime_error("Cannot read map");
  size_t bytes = fs::file_size(file);
  if (bytes % 24)
    throw std::runtime_error("Invalid map binary");
  Points pts;
  pts.reserve(bytes / 24);
  double a[3];
  while (f.read(reinterpret_cast<char *>(a), 24))
    pts.emplace_back(a[0], a[1], a[2]);
  return pts;
}
struct Scan {
  double header = 0;
  Points body;
  std::vector<double> times;
  size_t raw = 0, valid = 0;
};
struct Event {
  double t = 0;
  int kind = 0;
  size_t serial = 0;
  Eigen::MatrixXd radar;
  Scan scan;
};
struct Later {
  bool operator()(const Event &a, const Event &b) const {
    return std::tie(a.t, a.kind, a.serial) > std::tie(b.t, b.kind, b.serial);
  }
};
struct ImuRow {
  double t;
  Eigen::Matrix<double, 6, 1> value;
};

class Node : public rclcpp::Node {
public:
  bool done = false;
  std::string error;
  explicit Node(const Json &cfg)
      : rclcpp::Node("sigma5_prior_map_localization_cpp"), config(cfg),
        f(vec(cfg["p"]), vec(cfg["v"]), quat(cfg["q"])),
        matcher(load_points(cfg["map_binary"])),
        out(cfg["output"].get<std::string>()), origin(cfg["origin"]),
        start(cfg["start"]), end(cfg["end"]), t(start),
        radar_R(rotation(cfg["radar_R"])), lidar_R(rotation(cfg["lidar_R"])),
        radar_T(vec(cfg["radar_T"])), lidar_T(vec(cfg["lidar_T"])),
        radar_offset(cfg["radar_offset"]), lidar_offset(cfg["lidar_offset"]) {
    set_parameter(rclcpp::Parameter("use_sim_time", true));
    if (cfg.value("radar_map_enabled", false))
      radar_map = std::make_unique<RadarLegacyICP>(
          load_points(cfg["radar_map_binary"]));
    history.push_back({start, f.p, f.q});
    poses.open(out / "poses.csv");
    poses << std::setprecision(17) << "t,x,y,z,qx,qy,qz,qw\n";
    audit.open(out / "event_audit.csv");
    audit << std::setprecision(17)
          << "t,relative_s,kind,processing_wall_s,clock_lag_s,queued_events\n";
    rclcpp::QoS qos(rclcpp::KeepLast(20000));
    qos.reliable();
    imu_sub = create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data", qos,
        [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { receive_imu(*m); });
    radar_sub = create_subscription<sensor_msgs::msg::PointCloud2>(
        "/ti_mmwave/radar_scan_pcl_0", qos,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
          receive_cloud(*m, 1);
        });
    lidar_sub = create_subscription<sensor_msgs::msg::PointCloud2>(
        "/livox/lidar", qos,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
          receive_cloud(*m, 2);
        });
    publisher =
        create_publisher<nav_msgs::msg::Odometry>("/sigma5/odometry", 10);
    timer = create_wall_timer(std::chrono::milliseconds(20), [this]() {
      try {
        process();
      } catch (const std::exception &e) {
        fail(e);
      }
    });
    std::ofstream(out / "READY");
    RCLCPP_INFO(get_logger(), "C++ ready: unchanged sigma5 ESKF baseline");
  }

private:
  Json config;
  Filter f;
  Matcher matcher;
  std::unique_ptr<RadarLegacyICP> radar_map;
  std::deque<std::pair<double, Points>> recent_radar;
  double last_radar_match = -INFINITY;
  size_t radar_blocked = 0;
  Json radar_matches = Json::array();
  fs::path out;
  double origin, start, end, t;
  M3 radar_R, lidar_R;
  V3 radar_T, lidar_T;
  double radar_offset, lidar_offset;
  std::array<double, 3> latest{{-INFINITY, -INFINITY, -INFINITY}},
      gap{{0, 0, 0}};
  std::array<size_t, 3> counts{{0, 0, 0}}, late{{0, 0, 0}};
  size_t serial = 0, peak = 0;
  std::priority_queue<Event, std::vector<Event>, Later> events;
  std::vector<ImuRow> imus;
  std::vector<Pose> history;
  double last_scan = -INFINITY;
  Json matches = Json::array(), radars = Json::array();
  std::vector<double> processing;
  Clock::time_point began = Clock::now();
  std::ofstream poses, audit;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr radar_sub,
      lidar_sub;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr publisher;
  rclcpp::TimerBase::SharedPtr timer;
  static const char *name(int k) {
    return k == 0 ? "imu" : k == 1 ? "radar" : "lidar";
  }
  Json counters(const std::array<size_t, 3> &v) const {
    return {{"imu", v[0]}, {"radar", v[1]}, {"lidar", v[2]}};
  }
  void received(int kind, double stamp) {
    ++counts[kind];
    if (stamp < latest[kind])
      throw std::runtime_error("Non-monotonic sensor header");
    if (std::isfinite(latest[kind]))
      gap[kind] = std::max(gap[kind], stamp - latest[kind]);
    latest[kind] = stamp;
    if (kind == 0 && counts[0] % 100 == 0) {
      save(out / "progress.tmp", {{"received_messages", counters(counts)}});
      fs::rename(out / "progress.tmp", out / "progress.json");
    }
  }
  void enqueue(Event e) {
    if (e.t <= start || e.t > end)
      return;
    if (e.t <= t) {
      ++late[e.kind];
      return;
    }
    e.serial = ++serial;
    events.push(std::move(e));
    peak = std::max(peak, events.size());
    if (events.size() > 100000)
      throw std::runtime_error("Event queue limit");
  }
  void fail(const std::exception &e) {
    error = e.what();
    RCLCPP_ERROR(get_logger(), "%s", error.c_str());
    finish();
  }
  void receive_imu(const sensor_msgs::msg::Imu &m) {
    if (done)
      return;
    try {
      double stamp = seconds(m.header.stamp);
      received(0, stamp);
      Eigen::Matrix<double, 6, 1> values;
      values << m.angular_velocity.x, m.angular_velocity.y,
          m.angular_velocity.z, m.linear_acceleration.x,
          m.linear_acceleration.y, m.linear_acceleration.z;
      imus.push_back({stamp, values});
      Event event;
      event.t = stamp;
      event.kind = 0;
      enqueue(std::move(event));
    } catch (const std::exception &e) {
      fail(e);
    }
  }
  template <class T> static T read(const uint8_t *p, size_t offset) {
    T x;
    std::memcpy(&x, p + offset, sizeof(T));
    return x;
  }
  void receive_cloud(const sensor_msgs::msg::PointCloud2 &m, int kind) {
    if (done)
      return;
    try {
      double raw = seconds(m.header.stamp),
             stamp = raw + (kind == 1 ? radar_offset : 0);
      received(kind, stamp);
      if (kind == 2 && (raw < start || raw - last_scan < .95 || raw > end))
        return;
      if (m.is_bigendian)
        throw std::runtime_error("Unexpected point endianness");
      std::map<std::string, size_t> offsets;
      for (auto &field : m.fields)
        offsets[field.name] = field.offset;
      auto require = [&](const std::string &n, int type) {
        auto it = std::find_if(m.fields.begin(), m.fields.end(),
                               [&](auto &x) { return x.name == n; });
        if (it == m.fields.end() || it->datatype != type || it->count != 1)
          throw std::runtime_error("Unexpected field " + n);
      };
      require("x", 7);
      require("y", 7);
      require("z", 7);
      if (kind == 1) {
        require("intensity", 7);
        require("velocity", 7);
      } else {
        require("timestamp", 8);
        require("tag", 2);
        require("line", 2);
      }
      for (auto &field : m.fields) {
        size_t size = field.datatype == 8 ? 8 : field.datatype == 7 ? 4 : 1;
        if (field.offset + size > m.point_step)
          throw std::runtime_error("Point field exceeds point_step");
      }
      if (m.data.size() < size_t(m.row_step) * m.height)
        throw std::runtime_error("Truncated PointCloud2 data");
      Event event;
      event.t = stamp;
      event.kind = kind;
      size_t n = size_t(m.width) * m.height;
      if (!n)
        return;
      if (kind == 1)
        event.radar.resize(n, 5);
      else {
        event.scan.header = raw;
        event.scan.raw = n;
      }
      double maximum = -INFINITY;
      size_t i = 0;
      for (size_t row = 0; row < m.height; ++row)
        for (size_t col = 0; col < m.width; ++col, ++i) {
          const auto *ptr =
              m.data.data() + row * m.row_step + col * m.point_step;
          V3 xyz(read<float>(ptr, offsets["x"]), read<float>(ptr, offsets["y"]),
                 read<float>(ptr, offsets["z"]));
          if (kind == 1) {
            event.radar.row(i) << xyz.transpose(),
                read<float>(ptr, offsets["intensity"]),
                read<float>(ptr, offsets["velocity"]);
          } else {
            double pt =
                read<double>(ptr, offsets["timestamp"]) * 1e-9 + lidar_offset;
            if (!std::isfinite(pt) || pt < raw - .001 || pt > raw + .2)
              throw std::runtime_error("LiDAR timestamp convention mismatch");
            maximum = std::max(maximum, pt);
            double range = xyz.norm();
            uint8_t tag = ptr[offsets["tag"]] & 0x30;
            if (xyz.allFinite() && range > .5 && range < 30 &&
                ptr[offsets["line"]] < 4 && (tag == 0 || tag == 0x10)) {
              if (event.scan.valid % 6 == 0) {
                event.scan.times.push_back(pt);
                event.scan.body.push_back(lidar_R * xyz + lidar_T);
              }
              ++event.scan.valid;
            }
          }
        }
      if (kind == 2) {
        last_scan = raw;
        event.t = maximum;
      }
      enqueue(std::move(event));
    } catch (const std::exception &e) {
      fail(e);
    }
  }
  Eigen::Matrix<double, 6, 1> values(double stamp) {
    if (stamp < imus.front().t || stamp > imus.back().t)
      throw std::runtime_error("IMU interpolation lacks coverage");
    auto right =
        std::upper_bound(imus.begin(), imus.end(), stamp,
                         [](double x, const ImuRow &y) { return x < y.t; });
    if (right == imus.begin())
      return imus.front().value;
    if (right == imus.end())
      return imus.back().value;
    auto &a = *(right - 1);
    auto &b = *right;
    return a.value + (b.value - a.value) * ((stamp - a.t) / (b.t - a.t));
  }
  void process() {
    if (done)
      return;
    bool eof = fs::exists(out / "BAG_FINISHED");
    if (imus.size() < 2) {
      if (eof)
        throw std::runtime_error("No usable IMU");
      return;
    }
    double watermark = *std::min_element(latest.begin(), latest.end()) - .25;
    if (eof)
      watermark = std::min(latest[0], end);
    auto stop = Clock::now() + std::chrono::milliseconds(40);
    while (!events.empty() && events.top().t <= watermark &&
           Clock::now() < stop) {
      Event e = events.top();
      events.pop();
      if (e.t < t) {
        ++late[e.kind];
        continue;
      }
      auto wall = Clock::now();
      auto val = values(e.t);
      Eigen::Matrix<double, 6, 1> mid = (values(t) + val) / 2;
      f.propagate(mid.tail<3>(), mid.head<3>(), e.t - t);
      t = e.t;
      if (e.kind == 1) {
        Json sol = irls(e.radar, 1000, true);
        if (!sol.value("converged", false)) {
          sol["accepted"] = false;
          sol["reason"] = "not_converged";
        }
        sol["stamp"] = t;
        sol["relative_s"] = t - origin;
        sol["filter_update_enabled"] =
            !config.value("disable_radar_speed", false);
        if (sol["accepted"].get<bool>() &&
            !config.value("disable_radar_speed", false))
          f.radar(radar_R * vec(sol["radar_velocity"]), val.head<3>(), radar_T,
                  V3(.5, .5, 5));
        radars.push_back(sol);
        if (radar_map)
          radar_map_update(e.radar);
      }
      history.push_back({t, f.p, f.q});
      if (e.kind == 2) {
        Points body;
        std::vector<double> times;
        for (size_t i = 0; i < e.scan.times.size(); ++i)
          if (e.scan.times[i] >= start) {
            body.push_back(e.scan.body[i]);
            times.push_back(e.scan.times[i]);
          }
        Points source = deskew(body, times, history, f);
        Json row = {
            {"points", source.size()},    {"accepted", false},
            {"reason", "too_few_points"}, {"relative_s", t - origin},
            {"raw_points", e.scan.raw},   {"valid_points", e.scan.valid}};
        if (source.size() >= 20) {
          M4 initial = M4::Identity();
          initial.block<3, 3>(0, 0) = f.q.toRotationMatrix();
          initial.block<3, 1>(0, 3) = f.p;
          auto match = matcher.align(source, initial);
          Eigen::Quaterniond q(match.T.block<3, 3>(0, 0));
          q.normalize();
          bool quality = match.count >= 20 && match.fitness >= .3 &&
                         match.rmse <= .3 && match.T.allFinite();
          row.update(
              {{"voxel_points", voxel(source).size()},
               {"correspondences", match.count},
               {"fitness", match.fitness},
               {"inlier_rmse_m", match.rmse},
               {"accepted", quality},
               {"reason", quality ? Json(nullptr) : Json("quality_gate")},
               {"proposed_translation_step_m",
                (match.T.block<3, 1>(0, 3) - f.p).norm()},
               {"proposed_rotation_step_deg",
                logq(f.q.conjugate() * q).norm() * 180 / M_PI}});
          if (quality) {
            Json gate = f.pose_gate(match.T.block<3, 1>(0, 3), q.coeffs());
            row.update(gate);
            if (!gate["innovation_accepted"].get<bool>()) {
              row["accepted"] = false;
              row["reason"] = gate["innovation_reject_reason"];
            } else {
              V3 before = f.p;
              auto before_q = f.q;
              f.pose_update(match.T.block<3, 1>(0, 3), q.coeffs());
              row["applied_translation_step_m"] = (f.p - before).norm();
              row["applied_rotation_step_deg"] =
                  logq(before_q.conjugate() * f.q).norm() * 180 / M_PI;
            }
          }
          row["icp_quality_accepted"] = quality;
        } else
          row["icp_quality_accepted"] = false;
        matches.push_back(row);
      }
      history.back() = {t, f.p, f.q};
      if (!f.p.allFinite() || !f.P.allFinite())
        throw std::runtime_error("Non-finite filter state");
      poses << t << ',' << f.p.x() << ',' << f.p.y() << ',' << f.p.z() << ','
            << f.q.x() << ',' << f.q.y() << ',' << f.q.z() << ',' << f.q.w()
            << '\n';
      nav_msgs::msg::Odometry msg;
      msg.header.frame_id = "map";
      msg.child_frame_id = "body";
      msg.header.stamp =
          rclcpp::Time(static_cast<int64_t>(std::llround(t * 1e9)));
      msg.pose.pose.position.x = f.p.x();
      msg.pose.pose.position.y = f.p.y();
      msg.pose.pose.position.z = f.p.z();
      msg.pose.pose.orientation.x = f.q.x();
      msg.pose.pose.orientation.y = f.q.y();
      msg.pose.pose.orientation.z = f.q.z();
      msg.pose.pose.orientation.w = f.q.w();
      publisher->publish(msg);
      double elapsed =
          std::chrono::duration<double>(Clock::now() - wall).count();
      processing.push_back(elapsed);
      audit << t << ',' << t - origin << ',' << name(e.kind) << ',' << elapsed
            << ',' << get_clock()->now().seconds() - t << ',' << events.size()
            << '\n';
      while (history.size() > 2 && history[1].t < t - 2)
        history.erase(history.begin());
    }
    if (eof && (events.empty() || events.top().t > watermark))
      finish();
  }
  void radar_map_update(const Eigen::MatrixXd &raw) {
    Points world;
    for (Eigen::Index i = 0; i < raw.rows(); ++i) {
      V3 point = raw.row(i).head<3>().transpose();
      if (point.allFinite() && point.norm() > .5 && point.norm() < 30)
        world.push_back(f.q * (radar_R * point + radar_T) + f.p);
    }
    recent_radar.emplace_back(t, std::move(world));
    while (!recent_radar.empty() && recent_radar.front().first < t - 1.)
      recent_radar.pop_front();
    if (t - last_radar_match < .95)
      return;
    last_radar_match = t;
    if (!matches.empty() && matches.back()["accepted"].get<bool>() &&
        t - origin - matches.back()["relative_s"].get<double>() <= 1.5) {
      ++radar_blocked;
      return;
    }
    Points body;
    for (const auto &scan : recent_radar)
      for (const auto &point : scan.second)
        body.push_back(f.q.conjugate() * (point - f.p));
    M4 initial = M4::Identity();
    initial.block<3, 3>(0, 0) = f.q.toRotationMatrix();
    initial.block<3, 1>(0, 3) = f.p;
    auto [pose, row] = radar_map->align(body, initial);
    row["relative_s"] = t - origin;
    row["window_s"] = 1.;
    row["last_lidar_accepted"] =
        !matches.empty() && matches.back()["accepted"].get<bool>();
    if (row["quality_accepted"].get<bool>()) {
      Eigen::Quaterniond q(pose.block<3, 3>(0, 0));
      q.normalize();
      row.update(f.pose_gate(pose.block<3, 1>(0, 3), q.coeffs()));
      row["proposed_translation_step_m"] =
          (pose.block<3, 1>(0, 3) - f.p).norm();
      if (row["innovation_accepted"].get<bool>()) {
        V3 before = f.p;
        auto before_q = f.q;
        f.pose_update(pose.block<3, 1>(0, 3), q.coeffs());
        row["accepted"] = true;
        row["reason"] = "accepted";
        row["applied_translation_step_m"] = (f.p - before).norm();
        row["applied_rotation_step_deg"] =
            logq(before_q.conjugate() * f.q).norm() * 180 / M_PI;
      } else
        row["reason"] = row["innovation_reject_reason"];
    }
    radar_matches.push_back(row);
  }
  void finish() {
    if (done)
      return;
    done = true;
    poses.close();
    audit.close();
    save(out / "matches.json", matches);
    save(out / "radar_solutions.json", radars);
    save(out / "radar_map_matches.json", radar_matches);
    size_t radar_accepted = 0;
    for (const auto &row : radar_matches)
      radar_accepted += row["accepted"].get<bool>();
    size_t accepted = 0;
    for (auto &row : matches)
      if (row["accepted"].get<bool>())
        ++accepted;
    std::sort(processing.begin(), processing.end());
    Json timings = Json::array();
    for (double p : {.5, .95, 1.}) {
      if (processing.empty()) {
        timings.push_back(nullptr);
        continue;
      }
      double ix = p * (processing.size() - 1);
      size_t a = std::floor(ix), b = std::ceil(ix);
      timings.push_back(processing[a] +
                        (ix - a) * (processing[b] - processing[a]));
    }
    save(out / "runtime.json",
         {{"completed", error.empty()},
          {"error", error.empty() ? Json(nullptr) : Json(error)},
          {"received_messages", counters(counts)},
          {"late_discarded", counters(late)},
          {"queue_peak_events", peak},
          {"unprocessed_queue_events", events.size()},
          {"max_header_gap_s",
           {{"imu", gap[0]}, {"radar", gap[1]}, {"lidar", gap[2]}}},
          {"radar_updates", f.updates},
          {"icp_attempts", matches.size()},
          {"icp_accepted", accepted},
          {"lidar_priority_enabled", bool(radar_map)},
          {"radar_map_attempts", radar_matches.size()},
          {"radar_map_accepted", radar_accepted},
          {"radar_map_blocked_by_lidar", radar_blocked},
          {"last_relative_s", t - origin},
          {"wall_seconds",
           std::chrono::duration<double>(Clock::now() - began).count()},
          {"processing_wall_p50_p95_max_s", timings}});
    std::ofstream(out / "DONE");
  }
};
int main(int argc, char **argv) {
  try {
    if (argc != 3 || std::string(argv[1]) != "--config")
      throw std::runtime_error("Usage: sigma5_node --config file.json");
    std::ifstream file(argv[2]);
    Json config;
    file >> config;
    rclcpp::init(argc, argv);
    auto node = std::make_shared<Node>(config);
    while (rclcpp::ok() && !node->done)
      rclcpp::spin_some(node),
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
    bool failed = !node->error.empty();
    node.reset();
    rclcpp::shutdown();
    return failed ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
