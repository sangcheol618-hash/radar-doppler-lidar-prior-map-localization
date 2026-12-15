# Radar Doppler-Aided LiDAR Prior-Map Localization in Smoke

LiDAR prior-map localization that stays on the map when smoke blinds the LiDAR, by adding 4D-radar Doppler velocity
to an IMU-based error-state Kalman filter (C++ / ROS 2).

![Smoke18: Doppler ON vs OFF](media/hero.png)

**Videos**
- [`media/smoke18_sensor_view.mp4`](media/smoke18_sensor_view.mp4) - bird's-eye view of prior map, LiDAR scan, Doppler-coloured radar points
  and the estimated pose, Doppler ON (left) vs OFF (right). In smoke the valid LiDAR points collapse (about 12,000 in clear air, 0 at +40 s and +70 s) and the OFF estimate leaves the map.
- Result plots: [Smoke18](media/smoke18_doppler_on_off.mp4), [Smoke19](media/smoke19_doppler_on_off.mp4), [Smoke20](media/smoke20_doppler_on_off.mp4)

## How it works
1. **IMU** propagation (always on).
2. **Radar Doppler** update: per-point radial velocity -> ego-velocity (robust IRLS, static-scene assumption) -> velocity observation.
3. **LiDAR prior-map** update: scan-to-map ICP against a fixed FAST-LIO2 map, applied only if it passes a geometric quality check and a
   statistical consistency (NIS) check.

Nothing is switched by smoke labels; labels are used only for evaluation.

## Results
SNAIL-Radar-Indoor, hospital 7E, map built from Clean Data3. Same filter with and without the Doppler update:

| Sequence | Position RMSE OFF [m] | Position RMSE ON [m] | Orientation RMSE OFF [deg] | Orientation RMSE ON [deg] |
|---|---:|---:|---:|---:|
| Clean Data2 | 0.239 | 0.223 | 2.02 | 1.92 |
| Smoke18 | 576.496 | 0.873 | 11.43 | 3.24 |
| Smoke19 | 174.214 | 1.524 | 6.91 | 6.70 |
| Smoke20 | 74.871 | 0.501 | 4.23 | 3.38 |

After each smoke interval ends, LiDAR map correction is accepted again within 0.3-2.3 s with Doppler ON and never within the following
normal segment with OFF. All tables (CSV) are in `results/tables/`, figures in `results/figures/`, per-run outputs in `results/runs/`.

**Caveats**
- The reference trajectory is method-generated, not independent ground truth, and the filter starts from it once (+5 s). This is tracking from a known pose, not global localization.
- "OFF" is an internal ablation (identical filter, Doppler update disabled), not a tuned external baseline.
- One run per condition, three smoke sequences, one building.

## Reproduce
Ubuntu 22.04, ROS 2 Humble, system Python 3.10 (`export PATH=/usr/bin:$PATH` if pyenv/conda shadows it), CMake, Eigen3, pybind11.

```bash
# 1) Recompute the table above from the released results (numpy only)
python3 scripts/verify_results.py

# 2) Build the estimator (fetches small_gicp at a pinned commit)
bash scripts/build_sigma5_cpp.sh

# 3) Re-run a sequence from the sensor data (inputs below are not included)
source /opt/ros/humble/setup.bash
sed "s#<ROOT>#$PWD#g" protocol/protocol_v1_smoke18_plan.json > /tmp/smoke18_plan.json
PLAYBACK_RATE=0.5 LOCALIZATION_DOMAIN_ID=71 bash scripts/run_sigma5_bag.sh smoke18 --cpp --input-plan /tmp/smoke18_plan.json --result-root out/on
PLAYBACK_RATE=0.5 LOCALIZATION_DOMAIN_ID=72 bash scripts/run_sigma5_bag.sh smoke18 --cpp --input-plan /tmp/smoke18_plan.json --result-root out/off --disable-radar-speed
```

Step 3 needs the ROS 2 bag, the prior map, the reference trajectory and the calibration at the paths listed in
`protocol/protocol_v1_smoke18_plan.json` (`<ROOT>` = repository root; calibration copy in `protocol/`). A full Smoke18 re-run from a clean clone
reproduced the released numbers exactly on the author's machine (`results/reproduction_check_smoke18.json`); other sequences use the same
command but were not re-run, and map building / ROS 1 bag conversion were not covered.

Videos: `python3 scripts/make_video.py Smoke18` (from released results);
`python3 scripts/make_sensor_video.py Smoke18 --bag <ros2_bag> --map <map.pcd> --video` (needs the raw data).

## Layout
`cpp_localization/` estimator and ROS 2 node | `scripts/` run, evaluation and video scripts | `protocol/` experiment plans and calibration |
`results/` outputs, tables, figures | `media/` videos

## Data and license
Data: **SNAIL-Radar-Indoor** (Han et al., ISPRS J. Photogramm. Remote Sens. 242, 2026, https://snail-radar-indoor.github.io/), under ODbL 1.0 /
DbCL 1.0. The videos in `media/` are produced works visualising that data; the raw data, the prior map and the reference trajectories are not
included. Built with ideas and tools from FAST-LIO2 and small_gicp (MIT). Code: MIT License.
