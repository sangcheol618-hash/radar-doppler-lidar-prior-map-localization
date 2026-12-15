#!/usr/bin/env python3
"""Render a sensor-level comparison video (bird's-eye view) of Doppler ON vs OFF.

Per panel: prior-map wall slice (gray), current LiDAR scan (cyan), 4D-radar points coloured by
Doppler velocity, and the trail of that variant's estimated pose. Each panel follows its own
estimate, so when the estimate diverges the scan no longer matches the map.

Needs (not redistributed here): the ROS 2 bag of the sequence and the FAST-LIO2 prior map (.pcd).
Uses the released estimated poses (results/runs/*/poses.csv) and the public calibration
(protocol/calib_config.yaml). Needs ROS 2 Humble python (rosbag2_py), numpy, matplotlib, pyyaml, ffmpeg.

  source /opt/ros/humble/setup.bash
  /usr/bin/python3 scripts/make_sensor_video.py Smoke18 --bag <dir_of_ros2_bag> --map <map.pcd> --frames 30 70 100
  /usr/bin/python3 scripts/make_sensor_video.py Smoke18 --bag ... --map ... --video

Data attribution: SNAIL-Radar-Indoor (ODbL 1.0 / DbCL 1.0), https://snail-radar-indoor.github.io/
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

ROOT = Path(__file__).resolve().parents[1]
RUN = {'Smoke18': 'smoke18', 'Smoke19': 'additional_data19_2025-10-08-17-32-24', 'Smoke20': 'smoke20'}
REF_ORIGIN = {'Smoke18': 1759915805.11294}  # reference start (absolute s); others derived from poses+errors
BG, MAPC, SCAN, ON, OFF = '#0b0f14', '#5b6572', '#35e0ff', '#2aa7ff', '#ff7a2f'
HALF = 14.0  # half window [m]


def quat_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Poses:
    def __init__(self, path):
        a = np.loadtxt(path, delimiter=',', skiprows=1)
        self.t, self.p, self.q = a[:, 0], a[:, 1:4], a[:, 4:8]

    def at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        w = np.clip((t - self.t[i - 1]) / (self.t[i] - self.t[i - 1]), 0, 1)
        q0, q1 = self.q[i - 1], self.q[i]
        q1 = q1 if q0 @ q1 >= 0 else -q1
        return (1 - w) * self.p[i - 1] + w * self.p[i], quat_R((1 - w) * q0 + w * q1)


def calib():
    c = yaml.safe_load(open(ROOT / 'protocol/calib_config.yaml'))
    f = lambda e: (np.array(e['R']).reshape(3, 3), np.array(e['T']))
    return f(c['lidar_extrinsics'][0]), f(c['radar_extrinsics'][0])


def read_map(path, z_lo, z_hi):
    with open(path, 'rb') as fh:
        n = 0
        while True:
            line = fh.readline().decode()
            if line.startswith('POINTS'):
                n = int(line.split()[1])
            if line.startswith('DATA'):
                break
        a = np.frombuffer(fh.read(n * 32), dtype='<f4').reshape(n, 8)
    m = (a[:, 2] > z_lo) & (a[:, 2] < z_hi)
    return a[m, :2]


def read_bag(bag, t_targets, lidar_R_T, radar_R_T):
    """Pick, for each target time, the nearest LiDAR scan and radar frame (body frame, filtered)."""
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/livox/lidar', '/ti_mmwave/radar_scan_pcl_0']))
    ld = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4'), ('tag', 'u1'), ('line', 'u1'), ('ts', '<f8')])
    stamps = {'l': [], 'r': []}
    msgs = {'l': [], 'r': []}
    # keep only messages nearest to a target: two-step (collect stamps+raw bytes, then select) is memory heavy,
    # so first pass records header stamps + bag offsets by re-reading in the second pass.
    while r.has_next():
        topic, data, _ = r.read_next()
        m = deserialize_message(data, PointCloud2)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        k = 'l' if topic == '/livox/lidar' else 'r'
        stamps[k].append(t)
        if k == 'l':
            a = np.frombuffer(bytes(m.data), dtype=ld)
            xyz = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
            d = np.linalg.norm(xyz, axis=1)
            ok = np.isfinite(d) & (d > 0.5) & (d < 30) & (((a['tag'] & 0x30) == 0) | ((a['tag'] & 0x30) == 0x10)) & (a['line'] < 4)
            nvalid = int(ok.sum())
            xyz = xyz[ok][::2]
            msgs[k].append(((xyz @ lidar_R_T[0].T + lidar_R_T[1]).astype(np.float32), nvalid))
        else:
            n = m.width * m.height
            b = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(n, m.point_step)
            xyz = np.stack([b[:, o:o + 4].copy().view('<f4')[:, 0] for o in (0, 4, 8, 20)], 1).astype(np.float64)
            ok = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz[:, :3], axis=1) > 0.5)
            xyz = xyz[ok]
            body = xyz[:, :3] @ radar_R_T[0].T + radar_R_T[1]
            msgs[k].append(np.c_[body, xyz[:, 3]].astype(np.float32))
    out = {}
    for k in 'lr':
        st = np.array(stamps[k])
        out[k] = [(st[j], msgs[k][j]) for j in (int(np.argmin(np.abs(st - t))) for t in t_targets)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', choices=RUN)
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--map', required=True, type=Path)
    ap.add_argument('--frames', type=float, nargs='*', help='prototype: relative times [s] -> PNG')
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--speed', type=float, default=3.0)
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--out', type=Path, default=ROOT / 'media')
    a = ap.parse_args()

    runs = ROOT / 'results/runs'
    on, off = Poses(runs / f'{RUN[a.seq]}_doppler_on/poses.csv'), Poses(runs / f'{RUN[a.seq]}_doppler_off/poses.csv')
    err = {v: np.loadtxt(runs / f'{RUN[a.seq]}_doppler_{v}/trajectory_errors.csv', delimiter=',', skiprows=1) for v in ('on', 'off')}
    t0 = on.t[0] - err['on'][0, 0]  # first error sample (reference-relative) == first pose
    segs = [(float(r['start_s']), float(r['end_s'])) for r in csv.DictReader(
        open(ROOT / 'results/tables/08_label_segments.csv', encoding='utf-8-sig'))
        if r['sequence'] == a.seq and r['smoke_state'] == '1']
    T0, T1 = err['on'][0, 0], err['on'][-1, 0]
    rel = np.array(a.frames) if a.frames else np.arange(T0, T1, a.speed / a.fps)
    (lR, lT), (rR, rT) = calib()
    z_med = float(np.median(on.p[:, 2]))
    mp = read_map(a.map, z_med - 0.2, z_med + 0.9)
    print('map slice points', len(mp), flush=True)
    sensors = read_bag(a.bag, rel + t0, (lR, lT), (rR, rT))
    print('bag read', flush=True)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    axs = [fig.add_axes([0.03, 0.17, 0.46, 0.68]), fig.add_axes([0.51, 0.17, 0.46, 0.68])]
    for ax, title, c in zip(axs, ('Doppler ON  (proposed)', 'Doppler OFF  (same filter, ablation)'), (ON, OFF)):
        ax.set_facecolor(BG); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(c); s.set_linewidth(2)
        ax.set_title(title, color=c, fontsize=24, weight='bold', pad=10)
    fig.text(0.5, 0.955, f'{a.seq}  |  smoke degrades LiDAR; Radar Doppler keeps the pose on the prior map', color='w',
             ha='center', fontsize=25, weight='bold')
    banner = fig.text(0.5, 0.905, '', color='#ff4d4d', ha='center', fontsize=26, weight='bold')
    stat = [fig.text(x, 0.115, '', color=c, ha='center', fontsize=24, family='monospace', weight='bold')
            for x, c in ((0.26, ON), (0.74, OFF))]
    nv = [fig.text(x, 0.19, '', color='#9fe8ff', ha='center', va='bottom', fontsize=20, weight='bold', zorder=10,
                   bbox=dict(facecolor=BG, edgecolor='none', alpha=.8, pad=4)) for x in (.26, .74)]
    tl = fig.add_axes([0.03, 0.03, 0.94, 0.04]); tl.set_facecolor('#18202a'); tl.set_xlim(T0, T1); tl.set_yticks([])
    tl.tick_params(colors='w', labelsize=12)
    for s in tl.spines.values():
        s.set_visible(False)
    for s0, s1 in segs:
        tl.axvspan(s0, s1, color='#ff4d4d', alpha=.55, lw=0)
    cur = tl.axvline(T0, color='w', lw=3)
    fig.text(0.03, 0.075, 'red = smoke interval (released label)  |  cyan = LiDAR scan, dots = Radar (colour = Doppler)  |  '
             'data: SNAIL-Radar-Indoor (ODbL 1.0)', color='#9aa5b1', fontsize=12)

    def draw(k, t):
        for ax in axs:
            for art in list(ax.lines) + list(ax.collections):
                art.remove()
        _, (lid, nvalid) = sensors['l'][k]
        _, rad = sensors['r'][k]
        ts = t0 + t
        for ax, pose, col, v in ((axs[0], on, ON, 'on'), (axs[1], off, OFF, 'off')):
            p, R = pose.at(ts)
            ax.set_xlim(p[0] - HALF, p[0] + HALF); ax.set_ylim(p[1] - HALF, p[1] + HALF)
            m = (np.abs(mp[:, 0] - p[0]) < HALF + 2) & (np.abs(mp[:, 1] - p[1]) < HALF + 2)
            ax.scatter(mp[m, 0], mp[m, 1], s=1.2, c=MAPC, lw=0, alpha=.9)
            L = lid @ R.T + p
            ax.scatter(L[:, 0], L[:, 1], s=2.5, c=SCAN, lw=0, alpha=.75)
            Rd = rad[:, :3] @ R.T + p
            ax.scatter(Rd[:, 0], Rd[:, 1], s=70, c=rad[:, 3], cmap='coolwarm', vmin=-1.5, vmax=1.5, edgecolors='w', linewidths=.5, zorder=4)
            i = pose.t <= ts
            ax.plot(pose.p[i, 0], pose.p[i, 1], color=col, lw=2.5, zorder=5)
            ax.plot(*p[:2], 'o', color='w', ms=13, mec=col, mew=3, zorder=6)
            e = err[v][np.searchsorted(err[v][:, 0], t).clip(0, len(err[v]) - 1), 1]
            stat[0 if v == 'on' else 1].set_text(f'position error {e:8.2f} m')
            nv[0 if v == 'on' else 1].set_text(f'valid LiDAR points: {nvalid:,}')
        in_smoke = any(s0 <= t < s1 for s0, s1 in segs)
        banner.set_text('SMOKE' if in_smoke else '')
        cur.set_xdata([t, t])

    a.out.mkdir(exist_ok=True)
    name = f'{a.seq.lower()}_sensor_view'
    if a.frames:
        for k, t in enumerate(rel):
            draw(k, t)
            fig.savefig(a.out / f'{name}_t{int(t)}.png', facecolor=BG)
            print('wrote', a.out / f'{name}_t{int(t)}.png', flush=True)
        return
    w = FFMpegWriter(fps=a.fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '19'])
    with w.saving(fig, str(a.out / f'{name}.mp4'), 100):
        for k, t in enumerate(rel):
            draw(k, t)
            w.grab_frame()
    print('wrote', a.out / f'{name}.mp4', len(rel), 'frames')


if __name__ == '__main__':
    main()
