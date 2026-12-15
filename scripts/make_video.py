#!/usr/bin/env python3
"""Render a trajectory/error animation (mp4 + poster PNG) from the released result files.

Uses only released outputs: results/runs/<seq>_doppler_{on,off}/{poses.csv,trajectory_errors.csv,matches.json}
and results/tables/08_label_segments.csv. The (non-redistributed) reference trajectory is not drawn;
position error is plotted instead. Needs numpy, matplotlib, ffmpeg.

Usage: python3 scripts/make_video.py [Smoke18|Smoke19|Smoke20] [--speed 3]
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

ROOT = Path(__file__).resolve().parents[1]
RUN = {'Smoke18': 'smoke18', 'Smoke19': 'additional_data19_2025-10-08-17-32-24', 'Smoke20': 'smoke20'}
ON, OFF, SMOKE = '#0072B2', '#D55E00', '#999999'


def load(seq, variant):
    d = ROOT / 'results' / 'runs' / f'{RUN[seq]}_doppler_{variant}'
    err = np.loadtxt(d / 'trajectory_errors.csv', delimiter=',', skiprows=1)
    poses = np.loadtxt(d / 'poses.csv', delimiter=',', skiprows=1)
    matches = json.loads((d / 'matches.json').read_text())
    return err, poses, matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', nargs='?', default='Smoke18', choices=RUN)
    ap.add_argument('--speed', type=float, default=3.0)
    ap.add_argument('--fps', type=int, default=25)
    a = ap.parse_args()
    err_on, pose_on, m_on = load(a.seq, 'on')
    err_off, _, m_off = load(a.seq, 'off')
    # the first error sample (relative_s) is the +5 s initialisation == first pose time
    t0 = pose_on[0, 0] - err_on[0, 0]
    t_rel = pose_on[:, 0] - t0
    segs = [(float(r['start_s']), float(r['end_s'])) for r in csv.DictReader(
        open(ROOT / 'results/tables/08_label_segments.csv', encoding='utf-8-sig'))
        if r['sequence'] == a.seq and r['smoke_state'] == '1']
    T0, T1 = err_on[0, 0], err_on[-1, 0]

    fig = plt.figure(figsize=(16, 9), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[3, 1], hspace=.28, wspace=.2)
    axm, axe, axl = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    fig.suptitle(f'{a.seq}: Radar-Doppler-aided LiDAR prior-map localization (Doppler ON vs OFF)', fontsize=17, weight='bold')

    axm.plot(pose_on[:, 1], pose_on[:, 2], color='#cccccc', lw=1)
    axm.set_aspect('equal'); axm.set_xlabel('x [m] (map frame)'); axm.set_ylabel('y [m]')
    axm.set_title('Estimated trajectory (Doppler ON)')
    path, = axm.plot([], [], color=ON, lw=2.5); dot, = axm.plot([], [], 'o', color=ON, ms=10)

    axe.set_yscale('log'); axe.set_xlim(T0, T1)
    axe.set_ylim(1e-2, max(2e3, err_off[:, 1].max() * 1.5))
    axe.set_ylabel('position error vs reference [m]'); axe.grid(alpha=.3, which='both')
    axe.axhline(1, color='k', lw=.6, ls=':')
    for s, e in segs:
        for ax in (axe, axl):
            ax.axvspan(s, e, color=SMOKE, alpha=.25, lw=0)
    l_on, = axe.plot([], [], color=ON, lw=2.4, label='Doppler ON (proposed)')
    l_off, = axe.plot([], [], color=OFF, lw=2.4, label='Doppler OFF (same filter, ablation)')
    axe.legend(loc='upper left', fontsize=12)
    txt = axe.text(.99, .05, '', transform=axe.transAxes, ha='right', va='bottom', fontsize=14, family='monospace')
    axe.set_title('Gray bands = smoke intervals (released labels)')

    axl.set_xlim(T0, T1); axl.set_ylim(-.6, 1.6); axl.set_yticks([0, 1]); axl.set_yticklabels(['OFF', 'ON'])
    axl.set_xlabel('time since reference start [s]'); axl.set_title('Accepted LiDAR map corrections', fontsize=11)
    for y, m, c in ((1, m_on, ON), (0, m_off, OFF)):
        acc = [r['relative_s'] for r in m if r['accepted']]
        axl.plot(acc, [y] * len(acc), '|', color=c, ms=14)
    cur = [ax.axvline(T0, color='k', lw=1.2) for ax in (axe, axl)]

    out = ROOT / 'media'; out.mkdir(exist_ok=True)
    name = f'{a.seq.lower()}_doppler_on_off'
    step = a.speed / a.fps
    times = np.arange(T0, T1, step)
    w = FFMpegWriter(fps=a.fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20'])
    with w.saving(fig, str(out / f'{name}.mp4'), 120):
        for k, t in enumerate(times):
            i = np.searchsorted(t_rel, t); j = np.searchsorted(err_on[:, 0], t); q = np.searchsorted(err_off[:, 0], t)
            path.set_data(pose_on[:i, 1], pose_on[:i, 2]); dot.set_data(pose_on[max(i - 1, 0):i, 1], pose_on[max(i - 1, 0):i, 2])
            l_on.set_data(err_on[:j, 0], np.maximum(err_on[:j, 1], 1e-3)); l_off.set_data(err_off[:q, 0], np.maximum(err_off[:q, 1], 1e-3))
            for c in cur: c.set_xdata([t, t])
            e_on = err_on[min(j, len(err_on) - 1), 1]; e_off = err_off[min(q, len(err_off) - 1), 1]
            txt.set_text(f't = {t - T0:5.1f} s\nON  {e_on:8.2f} m\nOFF {e_off:8.2f} m')
            w.grab_frame()
            if k == int(len(times) * .62): fig.savefig(out / f'{name}_poster.png', dpi=120)
    print('wrote', out / f'{name}.mp4', len(times), 'frames')


if __name__ == '__main__':
    main()
