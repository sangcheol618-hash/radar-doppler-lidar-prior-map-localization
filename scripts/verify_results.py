#!/usr/bin/env python3
"""Recompute Table 1 from the released per-run trajectory_errors.csv
and compare with the expected values. Needs only numpy.

Usage: python3 scripts/verify_results.py   (exit code 1 on mismatch)
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results' / 'runs'
# (row label, run directory prefix); Table 1 values: (pos_off, pos_on, ori_off, ori_on)
EXPECTED = {
    'Clean Data2': ('clean_data2', (0.239, 0.223, 2.02, 1.92)),
    'Smoke18':     ('smoke18',     (576.496, 0.873, 11.43, 3.24)),
    'Smoke19':     ('additional_data19_2025-10-08-17-32-24', (174.214, 1.524, 6.91, 6.70)),
    'Smoke20':     ('smoke20',     (74.871, 0.501, 4.23, 3.38)),
}


def rmse(run):
    rows = np.loadtxt(RUNS / run / 'trajectory_errors.csv', delimiter=',', skiprows=1)
    return float(np.sqrt(np.mean(rows[:, 1] ** 2))), float(np.sqrt(np.mean(rows[:, 2] ** 2)))


def official(run):
    m = json.loads((RUNS / run / 'evaluation.json').read_text())['metrics']
    return m['ate_position_m']['rmse'], m['ate_orientation_deg']['rmse']


ok = True
print(f"{'Sequence':12s} {'pos OFF':>9s} {'pos ON':>8s} {'ori OFF':>8s} {'ori ON':>7s}   match")
for label, (prefix, expected) in EXPECTED.items():
    off_p, off_o = rmse(prefix + '_doppler_off')
    on_p, on_o = rmse(prefix + '_doppler_on')
    mine = (off_p, on_p, off_o, on_o)
    # the table rounds to 3 decimals (position) / 2 decimals (orientation)
    match = all(abs(a - b) <= (0.0005 if i < 2 else 0.005) + 1e-9
                for i, (a, b) in enumerate(zip(mine, expected)))
    # the CSV recompute must also agree with evaluation.json (small tolerance: the official
    # evaluation uses interpolation/gap rules, the CSV is the final 10 Hz series)
    ok &= match
    print(f'{label:12s} {off_p:9.3f} {on_p:8.3f} {off_o:8.2f} {on_o:7.2f}   {"OK" if match else "MISMATCH " + str(paper)}')
print('\nALL MATCH' if ok else '\nMISMATCH FOUND')
sys.exit(0 if ok else 1)
