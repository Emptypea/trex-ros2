#!/usr/bin/env python3
"""plot_results.py: turn ~/trex_runs/ into README figures + a summary table (Project 1, step 9).

Usage:   python3 plot_results.py            (reads ~/trex_runs, writes into ./results/)
Needs:   sudo apt install -y python3-matplotlib

Writes:
  results/path_overlay.png    the test path with the TRUE trajectory of each controller (run 1, 0.6 m/s),
                              plus two zoomed panels where differences are visible (wave entry, goal)
  results/error_along_path.png  tracking error vs x for both controllers at every speed:
                              shows WHERE on the path the error happens (curves, not the straight)
  results/rms_by_speed.png    mean tracking RMS per speed, both controllers side by side
  results/summary.md          markdown table of means (and worst run) to paste into the README
"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')                 # draw to files, no window needed
import matplotlib.pyplot as plt

RUNS = os.path.expanduser('~/trex_runs')
OUT = 'results'
SPEEDS = ['0.2', '0.4', '0.6']
CTRLS = [('trex', 'trex (mine)', '#00a862'), ('diff_cont', 'diff_cont (stock)', '#ff5a36')]


def make_path():
    """Same test path as the follower and recorder, 1 cm spacing."""
    pts = []
    for i in range(801):
        x = i / 100.0
        pts.append((x, 0.0 if x <= 4.0 else 0.5 * (1 - math.cos(2 * math.pi * (x - 4) / 4))))
    return pts


def seg_dist(px, py, ax, ay, bx, by):
    """Point-to-segment distance (same method as run_recorder)."""
    abx, aby = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby)))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def path_dist(px, py, path):
    # Only check segments near px (path x is monotonic): much faster than all 800.
    i0 = max(0, int(px * 100) - 60)
    i1 = min(len(path) - 1, int(px * 100) + 60)
    return min(seg_dist(px, py, *path[i], *path[i + 1]) for i in range(i0, max(i0 + 1, i1)))


def load_truth(label):
    with open(os.path.join(RUNS, f'{label}_truth.csv')) as f:
        rows = list(csv.DictReader(f))
    return [float(r['x']) for r in rows], [float(r['y']) for r in rows]


def main():
    os.makedirs(OUT, exist_ok=True)
    path = make_path()
    px, py = [p[0] for p in path], [p[1] for p in path]

    with open(os.path.join(RUNS, 'results.csv')) as f:
        res = list(csv.DictReader(f))

    # ---------- 1. Path overlay with zoom panels ----------
    fig = plt.figure(figsize=(11, 6.5))
    ax = fig.add_subplot(2, 1, 1)
    z1 = fig.add_subplot(2, 2, 3)
    z2 = fig.add_subplot(2, 2, 4)
    for a in (ax, z1, z2):
        a.plot(px, py, color='#0b0b10', lw=2.5, label='test path')
    for key, name, col in CTRLS:
        x, y = load_truth(f'{key}_v0.6_run1')
        for a in (ax, z1, z2):
            a.plot(x, y, color=col, lw=1.5, label=f'{name}, ground truth')
    ax.set_aspect('equal')
    ax.set_title('Pure pursuit on the test path, 0.6 m/s, L_d = 0.5 m (ground truth)')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(loc='upper left', fontsize=9)
    z1.set_xlim(3.6, 5.2); z1.set_ylim(-0.05, 0.25); z1.set_title('Zoom: entering the wave (corner cutting)')
    z2.set_xlim(7.7, 8.05); z2.set_ylim(-0.05, 0.08); z2.set_title('Zoom: arriving at the goal (8, 0)')
    z2.plot([8.0], [0.0], 'k*', ms=12)
    for a in (z1, z2):
        a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'path_overlay.png'), dpi=150); plt.close(fig)

    # ---------- 2. Tracking error along the path ----------
    fig, axes = plt.subplots(len(SPEEDS), 1, figsize=(10, 7), sharex=True)
    for a, sp in zip(axes, SPEEDS):
        for key, name, col in CTRLS:
            x, y = load_truth(f'{key}_v{sp}_run1')
            pts = [(xi, yi) for xi, yi in zip(x, y) if math.hypot(xi, yi) > 0.02]
            a.plot([p[0] for p in pts], [path_dist(p[0], p[1], path) * 100 for p in pts],
                   color=col, lw=1.3, label=name)
        a.axvline(4.0, color='grey', ls=':', lw=1)
        a.set_ylabel('error (cm)'); a.set_title(f'{sp} m/s', fontsize=10, loc='left'); a.grid(alpha=.3)
    axes[0].legend(fontsize=9)
    axes[-1].set_xlabel('x along the path (m); dotted line = start of the wave')
    fig.suptitle('Distance from the path (ground truth), run 1 at each speed')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'error_along_path.png'), dpi=150); plt.close(fig)

    # ---------- 3. Mean RMS by speed ----------
    stats = defaultdict(list)
    for r in res:
        stats[(r['controller'], str(float(r['speed'])))].append(r)
    fig, a = plt.subplots(figsize=(7, 4))
    w = 0.38
    for k, (key, name, col) in enumerate(CTRLS):
        means = [sum(float(r['rms_cm']) for r in stats[(key, sp)]) / len(stats[(key, sp)]) for sp in SPEEDS]
        bars = a.bar([i + (k - 0.5) * w for i in range(len(SPEEDS))], means, w, color=col, label=name)
        a.bar_label(bars, fmt='%.2f', fontsize=8)
    a.axhline(3.0, color='#0b0b10', ls='--', lw=1); a.text(2.45, 3.05, 'target 3 cm', fontsize=8, ha='right')
    a.set_xticks(range(len(SPEEDS)), [f'{s} m/s' for s in SPEEDS])
    a.set_ylabel('tracking RMS (cm), mean of 4 runs'); a.set_ylim(0, 3.5); a.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rms_by_speed.png'), dpi=150); plt.close(fig)

    # ---------- 4. Markdown summary table ----------
    cols = [('rms_cm', 'Tracking RMS (cm)', 3.0), ('max_cm', 'Tracking max (cm)', 8.0),
            ('end_cm', 'End error (cm)', 5.0), ('odom_pct', 'Odometry error (%)', 0.3)]
    lines = ['| Speed | Controller | ' + ' | '.join(c[1] for c in cols) + ' | Passed |',
             '| --- | --- | ' + ' | '.join('---' for _ in cols) + ' | --- |']
    for sp in SPEEDS:
        for key, name, _ in CTRLS:
            rows = stats[(key, sp)]
            cells = []
            for c, _, _ in cols:
                v = [float(r[c]) for r in rows]
                fmt = '{:.3f}' if c == 'odom_pct' else '{:.2f}'
                cells.append(f'{fmt.format(sum(v) / len(v))} (worst {fmt.format(max(v))})')
            passed = sum(r['pass'] == 'True' for r in rows)
            lines.append(f'| {sp} m/s | {name} | ' + ' | '.join(cells) + f' | {passed}/{len(rows)} |')
    lines.append('| Target | | ' + ' | '.join(f'< {c[2]}' for c in cols) + ' | |')
    with open(os.path.join(OUT, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nFigures and summary written to {os.path.abspath(OUT)}/')


if __name__ == '__main__':
    main()
