#!/usr/bin/env python3
"""animate_run.py: turn one recorded run into the README GIF (Project 1, step 9).

Usage (run from ~/ros2_ws/src):
    python3 trex_eval/scripts/animate_run.py                       # default run: trex_v0.6_run1
    python3 trex_eval/scripts/animate_run.py trex_v0.4_run1        # any label in ~/trex_runs
    python3 trex_eval/scripts/animate_run.py trex_v0.4_run1 docs/trex_v0.4.gif   # choose the output file
Writes:  docs/trex_path_animated.gif (unless you give an output file)

What you see:
  top    the whole test path (black) and trex's TRUE position from Gazebo (green trail + robot box)
  bottom a 1 m wide window that follows the robot, so the centimetre-level error is visible,
         plus a live readout: time, speed, tracking error now and the worst so far
Everything is measured ground truth from <label>_truth.csv (columns t, x, y). Heading is not
stored in that file, so the robot box is pointed along its direction of motion.
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')                       # draw to a file, no window needed
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

RUNS = os.path.expanduser('~/trex_runs')
LABEL = sys.argv[1] if len(sys.argv) > 1 else 'trex_v0.6_run1'
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join('docs', 'trex_path_animated.gif')
FPS = 15                                    # GIF frames per second (real time: 1 frame = 1/15 s)
TAIL_S = 1.0                                # hold the last frame this long before the GIF loops
GREEN, INK, GREY = '#00a862', '#0b0b10', '#9a9aa5'


def make_path():
    """Same test path as path_follower and run_recorder, 1 cm spacing."""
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
    i0 = max(0, int(px * 100) - 60)
    i1 = min(len(path) - 1, int(px * 100) + 60)
    return min(seg_dist(px, py, *path[i], *path[i + 1]) for i in range(i0, max(i0 + 1, i1)))


def load_truth(label):
    with open(os.path.join(RUNS, f'{label}_truth.csv')) as f:
        rows = list(csv.DictReader(f))
    return [(float(r['t']), float(r['x']), float(r['y'])) for r in rows]


def robot_shape(x, y, th, length=0.30, width=0.24):
    """Corners of a box centred on (x, y), pointing along th, with a notch marking the front."""
    c, s = math.cos(th), math.sin(th)
    local = [(-length / 2, -width / 2), (length / 2, -width / 2), (length / 2 + 0.06, 0.0),
             (length / 2, width / 2), (-length / 2, width / 2)]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in local]


def main():
    path = make_path()
    px, py = [p[0] for p in path], [p[1] for p in path]
    truth = load_truth(LABEL)
    t0 = truth[0][0]

    # Resample to one sample per GIF frame (truth arrives at ~50 Hz, the GIF runs at 15).
    frames, j = [], 0
    t_end = truth[-1][0]
    n = int((t_end - t0) * FPS) + 1
    for k in range(n):
        t = t0 + k / FPS
        while j + 1 < len(truth) and truth[j + 1][0] <= t:
            j += 1
        frames.append(j)
    frames += [frames[-1]] * int(TAIL_S * FPS)

    # Heading from motion: direction from a sample ~0.1 s back. Keep the last one when standing still.
    heading, th = [], 0.0
    for i in range(len(truth)):
        k = max(0, i - 5)
        dx, dy = truth[i][1] - truth[k][1], truth[i][2] - truth[k][2]
        if math.hypot(dx, dy) > 0.005:
            th = math.atan2(dy, dx)
        heading.append(th)

    # Tracking error per sample, and speed per sample (from the same 0.1 s window).
    err = [path_dist(x, y, path) * 100 for _, x, y in truth]
    speed = []
    for i in range(len(truth)):
        k = max(0, i - 5)
        dt = truth[i][0] - truth[k][0]
        speed.append(math.hypot(truth[i][1] - truth[k][1], truth[i][2] - truth[k][2]) / dt if dt > 0 else 0.0)

    ctrl = 'my controller' if LABEL.startswith('trex') else 'stock diff_cont'
    fig = plt.figure(figsize=(8, 5.6), dpi=100)
    top = fig.add_axes([0.07, 0.56, 0.9, 0.36])
    zoom = fig.add_axes([0.07, 0.08, 0.5, 0.38])
    info = fig.add_axes([0.62, 0.08, 0.35, 0.38]); info.axis('off')
    fig.suptitle(f'trex following the test path with pure pursuit ({ctrl}, Gazebo ground truth)', fontsize=11)

    for a in (top, zoom):
        a.plot(px, py, color=INK, lw=2, zorder=1)
        a.set_aspect('equal')
    top.set_xlim(-0.3, 8.3); top.set_ylim(-0.35, 1.25)
    top.set_xlabel('x (m)', fontsize=9); top.tick_params(labelsize=8)
    zoom.set_title('1 m window following the robot', fontsize=9)
    zoom.tick_params(labelsize=7)

    trail_top, = top.plot([], [], color=GREEN, lw=2, zorder=2)
    trail_zoom, = zoom.plot([], [], color=GREEN, lw=2.5, zorder=2)
    body_top = Polygon(robot_shape(0, 0, 0), closed=True, fc=GREEN, ec=INK, lw=0.8, zorder=3)
    body_zoom = Polygon(robot_shape(0, 0, 0), closed=True, fc='none', ec=GREEN, lw=1.2, ls='--', zorder=3)
    top.add_patch(body_top); zoom.add_patch(body_zoom)
    dot_zoom, = zoom.plot([], [], 'o', color=INK, ms=4, zorder=4)
    text = info.text(0.0, 0.95, '', va='top', family='monospace', fontsize=10)
    info.text(0.0, 0.05, 'black = test path\ngreen = where trex really went', va='bottom', fontsize=9, color=GREY)

    def draw(f):
        i = frames[f]
        t, x, y = truth[i]
        xs = [s[1] for s in truth[:i + 1]]; ys = [s[2] for s in truth[:i + 1]]
        trail_top.set_data(xs, ys); trail_zoom.set_data(xs, ys)
        body_top.set_xy(robot_shape(x, y, heading[i]))
        body_zoom.set_xy(robot_shape(x, y, heading[i]))
        dot_zoom.set_data([x], [y])
        zoom.set_xlim(x - 0.5, x + 0.5); zoom.set_ylim(y - 0.33, y + 0.33)
        worst = max(err[:i + 1])
        text.set_text(f'time      {t - t0:5.1f} s\n'
                      f'speed     {speed[i]:5.2f} m/s\n'
                      f'error now {err[i]:5.1f} cm\n'
                      f'worst     {worst:5.1f} cm')
        return trail_top, trail_zoom, body_top, body_zoom, dot_zoom, text

    os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(OUT, writer=PillowWriter(fps=FPS))
    print(f'Wrote {OUT}: {len(frames)} frames, {os.path.getsize(OUT) / 1e6:.1f} MB, from {LABEL}')


if __name__ == '__main__':
    main()
