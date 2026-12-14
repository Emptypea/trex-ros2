#!/usr/bin/env python3
"""slip_trace.py: what did an EKF's speed and position do through the stop? (Project 2, step 10b)
Reads a REPLAY bag (written by replay_bag.sh) and prints, every 20 ms around the wheel stop:
wheels v, truth forward speed, the EKF's v, and the EKF's position / heading error. Then where its max error is.
Usage: python3 slip_trace.py ~/trex_bags/split_1_v8 v8
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slip_check import read_bag, odom_arrays, body_velocity   # noqa: E402

bag, est = os.path.expanduser(sys.argv[1].rstrip('/')), sys.argv[2]
d = read_bag(bag)
tr, wh = odom_arrays(d['/ground_truth/odom']), odom_arrays(d['/trex_cont/odom'])
ek = odom_arrays(d[f'/trex_est/odom_{est}'])
vx_t, _, _ = body_velocity(tr)
mv = np.abs(wh['v']) > 0.05
i_last = np.nonzero(mv)[0][-1]
t_stop = wh['t'][i_last + 1]
ex = ek['x'] - np.interp(ek['t'], tr['t'], tr['x'])
ey = ek['y'] - np.interp(ek['t'], tr['t'], tr['y'])
epos = np.hypot(ex, ey)
ehdg = np.degrees(np.arctan2(np.sin(ek['yaw'] - np.interp(ek['t'], tr['t'], tr['yaw'])),
                             np.cos(ek['yaw'] - np.interp(ek['t'], tr['t'], tr['yaw']))))
print(f'wheel stop at {t_stop:.3f} (bag stamp). t below is relative to it.')
print(f'{"t":>6} | {"whl v":>6} {"true vx":>7} {"ekf v":>7} | {"pos err cm":>10} {"hdg err":>8}')
for k in np.arange(-0.1, 1.0, 0.02):
    t = t_stop + k
    print(f'{k:+6.2f} | {np.interp(t, wh["t"], wh["v"]):6.3f} {np.interp(t, tr["t"], vx_t):7.3f} '
          f'{np.interp(t, ek["t"], ek["v"]):7.3f} | {100*np.interp(t, ek["t"], epos):10.2f} '
          f'{np.interp(t, ek["t"], ehdg):+8.2f}')
i = int(np.argmax(epos))
print(f'\nmax position error {100*epos[i]:.2f} cm at t = {ek["t"][i] - t_stop:+.3f} s from the wheel stop; '
      f'end {100*epos[-1]:.2f} cm')
