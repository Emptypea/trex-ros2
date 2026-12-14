#!/usr/bin/env python3
"""dropout_times.py: WHEN to cut the gyro for S4 (Project 2, step 9). Reads a RECORDED bag.

Placements (the gap is always drop_len = 2.0 s and ENDS at the recovery time t_r):
  curve : t_r = first ground-truth stamp with x >= 6.0 m, the top of the hump, where the turn rate
          is largest (|w| about 0.49 rad/s at 0.4 m/s) and steady. Gap = the 2 s before it.
  stop  : t_r = 0.5 s after the wheels stop (|v| < 0.005 m/s and |w| < 0.005 rad/s), so the gap
          covers the end of the drive AND the brake twist the wheels miss.
Prints ONE line: "<drop_start> <drop_len> <place> <t_r>" (seconds, header-stamp clock), which
replay_bag.sh saves as <out>/dropout.txt and passes to gyro_dropout as drop_start.
Usage (ROS sourced): python3 dropout_times.py ~/trex_bags/testA_2 curve
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_bag import odom_arrays, read_bag  # noqa: E402  (same folder)

DROP_LEN = 2.0
STILL_V, STILL_W = 0.005, 0.005


def recovery_time(truth, wheels, place):
    """truth, wheels: dicts of arrays from odom_arrays(). Returns t_r (s)."""
    if place == 'curve':
        hit = np.nonzero(truth['x'] >= 6.0)[0]
        if len(hit) == 0:
            sys.exit('truth never reaches x = 6.0 m: is this a test-path bag?')
        return float(truth['t'][hit[0]])
    if place == 'stop':
        moving = np.nonzero(np.abs(wheels['v']) > STILL_V)[0]
        if len(moving) == 0:
            sys.exit('the wheels never move in this bag')
        t_move = wheels['t'][moving[0]]
        still = (np.abs(wheels['v']) < STILL_V) & (np.abs(wheels['w']) < STILL_W) & (wheels['t'] > t_move + 1.0)
        idx = np.nonzero(still)[0]
        if len(idx) == 0:
            sys.exit('the wheels never stop after moving')
        return float(wheels['t'][idx[0]] + 0.5)
    sys.exit(f'unknown place {place!r} (use curve or stop)')


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    bag, place = os.path.expanduser(sys.argv[1].rstrip('/')), sys.argv[2]
    data = read_bag(bag)
    truth = odom_arrays(data['/ground_truth/odom'])
    wheels = odom_arrays(data['/trex_cont/odom'])
    t_r = recovery_time(truth, wheels, place)
    print(f'{t_r - DROP_LEN:.6f} {DROP_LEN:.1f} {place} {t_r:.6f}')


if __name__ == '__main__':
    main()
