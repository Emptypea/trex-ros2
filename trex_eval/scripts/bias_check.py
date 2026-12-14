#!/usr/bin/env python3
"""bias_check.py: how well did the EKF learn the gyro bias? (Project 2, step 8, scenario S3)

Reads a replay bag with /trex_est/bias_<name> (geometry_msgs/Vector3Stamped from ekf_node v7:
x = b_hat, y = its 1-sigma) and /trex_cont/odom, plus <bag>/gyro_bias.txt (the TRUE injected bias,
written by replay_bag.sh; missing = 0, i.e. a nominal bag).
Prints one line per bias topic:
    bias_<name>: b@10s ...  b@move ...  b_end ...  sigma_end ...  true ...  err@10s ...  S3-bias PASS/FAIL
S3 bias rule (agreed 2026-12-08): |b_hat - true| <= 0.002 rad/s, 10 s after the filter starts.
Usage (ROS sourced): python3 bias_check.py ~/trex_bags/testA_2_bias_v7
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_bag import read_bag  # noqa: E402  (same folder)

TOL = 0.002


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bag = os.path.expanduser(sys.argv[1].rstrip('/'))
    true_file = os.path.join(bag, 'gyro_bias.txt')
    true_b = float(open(true_file).read().split()[0]) if os.path.exists(true_file) else 0.0
    data = read_bag(bag)
    topics = [t for t in data if t.startswith('/trex_est/bias_') and data[t]]
    print('\n=== S3  gyro bias estimate (rad/s) ===')
    if not topics:
        print('no /trex_est/bias_* topic in this bag (ekf_node older than v7?)')
        return
    odom = data.get('/trex_cont/odom', [])
    t_move = next((s for s, m in odom if abs(m.twist.twist.linear.x) > 0.005), None)
    for topic in sorted(topics):
        t = np.array([s for s, _ in data[topic]])
        b = np.array([m.vector.x for _, m in data[topic]])
        sig = np.array([m.vector.y for _, m in data[topic]])
        at = lambda tq: b[min(np.searchsorted(t, tq), len(b) - 1)]
        b10 = at(t[0] + 10.0)
        bmove = at(t_move) if t_move is not None else float('nan')
        err = b10 - true_b
        name = 'bias_' + topic[len('/trex_est/bias_'):]
        print(f'{name}: b@10s {b10:.5f}  b@move {bmove:.5f}  b_end {b[-1]:.5f}  sigma_end {sig[-1]:.1e}  '
              f'true {true_b:.4f}  err@10s {err:+.5f}  S3-bias {"PASS" if abs(err) <= TOL else "FAIL"}')
        # while driving, how far did b_hat wander from where it was when the robot started moving?
        if t_move is not None:
            drive = t >= t_move
            print(f'{"":{len(name)}s}  while driving: b_hat min {b[drive].min():.5f}  max {b[drive].max():.5f}')


if __name__ == '__main__':
    main()
