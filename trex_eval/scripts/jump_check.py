#!/usr/bin/env python3
"""jump_check.py: does trex's EKF jump when the gyro comes back? (Project 2, step 9, scenario S4)

Reads replay bags written by  DROP=curve|stop EST=<label> ./replay_bag.sh N  . Each contains:
    /trex_est/odom_<EST>      the EKF fed the gyro WITH the 2 s gap        ("drop")
    /trex_est/odom_<EST>ref   the same EKF fed the same gyro WITHOUT a gap ("ref")
    /imu                      the gyro the drop filter saw (has the gap)
    /ground_truth/odom
plus <bag>/dropout.txt  "<drop_start> <drop_len> <place> <t_r>"  (from dropout_times.py).

The jump is measured against the reference filter, not against truth: both filters see the same
wheel messages with the same stamps, so everything except the gap cancels (stamp offsets, wheel
errors, gyro noise). With d(t) = drop pose - ref pose and t_r = the first gyro stamp after the gap:
    J_pos = | d_xy(t_r + 0.1) - d_xy(t_r - 0.1) |       (cm)
    J_hdg = | d_yaw(t_r + 0.1) - d_yaw(t_r - 0.1) |     (deg)
S4 rule (agreed 2026-12-14): on every bag and both placements
    J_pos < 1.0 cm  AND  J_hdg < 0.1 deg  AND  the drop filter published as many messages as ref (+-2)
Reported, not judged: the truth-based jump (same formula on drop - truth), the cost of the gap
|d| at t_r, end heading/position vs truth for drop / ref / wheels, and the heading 1-sigma
sqrt(P_thth) (published covariance) at the start and end of the gap.

Usage (ROS sourced): python3 jump_check.py ~/trex_bags/testA_{1,2,3,4}_dropcurve_v7 ~/trex_bags/testA_{1,2,3,4}_dropstop_v7
Writes <bag>/s4.png (drop - ref and the heading sigma vs time, gap shaded) next to each bag.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WIN = 0.1          # s each side of t_r
TOL_POS = 1.0      # cm
TOL_HDG = 0.1      # deg
TOL_COUNT = 2      # messages


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def pose_at(e, tq):
    """x, y, yaw of an odom_arrays dict at time(s) tq (linear interpolation, yaw unwrapped)."""
    return np.interp(tq, e['t'], e['x']), np.interp(tq, e['t'], e['y']), np.interp(tq, e['t'], e['yaw'])


def jump(a, b, t_r):
    """Change of (a - b) across [t_r - WIN, t_r + WIN]: (cm, deg)."""
    xa0, ya0, ha0 = pose_at(a, t_r - WIN)
    xb0, yb0, hb0 = pose_at(b, t_r - WIN)
    xa1, ya1, ha1 = pose_at(a, t_r + WIN)
    xb1, yb1, hb1 = pose_at(b, t_r + WIN)
    dpos = np.hypot((xa1 - xb1) - (xa0 - xb0), (ya1 - yb1) - (ya0 - yb0))
    dhdg = wrap((ha1 - hb1) - (ha0 - hb0))
    return 100 * dpos, np.degrees(abs(dhdg))


def diff_at(a, b, tq):
    xa, ya, ha = pose_at(a, tq)
    xb, yb, hb = pose_at(b, tq)
    return 100 * np.hypot(xa - xb, ya - yb), np.degrees(wrap(ha - hb))


def check(arr, meta):
    """arr: {'drop','ref','truth','wheels': odom dicts (+ 'sig' = heading sigma rad for drop/ref),
    'imu_t': gyro stamps the drop filter saw}. meta: (drop_start, drop_len, place).
    Returns a dict of results."""
    drop_start, drop_len, place = meta
    drop_end = drop_start + drop_len
    imu_t = arr['imu_t']
    after = imu_t[imu_t >= drop_end - 1e-9]
    before = imu_t[imu_t < drop_start]
    if len(after) == 0 or len(before) == 0:
        raise ValueError('no gyro readings on both sides of the gap')
    t_r = float(after[0])
    gap = t_r - float(before[-1])
    inside = int(np.sum((imu_t >= drop_start) & (imu_t < drop_end)))
    D, R, T = arr['drop'], arr['ref'], arr['truth']
    r = dict(place=place, t_r=t_r, gap=gap, inside=inside)
    r['J_pos'], r['J_hdg'] = jump(D, R, t_r)
    r['Jt_pos'], r['Jt_hdg'] = jump(D, T, t_r)          # vs truth, for information
    r['Jref_t_pos'], r['Jref_t_hdg'] = jump(R, T, t_r)  # what the same window looks like with no gap
    r['cost_pos'], r['cost_hdg'] = diff_at(D, R, t_r)
    r['n_drop'], r['n_ref'] = len(D['t']), len(R['t'])
    r['max_dt_ms'] = 1000 * float(np.max(np.diff(D['t'])))
    t_end = min(D['t'][-1], R['t'][-1], T['t'][-1])
    for name in ('drop', 'ref', 'wheels'):
        p, h = diff_at(arr[name], T, t_end)
        r[f'end_pos_{name}'], r[f'end_hdg_{name}'] = p, h
    for name in ('drop', 'ref'):
        e = arr[name]
        r[f'sig0_{name}'] = np.degrees(np.interp(drop_start, e['t'], e['sig']))
        r[f'sig1_{name}'] = np.degrees(np.interp(t_r - 1e-3, e['t'], e['sig']))
    r['pass'] = (r['J_pos'] < TOL_POS and r['J_hdg'] < TOL_HDG
                 and abs(r['n_drop'] - r['n_ref']) <= TOL_COUNT and inside == 0)
    return r


def load(bag):
    from analyze_bag import odom_arrays, read_bag
    meta_file = os.path.join(bag, 'dropout.txt')
    if not os.path.exists(meta_file):
        raise ValueError(f'no {meta_file} (run replay_bag.sh with DROP=curve or DROP=stop)')
    f = open(meta_file).read().split()
    meta = (float(f[0]), float(f[1]), f[2])
    data = read_bag(bag)
    refs = [t for t in data if t.startswith('/trex_est/odom_') and t.endswith('ref') and data[t]]
    if len(refs) != 1:
        raise ValueError(f'expected one /trex_est/odom_<EST>ref topic, found {refs}')
    ref_topic = refs[0]
    drop_topic = ref_topic[:-len('ref')]
    if not data.get(drop_topic):
        raise ValueError(f'no messages on {drop_topic}')
    arr = {}
    for name, topic in (('drop', drop_topic), ('ref', ref_topic)):
        arr[name] = odom_arrays(data[topic])
        arr[name]['sig'] = np.sqrt(np.array([m.pose.covariance[35] for _, m in data[topic]]))
    arr['truth'] = odom_arrays(data['/ground_truth/odom'])
    arr['wheels'] = odom_arrays(data['/trex_cont/odom'])
    arr['imu_t'] = np.array([s for s, _ in data['/imu']])
    return arr, meta, drop_topic


def plot(bag, arr, r, meta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D, R = arr['drop'], arr['ref']
    t = D['t']
    dp, dh = diff_at(D, R, t)
    t0 = meta[0]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for a in ax:
        a.axvspan(0, meta[1], color='0.85', label='gyro gap')
        a.axvline(r['t_r'] - t0, color='k', lw=0.8, ls='--')
        a.grid(alpha=0.3)
    ax[0].plot(t - t0, dp, lw=1.2)
    ax[0].set_ylabel('|drop - ref| pos (cm)')
    ax[1].plot(t - t0, dh, lw=1.2)
    ax[1].set_ylabel('drop - ref heading (deg)')
    ax[2].plot(t - t0, np.degrees(D['sig']), lw=1.2, label='drop')
    ax[2].plot(R['t'] - t0, np.degrees(R['sig']), lw=1.2, label='ref')
    ax[2].set_ylabel('heading 1-sigma (deg)')
    ax[2].set_xlabel('time since gap start (s)')
    ax[2].legend()
    ax[0].set_title(f'{os.path.basename(bag)}: J_pos {r["J_pos"]:.3f} cm, J_hdg {r["J_hdg"]:.4f} deg '
                    f'-> {"PASS" if r["pass"] else "FAIL"}')
    for a in ax:
        a.set_xlim(-3, meta[1] + 6)
    fig.tight_layout()
    fig.savefig(os.path.join(bag, 's4.png'), dpi=110)
    plt.close(fig)


def main():
    bags = [os.path.expanduser(b.rstrip('/')) for b in sys.argv[1:]]
    if not bags:
        print(__doc__)
        sys.exit(1)
    rows = []
    for bag in bags:
        try:
            arr, meta, topic = load(bag)
            r = check(arr, meta)
        except ValueError as ex:
            print(f'{os.path.basename(bag)}: {ex}')
            continue
        try:
            plot(bag, arr, r, meta)
        except Exception as ex:   # a plot problem must not hide the numbers
            print(f'{os.path.basename(bag)}: plot failed ({ex})')
        rows.append((os.path.basename(bag), r))

    print('\n=== S4  gyro dropout 2 s: jump at recovery (drop filter minus reference filter) ===')
    print(f'{"bag":24s} {"place":6s} {"gap s":>6s} {"J_pos cm":>9s} {"J_hdg deg":>10s} '
          f'{"msgs drop/ref":>14s} {"max dt ms":>9s}  verdict')
    for name, r in rows:
        print(f'{name:24s} {r["place"]:6s} {r["gap"]:6.3f} {r["J_pos"]:9.3f} {r["J_hdg"]:10.4f} '
              f'{r["n_drop"]:>6d}/{r["n_ref"]:<7d} {r["max_dt_ms"]:9.1f}  {"PASS" if r["pass"] else "FAIL"}'
              + ('' if r['inside'] == 0 else f'  ({r["inside"]} gyro msgs INSIDE the gap: dropout node not working)'))
    print(f'rule: J_pos < {TOL_POS} cm and J_hdg < {TOL_HDG} deg and message counts within {TOL_COUNT}')

    print('\n--- reported, not judged ---')
    print(f'{"bag":24s} {"Jtruth cm/deg":>15s} {"same, ref":>15s} {"cost@t_r cm/deg":>16s} '
          f'{"sig_th start->end drop":>23s} {"ref":>13s}')
    for name, r in rows:
        print(f'{name:24s} {r["Jt_pos"]:6.3f}/{r["Jt_hdg"]:<8.4f} {r["Jref_t_pos"]:6.3f}/{r["Jref_t_hdg"]:<8.4f} '
              f'{r["cost_pos"]:6.3f}/{r["cost_hdg"]:<+9.4f} {r["sig0_drop"]:9.3f} -> {r["sig1_drop"]:<9.3f} '
              f'{r["sig0_ref"]:5.3f}->{r["sig1_ref"]:.3f}')
    print(f'\n{"bag":24s} {"end hdg deg: drop":>18s} {"ref":>7s} {"wheels":>7s}   {"end pos cm: drop":>17s} '
          f'{"ref":>6s} {"wheels":>7s}')
    for name, r in rows:
        print(f'{name:24s} {r["end_hdg_drop"]:18.3f} {r["end_hdg_ref"]:7.3f} {r["end_hdg_wheels"]:7.3f}   '
              f'{r["end_pos_drop"]:17.2f} {r["end_pos_ref"]:6.2f} {r["end_pos_wheels"]:7.2f}')
    if rows:
        ok = all(r['pass'] for _, r in rows)
        print(f'\nS4 overall ({len(rows)} runs): {"PASS" if ok else "FAIL"}'
              + ('' if len(rows) == 8 else '   (the agreed test is 8 runs: 4 bags x curve, stop)'))


if __name__ == '__main__':
    main()
