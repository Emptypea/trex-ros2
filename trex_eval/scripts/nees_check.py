#!/usr/bin/env python3
"""nees_check.py: is the EKF honest about its own pose error? (Project 2, step 11a)

    S1..S4 asked "how big is the error?". NEES asks "is the error as big as the filter SAYS it is?".
    The filter publishes a covariance P with every pose. If P says sigma_theta = 0.1 deg, the heading
    should really be about 0.1 deg off, not 0.01 deg (filter too pessimistic) or 1 deg (overconfident).

    e   = [x_hat - x, y_hat - y, wrap(th_hat - th)]     estimate minus Gazebo truth (m, m, rad)
    P   = the filter's 3x3 pose covariance (x, y, th), cross terms included
    eps = e^T P^-1 e                                    the error in units of the filter's own sigma, squared
    A consistent filter gives eps ~ chi2(3 dof): on average 3. eps >> 3: overconfident. eps << 3: pessimistic.
    Averaging N runs at the same moment: N * eps_bar ~ chi2(3N), so the band gets narrower (paper exercise 7, Q2).

NEES rule (agreed 2026-12-15, before any run), clean bags testA_1..4, v8.3:
    window    = drive start (first wheel |v| > 0.02 m/s) .. wheels stop + 2 s, each bag on its own clock,
                resampled at 10 Hz, cut to the shortest bag
    eps_bar_k = mean over the 4 bags at grid step k; band for N = 4 (3 dof): [1.10, 5.83]
    PASS if (a) the time mean of eps_bar_k is inside the band
        AND (b) at least 90 % of the eps_bar_k samples are inside it (so a good mean can't hide a bad curve, Q3c).
    Reported only (not graded): position (2 dof) and heading (1 dof) parts, each bag vs its single-run band
    [0.216, 9.35], max, best lag, and the split-ice bags.

Reads
    ~/trex_bags/<prefix>_<N>_<est>   (the folder replay_bag.sh writes)
    topics: /trex_est/odom_<est> (pose + covariance), /ground_truth/odom (truth), /trex_cont/odom (wheels, for the window)

Writes ~/trex_bags/nees_<prefix>_<est>.png (one plot for all the bags, so it sits next to them, not inside one).

Usage (ROS sourced, so rosbag2_py imports)
    python3 nees_check.py --est v83 1                          one bag first, as a sanity check
    python3 nees_check.py --est v83 1 2 3 4                    the graded run
    python3 nees_check.py --est v83 --prefix split 1 2 3 4     info only
"""
import argparse
import os
import sys

import numpy as np

# Reuse the bag reader and helpers from analyze_bag.py (same folder).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_bag import best_lag, odom_arrays, read_bag, wrap   # noqa: E402

V_MOVE = 0.02      # m/s: wheel speed above this counts as "moving" (sets the drive window)
T_AFTER = 2.0      # s: keep this long after the wheels stop (covers the brake and the settle)
RATE = 10.0        # Hz: common time grid. Not about independence (samples are correlated anyway, Q3)
MIN_INSIDE = 0.90  # rule part (b): share of eps_bar samples that must be inside the band

# chi2 2.5 % / 97.5 % points by degrees of freedom (from scipy.stats.chi2.ppf; hard-coded so scipy isn't needed).
# Keys are dof * n_runs. Add a key here if you ever run with another number of bags.
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.2158, 9.348), 4: (0.4844, 11.143),
           6: (1.237, 14.449), 8: (2.180, 17.535), 9: (2.700, 19.023), 12: (4.404, 23.337)}


# ----------------------------------------------------------------- maths helpers
def band(dof, n_runs):
    """95 % band for the AVERAGE of n_runs NEES values, each chi2(dof).

    n_runs * eps_bar ~ chi2(n_runs * dof), so divide the chi2 points by n_runs.
    Example: dof 3, 4 runs -> chi2(12) points 4.40 / 23.34 -> band [1.10, 5.83].
    """
    lo, hi = CHI2_95[dof * n_runs]
    return lo / n_runs, hi / n_runs


def pose_cov(msg):
    """3x3 pose covariance over (x, y, theta) from one nav_msgs/Odometry.

    msg.pose.covariance is a flat list of 36 numbers: the 6x6 matrix over (x, y, z, roll, pitch, yaw),
    row by row, so entry (row r, col c) is index 6*r + c. We need rows/cols x = 0, y = 1, yaw = 5:
        (0,0)=0   (0,1)=1   (0,5)=5
        (1,0)=6   (1,1)=7   (1,5)=11
        (5,0)=30  (5,1)=31  (5,5)=35
    These are exactly the indices ekf_node.cpp publish() fills.
    """
    c = msg.pose.covariance
    return np.array([[c[0], c[1], c[5]],
                     [c[6], c[7], c[11]],
                     [c[30], c[31], c[35]]])


def est_arrays(msgs):
    """Estimator messages -> dict of arrays: t, x, y, yaw (unwrapped), v, w, and P with shape (n, 3, 3).

    msgs is a list of (stamp_seconds, Odometry) PAIRS (that is what read_bag returns), so unpack both.
    """
    d = odom_arrays(msgs)
    d['P'] = np.array([pose_cov(m) for _, m in msgs])
    return d


def drive_window(wheels):
    """(t_start, t_end) of the drive, from the wheel odometry.

    t_start = stamp of the first sample with |v| > V_MOVE
    t_end   = stamp of the last sample with |v| > V_MOVE, plus T_AFTER
    Returns (None, None) if the wheels never move.
    """
    moving = np.flatnonzero(np.abs(wheels['v']) > V_MOVE)   # indices where the robot is moving
    if len(moving) == 0:
        return None, None
    t_start = float(wheels['t'][moving[0]])
    t_end = float(wheels['t'][moving[-1]]) + T_AFTER
    return t_start, t_end


def interp_P(t_grid, t, P):
    """Interpolate each of the 9 entries of P (n, 3, 3) from stamps t onto t_grid -> (m, 3, 3).

    Entry-by-entry linear interpolation between two valid covariances is still a valid covariance
    (a weighted average of two positive-definite matrices is positive definite).
    """
    out = np.empty((len(t_grid), 3, 3))
    for r in range(3):
        for c in range(3):
            out[:, r, c] = np.interp(t_grid, t, P[:, r, c])
    return out


def nees_with(P, e):
    """eps_k = e_k^T P_k^-1 e_k for every row k.

    solve(P, e) gives s = P^-1 e without forming the inverse (more accurate when P is tiny or skewed);
    then e . s is the quadratic form. Works for any block size (3x3 full pose, 2x2 position).
    """
    s = np.linalg.solve(P, e[..., None])[..., 0]
    return np.sum(e * s, axis=1)


def nees_one_bag(est, truth, t_grid):
    """NEES of one bag on the ABSOLUTE times t_grid.

    Returns a dict of arrays (one value per grid time):
        eps  full 3-dof pose NEES (the graded number)
        pos  2-dof position part, using the 2x2 x-y block (with its cross term)
        hdg  1-dof heading part, e_theta^2 / P_theta_theta
    pos + hdg is not equal to eps in general. Why? Put the answer in your results write-up.
    """
    # 1) estimate and truth at the same instants. Both yaws are unwrapped, so interpolation is safe.
    ex = np.interp(t_grid, est['t'], est['x'])
    ey = np.interp(t_grid, est['t'], est['y'])
    eyaw = np.interp(t_grid, est['t'], est['yaw'])
    tx = np.interp(t_grid, truth['t'], truth['x'])
    ty = np.interp(t_grid, truth['t'], truth['y'])
    tyaw = np.interp(t_grid, truth['t'], truth['yaw'])

    # 2) error vector, estimate minus truth. Heading wrapped to (-pi, pi] and in RADIANS, like P (Q1b).
    #    wrap() works on whole arrays, no loop needed.
    e = np.column_stack([ex - tx, ey - ty, wrap(eyaw - tyaw)])

    # 3) the filter's own covariance at the same instants.
    P = interp_P(t_grid, est['t'], est['P'])

    # 4) the three NEES numbers.
    eps = nees_with(P, e)
    pos = nees_with(P[:, :2, :2], e[:, :2])
    hdg = e[:, 2] ** 2 / P[:, 2, 2]
    return {'eps': eps, 'pos': pos, 'hdg': hdg}


# ----------------------------------------------------------------- bag loading
def load(prefix, n, est_label):
    """Read one replay bag -> (estimate arrays, truth arrays, wheel arrays)."""
    path = os.path.expanduser(f'~/trex_bags/{prefix}_{n}_{est_label}')
    if not os.path.isdir(path):
        sys.exit(f'no bag folder {path} (run: EST={est_label} PREFIX={prefix} ./replay_bag.sh {n})')
    data = read_bag(path)
    topic = f'/trex_est/odom_{est_label}'
    if topic not in data:
        sys.exit(f'{path}: no {topic}; topics are {sorted(data)}')
    return (est_arrays(data[topic]),
            odom_arrays(data['/ground_truth/odom']),
            odom_arrays(data['/trex_cont/odom']))


# ----------------------------------------------------------------- the check
def check(runs):
    """All bags -> dict r with the grid, every NEES series, the N-bag averages and the verdict."""
    N = len(runs)
    # One common grid on "time since drive start" (tau), cut to the shortest window, so sample k
    # means the same moment of the drive in every bag (idle lengths differ between bags).
    dur = min(t1 - t0 for _, _, _, t0, t1 in runs)
    tau = np.arange(0.0, dur, 1.0 / RATE)
    lo1, hi1 = band(3, 1)          # one bag on its own
    lo, hi = band(3, N)            # the N-bag average (graded)

    per_bag = []
    for n, est, truth, t0, t1 in runs:
        b = nees_one_bag(est, truth, t0 + tau)     # tau -> this bag's absolute stamps
        b['name'] = n
        b['in1'] = np.mean((b['eps'] >= lo1) & (b['eps'] <= hi1)) * 100
        # Timing check only: the lag that best aligns est yaw with truth yaw. NEVER applied (rule:
        # stamps as recorded). Tens of ms would add a lot to eps (Q5b: 20 ms at 0.4 m/s = 8 mm).
        b['lag_ms'] = best_lag(truth['t'], truth['yaw'], est['t'], est['yaw'])[0] * 1000
        per_bag.append(b)

    # average over bags at each grid time: arrays of shape (N, K) -> (K,)
    eps_bar = np.mean([b['eps'] for b in per_bag], axis=0)
    pos_bar = np.mean([b['pos'] for b in per_bag], axis=0)
    hdg_bar = np.mean([b['hdg'] for b in per_bag], axis=0)

    mean_bar = float(eps_bar.mean())                                 # rule (a)
    frac_in = float(np.mean((eps_bar >= lo) & (eps_bar <= hi)))      # rule (b)
    r = dict(N=N, dur=dur, tau=tau, per_bag=per_bag, band1=(lo1, hi1), band=(lo, hi),
             band_pos=band(2, N), band_hdg=band(1, N),
             eps_bar=eps_bar, pos_bar=pos_bar, hdg_bar=hdg_bar,
             mean_bar=mean_bar, frac_in=frac_in,
             ok_a=lo <= mean_bar <= hi, ok_b=frac_in >= MIN_INSIDE,
             # which side the outside samples are on: above = overconfident, below = pessimistic
             above=float(np.mean(eps_bar > hi)) * 100, below=float(np.mean(eps_bar < lo)) * 100)
    r['pass'] = r['ok_a'] and r['ok_b']
    return r


# ----------------------------------------------------------------- plot
def plot(r, prefix, est_label):
    """top: full NEES per bag (faint) + N-bag mean + band; bottom: position and heading parts.
    Both log scale, because NEES spans decades."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tau, N = r['tau'], r['N']
    lo, hi = r['band']
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for b in r['per_bag']:
        ax[0].plot(tau, b['eps'], alpha=0.3, lw=1.0, label=f'bag {b["name"]}')
    ax[0].axhspan(lo, hi, color='green', alpha=0.12, label=f'{N}-bag 95% band [{lo:.2f}, {hi:.2f}]')
    ax[0].axhline(3.0, color='k', ls='--', lw=1.0, label='expected (3)')
    ax[0].plot(tau, r['eps_bar'], color='C0', lw=2.2, label=f'{N}-bag mean')
    ax[0].set_ylabel('NEES (3 dof)')
    ax[0].set_title(f'NEES {prefix} est={est_label}, N={N}: mean {r["mean_bar"]:.2f}, '
                    f'{r["frac_in"] * 100:.0f} % in band -> {"PASS" if r["pass"] else "FAIL"}')

    (plo, phi), (hlo, hhi) = r['band_pos'], r['band_hdg']
    ax[1].axhspan(plo, phi, color='C1', alpha=0.12, label=f'pos band [{plo:.2f}, {phi:.2f}]')
    ax[1].axhspan(hlo, hhi, color='C2', alpha=0.12, label=f'hdg band [{hlo:.2f}, {hhi:.2f}]')
    ax[1].plot(tau, r['pos_bar'], color='C1', lw=1.8, label='position part (2 dof)')
    ax[1].plot(tau, r['hdg_bar'], color='C2', lw=1.8, label='heading part (1 dof)')
    ax[1].set_ylabel('NEES parts')
    ax[1].set_xlabel('time since drive start (s)')
    for a in ax:
        a.set_yscale('log')
        a.grid(True, which='both', ls=':', alpha=0.4)
        a.legend(loc='upper right', fontsize=8, ncol=2)
    fig.tight_layout()
    out = os.path.expanduser(f'~/trex_bags/nees_{prefix}_{est_label}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='*', default=['1', '2', '3', '4'])
    ap.add_argument('--prefix', default='testA')
    ap.add_argument('--est', required=True, help='label used by replay_bag.sh (EST=...)')
    a = ap.parse_args()

    runs = []
    for n in a.bags:
        est, truth, wheels = load(a.prefix, n, a.est)
        t0, t1 = drive_window(wheels)
        if t0 is None:
            sys.exit(f'bag {n}: the wheels never move (|v| > {V_MOVE} m/s); wrong bag?')
        runs.append((n, est, truth, t0, t1))
    r = check(runs)
    N, (lo1, hi1), (lo, hi) = r['N'], r['band1'], r['band']

    print(f'\n=== NEES  3-dof pose ({a.prefix}, est {a.est}, window {r["dur"]:.1f} s from drive start) ===')
    print(f'{"bag":>4s} {"mean eps":>9s} {"max eps":>8s} {f"% in [{lo1:.3f}, {hi1:.2f}]":>18s} '
          f'{"mean pos":>9s} {"mean hdg":>9s} {"lag ms":>7s}')
    for b in r['per_bag']:
        print(f'{b["name"]:>4s} {b["eps"].mean():9.2f} {b["eps"].max():8.1f} {b["in1"]:17.0f}% '
              f'{b["pos"].mean():9.2f} {b["hdg"].mean():9.2f} {b["lag_ms"]:7.1f}')
    print(f'\n{N}-bag mean eps : {r["mean_bar"]:.3f}   band [{lo:.2f}, {hi:.2f}]'
          f'   -> (a) {"ok" if r["ok_a"] else "FAIL"}')
    print(f'inside band    : {r["frac_in"] * 100:.1f} %   need >= {MIN_INSIDE * 100:.0f} %'
          f'   -> (b) {"ok" if r["ok_b"] else "FAIL"}')
    print(f'rule: time mean of the {N}-bag NEES inside the band AND >= {MIN_INSIDE * 100:.0f} % of samples inside it')

    print('\n--- reported, not judged ---')
    print(f'outside band   : above {r["above"]:.1f} % (overconfident), below {r["below"]:.1f} % (pessimistic)')
    k = int(np.argmax(r['eps_bar']))
    print(f'max {N}-bag eps : {r["eps_bar"][k]:.2f} at {r["tau"][k]:.1f} s')
    (plo, phi), (hlo, hhi) = r['band_pos'], r['band_hdg']
    print(f'position part  : mean {r["pos_bar"].mean():.3f}   2-dof band [{plo:.2f}, {phi:.2f}]')
    print(f'heading part   : mean {r["hdg_bar"].mean():.3f}   1-dof band [{hlo:.3f}, {hhi:.2f}]')
    try:
        print(f'plot: {plot(r, a.prefix, a.est)}')
    except Exception as ex:   # a plot problem must not hide the numbers
        print(f'plot failed ({ex})')

    print(f'\nNEES overall ({N} bags): {"PASS" if r["pass"] else "FAIL"}'
          + ('' if N == 4 and a.prefix == 'testA' else '   (the graded test is testA 1 2 3 4)'))


if __name__ == '__main__':
    main()
