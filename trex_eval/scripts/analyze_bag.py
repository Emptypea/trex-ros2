#!/usr/bin/env python3
"""analyze_bag.py: where does the gyro-on EKF error come from? (Project 2, step 6a)

Reads ONE replay bag that contains:
    /ground_truth/odom        Gazebo truth (nav_msgs/Odometry)
    /trex_cont/odom           wheel odometry (trex_diff_drive)
    /imu                      gyro (sensor_msgs/Imu)
    /trex_est/odom_<name>     any number of EKF outputs (gyro, nogyro, zupt, ...);
                              each is analysed as 'ekf_<name>'
and answers four questions, each in a printed block + a plot:

  Q1  How far off is each estimate (heading, position), and WHEN does it go off?
  Q2  Is the gyro data itself good?  -> integrate the gyro ALONE and compare with truth.
      If gyro-alone heading drifts as much as the EKF, the data is the problem (tune R).
      If gyro-alone is good but the EKF is bad, the filter is the problem (code bug).
  Q3  Is the gyro noisier while driving than at rest (we measured sigma 0.002 at rest)?
  Q4  Is there a time offset between gyro and wheel stamps? (best-fit lag, in ms)

Usage (ROS sourced, so rosbag2_py is importable):
    python3 analyze_bag.py ~/trex_bags/testA_1_replay [--show]
Writes <bag>/analysis.png next to the bag.
"""
import os
import sys

import numpy as np
import yaml


# ----------------------------------------------------------------- bag reading
def read_bag(path):
    """Return {topic: list of (stamp_seconds, msg)}. Stamp = message header stamp."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    with open(os.path.join(path, 'metadata.yaml')) as f:
        storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    out = {name: [] for name in types}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        msg = deserialize_message(data, types[topic])
        st = msg.header.stamp
        out[topic].append((st.sec + st.nanosec * 1e-9, msg))
    for topic in out:
        out[topic].sort(key=lambda p: p[0])     # stamp order (bag order is arrival order)
    return out


def yaw_of(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_arrays(msgs):
    """list of (t, Odometry) -> dict of numpy arrays t, x, y, yaw (unwrapped), v, w."""
    t = np.array([s for s, _ in msgs])
    x = np.array([m.pose.pose.position.x for _, m in msgs])
    y = np.array([m.pose.pose.position.y for _, m in msgs])
    yaw = np.unwrap(np.array([yaw_of(m.pose.pose.orientation) for _, m in msgs]))
    v = np.array([m.twist.twist.linear.x for _, m in msgs])
    w = np.array([m.twist.twist.angular.z for _, m in msgs])
    return dict(t=t, x=x, y=y, yaw=yaw, v=v, w=w)


def imu_arrays(msgs):
    return dict(t=np.array([s for s, _ in msgs]),
                w=np.array([m.angular_velocity.z for _, m in msgs]))


# ----------------------------------------------------------------- maths helpers
def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def errors_vs_truth(est, truth):
    """Heading error (rad) and position error (m) of est at est's stamps (truth interpolated)."""
    keep = (est['t'] >= truth['t'][0]) & (est['t'] <= truth['t'][-1])
    t = est['t'][keep]
    tx = np.interp(t, truth['t'], truth['x'])
    ty = np.interp(t, truth['t'], truth['y'])
    tyaw = np.interp(t, truth['t'], truth['yaw'])
    dth = wrap(est['yaw'][keep] - tyaw)
    dpos = np.hypot(est['x'][keep] - tx, est['y'][keep] - ty)
    return t, dth, dpos


def integrate_rate(t, w, yaw0):
    """Heading from a rate signal alone, trapezoid over the REAL stamps (handles dropped msgs)."""
    dt = np.diff(t)
    return yaw0 + np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dt)])


def best_lag(t_a, a, t_b, b, max_lag=0.10, step=0.001):
    """Lag L (s) that best aligns a(t) with b(t + L). L > 0 means b's stamps are LATE vs a."""
    t0 = max(t_a[0], t_b[0]) + max_lag
    t1 = min(t_a[-1], t_b[-1]) - max_lag
    grid = np.arange(t0, t1, 0.005)
    a_g = np.interp(grid, t_a, a)
    lags = np.arange(-max_lag, max_lag + step / 2, step)
    rms = [np.sqrt(np.mean((a_g - np.interp(grid + L, t_b, b)) ** 2)) for L in lags]
    i = int(np.argmin(rms))
    return lags[i], rms[i], rms[len(lags) // 2]   # best lag, rms at best lag, rms at zero lag


# ----------------------------------------------------------------- main analysis
def analyze(data, out_png=None, show=False):
    need = ['/ground_truth/odom', '/trex_cont/odom', '/imu']
    for n in need:
        if n not in data or not data[n]:
            sys.exit(f'bag has no messages on {n}')
    truth = odom_arrays(data['/ground_truth/odom'])
    wheels = odom_arrays(data['/trex_cont/odom'])
    imu = imu_arrays(data['/imu'])
    ests = {'wheels': wheels}
    # every EKF output in the bag: /trex_est/odom_gyro -> 'ekf_gyro', /trex_est/odom_zupt -> 'ekf_zupt', ...
    for topic in sorted(data):
        if topic.startswith('/trex_est/odom_') and data[topic]:
            ests['ekf_' + topic[len('/trex_est/odom_'):]] = odom_arrays(data[topic])

    # gyro-only heading, started from truth at the first gyro stamp
    imu_in = (imu['t'] >= truth['t'][0]) & (imu['t'] <= truth['t'][-1])
    gt, gw = imu['t'][imu_in], imu['w'][imu_in]
    gyro_only = dict(t=gt, yaw=integrate_rate(gt, gw, np.interp(gt[0], truth['t'], truth['yaw'])))
    gyro_only['x'] = np.interp(gt, truth['t'], truth['x'])    # position not estimated: copy truth
    gyro_only['y'] = np.interp(gt, truth['t'], truth['y'])
    ests['gyro_only'] = gyro_only

    moving = np.interp(truth['t'], truth['t'], np.abs(truth['v'])) > 0.05
    t_move0 = truth['t'][moving][0] if moving.any() else truth['t'][0]
    t_move1 = truth['t'][moving][-1] if moving.any() else truth['t'][-1]

    print('\n=== Q1  error vs truth (heading in deg, position in cm) ===')
    print(f'{"source":12s} {"end hdg":>8s} {"RMS hdg":>8s} {"max|hdg|":>8s} {"end pos":>8s} {"max pos":>8s}')
    res = {}
    for name, e in ests.items():
        t, dth, dpos = errors_vs_truth(e, truth)
        res[name] = (t, dth, dpos)
        d = np.degrees(dth)
        print(f'{name:12s} {d[-1]:8.3f} {np.sqrt(np.mean(d**2)):8.3f} {np.max(np.abs(d)):8.3f} '
              f'{100*dpos[-1]:8.2f} {100*np.max(dpos):8.2f}')
    print('(gyro_only has no position of its own, so its pos columns are 0 by construction)')

    print('\n=== Q1b position error split: along the path vs sideways (cm), and message counts ===')
    print(f'{"source":12s} {"msgs":>6s} {"along@stop":>10s} {"side@stop":>10s} {"along end":>10s} {"side end":>10s}')
    t_stop = t_move1 - 0.5          # just before the brake, still moving
    for name, e in ests.items():
        if name == 'gyro_only':
            continue
        t = e['t']
        keep = (t >= truth['t'][0]) & (t <= truth['t'][-1])
        t = t[keep]
        th = np.interp(t, truth['t'], truth['yaw'])
        ex = e['x'][keep] - np.interp(t, truth['t'], truth['x'])
        ey = e['y'][keep] - np.interp(t, truth['t'], truth['y'])
        along = ex * np.cos(th) + ey * np.sin(th)       # + = ahead of truth
        side = -ex * np.sin(th) + ey * np.cos(th)       # + = left of truth
        i = int(np.argmin(np.abs(t - t_stop)))
        print(f'{name:12s} {len(e["t"]):6d} {100*along[i]:10.2f} {100*side[i]:10.2f} '
              f'{100*along[-1]:10.2f} {100*side[-1]:10.2f}')
    print('(while moving, ~1.2 cm "along" is the wheel-stamp offset from Q4, not real error)')

    print('\n=== Q2  gyro data quality (integrated gyro alone vs truth) ===')
    print(f'gyro-only end heading error: {np.degrees(res["gyro_only"][1][-1]):+.3f} deg')
    print('  -> compare with ekf_gyro above. Same size => the DATA drifts. Much smaller => FILTER problem.')

    print('\n=== Q3  gyro noise: at rest vs moving (gyro minus truth angular.z) ===')
    tw = np.interp(gt, truth['t'], truth['w'])
    resid = gw - tw
    tv = np.abs(np.interp(gt, truth['t'], truth['v']))
    mv = tv > 0.05                                   # driving
    rest = (tv < 0.005) & (np.abs(tw) < 0.005)       # truly still
    if rest.any():
        print(f'at rest : mean {resid[rest].mean():+.5f}  std {resid[rest].std():.5f} rad/s  (n={rest.sum()})')
    if mv.any():
        print(f'moving  : mean {resid[mv].mean():+.5f}  std {resid[mv].std():.5f} rad/s  (n={mv.sum()})')
        print(f'  a mean of m rad/s over {t_move1 - t_move0:.1f} s moving = {np.degrees(resid[mv].mean()*(t_move1-t_move0)):+.3f} deg heading')
    # truth's own twist may be noisy; also compare against truth yaw differentiated
    tyaw_dot = np.gradient(truth['yaw'], truth['t'])
    resid2 = gw - np.interp(gt, truth['t'], tyaw_dot)
    if mv.any():
        print(f'moving vs d(truth yaw)/dt : mean {resid2[mv].mean():+.5f}  std {resid2[mv].std():.5f}')

    print('\n=== Q4  stamp offsets (positive lag = second signal is stamped LATE) ===')
    for label, (ta, a, tb, b) in {
        'truth  -> gyro  ': (truth['t'], truth['w'], gt, gw),
        'truth  -> wheels': (truth['t'], truth['w'], wheels['t'], wheels['w']),
        'gyro   -> wheels': (gt, gw, wheels['t'], wheels['w']),
    }.items():
        L, r_best, r0 = best_lag(ta, a, tb, b)
        print(f'{label}: best lag {1000*L:+6.1f} ms   (rms {r_best:.4f} at best, {r0:.4f} at 0)')

    still = (np.abs(np.interp(wheels['t'], truth['t'], truth['v'])) < 0.005) & \
            (np.abs(np.interp(wheels['t'], truth['t'], truth['w'])) < 0.005)
    if still.any():
        print(f'\nwheel odom while truly still: max |v| {np.abs(wheels["v"][still]).max():.2e} m/s, '
              f'max |w| {np.abs(wheels["w"][still]).max():.2e} rad/s  (ZUPT thresholds must be above these)')

    gaps = np.diff(imu['t'])
    print(f'\nIMU: {len(imu["t"])} msgs, median dt {1000*np.median(gaps):.2f} ms, '
          f'{np.sum(gaps > 0.015)} gaps > 15 ms, biggest gap {1000*gaps.max():.1f} ms')
    gaps_o = np.diff(wheels['t'])
    print(f'wheel odom: {len(wheels["t"])} msgs, median dt {1000*np.median(gaps_o):.2f} ms, '
          f'{np.sum(gaps_o > 0.015)} gaps > 15 ms')

    # ----------------------------------------------------------- plots
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t0 = truth['t'][0]
    fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    for name, (t, dth, dpos) in res.items():
        ax[0].plot(t - t0, np.degrees(dth), label=name)
        if name != 'gyro_only':
            ax[1].plot(t - t0, 100 * dpos, label=name)
    ax[0].set_ylabel('heading error [deg]'); ax[0].legend(); ax[0].grid(True)
    ax[1].set_ylabel('position error [cm]'); ax[1].legend(); ax[1].grid(True)
    ax[2].plot(truth['t'] - t0, truth['w'], 'k', lw=2, label='truth')
    ax[2].plot(gt - t0, gw, lw=0.6, label='gyro')
    ax[2].plot(wheels['t'] - t0, wheels['w'], lw=0.6, label='wheels')
    ax[2].set_ylabel('omega [rad/s]'); ax[2].legend(); ax[2].grid(True)
    ax[3].plot(gt - t0, resid, lw=0.5)
    ax[3].set_ylabel('gyro - truth [rad/s]'); ax[3].set_xlabel('time [s]'); ax[3].grid(True)
    for a in ax:
        a.axvspan(t_move0 - t0, t_move1 - t0, color='0.92', zorder=0)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=110)
        print(f'\nplot saved: {out_png}')
    if show:
        plt.show()
    return res


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = os.path.expanduser(sys.argv[1].rstrip('/'))
    analyze(read_bag(bag), os.path.join(bag, 'analysis.png'), show='--show' in sys.argv)
