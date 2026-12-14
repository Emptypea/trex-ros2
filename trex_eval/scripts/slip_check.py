#!/usr/bin/env python3
"""slip_check.py: what did the accelerometer see during the split-ice slide? (Project 2, step 10a, S2b)

Tooling, given complete (like analyze_bag.py). It reads ONE raw recorded bag with
    /ground_truth/odom   Gazebo truth
    /trex_cont/odom      wheel odometry
    /imu                 gyro + accelerometer
and answers, BEFORE we design any filter change:

  A  How noisy / biased is the accel at rest?
  B  Around the stop: what do wheels, gyro, truth and accel each say? (table every 50 ms)
  C  Where did the slide go: forward or sideways (in the body frame at the stop)?
  D  Can the accel see the brake? (integral of a_x across the stop vs truth's change in speed)
  E  Dead reckoning through the slide with 5 candidate velocity sources. Which one ends near truth?
  F  Slip detector: how far apart are gyro and wheel omega in normal driving, and during the slide?

Kinematics used (body frame, flat ground, IMU at the axle midpoint, x=0 y=0 of base_link):
    accel reads  a_x = dvx/dt - w*vy      a_y = dvy/dt + w*vx      (+ gravity only on z)
    a wheel at lateral offset y moves at  v - w*y  ->  right wheel (y=-W/2): v_r = v + w*W/2
                                                       left wheel  (y=+W/2): v_l = v - w*W/2

Usage (ROS sourced):
    python3 slip_check.py ~/trex_bags/split_1
    python3 slip_check.py ~/trex_bags/testA_1      # the nominal bag, for comparison
Writes <bag>/slip_check.png.
"""
import os
import sys

import numpy as np
import yaml

W = 0.30          # wheel separation (m), from the URDF / controllers.yaml


# ----------------------------------------------------------------- bag reading (same as analyze_bag.py)
def read_bag(path):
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
        out[topic].sort(key=lambda p: p[0])
    return out


def yaw_of(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_arrays(msgs):
    t = np.array([s for s, _ in msgs])
    return dict(t=t,
                x=np.array([m.pose.pose.position.x for _, m in msgs]),
                y=np.array([m.pose.pose.position.y for _, m in msgs]),
                yaw=np.unwrap(np.array([yaw_of(m.pose.pose.orientation) for _, m in msgs])),
                v=np.array([m.twist.twist.linear.x for _, m in msgs]),
                w=np.array([m.twist.twist.angular.z for _, m in msgs]))


def imu_arrays(msgs):
    return dict(t=np.array([s for s, _ in msgs]),
                w=np.array([m.angular_velocity.z for _, m in msgs]),
                ax=np.array([m.linear_acceleration.x for _, m in msgs]),
                ay=np.array([m.linear_acceleration.y for _, m in msgs]))


# ----------------------------------------------------------------- helpers
def body_velocity(tr):
    """Truth velocity in the BODY frame from pose differences (does not trust the twist's frame)."""
    t = tr['t']
    vx_w = np.gradient(tr['x'], t)
    vy_w = np.gradient(tr['y'], t)
    c, s = np.cos(tr['yaw']), np.sin(tr['yaw'])
    vx = c * vx_w + s * vy_w
    vy = -s * vx_w + c * vy_w
    w = np.gradient(tr['yaw'], t)
    return vx, vy, w


def interp(t, tt, yy):
    return np.interp(t, tt, yy)


def best_lag(t_a, a, t_b, b, max_lag=0.06, step=0.001):
    """Lag L (s) that best aligns a(t) with b(t + L)."""
    t0, t1 = max(t_a[0], t_b[0]) + max_lag, min(t_a[-1], t_b[-1]) - max_lag
    grid = np.arange(t0, t1, 0.005)
    a_g = np.interp(grid, t_a, a)
    lags = np.arange(-max_lag, max_lag + step / 2, step)
    rms = [np.sqrt(np.mean((a_g - np.interp(grid + L, t_b, b)) ** 2)) for L in lags]
    return lags[int(np.argmin(rms))]


def dead_reckon(t, th0, x0, y0, w, vfun):
    """Integrate position over grid t. vfun(i, dt) returns (vx, vy) in the body frame for step i."""
    x, y, th = x0, y0, th0
    xs, ys = [x], [y]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        vx, vy = vfun(i, dt)
        thm = th + 0.5 * w[i - 1] * dt                       # midpoint heading
        x += (vx * np.cos(thm) - vy * np.sin(thm)) * dt
        y += (vx * np.sin(thm) + vy * np.cos(thm)) * dt
        th += w[i - 1] * dt
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


# ----------------------------------------------------------------- the analysis
def analyze(truth, wheels, imu, png=None):
    vx_t, vy_t, w_t = body_velocity(truth)
    speed_t = np.hypot(vx_t, vy_t)

    # --- events: first motion, wheel stop, truth at rest
    mv = np.abs(wheels['v']) > 0.05
    if not mv.any():
        sys.exit('the wheels never move in this bag')
    t_move0 = wheels['t'][mv][0]
    i_last = np.nonzero(mv)[0][-1]
    t_stop = wheels['t'][min(i_last + 1, len(wheels['t']) - 1)]     # first wheel stamp after the last moving one
    rest = (speed_t < 0.003) & (np.abs(w_t) < 0.01) & (truth['t'] > t_stop)
    t_rest = t_stop + 3.0
    for i in np.nonzero(rest)[0]:                                    # first moment it stays still for 0.3 s
        seg = (truth['t'] >= truth['t'][i]) & (truth['t'] <= truth['t'][i] + 0.3)
        if rest[seg].all():
            t_rest = truth['t'][i]
            break
    t_rest = min(t_rest, truth['t'][-1], imu['t'][-1])
    print(f'first wheel motion {t_move0 - truth["t"][0]:.2f} s, wheels stop at {t_stop - truth["t"][0]:.2f} s, '
          f'truth at rest {t_rest - t_stop:+.2f} s after the wheel stop')

    # --- A: accel/gyro at rest (before the drive)
    still = imu['t'] < t_move0 - 0.5
    print('\n=== A  IMU at rest, before the drive ===')
    if still.sum() > 50:
        bg, bax, bay = imu['w'][still].mean(), imu['ax'][still].mean(), imu['ay'][still].mean()
        print(f'gyro z  mean {bg:+.5f}  std {imu["w"][still].std():.5f} rad/s')
        print(f'accel x mean {bax:+.4f}  std {imu["ax"][still].std():.4f} m/s^2')
        print(f'accel y mean {bay:+.4f}  std {imu["ay"][still].std():.4f} m/s^2   (n={still.sum()})')
    else:
        bg = bax = bay = 0.0
        print('not enough idle data, using zero offsets')
    g_w = imu['w'] - bg            # all later use is offset-corrected, as a filter that learned it at rest would
    g_ax = imu['ax'] - bax
    g_ay = imu['ay'] - bay

    # accel predicted from truth (what an ideal accel at the axle midpoint would read)
    ax_pred = np.gradient(vx_t, truth['t']) - w_t * vy_t
    ay_pred = np.gradient(vy_t, truth['t']) + w_t * vx_t

    # --- B: table around the stop
    print('\n=== B  around the stop (t = 0 at the wheel stop; 50 ms averages; v in m/s, w in rad/s, a in m/s^2) ===')
    print(f'{"t":>6s} | {"whl v":>6s} {"whl w":>6s} | {"gyro w":>6s} {"true w":>6s} | {"true vx":>7s} {"true vy":>7s} '
          f'| {"acc ax":>6s} {"pred ax":>7s} {"acc ay":>6s} {"pred ay":>7s}')

    def avg(tt, yy, a, b):
        m = (tt >= a) & (tt < b)
        return yy[m].mean() if m.any() else np.nan

    for k in np.arange(-0.2, min(1.5, t_rest - t_stop + 0.3), 0.05):
        a, b = t_stop + k, t_stop + k + 0.05
        print(f'{k:+6.2f} | {avg(wheels["t"], wheels["v"], a, b):6.3f} {avg(wheels["t"], wheels["w"], a, b):+6.2f} | '
              f'{avg(imu["t"], g_w, a, b):+6.2f} {avg(truth["t"], w_t, a, b):+6.2f} | '
              f'{avg(truth["t"], vx_t, a, b):7.3f} {avg(truth["t"], vy_t, a, b):+7.3f} | '
              f'{avg(imu["t"], g_ax, a, b):+6.2f} {avg(truth["t"], ax_pred, a, b):+7.2f} '
              f'{avg(imu["t"], g_ay, a, b):+6.2f} {avg(truth["t"], ay_pred, a, b):+7.2f}')

    # --- C: where did the body go between the wheel stop and rest?
    print('\n=== C  the slide: truth motion from the wheel stop to rest ===')
    i0 = int(np.argmin(np.abs(truth['t'] - t_stop)))
    i1 = int(np.argmin(np.abs(truth['t'] - t_rest)))
    dx, dy = truth['x'][i1] - truth['x'][i0], truth['y'][i1] - truth['y'][i0]
    th0 = truth['yaw'][i0]
    along = dx * np.cos(th0) + dy * np.sin(th0)
    side = -dx * np.sin(th0) + dy * np.cos(th0)
    dth = np.degrees(truth['yaw'][i1] - th0)
    wi0 = int(np.argmin(np.abs(wheels['t'] - t_stop)))
    wi1 = int(np.argmin(np.abs(wheels['t'] - t_rest)))
    wd = np.hypot(wheels['x'][wi1] - wheels['x'][wi0], wheels['y'][wi1] - wheels['y'][wi0])
    print(f'truth : {100*np.hypot(dx, dy):6.2f} cm total = {100*along:+6.2f} cm forward, {100*side:+6.2f} cm left '
          f'(body frame at the stop); heading change {dth:+6.2f} deg')
    print(f'wheels: {100*wd:6.2f} cm over the same time')
    print(f'pivot check: if the body pivoted about the RIGHT wheel, the axle midpoint would travel '
          f'{100*0.5*W*abs(np.radians(dth)):.2f} cm (arc = W/2 x |angle|)')

    # --- D: can the accel see the brake?
    print('\n=== D  the brake, seen by the accel (window -0.15 s .. +0.15 s around the wheel stop) ===')
    a, b = t_stop - 0.15, t_stop + 0.15
    m = (imu['t'] >= a) & (imu['t'] <= b)
    ti = imu['t'][m]
    int_ax = np.trapezoid(g_ax[m], ti) if hasattr(np, 'trapezoid') else np.trapz(g_ax[m], ti)
    dv_true = interp(b, truth['t'], vx_t) - interp(a, truth['t'], vx_t)
    # the part of a_x that is not dvx/dt (the -w*vy term) is small here; reported for honesty
    print(f'truth change in vx: {dv_true:+.3f} m/s;  integral of accel a_x: {int_ax:+.3f} m/s;  '
          f'largest |a_x| sample {np.abs(g_ax[m]).max():.2f} m/s^2')
    print('  (Gazebo samples the acceleration at the instant of each 10 ms reading; a short brake impulse can be'
          ' missed or over-counted.)')

    # --- E: dead reckoning through the slide, five velocity sources, same gyro heading
    print('\n=== E  dead reckoning from -0.2 s to rest, heading from the gyro, start pose from truth ===')
    t0, t1 = t_stop - 0.2, t_rest
    m = (imu['t'] >= t0) & (imu['t'] <= t1)
    tg, wg, axg, ayg = imu['t'][m], g_w[m], g_ax[m], g_ay[m]
    x0, y0 = interp(t0, truth['t'], truth['x']), interp(t0, truth['t'], truth['y'])
    yaw0 = interp(t0, truth['t'], truth['yaw'])
    xe, ye = interp(t1, truth['t'], truth['x']), interp(t1, truth['t'], truth['y'])
    whl_v = interp(tg, wheels['t'], wheels['v'])
    whl_w = interp(tg, wheels['t'], wheels['w'])
    v_r = whl_v + whl_w * W / 2          # right wheel ground speed claimed by the encoders
    v_l = whl_v - whl_w * W / 2

    st = dict(vx=interp(t0, truth['t'], vx_t), vy=interp(t0, truth['t'], vy_t))

    def accel_full(i, dt):            # 2-D velocity driven by the accel (a v_y state)
        st['vx'] += (axg[i - 1] + wg[i - 1] * st['vy']) * dt
        st['vy'] += (ayg[i - 1] - wg[i - 1] * st['vx']) * dt
        return st['vx'], st['vy']

    st2 = dict(vx=interp(t0, truth['t'], vx_t))

    def accel_fwd(i, dt):             # forward speed from a_x, sideways forced to 0 (no v_y state)
        st2['vx'] += axg[i - 1] * dt
        return st2['vx'], 0.0

    cands = {
        'wheels v (what v7.1 does)': lambda i, dt: (whl_v[i - 1], 0.0),
        'accel, vx and vy states': accel_full,
        'accel, vx only (vy = 0)': accel_fwd,
        'right wheel + gyro': lambda i, dt: (v_r[i - 1] - wg[i - 1] * W / 2, 0.0),
        'left wheel + gyro': lambda i, dt: (v_l[i - 1] + wg[i - 1] * W / 2, 0.0),
        'truth vx, vy (check)': lambda i, dt: (interp(tg[i - 1], truth['t'], vx_t), interp(tg[i - 1], truth['t'], vy_t)),
    }
    paths = {}
    print(f'{"velocity source":30s} {"end error":>10s}   (truth moved {100*np.hypot(xe - x0, ye - y0):.1f} cm in this window)')
    for name, f in cands.items():
        xs, ys = dead_reckon(tg, yaw0, x0, y0, wg, f)
        paths[name] = (xs, ys)
        print(f'{name:30s} {100*np.hypot(xs[-1] - xe, ys[-1] - ye):8.2f} cm')
    print('(starting from the truth speed is a best case: a filter only has its own estimate at -0.2 s)')

    # --- F: slip detector. gyro omega vs wheel omega
    print('\n=== F  slip detector: |gyro w - wheel w| (rad/s) ===')
    drv = (np.abs(wheels['v']) > 0.05) & (wheels['t'] < t_stop - 0.3)
    lag = 0.0
    if drv.sum() > 100 and np.ptp(wheels['w'][drv]) > 0.2:      # needs a curve to measure a lag
        seg = (wheels['t'] >= wheels['t'][drv][0]) & (wheels['t'] <= wheels['t'][drv][-1])
        lag = best_lag(wheels['t'][seg], wheels['w'][seg], imu['t'], g_w)
    gw_at = interp(wheels['t'] + lag, imu['t'], g_w)
    d = np.abs(gw_at - wheels['w'])
    print(f'best stamp lag gyro vs wheels: {1000*lag:+.1f} ms (used below)')
    drive = (np.abs(wheels['v']) > 0.05) & (wheels['t'] < t_stop - 0.3)
    if drive.any():
        print(f'normal driving : median {np.median(d[drive]):.3f}, 99.9 pct {np.percentile(d[drive], 99.9):.3f}, '
              f'max {d[drive].max():.3f}  (n={drive.sum()})')
    late = (wheels['t'] >= t_stop - 0.3) & (wheels['t'] <= t_rest)
    if late.any():
        print(f'stop and slide : max {d[late].max():.3f}')
        for thr in (0.05, 0.1, 0.2, 0.5):
            hit = late & (d > thr)
            if hit.any():
                th_ = wheels['t'][hit]
                print(f'  |diff| > {thr:4.2f}: first at {th_[0] - t_stop:+.3f} s, last at {th_[-1] - t_stop:+.3f} s')
            else:
                print(f'  |diff| > {thr:4.2f}: never')

    # --- plot
    if png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        lo, hi = t_stop - 0.5, t_rest + 0.5
        fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
        tr = (truth['t'] >= lo) & (truth['t'] <= hi)
        wh = (wheels['t'] >= lo) & (wheels['t'] <= hi)
        im = (imu['t'] >= lo) & (imu['t'] <= hi)
        ax[0].plot(truth['t'][tr] - t_stop, w_t[tr], 'k', lw=2, label='truth')
        ax[0].plot(imu['t'][im] - t_stop, g_w[im], lw=0.8, label='gyro')
        ax[0].plot(wheels['t'][wh] - t_stop, wheels['w'][wh], lw=0.8, label='wheels')
        ax[0].set_ylabel('omega [rad/s]')
        ax[1].plot(truth['t'][tr] - t_stop, vx_t[tr], 'k', lw=2, label='truth vx')
        ax[1].plot(truth['t'][tr] - t_stop, vy_t[tr], 'k--', lw=1.5, label='truth vy')
        ax[1].plot(wheels['t'][wh] - t_stop, wheels['v'][wh], lw=0.8, label='wheels v')
        ax[1].plot(tg - t_stop, v_r - wg * W / 2, lw=0.8, label='right wheel + gyro')
        ax[1].set_ylabel('body velocity [m/s]')
        ax[2].plot(imu['t'][im] - t_stop, g_ax[im], lw=0.6, label='accel a_x')
        ax[2].plot(truth['t'][tr] - t_stop, ax_pred[tr], 'k', lw=1.2, label='from truth')
        ax[2].set_ylabel('a_x [m/s^2]')
        ax[3].plot(imu['t'][im] - t_stop, g_ay[im], lw=0.6, label='accel a_y')
        ax[3].plot(truth['t'][tr] - t_stop, ay_pred[tr], 'k', lw=1.2, label='from truth')
        ax[3].set_ylabel('a_y [m/s^2]')
        ax[3].set_xlabel('time since the wheel stop [s]')
        for a_ in ax:
            a_.grid(True)
            a_.legend(loc='upper right')
            a_.axvspan(0, t_rest - t_stop, color='0.93', zorder=0)
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        print(f'\nplot saved: {png}')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = os.path.expanduser(sys.argv[1].rstrip('/'))
    data = read_bag(bag)
    for n in ('/ground_truth/odom', '/trex_cont/odom', '/imu'):
        if not data.get(n):
            sys.exit(f'bag has no messages on {n}')
    analyze(odom_arrays(data['/ground_truth/odom']), odom_arrays(data['/trex_cont/odom']),
            imu_arrays(data['/imu']), os.path.join(bag, 'slip_check.png'))


if __name__ == '__main__':
    main()
