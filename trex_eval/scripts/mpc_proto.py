#!/usr/bin/env python3
"""mpc_proto.py: does a linear time-varying MPC track the Project 1 test path on a simulated unicycle?

Project 3, step 3.2. Plain Python (numpy + OSQP), no ROS. The same maths becomes the C++ core in step 3.3
and the Nav2 controller plugin in step 3.4.

===================================================================================================
READ THIS FIRST (a reminder for future me)
===================================================================================================
The big idea in one paragraph:
  Every 50 ms the robot asks: "If I plan my next 1 second of commands (10 steps of 0.1 s), which plan
  keeps me closest to the path, uses commands close to the 'ideal' ones, changes commands smoothly,
  and never breaks the speed / turn / acceleration limits?" A solver (OSQP) answers that question.
  The robot then uses ONLY the first command of the plan, drives 50 ms, and asks again from wherever
  it really ended up. Re-planning every time is what corrects mistakes. That loop is MPC.

Words used all over this file:
  state          where the robot is: (x, y, theta). x, y in metres, theta = heading in radians.
  command        what we send: (v, w). v = forward speed m/s, w = turn rate rad/s.
  unicycle       the simple robot model: drive forward along your heading, turn on the spot.
                 x_next = x + DT*v*cos(theta),  y_next = y + DT*v*sin(theta),  theta_next = theta + DT*w
  reference      the "ideal" robot moving exactly along the path: states x_r and commands u_r.
                 Written xref / uref in the code.
  error, dx      robot state minus reference state. dx = 0 means "exactly on the ideal point".
  correction, du how much we change the command away from the reference command. u = u_r + du.
  horizon, N     how many steps ahead we plan. N = 10 steps * DT 0.1 s = 1 second ahead.
  linearise      the real model has cos/sin in it (curved). For SMALL errors we can replace it by a
                 straight-line (linear) approximation: dx_next = A dx + B du. A and B are matrices.
  time-varying   A and B are different at every step, because the path heading changes along the way.
  QP             "quadratic program": find numbers z that make  0.5 z'Pz + q'z  as small as possible,
                 while  lo <= Ac z <= hi.  OSQP solves exactly this kind of problem, fast.
  receding horizon  plan N steps, use step 1 only, throw the rest away, plan again next cycle.
  cross-track error  how far (sideways) the robot is from the path. This is what we grade on.

What happens every control cycle (every DT_CTRL = 50 ms, like Nav2's controller_server at 20 Hz):
  1. build N reference points ahead on the path, spaced v_r * DT apart (v_r slows down near the goal)
  2. linearise the unicycle around them:  dx_{k+1} = A_k dx_k + B_k du_k        (handout 3.1, section 3)
  3. stack the whole horizon into one equation:  dX = Sx dx0 + Su dU
  4. write the cost and the limits as a QP
  5. solve with OSQP, send only the first command, step the simulated robot 50 ms, repeat.
Baseline in the same simulator: pure pursuit (look-ahead 0.5 m, v 0.4 m/s), like Project 1's path_follower.

Note on the checked version (2026-12-19): all my TODOs were right except TODO 1. I had deleted the
"speed is 0 at the goal" lines, so the reference never asked the robot to stop. Fixed in speed_profile().

Rule (agreed 2026-12-19, before any run; Reported, not judged items listed below):
  on the test path at v_r = 0.4 m/s, the MPC run PASSES if ALL of:
    a) 0 solver failures and 0 limit violations in the commands actually sent
    b) cross-track RMS <= pure pursuit's RMS in the same sim
    c) worst cross-track deviation <= 3.0 cm
    d) ends within 5 cm of the path's end point, stopped (|v| < 0.01 m/s)
    e) worst solve time <= 10 ms (a fifth of the 50 ms budget)
  Reported, not judged: time to finish, mean solve time, a horizon sweep (N = 5, 10, 20).

Usage:  python3 mpc_proto.py            (graded settings)
        python3 mpc_proto.py --N 5      (other horizon, reported only)
Writes: mpc_proto.png (path, cross-track error, commands) in the current folder.
"""
import argparse
import math
import time

import numpy as np
import osqp
from scipy import sparse

# ---------------------------------------------------------------------------- settings
# Timing. Three different clocks, on purpose:
DT = 0.1             # s, step size INSIDE the plan (10 steps of 0.1 s = 1 s look-ahead)
N_DEFAULT = 10       # steps in the plan (the "horizon")
DT_CTRL = 0.05       # s, how often we re-plan and send a command (Nav2 runs controllers at 20 Hz)
DT_SIM = 0.005       # s, how finely the fake "real world" robot is moved (10x finer than control,
                     #    so the simulator is more accurate than the model the MPC uses, like reality)

# Speeds and limits (the MPC must never send a command outside these)
V_REF = 0.4          # m/s, cruise speed we ask for along the path
V_MAX = 0.5          # m/s, fastest allowed forward speed (and no reversing: v >= 0)
W_MAX = 1.0          # rad/s, fastest allowed turn rate (about 57 deg/s)
A_MAX = 0.5          # m/s^2, how fast v may change. Per 50 ms cycle: 0.5 * 0.05 = 0.025 m/s
ALPHA_MAX = 3.2      # rad/s^2, how fast w may change. Per 50 ms cycle: 3.2 * 0.05 = 0.16 rad/s
V_APPROACH_MIN = 0.05   # m/s, slowest reference speed while still approaching the goal (see speed_profile)
STOP_DIST = 0.6      # m, start slowing down 0.6 m before the goal (same as Nav2 RPP's approach distance)

# Cost weights: bigger number = "care more about this". Only the RATIOS matter.
Q_DIAG = [10.0, 10.0, 1.0]   # being off the reference in x, y (strongly) and heading (a little)
R_DIAG = [0.1, 0.1]          # using commands different from the reference commands (gently)
S_DIAG = [1.0, 1.0]          # changing the command from one step to the next (smooth driving)

PATH_DS = 0.025      # m, spacing between path points (Nav2's NavFn planner gave 0.025 m in step 3.0 H5)
LOOKAHEAD = 0.5      # m, pure pursuit's look-ahead distance (baseline controller only)
GOAL_TOL = 0.05      # m, "close enough" to the end point
T_MAX = 60.0         # s, give up after this (a safety net so a bad run can't loop forever)


# ---------------------------------------------------------------------------- path
def make_path(ds=PATH_DS):
    """Project 1 test path: straight (0,0)->(4,0), then one cosine wave 1 m high ending at (8,0).
    Returns the points (one row = x, y) and s = distance along the path to each point ("arc length")."""
    xs = np.arange(0.0, 8.0 + 1e-9, 0.001)                     # very fine x grid first (1 mm)
    ys = np.where(xs < 4.0, 0.0, 0.5 * (1.0 - np.cos(2.0 * np.pi * (xs - 4.0) / 4.0)))
    seg = np.hypot(np.diff(xs), np.diff(ys))                   # length of each tiny piece
    s = np.concatenate([[0.0], np.cumsum(seg)])                # running total = distance along the path
    s_new = np.arange(0.0, s[-1], ds)                          # then re-sample every 2.5 cm of DISTANCE
    s_new = np.append(s_new, s[-1])                            # (not every 2.5 cm of x), like a real planner
    return np.column_stack([np.interp(s_new, s, xs), np.interp(s_new, s, ys)]), s_new


def wrap(a):
    """Bring an angle into [-pi, pi). Example: 358 deg (6.25 rad) -> -2 deg."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def nearest_index(path, x, y, start=0, window=80):
    """Closest path point, searching only FORWARD from last time (80 points = 2 m).
    Why forward only: on a wavy path a far-away part could be close in straight-line distance; searching
    forward stops the robot from 'jumping' to the wrong part of the path."""
    end = min(len(path), start + window)
    d = np.hypot(path[start:end, 0] - x, path[start:end, 1] - y)
    return start + int(np.argmin(d))


def project(path, s, x, y, i):
    """Exact closest point on the path near index i (drop a perpendicular onto the line pieces either side).
    Returns (distance along the path of that point, distance from the robot to it).
    Why not just use the nearest stored point: points are 2.5 cm apart, so that would add up to 1.25 cm of
    fake error that goes up and down like a saw."""
    best_d, best_s = float('inf'), s[i]
    for j in (i - 1, i):                         # the line piece before point i and the one after it
        if j < 0 or j + 1 >= len(path):
            continue
        p0, p1 = path[j], path[j + 1]
        seg = p1 - p0
        # t = how far along this piece the perpendicular foot lands (0 = at p0, 1 = at p1), kept inside it
        t = float(np.clip(np.dot([x - p0[0], y - p0[1]], seg) / np.dot(seg, seg), 0.0, 1.0))
        foot = p0 + t * seg
        d = math.hypot(x - foot[0], y - foot[1])
        if d < best_d:
            best_d, best_s = d, s[j] + t * (s[j + 1] - s[j])
    return best_s, best_d


def cross_track(path, s, x, y):
    """Sideways distance to the path, searched over the whole path. Used only for GRADING, not control."""
    i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
    return project(path, s, x, y, i)[1]


# ---------------------------------------------------------------------------- reference
def speed_profile(dist_to_goal):
    """Reference speed v_r for a point that is dist_to_goal metres (along the path) from the end.

        distance left        v_r
        >= 0.6 m             0.4 m/s   (cruise)
        0.3 m                0.2 m/s   (straight-line slow-down: 0.4 * 0.3 / 0.6)
        0.03 m               0.05 m/s  (0.4 * 0.03 / 0.6 = 0.02, but never below 0.05 while approaching)
        <= 1 mm (at goal)    0         (stop)

    Why slow down at all instead of 0.4 -> 0 at the end: a sudden drop breaks the acceleration limit
    (0.4 m/s in one step is far more than the 0.025 m/s allowed per cycle).
    Why the 0.05 floor: the model says "a heading error turns into a sideways error at rate DT*v*cos".
    If v_r were 0, that rate is 0 and the MPC believes steering does nothing, so it stops correcting
    (paper exercise 11, Q3 and Q8d). Keeping 0.05 until the very end keeps it able to steer.
    Why the "0 at the goal" line matters (this was my TODO 1 bug): without it the reference says
    "stand on the end point but keep moving at 5 cm/s". The robot then rolls past the end and only
    just gets under the 'stopped' line (|v| < 0.01), so rule d) would pass by luck, not by design.
    """
    if dist_to_goal <= 1e-3:
        return 0.0                                   # at (or past) the goal: ask for a full stop
    if dist_to_goal >= STOP_DIST:
        return V_REF                                 # far from the goal: cruise
    return max(V_APPROACH_MIN, V_REF * (dist_to_goal / STOP_DIST))   # slowing-down zone


def build_reference(path, s, s0, N):
    """The 'ideal robot' for the next N steps: N+1 states (x, y, theta) and N commands (v, w).
    It starts at s0 (the point on the path right next to the real robot) and each next point is
    v_r * DT further along the path. Example at cruise: 0.4 * 0.1 = 4 cm apart."""
    s_goal = s[-1]
    s_k = s0
    sr, vr = [], []
    for k in range(N + 1):
        sr.append(min(s_k, s_goal))                  # never place a reference point past the end
        v = speed_profile(s_goal - s_k)
        vr.append(v)
        s_k += v * DT                                # move along the path at the speed for this point
    sr = np.array(sr)
    xr = np.interp(sr, s, path[:, 0])                # turn "distance along the path" into x, y
    yr = np.interp(sr, s, path[:, 1])
    # Heading at each reference point = direction of the path there. Take a point 1 cm ahead (xa, ya)
    # and 1 cm behind (xb, yb); the line between them points along the path.
    h = 0.01
    xa, ya = np.interp(np.minimum(sr + h, s_goal), s, path[:, 0]), np.interp(np.minimum(sr + h, s_goal), s, path[:, 1])
    xb, yb = np.interp(np.maximum(sr - h, 0.0), s, path[:, 0]), np.interp(np.maximum(sr - h, 0.0), s, path[:, 1])
    # arctan2(dy, dx) gives the angle of that little line, in the right quadrant (going left gives pi,
    # not 0, which plain arctan(dy/dx) would get wrong).
    # np.unwrap: arctan2 only returns angles in (-pi, pi]. If the path turns through 180 deg the angle
    # would jump from +3.14 to -3.14, and the next line would think the robot must spin at -62.8 rad/s.
    # unwrap adds/subtracts 2*pi to remove such jumps. Our test path stays within about +/-38 deg,
    # so it never triggers here, but Nav2 paths (step 3.4) can point any way.
    th = np.unwrap(np.arctan2(ya - yb, xa - xb))
    w = np.diff(th) / DT                             # reference turn rate = change in heading per step
    v = np.array(vr[:N])
    return np.column_stack([xr, yr, th]), np.column_stack([v, w])


# ---------------------------------------------------------------------------- MPC
def linearise(xref, uref):
    """For each step k, the matrices A_k, B_k in   dx_{k+1} = A_k dx_k + B_k du_k   (handout 3.1, section 3).

    In words: "next error = (how the current error carries over) + (how my correction changes things)".
    How they are found: take the unicycle equations and ask "if theta (or v, or w) is a tiny bit off,
    how much is the next x, y, theta off?" That is a derivative, evaluated on the reference.

    A (3x3), effect of the current error:
        [1, 0, -DT*v*sin(th)]    x error stays; a heading error also pushes x (by -DT*v*sin)
        [0, 1,  DT*v*cos(th)]    y error stays; a heading error also pushes y (by  DT*v*cos)
        [0, 0,  1           ]    heading error stays
      Meaning: if you point the wrong way, you drift sideways, and faster when you drive faster.
      Check (paper ex 11 Q2a): th = 0, v = 0.4  ->  A[1][2] = 0.1 * 0.4 * 1 = 0.04.
    B (3x2), effect of a correction (dv, dw):
        [DT*cos(th), 0 ]         extra speed moves you further along your heading
        [DT*sin(th), 0 ]
        [0,          DT]         extra turn rate changes the heading by DT*dw
    """
    N = len(uref)
    A = np.zeros((N, 3, 3))
    B = np.zeros((N, 3, 2))
    for k in range(N):
        th, v = xref[k, 2], uref[k, 0]              # reference heading and speed at step k
        A[k] = [[1, 0, -DT * v * math.sin(th)],
                [0, 1, DT * v * math.cos(th)],
                [0, 0, 1]]
        B[k] = [[DT * math.cos(th), 0],
                [DT * math.sin(th), 0],
                [0, DT]]
    return A, B


def stack(A, B):
    """Write ALL future errors as one equation of the starting error dx0 and all corrections dU:

        dX = Sx dx0 + Su dU
        dX = [dx_1, dx_2, ..., dx_N]         (3N numbers: every future error, stacked in a column)
        dU = [du_0, du_1, ..., du_{N-1}]     (2N numbers: every correction; this is what OSQP chooses)

    Why: the solver needs the cost written in terms of dU only. This equation removes the step-by-step
    chain, so every future error is directly "something times dx0 + something times dU".

    Small example, N = 2:
        dx_1 = A_0 dx0 + B_0 du_0
        dx_2 = A_1 dx_1 + B_1 du_1 = A_1 A_0 dx0 + A_1 B_0 du_0 + B_1 du_1
      so  Sx = [A_0      ]     Su = [B_0       0  ]
               [A_1 A_0  ]          [A_1 B_0   B_1]
    """
    N = len(A)
    Sx = np.zeros((3 * N, 3))
    Su = np.zeros((3 * N, 2 * N))
    Phi = np.eye(3)                                  # "carry-over so far", starts as 'no change'
    for k in range(N):
        # Sx part: how the starting error alone reaches step k+1 = A_k ... A_1 A_0.
        # Each step multiplies one more A on the LEFT (the newest step acts last).
        # Rows 3k..3k+2 of Sx belong to dx_{k+1}.
        Phi = A[k] @ Phi
        Sx[3 * k:3 * k + 3] = Phi
        # Su part: how each correction du_j (j = 0..k) reaches step k+1.
        # du_j first enters through B_j, then every later step's A carries it forward:
        #   M = A_k ... A_{j+1} B_j       (for j = k there is no A, so M = B_k)
        # Corrections in the future (j > k) can't affect step k+1, so those blocks stay 0.
        # Sanity check: k = 1, j = 0 -> M = A_1 B_0, stored at Su[3:6, 0:2], like the N = 2 example.
        for j in range(k + 1):
            M = B[j]
            for m in range(j + 1, k + 1):
                M = A[m] @ M
            Su[3 * k:3 * k + 3, 2 * j:2 * j + 2] = M
    return Sx, Su


def solve_mpc(dx0, xref, uref, u_prev):
    """Build the QP, solve it, return (command to send now, solve time in s, ok?).
    dx0    = current error (robot minus first reference state)
    u_prev = the command we actually sent last cycle (needed for the smoothness cost and accel limit)
    """
    N = len(uref)
    A, B = linearise(xref, uref)
    Sx, Su = stack(A, B)
    # Big block-diagonal weight matrices: the same small weights repeated for every step of the plan.
    Qb = np.kron(np.eye(N), np.diag(Q_DIAG))         # 3N x 3N
    Rb = np.kron(np.eye(N), np.diag(R_DIAG))         # 2N x 2N
    Sb = np.kron(np.eye(N), np.diag(S_DIAG))         # 2N x 2N

    # Command changes. The absolute command at step k is u_k = u_r,k + du_k. The changes are
    #   u_0 - u_prev,  u_1 - u_0,  u_2 - u_1, ...
    # D is the matrix that does "this one minus the one before" ([I 0 0; -I I 0; 0 -I I] in 2x2 blocks).
    # Written in terms of dU:  changes = D dU + c,  where c = D * (reference commands), minus u_prev in
    # the first slot (because the very first change is measured against what we actually sent last time).
    D = np.eye(2 * N) - np.eye(2 * N, k=-2)
    Ur = uref.reshape(-1)                            # reference commands as one column [v0, w0, v1, w1, ...]
    c = D @ Ur
    c[:2] -= u_prev

    # ------------------------------------------------ the cost, as  0.5 dU' P dU + q' dU
    # Three things to keep small (each is "something squared, weighted"):
    #   tracking:    future errors        (Sx dx0 + Su dU)' Qb (Sx dx0 + Su dU)
    #   effort:      corrections           dU' Rb dU
    #   smoothness:  command changes       (D dU + c)' Sb (D dU + c)
    # Expanding a square:  (a + M z)' W (a + M z) = z' (M'WM) z + 2 a'WM z + a'Wa
    #   the z'..z part goes into P, the 2 a'WM part into q, and a'Wa has no dU in it, so it cannot
    #   change WHICH dU is best: we drop it.
    # OSQP uses 0.5 z'Pz, so P gets a factor 2 to cancel the 0.5. q gets the 2 from the expansion.
    P = 2.0 * (Su.T @ Qb @ Su + Rb + D.T @ Sb @ D)
    q = 2.0 * (Su.T @ Qb @ (Sx @ dx0) + D.T @ Sb @ c)

    # ------------------------------------------------ the limits, as  lo <= Ac dU <= hi
    # 1) Speed and turn-rate limits apply to the ABSOLUTE command u = Ur + dU, but OSQP chooses dU.
    #    Subtract Ur from both sides:   lo - Ur <= dU <= hi - Ur.
    #    np.tile([0, -W_MAX], N) = [0, -1, 0, -1, ...] lines up with dU = [dv0, dw0, dv1, dw1, ...].
    #    v >= 0 because trex never reverses in this project.
    #    These are HARD limits inside the solver: the whole plan obeys them (paper ex 11 Q6: much better
    #    than solving without limits and clipping afterwards, which ruins the plan).
    lo_u = np.tile([0.0, -W_MAX], N) - Ur
    hi_u = np.tile([V_MAX, W_MAX], N) - Ur
    # 2) Acceleration limits: each change (D dU + c) must stay within +/- dmax.
    #    Inside the plan a step is DT = 0.1 s; the first change is against last cycle's command,
    #    which was only DT_CTRL = 0.05 s ago, so its allowed change is half as big.
    dmax = np.tile([A_MAX * DT, ALPHA_MAX * DT], N)
    dmax[:2] = [A_MAX * DT_CTRL, ALPHA_MAX * DT_CTRL]
    Ac = np.vstack([np.eye(2 * N), D])               # first 2N rows: dU itself; next 2N rows: the changes
    lo = np.concatenate([lo_u, -dmax - c])           # -dmax <= D dU + c <= dmax  ->  move c to the sides
    hi = np.concatenate([hi_u, dmax - c])

    # ------------------------------------------------ solve
    t0 = time.perf_counter()
    solver = osqp.OSQP()
    # np.triu: OSQP only reads the upper triangle of P (P is symmetric, so that is enough).
    # polish=False: skips an optional refinement step that only printed "Polishing not needed" spam.
    solver.setup(sparse.csc_matrix(np.triu(P)), q, sparse.csc_matrix(Ac), lo, hi,
                 verbose=False, eps_abs=1e-5, eps_rel=1e-5, polish=False)
    res = solver.solve()
    t_solve = time.perf_counter() - t0
    if res.info.status != 'solved':
        return None, t_solve, False
    # Receding horizon: res.x is the whole plan (2N numbers). Use only the first correction (dv0, dw0),
    # add the reference command to get the real command, send it. The rest of the plan is thrown away;
    # we plan again in 50 ms from where the robot really is. That re-planning is the feedback.
    u0 = uref[0] + res.x[:2]
    return u0, t_solve, True


# ---------------------------------------------------------------------------- simulator + baseline
def sim_step(state, u, T):
    """The fake 'real robot': apply command u for T seconds, in small DT_SIM steps (more accurate than
    the MPC's own 0.1 s model, so the MPC's predictions are never perfect, like in reality)."""
    x, y, th = state
    for _ in range(int(round(T / DT_SIM))):
        x += DT_SIM * u[0] * math.cos(th)
        y += DT_SIM * u[0] * math.sin(th)
        th += DT_SIM * u[1]
    return np.array([x, y, th])


def pure_pursuit(path, state, i_near):
    """Baseline, the Project 1 law: pick the first path point at least L_d = 0.5 m away, steer along the
    circle that passes through it: w = 2 v y_r / d^2 (y_r = how far left of the robot that point is).
    Constant speed, no acceleration limits, only w is clipped."""
    x, y, th = state
    j = i_near
    while j < len(path) - 1 and math.hypot(path[j, 0] - x, path[j, 1] - y) < LOOKAHEAD:
        j += 1
    dx, dy = path[j, 0] - x, path[j, 1] - y
    xr = dx * math.cos(th) + dy * math.sin(th)      # the target point seen from the robot (ahead, left)
    yr = -dx * math.sin(th) + dy * math.cos(th)
    v = V_REF
    w = 2.0 * v * yr / max(xr * xr + yr * yr, 1e-6)
    return np.array([v, float(np.clip(w, -W_MAX, W_MAX))])


# ---------------------------------------------------------------------------- run + check
def run(controller, N=N_DEFAULT):
    """Drive the whole path with 'mpc' or 'pp' (pure pursuit) and log everything every 50 ms."""
    path, s = make_path()
    state = np.array([0.0, 0.0, 0.0])                # start at the path start, facing +x
    u_prev = np.zeros(2)                             # robot starts standing still
    i_near = 0
    log = {'t': [], 'x': [], 'y': [], 'cte': [], 'v': [], 'w': [], 'solve': []}
    fails = 0
    t = 0.0
    while t < T_MAX:
        i_near = nearest_index(path, state[0], state[1], i_near)
        dist_goal = math.hypot(path[-1, 0] - state[0], path[-1, 1] - state[1])
        if dist_goal < GOAL_TOL and abs(u_prev[0]) < 0.01:   # finished: near the end AND stopped
            break
        if controller == 'mpc':
            s0, _ = project(path, s, state[0], state[1], i_near)   # where along the path we are
            xref, uref = build_reference(path, s, s0, N)
            # Starting error = robot minus the first reference state.
            # Only the HEADING needs wrap(): positions are ordinary numbers, angles repeat every 360 deg.
            # Example: robot at +179 deg, reference at -179 deg. Real error = -2 deg. Plain subtraction
            # gives +358 deg, and the MPC would try to turn almost a full circle the wrong way.
            dx0 = state - xref[0]
            dx0[2] = wrap(dx0[2])
            u, ts, ok = solve_mpc(dx0, xref, uref, u_prev)
            log['solve'].append(ts)
            if not ok:
                fails += 1
                u = np.zeros(2)          # if the solver fails, the safe thing is to stop
        else:
            u = pure_pursuit(path, state, i_near)
            if dist_goal < GOAL_TOL:
                u = np.zeros(2)
        state = sim_step(state, u, DT_CTRL)
        t += DT_CTRL
        log['t'].append(t)
        log['x'].append(state[0])
        log['y'].append(state[1])
        log['cte'].append(cross_track(path, s, state[0], state[1]))
        log['v'].append(u[0])
        log['w'].append(u[1])
        u_prev = u
    for key in log:
        log[key] = np.array(log[key])
    log['fails'] = fails
    log['path'] = path
    log['end_err'] = math.hypot(path[-1, 0] - log['x'][-1], path[-1, 1] - log['y'][-1])
    return log


def violations(log):
    """Count every sent command that broke a limit (speed, turn rate, or their change per 50 ms).
    tol = 0.0001: tiny solver rounding is not counted as a violation."""
    v, w = log['v'], log['w']
    dv, dw = np.diff(np.concatenate([[0.0], v])), np.diff(np.concatenate([[0.0], w]))
    tol = 1e-4
    return int(np.sum((v < -tol) | (v > V_MAX + tol)) + np.sum(np.abs(w) > W_MAX + tol)
               + np.sum(np.abs(dv) > A_MAX * DT_CTRL + tol) + np.sum(np.abs(dw) > ALPHA_MAX * DT_CTRL + tol))


def check(mpc, pp):
    """Numbers + the agreed rule (items a-e) as True/False."""
    r = {}
    r['rms_mpc'] = float(np.sqrt(np.mean(mpc['cte'] ** 2)))   # RMS = typical size of the error
    r['rms_pp'] = float(np.sqrt(np.mean(pp['cte'] ** 2)))
    r['max_mpc'] = float(np.max(mpc['cte']))                  # worst moment
    r['max_pp'] = float(np.max(pp['cte']))
    r['viol'] = violations(mpc)
    r['fails'] = mpc['fails']
    r['end_err'] = mpc['end_err']
    r['end_v'] = float(abs(mpc['v'][-1]))
    r['solve_max'] = float(np.max(mpc['solve']))
    r['solve_mean'] = float(np.mean(mpc['solve']))
    r['t_mpc'] = float(mpc['t'][-1])
    r['t_pp'] = float(pp['t'][-1])
    r['a'] = r['fails'] == 0 and r['viol'] == 0
    r['b'] = r['rms_mpc'] <= r['rms_pp']          # no worse than pure pursuit (a tie passes)
    r['c'] = r['max_mpc'] <= 0.030                # errors are in metres: 3.0 cm = 0.030
    r['d'] = r['end_err'] <= GOAL_TOL and r['end_v'] < 0.01
    r['e'] = r['solve_max'] <= 0.010              # 10 ms
    r['pass'] = all(r[k] for k in 'abcde')
    return r


def plot(mpc, pp, N, fname='mpc_proto.png'):
    import matplotlib
    matplotlib.use('Agg')                          # draw to a file, no window needed
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(9, 10))
    path = mpc['path']
    ax[0].plot(path[:, 0], path[:, 1], 'k-', lw=3, alpha=0.3, label='path')
    ax[0].plot(pp['x'], pp['y'], '--', label='pure pursuit')
    ax[0].plot(mpc['x'], mpc['y'], '-', label=f'MPC N={N}')
    ax[0].set_aspect('equal'); ax[0].legend(); ax[0].set_title('Test path, simulated unicycle')
    ax[1].plot(pp['t'], pp['cte'] * 100, '--', label='pure pursuit')
    ax[1].plot(mpc['t'], mpc['cte'] * 100, label='MPC')
    ax[1].set_ylabel('cross-track (cm)'); ax[1].legend()
    ax[2].plot(mpc['t'], mpc['v'], label='MPC v (m/s)')
    ax[2].plot(mpc['t'], mpc['w'], label='MPC w (rad/s)')
    ax[2].set_xlabel('t (s)'); ax[2].legend()
    fig.tight_layout(); fig.savefig(fname, dpi=110)
    print(f'wrote {fname}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=N_DEFAULT)
    args = ap.parse_args()
    mpc = run('mpc', args.N)
    pp = run('pp')
    r = check(mpc, pp)
    label = f'N{args.N}'
    print(f'=== {label}  MPC vs pure pursuit, simulated unicycle, v_r {V_REF} m/s ===')
    print(f'cross-track RMS   MPC {r["rms_mpc"]*100:6.2f} cm   PP {r["rms_pp"]*100:6.2f} cm')
    print(f'cross-track max   MPC {r["max_mpc"]*100:6.2f} cm   PP {r["max_pp"]*100:6.2f} cm')
    print(f'solver fails {r["fails"]}, limit violations {r["viol"]}')
    print(f'end: {r["end_err"]*100:.2f} cm from path end, |v| {r["end_v"]:.3f} m/s')
    print(f'solve time max {r["solve_max"]*1000:.2f} ms')
    print('rule: a) 0 fails & 0 violations  b) RMS <= PP  c) max <= 3.0 cm  d) end <= 5 cm, stopped  e) solve max <= 10 ms')
    print(f'      a {r["a"]}  b {r["b"]}  c {r["c"]}  d {r["d"]}  e {r["e"]}')
    print('--- reported, not judged ---')
    print(f'time to finish  MPC {r["t_mpc"]:.2f} s   PP {r["t_pp"]:.2f} s;  solve mean {r["solve_mean"]*1000:.2f} ms')
    try:
        plot(mpc, pp, args.N)
    except Exception as e:  # a plot error must never hide the numbers
        print(f'plot failed: {e}')
    print(f'{label} overall (1 run): {"PASS" if r["pass"] else "FAIL"}')


if __name__ == '__main__':
    main()
