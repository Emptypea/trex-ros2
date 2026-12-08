"""run_recorder: grade ONE path-following run against Gazebo's ground truth (Project 1, step 9).

WHAT IT DOES
  Records where trex REALLY was (Gazebo's /ground_truth/odom) and where it THOUGHT it was
  (the controller's odometry) for a whole run. When trex has moved and then stood still for
  1 s, it computes the four agreed metrics, prints PASS/FAIL, saves two CSV files, and exits.

WHERE IT LIVES
  Package: trex_eval (ament_python)
  File:    ~/ros2_ws/src/trex_eval/trex_eval/run_recorder.py
  setup.py console_scripts:  'run_recorder = trex_eval.run_recorder:main'

HOW A RUN WORKS (restart everything for every run, so truth and odometry both start at (0, 0))
  T1  ros2 launch trex_description sim.launch.py controller:=wheel_vel_cont   (or diff_cont)
  T2  ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true   (only for trex)
  T3  ros2 run trex_eval run_recorder --ros-args -p use_sim_time:=true \
          -p controller:=trex -p speed:=0.4 -p run:=1
      For diff_cont:  -p controller:=diff_cont -p odom_topic:=/diff_cont/odom
  T4  ros2 run trex_control path_follower --ros-args -p use_sim_time:=true -p speed:=0.4
      (for diff_cont also: -p odom_topic:=/diff_cont/odom -p cmd_topic:=/diff_cont/cmd_vel)
  The recorder's `speed` and `run` are only LABELS for the results file; the follower sets the real speed.

THE FOUR METRICS (agreed targets; every run must pass)
  1. Tracking RMS   < 3 cm   distance from each TRUE position to the path, root-mean-square
  2. Tracking max   < 8 cm   the worst of those distances
  3. End error      < 5 cm   final TRUE position vs the goal (8, 0)
  4. Odometry error < 0.3 %  final odom position vs final true position, as % of distance travelled

OUTPUT (in ~/trex_runs/)
  results.csv               one row per run (all runs, both controllers): the summary table
  <label>_truth.csv         the full true trajectory of one run, for the path overlay plot
  label = <controller>_v<speed>_run<n>, e.g. trex_v0.4_run1

BENCHMARK PLAN: 12 runs per controller, 4 each at 0.2 / 0.4 / 0.6 m/s.
"""
import csv
import math
import os

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry


GOAL = (8.0, 0.0)    # last point of the test path


def make_path():
    """Same test path as path_follower: 4 m straight, then one cosine wave to (8, 0), 1 cm spacing.

    Copied on purpose rather than imported: the grader must not depend on the code it is
    grading. If the follower's path had a bug, importing it would hide that bug.
    """
    pts = []
    for i in range(801):
        x = i / 100.0
        y = 0.0 if x <= 4.0 else 0.5 * (1 - math.cos(2 * math.pi * (x - 4) / 4))
        pts.append((x, y))
    return pts


def point_segment_distance(px, py, ax, ay, bx, by):
    """Shortest distance from point P to the line SEGMENT A-B.

    Why a segment, not just the nearest path point: path points are 1 cm apart, so
    "distance to nearest point" can read up to 5 mm even when the robot is exactly on the
    path. That's too coarse when the target is 3 cm.

    Method: project P onto the infinite line through A and B. The projection parameter
        t = ((P - A) . (B - A)) / |B - A|^2
    is 0 at A and 1 at B (it's "how far along AB" as a fraction, the same dot-product idea
    as x_r in the path follower). Clamp t into [0, 1] so the closest point stays ON the
    segment, then measure from P to that point A + t (B - A).
    """
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 == 0.0:                                   # A and B are the same point
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / ab2    # dot product (P - A).(B - A), normalised
    t = max(0.0, min(1.0, t))                        # clamp onto the segment
    cx, cy = ax + t * abx, ay + t * aby              # closest point on the segment
    return math.hypot(px - cx, py - cy)


def distance_to_path(px, py, path):
    """Distance from P to the whole path = the smallest point-to-segment distance.

    Checks all 800 segments for every sample: about a million calls per run, which takes a
    few seconds in Python. Fine, because it runs once, after the robot has stopped.
    """
    return min(point_segment_distance(px, py, *path[i], *path[i + 1]) for i in range(len(path) - 1))


def stamp_to_sec(stamp):
    """ROS time stamp (sec + nanosec) -> one float in seconds."""
    return stamp.sec + stamp.nanosec * 1e-9


class RunRecorder(Node):
    def __init__(self):
        super().__init__('run_recorder')

        # ---------------- Parameters ----------------
        self.declare_parameter('odom_topic', '/trex_cont/odom')   # the controller being graded
        self.declare_parameter('controller', 'trex')       # label: trex or diff_cont
        self.declare_parameter('speed', 0.4)               # label only
        self.declare_parameter('run', 1)                   # label only: run number at this speed
        self.declare_parameter('out_dir', os.path.expanduser('~/trex_runs'))
        self.label = (f"{self.get_parameter('controller').value}_"
                      f"v{self.get_parameter('speed').value}_"
                      f"run{self.get_parameter('run').value}")
        self.out_dir = self.get_parameter('out_dir').value
        os.makedirs(self.out_dir, exist_ok=True)

        # ---------------- State ----------------
        self.path = make_path()
        self.truth = []           # list of (t, x, y) from /ground_truth/odom, t = header stamp in s
        self.odom = []            # list of (t, x, y) from the controller's odometry
        self.moved = False        # has the robot left the start yet?
        self.finished = False

        # Queue depth 50 (not 10): we want EVERY message, since each truth sample is graded.
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_truth, 50)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.on_odom, 50)
        self.create_timer(0.2, self.check_finished)       # 5 Hz: has the run ended?
        self.get_logger().info(f'Recording {self.label}. Start path_follower now.')

    def on_truth(self, msg):
        """Store every true pose with its own timestamp, and notice when the robot starts moving."""
        p = msg.pose.pose.position
        self.truth.append((stamp_to_sec(msg.header.stamp), p.x, p.y))
        # "Moved" = more than 2 cm from where the recording started (the spawn point).
        if not self.moved and math.hypot(p.x - self.truth[0][1], p.y - self.truth[0][2]) > 0.02:
            self.moved = True
            self.get_logger().info('Robot is moving.')

    def on_odom(self, msg):
        """Store every odometry pose with its own timestamp (for matching against truth later)."""
        p = msg.pose.pose.position
        self.odom.append((stamp_to_sec(msg.header.stamp), p.x, p.y))

    def check_finished(self):
        """The run is over once the robot has moved AND has stood still for the last 1.0 s.

        Waiting for "moved" first stops it from ending the run before the follower even starts,
        while the robot is still sitting at the spawn point.
        """
        if self.finished or not self.moved or len(self.truth) < 2:
            return
        t_now, x_now, y_now = self.truth[-1]
        # Find the truth sample from about 1 s ago (walk backwards from the newest one).
        old = None
        for s in reversed(self.truth):
            if t_now - s[0] >= 1.0:
                old = s
                break
        if old is None:
            return                     # less than 1 s of data so far
        # Standing still = moved less than 2 mm in that second.
        if math.hypot(x_now - old[1], y_now - old[2]) < 0.002:
            self.finished = True
            self.report()
            raise SystemExit           # leave rclpy.spin(); main() then shuts down cleanly

    def report(self):
        """Compute the four metrics, print them, and save the CSV files."""
        # Correction from review: without odometry, min() below would crash. Most likely cause
        # is a wrong odom_topic (e.g. grading diff_cont but listening to /trex_cont/odom).
        if not self.odom:
            self.get_logger().error('No odometry received: check odom_topic')
            return

        # ---- 1 + 2. Tracking: only samples after the robot started moving ----
        # (The seconds spent sitting at the spawn point would otherwise pull the RMS down.)
        x0, y0 = self.truth[0][1], self.truth[0][2]
        moving = [s for s in self.truth if math.hypot(s[1] - x0, s[2] - y0) > 0.02]
        errs = [distance_to_path(x, y, self.path) for _, x, y in moving]
        # RMS = root of the mean of the squares: punishes big errors more than a plain average.
        rms = math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else 0.0
        mx = max(errs) if errs else 0.0

        # ---- 3. End error: final TRUE position vs the goal ----
        t_end, xt, yt = self.truth[-1]
        end_err = math.hypot(xt - GOAL[0], yt - GOAL[1])

        # ---- 4. Odometry error, timestamp-matched ----
        # Pair the final truth sample with the odom sample whose stamp is CLOSEST in time.
        # drift_monitor paired "latest with latest", which showed a fake 1-2 cm error while
        # moving because the two messages could be tens of milliseconds apart.
        o = min(self.odom, key=lambda s: abs(s[0] - t_end))
        odom_err = math.hypot(o[1] - xt, o[2] - yt)

        # Distance travelled = sum of the small steps between consecutive truth samples
        # (the real path length, about 8.56 m, not the straight-line distance).
        dist = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(self.truth, self.truth[1:]))
        odom_pct = (odom_err / dist * 100) if dist > 0 else 0.0

        # ---- Verdict against the agreed targets ----
        ok = (rms < 0.03) and (mx < 0.08) and (end_err < 0.05) and (odom_pct < 0.3)
        self.get_logger().info(
            f'\n=== {self.label} ===\n'
            f'tracking RMS  {rms * 100:6.2f} cm   (target < 3)\n'
            f'tracking max  {mx * 100:6.2f} cm   (target < 8)\n'
            f'end error     {end_err * 100:6.2f} cm   (target < 5)\n'
            f'odom error    {odom_pct:6.3f} %    (target < 0.3)   [{odom_err * 100:.2f} cm over {dist:.2f} m]\n'
            f'RESULT: {"PASS" if ok else "FAIL"}')

        # ---- Save: one summary row per run, appended to results.csv (header written once) ----
        summary = os.path.join(self.out_dir, 'results.csv')
        new = not os.path.exists(summary)
        with open(summary, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['label', 'controller', 'speed', 'run', 'rms_cm', 'max_cm',
                            'end_cm', 'odom_pct', 'dist_m', 'pass'])
            w.writerow([self.label, self.get_parameter('controller').value,
                        self.get_parameter('speed').value, self.get_parameter('run').value,
                        f'{rms * 100:.3f}', f'{mx * 100:.3f}', f'{end_err * 100:.3f}',
                        f'{odom_pct:.4f}', f'{dist:.3f}', ok])

        # ---- Save: the full true trajectory of this run, for the overlay plot later ----
        with open(os.path.join(self.out_dir, f'{self.label}_truth.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y'])
            w.writerows(self.truth)
        self.get_logger().info(f'Saved to {self.out_dir}')


def main():
    rclpy.init()
    node = RunRecorder()
    try:
        rclpy.spin(node)                     # runs until check_finished raises SystemExit, or Ctrl+C
    except (KeyboardInterrupt, SystemExit):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
