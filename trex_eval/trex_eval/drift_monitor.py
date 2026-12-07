"""drift_monitor: compare diff_cont's odometry with Gazebo's ground truth, live.

WHAT IT DOES
  Listens to two pose estimates of trex and prints how far apart they are, about twice a second:
    /diff_cont/odom    -> what the robot THINKS (integrated from wheel rotation, drifts over time)
    /ground_truth/odom -> where it REALLY is (Gazebo's OdometryPublisher, bridged into ROS)
  Both start at (0, 0, yaw 0) because trex spawns at the world origin facing +x.
  If you ever spawn it elsewhere, the two frames no longer line up and the errors are meaningless.

WHERE IT LIVES
  Package: trex_eval (ament_python)
  File:    ~/ros2_ws/src/trex_eval/trex_eval/drift_monitor.py
  setup.py console_scripts entry: 'drift_monitor = trex_eval.drift_monitor:main'

RUN (after the sim is up)
  ros2 run trex_eval drift_monitor --ros-args -p use_sim_time:=true
  use_sim_time makes the node's clock follow Gazebo's /clock, so the "print every 0.5 s" timer
  counts SIM seconds, like every other node in the sim.
"""
import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry   # pose (position + orientation quaternion) + twist, with a header


def yaw_from_quaternion(q):
    """Heading (rad) about z, from a geometry_msgs/Quaternion (x, y, z, w).

    ROS stores orientation as a unit quaternion, not as angles, because quaternions have no
    singularities and compose cleanly. For a ground robot we only care about yaw (rotation about z).
    Standard ZYX (roll-pitch-yaw) conversion, yaw part only:
        yaw = atan2( 2(wz + xy), 1 - 2(y^2 + z^2) )
    Sanity check: a pure yaw rotation by psi has q = (0, 0, sin(psi/2), cos(psi/2)),
    which gives atan2(2 sin cos, 1 - 2 sin^2) = atan2(sin psi, cos psi) = psi.
    atan2 (not atan) keeps the correct quadrant, so the result covers the full (-pi, pi].
    """
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a):
    """Map any angle into (-pi, pi].

    WHY: headings jump at +-pi. If odom says +179 deg and truth says -179 deg, the robot is only
    2 deg off, but plain subtraction gives 358 deg. Converting to sin/cos and back with atan2
    removes whole turns, so 358 deg becomes -2 deg: the shortest signed difference.
    """
    return math.atan2(math.sin(a), math.cos(a))


class DriftMonitor(Node):
    def __init__(self):
        super().__init__('drift_monitor')   # node name shown in `ros2 node list`

        self.truth = None   # latest ground-truth message; None until the first one arrives

        # Two subscriptions: (message type, topic, callback, queue depth).
        # Queue depth 10 = keep up to 10 unprocessed messages if the callback falls behind.
        # rclpy keeps a reference to each subscription inside the node, so it is not garbage
        # collected even though we don't store it. Storing it (self.sub_truth = ...) is a
        # common habit and lets you destroy it later; both are fine.
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_truth, 10)
        
        self.declare_parameter('odom_topic', '/diff_cont/odom')   # default keeps the old behaviour
        topic = self.get_parameter('odom_topic').value
        self.create_subscription(Odometry, topic, self.on_odom, 10)

        self.last_log = None   # sim time of the last printed line (rate-limits printing to ~2 Hz)

    def on_truth(self, msg):
        # Just remember the newest true pose. All the work happens when odometry arrives.
        self.truth = msg

    def on_odom(self, msg):
        # Runs every time diff_cont publishes odometry (publish_rate: 50 Hz in controllers.yaml).
        if self.truth is None:
            return   # no ground truth yet: nothing to compare against

        o = msg.pose.pose          # estimated pose (geometry_msgs/Pose: .position, .orientation)
        t = self.truth.pose.pose   # true pose

        # Position error: straight-line (Euclidean) distance between the two (x, y) points, metres.
        pos_err = math.hypot(o.position.x - t.position.x, o.position.y - t.position.y)
        # (math.hypot(dx, dy) == sqrt(dx**2 + dy**2), just shorter and numerically safer.)

        # Heading error: estimated yaw minus true yaw, wrapped. Sign convention:
        #   positive = odometry thinks the robot is turned further LEFT (counter-clockwise) than it is.
        yaw_err = wrap_angle(yaw_from_quaternion(o.orientation)
                             - yaw_from_quaternion(t.orientation))

        # How far the TRUE pose is from the start. Not distance travelled: a full circle ends at 0.
        # Path length would need summing small steps over time (a good extension later).
        dist_from_start = math.hypot(t.position.x, t.position.y)

        # KNOWN LIMITATION: we pair this odom message with the LATEST truth message, not one with the
        # same timestamp. Both arrive at ~50 Hz, so they can be up to ~20 ms apart. At 0.5 m/s that is
        # up to ~1 cm of "error" that is really just timing. For the benchmark we will match messages
        # by header.stamp instead.

        # Rate-limit the printout to every 0.5 s of SIM time.
        now = self.get_clock().now()
        if self.last_log is None or (now - self.last_log).nanoseconds > 0.5e9:
            self.last_log = now
            self.get_logger().info(
                f'pos error {pos_err:.3f} m | heading error {math.degrees(yaw_err):+.2f} deg '
                f'| true dist from start {dist_from_start:.2f} m')


def main():
    rclpy.init()               # start the ROS client library
    node = DriftMonitor()
    try:
        rclpy.spin(node)       # hand control to ROS: it calls our callbacks as messages arrive
    except KeyboardInterrupt:  # Ctrl+C
        pass
    node.destroy_node()
    rclpy.try_shutdown()       # try_ = don't error if Ctrl+C already shut ROS down


if __name__ == '__main__':
    main()
