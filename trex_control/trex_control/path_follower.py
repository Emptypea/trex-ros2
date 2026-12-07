"""path_follower: pure pursuit for trex (Project 1, step 8b). Fill every ???.

Save as ~/ros2_ws/src/trex_control/trex_control/path_follower.py
setup.py console_scripts:  'path_follower = trex_control.path_follower:main'

Drives EITHER controller along the test path. Only the two topic parameters change:
  yours:     ros2 run trex_control path_follower --ros-args -p use_sim_time:=true
  diff_cont: ros2 run trex_control path_follower --ros-args -p use_sim_time:=true \
               -p odom_topic:=/diff_cont/odom -p cmd_topic:=/diff_cont/cmd_vel
Feedback comes from the CONTROLLER'S OWN odometry, like a real robot. Ground truth is only for grading.
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry


def make_path():
    """Test path as a list of (x, y) points every 1 cm: 4 m straight, then one cosine wave to (8, 0)."""
    pts = []
    for i in range(801):                  # x = 0.00, 0.01, ... 8.00
        x = i / 100.0
        if x <= 4.0:
            y = 0.0
        else:
            y = 0.5 * (1 - math.cos(2 * math.pi * (x - 4) / 4))  # the agreed wave: 0.5 * (1 - cos(2*pi*(x - 4) / 4))
        pts.append((x, y))
    return pts


def yaw_from_quaternion(q):
    """Same formula you wrote in drift_monitor."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')
        self.declare_parameter('lookahead', 0.5)          # L_d, m (Q3)
        self.declare_parameter('speed', 0.4)              # v, m/s (0.2 / 0.4 / 0.6 for the benchmark)
        self.declare_parameter('goal_tolerance', 0.03)    # m: "arrived" radius around the last point
        self.declare_parameter('odom_topic', '/trex_cont/odom')
        self.declare_parameter('cmd_topic', '/trex_cont/cmd_vel')
        self.ld = self.get_parameter('lookahead').value
        self.v = self.get_parameter('speed').value
        self.tol = self.get_parameter('goal_tolerance').value

        self.path = make_path()
        self.idx = 0              # progress along the path. Only ever moves FORWARD.
        self.pose = None          # (x, y, theta) from the latest odometry
        self.done = False

        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, self.get_parameter('cmd_topic').value, 10)
        self.create_timer(0.02, self.control_loop)        # 50 Hz, publishes continuously

    def odom_callback(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))

    def publish(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self.cmd_pub.publish(msg)

    def control_loop(self):
        if self.pose is None:
            return                                        # no odometry yet: don't move
        if self.done:
            self.publish(0.0, 0.0)                         # Q4: what do we keep sending once finished?
            return
        x, y, th = self.pose

        # 1) Nearest path point, searching only a window AHEAD of the current progress.
        #    (Forward-only stops it locking onto the start of the path again.)
        best_i, best_d = self.idx, float('inf')
        for i in range(self.idx, min(len(self.path), self.idx + 150)):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i

        # 2) Lookahead point: walk forward until a point is at least L_d away (or the path ends).
        j = self.idx
        while j < len(self.path) - 1 and math.hypot(self.path[j][0] - x, self.path[j][1] - y) < self.ld:
            j += 1
        gx, gy = self.path[j]

        # 3) World -> robot frame (Q2).
        dx, dy = gx - x, gy - y
        xr = dx * math.cos(-th) - dy * math.sin(-th)
        yr = dx * math.sin(-th) + dy * math.cos(-th)

        # 4) Arrived? (Q4) Lookahead is pinned to the last point AND
        #    (we're within tolerance of it OR it's now behind us, i.e. we overshot).
        last = len(self.path) - 1
        if j == last and (math.hypot(xr, yr) < self.tol or xr < 0.0):
            self.done = True
            self.get_logger().info(f'Path complete at x={x:.3f}, y={y:.3f}')
            self.publish(0.0, 0.0)
            return

        # 5) Steering law (Q1). Near the end the lookahead point is CLOSER than L_d, so use the
        #    real squared distance to it, not L_d**2. (Guard against dividing by ~0.)
        dist2 = xr * xr + yr * yr
        w = 2.0 * self.v * yr / dist2 if dist2 > 1e-6 else 0.0  # 0.0 if dist2 is tiny
        self.publish(self.v, w)


def main():
    rclpy.init()
    node = PathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
