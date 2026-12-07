"""path_follower: pure pursuit path following for trex (Project 1, step 8).

WHAT IT DOES
  Drives trex along a fixed test path by itself, 50 times a second:
    1. read where the robot thinks it is (odometry)
    2. find the path point L_d ahead (the "lookahead point")
    3. convert that point into the robot's own frame
    4. pick the one circular arc that starts in the robot's current direction and
       passes through that point, and turn it into a turn rate
    5. send (v, w) to the controller
  The robot never finishes an arc: it takes one small step along it, then re-plans.

THE TEST PATH (agreed "done" criteria, about 8.56 m)
  Straight from (0, 0) to (4, 0), then one cosine wave, 1 m high, ending at (8, 0):
      y = 0.5 * (1 - cos(2*pi*(x - 4) / 4))   for 4 <= x <= 8
  1 - cos (not sin) makes the wave start flat, so the heading is smooth at the joint.

WHERE IT SITS
  odometry (/trex_cont/odom or /diff_cont/odom) --> [path_follower] --TwistStamped--> controller cmd_vel
  It steers on the CONTROLLER'S OWN odometry, like a real robot would.
  Gazebo's /ground_truth/odom is NOT used here: it is only for grading the run afterwards.

RUN (the sim and the controller must already be running)
  My controller (defaults):
    ros2 run trex_control path_follower --ros-args -p use_sim_time:=true
  Stock diff_cont:
    ros2 run trex_control path_follower --ros-args -p use_sim_time:=true \
      -p odom_topic:=/diff_cont/odom -p cmd_topic:=/diff_cont/cmd_vel
  Other settings:  -p lookahead:=0.3   -p speed:=0.6
  use_sim_time matters: command timestamps must be in Gazebo time, like the controllers.

KEY FORMULAS (derived in step 8a)
  World -> robot frame (rotate by -theta):
      x_r =  dx*cos(theta) + dy*sin(theta)      how far AHEAD the point is
      y_r = -dx*sin(theta) + dy*cos(theta)      how far to the LEFT the point is
  Steering law (circle through the point, tangent to the heading):
      curvature k = 2*y_r / L_d^2,   w = k * v = 2*v*y_r / L_d^2
  Uses curvature, not radius: a point straight ahead gives y_r = 0 -> k = 0 (radius infinite).

FIRST RESULT (2026-12-07, my controller, 0.4 m/s, L_d 0.5 m)
  Ground truth stopped at (7.982, 0.002): 1.8 cm from the goal (target: under 5 cm).
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped   # velocity command; the type both controllers expect on Jazzy
from nav_msgs.msg import Odometry            # pose + twist estimate from a controller


def make_path():
    """Return the test path as a list of (x, y) points, one every 1 cm (801 points).

    A dense list of points (instead of the formula) keeps the follower general:
    any path, from any source, is just a list of points.
    """
    pts = []
    for i in range(801):                      # i = 0..800  ->  x = 0.00, 0.01, ... 8.00 m
        x = i / 100.0
        if x <= 4.0:
            y = 0.0                           # the straight
        else:
            # One full cosine wave over 4 m: y goes 0 -> 1 m (at x = 6) -> 0.
            y = 0.5 * (1 - math.cos(2 * math.pi * (x - 4) / 4))
        pts.append((x, y))
    return pts


def yaw_from_quaternion(q):
    """Heading (rad) about z from a quaternion. Same formula as drift_monitor.

    Odometry messages store orientation as a quaternion (x, y, z, w); for a flat robot
    only z and w matter, and this turns them back into one angle in (-pi, pi].
    """
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')

        # ---------------- Parameters ----------------
        # Change at run time with:  --ros-args -p lookahead:=0.3
        self.declare_parameter('lookahead', 0.5)          # L_d (m). Small = wobbles, large = cuts corners.
                                                          # 0.5 m passed the targets in simulation (step 8a, Q3).
        self.declare_parameter('speed', 0.4)              # v (m/s), constant. Benchmark: 0.2 / 0.4 / 0.6.
        self.declare_parameter('goal_tolerance', 0.03)    # m: within this of the last point counts as "arrived"
        self.declare_parameter('odom_topic', '/trex_cont/odom')     # where the pose comes from
        self.declare_parameter('cmd_topic', '/trex_cont/cmd_vel')   # where commands go
        self.ld = self.get_parameter('lookahead').value
        self.v = self.get_parameter('speed').value
        self.tol = self.get_parameter('goal_tolerance').value

        # ---------------- State ----------------
        self.path = make_path()
        self.idx = 0              # index of the path point nearest the robot. Only ever moves FORWARD,
                                  # so the robot can't lock onto an earlier part of the path again.
        self.pose = None          # (x, y, theta) from the latest odometry; None until the first message
        self.done = False         # becomes True once the end of the path is reached

        # ---------------- ROS connections ----------------
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, self.get_parameter('cmd_topic').value, 10)

        # Fixed 50 Hz loop (0.02 s). It publishes on EVERY tick, also after finishing,
        # so the controller's 0.5 s safety timeout never has to stop the robot.
        self.create_timer(0.02, self.control_loop)

    def odom_callback(self, msg):
        """Store the latest pose. All the work happens in control_loop at a steady rate."""
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))

    def publish(self, v, w):
        """Send one velocity command: forward speed v (m/s) and turn rate w (rad/s, + = left)."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()   # sim time when use_sim_time:=true
        msg.header.frame_id = 'base_footprint'               # the command is in the robot's own frame
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self.cmd_pub.publish(msg)

    def control_loop(self):
        """One pure pursuit tick: pose -> lookahead point -> robot frame -> arc -> command."""
        if self.pose is None:
            return                                # no odometry yet: don't move

        if self.done:
            # Keep commanding a full stop every tick. Just going silent would leave the robot
            # rolling until the controller's 0.5 s timeout: up to 30 cm at 0.6 m/s.
            self.publish(0.0, 0.0)
            return

        x, y, th = self.pose

        # 1) Nearest path point, searching only a window of 150 points (1.5 m) AHEAD of the
        #    current progress. The window keeps it fast and forward-only.
        best_i, best_d = self.idx, float('inf')
        for i in range(self.idx, min(len(self.path), self.idx + 150)):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i

        # 2) Lookahead point: from the nearest point, walk forward until a point is at least
        #    L_d away from the robot, or the path runs out (then it stays pinned to the last point).
        j = self.idx
        while j < len(self.path) - 1 and math.hypot(self.path[j][0] - x, self.path[j][1] - y) < self.ld:
            j += 1
        gx, gy = self.path[j]

        # 3) World (odom) frame -> robot frame (Q2).
        #    Shift: (dx, dy) is the arrow from the robot to the point, still on the world's axes.
        #    Rotate by -theta: measure that arrow along the robot's forward and left axes.
        #    (cos(-th) = cos(th), sin(-th) = -sin(th), so these expand to the formulas in the header.)
        dx, dy = gx - x, gy - y
        xr = dx * math.cos(-th) - dy * math.sin(-th)      # ahead (+) / behind (-)
        yr = dx * math.sin(-th) + dy * math.cos(-th)      # left (+) / right (-)

        # 4) Arrived? (Q4) Only once the lookahead point is the LAST path point, and then either
        #    we're within tolerance of it, or it's now behind us (xr < 0: we overshot).
        #    The overshoot check stops it ever circling the goal forever.
        last = len(self.path) - 1
        if j == last and (math.hypot(xr, yr) < self.tol or xr < 0.0):
            self.done = True
            self.get_logger().info(f'Path complete at x={x:.3f}, y={y:.3f}')
            self.publish(0.0, 0.0)
            return

        # 5) Steering law (Q1): w = 2 * v * y_r / L^2.
        #    Use the REAL squared distance to the point, not L_d**2: near the end the point is pinned
        #    to the goal and gets closer than L_d, and L_d**2 would make the steering too weak there.
        #    Guard against dividing by ~0 if the point is right on top of the robot.
        #    Sign: point on the left (y_r > 0) -> w > 0 -> left turn, matching the ROS convention.
        dist2 = xr * xr + yr * yr
        w = 2.0 * self.v * yr / dist2 if dist2 > 1e-6 else 0.0
        self.publish(self.v, w)


def main():
    rclpy.init()                  # start ROS 2 communication for this process
    node = PathFollower()
    try:
        rclpy.spin(node)          # run callbacks (odometry + 50 Hz timer) until Ctrl+C
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()          # try_ = no error if Ctrl+C already shut ROS down


if __name__ == '__main__':
    main()
