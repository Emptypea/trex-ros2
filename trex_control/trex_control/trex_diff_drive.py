"""trex_diff_drive: trex's own differential-drive controller (Project 1, step 7).

WHAT IT DOES (two independent halves)
  1. COMMAND half  (step 7a):  /trex_cont/cmd_vel (v, w)  ->  wheel speeds  ->  /wheel_vel_cont/commands
  2. ODOMETRY half (step 7b):  /joint_states (wheel angles) ->  pose (x, y, theta)  ->  /trex_cont/odom + TF

WHERE IT SITS
  path follower / teleop --TwistStamped--> [this node] --[left, right] rad/s--> wheel_vel_cont (ros2_control)
                                                                                   |
  Gazebo wheels <------------------------------------------------------------------+
  Gazebo wheels --> joint_state_broadcaster --/joint_states--> [this node] --> /trex_cont/odom, TF odom->base_footprint

  wheel_vel_cont does NO math: it passes wheel speeds to the joints. All the robotics is here.
  It replaces the stock diff_cont, which does the same job in C++ inside the controller manager.

RUN
  ros2 launch trex_description sim.launch.py controller:=wheel_vel_cont
  ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true
  (use_sim_time matters: without it the timeout and timestamps use wall-clock time, not Gazebo's.)

KEY FORMULAS (r = wheel radius 0.05 m, L = wheel separation 0.30 m)
  Inverse kinematics (robot -> wheels):  w_left  = (v - w*L/2) / r      w_right = (v + w*L/2) / r
  Forward kinematics (wheels -> robot):  ds = (ds_left + ds_right) / 2  dtheta = (ds_right - ds_left) / L
  Rolling without slip:                  distance rolled = r * angle turned
"""

import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped        # velocity command; Jazzy's diff_cont uses the same type
from geometry_msgs.msg import TransformStamped    # one TF transform (parent frame -> child frame)
from std_msgs.msg import Float64MultiArray        # a plain list of numbers: what wheel_vel_cont expects
from sensor_msgs.msg import JointState            # name / position / velocity / effort for every joint
from nav_msgs.msg import Odometry                 # standard pose + velocity estimate message
from tf2_ros import TransformBroadcaster          # publishes transforms on /tf


class TrexDiffDrive(Node):
    def __init__(self):
        super().__init__('trex_diff_drive')

        # ---------------- Parameters ----------------
        # Robot geometry. MUST match the URDF (and diff_cont's YAML), or both halves go wrong:
        # wrong r -> distances off on straights; wrong L -> heading off when turning.
        # Override at run time with:  --ros-args -p wheel_separation:=0.31
        self.declare_parameter('wheel_radius', 0.05)       # m
        self.declare_parameter('wheel_separation', 0.3)    # m, wheel centre to wheel centre
        self.declare_parameter('cmd_timeout', 0.5)         # s: stop if commands stop arriving
        self.r = self.get_parameter('wheel_radius').value
        self.L = self.get_parameter('wheel_separation').value
        self.timeout = self.get_parameter('cmd_timeout').value

        # ---------------- Command half: state ----------------
        # Latest velocity command, and when it arrived (for the safety timeout).
        self.v = 0.0          # forward speed, m/s
        self.w = 0.0          # turn rate (omega), rad/s, positive = turn left. NOT the quaternion w.
        self.last_cmd_time = self.get_clock().now()

        # Input: velocity commands from the path follower or teleop.
        self.create_subscription(TwistStamped, '/trex_cont/cmd_vel', self.cmd_callback, 10)

        # Output: [left, right] wheel speeds in rad/s. The topic is always /<controller name>/commands.
        self.wheel_pub = self.create_publisher(Float64MultiArray, '/wheel_vel_cont/commands', 10)

        # The control loop runs on a fixed 50 Hz timer (0.02 s), NOT inside cmd_callback.
        # Why: commands may arrive irregularly or stop. The timer keeps publishing either way,
        # which is what lets the timeout below actually stop the robot.
        self.create_timer(0.02, self.control_loop)

        # ---------------- Odometry half: state ----------------
        # Pose estimate in the 'odom' frame. Starts at the origin, facing +x.
        self.x = 0.0          # m
        self.y = 0.0          # m
        self.theta = 0.0      # heading, rad (a plain angle; converted to a quaternion only when publishing)

        # The previous /joint_states reading. Odometry works on CHANGES, so we need the last one.
        self.prev_left = None     # wheel angle, rad
        self.prev_right = None
        self.prev_stamp = None    # its timestamp, only used to compute speeds for the twist

        # Input: wheel angles from joint_state_broadcaster (about 100 Hz, the controller manager rate).
        self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)

        # Outputs: the odometry message, and the same pose as a TF so RViz/Nav2 can use it.
        self.odom_pub = self.create_publisher(Odometry, '/trex_cont/odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

    # =====================================================================
    # COMMAND HALF:  (v, w)  ->  wheel speeds
    # =====================================================================

    def cmd_callback(self, msg):
        """Store the newest command. No math here; control_loop does it at a steady rate."""
        # TwistStamped = header + twist. The speeds live in msg.twist.
        # A diff-drive robot can only use linear.x (forward) and angular.z (turn about vertical).
        # Everything else (sideways, roll, pitch) is physically impossible for it, so it's ignored.
        self.v = msg.twist.linear.x
        self.w = msg.twist.angular.z
        self.last_cmd_time = self.get_clock().now()

    def control_loop(self):
        """Every 0.02 s: turn the latest command into wheel speeds and publish them."""
        # Safety: if the sender crashed or stopped, don't keep driving on the last command.
        age = (self.get_clock().now() - self.last_cmd_time).nanoseconds * 1e-9   # ns -> s
        if age > self.timeout:
            v, w = 0.0, 0.0
        else:
            v, w = self.v, self.w

        # Speed limits, identical to diff_cont's YAML so the comparison between the two is fair.
        # max(lo, min(hi, x)) clamps x into [lo, hi].
        v = max(-0.7, min(0.7, v))      # m/s
        w = max(-2.0, min(2.0, w))      # rad/s

        # Inverse kinematics (question b):
        #   each wheel's ground speed = centre speed -/+ (turn rate x half the separation),
        #   then divide by r to go from m/s at the rim to rad/s at the axle.
        # Check: spin in place (v=0, w=1) -> [-3, +3] rad/s. Straight (v=0.5, w=0) -> [10, 10].
        w_left = (v - self.L * w / 2) / self.r
        w_right = (v + self.L * w / 2) / self.r

        msg = Float64MultiArray()
        msg.data = [w_left, w_right]    # ORDER must match the 'joints' list of wheel_vel_cont in controllers.yaml
        self.wheel_pub.publish(msg)

    # =====================================================================
    # ODOMETRY HALF:  wheel angles  ->  pose (dead reckoning)
    # =====================================================================

    def joint_callback(self, msg):
        """On every /joint_states message, add the tiny motion since the last one to the pose."""
        # /joint_states holds parallel lists: msg.name[i] goes with msg.position[i].
        # The order is NOT guaranteed, so find each wheel by name rather than assuming 0 and 1.
        try:
            i_left = msg.name.index('left_wheel_joint')
            i_right = msg.name.index('right_wheel_joint')
        except ValueError:
            return      # a message without both wheels: skip it

        # TOTAL angle each wheel has turned since startup (rad). For a continuous joint this
        # just keeps growing (it does not wrap at 2*pi), which is exactly what we want.
        left = msg.position[i_left]
        right = msg.position[i_right]
        stamp = rclpy.time.Time.from_msg(msg.header.stamp)   # message time (sim time) as an rclpy Time

        # First message: nothing to compare against yet. Remember it and wait for the next one.
        if self.prev_left is None:
            self.prev_left, self.prev_right, self.prev_stamp = left, right, stamp
            return

        # Step 2: angle change -> distance rolled (rolling without slip: distance = r * angle).
        # Using POSITION changes (not velocities) means the pose update needs no dt at all,
        # so late or uneven messages don't add error.
        ds_left = self.r * (left - self.prev_left)       # m
        ds_right = self.r * (right - self.prev_right)    # m

        # Step 3: forward kinematics (question a), with distances instead of speeds.
        ds = (ds_left + ds_right) / 2                    # centre moved the AVERAGE of the two wheels
        dtheta = (ds_right - ds_left) / self.L           # turning comes from the DIFFERENCE
                                                         # (right further than left -> turned left -> positive)

        # Step 4: robot-frame motion -> odom-frame position.
        # The robot moved ds "forward", and forward points along its heading. Split with cos/sin.
        # MIDPOINT heading: the robot was curving during this step, so the average heading over
        # the step (old + half the change) is more accurate than the old heading (plain Euler).
        mid = self.theta + dtheta / 2
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.theta += dtheta      # not wrapped to (-pi, pi]: fine, the quaternion handles any angle

        # Speeds for the twist part of the message: distance / time.
        # Guard: two messages with the same stamp would mean division by zero.
        dt = (stamp - self.prev_stamp).nanoseconds * 1e-9
        v = ds / dt if dt > 0 else 0.0
        w = dtheta / dt if dt > 0 else 0.0

        # This reading becomes "previous" for the next message.
        self.prev_left, self.prev_right, self.prev_stamp = left, right, stamp

        # Use the joint_states timestamp (not "now"), so the pose is stamped with the moment
        # the wheel angles were actually measured.
        self.publish_odom(msg.header.stamp, v, w)

    def publish_odom(self, stamp, v, w):
        """Publish the pose as an Odometry message and as the TF odom -> base_footprint."""
        # Heading -> quaternion. ROS messages store orientation as a quaternion (x, y, z, w)
        # because it can describe ANY 3D rotation. For rotation by angle a about an axis:
        #   (x, y, z) = axis * sin(a/2),   w = cos(a/2)
        # trex only turns about z, so x = y = 0, and (qw, qz) is a point on a unit circle at theta/2.
        # You need BOTH: qz alone can't tell +90 deg (qw=+0.707) from 270 deg (qw=-0.707).
        # Checks: theta=0 -> (qz, qw) = (0, 1);  theta=pi -> (1, 0).
        # Always set both: the length must be 1 (qz^2 + qw^2 = 1), or TF/RViz complain.
        qz = math.sin(self.theta / 2)
        qw = math.cos(self.theta / 2)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'              # world-fixed frame: where the robot started
        odom.child_frame_id = 'base_footprint'     # robot frame (the root of the URDF tree)

        # POSE: where the robot is, expressed in the odom frame.
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        # TWIST: how fast it moves, expressed in the ROBOT (child) frame.
        # In its own frame a diff-drive only moves forward and turns, so only linear.x and angular.z.
        odom.twist.twist.linear.x = v
        odom.twist.twist.angular.z = w

        # (Covariances are left at zero. Project 2's EKF will need them filled in to know how
        #  much to trust this odometry.)
        self.odom_pub.publish(odom)

        # TF: the same pose as a transform, so every other node can ask "where is base_footprint
        # in odom?". Only ONE node may publish odom -> base_footprint: here that's us, because
        # diff_cont isn't running when the sim is launched with controller:=wheel_vel_cont.
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = odom.header.frame_id   # parent: odom
        t.child_frame_id = odom.child_frame_id     # child: base_footprint
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(t)


def main():
    rclpy.init()                 # start ROS 2 communication for this process
    node = TrexDiffDrive()
    rclpy.spin(node)             # wait for callbacks (subscriptions + timer) until Ctrl+C
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
