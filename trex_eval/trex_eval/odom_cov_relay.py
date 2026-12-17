#!/usr/bin/env python3
"""odom_cov_relay: give robot_localization the SAME measurement noise as v8.3 (Project 2, step 12).

robot_localization takes its measurement noise R from each message's covariance field.
Our wheel odometry publishes all-zero covariances (trex_diff_drive leaves them at 0), and r_l clamps a
zero variance to 1e-9 (paper exercise 8, Q2): it would then trust the wheels completely.
So this node copies the two inputs and writes v8.3's sigmas into them:
    /trex_cont/odom  ->  twist covariance: vx, vy, wz                         ->  /trex_cont/odom_cov
    /imu             ->  angular_velocity covariance z, linear_acceleration x  ->  /imu_cov
The header (stamp, frame_id) is untouched, the same way gyro_bias_injector leaves it: the filter
orders measurements by stamp, so the relay must not change WHEN a reading was taken.
Nothing else is changed. v8.3 keeps reading the original topics (its R comes from its own parameters).

Lives at: ~/ros2_ws/src/trex_eval/trex_eval/odom_cov_relay.py
Entry point in setup.py: 'odom_cov_relay = trex_eval.odom_cov_relay:main'
Run:  ros2 run trex_eval odom_cov_relay --ros-args -p use_sim_time:=true
      (replay_bag.sh starts it for you when RL=1)
Check: ros2 topic echo /trex_cont/odom_cov --once --field twist.covariance
"""
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class OdomCovRelay(Node):
    def __init__(self):
        super().__init__('odom_cov_relay')

        # Sigmas (std, not variance). Defaults = v8.3's values in ekf.hpp, so both filters get the same R.
        # Every default has a decimal point: ROS 2 parameters keep their type, so -p odom_v_std:=1 is rejected.
        self.declare_parameter('odom_v_std', 0.01)    # m/s    wheel forward speed       (ekf.hpp: odom_v_std)
        self.declare_parameter('odom_vy_std', 0.01)   # m/s    sideways speed = 0 constraint (Q3a; v8.3 has none)
        self.declare_parameter('odom_w_std', 0.02)    # rad/s  wheel yaw rate            (ekf.hpp: odom_w_std)
        self.declare_parameter('gyro_std', 0.002)     # rad/s  gyro z                    (ekf.hpp: gyro_std)
        self.declare_parameter('accel_x_std', 0.02)   # m/s^2  accel x, Gazebo noise (urdf); only ekf_rlax fuses it.
        #                                               NOT slip_accel_std 0.5: that is process noise on v, not R.
        self.odom_v_std = self.get_parameter('odom_v_std').value
        self.odom_vy_std = self.get_parameter('odom_vy_std').value
        self.odom_w_std = self.get_parameter('odom_w_std').value
        self.gyro_std = self.get_parameter('gyro_std').value
        self.accel_x_std = self.get_parameter('accel_x_std').value

        # Publishers: default reliable QoS, depth 50 (r_l's subscribers match a reliable publisher).
        # Subscribers: best-effort sensor QoS, which matches both the reliable bag player and a live sensor.
        self.odom_pub = self.create_publisher(Odometry, '/trex_cont/odom_cov', 50)
        self.imu_pub = self.create_publisher(Imu, '/imu_cov', 50)
        self.create_subscription(Odometry, '/trex_cont/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)

        self.n_odom = 0
        self.n_imu = 0
        self.started = False
        self.last_logged = 0
        self.get_logger().info('waiting for /trex_cont/odom and /imu ...')

    def on_odom(self, msg: Odometry):
        # twist.covariance: 36 = 6x6 row by row over (vx, vy, vz, wx, wy, wz). Diagonal (i, i) = index 7*i:
        # (vx, vx) = 0, (vy, vy) = 7, (wz, wz) = 35. The other 33 stay as they are (r_l only reads what it fuses).
        msg.twist.covariance[0] = self.odom_v_std ** 2
        msg.twist.covariance[7] = self.odom_vy_std ** 2
        msg.twist.covariance[35] = self.odom_w_std ** 2
        self.odom_pub.publish(msg)
        self.n_odom += 1
        self.log_progress()

    def on_imu(self, msg: Imu):
        # 3x3 row by row over (x, y, z): (z, z) = index 8, (x, x) = index 0.
        if self.n_imu == 0:   # once: what did Gazebo put there? (write the answer in your notes)
            self.get_logger().info(f'original gyro z variance from Gazebo: {msg.angular_velocity_covariance[8]}')
        msg.angular_velocity_covariance[8] = self.gyro_std ** 2
        msg.linear_acceleration_covariance[0] = self.accel_x_std ** 2   # the graded ekf_rl doesn't fuse ax
        self.imu_pub.publish(msg)
        self.n_imu += 1
        self.log_progress()

    def log_progress(self):
        # Once when BOTH topics have delivered (proves the topics and QoS match), then every 1000 odom messages
        # (= 10 s at 100 Hz). Called from both callbacks, so the 1000-check only runs on odom counts.
        if self.n_odom == 0 or self.n_imu == 0:
            return
        if not self.started:
            self.started = True
            self.get_logger().info('relaying /trex_cont/odom -> /trex_cont/odom_cov and /imu -> /imu_cov')
        elif self.n_odom % 1000 == 0 and self.n_odom != self.last_logged:   # once per 1000, not once per callback
            self.last_logged = self.n_odom
            self.get_logger().info(f'relayed {self.n_odom} odom, {self.n_imu} imu messages')


def main():
    rclpy.init()
    node = OdomCovRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():           # Ctrl+C may already have shut rclpy down
            rclpy.shutdown()


if __name__ == '__main__':
    main()
