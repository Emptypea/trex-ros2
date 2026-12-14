#!/usr/bin/env python3
"""gyro_bias_injector: the S3 fault node (Project 2, step 8a). Reviewed 2026-12-13: correct.

Reads the real IMU, adds a constant bias to the gyro z rate, and republishes it:
    /imu_raw (sensor_msgs/Imu)  ->  + bias on angular_velocity.z  ->  /imu
The bag is replayed with  --remap /imu:=/imu_raw  so the EKF (which listens on /imu) only ever
sees the biased gyro. The estimator never knows about the fault (faults live OUTSIDE the filter).

Lives at: ~/ros2_ws/src/trex_eval/trex_eval/gyro_bias_injector.py
Entry point in setup.py: 'gyro_bias_injector = trex_eval.gyro_bias_injector:main'
Run:  ros2 run trex_eval gyro_bias_injector --ros-args -p bias:=0.01
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class GyroBiasInjector(Node):
    def __init__(self):
        super().__init__('gyro_bias_injector')

        # Parameters. The default 0.01 makes 'bias' a DOUBLE parameter, and ROS 2 parameters keep
        # their type: -p bias:=0 (an integer) is rejected, so always write a decimal point: bias:=0.0
        self.declare_parameter('bias', 0.01)            # rad/s, added to gyro z
        self.declare_parameter('in_topic', '/imu_raw')  # where the bag's IMU arrives after the remap
        self.declare_parameter('out_topic', '/imu')     # what the EKF listens to
        self.bias = self.get_parameter('bias').value
        self.in_topic = self.get_parameter('in_topic').value
        self.out_topic = self.get_parameter('out_topic').value

        # Publisher: default (reliable) QoS, depth 50. The EKF subscribes best-effort
        # (SensorDataQoS); a reliable publisher can serve a best-effort subscriber, so they match.
        self.publisher = self.create_publisher(Imu, self.out_topic, 50)
        # Subscriber: best-effort sensor QoS. It matches both the reliable bag player and a
        # best-effort live sensor, so the same node works on bags and in the live sim.
        self.subscription = self.create_subscription(
            Imu, self.in_topic, self.on_imu, qos_profile_sensor_data)

        self.count = 0
        self.get_logger().info('waiting for IMU messages...')

    def on_imu(self, msg: Imu):
        # The fault: true rate + constant bias, on the z axis only (the only axis the EKF uses).
        # The header (stamp, frame_id) is untouched: the EKF orders and integrates by stamp,
        # so the fault must not change WHEN a reading was taken, only WHAT it says.
        # Modifying msg in place is fine here: the callback owns this message object.
        msg.angular_velocity.z += self.bias
        self.publisher.publish(msg)

        # Progress logging: once at the start (proves the remap works), then every 1000 msgs
        # (= every 10 s at 100 Hz).
        self.count += 1
        if self.count == 1:
            self.get_logger().info(f'Injecting bias of {self.bias} rad/s on topic {self.in_topic}')
            self.get_logger().info(f'Publishing to topic {self.out_topic}')
        elif self.count % 1000 == 0:
            self.get_logger().info(f'Processed {self.count} messages')


def main():
    rclpy.init()
    node = GyroBiasInjector()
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
