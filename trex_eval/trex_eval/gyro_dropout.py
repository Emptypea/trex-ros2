#!/usr/bin/env python3
"""gyro_dropout: the S4 fault node (Project 2, step 9a). Fill TODO 1-4 (about 12 lines). Pattern: your gyro_bias_injector.py.

Reads the real IMU and republishes it, except for readings whose stamp falls inside one window:
    /imu_raw (sensor_msgs/Imu)  ->  drop if drop_start <= stamp < drop_start + drop_len  ->  /imu
The bag is replayed with  --remap /imu:=/imu_raw  (same trick as gyro_bias_injector).
The estimator never knows about the fault; it simply stops receiving gyro messages for drop_len s.

Lives at: ~/ros2_ws/src/trex_eval/trex_eval/gyro_dropout.py
Entry point in setup.py: 'gyro_dropout = trex_eval.gyro_dropout:main'
Run:  ros2 run trex_eval gyro_dropout --ros-args -p drop_start:=31.25 -p drop_len:=2.0
      (drop_start is a STAMP in seconds, the same clock as the bag's header stamps;
       replay_bag.sh computes it for you with dropout_times.py)
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class GyroDropout(Node):
    def __init__(self):
        super().__init__('gyro_dropout')
        # Decimal defaults make these DOUBLE parameters: always pass decimals (drop_len:=0.0, not 0).
        self.declare_parameter('drop_start', -1.0)       # s, header-stamp time; < 0 = never drop
        self.declare_parameter('drop_len', 2.0)          # s; 0.0 = pass everything (reference copy)
        self.declare_parameter('in_topic', '/imu_raw')
        self.declare_parameter('out_topic', '/imu')
        self.drop_start = self.get_parameter('drop_start').value
        self.drop_len = self.get_parameter('drop_len').value
        self.drop_end = self.drop_start + self.drop_len
        in_topic = self.get_parameter('in_topic').value
        out_topic = self.get_parameter('out_topic').value

        self.publisher = self.create_publisher(Imu, out_topic, 50)
        self.subscription = self.create_subscription(
            Imu, in_topic, self.on_imu, qos_profile_sensor_data)

        self.passed = 0
        self.dropped = 0
        self.first_drop = None   # stamp of the first dropped reading
        self.last_drop = None    # stamp of the last dropped reading
        self.reported = False    # summary logged once, at the first reading after the window
        self.get_logger().info(
            f'{in_topic} -> {out_topic}, dropping stamps in [{self.drop_start:.3f}, {self.drop_end:.3f}) s')

    def on_imu(self, msg: Imu):
        # TODO 1: the reading's stamp in seconds (float)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9

        # TODO 2: inside the window? -> count it, remember first/last stamp, and do NOT publish
        if self.drop_start <= t < self.drop_end:
            self.dropped += 1
            if self.first_drop is None:
                self.first_drop = t
            self.last_drop = t
            return  # drop it
        #   (half-open window: start included, end excluded)


        # TODO 3: first reading after the window: log how many were dropped and the real gap
        #   one INFO line, e.g. "dropped 200 readings, stamps 29.948..31.938 s; gyro back at 31.948 s"
        #   (only once: use self.reported)
        if not self.reported and t >= self.drop_end:
            self.reported = True
            if self.dropped > 0:
                self.get_logger().info(
                    f'dropped {self.dropped} readings, stamps {self.first_drop:.3f}..{self.last_drop:.3f} s; gyro back at {t:.3f} s')


        # TODO 4: pass everything else through unchanged (stamp untouched)
        self.passed += 1
        self.publisher.publish(msg)



def main():
    rclpy.init()
    node = GyroDropout()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
