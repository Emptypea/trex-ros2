"""imu_stats: record N IMU samples while trex sits still, then print rate, mean and std.

Why: before a Kalman filter can weigh the gyro, it needs the gyro's noise variance R
(R = sigma^2). This node measures sigma from real data instead of trusting the config.
On the real robot you'll run the same node on the real IMU's /imu topic.

Lives in trex_eval/trex_eval/imu_stats.py.
setup.py console_scripts entry: 'imu_stats = trex_eval.imu_stats:main',
Run (sim running, robot NOT moving):
    ros2 run trex_eval imu_stats --ros-args -p use_sim_time:=true
"""
import numpy as np                                   # arrays + mean/std per column
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data       # best-effort QoS preset for sensor streams
from sensor_msgs.msg import Imu                      # standard IMU message (gyro, accel, orientation)


class ImuStats(Node):
    def __init__(self):
        super().__init__('imu_stats')
        # Parameters so the same node works on other topics / sample counts without editing code.
        self.declare_parameter('samples', 1000)          # 1000 samples = 10 s at 100 Hz
        self.declare_parameter('topic', '/imu')
        self.n_target = self.get_parameter('samples').value
        topic = self.get_parameter('topic').value

        # Plain Python lists while collecting (cheap to append), turned into numpy arrays at the end.
        self.stamps = []   # header stamp of each message, in seconds
        self.gyro = []     # [wx, wy, wz] per message, rad/s
        self.accel = []    # [ax, ay, az] per message, m/s^2
        self.frame_id = None

        # Sensor data QoS = best effort: a late sample is dropped rather than resent.
        # A best-effort subscriber also connects to a reliable publisher (like the bridge), so this always works.
        self.sub = self.create_subscription(Imu, topic, self.on_imu, qos_profile_sensor_data)
        self.get_logger().info(f'Collecting {self.n_target} samples on {topic}. Keep the robot still.')

    def on_imu(self, msg):
        # Called once per IMU message (100 times per sim second).
        if len(self.stamps) >= self.n_target:
            return                                   # already have enough; ignore extras
        self.frame_id = msg.header.frame_id          # should be imu_link (set by gz_frame_id)

        # A ROS time is two integers: whole seconds + nanoseconds. Join them into one float.
        # We use the message's own stamp (when Gazebo took the sample), not the time it arrived,
        # so the rate below is the sensor's true rate even if the laptop lags.
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.stamps.append(t)

        # One row per message: 3 gyro axes, 3 accel axes.
        self.gyro.append([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        self.accel.append([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        # msg.orientation is deliberately never read: real cheap IMUs don't provide it.

        if len(self.stamps) == self.n_target:
            self.report()
            raise SystemExit   # leaves rclpy.spin(); main() catches it and shuts down cleanly

    def report(self):
        g = np.array(self.gyro)    # shape (N, 3): rows = samples, columns = x, y, z
        a = np.array(self.accel)   # shape (N, 3)
        n = len(self.stamps)

        # N samples have N-1 gaps between them. Rate = gaps / time span.
        # (Counting N instead of N-1 is a classic off-by-one: it would read ~100.1 Hz.)
        rate = (n - 1) / (self.stamps[-1] - self.stamps[0]) if n > 1 else 0

        # axis=0 = "down the columns": one mean and one std per axis.
        # Mean = bias (should be ~0 for the gyro, since we set none). Std = noise sigma (expect ~0.002).
        g_mean, g_std = np.mean(g, axis=0), np.std(g, axis=0)
        a_mean, a_std = np.mean(a, axis=0), np.std(a, axis=0)

        log = self.get_logger().info
        log(f'frame_id: {self.frame_id}   samples: {n}   rate (from stamps): {rate:.2f} Hz')
        log(f'gyro  mean [rad/s]: {np.round(g_mean, 5)}   std: {np.round(g_std, 5)}')
        log(f'accel mean [m/s^2]: {np.round(a_mean, 4)}   std: {np.round(a_std, 4)}')

        # Is the gyro z mean consistent with zero bias?
        # Averaging N noisy samples shrinks the noise: the mean itself scatters with std sigma/sqrt(N)
        # (0.002/sqrt(1000) = 0.00006 rad/s). If |mean| < 3 of those, it's just noise, not a bias.
        # The same idea is how a real robot calibrates gyro bias: sit still, average, subtract.
        limit = 3 * g_std[2] / np.sqrt(n)
        log(f'gyro z mean within 3*sigma/sqrt(N) = {limit:.5f}? {abs(g_mean[2]) < limit}')


def main():
    rclpy.init()
    node = ImuStats()
    try:
        rclpy.spin(node)          # process callbacks until SystemExit (enough samples) or Ctrl+C
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()
    rclpy.try_shutdown()          # try_: no error if ROS is already shut down
