// ekf_node.cpp: trex's EKF as a ROS 2 node.
//   in:  /trex_cont/odom (nav_msgs/Odometry, only its twist: v, w)   + /imu (sensor_msgs/Imu, only angular_velocity.z)
//   out: /trex_est/odom  (nav_msgs/Odometry: pose x, y, theta + twist v, w + covariances)
// All the maths lives in the trex_ekf library (step 4). This file only does ROS plumbing:
// read messages, keep track of time, call predict/update, publish the result.
//
// v4 (step 6b): zero-velocity update (ZUPT). While the wheels say the robot is still AND the
// gyro reads almost nothing, the filter gets w = 0 in place of the gyro reading. Step 6a showed
// why: standing still for 40 s, the EKF integrated the gyro's white noise into ~0.1 deg of
// heading error before the robot even moved, which 8 m of driving turned into ~2 cm of position
// error. The gyro gate keeps real rotations that happen with the wheels stopped (the ~0.44 deg
// twist when trex brakes, which only the gyro sees).
//
// v3 (step 5, 2nd fix): each odometry twist is applied to the interval it was measured over
// (see on_odom). Without it, jittery stamps made the filter overcount distance.
//
// v2 (step 5 fix): odometry reaches this node later than the IMU (it passes through
// trex_diff_drive first), so messages arrive slightly out of stamp order. v1 dropped every
// "late" one (~20% of odometry). v2 puts every message in a queue sorted by stamp and only
// processes a message once it is older than the newest stamp seen minus queue_delay (30 ms):
// by then anything that was going to arrive late for that time has arrived. Cost: the
// estimate is published ~30 ms behind. Messages later than that are still dropped and counted.
// Lives in trex_estimation/src/ekf_node.cpp
// Run: ros2 run trex_estimation ekf_node --ros-args -p use_sim_time:=true

#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "trex_estimation/ekf.hpp"

using trex_estimation::Ekf;
using trex_estimation::EkfParams;
using namespace trex_estimation;   // kX, kY, kTheta, kV, kW

// One sensor reading waiting in the queue.
struct Measurement
{
  bool is_odom{false};   // true: odometry [v, w]; false: gyro [w]
  double v{0.0};
  double w{0.0};
  builtin_interfaces::msg::Time stamp;
};

class EkfNode : public rclcpp::Node
{
public:
  EkfNode()
  : Node("trex_ekf")
  {
    // Topics and frames as parameters: the real robot can use other names without a rebuild.
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/trex_cont/odom");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/imu");
    const auto output_topic = declare_parameter<std::string>("output_topic", "/trex_est/odom");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    use_imu_ = declare_parameter<bool>("use_imu", true);   // false = odometry-only filter (ablation)

    // ZUPT (v4): while the wheels are still AND the gyro reads ~0, feed the filter w = 0 (not the noisy gyro).
    // zupt:=false gives the plain v3 behaviour, for comparison on the same bag.
    zupt_ = declare_parameter<bool>("zupt", true);
    zupt_still_v_ = declare_parameter<double>("zupt_still_v", 0.005);       // m/s: wheels count as still below this
    zupt_still_w_ = declare_parameter<double>("zupt_still_w", 0.005);       // rad/s
    // 3 x gyro sigma (0.002): pure noise is inside this 99.7 % of the time; a real rotation
    // (the brake twist peaks at ~0.35 rad/s) is far outside, so it still reaches the filter.
    zupt_gyro_gate_ = declare_parameter<double>("zupt_gyro_gate", 0.006);
    // How long to hold messages before processing, so late ones can be sorted in (seconds).
    const double delay = declare_parameter<double>("queue_delay", 0.03);
    delay_ns_ = static_cast<int64_t>(delay * 1e9);

    // Filter tuning, defaults from EkfParams (ekf.hpp).
    EkfParams p;
    p.accel_std = declare_parameter<double>("accel_std", p.accel_std);
    p.ang_accel_std = declare_parameter<double>("ang_accel_std", p.ang_accel_std);
    p.odom_v_std = declare_parameter<double>("odom_v_std", p.odom_v_std);
    p.odom_w_std = declare_parameter<double>("odom_w_std", p.odom_w_std);
    p.gyro_std = declare_parameter<double>("gyro_std", p.gyro_std);
    ekf_ = std::make_unique<Ekf>(p);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, 50,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {on_odom(msg);});
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {on_imu(msg);});
    pub_ = create_publisher<nav_msgs::msg::Odometry>(output_topic, 50);

    RCLCPP_INFO(
      get_logger(), "EKF: %s + %s -> %s (use_imu=%s, zupt=%s)", odom_topic.c_str(), imu_topic.c_str(),
      output_topic.c_str(), use_imu_ ? "true" : "false", zupt_ ? "true" : "false");
  }

private:
  // Bring the filter forward to time t. Returns false if the message is OLDER than the
  // filter's current time (messages from two topics can arrive slightly out of order):
  // such a message is dropped and counted, rather than running time backwards.
  bool advance_to(const rclcpp::Time & t)
  {
    const double dt = (t - last_time_).seconds();
    if (dt < 0.0) {
      ++dropped_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "dropped %d out-of-order messages so far", dropped_);
      return false;
    }
    ekf_->predict(dt);   // dt == 0 (same stamp as the last message): predict does nothing
    last_time_ = t;
    return true;
  }

  // ---------- Callbacks: only put messages in the queue ----------
  void on_odom(nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    Measurement m;
    m.is_odom = true;
    m.v = msg->twist.twist.linear.x;
    m.w = msg->twist.twist.angular.z;
    // v3: trex_diff_drive's twist is (distance moved) / (time) over the interval that ENDS at
    // this stamp. Key it at the interval's START (the previous odometry stamp), so the filter
    // uses this v for exactly the interval it describes. Then sum(v * dt) = the wheels' distance,
    // however much the stamps jitter (they do: 9 / 10 / 11 ms, giving v = 0.444 / 0.400 / 0.364).
    // v2 used it for the NEXT interval instead, which overcounted distance by ~0.5 %.
    // The very first message has no previous stamp: it keeps its own (it only starts the filter).
    m.stamp = have_prev_odom_ ? prev_odom_stamp_ : msg->header.stamp;
    prev_odom_stamp_ = msg->header.stamp;
    have_prev_odom_ = true;
    enqueue(m);
  }

  void on_imu(sensor_msgs::msg::Imu::ConstSharedPtr msg)
  {
    if (!use_imu_) {
      return;
    }
    // Only the yaw rate. The IMU is mounted with rpy = 0, so its z axis IS the robot's z.
    // (A tilted IMU on the real robot would need its reading rotated first.)
    Measurement m;
    m.is_odom = false;
    m.w = msg->angular_velocity.z;
    m.stamp = msg->header.stamp;
    enqueue(m);
  }

  // ---------- The queue ----------
  // multimap = a container kept sorted by key; "multi" = two messages may share a stamp.
  // Key = stamp in nanoseconds (an integer, so sorting is exact).
  void enqueue(const Measurement & m)
  {
    const int64_t t_ns = rclcpp::Time(m.stamp).nanoseconds();
    queue_.emplace(t_ns, m);
    if (t_ns > newest_ns_) {
      newest_ns_ = t_ns;
    }
    // Process, oldest first, everything that is at least delay_ns_ older than the newest stamp.
    while (!queue_.empty() && queue_.begin()->first <= newest_ns_ - delay_ns_) {
      const Measurement next = queue_.begin()->second;
      queue_.erase(queue_.begin());
      process(next);
    }
  }

  // ---------- One measurement, in stamp order: predict to its time, then update ----------
  void process(const Measurement & m)
  {
    const rclcpp::Time t(m.stamp);

    // First odometry message: start the filter here, at the odom origin (where trex_cont/odom
    // starts too), with the measured speeds. Pose known almost exactly, speeds less so.
    // Gyro messages before that are skipped (nothing to update yet).
    if (!initialized_) {
      if (!m.is_odom) {
        return;
      }
      Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
      x0(kV) = m.v;
      x0(kW) = m.w;
      Eigen::MatrixXd P0 = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
      P0(kX, kX) = 1e-6;
      P0(kY, kY) = 1e-6;
      P0(kTheta, kTheta) = 1e-6;
      P0(kV, kV) = 1e-2;
      P0(kW, kW) = 1e-2;
      ekf_->init(x0, P0);
      last_time_ = t;
      initialized_ = true;
      publish(m.stamp);
      return;
    }

    if (!advance_to(t)) {
      return;   // later than even the queue could wait for: dropped and counted
    }
    if (m.is_odom) {
      ekf_->update_odom(m.v, m.w);
      // ZUPT, part 1: do the wheels say "standing still"? Odometry is the judge because at rest
      // its twist is exactly ~0 (no wheel motion = no distance), while the gyro is noisy.
      const bool still = std::abs(m.v) < zupt_still_v_ && std::abs(m.w) < zupt_still_w_;
      if (still != wheels_still_) {   // log only when it changes, so we can see ZUPT switch on/off
        RCLCPP_INFO(
          get_logger(), "wheels %s at t=%.2f", still ? "STILL (ZUPT armed)" : "MOVING", t.seconds());
      }
      wheels_still_ = still;
      publish(m.stamp);   // one output per odometry message (100 Hz)
    } else {
      // ZUPT, part 2: wheels still AND gyro inside the noise gate -> the true rate is 0, so give
      // the filter exactly 0 (same R as the gyro). Outside the gate, the gyro is seeing a real
      // rotation the wheels can't (e.g. the chassis twisting as it brakes): keep the reading.
      double w = m.w;
      if (zupt_ && wheels_still_ && std::abs(w) < zupt_gyro_gate_) {
        w = 0.0;
      }
      ekf_->update_gyro(w);
    }
  }

  void publish(const builtin_interfaces::msg::Time & stamp)
  {
    const Eigen::VectorXd & x = ekf_->state();
    const Eigen::MatrixXd & P = ekf_->covariance();

    nav_msgs::msg::Odometry out;
    out.header.stamp = stamp;
    out.header.frame_id = odom_frame_;    // pose is expressed in odom
    out.child_frame_id = base_frame_;     // twist is expressed in the robot frame

    out.pose.pose.position.x = x(kX);
    out.pose.pose.position.y = x(kY);
    // Yaw-only quaternion (rotation about z by theta): (0, 0, sin(theta/2), cos(theta/2))
    out.pose.pose.orientation.z = std::sin(x(kTheta) / 2.0);
    out.pose.pose.orientation.w = std::cos(x(kTheta) / 2.0);

    // ROS covariance = 6x6 over (x, y, z, roll, pitch, yaw), flattened row by row into 36 numbers:
    // entry (row, col) sits at index row * 6 + col.  x = 0, y = 1, yaw = 5.
    out.pose.covariance[0] = P(kX, kX);           // (0,0)
    out.pose.covariance[1] = P(kX, kY);           // (0,1)
    out.pose.covariance[5] = P(kX, kTheta);       // (0,5)
    out.pose.covariance[6] = P(kY, kX);           // (1,0)
    out.pose.covariance[7] = P(kY, kY);           // (1,1)
    out.pose.covariance[11] = P(kY, kTheta);      // (1,5)
    out.pose.covariance[30] = P(kTheta, kX);      // (5,0)
    out.pose.covariance[31] = P(kTheta, kY);      // (5,1)
    out.pose.covariance[35] = P(kTheta, kTheta);  // (5,5)

    out.twist.twist.linear.x = x(kV);
    out.twist.twist.angular.z = x(kW);
    // Twist covariance, same layout over (vx, vy, vz, wx, wy, wz): vx = 0, wz = 5.
    out.twist.covariance[0] = P(kV, kV);
    out.twist.covariance[5] = P(kV, kW);
    out.twist.covariance[30] = P(kW, kV);
    out.twist.covariance[35] = P(kW, kW);

    pub_->publish(out);
  }

  std::unique_ptr<Ekf> ekf_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_;
  std::string odom_frame_;
  std::string base_frame_;
  bool use_imu_{true};
  bool zupt_{true};                 // v4: zero-velocity update on/off
  double zupt_still_v_{0.005};      // m/s: wheels still below this...
  double zupt_still_w_{0.005};      // rad/s: ...and this
  double zupt_gyro_gate_{0.006};    // rad/s: only replace gyro readings smaller than this
  bool wheels_still_{false};        // set by every odometry message, used by gyro messages
  bool initialized_{false};
  rclcpp::Time last_time_;
  int dropped_{0};
  std::multimap<int64_t, Measurement> queue_;   // waiting messages, sorted by stamp (ns)
  int64_t newest_ns_{0};                        // newest stamp seen so far (ns)
  int64_t delay_ns_{0};                         // queue_delay in ns
  builtin_interfaces::msg::Time prev_odom_stamp_;   // v3: stamp of the previous odometry message
  bool have_prev_odom_{false};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<EkfNode>());
  rclcpp::shutdown();
  return 0;
}
