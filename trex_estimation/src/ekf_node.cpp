// ekf_node.cpp: trex's EKF as a ROS 2 node.
//   in:  /trex_cont/odom (nav_msgs/Odometry, only its twist: v, w)   + /imu (sensor_msgs/Imu, only angular_velocity.z)
//   out: /trex_est/odom  (nav_msgs/Odometry: pose x, y, theta + twist v, w + covariances)
//        /trex_est/gyro_bias (geometry_msgs/Vector3Stamped: x = b_hat, y = its 1-sigma), step 8
// All the maths lives in the trex_ekf library (step 4). This file only does ROS plumbing:
// read messages, keep track of time, call predict/update, publish the result.
//
// v7 (step 8, S3): the filter has a 6th state, the gyro bias b (ekf.hpp). Three changes here:
//   1. The gyro reading is NEVER replaced any more. v4-v6 swapped it for 0 when ZUPT was on, which
//      throws away the one measurement of b we get at rest (paper exercise 4, Q5b).
//   2. ZUPT is now its own pseudo-measurement, ekf_->update_zupt() ("w = 0", R = zupt_std^2), applied
//      AFTER the real gyro update. b is learned through P_wb (Q4c).
//   3. The ZUPT gate compares |gyro - b_hat| (not |gyro|) with ekf_->zupt_gate(floor) =
//      max(floor, 3 sqrt(P_bb + R_gyro)): ~0.06 rad/s at start while b is unknown, ~0.006 once learned.
//      A real rotation with the wheels stopped (brake twist 0.35, S2 spin 1.38 rad/s) stays blocked.
//      ZUPT is applied only if EVERY gyro reading of the interval passed the gate.
//
// v6 (step 6d): the gyro is INTEGRATED over exactly each odometry interval (time-weighted),
// not averaged by count. Why: the odometry stamps jitter by +-1 ms and the gyro stamps sit almost
// on top of them, so an interval gets 0, 1 or 2 gyro readings by chance. v5's "sum / count"
// then gave the turn rate to the wrong time spans, and on the curve heading swung +0.68 / -0.90
// deg (step 6c). Now each reading counts for the time since the previous one, and the sliver
// after the last reading is filled with that reading, so the integral covers exactly (t_prev, t].
// Rate for the interval = integral / (t - t_prev), whatever the stamps do.
// Gyro dropout guard: no reading in the last 50 ms -> skip the gyro update (never hold a stale rate).
//
// v5 (step 6c): ONE predict per odometry interval. Gyro readings no longer move the filter in
// time: they are summed, and their AVERAGE is used together with the odometry message that
// closes the same interval. Why: in v3/v4 every gyro message made the filter predict to its own
// stamp, splitting each 10 ms odometry interval in two. That inflated the x-v correlation in P
// (~7x), and the jittery odometry speeds (0.444 / 0.400 / 0.364) then pushed x forward at every
// odometry update: +2 cm of distance over the test path (step 6b, reproduced in a Python sim).
// Order for each odometry message describing (t_prev, t]:
//   update_odom(v, w) -> update_gyro(average gyro over the interval) -> predict(t - t_prev) -> publish at t
// This also replaces the v3 trick: odometry is keyed at its OWN stamp again (the end of its interval).
//
// v4 (step 6b): zero-velocity update (ZUPT). While the wheels say the robot is still AND the
// gyro reads almost nothing, the filter gets w = 0 in place of the gyro reading. Step 6a showed
// why: standing still for 40 s, the EKF integrated the gyro's white noise into ~0.1 deg of
// heading error before the robot even moved, which 8 m of driving turned into ~2 cm of position
// error. The gyro gate keeps real rotations that happen with the wheels stopped (the ~0.44 deg
// twist when trex brakes, which only the gyro sees).
//
// v3 (step 5, 2nd fix, replaced by v5): odometry was keyed at the PREVIOUS stamp so each twist
// was used for the interval it was measured over. v5 gets the same effect by updating first and
// predicting across the interval afterwards.
//
// v2 (step 5 fix): odometry reaches this node later than the IMU (it passes through
// trex_diff_drive first), so messages arrive slightly out of stamp order. v1 dropped every
// "late" one (~20% of odometry). v2 puts every message in a queue sorted by stamp and only
// processes a message once it is older than the newest stamp seen minus queue_delay (30 ms):
// by then anything that was going to arrive late for that time has arrived. Cost: the
// estimate is published ~30 ms behind. Messages later than that are still dropped and counted.
// Lives in trex_estimation/src/ekf_node.cpp
// Run: ros2 run trex_estimation ekf_node --ros-args -p use_sim_time:=true

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/vector3_stamped.hpp"   // v7: the bias estimate
#include "sensor_msgs/msg/imu.hpp"
#include "trex_estimation/ekf.hpp"

using trex_estimation::Ekf;
using trex_estimation::EkfParams;
using namespace trex_estimation;   // kX, kY, kTheta, kV, kW, kB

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
    const auto bias_topic = declare_parameter<std::string>("bias_topic", "/trex_est/gyro_bias");   // v7
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    use_imu_ = declare_parameter<bool>("use_imu", true);   // false = odometry-only filter (ablation)

    // ZUPT (v7): while the wheels are still AND every gyro reading of the interval is inside the gate,
    // add the pseudo-measurement "w = 0" (after the real gyro update). zupt:=false turns it off.
    zupt_ = declare_parameter<bool>("zupt", true);
    zupt_still_v_ = declare_parameter<double>("zupt_still_v", 0.005);       // m/s: wheels count as still below this
    zupt_still_w_ = declare_parameter<double>("zupt_still_w", 0.005);       // rad/s
    // v7: the gate is ekf_->zupt_gate(this floor) = max(floor, 3 sqrt(P_bb + R_gyro)), applied to
    // |gyro - b_hat|. The floor is the old fixed 3 x gyro sigma (0.002).
    zupt_gyro_gate_ = declare_parameter<double>("zupt_gyro_gate", 0.006);
    // v7: how unsure we are about b at start (1 sigma, rad/s): "|b| < ~0.02" for a cheap MEMS gyro.
    bias_init_std_ = declare_parameter<double>("bias_init_std", 0.02);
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
    p.gyro_bias_rw_std = declare_parameter<double>("gyro_bias_rw_std", p.gyro_bias_rw_std);   // v7
    p.zupt_std = declare_parameter<double>("zupt_std", p.zupt_std);                           // v7
    ekf_ = std::make_unique<Ekf>(p);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, 50,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {on_odom(msg);});
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {on_imu(msg);});
    pub_ = create_publisher<nav_msgs::msg::Odometry>(output_topic, 50);
    bias_pub_ = create_publisher<geometry_msgs::msg::Vector3Stamped>(bias_topic, 50);   // v7

    RCLCPP_INFO(
      get_logger(), "EKF: %s + %s -> %s (use_imu=%s, zupt=%s)", odom_topic.c_str(), imu_topic.c_str(),
      output_topic.c_str(), use_imu_ ? "true" : "false", zupt_ ? "true" : "false");
  }

private:
  // ---------- Callbacks: only put messages in the queue ----------
  void on_odom(nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    Measurement m;
    m.is_odom = true;
    m.v = msg->twist.twist.linear.x;
    m.w = msg->twist.twist.angular.z;
    // trex_diff_drive's twist = (distance moved) / (time) over the interval that ENDS at this
    // stamp. v5 keys it at that end stamp: when it is processed, the filter is still at the
    // previous odometry time, so it can update with this interval's speeds and THEN predict
    // across the interval (see process()). Sum of v * dt = the wheels' distance, jitter or not.
    m.stamp = msg->header.stamp;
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

  // ---------- One measurement, in stamp order (v5: gyro = store, odometry = update + predict) ----------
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
      // TODO 6: P0(kB, kB) from bias_init_std_   (b itself starts at 0: x0 is all zeros)
      P0(kB, kB) = bias_init_std_ * bias_init_std_;
      ekf_->init(x0, P0);
      last_time_ = t;
      gyro_covered_ = t;   // v6: the gyro integral starts here (same clock type as the stamps)
      gyro_last_t_ = t;
      initialized_ = true;
      publish(m.stamp);
      return;
    }

    // Anything older than the filter's time can't be used (the 30 ms queue should prevent this).
    if (t < last_time_) {
      ++dropped_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "dropped %d out-of-order messages so far", dropped_);
      return;
    }

    if (!m.is_odom) {
      // v5/v6: a gyro reading does NOT move the filter in time. It is added to the interval's
      // integral, used at the next odometry message (which closes the same interval).
      // v7: the RAW reading goes in (never replaced by 0: at rest it is our measurement of b).
      const double w = m.w;
      // v7: remember the interval's largest deviation from the bias estimate, for the ZUPT gate.
      // TODO 5: gyro_max_dev_ = the larger of itself and |w - b_hat|   (b_hat = ekf_->bias())
      gyro_max_dev_ = std::max(gyro_max_dev_, std::abs(w - ekf_->bias()));
      // v6: this reading stands for the time since the integral's end (gyro_covered_) up to its
      // own stamp: add rate x time, then move the end up to this stamp.
      if (t > gyro_covered_) {
        gyro_int_ += w * (t - gyro_covered_).seconds();
        gyro_covered_ = t;
      }
      gyro_last_w_ = w;
      gyro_last_t_ = t;
      have_gyro_ = true;
      return;
    }

    // Odometry for the interval (last_time_, t]: the filter is still at last_time_.
    // v7: were the wheels still over THIS interval? (Odometry is the judge: ~1e-11 at rest.)
    const bool still = std::abs(m.v) < zupt_still_v_ && std::abs(m.w) < zupt_still_w_;
    // 1. Correct the RATES with what was measured over this interval: wheels, then the gyro.
    ekf_->update_odom(m.v, m.w);
    const double dt = (t - last_time_).seconds();
    // Dropout guard: only use the gyro if a reading arrived in the last 50 ms.
    const bool gyro_fresh = have_gyro_ && (t - gyro_last_t_).seconds() < 0.05;
    if (gyro_fresh && dt > 0.0) {
      // The last reading came before t: let it also stand for the sliver up to t, so the
      // integral covers exactly (last_time_, t].
      if (t > gyro_covered_) {
        gyro_int_ += gyro_last_w_ * (t - gyro_covered_).seconds();
      }
      // Average rate over exactly this interval. R stays gyro_std^2 (~1 reading per 10 ms).
      const double w_avg = gyro_int_ / dt;
      // v7.1: gate on the value the filter is actually GIVEN (a window with no new reading reuses the last one)
      gyro_max_dev_ = std::max({gyro_max_dev_, std::abs(gyro_last_w_ - ekf_->bias()), std::abs(w_avg - ekf_->bias())});
      ekf_->update_gyro(w_avg);   // v7: H = [0 0 0 0 1 1] inside: the gyro sees w + b
      // v7 ZUPT: wheels still AND no reading of this interval looked like a real rotation.
      // (gyro_max_dev_ used b_hat as it was when each reading arrived; the gate uses P_bb after the
      // gyro update. Both change slowly, so the order hardly matters; the unit tests use this order.)
      // TODO 7: if ZUPT is on (zupt_), the wheels are still, and gyro_max_dev_ is below
      //   ekf_->zupt_gate(zupt_gyro_gate_): call ekf_->update_zupt() and count it in zupt_count_.
      if (zupt_ && still && gyro_max_dev_ < ekf_->zupt_gate(zupt_gyro_gate_)) {
        ekf_->update_zupt();
        ++zupt_count_;
      }
    }
    gyro_int_ = 0.0;      // the next interval's integral starts at t
    gyro_covered_ = t;
    // TODO 8: reset gyro_max_dev_ for the next interval
    gyro_max_dev_ = 0.0;

    if (still != wheels_still_) {   // log only when it changes, so we can see ZUPT switch on/off
      RCLCPP_INFO(
        get_logger(), "wheels %s at t=%.2f, b_hat=%.5f (1-sigma %.1e) rad/s, %d ZUPTs so far",
        still ? "STILL (ZUPT armed)" : "MOVING", t.seconds(), ekf_->bias(),
        std::sqrt(ekf_->covariance()(kB, kB)), zupt_count_);
    }
    wheels_still_ = still;

    // 2. Move the pose across the interval with those corrected rates. ONE predict per interval.
    ekf_->predict(dt);   // dt == 0 -> predict does nothing
    last_time_ = t;
    publish(m.stamp);   // the pose at the END of the interval, stamped t (100 Hz)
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

    // v7: the bias estimate, same stamp. x = b_hat, y = 1-sigma (sqrt P_bb), z unused.
    geometry_msgs::msg::Vector3Stamped b;
    b.header.stamp = stamp;
    b.header.frame_id = "imu_link";
    // TODO 9: b.vector.x = the bias estimate, b.vector.y = its 1-sigma (sqrt of P's bias diagonal)
    b.vector.x = ekf_->bias();
    b.vector.y = std::sqrt(ekf_->covariance()(kB, kB));
    b.vector.z = 0.0;
    bias_pub_->publish(b);
  }

  std::unique_ptr<Ekf> ekf_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_;
  rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr bias_pub_;   // v7
  std::string odom_frame_;
  std::string base_frame_;
  bool use_imu_{true};
  bool zupt_{true};                 // v4: zero-velocity update on/off
  double zupt_still_v_{0.005};      // m/s: wheels still below this...
  double zupt_still_w_{0.005};      // rad/s: ...and this
  double zupt_gyro_gate_{0.006};    // rad/s: v7 = the FLOOR of the gate (see zupt_gate)
  double bias_init_std_{0.02};      // v7: start sigma of b (rad/s)
  double gyro_max_dev_{0.0};        // v7: largest |gyro - b_hat| in the current interval
  int zupt_count_{0};               // v7: how many ZUPTs applied (logged)
  bool wheels_still_{false};        // set by every odometry message, used by gyro messages
  double gyro_int_{0.0};            // v6: integral of the (gated) gyro rate since last_time_, in rad
  rclcpp::Time gyro_covered_;       // the integral covers up to this time
  rclcpp::Time gyro_last_t_;        // stamp of the newest gyro reading
  double gyro_last_w_{0.0};         // newest (gated) gyro reading, rad/s
  bool have_gyro_{false};           // any gyro reading seen yet
  bool initialized_{false};
  rclcpp::Time last_time_;
  int dropped_{0};
  std::multimap<int64_t, Measurement> queue_;   // waiting messages, sorted by stamp (ns)
  int64_t newest_ns_{0};                        // newest stamp seen so far (ns)
  int64_t delay_ns_{0};                         // queue_delay in ns
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<EkfNode>());
  rclcpp::shutdown();
  return 0;
}
