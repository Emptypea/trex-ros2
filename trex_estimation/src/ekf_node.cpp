// ekf_node.cpp: trex's EKF as a ROS 2 node.
//   in:  /trex_cont/odom (nav_msgs/Odometry, only its twist: v, w)   + /imu (sensor_msgs/Imu: angular_velocity.z,
//        and since v8 linear_acceleration.x)
//   out: /trex_est/odom  (nav_msgs/Odometry: pose x, y, theta + twist v, w + covariances)
//        /trex_est/gyro_bias (geometry_msgs/Vector3Stamped: x = b_hat, y = its 1-sigma), step 8
// All the maths lives in the trex_ekf library (step 4). This file only does ROS plumbing:
// read messages, keep track of time, call predict/update, publish the result.
//
// Step 13 (UKF): parameter filter:=ekf (default, = v8.3) or filter:=ukf. The UKF (ukf.hpp) inherits everything from
// the EKF and replaces only predict, so the SAME node logic (queue, slip detector, ZUPT, publish) runs for both.
// Changes: N1 includes/usings, N2 the filter choice in the constructor, N3 the ukf_ view + the fallback log line.
//
// v8 (step 10, S2b): SLIP DETECTOR + accelerometer while slipping. Same 6 states as v7.
//   1. Each odometry interval, compare the gyro's turn rate (minus b_hat) with the wheels' w.
//      slip_check (2026-12-14): normal driving differs by <= 0.10 rad/s, the split-ice spin by 1.40,
//      so |gyro - b_hat - w_wheels| > slip_gate (0.15) means "a wheel is slipping".
//   2. While slipping, the wheel twist is SKIPPED, both v and w: one slipping wheel corrupts both
//      (paper exercise 6, Q1c and Q5d). The gyro still updates w as always.
//   3. While slipping, v is moved by the forward accelerometer: predict_accel(dt, a_avg), where a_avg is
//      the time-weighted mean of a_x over exactly the interval (same bookkeeping as the v6 gyro integral).
//      Outside slips the accelerometer is ignored: integrating it all the time drifts (Q3).
//   4. A slip is HELD for slip_hold (0.05 s) after the last interval that tripped the gate. Why: at the stop the
//      body's turn rate swings from +0.27 through 0 to -1.38 rad/s within ~20 ms, while the wheels jump to w = 0.
//      In the one interval where the gyro passes through ~0, gyro and wheels agree by accident, and an accepted
//      "v = 0" would wipe out the 0.2-0.3 m/s the body still has. The hold bridges that hole. slip_hold:=0.0 shows it.
//   5. v8.1 (2026-12-14, found on split_1): a slip ALSO starts when the wheel speed jumps by more than
//      wheel_jump_gate (0.15 m/s) in one interval. 0.15 m/s in 10 ms is 15 m/s^2, more than friction can do
//      (mu g = 9.8 with mu = 1), so the body cannot have done it: the wheels locked or spun. The stamp jitter
//      only reaches ~0.08. Why: on split_1 the wheels stopped in the very interval where the gyro crossed 0
//      (+0.27 -> -1.38), so the gyro test tripped 20 ms late and "v = 0" was accepted twice. v_hat fell to 0
//      while the body still moved at 0.35 m/s, and the filter slid BACKWARDS to a 20 cm error.
//   7. v8.3 (2026-12-14, user decision): slip_hold default 0. Ablation on split_1: 0.86 cm vs 4.85 with 0.05 s.
//      Chosen AFTER seeing results; v8.2 (hold 0.05) results are reported too.
//   6. v8.2 (2026-12-14, split_1 again): when a slip STARTS, anchor v to the wheels' AVERAGE speed over the last
//      5 accepted intervals (distance / time, jitter-free) with update_speed(). Why: the filter's v follows each
//      jittery wheel sample (odom_v_std 0.01 vs real +-0.04 jitter), and split_1's slip began right after a 0.444
//      sample. The accel integration carried that +0.044 m/s for the whole 0.78 s slide: +4 cm of overcount.
//   The order "odom update, then gyro update" became "decide slip, odom update (if no slip), gyro update".
//   Both updates are linear, so for intervals without slip the result is the same as v7.1 (Kalman updates
//   with independent noise commute), up to rounding. slip_detect:=false turns v8 back into v7.1.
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
#include <deque>
#include <utility>
#include <map>
#include <memory>
#include <stdexcept>   // N1a, step 13: std::invalid_argument for a bad filter name
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/vector3_stamped.hpp"   // v7: the bias estimate
#include "sensor_msgs/msg/imu.hpp"
#include "trex_estimation/ekf.hpp"
#include "trex_estimation/ukf.hpp"   // N1a, step 13: the Ukf class

using trex_estimation::Ekf;
using trex_estimation::EkfParams;
using trex_estimation::Ukf;          // N1b, step 13: so the code can say Ukf instead of trex_estimation::Ukf
using trex_estimation::UkfParams;    // N1b
using namespace trex_estimation;   // kX, kY, kTheta, kV, kW, kB

// One sensor reading waiting in the queue.
struct Measurement
{
  bool is_odom{false};   // true: odometry [v, w]; false: gyro [w]
  double v{0.0};
  double w{0.0};
  double ax{0.0};        // v8: forward acceleration (gyro messages only), m/s^2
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
    // v8 slip detector: |gyro - b_hat - w_wheels| above this (rad/s) = a wheel slips. slip_detect:=false = v7.1.
    slip_detect_ = declare_parameter<bool>("slip_detect", true);
    slip_gate_ = declare_parameter<double>("slip_gate", 0.15);
    slip_hold_ = declare_parameter<double>("slip_hold", 0.0);   // s. v8.3: 0 (was 0.05; the wheel-jump trigger covers the start hole, the hold only integrated a_x past the stop)
    wheel_jump_gate_ = declare_parameter<double>("wheel_jump_gate", 0.15);   // v8.1: m/s per odometry interval
    slip_anchor_std_ = declare_parameter<double>("slip_anchor_std", 0.005);   // v8.2: m/s; <= 0 turns the anchor off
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
    p.slip_accel_std = declare_parameter<double>("slip_accel_std", p.slip_accel_std);         // v8
    // N2 (step 13): the same node runs either filter. Everything else in this file (queue, slip logic, ZUPT, publish)
    // is shared; only predict differs, and ekf_->predict() reaches Ukf::predict through the virtual call (test_ukf test 7).
    // Run with:  ros2 run trex_estimation ekf_node --ros-args -p filter:=ukf   (default "ekf" = exactly v8.3 as before)
    const auto filter_name = declare_parameter<std::string>("filter", "ekf");
    if (filter_name == "ukf") {
      UkfParams up;
      up.kappa = declare_parameter<double>("ukf_kappa", up.kappa);   // only declared for the UKF: an EKF has no kappa
      auto u = std::make_unique<Ukf>(p, up);   // u OWNS the new Ukf
      ukf_ = u.get();                          // a plain, non-owning view, only for llt_failures() in the log.
                                               // .get() BEFORE the move: after std::move, u is empty (nullptr).
      ekf_ = std::move(u);                     // ownership moves to ekf_ (a unique_ptr can't be copied, only moved).
                                               // unique_ptr<Ukf> -> unique_ptr<Ekf> works because a Ukf IS an Ekf.
    } else if (filter_name == "ekf") {
      ekf_ = std::make_unique<Ekf>(p);
    } else {
      // A typo like filter:=UKF must NOT quietly run the EKF: the bag comparison would then show a perfect "tie"
      // that compares the EKF with itself. Refusing to start makes the mistake impossible to miss.
      throw std::invalid_argument("unknown filter parameter: " + filter_name);
    }
    RCLCPP_INFO(get_logger(), "filter: %s", filter_name.c_str());   // replay_bag.sh greps for "filter:"

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, 50,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {on_odom(msg);});
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {on_imu(msg);});
    pub_ = create_publisher<nav_msgs::msg::Odometry>(output_topic, 50);
    bias_pub_ = create_publisher<geometry_msgs::msg::Vector3Stamped>(bias_topic, 50);   // v7

    RCLCPP_INFO(
      get_logger(), "EKF: %s + %s -> %s (use_imu=%s, zupt=%s, slip_detect=%s, gate %.3f)", odom_topic.c_str(),
      imu_topic.c_str(), output_topic.c_str(), use_imu_ ? "true" : "false", zupt_ ? "true" : "false",
      slip_detect_ ? "true" : "false", slip_gate_);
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
    // v8 (TODO 2): the forward acceleration. The IMU sits at the axle midpoint with rpy = 0, so its x axis
    // is the robot's forward axis and there is no lever arm in x or y (step 2).
    m.ax = msg->linear_acceleration.x;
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
      P0(kB, kB) = bias_init_std_ * bias_init_std_;   // v7: b starts at 0, very unsure (x0(kB) = 0)
      ekf_->init(x0, P0);
      last_time_ = t;
      prev_odom_v_ = m.v;  // v8.1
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
      gyro_max_dev_ = std::max(gyro_max_dev_, std::abs(w - ekf_->bias()));
      // v6: this reading stands for the time since the integral's end (gyro_covered_) up to its
      // own stamp: add rate x time, then move the end up to this stamp.
      if (t > gyro_covered_) {
        const double span = (t - gyro_covered_).seconds();
        gyro_int_ += w * span;
        acc_int_ += m.ax * span;   // v8 (TODO 3): the accel shares the gyro's time bookkeeping
        gyro_covered_ = t;
      }
      gyro_last_w_ = w;
      acc_last_ = m.ax;            // v8 (TODO 3)
      gyro_last_t_ = t;
      have_gyro_ = true;
      return;
    }

    // Odometry for the interval (last_time_, t]: the filter is still at last_time_.
    // v7: were the wheels still over THIS interval? (Odometry is the judge: ~1e-11 at rest.)
    const bool still = std::abs(m.v) < zupt_still_v_ && std::abs(m.w) < zupt_still_w_;
    const double dt = (t - last_time_).seconds();
    // Dropout guard: only use the gyro if a reading arrived in the last 50 ms.
    const bool gyro_fresh = have_gyro_ && (t - gyro_last_t_).seconds() < 0.05;
    const bool have_rates = gyro_fresh && dt > 0.0;
    // 1. The IMU's averages over exactly (last_time_, t]. v8 computes them FIRST: the slip test needs w_avg.
    double w_avg = 0.0;
    double a_avg = 0.0;
    if (have_rates) {
      // The last reading came before t: let it also stand for the sliver up to t, so the
      // integrals cover exactly (last_time_, t].
      if (t > gyro_covered_) {
        const double sliver = (t - gyro_covered_).seconds();
        gyro_int_ += gyro_last_w_ * sliver;
        acc_int_ += acc_last_ * sliver;   // v8 (TODO 4)
      }
      w_avg = gyro_int_ / dt;   // R stays gyro_std^2 (~1 reading per 10 ms)
      a_avg = acc_int_ / dt;    // v8 (TODO 4)
    }

    // 2. v8 (TODO 5): slip test. The gyro measures w + b, so compare (w_avg - b_hat) with the wheels' w.
    const bool gyro_disagrees = have_rates && std::abs(w_avg - ekf_->bias() - m.w) > slip_gate_;
    const bool wheel_jump = std::abs(m.v - prev_odom_v_) > wheel_jump_gate_;   // v8.1
    prev_odom_v_ = m.v;
    const bool tripped = slip_detect_ && (gyro_disagrees || wheel_jump);
    if (tripped) {
      slip_hold_until_ = t.seconds() + slip_hold_;   // plain seconds: rclcpp::Time of mixed clock types can't be compared
    }
    // Still slipping if the gate tripped now, OR we were slipping and the hold has not run out (the zero-crossing hole).
    const bool slip = tripped || (slipping_ && t.seconds() < slip_hold_until_);

    // v8.2: a slip starts -> anchor v to the wheels' average speed over the last few ACCEPTED intervals.
    double anchor = 0.0;
    if (slip && !slipping_ && slip_anchor_std_ > 0.0 && !recent_.empty()) {
      double dist = 0.0, span_t = 0.0;
      for (const auto & r : recent_) {
        span_t += r.first;
        dist += r.first * r.second;
      }
      anchor = dist / span_t;
      ekf_->update_speed(anchor, slip_anchor_std_);
    }
    if (!slip && dt > 0.0) {          // only intervals the wheels are trusted for
      recent_.emplace_back(dt, m.v);
      if (recent_.size() > 5) {
        recent_.pop_front();
      }
    }

    // 3. Correct the RATES with what was measured over this interval: wheels (unless slipping), then the gyro.
    if (!slip) {               // v8 (TODO 6): a slipping wheel makes BOTH v and w wrong, so skip the twist
      ekf_->update_odom(m.v, m.w);
    }
    if (have_rates) {
      // v7.1 (2026-12-14): the gate must judge the value the filter is actually GIVEN. An interval with no
      // new reading reuses the last one through the sliver, and gyro_max_dev_ never saw it: at the stop
      // that let ZUPT ("w = 0") fire while the gyro said 0.3 rad/s, and b_hat jumped to 0.009.
      gyro_max_dev_ = std::max(
        {gyro_max_dev_, std::abs(gyro_last_w_ - ekf_->bias()), std::abs(w_avg - ekf_->bias())});
      ekf_->update_gyro(w_avg);   // v7: H = [0 0 0 0 1 1] inside: the gyro sees w + b
      // v7 ZUPT: wheels still AND no reading of this interval looked like a real rotation.
      // v8: never while slipping ("still" wheels are exactly what a slip looks like).
      if (zupt_ && still && !slip && gyro_max_dev_ < ekf_->zupt_gate(zupt_gyro_gate_)) {
        ekf_->update_zupt();
        ++zupt_count_;
      }
    }
    gyro_int_ = 0.0;      // the next interval's integrals start at t
    acc_int_ = 0.0;       // v8
    gyro_covered_ = t;
    gyro_max_dev_ = 0.0;  // v7: and so does its gate check

    if (still != wheels_still_) {   // log only when it changes, so we can see ZUPT switch on/off
      RCLCPP_INFO(
        get_logger(), "wheels %s at t=%.2f, b_hat=%.5f (1-sigma %.1e) rad/s, %d ZUPTs so far",
        still ? "STILL (ZUPT armed)" : "MOVING", t.seconds(), ekf_->bias(),
        std::sqrt(ekf_->covariance()(kB, kB)), zupt_count_);
      // N3b (step 13): how often the UKF had to fall back to the EKF predict. The agreed rule needs 0 on every graded bag.
      // Logged here because this block runs at every still/moving change: start, drive start, stop, so the last
      // line in the log is the final count. ukf_ is nullptr for an EKF, so an EKF never prints it.
      if (ukf_ != nullptr) {
        RCLCPP_INFO(get_logger(), "UKF: %d Cholesky fallbacks so far", ukf_->llt_failures());
      }
    }
    wheels_still_ = still;
    if (slip) {
      ++slip_count_;
    }
    if (slip != slipping_) {        // v8: log every slip start and end
      RCLCPP_INFO(
        get_logger(), "SLIP %s at t=%.3f (%s): gyro-b %.3f vs wheels %.3f rad/s, wheels v %.3f, v_hat %.3f m/s, "
        "a_x %.2f m/s^2, anchor %.3f, %d slip intervals so far", slip ? "START" : "END", t.seconds(),
        wheel_jump ? "wheel jump" : (gyro_disagrees ? "gyro" : "hold"), w_avg - ekf_->bias(), m.w, m.v,
        ekf_->state()(kV), a_avg, anchor, slip_count_);
    }
    slipping_ = slip;

    // 4. Move the pose across the interval with those corrected rates. ONE predict per interval.
    // v8 (TODO 6): while slipping, the measured forward acceleration moves v instead of the random-walk guess.
    if (slip) {
      ekf_->predict_accel(dt, a_avg);
    } else {
      ekf_->predict(dt);   // dt == 0 -> predict does nothing
    }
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
    b.vector.x = x(kB);
    b.vector.y = std::sqrt(P(kB, kB));
    bias_pub_->publish(b);
  }

  std::unique_ptr<Ekf> ekf_;   // step 13: holds an Ekf or a Ukf
  // N3a (step 13): a PLAIN pointer to the same object as ekf_ when filter:=ukf, else nullptr.
  // Why not a second unique_ptr? unique_ptr means "I own it and will delete it". Two owners = deleted twice = crash.
  // ekf_ is the one owner; ukf_ only looks. It is declared after ekf_, and both live as long as the node, so it
  // never points at a deleted object.
  Ukf * ukf_{nullptr};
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
  double acc_int_{0.0};             // v8: integral of a_x since last_time_ (m/s), same span as gyro_int_
  double acc_last_{0.0};            // v8: newest a_x reading (m/s^2)
  bool slip_detect_{true};          // v8: slip detector on/off (off = v7.1)
  double slip_gate_{0.15};          // v8: rad/s
  double slip_hold_{0.0};           // v8.3: s (was 0.05)
  double slip_hold_until_{0.0};     // v8: stamp (s) until which a slip is held
  double wheel_jump_gate_{0.15};    // v8.1: m/s
  double prev_odom_v_{0.0};         // v8.1: last interval's wheel speed
  double slip_anchor_std_{0.005};   // v8.2: m/s
  std::deque<std::pair<double, double>> recent_;   // v8.2: (dt, wheel v) of the last 5 accepted intervals
  bool slipping_{false};            // v8: last interval was a slip (hold + logging)
  int slip_count_{0};               // v8: slip intervals so far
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
