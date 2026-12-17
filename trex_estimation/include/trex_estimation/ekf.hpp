// ekf.hpp: trex's Extended Kalman Filter (declaration; the code is in src/ekf.cpp)
// ---------------------------------------------------------------------------
// State (6 x 1), in the odom frame:  x = [ x, y, theta, v, w, b ]
//   x, y   position (m)        theta  heading (rad, kept in (-pi, pi])
//   v      forward speed (m/s) w      TRUE yaw rate (rad/s)
//   b      gyro bias (rad/s)   NEW in step 8 (S3): the gyro reads w + b + noise
// Model: constant-velocity unicycle, Euler step (paper exercise 1); b is constant + slow random walk.
// Sensors: wheel odometry twist [v, w], gyro [w + b], and the ZUPT pseudo-measurement [w = 0].
// Step 10 (S2b, v8): while the wheels slip, the node calls predict_accel(dt, a_x) instead of predict(dt):
// the forward accelerometer reading moves v (a control input, not a state), and the wheel twist is skipped.
// Still no v_y state: slip_check showed a v_y state integrates a_y spikes (2.17 cm) while v_y = 0 gives 0.19 cm.
// No ROS in this file on purpose: plain C++ + Eigen, unit-tested without a simulator.
// Step 13 (UKF): three small changes so that Ukf (ukf.hpp) can inherit from this class and replace ONLY the predict step:
//   E1  a virtual destructor
//   E2  predict() and predict_accel() are virtual
//   E3  process_noise(), params_, x_, P_ are protected instead of private
// Nothing else changed: no maths, so test_ekf's 16 tests must still pass after these edits.
// ---------------------------------------------------------------------------
#pragma once

#include <Eigen/Dense>

namespace trex_estimation
{

constexpr int kStateSize = 6;   // step 8: was 5
// Index names, so code says x_(kTheta) instead of a magic x_(2).
enum StateIndex { kX = 0, kY = 1, kTheta = 2, kV = 3, kW = 4, kB = 5 };

struct EkfParams
{
  // Process noise: how fast v and w may change on their own between steps. (m/s^2), (rad/s^2).
  double accel_std{0.5};
  double ang_accel_std{1.0};
  // Step 8: how fast the gyro bias may wander (random walk), rad/s per sqrt(s).
  // 1e-5 (S3, 2026-12-14): about 0.0001 rad/s in 100 s. 1e-4 (paper exercise 4, Q3b) let b wander during
  // a drive and failed S1 on 2 of 4 clean bags. 0 would make the filter stop learning b.
  double gyro_bias_rw_std{1e-5};
  // Measurement noise (standard deviations).
  double odom_v_std{0.01};      // m/s
  double odom_w_std{0.02};      // rad/s
  double gyro_std{0.002};       // rad/s (you measured it with imu_stats)
  // Step 8: the ZUPT pseudo-measurement "w = 0" (paper exercise 4, Q4c: R_z = 1e-6).
  double zupt_std{0.001};       // rad/s
  // Step 10 (S2b): how much to trust the forward accelerometer while slipping (m/s^2, 1 sigma per step).
  // Measured noise is 0.02, but slip_check showed spikes up to ~2 m/s^2 that truth doesn't have (contact
  // events), so 0.5 is deliberately loose: P_vv grows honestly while the filter runs on the accel alone.
  double slip_accel_std{0.5};
};

class Ekf
{
public:
  explicit Ekf(const EkfParams & params);

  // E1 (step 13). The node stores the filter as std::unique_ptr<Ekf>, even when the object inside is a Ukf. When that
  // pointer is destroyed, C++ calls the destructor of the POINTER's type (Ekf) unless the destructor is virtual.
  // virtual = "look up the real type at run time", so a Ukf is destroyed as a Ukf (its own members included).
  // Rule of thumb: a class meant to be inherited from, with any virtual function, gets a virtual destructor.
  // "= default" means: the compiler writes the body (it has nothing special to clean up).
  virtual ~Ekf() = default;

  void init(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0);
  // E2 (step 13). virtual = when the node calls ekf_->predict(dt) through its Ekf pointer, C++ checks the REAL object
  // at run time: an Ekf runs Ekf::predict, a Ukf runs Ukf::predict. Without `virtual` the pointer's type decides
  // (static dispatch), so the UKF node would silently run the EKF predict and the bags would "tie" perfectly
  // (paper ex 9, Q7c; test_ukf test 7 catches it).
  // Only the two predicts are virtual because the UKF only changes predict: every trex sensor has a constant H, and for a
  // linear h the unscented update IS the Kalman update (paper ex 9, Q5). So update_*() stay shared and non-virtual.
  // Each function is declared ONCE: two declarations with the same name and arguments (one virtual, one not) is an error.
  virtual void predict(double dt);
  // Step 10 (S2b): predict with a measured forward acceleration a_x (m/s^2, body frame), used only while
  // the wheels slip. Pose moves exactly as in predict(); then v += a_x dt. Q_vv = (slip_accel_std dt)^2
  // replaces the random-walk accel_std^2 dt, because now the change of v is MEASURED, not guessed.
  virtual void predict_accel(double dt, double a_x);   // E2: virtual for the same reason as predict()

  void update_odom(double v, double w);   // wheel odometry twist: z = [v, w]
  void update_gyro(double w_meas);        // step 8: z = w + b   (H = [0 0 0 0 1 1])
  void update_zupt();                     // step 8: z = 0 for w  (H = [0 0 0 0 1 0]), R = zupt_std^2
  // Step 10 (v8.2): a speed pseudo-measurement z = v (H = [0 0 0 1 0 0]), R = std^2. The node calls it once when a
  // slip starts, with the wheels' AVERAGE speed over the last ~50 ms, so the accel integration starts from a
  // jitter-free speed instead of the last (+-10 % jittery) wheel sample.
  void update_speed(double v, double std);

  // Step 8: ZUPT gate for |gyro - b_hat|: 3 sigma of what a still robot's gyro deviation can be
  // (bias uncertainty + gyro noise), never below `floor`. Wide while b is unknown, shrinks as b is learned.
  double zupt_gate(double floor) const;

  const Eigen::VectorXd & state() const {return x_;}
  const Eigen::MatrixXd & covariance() const {return P_;}
  double bias() const {return x_(kB);}

  static Eigen::VectorXd motion_model(const Eigen::VectorXd & x, double dt);   // f(x, dt)
  static Eigen::MatrixXd jacobian(const Eigen::VectorXd & x, double dt);       // F = df/dx
  static double wrap_angle(double a);                                         // to (-pi, pi]

  // E3 (step 13): was `private:`. Who can use what:
  //   public     everyone (the node, the tests)
  //   protected  this class AND classes derived from it (Ukf), but still NOT the node: ekf_->x_ = ... won't compile
  //   private    this class only
  // Ukf::predict needs Q(dt) (process_noise), params_ (slip_accel_std) and must write x_ and P_, so protected is the
  // smallest opening that works. The rest of the world still goes through init(), state(), covariance().
protected:
  Eigen::MatrixXd process_noise(double dt) const;   // Q(dt)

  EkfParams params_;
  Eigen::VectorXd x_;
  Eigen::MatrixXd P_;
};

}  // namespace trex_estimation
