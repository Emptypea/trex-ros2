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

  void init(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0);
  void predict(double dt);
  // Step 10 (S2b): predict with a measured forward acceleration a_x (m/s^2, body frame), used only while
  // the wheels slip. Pose moves exactly as in predict(); then v += a_x dt. Q_vv = (slip_accel_std dt)^2
  // replaces the random-walk accel_std^2 dt, because now the change of v is MEASURED, not guessed.
  void predict_accel(double dt, double a_x);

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

private:
  Eigen::MatrixXd process_noise(double dt) const;   // Q(dt)

  EkfParams params_;
  Eigen::VectorXd x_;
  Eigen::MatrixXd P_;
};

}  // namespace trex_estimation
