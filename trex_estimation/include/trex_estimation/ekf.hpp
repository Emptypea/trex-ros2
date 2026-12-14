// ekf.hpp: trex's Extended Kalman Filter (declaration; the code is in src/ekf.cpp)
// ---------------------------------------------------------------------------
// State (6 x 1), in the odom frame:  x = [ x, y, theta, v, w, b ]
//   x, y   position (m)        theta  heading (rad, kept in (-pi, pi])
//   v      forward speed (m/s) w      TRUE yaw rate (rad/s)
//   b      gyro bias (rad/s)   NEW in step 8 (S3): the gyro reads w + b + noise
// Model: constant-velocity unicycle, Euler step (paper exercise 1); b is constant + slow random walk.
// Sensors: wheel odometry twist [v, w], gyro [w + b], and the ZUPT pseudo-measurement [w = 0].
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
  // 1e-5 -> about 0.0001 rad/s in 100 s (paper exercise 4, Q3b). 0 would make the filter stop learning b.
  double gyro_bias_rw_std{1e-5};
  // Measurement noise (standard deviations).
  double odom_v_std{0.01};      // m/s
  double odom_w_std{0.02};      // rad/s
  double gyro_std{0.002};       // rad/s (you measured it with imu_stats)
  // Step 8: the ZUPT pseudo-measurement "w = 0" (paper exercise 4, Q4c: R_z = 1e-6).
  double zupt_std{0.001};       // rad/s
};

class Ekf
{
public:
  explicit Ekf(const EkfParams & params);

  void init(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0);
  void predict(double dt);

  void update_odom(double v, double w);   // wheel odometry twist: z = [v, w]
  void update_gyro(double w_meas);        // step 8: z = w + b   (H = [0 0 0 0 1 1])
  void update_zupt();                     // step 8: z = 0 for w  (H = [0 0 0 0 1 0]), R = zupt_std^2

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
