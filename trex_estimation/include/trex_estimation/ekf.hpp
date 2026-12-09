// ekf.hpp: trex's Extended Kalman Filter (declaration; the code is in src/ekf.cpp)
// ---------------------------------------------------------------------------
// State (5 x 1), in the odom frame:  x = [ x, y, theta, v, w ]
//   x, y   position (m)        theta  heading (rad, kept in (-pi, pi])
//   v      forward speed (m/s) w      yaw rate (rad/s)
// Model: constant-velocity unicycle, Euler step (paper exercise 1).
// Sensors: wheel odometry twist [v, w] and gyro [w]. Neither sees x, y or theta.
// No ROS in this file on purpose: plain C++ + Eigen, so it can be unit-tested
// without a simulator, and reused unchanged on the real robot (step 5 wraps it in a node).
// ---------------------------------------------------------------------------
#pragma once

#include <Eigen/Dense>

namespace trex_estimation
{

constexpr int kStateSize = 5;
// Index names, so code says x_(kTheta) instead of a magic x_(2).
enum StateIndex { kX = 0, kY = 1, kTheta = 2, kV = 3, kW = 4 };

struct EkfParams
{
  // Process noise: how fast v and w may change on their own between steps (the model
  // says "constant", reality accelerates). Units: (m/s^2) and (rad/s^2). Tuned in step 8.
  double accel_std{0.5};        // sigma of linear acceleration
  double ang_accel_std{1.0};    // sigma of angular acceleration
  // Measurement noise (standard deviations). Starting guesses, tuned in step 8;
  // gyro_std is the value you measured with imu_stats.
  double odom_v_std{0.01};      // m/s
  double odom_w_std{0.02};      // rad/s
  double gyro_std{0.002};       // rad/s
};

class Ekf
{
public:
  explicit Ekf(const EkfParams & params);

  // Start from a known state and covariance.
  void init(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0);

  // Predict step: move the state forward by dt seconds with the motion model.
  void predict(double dt);

  // Update steps: correct the state with one sensor reading.
  void update_odom(double v, double w);   // wheel odometry twist
  void update_gyro(double w);             // gyro z

  const Eigen::VectorXd & state() const {return x_;}
  const Eigen::MatrixXd & covariance() const {return P_;}

  // The model pieces as plain functions, so tests can check them against paper answers.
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
