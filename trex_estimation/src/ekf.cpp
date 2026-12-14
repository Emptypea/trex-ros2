// ekf.cpp: trex's EKF (definitions). Step 8: 6 states, the last one is the gyro bias b. Declarations, state layout and parameters: ekf.hpp.
// Lives in trex_estimation/src/ekf.cpp, compiled into the trex_ekf library (CMakeLists.txt),
// which the unit tests (test_ekf) and the step 5 ROS node both link.
//
// One EKF cycle, as the node will run it for every incoming message:
//   predict(dt)           move the state forward in time, uncertainty grows
//   update_odom(v, w)     or update_gyro(w): correct with a sensor, uncertainty shrinks
#include "trex_estimation/ekf.hpp"

#include <algorithm>   // std::max
#include <cmath>       // std::sin, std::cos, std::atan2, std::sqrt

#include "trex_estimation/kalman_update.hpp"   // step 3: y, S, K, x += K y, P = (I - K H) P

namespace trex_estimation
{

// Constructor. The ": a(..), b(..)" list initialises members before the body runs.
// Start: all-zero state, identity covariance ("unsure about everything, std 1").
// The node calls init() with a proper start state anyway.
Ekf::Ekf(const EkfParams & params)
: params_(params),
  x_(Eigen::VectorXd::Zero(kStateSize)),
  P_(Eigen::MatrixXd::Identity(kStateSize, kStateSize))
{
}

void Ekf::init(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0)
{
  x_ = x0;
  P_ = P0;
}

// Wrap an angle into (-pi, pi]. sin and cos forget extra full turns; atan2 rebuilds the
// angle from them, always in range. Works for any input, even -100 rad, with no loops.
double Ekf::wrap_angle(double a)
{
  return std::atan2(std::sin(a), std::cos(a));
}

// Motion model f(x, dt), paper exercise 1 Q1: constant-velocity unicycle, Euler step.
// "static" in the header: it uses no member data, so tests can call Ekf::motion_model(...)
// without building a filter. v and w are unchanged (xn starts as a copy of x).
Eigen::VectorXd Ekf::motion_model(const Eigen::VectorXd & x, double dt)
{
  Eigen::VectorXd xn = x;
  xn(kX) = x(kX) + dt * x(kV) * std::cos(x(kTheta));   // forward motion, projected on x
  xn(kY) = x(kY) + dt * x(kV) * std::sin(x(kTheta));   // ... and on y
  xn(kTheta) = wrap_angle(x(kTheta) + dt * x(kW));      // integrate the turn rate, keep in range
  return xn;
}

// Jacobian F = df/dx at state x, paper exercise 1 Q2. Identity (each state depends on its
// old self) plus the 5 cross terms. The sin/cos/v entries change every step: this is what
// makes it an EXTENDED Kalman filter. Test 3 checks every entry against finite differences.
Eigen::MatrixXd Ekf::jacobian(const Eigen::VectorXd & x, double dt)
{
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(kStateSize, kStateSize);
  const double c = std::cos(x(kTheta));
  const double s = std::sin(x(kTheta));
  F(kX, kTheta) = -x(kV) * s * dt;   // turning slightly changes where forward motion goes in x
  F(kX, kV) = c * dt;                // faster = further along the heading
  F(kY, kTheta) = x(kV) * c * dt;
  F(kY, kV) = s * dt;
  F(kTheta, kW) = dt;                // heading error grows with turn-rate error x time
  return F;
}

// Process noise Q(dt): "the model says constant velocity, reality accelerates".
// Uncertainty is injected only into v and w; x, y, theta inherit it through F next step.
// Random-walk variance grows linearly with time, hence * dt (a dropped message = 2x dt =
// 2x the added variance, automatically). Without Q, P -> 0 and the filter stops listening
// (paper exercise 2, Q2b).
Eigen::MatrixXd Ekf::process_noise(double dt) const
{
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
  Q(kV, kV) = params_.accel_std * params_.accel_std * dt;
  Q(kW, kW) = params_.ang_accel_std * params_.ang_accel_std * dt;
  // Step 8 (TODO 1): the bias is constant, but allowed to wander slowly (random walk, paper ex 4 Q3a),
  // so P_bb never collapses to 0 and the filter keeps learning b.
  Q(kB, kB) = params_.gyro_bias_rw_std * params_.gyro_bias_rw_std * dt;
  return Q;
}

// Predict. ORDER MATTERS: F must be linearised at the state we are moving FROM
// (paper exercise 2, Q3a), so compute it before x_ is overwritten.
void Ekf::predict(double dt)
{
  if (dt <= 0.0) {
    return;   // duplicate or out-of-order stamp: skip rather than run time backwards
  }
  const Eigen::MatrixXd F = jacobian(x_, dt);           // 1. linearise at x_k
  x_ = motion_model(x_, dt);                            // 2. move the state (nonlinear f)
  P_ = F * P_ * F.transpose() + process_noise(dt);      // 3. move + grow the uncertainty
}

// Step 10 (S2b), TODO 1: predict with the accelerometer. Same F as predict() (a_x is an input, not a
// state, so df/dx does not change), same pose step, then the speed changes by a_x dt.
// Q: the bias and w parts as in process_noise(dt); only Q_vv changes to (slip_accel_std dt)^2.
void Ekf::predict_accel(double dt, double a_x)
{
  if (dt <= 0.0) {
    return;
  }
  const Eigen::MatrixXd F = jacobian(x_, dt);           // linearise at x_k (before moving it)
  x_ = motion_model(x_, dt);                            // pose moves with the OLD v (Euler)
  x_(kV) += a_x * dt;                                   // then the measured acceleration changes v
  Eigen::MatrixXd Q = process_noise(dt);
  const double sv = params_.slip_accel_std * dt;
  Q(kV, kV) = sv * sv;
  P_ = F * P_ * F.transpose() + Q;
}

// Wheel odometry update: the sensor reports [v, w] (paper exercise 1, Q4a).
// R = diagonal: v and w noise assumed independent (starting guesses, tuned in step 8).
void Ekf::update_odom(double v, double w)
{
  Eigen::VectorXd z(2);
  z << v, w;                                   // comma initialiser: fills in order
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(2, kStateSize);
  H(0, kV) = 1.0;                              // row 0 of z is the state v
  H(1, kW) = 1.0;                              // row 1 of z is the state w
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(2, 2);
  R(0, 0) = params_.odom_v_std * params_.odom_v_std;   // variance = std^2
  R(1, 1) = params_.odom_w_std * params_.odom_w_std;
  kalman_update(x_, P_, z, H, R);
  x_(kTheta) = wrap_angle(x_(kTheta));         // an update can nudge theta (correlations), re-wrap
}

// Gyro update. Step 8: the gyro reports w + b, not w (paper exercise 4, Q2a): H = [0 0 0 0 1 1].
// One reading can't tell w and b apart (Q4d); the wheels and the ZUPT can, through P_wb (Q4c).
// R = your measured gyro variance (0.002^2 = 4e-6), 100x smaller than the odometry's w variance.
void Ekf::update_gyro(double w_meas)
{
  Eigen::VectorXd z(1);
  z << w_meas;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, kStateSize);
  H(0, kW) = 1.0;
  H(0, kB) = 1.0;   // TODO 2: the bias is part of what the gyro sees
  Eigen::MatrixXd R(1, 1);
  R(0, 0) = params_.gyro_std * params_.gyro_std;
  kalman_update(x_, P_, z, H, R);
  x_(kTheta) = wrap_angle(x_(kTheta));
}

// ZUPT pseudo-measurement (step 8, TODO 3): "the robot is not turning", z = 0 for w only.
// It never touches b directly (H has 0 in the b column). b moves through P_wb (paper ex 4, Q4c):
// after a gyro update P_wb < 0, so pulling w down to 0 pushes b up to explain the gyro reading.
void Ekf::update_zupt()
{
  Eigen::VectorXd z(1);
  z << 0.0;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, kStateSize);
  H(0, kW) = 1.0;
  Eigen::MatrixXd R(1, 1);
  R(0, 0) = params_.zupt_std * params_.zupt_std;
  kalman_update(x_, P_, z, H, R);
  x_(kTheta) = wrap_angle(x_(kTheta));
}

// Step 10 (v8.2): speed pseudo-measurement, same pattern as update_zupt() but for v.
void Ekf::update_speed(double v, double std)
{
  Eigen::VectorXd z(1);
  z << v;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, kStateSize);
  H(0, kV) = 1.0;
  Eigen::MatrixXd R(1, 1);
  R(0, 0) = std * std;
  kalman_update(x_, P_, z, H, R);
  x_(kTheta) = wrap_angle(x_(kTheta));
}

// ZUPT gate (step 8, TODO 4). At rest the gyro deviation (gyro - b_hat) = (b - b_hat) + noise,
// variance P_bb + R_gyro. 3 sigma of that, but never below `floor` (the old fixed 0.006 gate).
// Start: P_bb = 4e-4 -> gate ~0.06, lets a 0.01 bias through but still blocks a 0.35 rad/s brake twist.
double Ekf::zupt_gate(double floor) const
{
  const double sigma = std::sqrt(P_(kB, kB) + params_.gyro_std * params_.gyro_std);
  return std::max(floor, 3.0 * sigma);
}

}  // namespace trex_estimation
