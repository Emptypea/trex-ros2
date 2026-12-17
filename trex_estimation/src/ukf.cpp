// ukf.cpp: trex's Unscented Kalman Filter, Project 2 step 13. Read ukf.hpp's top comment first.
//   predict(dt)            sigma points -> real f -> weighted mean + covariance -> + Q
//   update_odom/gyro/...   inherited unchanged from Ekf (linear H: the unscented update would give the same answer)
// Checked 2026-12-17: your TODO 1-4, one fix (the missing `return` after the Cholesky fallback, TODO 4 step 1),
// indentation set to 2 spaces like ekf.cpp, comments added for later reference.
#include "trex_estimation/ukf.hpp"

#include <cmath>   // std::sin, std::cos, std::atan2, std::sqrt

namespace trex_estimation
{

// Constructor. ": Ekf(params)" builds the Ekf part first (x_, P_, params_ exactly as in an EKF);
// then uparams_ stores kappa. The body is empty: nothing else to set up.
Ukf::Ukf(const EkfParams & params, const UkfParams & uparams)
: Ekf(params), uparams_(uparams)
{
}

// TODO 1. Weights (paper ex 9, Q2b).
//   W(0) = kappa / (n + kappa)            the middle point
//   W(i) = 1 / (2 (n + kappa)) = 0.5 / (n + kappa)   each of the 2n side points (the same number, written your way)
// n = 6, kappa = -3: n + kappa = 3, W(0) = -1, W(i) = 1/6, and -1 + 12/6 = 1.
// Why must they sum to 1? So that 13 copies of the SAME point average back to that point (a weighted average).
Eigen::VectorXd Ukf::weights(int n, double kappa)
{
  const double denom = n + kappa;
  // Fill all 2n+1 entries with the side weight, then overwrite the middle one. Simpler than a loop.
  Eigen::VectorXd W = Eigen::VectorXd::Constant(2 * n + 1, 0.5 / denom);
  W(0) = kappa / denom;
  return W;
}

// TODO 2. Sigma points (paper ex 9, Q2a, Q2c).
// L is a "matrix square root" of (n + kappa) P: L * L^T = (n + kappa) P. In 1D it's just sqrt(3) * sigma (the 52 deg).
// Column i of L = one step to the side along the i-th direction of the uncertainty ellipse. With correlated states
// (a real P) these directions are tilted, which is why we need the matrix version and not just sqrt of the diagonal.
// Returns false instead of throwing (Q2d): a throw inside a ROS callback would kill the node mid-bag.
bool Ukf::sigma_points(
  const Eigen::VectorXd & x, const Eigen::MatrixXd & P, double kappa, Eigen::MatrixXd & X)
{
  const int n = static_cast<int>(x.size());          // x.size() is an Eigen index type; cast once, use int below
  Eigen::LLT<Eigen::MatrixXd> llt((n + kappa) * P);  // LLT = Cholesky ("L L-transpose")
  if (llt.info() != Eigen::Success) {
    return false;   // (n + kappa) P not positive definite: no real square root. X is left untouched.
  }
  const Eigen::MatrixXd L = llt.matrixL();   // the lower-triangular factor
  X.resize(n, 2 * n + 1);                     // 6 rows (states) x 13 columns (sigma points)
  X.col(0) = x;                               // the middle point: the best guess itself
  for (int i = 0; i < n; ++i) {
    X.col(1 + i) = x + L.col(i);              // columns 1..n:    one step to the + side along direction i
    X.col(1 + n + i) = x - L.col(i);          // columns n+1..2n: one step to the - side
  }
  return true;
}

// TODO 3. Recombine (paper ex 9, Q3): weighted mean and covariance of the columns of Y (the moved sigma points).
void Ukf::recombine(
  const Eigen::MatrixXd & Y, const Eigen::VectorXd & W, Eigen::VectorXd & x, Eigen::MatrixXd & P)
{
  const int n = static_cast<int>(Y.rows());   // states
  const int m = static_cast<int>(Y.cols());   // sigma points
  // 3a: (6 x 13) * (13 x 1) = sum over i of W(i) * column i: the weighted mean of every state in one line (Q3e).
  x = Y * W;
  // 3b: theta is an angle, so its plain average is wrong across +-pi (179 and -179 -> 0, Q3f).
  // Average the unit vectors (cos, sin) instead and turn the result back into an angle with atan2.
  double sin_sum = 0.0;
  double cos_sum = 0.0;
  for (int i = 0; i < m; ++i) {
    sin_sum += W(i) * std::sin(Y(kTheta, i));
    cos_sum += W(i) * std::cos(Y(kTheta, i));
  }
  x(kTheta) = std::atan2(sin_sum, cos_sum);   // overwrites the (possibly wrong) plain average from 3a
  // 3c: covariance = weighted average of (point - mean)(point - mean)^T. The theta difference is wrapped first,
  // otherwise -179 - 180 = -359 deg instead of +1 deg would blow up P_theta_theta (Q3g).
  P = Eigen::MatrixXd::Zero(n, n);
  for (int i = 0; i < m; ++i) {
    Eigen::VectorXd d = Y.col(i) - x;
    d(kTheta) = wrap_angle(d(kTheta));
    P += W(i) * (d * d.transpose());          // (6 x 1)(1 x 6) = a 6 x 6 "outer product"
  }
  // 3d: in exact maths P is symmetric; in floating point, tiny rounding differences creep in. Averaging P with its
  // transpose removes them, so the next Cholesky (which assumes symmetry) sees a clean matrix.
  P = 0.5 * (P + P.transpose());
}

// TODO 4. The predict body, shared by predict() and predict_accel() (paper ex 9, Q2d and Q7).
// There is no Jacobian anywhere in here: the sigma points go through the REAL motion_model. That is the whole idea.
void Ukf::predict_sigma(double dt, double a_x, bool use_accel)
{
  // 0) Same guard as Ekf::predict: a duplicate or out-of-order stamp gives dt <= 0. Never run time backwards.
  if (dt <= 0.0) {
    return;
  }
  // 1) Sigma points around the current belief.
  Eigen::MatrixXd X;
  if (!sigma_points(x_, P_, uparams_.kappa, X)) {
    ++llt_failures_;   // counted and logged by the node; the agreed rule needs 0 on every graded bag
    // "Ekf::" calls the BASE version. Without it, predict(dt) would be virtual-dispatched back to Ukf::predict,
    // which calls predict_sigma again: endless recursion.
    if (use_accel) {
      Ekf::predict_accel(dt, a_x);
    } else {
      Ekf::predict(dt);
    }
    return;   // FIX: this return was missing. Without it the code fell through with an EMPTY X (0 columns):
              // Y became 6 x 0, recombine multiplied it by 13 weights -> Eigen assert "invalid matrix product"
              // (a crash; test 8 caught it). And even if it hadn't crashed, the step would have been predicted twice.
  }

  // 2) Push every sigma point through the real f. Same order as Ekf::predict_accel: pose moves with the OLD v,
  //    then the measured acceleration changes v.
  const int n = static_cast<int>(x_.size());
  const int m = static_cast<int>(X.cols());   // 2n + 1 = 13
  Eigen::MatrixXd Y(n, m);
  for (int i = 0; i < m; ++i) {
    Y.col(i) = motion_model(X.col(i), dt);   // Ekf's static f(x, dt), reused: one source of truth for the model
    if (use_accel) {
      Y(kV, i) += a_x * dt;
    }
  }

  // 3) Where did the 13 points land? Their weighted mean and covariance become the new x_ and P_.
  recombine(Y, weights(n, uparams_.kappa), x_, P_);

  // 4) Add the process noise, exactly as the EKF does (same Q, so the comparison is fair).
  Eigen::MatrixXd Q = process_noise(dt);   // protected in Ekf (your E3), so Ukf may call it
  if (use_accel) {
    const double s = params_.slip_accel_std * dt;   // while slipping, v's change is measured: Q_vv as in Ekf::predict_accel
    Q(kV, kV) = s * s;
  }
  P_ += Q;
}

// Given: both public predicts just call the shared body (one copy of the logic, two entry points).
void Ukf::predict(double dt)
{
  predict_sigma(dt, 0.0, false);
}

void Ukf::predict_accel(double dt, double a_x)
{
  predict_sigma(dt, a_x, true);
}

}  // namespace trex_estimation
