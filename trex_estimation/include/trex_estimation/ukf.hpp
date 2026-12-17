// ukf.hpp: trex's Unscented Kalman Filter (declaration; the code is in src/ukf.cpp). Project 2, step 13.
// ---------------------------------------------------------------------------
// Same 6 states, same sensors, same Q and R as the EKF (ekf.hpp). The ONLY difference is how predict
// moves the uncertainty through the curvy motion model f (the cos/sin in x and y):
//   EKF: linearise. Take the slope F = df/dx at the best guess, then P = F P F^T + Q.
//   UKF: sample.    Place 2n+1 = 13 "sigma points" around the guess, push EACH through the real f
//                   (Ekf::motion_model), and take the weighted mean and covariance of where they land, + Q.
// Why only predict: every trex sensor model is linear (odom, gyro, ZUPT and speed each just pick states, H is
// constant). For a linear h, the unscented update gives exactly the Kalman update (paper exercise 9, Q5), so
// Ukf keeps Ekf's update_*() functions unchanged.
// Sigma points (paper exercise 9, Q2): with n states and the spread parameter kappa,
//   chi_0 = x,   chi_i = x + col_i(L),   chi_{n+i} = x - col_i(L),   L L^T = (n + kappa) P   (Cholesky)
//   weights: W_0 = kappa / (n + kappa),  W_i = 1 / (2 (n + kappa))  for the 2n side points. They sum to 1.
// kappa = 3 - n (here -3) puts every side point at sqrt(3) sigma, the same 52 deg as the 1D cos example in the thread,
// and makes the mean exact up to 4th order for a Gaussian. Cost: W_0 = -1 (negative), which can in principle make P
// lose positive-definiteness on a very curvy f. sigma_points() reports that instead of hiding it (llt_failures()).
// Theta is an angle: the mean of 179 deg and -179 deg must be 180, not 0. recombine() averages it with atan2 of the
// weighted sin/cos, and wraps every theta residual before it goes into P.
// No ROS in this file, like ekf.hpp: plain C++ + Eigen, unit-tested in test/test_ukf.cpp.
// ---------------------------------------------------------------------------
#pragma once   // include this header at most once per .cpp, even if several files include it

#include <Eigen/Dense>

#include "trex_estimation/ekf.hpp"   // Ukf is built ON TOP of Ekf, so the compiler must see Ekf first

namespace trex_estimation
{

// UKF-only settings. A separate struct (not more fields in EkfParams) so the EKF stays exactly as it was.
struct UkfParams
{
  double kappa{3.0 - kStateSize};   // -3 for 6 states: side points at sqrt(3) sigma (see top comment)
};

// ": public Ekf" = inheritance. A Ukf IS an Ekf plus extras: it gets every Ekf function (init, update_odom,
// update_gyro, update_zupt, update_speed, zupt_gate, state, covariance ...) for free, and the protected members
// x_, P_, params_, process_noise() (ekf.hpp E3). "public" keeps Ekf's public functions public on a Ukf too,
// which is what lets the node hold a Ukf in a std::unique_ptr<Ekf>.
class Ukf : public Ekf
{
public:
  // Constructor: builds the Ekf part with params (ukf.cpp: ": Ekf(params)"), then stores the UKF settings.
  Ukf(const EkfParams & params, const UkfParams & uparams);

  // override = "this REPLACES a virtual function of the base class". The compiler checks it: if Ekf::predict were not
  // virtual, or the arguments didn't match exactly, this line is an error instead of a silent new function.
  // That's why ukf.cpp didn't compile before your E2 edit.
  void predict(double dt) override;                    // sigma points through f, + Q(dt)
  void predict_accel(double dt, double a_x) override;  // same, with v += a_x dt on every point, Q_vv as in the EKF

  // The three building blocks. Static (no filter needed), so the tests can check each one on its own.
  // sigma_points: fills X (n x 2n+1). Returns false if (n + kappa) P is not positive definite (Cholesky failed).
  // static = belongs to the class, not to one filter object: call it as Ukf::sigma_points(...), no x_ or P_ involved.
  // Inputs are const & (read, never copied or changed); X is a plain & because the function fills it (an "output").
  static bool sigma_points(const Eigen::VectorXd & x, const Eigen::MatrixXd & P, double kappa, Eigen::MatrixXd & X);
  static Eigen::VectorXd weights(int n, double kappa);   // 2n+1 weights, W_0 first
  // recombine: weighted mean (theta by atan2) and covariance (theta residuals wrapped) of the columns of Y.
  static void recombine(
    const Eigen::MatrixXd & Y, const Eigen::VectorXd & W, Eigen::VectorXd & x, Eigen::MatrixXd & P);

  int llt_failures() const {return llt_failures_;}   // how often predict had to fall back to the EKF predict

private:   // only Ukf's own code can call or see these
  void predict_sigma(double dt, double a_x, bool use_accel);   // the shared body of both predicts

  UkfParams uparams_;
  int llt_failures_{0};   // {0}: starts at 0 for every new Ukf, no constructor code needed
};

}  // namespace trex_estimation
