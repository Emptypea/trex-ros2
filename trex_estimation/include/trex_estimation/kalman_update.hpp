// kalman_update.hpp
// ---------------------------------------------------------------------------
// The Kalman MEASUREMENT UPDATE ("correct" step), written twice:
//   1) kalman_update_1d : one number, exactly paper exercise Q0
//   2) kalman_update    : any number of states and measurements (Eigen matrices)
// Both do the same thing: blend what we believed (prior) with what a sensor says,
// weighted by how uncertain each one is.
//
// The EKF in step 4 calls kalman_update() twice per cycle:
//   - wheel odometry: z = [v, w],  H = [[0 0 0 1 0], [0 0 0 0 1]]   (2 x 5)
//   - gyro:           z = [w],     H = [[0 0 0 0 1]]                 (1 x 5)
// The PREDICT step (motion model f and Jacobian F) is separate and comes in step 4.
//
// Location: trex_estimation/include/trex_estimation/kalman_update.hpp
// Used as:  #include "trex_estimation/kalman_update.hpp"
// Header-only: everything is "inline" in this file, so there is no .cpp to compile.
// ---------------------------------------------------------------------------
#pragma once            // compile this header only once, even if included many times

#include <Eigen/Dense>  // Eigen: VectorXd, MatrixXd, transpose(), inverse(), Identity()

namespace trex_estimation   // namespace = a name prefix, avoids clashes with other libraries
{

// =========================== 1) Scalar version ===========================

// An estimate is a value AND how unsure we are about it.
struct Estimate1D
{
  double x;  // the estimate itself (e.g. distance to the wall, m)
  double P;  // its variance (m^2). std = sqrt(P). Big P = "I don't really know".
};

// prior = what we believed before the reading
// z     = the sensor reading
// R     = the sensor's noise variance (how much to distrust it)
// H = 1 here: the sensor measures the state directly.
//
// "const Estimate1D &" = pass by reference (no copy) and promise not to change it.
// "inline" = allowed to live in a header that several .cpp files include.
inline Estimate1D kalman_update_1d(const Estimate1D & prior, double z, double R)
{
  // Gain K in [0, 1]: what fraction of the surprise (z - x) to believe.
  //   P >> R (we're unsure, sensor is good) -> K near 1, follow the sensor
  //   P << R (we're sure, sensor is noisy)  -> K near 0, mostly ignore it
  const double K = prior.P / (prior.P + R);

  Estimate1D post;                              // "posterior" = after the reading
  post.x = prior.x + K * (z - prior.x);         // move K of the way toward the reading
  post.P = (1 - K) * prior.P;                   // uncertainty always shrinks (1 - K < 1)
  return post;
}
// Q0 check: P 0.04, R 0.01 -> K 0.8, x 1.00 -> 1.16, P -> 0.008. (Test 1)

// =========================== 2) Matrix version ===========================
// Same idea, but the state is a vector and the sensor may see only part of it.
//
// Sizes (n states, m measurements):
//   x : n x 1   state                     e.g. [x, y, theta, v, w], n = 5
//   P : n x n   state covariance          diagonal = variances, off-diagonal = correlations
//   z : m x 1   sensor reading
//   H : m x n   measurement matrix        "which states, in what mix, does the sensor see?"
//   R : m x m   sensor noise covariance   diagonal = sensor variances (gyro: about 3.8e-6)
//
// x and P are passed by NON-const reference ("&"): the function changes the caller's
// x and P in place, so nothing is returned (void).
inline void kalman_update(
  Eigen::VectorXd & x, Eigen::MatrixXd & P,
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R)
{
  // Innovation (m x 1): the surprise. H * x is what the sensor SHOULD read if our state
  // were right; y is how far off the actual reading is. Scalar version: (z - x).
  const Eigen::VectorXd y = z - H * x;

  // Innovation covariance (m x m): how big we expect the surprise to be.
  // H P H^T = our own uncertainty, seen through the sensor's eyes; + R = the sensor's noise.
  // Scalar version: (P + R).
  const Eigen::MatrixXd S = H * P * H.transpose() + R;

  // Kalman gain (n x m): maps a surprise in measurement space back onto EVERY state.
  // P H^T picks out how each state co-varies with what was measured, so a state that the
  // sensor can't see still moves if P says it is correlated with one it can (Test 4).
  // Scalar version: P / (P + R). (inverse() is fine for our tiny 1x1 / 2x2 S.)
  const Eigen::MatrixXd K = P * H.transpose() * S.inverse();

  // Corrected state: prior + gain * surprise. Scalar version: x + K (z - x).
  x = x + K * y;

  // Corrected covariance. I = n x n identity (the matrix "1").
  // Scalar version: (1 - K) P. Uncertainty shrinks for the measured states and for
  // anything correlated with them; uncorrelated states keep their P (Test 3).
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(x.size(), x.size());
  P = (I - K * H) * P;
}
// Note for later: (I - K H) P can slowly lose symmetry from rounding over thousands of
// updates. If NEES looks odd in step 8, the fix is the "Joseph form"; not needed yet.

}  // namespace trex_estimation

// Eigen cheat sheet:
//   A * B            matrix product (inner sizes must match, or Eigen asserts at runtime)
//   A.transpose()    A^T
//   A.inverse()      A^-1
//   MatrixXd::Identity(n, n)   n x n identity
//   VectorXd / MatrixXd        sizes chosen at runtime ("X" = dynamic)
