// Unit tests: the C++ must reproduce numbers worked out by hand.
#include <gtest/gtest.h>
#include "trex_estimation/kalman_update.hpp"

using trex_estimation::Estimate1D;
using trex_estimation::kalman_update_1d;
using trex_estimation::kalman_update;

// Paper exercise Q0: prior 1.00 (P 0.04), reading 1.20 (R 0.01) -> 1.16, 0.008
TEST(KalmanUpdate, ScalarMatchesPaperQ0)
{
  Estimate1D post = kalman_update_1d({1.00, 0.04}, 1.20, 0.01);
  EXPECT_NEAR(post.x, 1.16, 1e-12);
  EXPECT_NEAR(post.P, 0.008, 1e-12);
}

// Same problem with 1x1 matrices: the matrix formula must give the same answer.
TEST(KalmanUpdate, MatrixOneByOneMatchesScalar)
{
  Eigen::VectorXd x(1); x << 1.00;
  Eigen::MatrixXd P(1, 1); P << 0.04;
  Eigen::VectorXd z(1); z << 1.20;
  Eigen::MatrixXd H(1, 1); H << 1.0;
  Eigen::MatrixXd R(1, 1); R << 0.01;
  kalman_update(x, P, z, H, R);
  EXPECT_NEAR(x(0), 1.16, 1e-12);
  EXPECT_NEAR(P(0, 0), 0.008, 1e-12);
}

// Two states [position, velocity], we only measure velocity: H = [0 1], R = 1, z = 3.
// No correlation in P -> position must NOT move.
TEST(KalmanUpdate, UncorrelatedStateIsUntouched)
{
  Eigen::VectorXd x(2); x << 0.0, 1.0;
  Eigen::MatrixXd P(2, 2); P << 4.0, 0.0,
                               0.0, 1.0;
  Eigen::VectorXd z(1); z << 3.0;
  Eigen::MatrixXd H(1, 2); H << 0.0, 1.0;
  Eigen::MatrixXd R(1, 1); R << 1.0;
  kalman_update(x, P, z, H, R);
  EXPECT_NEAR(x(0), 0.0, 1e-12);
  EXPECT_NEAR(x(1), 2.0, 1e-12);
  EXPECT_NEAR(P(0, 0), 4.0, 1e-12);
  EXPECT_NEAR(P(1, 1), 0.5, 1e-12);
}

// Same, but position and velocity are correlated (P off-diagonal = 1).
// Now measuring velocity ALSO moves position: the "off-diagonal" note from paper Q5a.
TEST(KalmanUpdate, CorrelationMovesUnmeasuredState)
{
  Eigen::VectorXd x(2); x << 0.0, 1.0;
  Eigen::MatrixXd P(2, 2); P << 4.0, 1.0,
                               1.0, 1.0;
  Eigen::VectorXd z(1); z << 3.0;
  Eigen::MatrixXd H(1, 2); H << 0.0, 1.0;
  Eigen::MatrixXd R(1, 1); R << 1.0;
  kalman_update(x, P, z, H, R);
  EXPECT_NEAR(x(0), 1.0, 1e-12);   // moved, although we never measured it
  EXPECT_NEAR(x(1), 2.0, 1e-12);
  EXPECT_NEAR(P(0, 0), 3.5, 1e-12);
  EXPECT_NEAR(P(0, 1), 0.5, 1e-12);
  EXPECT_NEAR(P(1, 1), 0.5, 1e-12);
}
