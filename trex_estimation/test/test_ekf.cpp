// Unit tests for the EKF. Every expected number is worked out by hand (paper exercises)
// or by an independent method (finite differences), never copied from the code's output.
#include <gtest/gtest.h>

#include <cmath>

#include "trex_estimation/ekf.hpp"

using trex_estimation::Ekf;
using trex_estimation::EkfParams;
using namespace trex_estimation;   // kX, kY, kTheta, kV, kW

namespace
{
Eigen::VectorXd paper_q3_state()
{
  Eigen::VectorXd x(5);
  x << 1.0, 2.0, M_PI / 2.0, 0.4, 0.5;
  return x;
}
}  // namespace

// 1. f(x, dt) reproduces paper Q3a.
TEST(Ekf, MotionModelMatchesPaperQ3)
{
  const Eigen::VectorXd xn = Ekf::motion_model(paper_q3_state(), 0.01);
  EXPECT_NEAR(xn(kX), 1.0, 1e-12);
  EXPECT_NEAR(xn(kY), 2.004, 1e-12);
  EXPECT_NEAR(xn(kTheta), M_PI / 2.0 + 0.005, 1e-12);
  EXPECT_NEAR(xn(kV), 0.4, 1e-12);
  EXPECT_NEAR(xn(kW), 0.5, 1e-12);
}

// 2. F reproduces paper Q3b.
TEST(Ekf, JacobianMatchesPaperQ3)
{
  const Eigen::MatrixXd F = Ekf::jacobian(paper_q3_state(), 0.01);
  Eigen::MatrixXd expected(5, 5);
  expected << 1, 0, -0.004, 0,    0,
              0, 1,  0,     0.01, 0,
              0, 0,  1,     0,    0.01,
              0, 0,  0,     1,    0,
              0, 0,  0,     0,    1;
  EXPECT_TRUE(F.isApprox(expected, 1e-9)) << "F =\n" << F;
}

// 3. F agrees with a numerical derivative at a "random" state:
//    nudge each state by h, see how f changes, divide by h. Catches sign/index mistakes.
TEST(Ekf, JacobianMatchesFiniteDifferences)
{
  Eigen::VectorXd x(5);
  x << 0.3, -1.2, 0.7, 0.55, -0.8;
  const double dt = 0.02;
  const double h = 1e-6;
  const Eigen::MatrixXd F = Ekf::jacobian(x, dt);
  for (int j = 0; j < 5; ++j) {
    Eigen::VectorXd xp = x, xm = x;
    xp(j) += h;
    xm(j) -= h;
    const Eigen::VectorXd col = (Ekf::motion_model(xp, dt) - Ekf::motion_model(xm, dt)) / (2 * h);
    for (int i = 0; i < 5; ++i) {
      EXPECT_NEAR(F(i, j), col(i), 1e-6) << "F(" << i << "," << j << ")";
    }
  }
}

// 4. Paper exercise 2 (covariance predict by hand): only w is uncertain (P_ww = 0.01),
//    no process noise, dt = 0.01  ->  P_theta_theta = dt^2 * 0.01 = 1e-6,
//    P_theta_w = dt * 0.01 = 1e-4, and P stays symmetric.
TEST(Ekf, PredictCovarianceMatchesHand)
{
  EkfParams p;
  p.accel_std = 0.0;
  p.ang_accel_std = 0.0;
  Ekf ekf(p);
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(5);
  x0(kV) = 0.4;
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Zero(5, 5);
  P0(kW, kW) = 0.01;
  ekf.init(x0, P0);
  ekf.predict(0.01);
  const Eigen::MatrixXd & P = ekf.covariance();
  EXPECT_NEAR(P(kTheta, kTheta), 1e-6, 1e-15);
  EXPECT_NEAR(P(kTheta, kW), 1e-4, 1e-15);
  EXPECT_NEAR(P(kW, kTheta), 1e-4, 1e-15);
  EXPECT_NEAR(P(kW, kW), 0.01, 1e-15);
  EXPECT_TRUE(P.isApprox(P.transpose()));
}

// 5. Heading wraps: spinning at 1 rad/s for 4 s ends at 4 - 2*pi = -2.2832 rad, not 4.0.
TEST(Ekf, HeadingWraps)
{
  Ekf ekf(EkfParams{});
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(5);
  x0(kW) = 1.0;
  ekf.init(x0, Eigen::MatrixXd::Identity(5, 5) * 1e-6);
  for (int k = 0; k < 400; ++k) {
    ekf.predict(0.01);
    ekf.update_odom(0.0, 1.0);
    ekf.update_gyro(1.0);
  }
  EXPECT_NEAR(ekf.state()(kTheta), 4.0 - 2.0 * M_PI, 1e-6);
  EXPECT_LE(ekf.state()(kTheta), M_PI);
  EXPECT_GT(ekf.state()(kTheta), -M_PI);
}

// 6. Straight line: 10 s of odometry saying v = 0.4, w = 0 -> about (4.0, 0), heading 0.
TEST(Ekf, StraightDrive)
{
  Ekf ekf(EkfParams{});
  ekf.init(Eigen::VectorXd::Zero(5), Eigen::MatrixXd::Identity(5, 5) * 1e-6);
  for (int k = 0; k < 1000; ++k) {
    ekf.predict(0.01);
    ekf.update_odom(0.4, 0.0);
    ekf.update_gyro(0.0);
  }
  EXPECT_NEAR(ekf.state()(kX), 4.0, 0.01);   // first steps start from v = 0, so a little short
  EXPECT_NEAR(ekf.state()(kY), 0.0, 1e-9);
  EXPECT_NEAR(ekf.state()(kTheta), 0.0, 1e-9);
  EXPECT_NEAR(ekf.state()(kV), 0.4, 1e-6);
}

// 7. Slip: wheels claim w = 1.1, gyro says 1.0. The gyro's R is 100x smaller,
//    so the fused w must sit right next to 1.0 (hand estimate: about 1.001).
TEST(Ekf, TrustsGyroOverSlippingWheels)
{
  Ekf ekf(EkfParams{});
  ekf.init(Eigen::VectorXd::Zero(5), Eigen::MatrixXd::Identity(5, 5) * 1e-2);
  for (int k = 0; k < 200; ++k) {
    ekf.predict(0.01);
    ekf.update_odom(0.0, 1.1);
    ekf.update_gyro(1.0);
  }
  EXPECT_NEAR(ekf.state()(kW), 1.0, 0.005);
}
