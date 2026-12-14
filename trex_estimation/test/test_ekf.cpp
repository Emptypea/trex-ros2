// Unit tests for the EKF. Step 8: 6 states (bias b added); tests 1-7 adapted, tests 8-12 new. Every expected number is worked out by hand (paper exercises)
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
  Eigen::VectorXd x(kStateSize);
  x << 1.0, 2.0, M_PI / 2.0, 0.4, 0.5, 0.01;   // step 8: + a bias, which the motion must not change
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
  EXPECT_NEAR(xn(kB), 0.01, 1e-12);   // b is carried over unchanged
}

// 2. F reproduces paper Q3b.
TEST(Ekf, JacobianMatchesPaperQ3)
{
  const Eigen::MatrixXd F = Ekf::jacobian(paper_q3_state(), 0.01);
  Eigen::MatrixXd expected(6, 6);   // step 8: paper ex 4 Q2c, old 5x5 block unchanged + identity for b
  expected << 1, 0, -0.004, 0,    0,    0,
              0, 1,  0,     0.01, 0,    0,
              0, 0,  1,     0,    0.01, 0,
              0, 0,  0,     1,    0,    0,
              0, 0,  0,     0,    1,    0,
              0, 0,  0,     0,    0,    1;
  EXPECT_TRUE(F.isApprox(expected, 1e-9)) << "F =\n" << F;
}

// 3. F agrees with a numerical derivative at a "random" state:
//    nudge each state by h, see how f changes, divide by h. Catches sign/index mistakes.
TEST(Ekf, JacobianMatchesFiniteDifferences)
{
  Eigen::VectorXd x(kStateSize);
  x << 0.3, -1.2, 0.7, 0.55, -0.8, 0.02;
  const double dt = 0.02;
  const double h = 1e-6;
  const Eigen::MatrixXd F = Ekf::jacobian(x, dt);
  for (int j = 0; j < kStateSize; ++j) {
    Eigen::VectorXd xp = x, xm = x;
    xp(j) += h;
    xm(j) -= h;
    const Eigen::VectorXd col = (Ekf::motion_model(xp, dt) - Ekf::motion_model(xm, dt)) / (2 * h);
    for (int i = 0; i < kStateSize; ++i) {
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
  p.gyro_bias_rw_std = 0.0;   // step 8: no Q anywhere, as in the paper
  Ekf ekf(p);
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
  x0(kV) = 0.4;
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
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
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
  x0(kW) = 1.0;
  ekf.init(x0, Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-6);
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
  ekf.init(Eigen::VectorXd::Zero(kStateSize), Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-6);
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
//    Step 8: with a bias state, a steady wheel/gyro disagreement could ALSO be explained as b = -0.1.
//    If b were still unknown (P_bb = 1e-2) the filter would learn exactly that. So this test starts
//    with b already learned at rest (P_bb = 1e-8): then a 2 s disagreement must read as slip, not bias.
TEST(Ekf, TrustsGyroOverSlippingWheels)
{
  Ekf ekf(EkfParams{});
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-2;
  P0(kB, kB) = 1e-8;
  ekf.init(Eigen::VectorXd::Zero(kStateSize), P0);
  for (int k = 0; k < 200; ++k) {
    ekf.predict(0.01);
    ekf.update_odom(0.0, 1.1);
    ekf.update_gyro(1.0);
  }
  EXPECT_NEAR(ekf.state()(kW), 1.0, 0.005);
}

// ---------------- Step 8: the gyro bias (paper exercise 4) ----------------
namespace
{
// Paper ex 4, Q4 prior: at rest, w = b = 0, P_ww = 1e-4, P_bb = 4e-4, P_wb = 0.
// Everything else known almost exactly. No process noise, so only the updates act.
Ekf paper_q4_filter()
{
  EkfParams p;
  p.accel_std = 0.0;
  p.ang_accel_std = 0.0;
  p.gyro_bias_rw_std = 0.0;
  Ekf ekf(p);
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-6;
  P0(kW, kW) = 1e-4;
  P0(kB, kB) = 4e-4;
  ekf.init(Eigen::VectorXd::Zero(kStateSize), P0);
  return ekf;
}
}  // namespace

// 8. Paper ex 4, Q4a: one gyro reading z = 0.01 (R = 4e-6) is shared between w and b by P_ww : P_bb.
TEST(Ekf, GyroUpdateMatchesPaperQ4a)
{
  Ekf ekf = paper_q4_filter();
  ekf.update_gyro(0.01);
  const auto & x = ekf.state();
  const auto & P = ekf.covariance();
  EXPECT_NEAR(x(kW), 1e-4 / 5.04e-4 * 0.01, 1e-9);   // 0.001984
  EXPECT_NEAR(x(kB), 4e-4 / 5.04e-4 * 0.01, 1e-9);   // 0.007937
  EXPECT_NEAR(P(kW, kW), 8.016e-5, 1e-8);
  EXPECT_NEAR(P(kW, kB), -7.937e-5, 1e-8);   // NEGATIVE: only the sum w + b is known (Q4b)
  EXPECT_NEAR(P(kB, kB), 8.254e-5, 1e-8);
}

// 9. Paper ex 4, Q4c: then ZUPT "w = 0" (R = 1e-6). w goes to ~0, and b jumps to ~0.00988
//    although H_zupt has a 0 in the b column: it moves through P_wb.
TEST(Ekf, ZuptMovesBiasThroughCorrelation)
{
  Ekf ekf = paper_q4_filter();
  ekf.update_gyro(0.01);
  ekf.update_zupt();
  EXPECT_NEAR(ekf.state()(kW), 2.44e-5, 1e-6);
  EXPECT_NEAR(ekf.state()(kB), 0.009877, 1e-5);
}

// 10. 10 s at rest with a biased gyro (+0.01), run in the node's order:
//     odometry, gyro, ZUPT, predict. b must be learned and the heading must not drift.
TEST(Ekf, LearnsBiasAtRest)
{
  Ekf ekf(EkfParams{});
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-6;
  P0(kV, kV) = 1e-2;
  P0(kW, kW) = 1e-2;
  P0(kB, kB) = 4e-4;   // the node's start: |b| < ~0.02 rad/s
  ekf.init(Eigen::VectorXd::Zero(kStateSize), P0);
  for (int k = 0; k < 1000; ++k) {
    ekf.update_odom(0.0, 0.0);
    ekf.update_gyro(0.01);
    ekf.update_zupt();
    ekf.predict(0.01);
  }
  EXPECT_NEAR(ekf.bias(), 0.01, 1e-4);                  // S3 needs +-0.002; noise-free data does far better
  EXPECT_LT(std::abs(ekf.state()(kTheta)), 1e-4);       // < 0.006 deg in 10 s (v6 would drift ~5.7 deg)
  EXPECT_LT(std::sqrt(ekf.covariance()(kB, kB)), 2e-4); // the filter KNOWS it has learned b (Q6)
}

// 11. The ZUPT gate starts wide and shrinks to the floor as b is learned.
TEST(Ekf, ZuptGateShrinksAsBiasIsLearned)
{
  Ekf ekf(EkfParams{});
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-6;
  P0(kW, kW) = 1e-2;
  P0(kB, kB) = 4e-4;
  ekf.init(Eigen::VectorXd::Zero(kStateSize), P0);
  EXPECT_NEAR(ekf.zupt_gate(0.006), 3.0 * std::sqrt(4e-4 + 4e-6), 1e-9);   // ~0.0603
  for (int k = 0; k < 1000; ++k) {
    ekf.update_odom(0.0, 0.0);
    ekf.update_gyro(0.01);
    ekf.update_zupt();
    ekf.predict(0.01);
  }
  // 3 x sqrt(P_bb + 0.002^2) can never go below 3 x 0.002 = 0.006, so it lands just above the
  // old fixed gate: the gyro noise alone sets the gate once b is known.
  EXPECT_NEAR(ekf.zupt_gate(0.006), 0.006, 1e-4);
}

// 12. Wheels and motion never touch b: with no gyro, an odometry update and a predict leave b
//     and P_bb alone (apart from the random-walk growth). b is only observable through the gyro.
TEST(Ekf, BiasIgnoredWithoutGyro)
{
  Ekf ekf(EkfParams{});
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
  x0(kB) = 0.005;
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(kStateSize, kStateSize) * 1e-2;
  P0(kB, kB) = 1e-6;
  ekf.init(x0, P0);
  ekf.update_odom(0.4, 0.3);
  ekf.predict(0.01);
  EXPECT_DOUBLE_EQ(ekf.bias(), 0.005);
  const double rw = EkfParams{}.gyro_bias_rw_std;   // the default, whatever it is (1e-5 since S3)
  EXPECT_NEAR(ekf.covariance()(kB, kB), 1e-6 + rw * rw * 0.01, 1e-15);
}
