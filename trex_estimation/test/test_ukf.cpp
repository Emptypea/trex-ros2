// Unit tests for the UKF (Project 2, step 13). Like test_ekf.cpp: every expected number is worked out by hand
// (paper exercise 9, constants T1-T3 below) or by an independent method (Monte Carlo with 200 000 samples), never copied from the code's output.
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <random>

#include "trex_estimation/ekf.hpp"
#include "trex_estimation/ukf.hpp"

using trex_estimation::Ekf;
using trex_estimation::EkfParams;
using trex_estimation::Ukf;
using trex_estimation::UkfParams;
using namespace trex_estimation;   // kX, kY, kTheta, kV, kW, kB, kStateSize

namespace
{
const double kThirtyDeg = M_PI / 6.0;

// T1-T3: hand answers from paper exercise 9, Q3 (4 decimals), filled 2026-12-17 from my paper, NOT from the code's output:
// the whole point of test 3 is that an independent method (your pen) agrees with the code. NAN makes the test fail
// until they are filled in. Tolerance 1e-4 in test 3 = "agrees to the 4 decimals I worked by hand".
const double kHandUkfX = 0.8721;  // T1 (Q3b): -1*1 + (10/6)*1 + (2/6)*cos 51.96 deg. UKF mean forward distance x for the cos example (n = 6, kappa = -3), m
const double kHandUkfPyy = 0.2068;   // T2 (Q3c): (2/6)*sin^2 51.96 deg. UKF sideways variance P_yy, m^2
const double kHandEkfPyy = 0.2742;   // T3 (Q3d): EKF sideways variance P_yy = (v dt)^2 * (30 deg in rad)^2, m^2

// The thread's example: at the origin, heading 0 +- 30 deg, v = 1 m/s, everything else known almost exactly.
// With dt = 1 s the robot drives 1 m. Q only touches v, w and b, so it doesn't change x or y.
void cos_example(Eigen::VectorXd & x, Eigen::MatrixXd & P)
{
  x = Eigen::VectorXd::Zero(kStateSize);
  x(kV) = 1.0;
  P = 1e-12 * Eigen::MatrixXd::Identity(kStateSize, kStateSize);
  P(kTheta, kTheta) = kThirtyDeg * kThirtyDeg;
}

// trex while driving: heading known to ~0.1 deg, v to 1 cm/s, one 10 ms step.
void trex_drive(Eigen::VectorXd & x, Eigen::MatrixXd & P)
{
  x = Eigen::VectorXd(kStateSize);
  x << 1.0, 2.0, 0.3, 0.4, 0.1, 0.01;
  P = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
  P(kX, kX) = 1e-4;
  P(kY, kY) = 1e-4;
  P(kTheta, kTheta) = std::pow(0.1 * M_PI / 180.0, 2);
  P(kV, kV) = 1e-4;
  P(kW, kW) = 1e-4;
  P(kB, kB) = 1e-8;
  P(kX, kTheta) = P(kTheta, kX) = 2e-7;   // some correlation, as a real P has
}
}  // namespace

// 1. Weights (paper exercise 9, Q2b): n = 6, kappa = -3 -> W_0 = -1, side points 1/6; 1D example n = 1, kappa = 2 -> 2/3, 1/6.
TEST(Ukf, WeightsMatchPaper)
{
  const Eigen::VectorXd W = Ukf::weights(6, -3.0);
  ASSERT_EQ(W.size(), 13);
  EXPECT_NEAR(W(0), -1.0, 1e-12);
  for (int i = 1; i < 13; ++i) {
    EXPECT_NEAR(W(i), 1.0 / 6.0, 1e-12);
  }
  EXPECT_NEAR(W.sum(), 1.0, 1e-12);
  const Eigen::VectorXd W1 = Ukf::weights(1, 2.0);
  EXPECT_NEAR(W1(0), 2.0 / 3.0, 1e-12);
  EXPECT_NEAR(W1(1), 1.0 / 6.0, 1e-12);
}

// 2. Round trip: sigma points of (x, P), recombined with no motion, give back x and P. Theta = 3.1 rad, so some points
// cross +pi; they are wrapped (as motion_model does) before recombining, to test the angle handling.
TEST(Ukf, SigmaPointsRoundTrip)
{
  Eigen::VectorXd x(kStateSize);
  x << 1.0, -2.0, 3.1, 0.4, -0.2, 0.01;
  Eigen::MatrixXd A = Eigen::MatrixXd::Random(kStateSize, kStateSize) * 0.1;
  Eigen::MatrixXd P = A * A.transpose() + 1e-3 * Eigen::MatrixXd::Identity(kStateSize, kStateSize);
  Eigen::MatrixXd X;
  ASSERT_TRUE(Ukf::sigma_points(x, P, -3.0, X));
  ASSERT_EQ(X.cols(), 13);
  bool crossed = false;
  for (int i = 0; i < X.cols(); ++i) {
    crossed = crossed || X(kTheta, i) > M_PI;
    X(kTheta, i) = Ekf::wrap_angle(X(kTheta, i));
  }
  EXPECT_TRUE(crossed);   // otherwise the test doesn't test the wrap
  Eigen::VectorXd xr;
  Eigen::MatrixXd Pr;
  Ukf::recombine(X, Ukf::weights(kStateSize, -3.0), xr, Pr);
  EXPECT_NEAR(xr(kTheta), 3.1, 1e-9);
  EXPECT_LT((xr - x).norm(), 1e-9);
  EXPECT_LT((Pr - P).norm(), 1e-9);
}

// 3. The cos example by hand (paper exercise 9, Q1 and Q3), numbers T1-T3 at the top.
// The EKF says x = 1 exactly (the slope of cos at 0 is 0).
TEST(Ukf, CosExampleMatchesHand)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  cos_example(x, P);
  EkfParams p;
  Ukf ukf(p, UkfParams{});
  ukf.init(x, P);
  ukf.predict(1.0);
  EXPECT_NEAR(ukf.state()(kX), kHandUkfX, 1e-4);
  EXPECT_NEAR(ukf.state()(kY), 0.0, 1e-9);
  EXPECT_NEAR(ukf.covariance()(kY, kY), kHandUkfPyy, 1e-4);
  Ekf ekf(p);
  ekf.init(x, P);
  ekf.predict(1.0);
  EXPECT_NEAR(ekf.state()(kX), 1.0, 1e-9);
  EXPECT_NEAR(ekf.covariance()(kY, kY), kHandEkfPyy, 1e-4);
}

// 4. Same example against Monte Carlo: 200 000 headings drawn from N(0, 30 deg), each pushed through motion_model.
// Truth (in closed form, to check the MC): E[cos] = exp(-s^2/2) = 0.8719, var(sin) = (1 - exp(-2 s^2))/2 = 0.2110.
TEST(Ukf, CosExampleMatchesMonteCarlo)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  cos_example(x, P);
  std::mt19937 rng(42);
  std::normal_distribution<double> heading(0.0, kThirtyDeg);
  const int N = 200000;
  double sx = 0.0, sy = 0.0, syy = 0.0;
  for (int k = 0; k < N; ++k) {
    Eigen::VectorXd s = x;
    s(kTheta) = heading(rng);
    const Eigen::VectorXd sn = Ekf::motion_model(s, 1.0);
    sx += sn(kX);
    sy += sn(kY);
    syy += sn(kY) * sn(kY);
  }
  const double mc_x = sx / N;
  const double mc_yy = syy / N - (sy / N) * (sy / N);
  EXPECT_NEAR(mc_x, 0.8719, 3e-3);   // the MC itself is right
  EXPECT_NEAR(mc_yy, 0.2110, 3e-3);
  EkfParams p;
  Ukf ukf(p, UkfParams{});
  ukf.init(x, P);
  ukf.predict(1.0);
  Ekf ekf(p);
  ekf.init(x, P);
  ekf.predict(1.0);
  EXPECT_NEAR(ukf.state()(kX), mc_x, 0.01);                          // UKF mean within 1 cm of 87 cm
  EXPECT_GT(std::abs(ekf.state()(kX) - mc_x), 0.1);                  // EKF mean off by > 10 cm
  EXPECT_NEAR(ukf.covariance()(kY, kY), mc_yy, 0.05 * mc_yy);       // UKF sideways variance within 5 %
  EXPECT_GT(std::abs(ekf.covariance()(kY, kY) - mc_yy), 0.2 * mc_yy);  // EKF's > 20 % off
}

// 5. trex while driving: heading known to 0.1 deg, so cos/sin are almost straight across P. UKF and EKF must agree.
// Paper exercise 9, Q4: the mean differs by about v dt sigma^2 / 2 = 0.4 * 0.01 * 1.5e-6 / 2 = 3e-9 m per step.
TEST(Ukf, MatchesEkfWhenNearlyLinear)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  trex_drive(x, P);
  EkfParams p;
  Ukf ukf(p, UkfParams{});
  Ekf ekf(p);
  ukf.init(x, P);
  ekf.init(x, P);
  ukf.predict(0.01);
  ekf.predict(0.01);
  EXPECT_LT((ukf.state() - ekf.state()).cwiseAbs().maxCoeff(), 1e-8);
  EXPECT_LT((ukf.covariance() - ekf.covariance()).cwiseAbs().maxCoeff(), 1e-9);
}

// 6. predict_accel: v moves by a_x dt exactly (linear in a_x), and near-linear it matches Ekf::predict_accel.
TEST(Ukf, PredictAccelMatchesEkf)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  trex_drive(x, P);
  EkfParams p;
  Ukf ukf(p, UkfParams{});
  Ekf ekf(p);
  ukf.init(x, P);
  ekf.init(x, P);
  ukf.predict_accel(0.01, 2.0);
  ekf.predict_accel(0.01, 2.0);
  EXPECT_NEAR(ukf.state()(kV), 0.4 + 2.0 * 0.01, 1e-12);
  EXPECT_LT((ukf.state() - ekf.state()).cwiseAbs().maxCoeff(), 1e-8);
  EXPECT_LT((ukf.covariance() - ekf.covariance()).cwiseAbs().maxCoeff(), 1e-9);
}

// 7. The node holds a std::unique_ptr<Ekf>. Through that pointer a Ukf must still run the UKF predict. If `virtual`
// were missing in ekf.hpp, this would silently run the EKF predict (x = 1.0) and the bag comparison would "tie" perfectly.
TEST(Ukf, VirtualDispatchThroughEkfPointer)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  cos_example(x, P);
  std::unique_ptr<Ekf> f = std::make_unique<Ukf>(EkfParams{}, UkfParams{});
  f->init(x, P);
  f->predict(1.0);
  EXPECT_NEAR(f->state()(kX), kHandUkfX, 1e-4);
}

// 8. A P that is not positive definite: Cholesky fails, predict falls back to the EKF predict and counts it.
TEST(Ukf, CholeskyFailureFallsBackAndCounts)
{
  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  trex_drive(x, P);
  P(kV, kV) = -1e-4;   // impossible for a real covariance
  EkfParams p;
  Ukf ukf(p, UkfParams{});
  Ekf ekf(p);
  ukf.init(x, P);
  ekf.init(x, P);
  ukf.predict(0.01);
  ekf.predict(0.01);
  EXPECT_EQ(ukf.llt_failures(), 1);
  EXPECT_LT((ukf.state() - ekf.state()).norm(), 1e-12);
  EXPECT_LT((ukf.covariance() - ekf.covariance()).norm(), 1e-12);
}
