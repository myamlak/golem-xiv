#include "qcx/correlation/hole_moment.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

namespace {

using qcx::correlation::HoleMoment;
using qcx::correlation::MakeLocalOscillator;
using qcx::correlation::OrbitalMoments;
using qcx::correlation::OscillatorFieldEnergy;

// One doubly occupied normalised Gaussian exp(-a |r - c|^2): density variance
// 1 / (4 a) per direction. The hole is the orbital density itself, so the
// second moment about r is sigma^2 + (r - c)(r - c), and half of its average
// over the hole is sigma^2 at every point.
TEST(HoleMoment, OneGaussianOrbital) {
    constexpr double kExponent = 0.8;
    constexpr double kVariance = 0.25 / kExponent;
    const Eigen::Vector3d centre(0.3, -0.2, 0.5);
    const double norm = std::pow(2.0 * kExponent / std::numbers::pi, 0.75);
    OrbitalMoments moments;

    for (int a = 0; a < 3; ++a)
    {
        moments.dipole[a] = Eigen::MatrixXd::Constant(1, 1, centre(a));

        for (int b = 0; b < 3; ++b)
        {
            moments.second[a][b] =
                Eigen::MatrixXd::Constant(1, 1, centre(a) * centre(b) + (a == b ? kVariance : 0.0));
        }
    }

    auto hole = HoleMoment::Create(moments);
    ASSERT_TRUE(hole.has_value());
    const auto orbital = [&](const Eigen::Vector3d& r) {
        return Eigen::VectorXd(
            Eigen::VectorXd::Constant(1, norm * std::exp(-kExponent * (r - centre).squaredNorm())));
    };
    const Eigen::Vector3d probe(1.0, 0.4, -0.6);
    const Eigen::Vector3d offset = probe - centre;
    const Eigen::Matrix3d expected =
        kVariance * Eigen::Matrix3d::Identity() + offset * offset.transpose();
    EXPECT_LT((hole->Local(probe, orbital(probe)) - expected).norm(), 1e-13);

    // A uniform cubic grid integrates a Gaussian to machine precision.
    constexpr double kSpacing = 0.35;

    for (int i = -14; i <= 14; ++i)
    {
        for (int j = -14; j <= 14; ++j)
        {
            for (int k = -14; k <= 14; ++k)
            {
                const Eigen::Vector3d r = centre + kSpacing * Eigen::Vector3d(i, j, k);
                hole->Accumulate(kSpacing * kSpacing * kSpacing, r, orbital(r));
            }
        }
    }

    const Eigen::Matrix3d averaged = hole->Averaged(orbital(probe));
    EXPECT_LT((averaged - kVariance * Eigen::Matrix3d::Identity()).norm(), 1e-10);

    const auto oscillator = MakeLocalOscillator(averaged, 0.5);
    EXPECT_NEAR(oscillator.frequencies(0), 0.5 / kVariance, 1e-9);
    EXPECT_NEAR(oscillator.cloudVariance, kVariance + 1.0, 1e-9);
    EXPECT_NEAR(oscillator.Susceptibility(0.0)(1, 1), 4.0 * kVariance * kVariance, 1e-8);
}

// Two oscillators coupled through one auxiliary function reduce to a scalar:
// M(u) = c / (w^2 + u^2) gives E = (sqrt(w^2 + c) - w - c / (2 w)) / 2.
TEST(OscillatorFieldEnergy, OneCoupledMode) {
    constexpr double kFrequency = 0.7;
    constexpr double kCoupling = 0.9;
    constexpr int kNodes = 400;
    std::vector<Eigen::MatrixXd> couplings;
    std::vector<double> weights;

    // u = tan(theta) maps the half line to a finite interval; midpoint rule.
    for (int i = 0; i < kNodes; ++i)
    {
        const double step = 0.5 * std::numbers::pi / kNodes;
        const double u = std::tan(step * (i + 0.5));
        couplings.push_back(
            Eigen::MatrixXd::Constant(1, 1, kCoupling / (kFrequency * kFrequency + u * u)));
        weights.push_back(step * (1.0 + u * u));
    }

    const auto energy = OscillatorFieldEnergy(Eigen::MatrixXd::Identity(1, 1), couplings, weights);
    ASSERT_TRUE(energy.has_value());
    const double exact = 0.5 * (std::sqrt(kFrequency * kFrequency + kCoupling) - kFrequency -
                                0.5 * kCoupling / kFrequency);
    EXPECT_NEAR(*energy, exact, 1e-10);
}

} // namespace
