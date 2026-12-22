#include "qcx/correlation/two_site_function.hpp"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace {

using qcx::correlation::EvaluateTwoSiteFunction;

struct Reference {
    double sigma;
    double value;
};

// -(s^2 / 2) 4F3(1/2, 1, 1, 3/2; 2, 3/4, 5/4; -s^2 / 4), evaluated with mpmath
// at 30 digits: the hypergeometric form of the same function.
constexpr std::array<Reference, 6> kReferences = {{
    {0.1, -0.004995007921967908},
    {1.0, -0.45671846740025585},
    {3.0, -2.7148669615780756},
    {10.0, -10.952846942463609},
    {1.0e2, -103.53305739961274},
    {1.0e6, -1000012.8154895052},
}};

TEST(TwoSiteFunction, MatchesTheHypergeometricForm) {
    for (const Reference& reference : kReferences)
    {
        EXPECT_NEAR(EvaluateTwoSiteFunction(reference.sigma).value / reference.value, 1.0, 5e-15);
    }
}

TEST(TwoSiteFunction, IsOddAndVanishesAtZero) {
    EXPECT_EQ(EvaluateTwoSiteFunction(0.0).value, 0.0);
    EXPECT_EQ(EvaluateTwoSiteFunction(-3.0).value, -EvaluateTwoSiteFunction(3.0).value);
    EXPECT_EQ(EvaluateTwoSiteFunction(-3.0).derivative, EvaluateTwoSiteFunction(3.0).derivative);
}

TEST(TwoSiteFunction, DerivativeMatchesCentralDifference) {
    for (const double sigma : {0.05, 0.7, 2.0, 9.0, 300.0})
    {
        const double h = 1e-5 * sigma;
        const double difference =
            (EvaluateTwoSiteFunction(sigma + h).value - EvaluateTwoSiteFunction(sigma - h).value) /
            (2.0 * h);
        EXPECT_NEAR(EvaluateTwoSiteFunction(sigma).derivative, difference, 1e-9);
    }
}

// The defining property. Two sites with gap D and repulsion U: the response
// eigenvalue is s0 D^2 / (D^2 + w^2), s0 = U / D, and the exact correlation
// energy is D (1 - sqrt(1 + (U / 2 D)^2)). Holds at every coupling.
TEST(TwoSiteFunction, ReproducesTheExactTwoSiteEnergy) {
    constexpr double kStep = 0.05;

    for (const double coupling : {0.1, 1.0, 4.0, 20.0, 200.0})
    {
        double energy = 0.0;

        // w = sinh(pi/2 sinh(t)): double-exponential rule on the whole line.
        for (int i = -90; i <= 90; ++i)
        {
            const double t = kStep * i;
            const double inner = 0.5 * std::numbers::pi * std::sinh(t);
            const double frequency = std::sinh(inner);
            const double jacobian = 0.5 * std::numbers::pi * std::cosh(t) * std::cosh(inner);
            const double sigma = coupling / (1.0 + frequency * frequency);

            if (std::isfinite(jacobian) && sigma > 0.0)
            {
                energy += kStep * jacobian * EvaluateTwoSiteFunction(sigma).value /
                          (2.0 * std::numbers::pi);
            }
        }

        const double exact = 1.0 - std::sqrt(1.0 + 0.25 * coupling * coupling);
        EXPECT_NEAR(energy / exact, 1.0, 1e-12) << "coupling " << coupling;
    }
}

// The electrons left unpaired in the exact two-site ground state: one minus
// the square of half the difference of its natural occupations.
TEST(TwoSiteFunction, UnpairedResponseReproducesTheExactUnpairedElectrons) {
    constexpr double kStep = 0.05;

    for (const double coupling : {0.1, 1.0, 5.0, 40.0})
    {
        double sum = 0.0;

        for (int i = -90; i <= 90; ++i)
        {
            const double t = kStep * i;
            const double inner = 0.5 * std::numbers::pi * std::sinh(t);
            const double frequency = std::sinh(inner);
            const double jacobian = 0.5 * std::numbers::pi * std::cosh(t) * std::cosh(inner);
            const double lorentzian = 1.0 / (1.0 + frequency * frequency);

            if (std::isfinite(jacobian) && lorentzian > 0.0)
            {
                sum += kStep * jacobian * lorentzian *
                       qcx::correlation::EvaluateUnpairedResponse(coupling * lorentzian) /
                       std::numbers::pi;
            }
        }

        const double x = 0.5 * coupling;
        EXPECT_NEAR(sum, -x * x / (1.0 + x * x), 1e-12) << "coupling " << coupling;
    }
}

} // namespace
