#include "qcx/correlation/molecular_static_correlation.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "water_reference.hpp"

#include <Eigen/Core>
#include <array>
#include <gtest/gtest.h>
#include <vector>

namespace {

using qcx::correlation::ComputeStaticCorrelation;
using qcx::correlation::testing::kWaterOccupied;
using qcx::correlation::testing::MakeWater;

// Reference values: an independent numpy implementation over the FULL pair
// space (95 pairs) with PySCF integrals, the Hartree-Fock Fock matrix as the
// gap operator and STO-3G as the reference basis of the valence orbitals.
struct Case {
    double scale;
    double hartreeFock;
    double energy;
    std::array<std::array<double, 3>, 2> points;
    std::array<double, 2> shifts;
};

class WaterStaticCorrelation : public ::testing::TestWithParam<Case> {};

TEST_P(WaterStaticCorrelation, MatchesTheFullPairSpace) {
    const Case reference = GetParam();
    const auto water = MakeWater(reference.scale);
    ASSERT_TRUE(water.has_value());
    EXPECT_NEAR(water->energy, reference.hartreeFock, 1e-8);
    const auto correlation = ComputeStaticCorrelation(water->molecule,
                                                      water->basis,
                                                      water->minimalBasis,
                                                      water->builder,
                                                      water->coefficients,
                                                      kWaterOccupied,
                                                      water->fock);
    ASSERT_TRUE(correlation.has_value()) << correlation.error().message;

    // Two hydrogens share electrons with one oxygen: two shared occupied and
    // two shared virtual orbitals, in any basis set.
    EXPECT_EQ(correlation->result.pairAmplitudes.rows(), 4);
    EXPECT_NEAR(correlation->result.energy, reference.energy, 1e-7);

    const auto evaluator = qcx::grid::AoEvaluator::Create(water->molecule, water->basis);
    ASSERT_TRUE(evaluator.has_value());

    for (std::size_t i = 0; i < reference.points.size(); ++i)
    {
        std::vector<double> values(evaluator->AOCount());
        evaluator->Evaluate(reference.points[i], values);
        const Eigen::Map<const Eigen::VectorXd> basisValues(
            values.data(), static_cast<Eigen::Index>(values.size()));
        EXPECT_NEAR(correlation->PairDensityShift(basisValues), reference.shifts[i], 1e-8);
    }
}

INSTANTIATE_TEST_SUITE_P(Geometries,
                         WaterStaticCorrelation,
                         ::testing::Values(Case{.scale = 1.0,
                                                .hartreeFock = -76.0267986975,
                                                .energy = -0.0212985511,
                                                .points = {{{0.6, 0.5, 0.1}, {0.0, 0.4, 0.3}}},
                                                .shifts = {-6.6503e-4, -6.5805e-4}},
                                           Case{.scale = 1.8,
                                                .hartreeFock = -75.6813101219,
                                                .energy = -0.0755715865,
                                                .points = {{{1.08, 0.9, 0.18}, {0.0, 0.72, 0.54}}},
                                                .shifts = {-9.44654201e-05, -6.61702705e-04}}));

TEST(EffectiveSpinPolarisation, CoversTheClosedAndTheOpenShell) {
    using qcx::correlation::EffectiveSpinPolarisation;
    EXPECT_EQ(EffectiveSpinPolarisation(0.0, -1.0), 0.0);
    EXPECT_EQ(EffectiveSpinPolarisation(2.0, 0.0), 0.0);
    EXPECT_EQ(EffectiveSpinPolarisation(2.0, -1.0), 1.0);
    EXPECT_NEAR(EffectiveSpinPolarisation(2.0, -0.36), 0.6, 1e-15);
}

} // namespace
