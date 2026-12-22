#include "qcx/correlation/oscillator_field.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "water_reference.hpp"

#include <Eigen/Core>
#include <array>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

using qcx::correlation::BuildFieldBasis;
using qcx::correlation::ComputeOscillatorField;
using qcx::correlation::SmearedGradients;
using qcx::correlation::testing::kWaterOccupied;
using qcx::correlation::testing::MakeWater;

// Without a cloud the smeared gradients are the plain ones, in the function
// order and normalisation of the integral code.
TEST(OscillatorField, PointCloudGradientsMatchTheEvaluator) {
    const auto water = MakeWater(1.0);
    ASSERT_TRUE(water.has_value());
    const auto basis = BuildFieldBasis(water->molecule, {});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto evaluator = qcx::grid::AoEvaluator::Create(water->molecule, *basis);
    ASSERT_TRUE(evaluator.has_value());
    const std::array<double, 3> point = {0.4, -0.3, 0.7};
    std::vector<double> values(evaluator->AOCount());
    std::vector<double> gradients(3 * evaluator->AOCount());
    evaluator->EvaluateGradients(point, values, gradients);
    const Eigen::MatrixX3d smeared = SmearedGradients(water->molecule, *basis, point, 0.0);
    ASSERT_EQ(smeared.rows(), static_cast<Eigen::Index>(evaluator->AOCount()));

    for (Eigen::Index i = 0; i < smeared.rows(); ++i)
    {
        for (Eigen::Index axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(smeared(i, axis), gradients[static_cast<std::size_t>(3 * i + axis)], 1e-11)
                << i << ' ' << axis;
        }
    }
}

// Reference values: an independent numpy implementation on the same 3,000 grid
// points with PySCF integrals.
TEST(OscillatorField, WaterMatchesTheReference) {
    const auto water = MakeWater(1.0);
    ASSERT_TRUE(water.has_value());
    constexpr std::size_t kPoints = 3000;
    std::vector<double> raw(4 * kPoints);
    std::ifstream file(std::string(QcxCorrelationTestData) + "/water_grid.bin",
                       std::ios::binary);
    file.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size() * sizeof(double)));
    ASSERT_TRUE(file.good());
    std::vector<std::array<double, 3>> points;
    std::vector<double> weights;

    for (std::size_t i = 0; i < kPoints; ++i)
    {
        points.push_back({raw[4 * i], raw[4 * i + 1], raw[4 * i + 2]});
        weights.push_back(raw[4 * i + 3]);
    }

    const Eigen::MatrixXd occupied =
        water->coefficients.leftCols(static_cast<Eigen::Index>(kWaterOccupied));
    const auto full =
        ComputeOscillatorField(water->molecule, water->basis, occupied, points, weights);
    ASSERT_TRUE(full.has_value()) << full.error().message;
    EXPECT_NEAR(full->energy, -0.1751874780, 1e-7);
    EXPECT_NEAR(full->isotropicC6, 25.42577506, 1e-4);

    const auto longRange = ComputeOscillatorField(
        water->molecule, water->basis, occupied, points, weights, {.rangeSeparation = 0.5});
    ASSERT_TRUE(longRange.has_value());
    EXPECT_NEAR(longRange->energy, -0.0102178029, 1e-7);
    EXPECT_NEAR(longRange->isotropicC6, 32.24865904, 1e-4);
}

} // namespace
