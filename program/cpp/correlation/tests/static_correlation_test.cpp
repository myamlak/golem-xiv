#include "qcx/correlation/static_correlation.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

using qcx::correlation::BuildSharingWeights;
using qcx::correlation::StaticCorrelation;
using qcx::correlation::StaticCorrelationOptions;
using qcx::correlation::StaticCorrelationReference;

Eigen::MatrixXd ReadMatrix(const std::string& name, Eigen::Index rows, Eigen::Index cols) {
    // Row-major doubles on disk.
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> matrix(rows, cols);
    std::ifstream file(std::string(QcxCorrelationTestData) + "/" + name + ".bin",
                       std::ios::binary);
    file.read(reinterpret_cast<char*>(matrix.data()),
              static_cast<std::streamsize>(sizeof(double)) * rows * cols);
    EXPECT_TRUE(file.good()) << name;
    return matrix;
}

// Two electrons on two equal sites: one occupied and one virtual orbital, both
// shared half and half, so both weights are one and the energy must be exact.
TEST(StaticCorrelation, IsExactForTwoElectronsOnTwoSites) {
    const std::vector<Eigen::MatrixXd> halves(2, Eigen::MatrixXd::Constant(1, 1, 0.5));
    const auto weights = BuildSharingWeights(halves);
    ASSERT_TRUE(weights.has_value());
    EXPECT_DOUBLE_EQ((*weights)(0, 0), 1.0);

    for (const double repulsion : {0.2, 1.0, 5.0, 40.0})
    {
        // Gap 2 t = 1 and exchange integral U / 2.
        const StaticCorrelationReference reference{
            .occupiedFock = Eigen::MatrixXd::Constant(1, 1, -0.5),
            .virtualFock = Eigen::MatrixXd::Constant(1, 1, 0.5),
            .occupiedSharing = *weights,
            .virtualSharing = *weights};
        const auto space =
            StaticCorrelation::Create(reference, {.numFrequencies = 160, .highestFrequency = 1e7});
        ASSERT_TRUE(space.has_value());
        const auto result = space->Evaluate(Eigen::MatrixXd::Constant(1, 1, 0.5 * repulsion));
        ASSERT_TRUE(result.has_value());
        const double exact = 1.0 - std::sqrt(1.0 + 0.25 * repulsion * repulsion);
        EXPECT_NEAR(result->energy, exact, 1e-8) << "repulsion " << repulsion;
    }
}

// Stretched water, 95 orbital pairs. The reference energy was computed in the
// full pair space; the reduced space holds four pairs.
class StretchedWater : public ::testing::Test {
protected:
    static constexpr Eigen::Index kOccupied = 5;
    static constexpr Eigen::Index kVirtual = 19;
    static constexpr Eigen::Index kPairs = kOccupied * kVirtual;

    StaticCorrelationReference _reference{
        .occupiedFock = Eigen::MatrixXd(ReadMatrix("occupied_energies", kOccupied, 1).asDiagonal()),
        .virtualFock = Eigen::MatrixXd(ReadMatrix("virtual_energies", kVirtual, 1).asDiagonal()),
        .occupiedSharing = ReadMatrix("occupied_sharing", kOccupied, kOccupied),
        .virtualSharing = ReadMatrix("virtual_sharing", kVirtual, kVirtual)};
    StaticCorrelationOptions _options{
        .numFrequencies = 120, .lowestFrequency = 1e-5, .highestFrequency = 3e3};
    Eigen::MatrixXd _interaction = ReadMatrix("interaction", kPairs, kPairs);

    static Eigen::MatrixXd PairTransform(const StaticCorrelation& space) {
        Eigen::MatrixXd transform(kPairs, space.NumPairs());

        for (Eigen::Index a = 0; a < space.OccupiedTransform().cols(); ++a)
        {
            for (Eigen::Index x = 0; x < space.VirtualTransform().cols(); ++x)
            {
                for (Eigen::Index i = 0; i < kOccupied; ++i)
                {
                    transform.block(
                        i * kVirtual, a * space.VirtualTransform().cols() + x, kVirtual, 1) =
                        space.OccupiedTransform()(i, a) * space.VirtualTransform().col(x);
                }
            }
        }

        return transform;
    }
};

TEST_F(StretchedWater, ReducedSpaceReproducesTheFullPairSpace) {
    const auto space = StaticCorrelation::Create(_reference, _options);
    ASSERT_TRUE(space.has_value());
    EXPECT_EQ(space->NumPairs(), 4);
    const Eigen::MatrixXd transform = PairTransform(*space);
    const auto result = space->Evaluate(transform.transpose() * _interaction * transform);
    ASSERT_TRUE(result.has_value());
    const double reference = ReadMatrix("energy", 1, 1)(0, 0);
    EXPECT_NEAR(result->energy, reference, 1e-7);

    // The change of the on-top pair density at 20 points.
    const Eigen::MatrixXd products = ReadMatrix("pair_products", 20, kPairs) * transform;
    const Eigen::VectorXd shift =
        (products * result->pairAmplitudes).cwiseProduct(products).rowwise().sum();
    const Eigen::VectorXd expected = ReadMatrix("pair_density_shift", 20, 1);
    EXPECT_LT((shift - expected).cwiseAbs().maxCoeff(), 1e-7);
}

TEST_F(StretchedWater, PairAmplitudesAreTheInteractionDerivative) {
    const auto space = StaticCorrelation::Create(_reference, _options);
    ASSERT_TRUE(space.has_value());
    const Eigen::MatrixXd transform = PairTransform(*space);
    const Eigen::MatrixXd reduced = transform.transpose() * _interaction * transform;
    const Eigen::MatrixXd seed = Eigen::MatrixXd::Random(reduced.rows(), reduced.cols());
    const Eigen::MatrixXd direction = seed + seed.transpose();
    constexpr double kStep = 1e-5;
    const double difference = (space->Evaluate(reduced + kStep * direction)->energy -
                               space->Evaluate(reduced - kStep * direction)->energy) /
                              (2.0 * kStep);
    const double analytic = space->Evaluate(reduced)->pairAmplitudes.cwiseProduct(direction).sum();
    EXPECT_NEAR(analytic, difference, 1e-8);
}

TEST(StaticCorrelation, RefusesInconsistentShapes) {
    const Eigen::MatrixXd one = Eigen::MatrixXd::Identity(1, 1);
    const Eigen::MatrixXd two = Eigen::MatrixXd::Identity(2, 2);
    const auto refused = StaticCorrelation::Create(
        {.occupiedFock = one, .virtualFock = one, .occupiedSharing = two, .virtualSharing = one});
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
