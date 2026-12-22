#pragma once

/// \file
/// The converged Hartree-Fock water molecule the molecular tests share.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::correlation::testing {

/// Water in cc-pVDZ with its orbitals, Fock matrix and exchange builder.
struct WaterReference {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    qcx::basisset::BasisSet minimalBasis;
    qcx::integrals::DirectJkFockBuilder builder;
    Eigen::MatrixXd coefficients;
    Eigen::MatrixXd fock;
    double energy;
};

inline constexpr std::size_t kWaterOccupied = 5;

/// Converges the reference with both O-H bonds stretched by \p scale; empty
/// when any step fails.
inline std::optional<WaterReference> MakeWater(double scale) {
    auto coordinates =
        qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({std::size_t{3}, 3});

    if (!coordinates)
    {
        return std::nullopt;
    }

    const std::array<std::array<double, 3>, 3> rows = {
        {{0.0, 0.0, 0.0},
         {1.430428808 * scale, 1.107157044 * scale, 0.0},
         {-1.430428808 * scale, 1.107157044 * scale, 0.0}}};

    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(i, axis) = rows[i][axis];
        }
    }

    coordinates->MarkHostDirty();
    auto molecule = qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{{"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}},
        std::move(*coordinates),
        0,
        1);
    const std::string root(QcxBasisDataDir);
    auto basis = qcx::basisset::ParseNwchemDirectory(root + "/cc-pvdz");
    auto minimal = qcx::basisset::ParseNwchemDirectory(root + "/sto-3g");

    if (!molecule || !basis || !minimal)
    {
        return std::nullopt;
    }

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);

    if (!overlap || !kinetic || !nuclear)
    {
        return std::nullopt;
    }

    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    const auto coreTensor = qcx::testing::ToTensor(core);
    qcx::integrals::FockBuildOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.useCertifiedMixedPrecision = false;
    auto builder =
        qcx::integrals::DirectJkFockBuilder::Create(*molecule, *basis, *coreTensor, options);

    if (!builder)
    {
        return std::nullopt;
    }

    const auto buildFock = [&](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        // The builder takes the spatial density, half the spin-summed one.
        const auto tensor = qcx::testing::ToTensor(0.5 * density);
        const auto fock = builder->BuildFock(*tensor);

        if (!fock)
        {
            return std::unexpected(fock.error());
        }

        return qcx::testing::ToMatrix(*fock);
    };
    // A damped Roothaan iteration: the module cannot reach scf, which follows it.
    const Eigen::Index numBasis = core.rows();
    const auto occupiedCount = static_cast<Eigen::Index>(kWaterOccupied);
    const Eigen::MatrixXd metric = qcx::testing::ToMatrix(*overlap);
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(numBasis, numBasis);
    Eigen::MatrixXd fock = core;
    Eigen::MatrixXd coefficients;
    bool isConverged = false;

    for (int iteration = 0; iteration < 200 && !isConverged; ++iteration)
    {
        const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, metric);
        coefficients = solver.eigenvectors();
        const Eigen::MatrixXd occupied = coefficients.leftCols(occupiedCount);
        const Eigen::MatrixXd next = 2.0 * occupied * occupied.transpose();
        isConverged = (next - density).norm() < 1e-9;
        // Half steps damp the charge oscillation of the stretched molecule.
        density = isConverged || iteration == 0 ? next : (0.5 * (next + density)).eval();
        const auto built = buildFock(density);

        if (!built)
        {
            return std::nullopt;
        }

        fock = *built;
    }

    if (!isConverged)
    {
        return std::nullopt;
    }

    double repulsion = 0.0;

    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            const Eigen::Map<const Eigen::Vector3d> first(rows[i].data());
            const Eigen::Map<const Eigen::Vector3d> second(rows[j].data());
            repulsion += (i == 2 && j == 1 ? 1.0 : 8.0) / (first - second).norm();
        }
    }

    const double energy = 0.5 * density.cwiseProduct(core + fock).sum() + repulsion;
    return WaterReference{.molecule = std::move(*molecule),
                          .basis = std::move(*basis),
                          .minimalBasis = std::move(*minimal),
                          .builder = std::move(*builder),
                          .coefficients = coefficients,
                          .fock = fock,
                          .energy = energy};
}

} // namespace qcx::correlation::testing
