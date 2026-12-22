#include "qcx/correlation/molecular_static_correlation.hpp"

#include "internal/basis_text.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::correlation {

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// Requests one exchange call accepts.
constexpr std::size_t kMaxRequests = 32;

std::unexpected<Error> Invalid(std::string message) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = std::move(message)});
}

Eigen::MatrixXd ToMatrix(const CpuTensor2& tensor) {
    const auto rows = static_cast<Eigen::Index>(tensor.Shape()[0]);
    const auto cols = static_cast<Eigen::Index>(tensor.Shape()[1]);
    return Eigen::MatrixXd::NullaryExpr(rows, cols, [&](Eigen::Index i, Eigen::Index j) {
        return tensor(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
    });
}

std::size_t FunctionCount(const qcx::basisset::ElementBasis& element) {
    std::size_t count = 0;

    for (const auto& shell : element.shells)
    {
        const auto l = static_cast<std::size_t>(shell.angularMomentum);
        count +=
            shell.coefficients.size() * (shell.isSpherical ? 2 * l + 1 : (l + 1) * (l + 2) / 2);
    }

    return count;
}

/// The columns of a orthonormalised symmetrically in the metric.
Eigen::MatrixXd Orthonormalised(const Eigen::MatrixXd& a, const Eigen::MatrixXd& metric) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(a.transpose() * metric * a);
    return a * solver.operatorInverseSqrt();
}

} // namespace

qcx::Result<ValenceOrbitals> BuildValenceOrbitals(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  const qcx::basisset::BasisSet& minimalBasis,
                                                  const Eigen::MatrixXd& occupied) {
    // The overlap between two bases is a block of the overlap of their union,
    // so no separate cross-basis integral is needed.
    std::string text(internal::kBasisHeader);

    for (const auto& element : basisSet.Elements())
    {
        const auto* minimal = minimalBasis.Find(element.atomicNumber);

        if (minimal == nullptr)
        {
            continue;
        }

        for (const auto* shells : {&element.shells, &minimal->shells})
        {
            for (const auto& shell : *shells)
            {
                if (!shell.isSpherical)
                {
                    return Invalid("BuildValenceOrbitals: spherical basis sets are required");
                }

                internal::AppendShell(text, element.symbol, shell);
            }
        }
    }

    const auto unionBasis = qcx::basisset::ParseNwchemText(text + "END\n");

    if (!unionBasis)
    {
        return std::unexpected(unionBasis.error());
    }

    const auto unionOverlap = qcx::integrals::BuildOverlapMatrix(molecule, *unionBasis);

    if (!unionOverlap)
    {
        return std::unexpected(unionOverlap.error());
    }

    ValenceOrbitals result;
    std::vector<Eigen::Index> mainRows;
    std::vector<Eigen::Index> minimalRows;
    Eigen::Index row = 0;

    for (const auto& atom : molecule.Atoms())
    {
        const auto* main = basisSet.Find(atom.atomicNumber);
        const auto* minimal = minimalBasis.Find(atom.atomicNumber);

        if (main == nullptr || minimal == nullptr)
        {
            return Invalid("BuildValenceOrbitals: an element has no basis entry");
        }

        result.atomOffsets.push_back(static_cast<Eigen::Index>(minimalRows.size()));

        for (std::size_t i = 0; i < FunctionCount(*main); ++i)
        {
            mainRows.push_back(row++);
        }

        for (std::size_t i = 0; i < FunctionCount(*minimal); ++i)
        {
            minimalRows.push_back(row++);
        }
    }

    result.atomOffsets.push_back(static_cast<Eigen::Index>(minimalRows.size()));

    if (occupied.rows() != static_cast<Eigen::Index>(mainRows.size()))
    {
        return Invalid("BuildValenceOrbitals: the occupied orbitals do not match the basis");
    }

    const Eigen::MatrixXd all = ToMatrix(*unionOverlap);
    const Eigen::MatrixXd overlap = all(mainRows, mainRows);
    const Eigen::MatrixXd cross = all(mainRows, minimalRows);
    const Eigen::MatrixXd minimalOverlap = all(minimalRows, minimalRows);
    const Eigen::MatrixXd projected = overlap.llt().solve(cross);
    const Eigen::MatrixXd depolarised = Orthonormalised(
        projected * minimalOverlap.llt().solve(cross.transpose() * occupied), overlap);

    // A = O O~ P + (1 - O)(1 - O~) P with the projectors O on the occupied and
    // O~ on the depolarised occupied space.
    const Eigen::MatrixXd overlapProjected = overlap * projected;
    const Eigen::MatrixXd inOccupied = occupied * (occupied.transpose() * overlapProjected);
    const Eigen::MatrixXd inDepolarised =
        depolarised * (depolarised.transpose() * overlapProjected);
    const Eigen::MatrixXd both = occupied * (occupied.transpose() * (overlap * inDepolarised));
    result.coefficients =
        Orthonormalised(projected + 2.0 * both - inOccupied - inDepolarised, overlap);
    return result;
}

double MolecularStaticCorrelation::PairDensityShift(const Eigen::VectorXd& basisValues) const {
    const Eigen::VectorXd occupiedValues = occupied.transpose() * basisValues;
    const Eigen::VectorXd virtualValues = virtuals.transpose() * basisValues;
    Eigen::VectorXd products(occupiedValues.size() * virtualValues.size());

    for (Eigen::Index a = 0; a < occupiedValues.size(); ++a)
    {
        products.segment(a * virtualValues.size(), virtualValues.size()) =
            occupiedValues(a) * virtualValues;
    }

    return products.dot(result.unpairedAmplitudes * products);
}

double EffectiveSpinPolarisation(double density, double pairDensityShift) noexcept {
    constexpr double kDensityFloor = 1e-9;

    if (density < kDensityFloor)
    {
        return 0.0;
    }

    return std::sqrt(std::clamp(-4.0 * pairDensityShift / (density * density), 0.0, 1.0));
}

qcx::Result<MolecularStaticCorrelation> ComputeStaticCorrelation(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& minimalBasis,
    const qcx::integrals::DirectJkFockBuilder& exchangeBuilder,
    const Eigen::MatrixXd& coefficients,
    std::size_t numOccupied,
    const Eigen::MatrixXd& localFock,
    const StaticCorrelationOptions& options,
    const qcx::integrals::TwoElectronKernel* kernel) {
    const Eigen::Index numBasis = coefficients.rows();
    const auto occupiedCount = static_cast<Eigen::Index>(numOccupied);

    if (occupiedCount < 1 || occupiedCount >= coefficients.cols() || localFock.rows() != numBasis ||
        localFock.cols() != numBasis)
    {
        return Invalid("ComputeStaticCorrelation: orbital counts or matrix sizes do not agree");
    }

    const Eigen::MatrixXd occupied = coefficients.leftCols(occupiedCount);
    const Eigen::MatrixXd virtuals = coefficients.rightCols(coefficients.cols() - occupiedCount);
    const auto valence = BuildValenceOrbitals(molecule, basisSet, minimalBasis, occupied);

    if (!valence)
    {
        return std::unexpected(valence.error());
    }

    const auto overlapTensor = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);

    if (!overlapTensor)
    {
        return std::unexpected(overlapTensor.error());
    }

    const Eigen::MatrixXd project = valence->coefficients.transpose() * ToMatrix(*overlapTensor);
    const auto sharing = [&](const Eigen::MatrixXd& orbitals) {
        const Eigen::MatrixXd amplitudes = project * orbitals;
        std::vector<Eigen::MatrixXd> fragments;

        for (std::size_t atom = 0; atom + 1 < valence->atomOffsets.size(); ++atom)
        {
            const Eigen::MatrixXd rows =
                amplitudes.middleRows(valence->atomOffsets[atom],
                                      valence->atomOffsets[atom + 1] - valence->atomOffsets[atom]);
            fragments.push_back(rows.transpose() * rows);
        }

        return BuildSharingWeights(fragments);
    };
    const auto occupiedSharing = sharing(occupied);
    const auto virtualSharing = sharing(virtuals);

    if (!occupiedSharing || !virtualSharing)
    {
        return std::unexpected((occupiedSharing ? virtualSharing : occupiedSharing).error());
    }

    const auto space =
        StaticCorrelation::Create({.occupiedFock = occupied.transpose() * localFock * occupied,
                                   .virtualFock = virtuals.transpose() * localFock * virtuals,
                                   .occupiedSharing = *occupiedSharing,
                                   .virtualSharing = *virtualSharing},
                                  options);

    if (!space)
    {
        return std::unexpected(space.error());
    }

    MolecularStaticCorrelation output;
    output.occupied = occupied * space->OccupiedTransform();
    output.virtuals = virtuals * space->VirtualTransform();
    const Eigen::Index numVirtual = output.virtuals.cols();
    const Eigen::Index numPairs = space->NumPairs();
    Eigen::MatrixXd interaction(numPairs, numPairs);

    for (Eigen::Index begin = 0; begin < numPairs; begin += static_cast<Eigen::Index>(kMaxRequests))
    {
        const Eigen::Index count =
            std::min(numPairs - begin, static_cast<Eigen::Index>(kMaxRequests));
        std::vector<CpuTensor2> densities;
        std::vector<qcx::integrals::JkRequest> requests;
        densities.reserve(static_cast<std::size_t>(count));

        for (Eigen::Index column = begin; column < begin + count; ++column)
        {
            // One exchange matrix holds (mu y | b nu) for one pair (b, y).
            const Eigen::VectorXd b = output.occupied.col(column / numVirtual);
            const Eigen::VectorXd y = output.virtuals.col(column % numVirtual);
            const auto size = static_cast<std::size_t>(numBasis);
            auto density = CpuTensor2::Create({size, size});

            if (!density)
            {
                return std::unexpected(density.error());
            }

            for (std::size_t i = 0; i < size; ++i)
            {
                for (std::size_t j = 0; j < size; ++j)
                {
                    (*density)(i, j) =
                        y(static_cast<Eigen::Index>(i)) * b(static_cast<Eigen::Index>(j));
                }
            }

            density->MarkHostDirty();
            densities.push_back(std::move(*density));
        }

        for (const CpuTensor2& density : densities)
        {
            requests.push_back({.density = &density,
                                .symmetry = qcx::integrals::DensitySymmetry::kAsymmetric,
                                .coulomb = false,
                                .exchange = true});
        }

        const auto built = exchangeBuilder.BuildJkMany(requests, kernel);

        if (!built)
        {
            return std::unexpected(built.error());
        }

        for (Eigen::Index column = begin; column < begin + count; ++column)
        {
            const Eigen::MatrixXd exchange =
                ToMatrix(*built->matrices[static_cast<std::size_t>(column - begin)].exchange);
            const Eigen::MatrixXd block =
                output.virtuals.transpose() * exchange.transpose() * output.occupied;
            interaction.col(column) = block.reshaped();
        }
    }

    const Eigen::MatrixXd symmetric = 0.5 * (interaction + interaction.transpose());
    auto result = space->Evaluate(symmetric);

    if (!result)
    {
        return std::unexpected(result.error());
    }

    output.result = std::move(*result);
    return output;
}

} // namespace qcx::correlation
