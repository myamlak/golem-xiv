#include "qcx/correlation/oscillator_field.hpp"

#include "internal/basis_text.hpp"
#include "qcx/correlation/hole_moment.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/elements.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <expected>
#include <numbers>
#include <set>
#include <string>
#include <utility>

namespace qcx::correlation {

namespace {

constexpr double kPi = std::numbers::pi;

/// Grid points handled together when the coupling matrices are accumulated.
constexpr Eigen::Index kBlock = 512;

std::unexpected<Error> Invalid(std::string message) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = std::move(message)});
}

Eigen::MatrixXd ToMatrix(const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& tensor) {
    const auto size = static_cast<Eigen::Index>(tensor.Shape()[0]);
    return Eigen::MatrixXd::NullaryExpr(size, size, [&](Eigen::Index i, Eigen::Index j) {
        return tensor(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
    });
}

struct Quadrature {
    std::vector<double> nodes;
    std::vector<double> weights;
};

/// Gauss-Legendre on [-1, 1] mapped to the half line by u = c (1 + x) / (1 - x).
Quadrature HalfLineRule(std::size_t count, double scale) {
    Eigen::MatrixXd jacobi =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(count), static_cast<Eigen::Index>(count));

    for (std::size_t i = 1; i < count; ++i)
    {
        const auto k = static_cast<double>(i);
        const auto row = static_cast<Eigen::Index>(i);
        jacobi(row, row - 1) = k / std::sqrt(4.0 * k * k - 1.0);
        jacobi(row - 1, row) = jacobi(row, row - 1);
    }

    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(jacobi);
    Quadrature rule;

    for (Eigen::Index i = 0; i < jacobi.rows(); ++i)
    {
        const double x = solver.eigenvalues()(i);
        const double weight = 2.0 * std::pow(solver.eigenvectors()(0, i), 2);
        rule.nodes.push_back(scale * (1.0 + x) / (1.0 - x));
        rule.weights.push_back(weight * 2.0 * scale / ((1.0 - x) * (1.0 - x)));
    }

    return rule;
}

/// The angular polynomials of one shell and their gradients at one offset.
struct AngularPart {
    std::array<double, 5> value{};
    std::array<Eigen::Vector3d, 5> gradient{};
    std::size_t count = 0;
};

AngularPart Angular(int l, const Eigen::Vector3d& d) {
    AngularPart part;
    const double x = d.x();
    const double y = d.y();
    const double z = d.z();

    if (l == 0)
    {
        part.count = 1;
        part.value[0] = std::sqrt(0.25 / kPi);
        part.gradient[0].setZero();
        return part;
    }

    if (l == 1)
    {
        // Magnetic quantum numbers -1, 0, 1: y, z, x.
        const double c = std::sqrt(0.75 / kPi);
        part.count = 3;
        part.value = {c * y, c * z, c * x};
        part.gradient[0] = {0.0, c, 0.0};
        part.gradient[1] = {0.0, 0.0, c};
        part.gradient[2] = {c, 0.0, 0.0};
        return part;
    }

    const double c = std::sqrt(3.75 / kPi);
    const double c0 = std::sqrt(0.3125 / kPi);
    part.count = 5;
    part.value = {c * x * y,
                  c * y * z,
                  c0 * (2.0 * z * z - x * x - y * y),
                  c * x * z,
                  0.5 * c * (x * x - y * y)};
    part.gradient[0] = {c * y, c * x, 0.0};
    part.gradient[1] = {0.0, c * z, c * y};
    part.gradient[2] = {-2.0 * c0 * x, -2.0 * c0 * y, 4.0 * c0 * z};
    part.gradient[3] = {c * z, 0.0, c * x};
    part.gradient[4] = {c * x, -c * y, 0.0};
    return part;
}

} // namespace

qcx::Result<qcx::basisset::BasisSet> BuildFieldBasis(const qcx::molecule::Molecule& molecule,
                                                     const OscillatorFieldOptions& options) {
    if (options.lowestExponent <= 0.0 || options.exponentRatio <= 1.0)
    {
        return Invalid("BuildFieldBasis: exponents must be positive and increasing");
    }

    std::set<int> elements;

    for (const auto& atom : molecule.Atoms())
    {
        elements.insert(atom.atomicNumber);
    }

    std::string text(internal::kBasisHeader);

    for (const int z : elements)
    {
        const auto& counts = z < 3 ? options.lightShells : options.heavyShells;
        const auto* data = qcx::molecule::FindElement(z);

        if (data == nullptr)
        {
            return Invalid("BuildFieldBasis: unknown element");
        }

        for (int l = 0; l < 3; ++l)
        {
            double exponent = options.lowestExponent;

            for (std::size_t i = 0; i < counts[static_cast<std::size_t>(l)]; ++i)
            {
                internal::AppendShell(text,
                                      data->symbol,
                                      {.angularMomentum = l,
                                       .isSpherical = true,
                                       .exponents = {exponent},
                                       .coefficients = {{1.0}}});
                exponent *= options.exponentRatio;
            }
        }
    }

    return qcx::basisset::ParseNwchemText(text + "END\n");
}

Eigen::MatrixX3d SmearedGradients(const qcx::molecule::Molecule& molecule,
                                  const qcx::basisset::BasisSet& fieldBasis,
                                  const std::array<double, 3>& point,
                                  double cloudVariance) {
    std::vector<Eigen::Vector3d> rows;

    for (std::size_t atom = 0; atom < molecule.Atoms().size(); ++atom)
    {
        const auto* element = fieldBasis.Find(molecule.Atoms()[atom].atomicNumber);

        if (element == nullptr)
        {
            continue;
        }

        Eigen::Vector3d offset;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            offset(static_cast<Eigen::Index>(axis)) =
                point[axis] - molecule.CoordinatesBohr()(atom, axis);
        }

        for (const auto& shell : element->shells)
        {
            const int l = shell.angularMomentum;
            const double exponent = shell.exponents.front();
            // A solid harmonic times a Gaussian keeps its shape under Gaussian
            // convolution: the exponent shrinks by q, the amplitude by
            // q^-(l + 3/2).
            const double q = 1.0 + 2.0 * exponent * cloudVariance;
            const double smeared = exponent / q;
            const double power = l + 1.5;
            const double norm =
                std::sqrt(2.0 * std::pow(2.0 * exponent, power) / std::tgamma(power));
            const double radial =
                norm * std::pow(q, -power) * std::exp(-smeared * offset.squaredNorm());
            const AngularPart part = Angular(l, offset);

            for (std::size_t m = 0; m < part.count; ++m)
            {
                rows.push_back(radial *
                               (part.gradient[m] - 2.0 * smeared * part.value[m] * offset));
            }
        }
    }

    Eigen::MatrixX3d gradients(static_cast<Eigen::Index>(rows.size()), 3);

    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        gradients.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
    }

    return gradients;
}

qcx::Result<OscillatorField> ComputeOscillatorField(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const Eigen::MatrixXd& occupied,
                                                    std::span<const std::array<double, 3>> points,
                                                    std::span<const double> weights,
                                                    const OscillatorFieldOptions& options) {
    const auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

    if (!evaluator)
    {
        return std::unexpected(evaluator.error());
    }

    if (points.size() != weights.size() || options.numFrequencies < 1 ||
        occupied.rows() != static_cast<Eigen::Index>(evaluator->AOCount()))
    {
        return Invalid("ComputeOscillatorField: points, weights or orbitals do not agree in size");
    }

    const auto dipole = qcx::integrals::BuildDipoleMatrix(molecule, basisSet);
    const auto second = qcx::integrals::BuildQuadrupoleMatrix(molecule, basisSet);
    const auto fieldBasis = BuildFieldBasis(molecule, options);

    if (!dipole || !second || !fieldBasis)
    {
        return std::unexpected(!dipole   ? dipole.error()
                               : !second ? second.error()
                                         : fieldBasis.error());
    }

    const auto fieldOverlap = qcx::integrals::BuildOverlapMatrix(molecule, *fieldBasis);
    const auto fieldKinetic = qcx::integrals::BuildKineticMatrix(molecule, *fieldBasis);

    if (!fieldOverlap || !fieldKinetic)
    {
        return std::unexpected((fieldOverlap ? fieldKinetic : fieldOverlap).error());
    }

    // Component order of the second moments: xx, xy, xz, yy, yz, zz.
    constexpr std::array<std::array<std::size_t, 3>, 3> kPairs = {
        {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}};
    OrbitalMoments moments;

    for (std::size_t a = 0; a < 3; ++a)
    {
        moments.dipole[a] = occupied.transpose() * ToMatrix((*dipole)[a]) * occupied;

        for (std::size_t b = 0; b < 3; ++b)
        {
            moments.second[a][b] =
                occupied.transpose() * ToMatrix((*second)[kPairs[a][b]]) * occupied;
        }
    }

    auto hole = HoleMoment::Create(std::move(moments));

    if (!hole)
    {
        return std::unexpected(hole.error());
    }

    // First pass: orbital values and the averaging matrix of the hole.
    struct ActivePoint {
        std::array<double, 3> position;
        double charge; // quadrature weight times density
        Eigen::VectorXd orbitals;
    };

    std::vector<ActivePoint> active;
    std::vector<double> values(evaluator->AOCount());

    for (std::size_t i = 0; i < points.size(); ++i)
    {
        evaluator->Evaluate(points[i], values);
        Eigen::VectorXd orbitals =
            occupied.transpose() * Eigen::Map<const Eigen::VectorXd>(
                                       values.data(), static_cast<Eigen::Index>(values.size()));
        const double density = 2.0 * orbitals.squaredNorm();

        if (density <= options.densityFloor)
        {
            continue;
        }

        hole->Accumulate(weights[i], Eigen::Map<const Eigen::Vector3d>(points[i].data()), orbitals);
        active.push_back({.position = points[i],
                          .charge = weights[i] * density,
                          .orbitals = std::move(orbitals)});
    }

    // An orthonormal auxiliary basis; its Coulomb metric is the overlap of the
    // gradients, twice the kinetic energy.
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlap(ToMatrix(*fieldOverlap));
    const auto kept = static_cast<Eigen::Index>(
        std::count_if(overlap.eigenvalues().begin(), overlap.eigenvalues().end(), [&](double e) {
            return e > options.linearDependence;
        }));
    const Eigen::MatrixXd basis =
        overlap.eigenvectors().rightCols(kept) *
        overlap.eigenvalues().tail(kept).cwiseSqrt().cwiseInverse().asDiagonal();
    const Eigen::MatrixXd metric =
        basis.transpose() * ToMatrix(*fieldKinetic) * basis / (2.0 * kPi);

    const Quadrature rule = HalfLineRule(options.numFrequencies, options.frequencyScale);
    std::vector<Eigen::MatrixXd> couplings(rule.nodes.size(), Eigen::MatrixXd::Zero(kept, kept));
    std::vector<Eigen::MatrixX3d> drives(rule.nodes.size(), Eigen::MatrixX3d::Zero(kept, 3));
    std::vector<double> free(rule.nodes.size(), 0.0);

    // Second pass, in blocks: M(u) += int n grad P . chi(u) . grad Q.
    const auto total = static_cast<Eigen::Index>(active.size());

    for (Eigen::Index begin = 0; begin < total; begin += kBlock)
    {
        const Eigen::Index size = std::min(kBlock, total - begin);
        std::vector<LocalOscillator> oscillators;
        Eigen::MatrixXd raw(basis.rows(), 3 * size);

        for (Eigen::Index i = 0; i < size; ++i)
        {
            const ActivePoint& point = active[static_cast<std::size_t>(begin + i)];
            oscillators.push_back(
                MakeLocalOscillator(hole->Averaged(point.orbitals), options.rangeSeparation));
            raw.middleCols(3 * i, 3) = SmearedGradients(
                molecule, *fieldBasis, point.position, oscillators.back().cloudVariance);
        }

        const Eigen::MatrixXd gradients = basis.transpose() * raw;
        Eigen::MatrixXd weighted(kept, 3 * size);

        for (std::size_t node = 0; node < rule.nodes.size(); ++node)
        {
            for (Eigen::Index i = 0; i < size; ++i)
            {
                const Eigen::Matrix3d response =
                    active[static_cast<std::size_t>(begin + i)].charge *
                    oscillators[static_cast<std::size_t>(i)].Susceptibility(rule.nodes[node]);
                weighted.middleCols(3 * i, 3).noalias() = gradients.middleCols(3 * i, 3) * response;
                drives[node] += weighted.middleCols(3 * i, 3);
                free[node] += response.trace();
            }

            couplings[node].noalias() += weighted * gradients.transpose();
        }
    }

    const auto energy = OscillatorFieldEnergy(metric, couplings, rule.weights);

    if (!energy)
    {
        return std::unexpected(energy.error());
    }

    OscillatorField result{.energy = *energy};

    for (std::size_t node = 0; node < rule.nodes.size(); ++node)
    {
        const Eigen::MatrixXd screened = (metric + couplings[node]).llt().solve(drives[node]);
        const double polarisability =
            (free[node] - drives[node].cwiseProduct(screened).sum()) / 3.0;
        result.isotropicC6 += 3.0 / kPi * rule.weights[node] * polarisability * polarisability;
    }

    return result;
}

} // namespace qcx::correlation
