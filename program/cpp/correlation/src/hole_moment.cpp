#include "qcx/correlation/hole_moment.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <expected>
#include <numbers>
#include <string>
#include <utility>

namespace qcx::correlation {

namespace {

constexpr double kDensityFloor = 1e-14;
constexpr double kMomentFloor = 1e-12;

std::unexpected<Error> Invalid(std::string message) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = std::move(message)});
}

} // namespace

qcx::Result<HoleMoment> HoleMoment::Create(OrbitalMoments moments) {
    const Eigen::Index size = moments.dipole[0].rows();
    const auto isSquare = [size](const Eigen::MatrixXd& m) {
        return m.rows() == size && m.cols() == size;
    };

    HoleMoment result;

    for (std::size_t a = 0; a < 3; ++a)
    {
        bool valid = size > 0 && isSquare(moments.dipole[a]);

        for (std::size_t b = 0; b < 3; ++b)
        {
            valid = valid && isSquare(moments.second[a][b]);
            result._averaging[a][b] = Eigen::MatrixXd::Zero(size, size);
        }

        if (!valid)
        {
            return Invalid("HoleMoment: the moment matrices must be square and of one size");
        }
    }

    result._moments = std::move(moments);
    return result;
}

Eigen::Matrix3d HoleMoment::Local(const Eigen::Vector3d& point,
                                  const Eigen::VectorXd& orbitals) const {
    // With both the hole and its normalisation 2 / n(r), the factor two cancels
    // against n = 2 sum phi^2.
    const double half = orbitals.squaredNorm();
    Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();

    if (half < kDensityFloor)
    {
        return moment;
    }

    Eigen::Vector3d first;

    for (std::size_t a = 0; a < 3; ++a)
    {
        first(static_cast<Eigen::Index>(a)) = orbitals.dot(_moments.dipole[a] * orbitals);
    }

    for (std::size_t a = 0; a < 3; ++a)
    {
        for (std::size_t b = 0; b < 3; ++b)
        {
            const auto i = static_cast<Eigen::Index>(a);
            const auto j = static_cast<Eigen::Index>(b);
            moment(i, j) = (orbitals.dot(_moments.second[a][b] * orbitals) - point(i) * first(j) -
                            point(j) * first(i)) /
                               half +
                           point(i) * point(j);
        }
    }

    return moment;
}

void HoleMoment::Accumulate(double weight,
                            const Eigen::Vector3d& point,
                            const Eigen::VectorXd& orbitals) {
    const Eigen::Matrix3d local = Local(point, orbitals);

    for (std::size_t a = 0; a < 3; ++a)
    {
        for (std::size_t b = 0; b < 3; ++b)
        {
            _averaging[a][b].noalias() +=
                weight * local(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) *
                orbitals * orbitals.transpose();
        }
    }
}

Eigen::Matrix3d HoleMoment::Averaged(const Eigen::VectorXd& orbitals) const {
    const double half = orbitals.squaredNorm();
    Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();

    if (half < kDensityFloor)
    {
        return moment;
    }

    for (std::size_t a = 0; a < 3; ++a)
    {
        for (std::size_t b = 0; b < 3; ++b)
        {
            moment(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) =
                0.5 * orbitals.dot(_averaging[a][b] * orbitals) / half;
        }
    }

    return moment;
}

Eigen::Matrix3d LocalOscillator::Susceptibility(double u) const {
    const Eigen::Vector3d response = (frequencies.array().square() + u * u).inverse();
    return axes * response.asDiagonal() * axes.transpose();
}

LocalOscillator MakeLocalOscillator(const Eigen::Matrix3d& averagedMoment, double rangeSeparation) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(averagedMoment);
    const Eigen::Vector3d variances = solver.eigenvalues().cwiseMax(kMomentFloor);
    const double extra = rangeSeparation > 0.0 ? 0.25 / (rangeSeparation * rangeSeparation) : 0.0;
    return {.axes = solver.eigenvectors(),
            .frequencies = 0.5 * variances.cwiseInverse(),
            .cloudVariance = variances.mean() + extra};
}

qcx::Result<double> OscillatorFieldEnergy(const Eigen::MatrixXd& metric,
                                          std::span<const Eigen::MatrixXd> couplings,
                                          std::span<const double> frequencyWeights) {
    if (metric.rows() != metric.cols() || couplings.size() != frequencyWeights.size())
    {
        return Invalid("OscillatorFieldEnergy: one square coupling matrix and weight per node");
    }

    const Eigen::LLT<Eigen::MatrixXd> cholesky(metric);

    if (cholesky.info() != Eigen::Success)
    {
        return Invalid("OscillatorFieldEnergy: the auxiliary metric is not positive definite");
    }

    double energy = 0.0;

    for (std::size_t node = 0; node < couplings.size(); ++node)
    {
        if (couplings[node].rows() != metric.rows() || couplings[node].cols() != metric.cols())
        {
            return Invalid("OscillatorFieldEnergy: a coupling matrix has the wrong size");
        }

        const Eigen::MatrixXd half = cholesky.matrixL().solve(couplings[node]);
        const Eigen::MatrixXd response = cholesky.matrixL().solve(half.transpose());
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes(response,
                                                                   Eigen::EigenvaluesOnly);
        double sum = 0.0;

        for (const double z : modes.eigenvalues())
        {
            sum += std::log1p(std::max(z, 0.0)) - std::max(z, 0.0);
        }

        energy += frequencyWeights[node] * sum;
    }

    return energy / (2.0 * std::numbers::pi);
}

} // namespace qcx::correlation
