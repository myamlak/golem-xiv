#include "qcx/correlation/static_correlation.hpp"

#include "qcx/correlation/two_site_function.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <expected>
#include <numbers>
#include <string>
#include <utility>

namespace qcx::correlation {

namespace {

std::unexpected<Error> Invalid(std::string message) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = std::move(message)});
}

/// The eigenvectors of a weight matrix whose eigenvalue exceeds the threshold.
struct WeightRange {
    Eigen::MatrixXd vectors;
    Eigen::VectorXd values;
};

WeightRange RangeOf(const Eigen::MatrixXd& weights, double threshold) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(weights);
    const Eigen::VectorXd& values = solver.eigenvalues();
    const auto rank = static_cast<Eigen::Index>(
        std::count_if(values.begin(), values.end(), [&](double x) { return x > threshold; }));
    return {.vectors = solver.eigenvectors().rightCols(rank), .values = values.tail(rank)};
}

bool IsSquarePair(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    return a.rows() == a.cols() && b.rows() == b.cols() && a.rows() == b.rows() && a.rows() > 0;
}

} // namespace

qcx::Result<Eigen::MatrixXd> BuildSharingWeights(
    std::span<const Eigen::MatrixXd> fragmentOverlaps) {
    if (fragmentOverlaps.empty())
    {
        return Invalid("BuildSharingWeights: at least one fragment is required");
    }

    const Eigen::Index size = fragmentOverlaps.front().rows();
    Eigen::MatrixXd weights = Eigen::MatrixXd::Zero(size, size);

    for (const Eigen::MatrixXd& overlap : fragmentOverlaps)
    {
        if (overlap.rows() != size || overlap.cols() != size)
        {
            return Invalid("BuildSharingWeights: fragment overlaps differ in size");
        }

        weights += 2.0 * (overlap - overlap * overlap);
    }

    return weights;
}

qcx::Result<StaticCorrelation> StaticCorrelation::Create(
    const StaticCorrelationReference& reference, const StaticCorrelationOptions& options) {
    if (!IsSquarePair(reference.occupiedFock, reference.occupiedSharing) ||
        !IsSquarePair(reference.virtualFock, reference.virtualSharing))
    {
        return Invalid("StaticCorrelation: Fock and sharing blocks must be square and agree");
    }

    if (options.numFrequencies < 2 || options.gapFloor <= 0.0 || options.lowestFrequency <= 0.0 ||
        options.highestFrequency <= options.lowestFrequency)
    {
        return Invalid("StaticCorrelation: the frequency rule or the gap floor is not positive");
    }

    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> occupied(reference.occupiedFock);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> virtuals(reference.virtualFock);
    const WeightRange occupiedRange = RangeOf(reference.occupiedSharing, options.weightThreshold);
    const WeightRange virtualRange = RangeOf(reference.virtualSharing, options.weightThreshold);

    StaticCorrelation result;
    result._options = options;
    result._occupiedEnergies = occupied.eigenvalues();
    result._virtualEnergies = virtuals.eigenvalues();
    result._occupiedRange = occupied.eigenvectors().transpose() * occupiedRange.vectors;
    result._virtualRange = virtuals.eigenvectors().transpose() * virtualRange.vectors;
    result._occupiedTransform =
        occupiedRange.vectors * occupiedRange.values.cwiseSqrt().asDiagonal();
    result._virtualTransform = virtualRange.vectors * virtualRange.values.cwiseSqrt().asDiagonal();
    return result;
}

Eigen::MatrixXd StaticCorrelation::ReducedPropagator(double frequency) const {
    const Eigen::Index numOccupied = _occupiedRange.cols();
    const Eigen::Index numVirtual = _virtualRange.cols();
    Eigen::MatrixXd propagator = Eigen::MatrixXd::Zero(NumPairs(), NumPairs());

    // One occupied eigenvalue at a time: the virtual sum is the only place the
    // full orbital basis enters, and it costs O(n_virtual) per matrix element.
    for (Eigen::Index k = 0; k < _occupiedEnergies.size(); ++k)
    {
        const Eigen::ArrayXd gaps =
            (_virtualEnergies.array() - _occupiedEnergies(k)).max(_options.gapFloor);
        const Eigen::VectorXd response = 2.0 * gaps / (gaps.square() + frequency * frequency);
        const Eigen::MatrixXd block =
            _virtualRange.transpose() * response.asDiagonal() * _virtualRange;

        for (Eigen::Index a = 0; a < numOccupied; ++a)
        {
            for (Eigen::Index b = 0; b < numOccupied; ++b)
            {
                propagator.block(a * numVirtual, b * numVirtual, numVirtual, numVirtual) +=
                    _occupiedRange(k, a) * _occupiedRange(k, b) * block;
            }
        }
    }

    return propagator;
}

qcx::Result<StaticCorrelationResult> StaticCorrelation::Evaluate(
    const Eigen::MatrixXd& interaction) const {
    const Eigen::Index numPairs = NumPairs();

    if (interaction.rows() != numPairs || interaction.cols() != numPairs)
    {
        return Invalid("StaticCorrelation: the interaction must be NumPairs() square");
    }

    StaticCorrelationResult result;
    result.pairAmplitudes = Eigen::MatrixXd::Zero(numPairs, numPairs);
    result.unpairedAmplitudes = Eigen::MatrixXd::Zero(numPairs, numPairs);
    result.smallestGap = _virtualEnergies.minCoeff() - _occupiedEnergies.maxCoeff();

    const double logLowest = std::log(_options.lowestFrequency);
    const double step = (std::log(_options.highestFrequency) - logLowest) /
                        static_cast<double>(_options.numFrequencies - 1);

    // The trapezoidal rule in log(frequency) would continue below the lowest
    // node, where the integrand is flat: those nodes form a geometric series,
    // summed exactly into one node at zero frequency.
    const double lowWeight = _options.lowestFrequency * step / std::expm1(step);

    for (std::size_t node = 0; node <= _options.numFrequencies; ++node)
    {
        const double frequency =
            node == 0 ? 0.0 : std::exp(logLowest + step * static_cast<double>(node - 1));
        const double weight = (node == 0 ? lowWeight : frequency * step) / std::numbers::pi;

        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> root(ReducedPropagator(frequency));
        const Eigen::MatrixXd half = root.operatorSqrt();
        const Eigen::MatrixXd response = half * interaction * half;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes(response);
        Eigen::VectorXd slopes(numPairs);
        Eigen::VectorXd unpaired(numPairs);

        for (Eigen::Index i = 0; i < numPairs; ++i)
        {
            const TwoSiteValue value = EvaluateTwoSiteFunction(modes.eigenvalues()(i));
            result.energy += weight * value.value;
            slopes(i) = value.derivative;
            unpaired(i) = EvaluateUnpairedResponse(modes.eigenvalues()(i));
        }

        const Eigen::MatrixXd vectors = half * modes.eigenvectors();
        result.pairAmplitudes += weight * vectors * slopes.asDiagonal() * vectors.transpose();
        result.unpairedAmplitudes += weight * vectors * unpaired.asDiagonal() * vectors.transpose();
    }

    return result;
}

} // namespace qcx::correlation
