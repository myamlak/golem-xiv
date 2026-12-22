#include "qcx/correlation/determinant_fit.hpp"

#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <numbers>
#include <string>
#include <utility>

namespace qcx::correlation {

namespace {

constexpr double kRankThreshold = 1e-9;

std::unexpected<Error> Invalid(std::string message) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = std::move(message)});
}

/// Occupied orbital sets of a given size, in lexicographic order.
std::vector<std::vector<Eigen::Index>> Combinations(std::size_t numOrbitals, std::size_t count) {
    std::vector<int> mask(numOrbitals, 0);
    std::fill_n(mask.begin(), count, 1);
    std::vector<std::vector<Eigen::Index>> sets;

    do
    {
        std::vector<Eigen::Index> set;

        for (std::size_t i = 0; i < numOrbitals; ++i)
        {
            if (mask[i] == 1)
            {
                set.push_back(static_cast<Eigen::Index>(i));
            }
        }

        sets.push_back(std::move(set));
    } while (std::prev_permutation(mask.begin(), mask.end()));

    return sets;
}

/// The occupied projector of candidate \p index: an axis determinant turned in
/// up to four planes. The multiplicative hash only spreads the sequence over
/// planes and angles; the result is a fixed function of the arguments.
Eigen::MatrixXd CandidateProjector(std::size_t numOrbitals,
                                   const std::vector<std::vector<Eigen::Index>>& sets,
                                   std::uint64_t index) {
    constexpr double kPi = std::numbers::pi;
    constexpr std::array<double, 6> kAngles = {
        0.0, kPi / 4.0, -kPi / 4.0, kPi / 6.0, -kPi / 6.0, kPi / 3.0};
    const auto size = static_cast<Eigen::Index>(numOrbitals);
    const std::uint64_t numPlanes = numOrbitals * (numOrbitals - 1) / 2;
    Eigen::MatrixXd frame = Eigen::MatrixXd::Identity(size, size);
    std::uint64_t state = index;

    for (std::uint64_t turn = 0; turn <= index % 4; ++turn)
    {
        state = (state * 7919 + 104729 * (turn + 1)) % 1000003;
        std::uint64_t plane = state % numPlanes;
        Eigen::Index p = 0;

        while (plane >= static_cast<std::uint64_t>(size - 1 - p))
        {
            plane -= static_cast<std::uint64_t>(size - 1 - p);
            ++p;
        }

        const Eigen::Index q = p + 1 + static_cast<Eigen::Index>(plane);
        const double angle = kAngles[(state / numPlanes) % kAngles.size()];
        const Eigen::VectorXd first = frame.col(p);
        const Eigen::VectorXd second = frame.col(q);
        frame.col(p) = std::cos(angle) * first + std::sin(angle) * second;
        frame.col(q) = std::cos(angle) * second - std::sin(angle) * first;
    }

    Eigen::MatrixXd projector = Eigen::MatrixXd::Zero(size, size);

    for (const Eigen::Index i : sets[index % sets.size()])
    {
        projector += frame.col(i) * frame.col(i).transpose();
    }

    return projector;
}

} // namespace

Eigen::VectorXd DeterminantRow(const ActiveDeterminant& determinant) {
    const Eigen::Index k = determinant.alpha.rows();
    const Eigen::Index numPairs = k * (k + 1) / 2;
    const Eigen::MatrixXd total = determinant.alpha + determinant.beta;
    Eigen::VectorXd row(1 + numPairs + numPairs * (numPairs + 1) / 2);
    row(0) = 1.0;
    Eigen::Index column = 1;

    for (Eigen::Index p = 0; p < k; ++p)
    {
        for (Eigen::Index q = p; q < k; ++q)
        {
            row(column++) = (p == q ? 1.0 : 2.0) * total(p, q);
        }
    }

    const auto exchange = [](const Eigen::MatrixXd& d, auto p, auto q, auto r, auto s) {
        return 0.5 * (d(p, s) * d(r, q) + d(q, s) * d(r, p));
    };

    for (Eigen::Index p = 0; p < k; ++p)
    {
        for (Eigen::Index q = p; q < k; ++q)
        {
            for (Eigen::Index r = p; r < k; ++r)
            {
                for (Eigen::Index s = r == p ? q : r; s < k; ++s)
                {
                    const double twoBody = total(p, q) * total(r, s) -
                                           exchange(determinant.alpha, p, q, r, s) -
                                           exchange(determinant.beta, p, q, r, s);
                    const double multiplicity = (p == q ? 1.0 : 2.0) * (r == s ? 1.0 : 2.0) *
                                                (p == r && q == s ? 1.0 : 2.0);
                    row(column++) = 0.5 * multiplicity * twoBody;
                }
            }
        }
    }

    return row;
}

qcx::Result<std::vector<ActiveDeterminant>> SelectDeterminants(std::size_t numOrbitals,
                                                               std::size_t numElectrons,
                                                               double oversampling) {
    if (numOrbitals < 2 || numOrbitals > 8 || numElectrons < 1 ||
        numElectrons > 2 * numOrbitals - 1 || oversampling < 1.0)
    {
        return Invalid("SelectDeterminants: orbitals 2-8, electrons 1 to 2 k - 1, oversampling "
                       "at least 1");
    }

    const std::size_t parameters = numOrbitals * (numOrbitals + 1) / 2;
    const std::size_t poolSize = 12 * (1 + parameters + parameters * (parameters + 1) / 2);
    const std::size_t low = (numElectrons + 1) / 2;
    const bool hasHigh = low + 1 <= numOrbitals && low + 1 <= numElectrons;
    std::vector<ActiveDeterminant> pool;
    pool.reserve(poolSize);

    for (std::size_t i = 0; i < poolSize; ++i)
    {
        const std::size_t numAlpha = low + (hasHigh ? i % 2 : 0);
        const auto alphaSets = Combinations(numOrbitals, numAlpha);
        const auto betaSets = Combinations(numOrbitals, numElectrons - numAlpha);
        pool.push_back({.alpha = CandidateProjector(numOrbitals, alphaSets, i / 2),
                        .beta = CandidateProjector(numOrbitals, betaSets, 31 * (i / 2) + 17)});
    }

    Eigen::MatrixXd rows(DeterminantRow(pool.front()).size(),
                         static_cast<Eigen::Index>(pool.size()));

    for (std::size_t i = 0; i < pool.size(); ++i)
    {
        rows.col(static_cast<Eigen::Index>(i)) = DeterminantRow(pool[i]);
    }

    // Column pivoting picks the best-conditioned rows; repeated on what is left
    // until the oversampling is met.
    std::vector<ActiveDeterminant> chosen;
    std::size_t target = 0;

    while (true)
    {
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> factor(rows);
        factor.setThreshold(kRankThreshold);
        const auto rank = static_cast<std::size_t>(factor.rank());

        if (target == 0)
        {
            target = static_cast<std::size_t>(std::ceil(oversampling * static_cast<double>(rank)));
        }

        for (std::size_t i = 0; i < rank && chosen.size() < target; ++i)
        {
            const Eigen::Index pick = factor.colsPermutation().indices()(static_cast<int>(i));
            chosen.push_back(pool[static_cast<std::size_t>(pick)]);
            rows.col(pick).setZero();
        }

        if (chosen.size() >= target || rank == 0)
        {
            return chosen;
        }
    }
}

qcx::Result<ActiveHamiltonian> FitActiveHamiltonian(std::span<const ActiveDeterminant> determinants,
                                                    std::span<const double> energies) {
    if (determinants.empty() || determinants.size() != energies.size())
    {
        return Invalid("FitActiveHamiltonian: one energy per determinant is required");
    }

    const Eigen::Index k = determinants.front().alpha.rows();
    const auto count = static_cast<Eigen::Index>(determinants.size());
    Eigen::MatrixXd design(count, DeterminantRow(determinants.front()).size());
    Eigen::VectorXd target(count);

    for (Eigen::Index i = 0; i < count; ++i)
    {
        design.row(i) = DeterminantRow(determinants[static_cast<std::size_t>(i)]).transpose();
        target(i) = energies[static_cast<std::size_t>(i)];
    }

    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> factor;
    factor.setThreshold(kRankThreshold);
    factor.compute(design);
    const Eigen::VectorXd solution = factor.solve(target);

    ActiveHamiltonian result;
    result.constant = solution(0);
    result.oneElectron = Eigen::MatrixXd::Zero(k, k);
    result.twoElectron = Eigen::MatrixXd::Zero(k * k, k * k);
    result.rank = factor.rank();
    result.residual =
        std::sqrt((design * solution - target).squaredNorm() / static_cast<double>(count));
    Eigen::Index column = 1;

    for (Eigen::Index p = 0; p < k; ++p)
    {
        for (Eigen::Index q = p; q < k; ++q)
        {
            result.oneElectron(p, q) = solution(column);
            result.oneElectron(q, p) = solution(column++);
        }
    }

    for (Eigen::Index p = 0; p < k; ++p)
    {
        for (Eigen::Index q = p; q < k; ++q)
        {
            for (Eigen::Index r = p; r < k; ++r)
            {
                for (Eigen::Index s = r == p ? q : r; s < k; ++s)
                {
                    const double value = solution(column++);

                    for (const auto& [bra, ket] : {std::pair{p * k + q, r * k + s},
                                                   std::pair{q * k + p, r * k + s},
                                                   std::pair{p * k + q, s * k + r},
                                                   std::pair{q * k + p, s * k + r}})
                    {
                        result.twoElectron(bra, ket) = value;
                        result.twoElectron(ket, bra) = value;
                    }
                }
            }
        }
    }

    return result;
}

} // namespace qcx::correlation
