#pragma once

/// \file
/// The two-site-referenced static correlation energy in its reduced pair space.
///
/// The energy is a sum of F over the eigenvalues of the weighted spin response
/// of a single determinant. The sharing weights have rank at most the number
/// of valence occupied orbitals and of valence atomic orbitals, so the whole
/// problem closes in a pair space whose dimension does not grow with the
/// orbital basis: the reduction is exact, not a truncation.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <span>
#include <vector>

namespace qcx::correlation {

/// \addtogroup qcx-correlation
/// \{

/// The numerical settings of the static correlation energy.
struct StaticCorrelationOptions {
    /// Sharing weights below this are dropped (absolute, weights lie in [0, 1]).
    double weightThreshold = 1e-10;

    /// Orbital gaps are not allowed to fall below this value, in hartree.
    double gapFloor = 2e-3;

    /// Points of the logarithmic imaginary-frequency rule.
    std::size_t numFrequencies = 34;

    /// Smallest and largest nonzero frequency of the rule, in hartree.
    double lowestFrequency = 1e-4;
    double highestFrequency = 1e3; ///< See lowestFrequency.
};

/// The orbital quantities the energy is built from, in any orthonormal
/// occupied and virtual bases.
struct StaticCorrelationReference {
    Eigen::MatrixXd occupiedFock; ///< Local-potential Fock matrix, occupied block.
    Eigen::MatrixXd virtualFock; ///< The same operator, virtual block.
    Eigen::MatrixXd occupiedSharing; ///< Occupied sharing weights, eigenvalues in [0, 1].
    Eigen::MatrixXd virtualSharing; ///< Virtual sharing weights, eigenvalues in [0, 1].
};

/// The static correlation energy and its derivative with respect to the
/// reduced interaction.
struct StaticCorrelationResult {
    double energy = 0.0; ///< Static correlation energy, hartree.

    /// dE/dK in the reduced pair space. Contracted with the pair products of
    /// the reduced orbitals it gives the change of the on-top pair density.
    Eigen::MatrixXd pairAmplitudes;

    /// The same contraction with the unpaired response in place of dF/dsigma:
    /// the part of the pair-density change that belongs to unpaired electrons.
    /// It feeds the spin polarisation seen by the semilocal functional.
    Eigen::MatrixXd unpairedAmplitudes;

    double smallestGap = 0.0; ///< Smallest orbital gap before the floor, hartree.
};

/// The sharing weights of an orbital block: twice the electron-number
/// variance of each fragment, 2 sum_A (s_A - s_A s_A).
///
/// \param fragmentOverlaps One symmetric matrix per fragment: the overlaps of
/// the orbitals over that fragment's orthonormal atomic orbitals.
/// \returns The weight matrix: 1 for an evenly shared two-centre orbital, 0
/// for an orbital on one fragment; or kInvalidArgument on inconsistent shapes.
qcx::Result<Eigen::MatrixXd> BuildSharingWeights(std::span<const Eigen::MatrixXd> fragmentOverlaps);

/// The reduced pair space and the energy evaluated in it.
class StaticCorrelation {
public:
    /// Diagonalises the gaps and the sharing weights.
    /// \param reference The orbital quantities; the two occupied and the two
    /// virtual matrices must be square and agree in size.
    /// \param options Numerical settings.
    /// \returns The evaluator, or kInvalidArgument on bad shapes or settings.
    static qcx::Result<StaticCorrelation> Create(const StaticCorrelationReference& reference,
                                                 const StaticCorrelationOptions& options = {});

    /// The weighted occupied orbitals of the reduced space, as columns over
    /// the reference's occupied basis.
    [[nodiscard]] const Eigen::MatrixXd& OccupiedTransform() const {
        return _occupiedTransform;
    }

    /// The weighted virtual orbitals of the reduced space, as columns over
    /// the reference's virtual basis.
    [[nodiscard]] const Eigen::MatrixXd& VirtualTransform() const {
        return _virtualTransform;
    }

    /// Number of orbital pairs of the reduced space.
    [[nodiscard]] Eigen::Index NumPairs() const {
        return _occupiedTransform.cols() * _virtualTransform.cols();
    }

    /// Evaluates the energy.
    /// \param interaction The exchange-type integrals (a y | b x) over the
    /// weighted orbitals, at row (a, x) and column (b, y), the virtual index
    /// running fastest; symmetric, NumPairs() square.
    /// \returns The energy, the pair amplitudes and the smallest gap, or
    /// kInvalidArgument on a wrong shape.
    [[nodiscard]] qcx::Result<StaticCorrelationResult> Evaluate(
        const Eigen::MatrixXd& interaction) const;

private:
    StaticCorrelation() = default;

    [[nodiscard]] Eigen::MatrixXd ReducedPropagator(double frequency) const;

    StaticCorrelationOptions _options;
    Eigen::VectorXd _occupiedEnergies;
    Eigen::VectorXd _virtualEnergies;
    Eigen::MatrixXd _occupiedRange; // eigenbasis of the gaps x weight eigenvectors
    Eigen::MatrixXd _virtualRange;
    Eigen::MatrixXd _occupiedTransform;
    Eigen::MatrixXd _virtualTransform;
};

/// \}
} // namespace qcx::correlation
