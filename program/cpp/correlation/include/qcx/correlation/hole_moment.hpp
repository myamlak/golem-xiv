#pragma once

/// \file
/// The averaged second moment of the exchange hole and the local oscillator
/// built from it.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <span>

namespace qcx::correlation {

/// \addtogroup qcx-correlation
/// \{

/// Moments of the doubly occupied orbitals about the coordinate origin.
struct OrbitalMoments {
    std::array<Eigen::MatrixXd, 3> dipole; ///< (i| r_a |j).
    std::array<std::array<Eigen::MatrixXd, 3>, 3> second; ///< (i| r_a r_b |j).
};

/// Averages the second moment of the closed-shell exchange hole over the hole.
///
/// The hole seen from r is h(r, r') = 2 |sum_i phi_i(r) phi_i(r')|^2 / n(r);
/// its second moment about r is
///
///     s_ab(r) = int h(r, r') (r'_a - r_a)(r'_b - r_b) dr',
///
/// and the averaged moment is sBar_ab(r) = (1/2) int h(r, r') s_ab(r') dr'.
/// The second moment measures the distance between two points of the hole, each
/// of which contributes one variance; the factor one half leaves the variance
/// of a single electron, so for one localised orbital sBar is that orbital's
/// own variance and an oscillator with it reproduces the orbital. Both are
/// invariant under rotations of the occupied orbitals and of the molecule.
/// The average is a quadratic form in the orbitals, so it needs one pass over
/// the grid to accumulate a matrix and one to evaluate it.
class HoleMoment {
public:
    /// \param moments Moments over the occupied orbitals; all square, one size.
    /// \returns The accumulator, or kInvalidArgument on inconsistent shapes.
    static qcx::Result<HoleMoment> Create(OrbitalMoments moments);

    /// The second moment of the hole at one point, before averaging.
    /// \param point Position, bohr.
    /// \param orbitals Occupied orbital values at \p point.
    /// \pre orbitals.size() equals the number of occupied orbitals.
    [[nodiscard]] Eigen::Matrix3d Local(const Eigen::Vector3d& point,
                                        const Eigen::VectorXd& orbitals) const;

    /// Adds one grid point to the averaging matrix.
    /// \param weight Quadrature weight.
    /// \param point Position, bohr.
    /// \param orbitals Occupied orbital values at \p point.
    void Accumulate(double weight, const Eigen::Vector3d& point, const Eigen::VectorXd& orbitals);

    /// The averaged second moment at one point; call after the whole grid has
    /// been accumulated.
    /// \param orbitals Occupied orbital values at the point.
    /// \returns sBar_ab, bohr^2; zero where the density vanishes.
    [[nodiscard]] Eigen::Matrix3d Averaged(const Eigen::VectorXd& orbitals) const;

private:
    HoleMoment() = default;

    OrbitalMoments _moments;
    std::array<std::array<Eigen::MatrixXd, 3>, 3> _averaging;
};

/// The oscillator an electron performs inside its exchange hole.
///
/// Its frequency matrix is W = sBar^-1 / 2 and its susceptibility per electron
/// is (W^2 + u^2)^-1, the Kirkwood closure applied at every point.
struct LocalOscillator {
    Eigen::Matrix3d axes; ///< Principal axes of sBar, as columns.
    Eigen::Vector3d frequencies; ///< Eigenvalues of W, hartree.
    double cloudVariance; ///< tr sBar / 3, bohr^2: the smearing of the charge.

    /// Susceptibility per electron at imaginary frequency \p u.
    [[nodiscard]] Eigen::Matrix3d Susceptibility(double u) const;
};

/// Builds the oscillator from an averaged second moment.
/// \param averagedMoment sBar, bohr^2; symmetric.
/// \param rangeSeparation Range-separation parameter in 1/bohr; the attenuated
/// interaction erf(mu r)/r acts on the clouds as an extra variance 1/(4 mu^2).
/// Zero or a negative value means the full interaction.
/// \returns The oscillator.
[[nodiscard]] LocalOscillator MakeLocalOscillator(const Eigen::Matrix3d& averagedMoment,
                                                  double rangeSeparation);

/// The correlation energy of the coupled oscillators in an auxiliary basis,
///
///     E = (1 / 2 pi) int_0^inf du Tr[ln(1 + K^-1 M(u)) - K^-1 M(u)].
///
/// \param metric K_PQ = int grad P . grad Q / (4 pi); positive definite.
/// \param couplings M_PQ(u) = int n grad Pbar . chi(u) . grad Qbar at every
/// frequency node, with the auxiliary functions smeared by the cloud variance.
/// \param frequencyWeights One quadrature weight per node.
/// \returns The energy in hartree, or kInvalidArgument when the shapes differ
/// or the metric is not positive definite.
qcx::Result<double> OscillatorFieldEnergy(const Eigen::MatrixXd& metric,
                                          std::span<const Eigen::MatrixXd> couplings,
                                          std::span<const double> frequencyWeights);

/// \}
} // namespace qcx::correlation
