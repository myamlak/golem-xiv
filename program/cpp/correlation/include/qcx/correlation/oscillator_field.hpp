#pragma once

/// \file
/// The long-range correlation energy of the exchange-hole oscillator field.
///
/// Every electron oscillates in its own exchange hole; the oscillators are
/// coupled by the Coulomb field of their charge clouds. The occupied orbitals
/// and a grid are the only input: no virtual orbitals, atoms-in-molecules
/// partition or fitted parameters enter.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace qcx::correlation {

/// \addtogroup qcx-correlation
/// \{

/// Numerical settings of the oscillator field.
struct OscillatorFieldOptions {
    /// Range-separation parameter in 1/bohr; zero keeps the full interaction.
    double rangeSeparation = 0.0;

    /// Even-tempered auxiliary exponents: the smallest one and their ratio.
    double lowestExponent = 0.04;
    double exponentRatio = 2.6; ///< See lowestExponent.

    /// Number of s, p and d exponents on H and He, and on every other element.
    std::array<std::size_t, 3> lightShells = {6, 5, 3};
    std::array<std::size_t, 3> heavyShells = {9, 8, 5}; ///< See lightShells.

    /// Auxiliary combinations with an overlap eigenvalue below this are dropped.
    double linearDependence = 1e-7;

    /// Points of the imaginary-frequency rule and its scale in hartree.
    std::size_t numFrequencies = 10;
    double frequencyScale = 0.8; ///< See numFrequencies.

    /// Grid points of lower density are skipped, bohr^-3.
    double densityFloor = 1e-8;
};

/// The energy and the leading dispersion coefficient.
struct OscillatorField {
    double energy = 0.0; ///< Correlation energy of the field, hartree.
    double isotropicC6 = 0.0; ///< C6 of the molecule with itself, atomic units.
};

/// Builds the even-tempered auxiliary basis of the field.
/// \param molecule The molecule whose elements are covered.
/// \param options Exponents and shell counts.
/// \returns The basis, or the parser's Error.
qcx::Result<qcx::basisset::BasisSet> BuildFieldBasis(const qcx::molecule::Molecule& molecule,
                                                     const OscillatorFieldOptions& options);

/// Gradients of the auxiliary functions, each convolved with one isotropic
/// Gaussian cloud: the field an extended charge feels. Closed form for s, p
/// and d functions.
/// \param molecule The molecule.
/// \param fieldBasis Uncontracted s, p and d shells.
/// \param point Position, bohr.
/// \param cloudVariance Variance of the cloud per direction, bohr^2.
/// \returns Rows: functions in the order of the integral code; columns x, y, z.
[[nodiscard]] Eigen::MatrixX3d SmearedGradients(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& fieldBasis,
                                                const std::array<double, 3>& point,
                                                double cloudVariance);

/// Evaluates the field.
/// \param molecule The molecule.
/// \param basisSet The orbital basis.
/// \param occupied Doubly occupied orthonormal orbitals over the basis.
/// \param points Grid points, bohr.
/// \param weights Their quadrature weights.
/// \param options Numerical settings.
/// \returns Energy and C6, or the Error of the step that failed.
qcx::Result<OscillatorField> ComputeOscillatorField(const qcx::molecule::Molecule& molecule,
                                                    const qcx::basisset::BasisSet& basisSet,
                                                    const Eigen::MatrixXd& occupied,
                                                    std::span<const std::array<double, 3>> points,
                                                    std::span<const double> weights,
                                                    const OscillatorFieldOptions& options = {});

/// \}
} // namespace qcx::correlation
