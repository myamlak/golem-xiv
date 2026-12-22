#pragma once

/// \file
/// The two-site-referenced static correlation energy of a closed-shell
/// molecule, evaluated from its orbitals with direct integrals.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/correlation/static_correlation.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace qcx::integrals {
class DirectJkFockBuilder;
class TwoElectronKernel;
} // namespace qcx::integrals

namespace qcx::correlation {

/// \addtogroup qcx-correlation
/// \{

/// Orthonormal atomic orbitals that span the occupied space, one set per atom.
struct ValenceOrbitals {
    Eigen::MatrixXd coefficients; ///< Intrinsic atomic orbitals over the basis, as columns.
    std::vector<Eigen::Index> atomOffsets; ///< First orbital of every atom, plus the end.
};

/// Builds intrinsic atomic orbitals [Knizia2013].
/// \param molecule The molecule.
/// \param basisSet The orbital basis.
/// \param minimalBasis The reference minimal basis; covers every element.
/// \param occupied Orthonormal occupied orbitals over the basis, as columns.
/// \returns The orbitals, or an Error from the overlap build.
qcx::Result<ValenceOrbitals> BuildValenceOrbitals(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  const qcx::basisset::BasisSet& minimalBasis,
                                                  const Eigen::MatrixXd& occupied);

/// The energy with the orbitals its pair space is built from.
struct MolecularStaticCorrelation {
    StaticCorrelationResult result; ///< Energy and amplitudes in the reduced space.
    Eigen::MatrixXd occupied; ///< Weighted occupied orbitals over the basis.
    Eigen::MatrixXd virtuals; ///< Weighted virtual orbitals over the basis.

    /// The on-top pair density removed by unpaired electrons at one point.
    /// \param basisValues Values of the basis functions at the point.
    /// \returns The change of the pair density, bohr^-6; not positive.
    [[nodiscard]] double PairDensityShift(const Eigen::VectorXd& basisValues) const;
};

/// The spin polarisation a semilocal functional is to be evaluated at.
///
/// An uncorrelated closed-shell density has the pair density n^2 / 4; an
/// open-shell density of polarisation zeta has n^2 (1 - zeta^2) / 4.
/// \param density Electron density, bohr^-3.
/// \param pairDensityShift The value of PairDensityShift at the same point.
/// \returns zeta in [0, 1]; zero where the density vanishes.
[[nodiscard]] double EffectiveSpinPolarisation(double density, double pairDensityShift) noexcept;

/// Evaluates the static correlation energy of a restricted determinant.
///
/// The pair space needs at most one exchange build per reduced orbital pair,
/// and their number does not depend on the basis set.
/// \param molecule The molecule.
/// \param basisSet The orbital basis.
/// \param minimalBasis Reference basis of the valence orbitals.
/// \param exchangeBuilder Direct builder over the same molecule and basis,
/// able to build exchange for unsymmetric densities.
/// \param coefficients All orthonormal molecular orbitals, occupied first.
/// \param numOccupied Number of doubly occupied orbitals.
/// \param localFock Fock matrix over the basis with a local exchange potential;
/// its occupied-virtual gaps are positive where Hartree-Fock gaps need not be.
/// \param options Numerical settings.
/// \param kernel Interaction of the exchange integrals; null for 1/r. The
/// range-separated functional passes erf(mu r)/r.
/// \returns The energy, or the Error of the step that failed.
qcx::Result<MolecularStaticCorrelation> ComputeStaticCorrelation(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& minimalBasis,
    const qcx::integrals::DirectJkFockBuilder& exchangeBuilder,
    const Eigen::MatrixXd& coefficients,
    std::size_t numOccupied,
    const Eigen::MatrixXd& localFock,
    const StaticCorrelationOptions& options = {},
    const qcx::integrals::TwoElectronKernel* kernel = nullptr);

/// \}
} // namespace qcx::correlation
