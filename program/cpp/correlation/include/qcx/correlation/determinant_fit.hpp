#pragma once

/// \file
/// The determination of an active-space Hamiltonian from the energies of
/// single determinants.
///
/// A density functional assigns an energy to every determinant built from
/// rotated active orbitals. A spin-free one- and two-electron Hamiltonian in
/// the same space assigns one too, linear in its integrals. A finite set of
/// determinants fixes every combination of integrals that determinants can
/// see; the set below is deterministic and near-optimally conditioned.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <span>
#include <vector>

namespace qcx::correlation {

/// \addtogroup qcx-correlation
/// \{

/// One determinant: its spin density matrices over the active orbitals, each
/// an idempotent matrix.
struct ActiveDeterminant {
    Eigen::MatrixXd alpha; ///< Spin-up density matrix.
    Eigen::MatrixXd beta; ///< Spin-down density matrix.
};

/// The spin-free active-space Hamiltonian.
struct ActiveHamiltonian {
    double constant = 0.0; ///< Energy of the inactive part, hartree.
    Eigen::MatrixXd oneElectron; ///< h_pq over active orbitals.
    Eigen::MatrixXd twoElectron; ///< (pq|rs) at row p k + q and column r k + s.
    double residual = 0.0; ///< Root-mean-square misfit of the input energies.
    Eigen::Index rank = 0; ///< Number of determined parameters.
};

/// The energy of a determinant as a linear form in the Hamiltonian's
/// parameters: the constant, h_pq (p <= q) and (pq|rs) over ordered pairs.
/// \param determinant The determinant; both matrices square and of one size.
/// \returns The coefficients of the linear form.
[[nodiscard]] Eigen::VectorXd DeterminantRow(const ActiveDeterminant& determinant);

/// Selects the determinants whose energies are to be computed.
///
/// Candidates are axis determinants turned by products of plane rotations with
/// angles 0, 30, 45 and 60 degrees, taken in a fixed order; a pivoted
/// orthogonal factorisation keeps the best-conditioned subset.
/// \param numOrbitals Active orbitals, 2 to 8.
/// \param numElectrons Active electrons, 1 to 2 numOrbitals - 1.
/// \param oversampling Determinants per determined parameter; at least 1.
/// \returns The determinants, spin projections 0 and 1 alternating (1/2 and
/// 3/2 for odd electron counts), or kInvalidArgument outside the ranges.
qcx::Result<std::vector<ActiveDeterminant>> SelectDeterminants(std::size_t numOrbitals,
                                                               std::size_t numElectrons,
                                                               double oversampling = 1.5);

/// Fits the Hamiltonian to determinant energies by minimum-norm least squares.
/// \param determinants The determinants.
/// \param energies Their energies, hartree, in the same order.
/// \returns The Hamiltonian, or kInvalidArgument when the counts differ or are
/// zero.
qcx::Result<ActiveHamiltonian> FitActiveHamiltonian(std::span<const ActiveDeterminant> determinants,
                                                    std::span<const double> energies);

/// \}
} // namespace qcx::correlation
