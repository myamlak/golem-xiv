#pragma once

/// \file
/// Vertex factors of the bond-flow weight: which part of an orbital takes part in static correlation.
/// Intended to replace BuildSharingWeights in the module `correlation` when checkpoint 2 is passed.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

namespace qcx::correlation {

/// Half-open range of orthonormal valence orbitals that belong to one atom.
struct AtomRange {
    Eigen::Index begin = 0; ///< First orbital of the atom.
    Eigen::Index count = 0; ///< Number of its orbitals.
};

/// Builds the block-diagonal factor L from the one-spin density matrix P of the occupied orbitals.
///
/// For atom A:  T = P_AA - P_AA^2,  Q = sum_B P_AB P_BB P_BA,
///              nu = (P_AA + T^{-1/2} Q T^{-1/2}) / 2,  L_A = (4 nu (1 - nu))^{1/4} on the range of T.
/// The pair integrals are then built from L * occupied and L * virtuals instead of the plain coefficients.
///
/// \param density One-spin density matrix over orthonormal valence orbitals; idempotent.
/// \param atoms Disjoint ranges that cover all orbitals.
/// \param sharingFloor Eigenvalues of T below this belong to lone pairs or empty orbitals and get no weight.
/// \returns A symmetric matrix with eigenvalues in [0, 1].
inline Eigen::MatrixXd BondFlowFactors(const Eigen::MatrixXd& density,
                                       const std::vector<AtomRange>& atoms,
                                       double sharingFloor = 1e-7) {
    Eigen::MatrixXd factors = Eigen::MatrixXd::Zero(density.rows(), density.cols());

    for (const AtomRange& a : atoms)
    {
        const Eigen::MatrixXd own = density.block(a.begin, a.begin, a.count, a.count);
        const Eigen::MatrixXd shared = own - own * own;
        Eigen::MatrixXd partners = Eigen::MatrixXd::Zero(a.count, a.count);

        for (const AtomRange& b : atoms)
        {
            if (b.begin == a.begin)
            {
                continue;
            }

            const Eigen::MatrixXd bond = density.block(a.begin, b.begin, a.count, b.count);
            partners += bond * density.block(b.begin, b.begin, b.count, b.count) * bond.transpose();
        }

        // Eigenvalues are ascending, so the shared subspace is the last block of columns.
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sharing(shared);
        const Eigen::Index kept = (sharing.eigenvalues().array() > sharingFloor).count();

        if (kept == 0)
        {
            continue;
        }

        const Eigen::MatrixXd range = sharing.eigenvectors().rightCols(kept);
        const Eigen::MatrixXd scaled =
            range * sharing.eigenvalues().tail(kept).cwiseSqrt().cwiseInverse().asDiagonal();
        const Eigen::MatrixXd filling = 0.5 * (range.transpose() * own * range +
                                               scaled.transpose() * partners * scaled);
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(filling);
        const Eigen::VectorXd root = solver.eigenvalues().unaryExpr([](double nu) {
            const double bounded = std::clamp(nu, 0.0, 1.0);
            return std::pow(4.0 * bounded * (1.0 - bounded), 0.25);
        });
        const Eigen::MatrixXd vectors = range * solver.eigenvectors();
        factors.block(a.begin, a.begin, a.count, a.count) =
            vectors * root.asDiagonal() * vectors.transpose();
    }

    return factors;
}

} // namespace qcx::correlation
