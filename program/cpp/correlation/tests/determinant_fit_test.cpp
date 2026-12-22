#include "qcx/correlation/determinant_fit.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace {

using qcx::correlation::ActiveDeterminant;
using qcx::correlation::ActiveHamiltonian;
using qcx::correlation::DeterminantRow;
using qcx::correlation::FitActiveHamiltonian;
using qcx::correlation::SelectDeterminants;

/// The energy of a determinant under an explicit Hamiltonian, by index sums.
double DirectEnergy(const ActiveHamiltonian& hamiltonian, const ActiveDeterminant& determinant) {
    const Eigen::Index k = determinant.alpha.rows();
    const Eigen::MatrixXd total = determinant.alpha + determinant.beta;
    double energy = hamiltonian.constant + hamiltonian.oneElectron.cwiseProduct(total).sum();

    for (Eigen::Index p = 0; p < k; ++p)
    {
        for (Eigen::Index q = 0; q < k; ++q)
        {
            for (Eigen::Index r = 0; r < k; ++r)
            {
                for (Eigen::Index s = 0; s < k; ++s)
                {
                    energy += 0.5 * hamiltonian.twoElectron(p * k + q, r * k + s) *
                              (total(p, q) * total(r, s) -
                               determinant.alpha(p, s) * determinant.alpha(r, q) -
                               determinant.beta(p, s) * determinant.beta(r, q));
                }
            }
        }
    }

    return energy;
}

ActiveHamiltonian RandomHamiltonian(Eigen::Index k, std::mt19937& engine) {
    std::normal_distribution<double> normal;
    ActiveHamiltonian hamiltonian;
    hamiltonian.constant = normal(engine);
    hamiltonian.oneElectron = Eigen::MatrixXd::NullaryExpr(k, k, [&] { return normal(engine); });
    hamiltonian.oneElectron =
        (hamiltonian.oneElectron + hamiltonian.oneElectron.transpose()).eval();
    // (pq|rs) = sum_P B_pq^P B_rs^P with symmetric B has the full index symmetry.
    hamiltonian.twoElectron = Eigen::MatrixXd::Zero(k * k, k * k);

    for (int term = 0; term < 12; ++term)
    {
        Eigen::MatrixXd factor = Eigen::MatrixXd::NullaryExpr(k, k, [&] { return normal(engine); });
        factor = (factor + factor.transpose()).eval();
        const Eigen::Map<const Eigen::VectorXd> flat(factor.data(), k * k);
        hamiltonian.twoElectron += 0.1 * flat * flat.transpose();
    }

    return hamiltonian;
}

Eigen::MatrixXd RandomProjector(Eigen::Index k, Eigen::Index count, std::mt19937& engine) {
    std::normal_distribution<double> normal;
    const Eigen::MatrixXd seed = Eigen::MatrixXd::NullaryExpr(k, k, [&] { return normal(engine); });
    const Eigen::MatrixXd q = Eigen::HouseholderQR<Eigen::MatrixXd>(seed).householderQ();
    return q.leftCols(count) * q.leftCols(count).transpose();
}

struct Space {
    std::size_t orbitals;
    std::size_t electrons;
    Eigen::Index parameters; // combinations of integrals visible to determinants
};

class DeterminantFit : public ::testing::TestWithParam<Space> {};

// The selected determinants must determine the energy of EVERY determinant of
// the space: exact input energies in, exact energies of unseen ones out.
TEST_P(DeterminantFit, PredictsUnseenDeterminants) {
    const Space space = GetParam();
    const auto k = static_cast<Eigen::Index>(space.orbitals);
    std::mt19937 engine(11);
    const ActiveHamiltonian exact = RandomHamiltonian(k, engine);
    const auto determinants = SelectDeterminants(space.orbitals, space.electrons);
    ASSERT_TRUE(determinants.has_value());
    std::vector<double> energies;

    for (const ActiveDeterminant& determinant : *determinants)
    {
        EXPECT_LT((determinant.alpha * determinant.alpha - determinant.alpha).norm(), 1e-12);
        energies.push_back(DirectEnergy(exact, determinant));
    }

    const auto fitted = FitActiveHamiltonian(*determinants, energies);
    ASSERT_TRUE(fitted.has_value());
    EXPECT_EQ(fitted->rank, space.parameters);
    EXPECT_LT(fitted->residual, 1e-11);

    for (int trial = 0; trial < 20; ++trial)
    {
        const Eigen::Index numAlpha = static_cast<Eigen::Index>((space.electrons + 1) / 2);
        const ActiveDeterminant unseen{
            .alpha = RandomProjector(k, numAlpha, engine),
            .beta =
                RandomProjector(k, static_cast<Eigen::Index>(space.electrons) - numAlpha, engine)};
        EXPECT_NEAR(DirectEnergy(*fitted, unseen), DirectEnergy(exact, unseen), 1e-10);
    }
}

INSTANTIATE_TEST_SUITE_P(Spaces,
                         DeterminantFit,
                         ::testing::Values(Space{2, 2, 6}, Space{3, 4, 21}, Space{4, 4, 55}));

TEST(DeterminantRow, IsTheEnergyAsALinearForm) {
    std::mt19937 engine(5);
    const ActiveDeterminant determinant{.alpha = RandomProjector(3, 2, engine),
                                        .beta = RandomProjector(3, 1, engine)};
    const Eigen::VectorXd row = DeterminantRow(determinant);
    EXPECT_EQ(row.size(), 1 + 6 + 21);
    EXPECT_EQ(row(0), 1.0);
}

TEST(SelectDeterminants, RefusesOutsideTheRange) {
    EXPECT_FALSE(SelectDeterminants(1, 1).has_value());
    EXPECT_FALSE(SelectDeterminants(3, 6).has_value());
}

} // namespace
