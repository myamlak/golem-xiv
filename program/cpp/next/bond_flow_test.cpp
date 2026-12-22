// Reads n, atoms, density and expected factors from stdin (written by make_bond_flow_case.py) and compares.
#include "bond_flow.hpp"
#include <iostream>

int main() {
    double worst = 0.0;
    int cases = 0;
    Eigen::Index size = 0;
    std::size_t numAtoms = 0;

    while (std::cin >> size >> numAtoms)
    {
        std::vector<qcx::correlation::AtomRange> atoms(numAtoms);
        for (auto& atom : atoms) { std::cin >> atom.begin >> atom.count; }
        Eigen::MatrixXd density(size, size);
        Eigen::MatrixXd expected(size, size);
        for (Eigen::Index k = 0; k < size * size; ++k) { std::cin >> density(k / size, k % size); }
        for (Eigen::Index k = 0; k < size * size; ++k) { std::cin >> expected(k / size, k % size); }
        worst = std::max(worst, (qcx::correlation::BondFlowFactors(density, atoms) - expected).cwiseAbs().maxCoeff());
        ++cases;
    }

    std::cout << cases << " cases, largest deviation " << worst << '\n';
    return cases > 0 && worst < 1e-9 ? 0 : 1;
}
