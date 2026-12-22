#pragma once

/// \file
/// Basis sets assembled from shells, through the one constructor BasisSet
/// offers: its NWChem parser. Seventeen digits round-trip a double, and the
/// parser's renormalisation rescales an already normalised shell by one.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"

#include <format>
#include <string>
#include <string_view>

namespace qcx::correlation::internal {

inline constexpr std::string_view kBasisHeader = "BASIS \"ao basis\" SPHERICAL PRINT\n";
inline constexpr std::string_view kShellLetters = "SPDFGHI";

/// Appends one shell as NWChem text.
inline void AppendShell(std::string& text, std::string_view symbol, const basisset::Shell& shell) {
    text += std::format(
        "{} {}\n", symbol, kShellLetters[static_cast<std::size_t>(shell.angularMomentum)]);

    for (std::size_t p = 0; p < shell.exponents.size(); ++p)
    {
        text += std::format("{:.17E}", shell.exponents[p]);

        for (const auto& contraction : shell.coefficients)
        {
            text += std::format(" {:.17E}", contraction[p]);
        }

        text += '\n';
    }
}

} // namespace qcx::correlation::internal
