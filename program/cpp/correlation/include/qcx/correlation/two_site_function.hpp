#pragma once

/// \file
/// The scalar function F of the two-site-referenced static correlation energy.
///
/// F is fixed by one requirement: summed over the spin-response eigenvalues of
/// two electrons on two sites and integrated over imaginary frequency, it must
/// return the exact correlation energy of that model at every repulsion.

namespace qcx::correlation {

/// \defgroup qcx-correlation Correlation module
/// Correlation energies that are functionals of the occupied and virtual
/// orbitals rather than of the density alone.
/// \{

/// F and its derivative at one argument.
struct TwoSiteValue {
    double value; ///< F(sigma).
    double derivative; ///< dF/dsigma.
};

/// Evaluates F and F' at a signed spin-response eigenvalue.
///
/// For sigma >= 0,
///
///     F(sigma) = -4 int_0^inf B(sigma sech^2(y) / 2) dy,
///     B(x) = x^2 / sqrt(1 + x^2) - (sqrt(1 + x^2) - 1) / 2,
///
/// and F is odd. The integrand is analytic and decays exponentially, so the
/// trapezoidal rule converges geometrically; a fixed step reaches double
/// precision for every argument and no table is needed. F(sigma) tends to
/// -sigma^2 / 2 at small sigma (second-order perturbation theory) and to
/// -sigma at large sigma (the saturated bond).
/// \param sigma Any finite spin-response eigenvalue.
/// \returns F and F' at \p sigma; both are finite for every finite argument.
[[nodiscard]] TwoSiteValue EvaluateTwoSiteFunction(double sigma) noexcept;

/// Evaluates the unpaired-electron response G at a spin-response eigenvalue.
///
/// G plays the part of F' in the on-top pair density. It is fixed by the same
/// two-site model through the electrons its exact ground state leaves unpaired,
///
///     int G(sigma(w)) (dsigma/ds0)(w) dw / (2 pi) = -x^2 / (1 + x^2), x = U / (2 D),
///
/// whose closed form is
///
///     G(sigma) = 2 int_0^inf sech^2(y) [z phi'(z) + phi(z) / 2] dy,
///     phi(z) = -z^2 / (1 + z^2), z = sigma sech^2(y) / 2.
///
/// F' is linear in a weak repulsion, because it also counts the dynamic
/// correlation of a normal bond, which the semilocal functional already holds.
/// G is quadratic there, and both tend to -1 in a broken bond.
/// \param sigma Any finite spin-response eigenvalue; G is even in it.
/// \returns G(\p sigma), between -1 and 0 up to rounding.
[[nodiscard]] double EvaluateUnpairedResponse(double sigma) noexcept;

/// \}
} // namespace qcx::correlation
