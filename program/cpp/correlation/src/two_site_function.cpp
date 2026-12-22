#include "qcx/correlation/two_site_function.hpp"

#include <cmath>
#include <cstddef>

namespace qcx::correlation {

namespace {

// The nearest singularity of the integrand is pi / 4 away from the real axis,
// so the error is about exp(-pi^2 / (2 h)): below 1e-17 at this step.
constexpr double kStep = 0.12;

// The unpaired response has second-order poles at the same distance.
constexpr double kUnpairedStep = 0.1;

// sech^2(y) has fallen by exp(-40) this far beyond the turning point.
constexpr double kTail = 20.0;

} // namespace

TwoSiteValue EvaluateTwoSiteFunction(double sigma) noexcept {
    const double magnitude = std::abs(sigma);

    if (magnitude == 0.0)
    {
        return {.value = 0.0, .derivative = 0.0};
    }

    const double upper = 0.5 * std::log1p(magnitude) + kTail;
    const auto count = static_cast<std::size_t>(upper / kStep) + 1;
    double value = 0.0;
    double derivative = 0.0;

    for (std::size_t i = 0; i < count; ++i)
    {
        const double sech = 1.0 / std::cosh(kStep * static_cast<double>(i));
        // Half of sech^2, so that x = magnitude * scale.
        const double scale = 0.5 * sech * sech;
        const double x = magnitude * scale;
        const double root = std::sqrt(1.0 + x * x);
        const double weight = i == 0 ? 0.5 * kStep : kStep;
        // (root - 1) is written as x^2 / (root + 1): no cancellation at small x.
        value += weight * (x * x / root - 0.5 * x * x / (root + 1.0));
        derivative += weight * scale * (x * (2.0 + x * x) / (root * root * root) - 0.5 * x / root);
    }

    return {.value = std::copysign(4.0 * value, -sigma), .derivative = -4.0 * derivative};
}

double EvaluateUnpairedResponse(double sigma) noexcept {
    const double magnitude = std::abs(sigma);
    const double upper = 0.5 * std::log1p(magnitude) + kTail;
    const auto count = static_cast<std::size_t>(upper / kUnpairedStep) + 1;
    double value = 0.0;

    for (std::size_t i = 0; i < count; ++i)
    {
        const double sech = 1.0 / std::cosh(kUnpairedStep * static_cast<double>(i));
        const double square = sech * sech;
        const double z = 0.5 * magnitude * square;
        const double denominator = 1.0 + z * z;
        const double weight = i == 0 ? 0.5 * kUnpairedStep : kUnpairedStep;
        value -= weight * square * z * z * (2.0 / denominator + 0.5) / denominator;
    }

    return 2.0 * value;
}

} // namespace qcx::correlation
