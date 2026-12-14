// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "PointwiseFunctions/AnalyticData/Xcts/BinaryWeights.hpp"

#include <array>
#include <cstddef>
#include <pup.h>
#include <pup_stl.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Options/Context.hpp"
#include "Options/ParseError.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace Xcts::AnalyticData::BinaryWeights {

namespace {
// The step 1/2 - 1/2 tanh((r - center) / width)
DataVector step(const DataVector& r, const double center, const double width) {
  return 0.5 - 0.5 * tanh((r - center) / width);
}

// The radial derivative of the step, -1/2 sech^2((r - center) / width) / width.
// Written with a decaying exponential, sech^2(u) = 4 e^(-2|u|) / (1 +
// e^(-2|u|))^2, because cosh overflows far from the step.
DataVector deriv_step(const DataVector& r, const double center,
                      const double width) {
  const DataVector exponential = exp(-2. * abs(r - center) / width);
  return -2. * exponential / (width * square(1. + exponential));
}
}  // namespace

TanhStep::TanhStep(const std::array<double, 2>& local_centers,
                   const std::array<double, 2>& local_widths,
                   const Options::Context& context)
    : centers(local_centers), widths(local_widths) {
  for (size_t i = 0; i < 2; ++i) {
    if (gsl::at(centers, i) <= 0.) {
      PARSE_ERROR(context, "The 'Centers' must be positive, but got "
                               << gsl::at(centers, i) << ".");
    }
    if (gsl::at(widths, i) <= 0.) {
      PARSE_ERROR(context, "The 'Widths' must be positive, but got "
                               << gsl::at(widths, i) << ".");
    }
  }
}

std::array<DataVector, 2> TanhStep::weights(
    const std::array<DataVector, 2>& distances,
    const double length_scale) const {
  std::array<DataVector, 2> result{};
  for (size_t i = 0; i < 2; ++i) {
    gsl::at(result, i) = step(gsl::at(distances, i) / length_scale,
                              gsl::at(centers, i), gsl::at(widths, i));
  }
  return result;
}

std::array<tnsr::i<DataVector, 3>, 2> TanhStep::deriv_weights(
    const std::array<tnsr::I<DataVector, 3>, 2>& x_isolated,
    const std::array<DataVector, 2>& distances) const {
  std::array<tnsr::i<DataVector, 3>, 2> result{};
  for (size_t i = 0; i < 2; ++i) {
    const DataVector radial_deriv_over_r =
        deriv_step(gsl::at(distances, i), gsl::at(centers, i),
                   gsl::at(widths, i)) /
        gsl::at(distances, i);
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(result, i).get(d) =
          radial_deriv_over_r * gsl::at(x_isolated, i).get(d);
    }
  }
  return result;
}

void TanhStep::pup(PUP::er& p) {
  p | centers;
  p | widths;
}

bool operator==(const TanhStep& lhs, const TanhStep& rhs) {
  return lhs.centers == rhs.centers and lhs.widths == rhs.widths;
}

bool operator!=(const TanhStep& lhs, const TanhStep& rhs) {
  return not(lhs == rhs);
}

TwoScale::TwoScale(const double local_outer_radius,
                   const double local_outer_width,
                   const std::array<double, 2>& local_exclusion_radii,
                   const Options::Context& context)
    : outer_radius(local_outer_radius),
      outer_width(local_outer_width),
      exclusion_radii(local_exclusion_radii) {
  if (outer_radius <= 0.) {
    PARSE_ERROR(context, "The 'OuterRadius' must be positive, but got "
                             << outer_radius << ".");
  }
  if (outer_width <= 0.) {
    PARSE_ERROR(context, "The 'OuterWidth' must be positive, but got "
                             << outer_width << ".");
  }
  for (size_t i = 0; i < 2; ++i) {
    if (gsl::at(exclusion_radii, i) <= 0.) {
      PARSE_ERROR(context, "The 'ExclusionRadii' must be positive, but got "
                               << gsl::at(exclusion_radii, i) << ".");
    }
  }
}

std::array<DataVector, 2> TwoScale::weights(
    const std::array<DataVector, 2>& distances,
    const double length_scale) const {
  std::array<DataVector, 2> result{};
  for (size_t i = 0; i < 2; ++i) {
    const size_t other = 1 - i;
    gsl::at(result, i) =
        step(gsl::at(distances, i) / length_scale, outer_radius, outer_width) *
        (1. - exp(-pow<4>(gsl::at(distances, other) /
                          (length_scale * gsl::at(exclusion_radii, other)))));
  }
  return result;
}

std::array<tnsr::i<DataVector, 3>, 2> TwoScale::deriv_weights(
    const std::array<tnsr::I<DataVector, 3>, 2>& x_isolated,
    const std::array<DataVector, 2>& distances) const {
  std::array<tnsr::i<DataVector, 3>, 2> result{};
  for (size_t i = 0; i < 2; ++i) {
    const size_t other = 1 - i;
    const double exclusion_radius = gsl::at(exclusion_radii, other);
    const DataVector exclusion_exponential =
        exp(-pow<4>(gsl::at(distances, other) / exclusion_radius));
    // Derivative of the step, times the factor that removes the object close
    // to the other
    const DataVector radial_deriv_over_r =
        deriv_step(gsl::at(distances, i), outer_radius, outer_width) *
        (1. - exclusion_exponential) / gsl::at(distances, i);
    // The step, times the derivative of the factor that removes the object
    // close to the other: d/dr (1 - exp(-(r / s)^4)) = 4 r^3 / s^4
    // exp(-(r / s)^4), and the gradient of r is x / r
    const DataVector other_radial_deriv_over_r =
        step(gsl::at(distances, i), outer_radius, outer_width) * 4. *
        square(gsl::at(distances, other)) / pow<4>(exclusion_radius) *
        exclusion_exponential;
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(result, i).get(d) =
          radial_deriv_over_r * gsl::at(x_isolated, i).get(d) +
          other_radial_deriv_over_r * gsl::at(x_isolated, other).get(d);
    }
  }
  return result;
}

void TwoScale::pup(PUP::er& p) {
  p | outer_radius;
  p | outer_width;
  p | exclusion_radii;
}

bool operator==(const TwoScale& lhs, const TwoScale& rhs) {
  return lhs.outer_radius == rhs.outer_radius and
         lhs.outer_width == rhs.outer_width and
         lhs.exclusion_radii == rhs.exclusion_radii;
}

bool operator!=(const TwoScale& lhs, const TwoScale& rhs) {
  return not(lhs == rhs);
}

}  // namespace Xcts::AnalyticData::BinaryWeights
