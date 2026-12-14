// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <string>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Elliptic/Systems/Xcts/Tags.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/Binary.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/BinaryWeights.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Xcts/Flatness.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Xcts/Schwarzschild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Xcts/WrappedGr.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/AnalyticSolution.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Background.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/TMPL.hpp"

namespace Xcts::AnalyticData {
namespace {

using KerrSchild = Xcts::Solutions::WrappedGr<gr::Solutions::KerrSchild>;
using KerrSchildBinary =
    Binary<elliptic::analytic_data::AnalyticSolution, tmpl::list<KerrSchild>>;
using SchwarzschildBinary = Binary<elliptic::analytic_data::AnalyticSolution,
                                   tmpl::list<Xcts::Solutions::Schwarzschild>>;

// The quantities that the weights enter: the conformal metric, its
// derivative, the extrinsic-curvature trace and the initial guess
using superposed_tags = tmpl::list<
    Tags::ConformalMetric<DataVector, 3, Frame::Inertial>,
    ::Tags::deriv<Tags::ConformalMetric<DataVector, 3, Frame::Inertial>,
                  tmpl::size_t<3>, Frame::Inertial>,
    gr::Tags::TraceExtrinsicCurvature<DataVector>,
    ::Tags::dt<gr::Tags::TraceExtrinsicCurvature<DataVector>>,
    Tags::ConformalFactorMinusOne<DataVector>,
    Tags::LapseTimesConformalFactorMinusOne<DataVector>,
    Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>;

struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes =
        tmpl::map<tmpl::pair<elliptic::analytic_data::Background,
                             tmpl::list<SchwarzschildBinary>>,
                  tmpl::pair<elliptic::analytic_data::AnalyticSolution,
                             tmpl::list<Xcts::Solutions::Schwarzschild>>>;
  };
};

// Positions of the two objects on the x-axis and their offset in y and z
constexpr std::array<double, 2> x_coords{{-3., 4.}};
constexpr std::array<double, 2> center_of_mass_offset{{0.1, -0.2}};

std::array<tnsr::I<DataVector, 3>, 2> coords_relative_to_objects(
    const tnsr::I<DataVector, 3>& x) {
  std::array<tnsr::I<DataVector, 3>, 2> x_isolated{{x, x}};
  for (size_t i = 0; i < 2; ++i) {
    get<0>(gsl::at(x_isolated, i)) -= gsl::at(x_coords, i);
    get<1>(gsl::at(x_isolated, i)) -= center_of_mass_offset[0];
    get<2>(gsl::at(x_isolated, i)) -= center_of_mass_offset[1];
  }
  return x_isolated;
}

std::array<DataVector, 2> distances_to_objects(
    const tnsr::I<DataVector, 3>& x) {
  const auto x_isolated = coords_relative_to_objects(x);
  return {{get(magnitude(x_isolated[0])), get(magnitude(x_isolated[1]))}};
}

// Points on spheres of the given radii around a center, in random directions
tnsr::I<DataVector, 3> points_around(const std::array<double, 3>& center,
                                     const DataVector& radii) {
  MAKE_GENERATOR(generator);
  std::uniform_real_distribution<> dist(-1., 1.);
  auto x = make_with_random_values<tnsr::I<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&dist), radii);
  const DataVector norm = get(magnitude(x));
  for (size_t d = 0; d < 3; ++d) {
    x.get(d) = gsl::at(center, d) + radii * x.get(d) / norm;
  }
  return x;
}

KerrSchildBinary make_binary(const BinaryWeights::TanhStep& weights) {
  return {
      x_coords,
      center_of_mass_offset,
      std::make_unique<KerrSchild>(0.8, std::array<double, 3>{{0.1, 0.2, 0.3}},
                                   std::array<double, 3>{{0., 0., 0.}},
                                   std::array<double, 3>{{0., 0., 0.}}),
      std::make_unique<KerrSchild>(0.3, std::array<double, 3>{{0., -0.4, 0.5}},
                                   std::array<double, 3>{{0., 0., 0.}},
                                   std::array<double, 3>{{0., 0., 0.}}),
      0.02,
      -1.e-3,
      std::array<double, 3>{{1.e-3, -2.e-3, 3.e-3}},
      weights};
}

KerrSchildBinary make_binary(const BinaryWeights::TwoScale& weights) {
  return {
      x_coords,
      center_of_mass_offset,
      std::make_unique<KerrSchild>(0.8, std::array<double, 3>{{0.1, 0.2, 0.3}},
                                   std::array<double, 3>{{0., 0., 0.}},
                                   std::array<double, 3>{{0., 0., 0.}}),
      std::make_unique<KerrSchild>(0.3, std::array<double, 3>{{0., -0.4, 0.5}},
                                   std::array<double, 3>{{0., 0., 0.}},
                                   std::array<double, 3>{{0., 0., 0.}}),
      0.02,
      -1.e-3,
      std::array<double, 3>{{1.e-3, -2.e-3, 3.e-3}},
      weights};
}

// Check that the gradients of the weights are the finite differences of the
// weights
template <typename Weights>
void test_derivatives(const Weights& weights) {
  // Build random points around the two objects
  MAKE_GENERATOR(generator);
  std::uniform_real_distribution<> dist(-8., 8.);
  const auto x = make_with_random_values<tnsr::I<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&dist), DataVector(50));

  // Build the gradients of the weights
  const auto deriv_weights = weights.deriv_weights(
      coords_relative_to_objects(x), distances_to_objects(x));

  // Check that they are the fourth-order central differences of the weights
  const double step_size = 1.e-3;
  Approx custom_approx = Approx::custom().epsilon(1.e-8).scale(1.);
  for (size_t d = 0; d < 3; ++d) {
    const auto weights_at = [&weights, &x, &d,
                             &step_size](const double num_steps) {
      auto x_shifted = x;
      x_shifted.get(d) += num_steps * step_size;
      return weights.weights(distances_to_objects(x_shifted));
    };
    const auto plus_one = weights_at(1.);
    const auto minus_one = weights_at(-1.);
    const auto plus_two = weights_at(2.);
    const auto minus_two = weights_at(-2.);
    for (size_t i = 0; i < 2; ++i) {
      CAPTURE(d);
      CAPTURE(i);
      const DataVector finite_difference =
          (8. * (gsl::at(plus_one, i) - gsl::at(minus_one, i)) -
           (gsl::at(plus_two, i) - gsl::at(minus_two, i))) /
          (12. * step_size);
      CHECK_ITERABLE_CUSTOM_APPROX(gsl::at(deriv_weights, i).get(d),
                                   finite_difference, custom_approx);
    }
  }
}

void test_tanh_step() {
  INFO("Tanh step");
  // Build weights with steps that are narrow compared to their centers
  const std::array<double, 2> step_centers{{2.5, 1.5}};
  const std::array<double, 2> step_widths{{0.05, 0.02}};
  const BinaryWeights::TanhStep weights{step_centers, step_widths};
  CHECK(weights == serialize_and_deserialize(weights));
  CHECK(weights != BinaryWeights::TanhStep{{{2.5, 1.6}}, step_widths});
  CHECK(weights != BinaryWeights::TanhStep{step_centers, {{0.05, 0.03}}});
  const auto binary = serialize_and_deserialize(make_binary(weights));
  CHECK(binary.tanh_step_weights() == std::optional{weights});
  CHECK_FALSE(binary.falloff_widths().has_value());
  CHECK_FALSE(binary.two_scale_weights().has_value());
  CHECK(binary.has_weights());

  {
    INFO("Values at the step");
    // Check that each weight is one half at the center of its step, and the
    // step's value one width inside and outside of it
    for (size_t i = 0; i < 2; ++i) {
      const double center = gsl::at(step_centers, i);
      const double width = gsl::at(step_widths, i);
      std::array<DataVector, 2> distances{};
      gsl::at(distances, i) =
          DataVector{center - width, center, center + width};
      gsl::at(distances, 1 - i) = DataVector(3, 1.);
      const DataVector expected_weight{0.5 + 0.5 * tanh(1.), 0.5,
                                       0.5 - 0.5 * tanh(1.)};
      CHECK_ITERABLE_APPROX(gsl::at(weights.weights(distances), i),
                            expected_weight);
    }
  }

  {
    INFO("Derivatives");
    // Wider steps, so the random points sample them and the finite
    // differences resolve them
    test_derivatives(BinaryWeights::TanhStep{{{4., 3.}}, {{1., 0.7}}});
  }

  // The weight deviates from one by 1 / (1 + exp(2 (c - r) / sigma)), which
  // is below round-off this many widths inside of the step. The weight is
  // below round-off as many widths outside of the step.
  const double num_widths_to_roundoff = 20.;
  for (size_t i = 0; i < 2; ++i) {
    INFO("Single Kerr-Schild hole where its weight is one");
    CAPTURE(i);
    // Build points within the region around this object where its weight is
    // one to round-off. The other object's weight vanishes there.
    const double flat_radius = gsl::at(step_centers, i) -
                               num_widths_to_roundoff * gsl::at(step_widths, i);
    REQUIRE(flat_radius > 0.5);
    REQUIRE(x_coords[1] - x_coords[0] - flat_radius >
            gsl::at(step_centers, 1 - i) +
                num_widths_to_roundoff * gsl::at(step_widths, 1 - i));
    const std::array<double, 3> center{{gsl::at(x_coords, i),
                                        center_of_mass_offset[0],
                                        center_of_mass_offset[1]}};
    const auto x = points_around(
        center, DataVector{0.3 * flat_radius, 0.5 * flat_radius,
                           0.7 * flat_radius, 0.9 * flat_radius, flat_radius});

    // Check that the weights are one and zero there
    const auto weights_at_x = binary.weights(x);
    CHECK_ITERABLE_APPROX(gsl::at(weights_at_x, i), DataVector(5, 1.));
    CHECK(gsl::at(weights_at_x, 1 - i) == DataVector(5, 0.));

    // Build the isolated Kerr-Schild hole at these points
    const auto isolated_vars =
        dynamic_cast<const KerrSchild&>(
            *gsl::at(binary.superposed_objects(), i))
            .variables(gsl::at(coords_relative_to_objects(x), i),
                       superposed_tags{});

    // Check that the superposed data is the isolated hole to round-off
    const auto vars = binary.variables(x, superposed_tags{});
    tmpl::for_each<superposed_tags>([&vars, &isolated_vars](const auto tag_v) {
      using tag = tmpl::type_from<decltype(tag_v)>;
      CAPTURE(db::tag_name<tag>());
      CHECK_ITERABLE_APPROX(get<tag>(vars), get<tag>(isolated_vars));
    });
  }

  {
    INFO("Flat at the outer boundary");
    // Build points at typical radii of the outer boundary
    const auto x =
        points_around({{0., 0., 0.}}, DataVector{1.e2, 1.e3, 1.e4, 1.e5, 1.e9});

    // Check that the weights and their gradients vanish there
    const auto weights_at_x = binary.weights(x);
    const auto deriv_weights = weights.deriv_weights(
        coords_relative_to_objects(x), distances_to_objects(x));
    for (size_t i = 0; i < 2; ++i) {
      CHECK(gsl::at(weights_at_x, i) == DataVector(5, 0.));
      for (size_t d = 0; d < 3; ++d) {
        CHECK(gsl::at(deriv_weights, i).get(d) == DataVector(5, 0.));
      }
    }

    // Check that the superposed data is flat there
    const auto vars = binary.variables(x, superposed_tags{});
    const auto flat_vars =
        Xcts::Solutions::Flatness{}.variables(x, superposed_tags{});
    tmpl::for_each<superposed_tags>([&vars, &flat_vars](const auto tag_v) {
      using tag = tmpl::type_from<decltype(tag_v)>;
      CAPTURE(db::tag_name<tag>());
      CHECK(get<tag>(vars) == get<tag>(flat_vars));
    });
  }

  {
    INFO("Length scale");
    // Check that weights with twice the length scale are the weights at half
    // the distances
    const auto x = points_around({{0., 0., 0.}}, DataVector{1., 3., 5., 7.});
    auto half_distances = distances_to_objects(x);
    half_distances[0] *= 0.5;
    half_distances[1] *= 0.5;
    const auto wide_weights = binary.weights(x, 2.);
    const auto expected_wide_weights = weights.weights(half_distances);
    for (size_t i = 0; i < 2; ++i) {
      CHECK_ITERABLE_APPROX(gsl::at(wide_weights, i),
                            gsl::at(expected_wide_weights, i));
    }
  }
}

void test_two_scale() {
  INFO("Two scales");
  // Build weights that extend far beyond the separation of the objects and
  // remove each object close to the other
  const double separation = x_coords[1] - x_coords[0];
  const double outer_radius = 10. * separation;
  const double outer_width = 0.01 * outer_radius;
  const std::array<double, 2> exclusion_radii{{0.4, 0.2}};
  const BinaryWeights::TwoScale weights{outer_radius, outer_width,
                                        exclusion_radii};
  CHECK(weights == serialize_and_deserialize(weights));
  CHECK(weights != BinaryWeights::TwoScale{outer_radius + 1., outer_width,
                                           exclusion_radii});
  CHECK(weights != BinaryWeights::TwoScale{outer_radius, outer_width + 1.,
                                           exclusion_radii});
  CHECK(weights !=
        BinaryWeights::TwoScale{outer_radius, outer_width, {{0.4, 0.3}}});
  const auto binary = serialize_and_deserialize(make_binary(weights));
  CHECK(binary.two_scale_weights() == std::optional{weights});
  CHECK_FALSE(binary.falloff_widths().has_value());
  CHECK_FALSE(binary.tanh_step_weights().has_value());
  CHECK(binary.has_weights());

  {
    INFO("Values");
    // Build one point between the objects, far from both compared to the
    // exclusion radii, one point at the exclusion radius of the right
    // object, and one point at the outer radius of the left object
    const tnsr::I<DataVector, 3> x{
        {{DataVector{0.5, x_coords[1] - exclusion_radii[1],
                     x_coords[0] + outer_radius},
          DataVector(3, center_of_mass_offset[0]),
          DataVector(3, center_of_mass_offset[1])}}};
    const auto weights_at_x = binary.weights(x);
    const auto distances = distances_to_objects(x);

    // Check that both weights are one between the objects
    CHECK(weights_at_x[0][0] == approx(1.));
    CHECK(weights_at_x[1][0] == approx(1.));

    // Check that the left object is removed at the exclusion radius of the
    // right object by 1 - 1/e, and the right object is not
    CHECK(weights_at_x[0][1] == approx(1. - exp(-1.)));
    CHECK(weights_at_x[1][1] ==
          approx(1. - exp(-pow<4>(distances[0][1] / exclusion_radii[0]))));

    // Check that the left object is one half at its outer radius
    CHECK(weights_at_x[0][2] == approx(0.5));
  }

  {
    INFO("Derivatives");
    // Smaller outer radius and larger exclusion radii, so the random points
    // sample both factors and the finite differences resolve them
    test_derivatives(BinaryWeights::TwoScale{6., 1.5, {{2., 3.}}});
  }

  {
    INFO("Both Kerr-Schild holes where the weights are one");
    // Build points around the left object that are far from both objects
    // compared to their exclusion radii, and far inside the outer radius
    const auto x = points_around(
        {{x_coords[0], center_of_mass_offset[0], center_of_mass_offset[1]}},
        DataVector{3., 3., 3., 3., 3.});
    const auto weights_at_x = binary.weights(x);
    CHECK_ITERABLE_APPROX(weights_at_x[0], DataVector(5, 1.));
    CHECK_ITERABLE_APPROX(weights_at_x[1], DataVector(5, 1.));

    // Build the superposition without weights
    const auto unweighted_vars =
        KerrSchildBinary{
            x_coords,
            center_of_mass_offset,
            std::make_unique<KerrSchild>(dynamic_cast<const KerrSchild&>(
                *binary.superposed_objects()[0])),
            std::make_unique<KerrSchild>(dynamic_cast<const KerrSchild&>(
                *binary.superposed_objects()[1])),
            binary.angular_velocity(),
            binary.expansion(),
            binary.linear_velocity(),
            std::optional<std::array<double, 2>>{}}
            .variables(x, superposed_tags{});

    // Check that the superposed data is the superposition without weights
    const auto vars = binary.variables(x, superposed_tags{});
    tmpl::for_each<superposed_tags>(
        [&vars, &unweighted_vars](const auto tag_v) {
          using tag = tmpl::type_from<decltype(tag_v)>;
          CAPTURE(db::tag_name<tag>());
          CHECK_ITERABLE_APPROX(get<tag>(vars), get<tag>(unweighted_vars));
        });
  }

  {
    INFO("Flat at the outer boundary");
    // Build points far outside the outer radius
    const auto x =
        points_around({{0., 0., 0.}}, DataVector{1.e3, 1.e4, 1.e5, 1.e9});

    // Check that the weights and their gradients vanish there
    const auto weights_at_x = binary.weights(x);
    const auto deriv_weights = weights.deriv_weights(
        coords_relative_to_objects(x), distances_to_objects(x));
    for (size_t i = 0; i < 2; ++i) {
      CHECK(gsl::at(weights_at_x, i) == DataVector(4, 0.));
      for (size_t d = 0; d < 3; ++d) {
        CHECK(gsl::at(deriv_weights, i).get(d) == DataVector(4, 0.));
      }
    }

    // Check that the superposed data is flat there
    const auto vars = binary.variables(x, superposed_tags{});
    const auto flat_vars =
        Xcts::Solutions::Flatness{}.variables(x, superposed_tags{});
    tmpl::for_each<superposed_tags>([&vars, &flat_vars](const auto tag_v) {
      using tag = tmpl::type_from<decltype(tag_v)>;
      CAPTURE(db::tag_name<tag>());
      CHECK(get<tag>(vars) == get<tag>(flat_vars));
    });
  }
}

// Check that the analytic derivative of the conformal metric, which has the
// gradients of the weights, is the finite difference of the conformal metric
template <typename Weights>
void test_deriv_conformal_metric(const Weights& weights) {
  const auto binary = make_binary(weights);
  // Build points away from the centers of the objects, where the Kerr-Schild
  // metrics are singular
  const auto x = points_around({{0.5, 0., 0.}},
                               DataVector{1., 1.5, 2., 2.5, 5., 6., 7., 8.});
  using metric_tag = Tags::ConformalMetric<DataVector, 3, Frame::Inertial>;
  using deriv_tag = ::Tags::deriv<metric_tag, tmpl::size_t<3>, Frame::Inertial>;
  const auto deriv_conformal_metric =
      get<deriv_tag>(binary.variables(x, tmpl::list<deriv_tag>{}));
  const double step_size = 1.e-3;
  Approx custom_approx = Approx::custom().epsilon(1.e-8).scale(1.);
  for (size_t d = 0; d < 3; ++d) {
    const auto metric_at = [&binary, &x, &d,
                            &step_size](const double num_steps) {
      auto x_shifted = x;
      x_shifted.get(d) += num_steps * step_size;
      return get<metric_tag>(
          binary.variables(x_shifted, tmpl::list<metric_tag>{}));
    };
    const auto plus_one = metric_at(1.);
    const auto minus_one = metric_at(-1.);
    const auto plus_two = metric_at(2.);
    const auto minus_two = metric_at(-2.);
    for (size_t j = 0; j < 3; ++j) {
      for (size_t k = 0; k <= j; ++k) {
        CAPTURE(d);
        CAPTURE(j);
        CAPTURE(k);
        const DataVector finite_difference =
            (8. * (plus_one.get(j, k) - minus_one.get(j, k)) -
             (plus_two.get(j, k) - minus_two.get(j, k))) /
            (12. * step_size);
        CHECK_ITERABLE_CUSTOM_APPROX(deriv_conformal_metric.get(d, j, k),
                                     finite_difference, custom_approx);
      }
    }
  }
}

std::string binary_options(const std::string& weights) {
  return "Binary:\n"
         "  XCoords: [-5., 6.]\n"
         "  CenterOfMassOffset: [0.1, 0.2]\n"
         "  ObjectLeft:\n"
         "    Schwarzschild:\n"
         "      Mass: 1.1\n"
         "      Coordinates: Isotropic\n"
         "  ObjectRight:\n"
         "    Schwarzschild:\n"
         "      Mass: 0.43\n"
         "      Coordinates: Isotropic\n"
         "  AngularVelocity: 0.02\n"
         "  Expansion: 0.01\n"
         "  LinearVelocity: [0.1, 0.2, 0.3]\n" +
         weights;
}

void test_options() {
  INFO("Options");
  register_classes_with_charm<Xcts::Solutions::Schwarzschild>();
  const auto create = [](const std::string& weights) {
    return TestHelpers::test_creation<
        std::unique_ptr<elliptic::analytic_data::Background>, Metavariables>(
        binary_options(weights));
  };
  {
    const auto created = create(
        "  TanhStepWeights:\n"
        "    Centers: [3., 2.]\n"
        "    Widths: [0.5, 0.4]\n");
    const auto& binary = dynamic_cast<const SchwarzschildBinary&>(*created);
    CHECK(binary.tanh_step_weights() ==
          std::optional{BinaryWeights::TanhStep{{{3., 2.}}, {{0.5, 0.4}}}});
    CHECK_FALSE(binary.falloff_widths().has_value());
    CHECK_FALSE(binary.two_scale_weights().has_value());
  }
  {
    const auto created = create(
        "  TwoScaleWeights:\n"
        "    OuterRadius: 100.\n"
        "    OuterWidth: 25.\n"
        "    ExclusionRadii: [0.8, 0.3]\n");
    const auto& binary = dynamic_cast<const SchwarzschildBinary&>(*created);
    CHECK(binary.two_scale_weights() ==
          std::optional{BinaryWeights::TwoScale{100., 25., {{0.8, 0.3}}}});
    CHECK_FALSE(binary.falloff_widths().has_value());
    CHECK_FALSE(binary.tanh_step_weights().has_value());
  }
  {
    // The Gaussians, and no weights
    const auto gaussian = create("  FalloffWidths: [7., 8.]\n");
    const auto& gaussian_binary =
        dynamic_cast<const SchwarzschildBinary&>(*gaussian);
    CHECK(gaussian_binary.falloff_widths() ==
          std::optional{std::array<double, 2>{{7., 8.}}});
    CHECK(gaussian_binary.has_weights());
    const tnsr::I<DataVector, 3> x{
        {{DataVector{1., 2.}, DataVector{0.5, -3.}, DataVector{-1., 0.2}}}};
    const DataVector distance_left =
        sqrt(square(get<0>(x) + 5.) + square(get<1>(x) - 0.1) +
             square(get<2>(x) - 0.2));
    CHECK_ITERABLE_APPROX(gaussian_binary.weights(x)[0],
                          exp(-square(distance_left) / square(7.)));
    CHECK_ITERABLE_APPROX(gaussian_binary.weights(x, 2.)[0],
                          exp(-square(distance_left) / square(14.)));
    const auto none = create("  FalloffWidths: None\n");
    const auto& none_binary = dynamic_cast<const SchwarzschildBinary&>(*none);
    CHECK_FALSE(none_binary.has_weights());
    CHECK(none_binary.weights(x)[1] == DataVector(2, 1.));
  }
  CHECK_THROWS_WITH(
      create("  TanhStepWeights:\n"
             "    Centers: [3., -2.]\n"
             "    Widths: [0.5, 0.4]\n"),
      Catch::Matchers::ContainsSubstring("The 'Centers' must be positive"));
  CHECK_THROWS_WITH(
      create("  TanhStepWeights:\n"
             "    Centers: [3., 2.]\n"
             "    Widths: [0., 0.4]\n"),
      Catch::Matchers::ContainsSubstring("The 'Widths' must be positive"));
  CHECK_THROWS_WITH(
      create("  TwoScaleWeights:\n"
             "    OuterRadius: -100.\n"
             "    OuterWidth: 25.\n"
             "    ExclusionRadii: [0.8, 0.3]\n"),
      Catch::Matchers::ContainsSubstring("The 'OuterRadius' must be positive"));
  CHECK_THROWS_WITH(
      create("  TwoScaleWeights:\n"
             "    OuterRadius: 100.\n"
             "    OuterWidth: 0.\n"
             "    ExclusionRadii: [0.8, 0.3]\n"),
      Catch::Matchers::ContainsSubstring("The 'OuterWidth' must be positive"));
  CHECK_THROWS_WITH(create("  TwoScaleWeights:\n"
                           "    OuterRadius: 100.\n"
                           "    OuterWidth: 25.\n"
                           "    ExclusionRadii: [0.8, -0.3]\n"),
                    Catch::Matchers::ContainsSubstring(
                        "The 'ExclusionRadii' must be positive"));
}

}  // namespace

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.AnalyticData.Xcts.BinaryWeights",
                  "[PointwiseFunctions][Unit]") {
  register_classes_with_charm<KerrSchild>();
  test_tanh_step();
  test_two_scale();
  test_deriv_conformal_metric(BinaryWeights::TanhStep{{{4., 3.}}, {{1., 0.7}}});
  test_deriv_conformal_metric(BinaryWeights::TwoScale{6., 1.5, {{2., 3.}}});
  test_options();
}

}  // namespace Xcts::AnalyticData
