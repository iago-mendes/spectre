// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Elliptic/Systems/Xcts/Tags.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/Binary.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/MonopoleGuess.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Xcts/Schwarzschild.hpp"
#include "PointwiseFunctions/InitialDataUtilities/AnalyticSolution.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialGuess.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/TMPL.hpp"

namespace Xcts::AnalyticData {
namespace {

using IsolatedObjectBase = elliptic::analytic_data::AnalyticSolution;
using IsolatedObjectClasses = tmpl::list<Xcts::Solutions::Schwarzschild>;
using BinaryData = Binary<IsolatedObjectBase, IsolatedObjectClasses>;
using Guess = MonopoleGuess<IsolatedObjectBase, IsolatedObjectClasses>;
using primal_tags =
    tmpl::list<Tags::ConformalFactorMinusOne<DataVector>,
               Tags::LapseTimesConformalFactorMinusOne<DataVector>,
               Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>;

struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes =
        tmpl::map<tmpl::pair<elliptic::analytic_data::InitialGuess,
                             tmpl::list<BinaryData, Guess,
                                        Xcts::Solutions::Schwarzschild>>,
                  tmpl::pair<elliptic::analytic_data::AnalyticSolution,
                             tmpl::list<Xcts::Solutions::Schwarzschild>>>;
  };
};

std::string binary_options(const std::string& falloff_widths) {
  return "    Binary:\n"
         "      XCoords: [-5., 6.]\n"
         "      CenterOfMassOffset: [0.1, 0.2]\n"
         "      ObjectLeft:\n"
         "        Schwarzschild:\n"
         "          Mass: 1.1\n"
         "          Coordinates: Isotropic\n"
         "      ObjectRight:\n"
         "        Schwarzschild:\n"
         "          Mass: 0.43\n"
         "          Coordinates: Isotropic\n"
         "      AngularVelocity: 0.02\n"
         "      Expansion: 0.01\n"
         "      LinearVelocity: [0.1, 0.2, 0.3]\n"
         "      FalloffWidths: " +
         falloff_widths + "\n";
}

std::string binary_options_with_tanh_step() {
  return "    Binary:\n"
         "      XCoords: [-5., 6.]\n"
         "      CenterOfMassOffset: [0.1, 0.2]\n"
         "      ObjectLeft:\n"
         "        Schwarzschild:\n"
         "          Mass: 1.1\n"
         "          Coordinates: Isotropic\n"
         "      ObjectRight:\n"
         "        Schwarzschild:\n"
         "          Mass: 0.43\n"
         "          Coordinates: Isotropic\n"
         "      AngularVelocity: 0.02\n"
         "      Expansion: 0.01\n"
         "      LinearVelocity: [0.1, 0.2, 0.3]\n"
         "      TanhStepWeights:\n"
         "        Centers: [4., 3.]\n"
         "        Widths: [1., 0.7]\n";
}

std::unique_ptr<elliptic::analytic_data::InitialGuess> create(
    const std::string& superposition) {
  return TestHelpers::test_creation<
      std::unique_ptr<elliptic::analytic_data::InitialGuess>, Metavariables>(
      "MonopoleGuess:\n"
      "  Superposition:\n" +
      superposition + "  Masses: [1.2, 0.4]\n");
}

void test_guess() {
  register_classes_with_charm<BinaryData, Guess,
                              Xcts::Solutions::Schwarzschild>();
  const auto created = create(binary_options("[7., 8.]"));
  REQUIRE(dynamic_cast<const Guess*>(created.get()) != nullptr);
  const auto guess =
      serialize_and_deserialize(dynamic_cast<const Guess&>(*created));
  CHECK(guess.masses() == std::array<double, 2>{{1.2, 0.4}});
  CHECK(guess.conformal_masses() == std::array<double, 2>{{1.1, 0.43}});
  CHECK(guess.superposition().x_coords() == std::array<double, 2>{{-5., 6.}});
  const auto& binary = guess.superposition();

  {
    INFO("Far from the objects the monopoles are the whole fields");
    // The windows vanish at this distance, so the superposed data is flat
    // and psi - 1 = sum_i M_i / 2 r_i, alpha psi - 1 = - sum_i M_i / 2 r_i
    const tnsr::I<DataVector, 3> x{
        {{DataVector{3.e3, -2.e3}, DataVector{1.e3, 4.e3},
          DataVector{-2.e3, 5.e2}}}};
    const auto vars = guess.variables(x, primal_tags{});
    DataVector monopoles(2, 0.);
    for (size_t i = 0; i < 2; ++i) {
      const DataVector r =
          sqrt(square(get<0>(x) - gsl::at(binary.x_coords(), i)) +
               square(get<1>(x) - 0.1) + square(get<2>(x) - 0.2));
      monopoles += gsl::at(std::array<double, 2>{{1.2, 0.4}}, i) / (2. * r);
    }
    CHECK_ITERABLE_APPROX(
        get(get<Tags::ConformalFactorMinusOne<DataVector>>(vars)), monopoles);
    CHECK_ITERABLE_APPROX(
        get(get<Tags::LapseTimesConformalFactorMinusOne<DataVector>>(vars)),
        -monopoles);
  }
  {
    INFO("Formula at random points");
    MAKE_GENERATOR(generator);
    std::uniform_real_distribution<> dist(-10., 10.);
    const auto x = make_with_random_values<tnsr::I<DataVector, 3>>(
        make_not_null(&generator), make_not_null(&dist), DataVector(20));
    const auto vars = guess.variables(x, primal_tags{});
    const auto binary_vars = binary.variables(x, primal_tags{});
    const std::array<double, 2> masses{{1.2, 0.4}};
    const std::array<double, 2> conformal_masses{{1.1, 0.43}};
    const std::array<double, 2> widths{{7., 8.}};
    DataVector expected_psi =
        get(get<Tags::ConformalFactorMinusOne<DataVector>>(binary_vars));
    DataVector expected_lapse_psi = get(
        get<Tags::LapseTimesConformalFactorMinusOne<DataVector>>(binary_vars));
    for (size_t i = 0; i < 2; ++i) {
      const DataVector r =
          sqrt(square(get<0>(x) - gsl::at(binary.x_coords(), i)) +
               square(get<1>(x) - 0.1) + square(get<2>(x) - 0.2));
      const DataVector window = exp(-square(r) / square(gsl::at(widths, i)));
      const DataVector wide_window =
          exp(-square(r) / square(2. * gsl::at(widths, i)));
      expected_psi +=
          (gsl::at(masses, i) - window * gsl::at(conformal_masses, i)) /
          (2. * r);
      expected_lapse_psi -= (1. - wide_window) * gsl::at(masses, i) / (2. * r);
    }
    CHECK_ITERABLE_APPROX(
        get(get<Tags::ConformalFactorMinusOne<DataVector>>(vars)),
        expected_psi);
    CHECK_ITERABLE_APPROX(
        get(get<Tags::LapseTimesConformalFactorMinusOne<DataVector>>(vars)),
        expected_lapse_psi);
    // The shift is the superposed data's
    CHECK_ITERABLE_APPROX(
        (get<Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>(vars)),
        (get<Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>(binary_vars)));
  }
}

// The guess with weights that are not Gaussians: the weights of the 'Binary'
// data, and the same weights at half the distances for the lapse
void test_guess_with_tanh_step() {
  const auto created = create(binary_options_with_tanh_step());
  REQUIRE(dynamic_cast<const Guess*>(created.get()) != nullptr);
  const auto guess =
      serialize_and_deserialize(dynamic_cast<const Guess&>(*created));
  const auto& binary = guess.superposition();
  REQUIRE(binary.tanh_step_weights().has_value());
  const std::array<double, 2> masses{{1.2, 0.4}};
  const std::array<double, 2> conformal_masses{{1.1, 0.43}};
  const std::array<double, 2> step_centers{{4., 3.}};
  const std::array<double, 2> step_widths{{1., 0.7}};

  // Build the guess at random points
  MAKE_GENERATOR(generator);
  std::uniform_real_distribution<> dist(-10., 10.);
  const auto x = make_with_random_values<tnsr::I<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&dist), DataVector(20));
  const auto vars = guess.variables(x, primal_tags{});

  // Build the expected guess from the superposed data and the tanh steps
  const auto binary_vars = binary.variables(x, primal_tags{});
  DataVector expected_psi =
      get(get<Tags::ConformalFactorMinusOne<DataVector>>(binary_vars));
  DataVector expected_lapse_psi = get(
      get<Tags::LapseTimesConformalFactorMinusOne<DataVector>>(binary_vars));
  for (size_t i = 0; i < 2; ++i) {
    const DataVector r =
        sqrt(square(get<0>(x) - gsl::at(binary.x_coords(), i)) +
             square(get<1>(x) - 0.1) + square(get<2>(x) - 0.2));
    const DataVector weight = 0.5 - 0.5 * tanh((r - gsl::at(step_centers, i)) /
                                               gsl::at(step_widths, i));
    const DataVector wide_weight =
        0.5 - 0.5 * tanh((0.5 * r - gsl::at(step_centers, i)) /
                         gsl::at(step_widths, i));
    expected_psi +=
        (gsl::at(masses, i) - weight * gsl::at(conformal_masses, i)) / (2. * r);
    expected_lapse_psi -= (1. - wide_weight) * gsl::at(masses, i) / (2. * r);
  }

  // Check that the guess is the expected one, and its shift the superposed
  // data's
  CHECK_ITERABLE_APPROX(
      get(get<Tags::ConformalFactorMinusOne<DataVector>>(vars)), expected_psi);
  CHECK_ITERABLE_APPROX(
      get(get<Tags::LapseTimesConformalFactorMinusOne<DataVector>>(vars)),
      expected_lapse_psi);
  CHECK_ITERABLE_APPROX(
      (get<Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>(vars)),
      (get<Tags::ShiftExcess<DataVector, 3, Frame::Inertial>>(binary_vars)));
}

void test_errors() {
  CHECK_THROWS_WITH(create("    Schwarzschild:\n"
                           "      Mass: 1.\n"
                           "      Coordinates: Isotropic\n"),
                    Catch::Matchers::ContainsSubstring(
                        "'Superposition' must be 'Binary' data."));
  CHECK_THROWS_WITH(create(binary_options("None")),
                    Catch::Matchers::ContainsSubstring(
                        "must have 'FalloffWidths', not 'None'"));
}

}  // namespace

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.AnalyticData.Xcts.MonopoleGuess",
                  "[PointwiseFunctions][Unit]") {
  test_guess();
  test_guess_with_tanh_step();
  test_errors();
}

}  // namespace Xcts::AnalyticData
