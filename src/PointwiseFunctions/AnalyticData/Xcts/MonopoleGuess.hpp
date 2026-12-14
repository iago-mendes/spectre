// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Elliptic/Systems/Xcts/Tags.hpp"
#include "Options/Context.hpp"
#include "Options/ParseError.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/Binary.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialGuess.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Requires.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace Xcts::AnalyticData {

/*!
 * \brief Initial guess for binary data: the superposed `Binary` data plus the
 * monopoles that its Gaussian windows remove.
 *
 * The `Binary` data superposes the two isolated objects with Gaussian windows
 * \f$W_\alpha = e^{-r_\alpha^2 / w_\alpha^2}\f$, so far from the objects the
 * superposed conformal factor and lapse are flat and lack the monopole
 * \f$M / 2r\f$ of the solution. This initial guess adds it back:
 *
 * \f{align}
 * \psi - 1 &= (\psi - 1)_\mathrm{Binary} + \sum_{\alpha=1}^2
 * \frac{M_\alpha - W_\alpha M^c_\alpha}{2 r_\alpha} \\
 * \alpha\psi - 1 &= (\alpha\psi - 1)_\mathrm{Binary} - \sum_{\alpha=1}^2
 * \left(1 - W^{(2)}_\alpha\right) \frac{M_\alpha}{2 r_\alpha}
 * \f}
 *
 * where \f$M_\alpha\f$ are the `Masses` option (e.g. the target masses of the
 * objects), \f$M^c_\alpha\f$ are the masses of the superposed isolated
 * solutions, \f$r_\alpha\f$ is the Euclidean coordinate distance from each
 * object, and \f$W^{(2)}_\alpha = e^{-r_\alpha^2 / (2 w_\alpha)^2}\f$ is a
 * window twice as wide. If the `Binary` data has other weights than Gaussians
 * (see `Xcts::AnalyticData::BinaryWeights`), \f$W_\alpha\f$ are these
 * weights and \f$W^{(2)}_\alpha\f$ are these weights evaluated at half the
 * distances from the objects, so they are twice as wide as well. Near each
 * object (\f$W_\alpha \approx 1\f$) the
 * conformal factor gains \f$(M_\alpha - M^c_\alpha) / 2r_\alpha\f$, the
 * difference between the object's mass and that of its superposed solution,
 * and the lapse keeps the isolated solution's. Far from the objects
 * (\f$W_\alpha \approx 0\f$) the conformal factor and \f$\alpha\psi\f$ gain
 * \f$\pm M_\alpha / 2r_\alpha\f$, the leading falloff of the solution. The
 * lapse term uses the wider window \f$W^{(2)}_\alpha\f$: with
 * \f$W_\alpha\f$ it made the guess worse near the larger object in a
 * q = 100 test. The shift excess is the `Binary` data's.
 *
 * Only an initial guess: the background and boundary conditions are not
 * changed, so the solution is the same as with the `Binary` data as initial
 * guess.
 */
template <typename IsolatedObjectBase, typename IsolatedObjectClasses>
class MonopoleGuess : public elliptic::analytic_data::InitialGuess {
 public:
  using BinaryData = Binary<IsolatedObjectBase, IsolatedObjectClasses>;

  struct Superposition {
    static constexpr Options::String help =
        "The superposed 'Binary' data that this guess adds the monopoles to, "
        "e.g. an anchor to the background.";
    using type = std::unique_ptr<elliptic::analytic_data::InitialGuess>;
  };
  struct Masses {
    static constexpr Options::String help =
        "Masses M of the monopole terms M / 2r around the left and the right "
        "object, e.g. their target masses.";
    using type = std::array<double, 2>;
  };
  using options = tmpl::list<Superposition, Masses>;
  static constexpr Options::String help =
      "Superposed binary data plus the monopoles M / 2r that its windows "
      "remove from the conformal factor and the lapse.";

  MonopoleGuess() = default;
  MonopoleGuess(const MonopoleGuess&) = delete;
  MonopoleGuess& operator=(const MonopoleGuess&) = delete;
  MonopoleGuess(MonopoleGuess&&) = default;
  MonopoleGuess& operator=(MonopoleGuess&&) = default;
  ~MonopoleGuess() override = default;

  MonopoleGuess(
      std::unique_ptr<elliptic::analytic_data::InitialGuess> superposition,
      const std::array<double, 2> masses, const Options::Context& context = {})
      : superposition_(std::move(superposition)), masses_(masses) {
    const auto* const binary =
        dynamic_cast<const BinaryData*>(superposition_.get());
    if (binary == nullptr) {
      PARSE_ERROR(context, "'Superposition' must be 'Binary' data.");
    }
    if (not binary->has_weights()) {
      PARSE_ERROR(context,
                  "The 'Binary' data must have 'FalloffWidths', not 'None'.");
    }
    for (size_t i = 0; i < 2; ++i) {
      const std::optional<double> mass =
          isolated_mass(*gsl::at(binary->superposed_objects(), i));
      if (not mass.has_value()) {
        PARSE_ERROR(context,
                    "The superposed objects must be solutions with a mass.");
      }
      gsl::at(conformal_masses_, i) = *mass;
    }
  }

  /// \cond
  explicit MonopoleGuess(CkMigrateMessage* m)
      : elliptic::analytic_data::InitialGuess(m) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(MonopoleGuess);
  /// \endcond

  const BinaryData& superposition() const {
    return dynamic_cast<const BinaryData&>(*superposition_);
  }
  const std::array<double, 2>& masses() const { return masses_; }
  /// Masses of the superposed isolated solutions, left and right
  const std::array<double, 2>& conformal_masses() const {
    return conformal_masses_;
  }

  /// The tags this guess provides: those of the `Binary` data
  template <typename DataType>
  using tags = typename BinaryData::template tags<DataType>;

  template <typename DataType, typename... RequestedTags,
            Requires<tmpl2::flat_all_v<tmpl::list_contains_v<
                tags<DataType>, RequestedTags>...>> = nullptr>
  tuples::TaggedTuple<RequestedTags...> variables(
      const tnsr::I<DataType, 3, Frame::Inertial>& x,
      tmpl::list<RequestedTags...> /*meta*/) const {
    const auto& binary = superposition();
    auto vars = binary.variables(x, tmpl::list<RequestedTags...>{});
    if (not binary.falloff_widths().has_value()) {
      // Weights that are not Gaussians
      const auto weights = binary.weights(x);
      const auto wide_weights = binary.weights(x, 2.);
      for (size_t i = 0; i < 2; ++i) {
        const DataType r =
            sqrt(square(get<0>(x) - gsl::at(binary.x_coords(), i)) +
                 square(get<1>(x) - binary.y_offset()) +
                 square(get<2>(x) - binary.z_offset()));
        const double mass = gsl::at(masses_, i);
        if constexpr (tmpl::list_contains_v<
                          tmpl::list<RequestedTags...>,
                          Tags::ConformalFactorMinusOne<DataType>>) {
          get(get<Tags::ConformalFactorMinusOne<DataType>>(vars)) +=
              (mass - gsl::at(weights, i) * gsl::at(conformal_masses_, i)) /
              (2. * r);
        }
        if constexpr (tmpl::list_contains_v<
                          tmpl::list<RequestedTags...>,
                          Tags::LapseTimesConformalFactorMinusOne<DataType>>) {
          get(get<Tags::LapseTimesConformalFactorMinusOne<DataType>>(vars)) -=
              (1. - gsl::at(wide_weights, i)) * mass / (2. * r);
        }
      }
      return vars;
    }
    for (size_t i = 0; i < 2; ++i) {
      const DataType r =
          sqrt(square(get<0>(x) - gsl::at(binary.x_coords(), i)) +
               square(get<1>(x) - binary.y_offset()) +
               square(get<2>(x) - binary.z_offset()));
      const double width = gsl::at(*binary.falloff_widths(), i);
      const double mass = gsl::at(masses_, i);
      if constexpr (tmpl::list_contains_v<
                        tmpl::list<RequestedTags...>,
                        Tags::ConformalFactorMinusOne<DataType>>) {
        get(get<Tags::ConformalFactorMinusOne<DataType>>(vars)) +=
            (mass -
             exp(-square(r) / square(width)) * gsl::at(conformal_masses_, i)) /
            (2. * r);
      }
      if constexpr (tmpl::list_contains_v<
                        tmpl::list<RequestedTags...>,
                        Tags::LapseTimesConformalFactorMinusOne<DataType>>) {
        get(get<Tags::LapseTimesConformalFactorMinusOne<DataType>>(vars)) -=
            (1. - exp(-square(r) / square(2. * width))) * mass / (2. * r);
      }
    }
    return vars;
  }

  // NOLINTNEXTLINE
  void pup(PUP::er& p) override {
    elliptic::analytic_data::InitialGuess::pup(p);
    p | superposition_;
    p | masses_;
    p | conformal_masses_;
  }

 private:
  static std::optional<double> isolated_mass(
      const IsolatedObjectBase& isolated_object) {
    return call_with_dynamic_type<std::optional<double>, IsolatedObjectClasses>(
        &isolated_object,
        [](const auto* const derived) -> std::optional<double> {
          using Derived = std::decay_t<decltype(*derived)>;
          if constexpr (requires(const Derived& d) { d.mass(); }) {
            return derived->mass();
          } else if constexpr (requires(const Derived& d) {
                                 d.gr_solution().mass();
                               }) {
            return derived->gr_solution().mass();
          } else {
            return std::nullopt;
          }
        });
  }

  std::unique_ptr<elliptic::analytic_data::InitialGuess> superposition_{};
  std::array<double, 2> masses_{};
  std::array<double, 2> conformal_masses_{};
};

/// \cond
template <typename IsolatedObjectBase, typename IsolatedObjectClasses>
PUP::able::PUP_ID
    MonopoleGuess<IsolatedObjectBase, IsolatedObjectClasses>::my_PUP_ID =
        0;  // NOLINT
/// \endcond

}  // namespace Xcts::AnalyticData
