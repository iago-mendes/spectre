// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <limits>
#include <optional>

#include "DataStructures/CachedTempBuffer.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Elliptic/Systems/Xcts/Tags.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "Options/Auto.hpp"
#include "Options/Context.hpp"
#include "Options/Options.hpp"
#include "Options/ParseError.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/BinaryWeights.hpp"
#include "PointwiseFunctions/AnalyticData/Xcts/CommonVariables.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Xcts/Flatness.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags/Conformal.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Background.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialGuess.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"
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

namespace detail {

template <typename DataType>
using BinaryVariablesCache = cached_temp_buffer_from_typelist<tmpl::append<
    common_tags<DataType>,
    tmpl::list<gr::Tags::Conformal<gr::Tags::EnergyDensity<DataType>, 0>,
               gr::Tags::Conformal<gr::Tags::StressTrace<DataType>, 0>,
               gr::Tags::Conformal<gr::Tags::MomentumDensity<DataType, 3>, 0>,
               // For initial guesses
               Tags::ConformalFactorMinusOne<DataType>,
               Tags::LapseTimesConformalFactorMinusOne<DataType>,
               Tags::ShiftExcess<DataType, 3, Frame::Inertial>>,
    hydro_tags<DataType>>>;

template <typename DataType>
struct BinaryVariables
    : CommonVariables<DataType, BinaryVariablesCache<DataType>> {
  static constexpr size_t Dim = 3;
  using Cache = BinaryVariablesCache<DataType>;
  using Base = CommonVariables<DataType, BinaryVariablesCache<DataType>>;
  using Base::operator();

  using superposed_tags = tmpl::append<
      tmpl::list<
          Tags::ConformalMetric<DataType, Dim, Frame::Inertial>,
          ::Tags::deriv<Tags::ConformalMetric<DataType, Dim, Frame::Inertial>,
                        tmpl::size_t<Dim>, Frame::Inertial>,
          gr::Tags::TraceExtrinsicCurvature<DataType>,
          ::Tags::dt<gr::Tags::TraceExtrinsicCurvature<DataType>>,
          gr::Tags::Conformal<gr::Tags::EnergyDensity<DataType>, 0>,
          gr::Tags::Conformal<gr::Tags::StressTrace<DataType>, 0>,
          gr::Tags::Conformal<gr::Tags::MomentumDensity<DataType, Dim>, 0>,
          Tags::ConformalFactorMinusOne<DataType>,
          Tags::LapseTimesConformalFactorMinusOne<DataType>,
          Tags::ShiftExcess<DataType, Dim, Frame::Inertial>>,
      hydro_tags<DataType>>;

  BinaryVariables(
      std::optional<std::reference_wrapper<const Mesh<Dim>>> local_mesh,
      std::optional<std::reference_wrapper<const InverseJacobian<
          DataType, Dim, Frame::ElementLogical, Frame::Inertial>>>
          local_inv_jacobian,
      const tnsr::I<DataVector, Dim>& local_x,
      const double local_angular_velocity, const double local_expansion,
      const std::array<double, 3> local_linear_velocity,
      std::optional<std::array<double, 2>> local_falloff_widths,
      std::array<tnsr::I<DataVector, Dim>, 2> local_x_isolated,
      std::array<DataVector, 2> local_windows,
      std::optional<std::array<tnsr::i<DataVector, Dim>, 2>>
          local_deriv_windows,
      tuples::tagged_tuple_from_typelist<superposed_tags> local_flat_vars,
      std::array<tuples::tagged_tuple_from_typelist<superposed_tags>, 2>
          local_isolated_vars)
      : Base(std::move(local_mesh), std::move(local_inv_jacobian)),
        x(local_x),
        angular_velocity(local_angular_velocity),
        expansion(local_expansion),
        linear_velocity(local_linear_velocity),
        falloff_widths(std::move(local_falloff_widths)),
        x_isolated(std::move(local_x_isolated)),
        windows(std::move(local_windows)),
        deriv_windows(std::move(local_deriv_windows)),
        flat_vars(std::move(local_flat_vars)),
        isolated_vars(std::move(local_isolated_vars)) {}

  const tnsr::I<DataVector, Dim>& x;
  const double angular_velocity;
  const double expansion;
  const std::array<double, 3> linear_velocity;
  const std::optional<std::array<double, 2>> falloff_widths;
  const std::array<tnsr::I<DataVector, Dim>, 2> x_isolated;
  const std::array<DataVector, 2> windows;
  // Gradients of the window functions that are not Gaussians. The gradients
  // of the Gaussians are computed from the `falloff_widths`.
  const std::optional<std::array<tnsr::i<DataVector, Dim>, 2>> deriv_windows;
  const tuples::tagged_tuple_from_typelist<superposed_tags> flat_vars;
  const std::array<tuples::tagged_tuple_from_typelist<superposed_tags>, 2>
      isolated_vars;

  template <bool ApplyWindow = true, typename Tag,
            Requires<tmpl::list_contains_v<superposed_tags, Tag>> = nullptr>
  void superposition(gsl::not_null<typename Tag::type*> superposed_var,
                     gsl::not_null<Cache*> /*cache*/, Tag /*meta*/) const {
    for (size_t i = 0; i < superposed_var->size(); ++i) {
      if constexpr (ApplyWindow) {
        (*superposed_var)[i] =
            get<Tag>(flat_vars)[i] +
            windows[0] *
                (get<Tag>(isolated_vars[0])[i] - get<Tag>(flat_vars)[i]) +
            windows[1] *
                (get<Tag>(isolated_vars[1])[i] - get<Tag>(flat_vars)[i]);
      } else {
        (*superposed_var)[i] = get<Tag>(isolated_vars[0])[i] +
                               get<Tag>(isolated_vars[1])[i] -
                               get<Tag>(flat_vars)[i];
      }
    }
  }

  void operator()(
      const gsl::not_null<tnsr::ii<DataType, Dim>*> conformal_metric,
      const gsl::not_null<Cache*> cache,
      Tags::ConformalMetric<DataType, Dim, Frame::Inertial> meta)
      const override {
    superposition(conformal_metric, cache, meta);
  }
  void operator()(
      const gsl::not_null<tnsr::ijj<DataType, Dim>*> deriv_conformal_metric,
      const gsl::not_null<Cache*> cache,
      ::Tags::deriv<Tags::ConformalMetric<DataType, Dim, Frame::Inertial>,
                    tmpl::size_t<Dim>, Frame::Inertial>
          meta) const override {
    superposition(deriv_conformal_metric, cache, meta);
    add_deriv_of_window_function(deriv_conformal_metric);
  }
  void operator()(
      const gsl::not_null<Scalar<DataType>*> extrinsic_curvature_trace,
      const gsl::not_null<Cache*> cache,
      gr::Tags::TraceExtrinsicCurvature<DataType> meta) const override {
    superposition(extrinsic_curvature_trace, cache, meta);
  }
  void operator()(
      const gsl::not_null<Scalar<DataType>*> dt_extrinsic_curvature_trace,
      const gsl::not_null<Cache*> cache,
      ::Tags::dt<gr::Tags::TraceExtrinsicCurvature<DataType>> meta)
      const override {
    superposition(dt_extrinsic_curvature_trace, cache, meta);
  }
  void operator()(
      gsl::not_null<tnsr::I<DataType, Dim>*> shift_background,
      gsl::not_null<Cache*> cache,
      Tags::ShiftBackground<DataType, Dim, Frame::Inertial> /*meta*/)
      const override;
  void operator()(
      gsl::not_null<tnsr::iJ<DataType, Dim>*> deriv_shift_background,
      gsl::not_null<Cache*> cache,
      ::Tags::deriv<Tags::ShiftBackground<DataType, Dim, Frame::Inertial>,
                    tmpl::size_t<Dim>, Frame::Inertial> /*meta*/)
      const override;
  void operator()(
      const gsl::not_null<Scalar<DataType>*> conformal_energy_density,
      const gsl::not_null<Cache*> cache,
      gr::Tags::Conformal<gr::Tags::EnergyDensity<DataType>, 0> meta) const {
    superposition<false>(conformal_energy_density, cache, meta);
  }
  void operator()(
      const gsl::not_null<Scalar<DataType>*> conformal_stress_trace,
      const gsl::not_null<Cache*> cache,
      gr::Tags::Conformal<gr::Tags::StressTrace<DataType>, 0> meta) const {
    superposition<false>(conformal_stress_trace, cache, meta);
  }
  void operator()(
      const gsl::not_null<tnsr::I<DataType, Dim>*> conformal_momentum_density,
      const gsl::not_null<Cache*> cache,
      gr::Tags::Conformal<gr::Tags::MomentumDensity<DataType, Dim>, 0> meta)
      const {
    superposition<false>(conformal_momentum_density, cache, meta);
  }
  void operator()(
      const gsl::not_null<Scalar<DataType>*> conformal_factor_minus_one,
      const gsl::not_null<Cache*> cache,
      Tags::ConformalFactorMinusOne<DataType> meta) const {
    superposition(conformal_factor_minus_one, cache, meta);
  }
  void operator()(
      const gsl::not_null<Scalar<DataType>*>
          lapse_times_conformal_factor_minus_one,
      const gsl::not_null<Cache*> cache,
      Tags::LapseTimesConformalFactorMinusOne<DataType> meta) const {
    superposition(lapse_times_conformal_factor_minus_one, cache, meta);
  }
  void operator()(
      const gsl::not_null<tnsr::I<DataType, Dim>*> shift_excess,
      const gsl::not_null<Cache*> cache,
      Tags::ShiftExcess<DataType, Dim, Frame::Inertial> meta) const {
    superposition(shift_excess, cache, meta);
  }
  void operator()(const gsl::not_null<Scalar<DataType>*> rest_mass_density,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::RestMassDensity<DataType> meta) const {
    superposition<false>(rest_mass_density, cache, meta);
  }
  void operator()(const gsl::not_null<Scalar<DataType>*> specific_enthalpy,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::SpecificEnthalpy<DataType> meta) const {
    superposition<false>(specific_enthalpy, cache, meta);
  }
  void operator()(const gsl::not_null<Scalar<DataType>*> pressure,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::Pressure<DataType> meta) const {
    superposition<false>(pressure, cache, meta);
  }
  void operator()(const gsl::not_null<tnsr::I<DataType, 3>*> spatial_velocity,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::SpatialVelocity<DataType, 3> meta) const {
    superposition<false>(spatial_velocity, cache, meta);
  }
  void operator()(const gsl::not_null<Scalar<DataType>*> lorentz_factor,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::LorentzFactor<DataType> meta) const {
    superposition<false>(lorentz_factor, cache, meta);
  }
  void operator()(const gsl::not_null<tnsr::I<DataType, 3>*> magnetic_field,
                  const gsl::not_null<Cache*> cache,
                  hydro::Tags::MagneticField<DataType, 3> meta) const {
    superposition<false>(magnetic_field, cache, meta);
  }

 private:
  void add_deriv_of_window_function(
      gsl::not_null<tnsr::ijj<DataType, Dim>*> deriv_conformal_metric) const;
};
}  // namespace detail

/*!
 * \brief Binary compact-object data in general relativity, constructed from
 * superpositions of two isolated objects.
 *
 * This class implements background data for the XCTS equations describing two
 * objects in a quasi-equilibrium orbit, i.e. with \f$\bar{u}=0\f$ and
 * \f$\partial_t K=0\f$. Both objects can be chosen from the list of
 * `IsolatedObjectRegistrars`, e.g. they can be black-hole or neutron-star
 * solutions in different coordinates. Most quantities are constructed by
 * superposing the two isolated solutions (see e.g. Eq. (8-9) in
 * \cite Varma2018sqd or Eq. (45-46) in \cite Lovelace2008tw):
 *
 * \f{align}
 * \bar{\gamma}_{ij} &= f_{ij} + \sum_{\alpha=1}^2
 * e^{-r_\alpha^2 / w_\alpha^2}\left(\gamma^\alpha_{ij} - f_{ij}\right) \\
 * K &= \sum_{\alpha=1}^2 e^{-r_\alpha^2 / w_\alpha^2}K^\alpha
 * \f}
 *
 * where \f$\gamma^\alpha_{ij}\f$ and \f$K^\alpha\f$ denote the spatial metric
 * and extrinsic-curvature trace of the two individual solutions, \f$r_\alpha\f$
 * is the Euclidean coordinate-distance from the center of each object and
 * \f$w_\alpha\f$ are parameters describing the falloff widths of Gaussian
 * window functions. The window functions
 * facilitate that the influence of either of the two objects
 * at the position of the other is strongly damped, and they also avoid
 * logarithmic scaling of the solution at large distances where we would
 * typically employ an inverse-radial coordinate map and asymptotically-flat
 * boundary conditions. The falloff-widths are chosen in terms of the Newtonian
 * Lagrange points of the two objects in \cite Varma2018sqd and
 * \cite Lovelace2008tw, and they are input parameters in this implementation.
 * The falloff can be disabled by passing `std::nullopt` to the constructor, or
 * `None` in the input file.
 *
 * \par Other window functions
 * The Gaussians \f$e^{-r_\alpha^2 / w_\alpha^2}\f$ can be replaced by other
 * weights \f$W_\alpha\f$ in the superpositions above: specify
 * `TanhStepWeights` (see `Xcts::AnalyticData::BinaryWeights::TanhStep`) or
 * `TwoScaleWeights` (see `Xcts::AnalyticData::BinaryWeights::TwoScale`) in
 * place of `FalloffWidths`. A Gaussian decreases as
 * \f$1 - r_\alpha^2 / w_\alpha^2\f$ from the center of its object, so when
 * the objects are only a few of their radii apart no width keeps it close to
 * one across the object and small at the other object.
 *
 * \par Matter sources
 * Matter sources are superposed without the window functions. The analytic
 * matter sources are of
 * limited use anyway, because in a binary setting they don't take the
 * gravitational influence of the other body into account. Therefore, the matter
 * sources should typically be solved-for alongside the gravity sector to impose
 * conditions such as hydrostatic equilibrium. For scenarios where we just want
 * to superpose the isolated matter solutions and compute the resulting gravity,
 * the matter sources are simply added.
 *
 * \par Orbital motion
 * The remaining quantities that this class implements relate to the orbital
 * motion of the two objects. To obtain initial data in "co-rotating"
 * coordinates where the two objects are initially at rest we prescribe the
 * background shift
 *
 * \f{equation} \beta^i_\mathrm{background} = (-\Omega y, \Omega x, 0) +
 * \dot{a}_0 x^i + v^i_0 \f}
 *
 * where \f$\Omega\f$ is the angular-velocity parameter and \f$\dot{a}_0\f$
 * is an expansion parameter. Both control the eccentricity of the orbit.
 * The parameter \f$v^i_0\f$ is a constant velocity that can be used to
 * control the linear momentum of the system (see Eq. (28) in
 * \cite Ossokine2015yla).
 */
template <typename IsolatedObjectBase, typename IsolatedObjectClasses>
class Binary : public elliptic::analytic_data::Background,
               public elliptic::analytic_data::InitialGuess {
 public:
  template <typename DataType>
  using tags = typename detail::BinaryVariablesCache<DataType>::tags_list;

  struct XCoords {
    static constexpr Options::String help =
        "The coordinates on the x-axis where the two objects are placed";
    using type = std::array<double, 2>;
  };
  struct CenterOfMassOffset {
    static constexpr Options::String help = {
        "Offset in the y and z axes applied to both objects in order to "
        "control the center of mass."};
    using type = std::array<double, 2>;
  };
  struct ObjectLeft {
    static constexpr Options::String help =
        "The object placed on the negative x-axis";
    using type = std::unique_ptr<IsolatedObjectBase>;
  };
  struct ObjectRight {
    static constexpr Options::String help =
        "The object placed on the positive x-axis";
    using type = std::unique_ptr<IsolatedObjectBase>;
  };
  struct AngularVelocity {
    static constexpr Options::String help =
        "Orbital angular velocity 'Omega0' about the z-axis. Added to the "
        "background shift as a term 'Omega0 x r'.";
    using type = double;
  };
  struct Expansion {
    static constexpr Options::String help =
        "The expansion parameter 'adot0', which is a radial velocity over "
        "radius. Added to the background shift as a term 'adot0 r^i'";
    using type = double;
  };
  struct LinearVelocity {
    static constexpr Options::String help =
        "Constant velocity 'v0' added to the background shift to control the "
        "linear momentum of the system.";
    using type = std::array<double, 3>;
  };
  struct FalloffWidths {
    static constexpr Options::String help =
        "The widths for the window functions around the two objects, or 'None' "
        "to disable the Gaussian falloff.";
    using type = Options::Auto<std::array<double, 2>, Options::AutoLabel::None>;
  };
  struct TanhStepWeights {
    static constexpr Options::String help =
        "Window functions that step from one to zero at a distance from each "
        "object, instead of the Gaussian falloff.";
    using type = BinaryWeights::TanhStep;
  };
  struct TwoScaleWeights {
    static constexpr Options::String help =
        "Window functions that extend to a large radius and remove each "
        "object only close to the other, instead of the Gaussian falloff.";
    using type = BinaryWeights::TwoScale;
  };
  using options =
      tmpl::list<XCoords, CenterOfMassOffset, ObjectLeft, ObjectRight,
                 AngularVelocity, Expansion, LinearVelocity,
                 Options::Alternatives<tmpl::list<FalloffWidths>,
                                       tmpl::list<TanhStepWeights>,
                                       tmpl::list<TwoScaleWeights>>>;
  static constexpr Options::String help =
      "Binary compact-object data in general relativity, constructed from "
      "superpositions of two isolated objects.";

  Binary() = default;
  Binary(const Binary&) = delete;
  Binary& operator=(const Binary&) = delete;
  Binary(Binary&&) = default;
  Binary& operator=(Binary&&) = default;
  ~Binary() = default;

  Binary(const std::array<double, 2> xcoords,
         const std::array<double, 2> center_of_mass_offset,
         std::unique_ptr<IsolatedObjectBase> object_left,
         std::unique_ptr<IsolatedObjectBase> object_right,
         const double angular_velocity, const double expansion,
         const std::array<double, 3> linear_velocity,
         const std::optional<std::array<double, 2>> falloff_widths,
         const Options::Context& context = {})
      : xcoords_(xcoords),
        y_offset_(center_of_mass_offset[0]),
        z_offset_(center_of_mass_offset[1]),
        superposed_objects_({std::move(object_left), std::move(object_right)}),
        angular_velocity_(angular_velocity),
        expansion_(expansion),
        linear_velocity_(linear_velocity),
        falloff_widths_(falloff_widths) {
    if (xcoords_[0] >= xcoords_[1]) {
      PARSE_ERROR(context, "Specify 'XCoords' ascending from left to right.");
    }
  }

  Binary(const std::array<double, 2> xcoords,
         const std::array<double, 2> center_of_mass_offset,
         std::unique_ptr<IsolatedObjectBase> object_left,
         std::unique_ptr<IsolatedObjectBase> object_right,
         const double angular_velocity, const double expansion,
         const std::array<double, 3> linear_velocity,
         BinaryWeights::TanhStep tanh_step_weights,
         const Options::Context& context = {})
      : Binary(xcoords, center_of_mass_offset, std::move(object_left),
               std::move(object_right), angular_velocity, expansion,
               linear_velocity, std::nullopt, context) {
    tanh_step_weights_ = std::move(tanh_step_weights);
  }

  Binary(const std::array<double, 2> xcoords,
         const std::array<double, 2> center_of_mass_offset,
         std::unique_ptr<IsolatedObjectBase> object_left,
         std::unique_ptr<IsolatedObjectBase> object_right,
         const double angular_velocity, const double expansion,
         const std::array<double, 3> linear_velocity,
         BinaryWeights::TwoScale two_scale_weights,
         const Options::Context& context = {})
      : Binary(xcoords, center_of_mass_offset, std::move(object_left),
               std::move(object_right), angular_velocity, expansion,
               linear_velocity, std::nullopt, context) {
    two_scale_weights_ = std::move(two_scale_weights);
  }

  explicit Binary(CkMigrateMessage* m)
      : elliptic::analytic_data::Background(m),
        elliptic::analytic_data::InitialGuess(m) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(Binary);

  template <typename DataType, typename... RequestedTags,
            Requires<tmpl2::flat_all_v<tmpl::list_contains_v<
                tags<DataType>, RequestedTags>...>> = nullptr>
  tuples::TaggedTuple<RequestedTags...> variables(
      const tnsr::I<DataType, 3, Frame::Inertial>& x,
      tmpl::list<RequestedTags...> /*meta*/) const {
    return variables_impl<DataType>(x, std::nullopt, std::nullopt,
                                    tmpl::list<RequestedTags...>{});
  }
  template <typename... RequestedTags,
            Requires<tmpl2::flat_all_v<tmpl::list_contains_v<
                tags<DataVector>, RequestedTags>...>> = nullptr>
  tuples::TaggedTuple<RequestedTags...> variables(
      const tnsr::I<DataVector, 3, Frame::Inertial>& x, const Mesh<3>& mesh,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inv_jacobian,
      tmpl::list<RequestedTags...> /*meta*/) const {
    return variables_impl<DataVector>(x, mesh, inv_jacobian,
                                      tmpl::list<RequestedTags...>{});
  }

  // NOLINTNEXTLINE
  void pup(PUP::er& p) override {
    elliptic::analytic_data::Background::pup(p);
    elliptic::analytic_data::InitialGuess::pup(p);
    p | xcoords_;
    p | y_offset_;
    p | z_offset_;
    p | superposed_objects_;
    p | angular_velocity_;
    p | expansion_;
    p | linear_velocity_;
    p | falloff_widths_;
    p | tanh_step_weights_;
    p | two_scale_weights_;
  }

  /// Coordinates of the objects, ascending left to right
  const std::array<double, 2>& x_coords() const { return xcoords_; }
  /// Offset in y and z coordinates of the objects
  double y_offset() const { return y_offset_; }
  double z_offset() const { return z_offset_; }
  /// The two objects. First entry is the left object, second entry is the right
  /// object.
  const std::array<std::unique_ptr<IsolatedObjectBase>, 2>& superposed_objects()
      const {
    return superposed_objects_;
  }
  double angular_velocity() const { return angular_velocity_; }
  double expansion() const { return expansion_; }
  const std::array<double, 3>& linear_velocity() const {
    return linear_velocity_;
  }
  /// Widths of the Gaussian window functions, if these are used
  const std::optional<std::array<double, 2>>& falloff_widths() const {
    return falloff_widths_;
  }
  const std::optional<BinaryWeights::TanhStep>& tanh_step_weights() const {
    return tanh_step_weights_;
  }
  const std::optional<BinaryWeights::TwoScale>& two_scale_weights() const {
    return two_scale_weights_;
  }
  /// Whether the superposition has window functions of any shape
  bool has_weights() const {
    return falloff_widths_.has_value() or tanh_step_weights_.has_value() or
           two_scale_weights_.has_value();
  }
  /*!
   * \brief The window functions \f$W_\alpha\f$ of the left and the right
   * object at the coordinates `x`.
   *
   * With a `length_scale` \f$\lambda\f$ they are evaluated at the distances
   * \f$r_\alpha / \lambda\f$ from the objects, so they are \f$\lambda\f$
   * times wider. They are one if the falloff is disabled.
   */
  std::array<DataVector, 2> weights(const tnsr::I<DataVector, 3>& x,
                                    const double length_scale = 1.) const {
    std::array<DataVector, 2> distances{};
    for (size_t i = 0; i < 2; ++i) {
      gsl::at(distances, i) =
          sqrt(square(get<0>(x) - gsl::at(xcoords_, i)) +
               square(get<1>(x) - y_offset_) + square(get<2>(x) - z_offset_));
    }
    if (tanh_step_weights_.has_value()) {
      return tanh_step_weights_->weights(distances, length_scale);
    } else if (two_scale_weights_.has_value()) {
      return two_scale_weights_->weights(distances, length_scale);
    }
    std::array<DataVector, 2> result{};
    for (size_t i = 0; i < 2; ++i) {
      if (falloff_widths_.has_value()) {
        gsl::at(result, i) =
            exp(-square(gsl::at(distances, i)) /
                square(length_scale * gsl::at(*falloff_widths_, i)));
      } else {
        gsl::at(result, i) = make_with_value<DataVector>(x, 1.);
      }
    }
    return result;
  }

 private:
  std::array<double, 2> xcoords_{};
  double y_offset_{};
  double z_offset_{};
  std::array<std::unique_ptr<IsolatedObjectBase>, 2> superposed_objects_{};
  Xcts::Solutions::Flatness flatness_{};
  double angular_velocity_ = std::numeric_limits<double>::signaling_NaN();
  double expansion_ = std::numeric_limits<double>::signaling_NaN();
  std::array<double, 3> linear_velocity_{};
  std::optional<std::array<double, 2>> falloff_widths_{};
  std::optional<BinaryWeights::TanhStep> tanh_step_weights_{};
  std::optional<BinaryWeights::TwoScale> two_scale_weights_{};

  template <typename DataType, typename... RequestedTags,
            Requires<tmpl2::flat_all_v<tmpl::list_contains_v<
                tags<DataType>, RequestedTags>...>> = nullptr>
  tuples::TaggedTuple<RequestedTags...> variables_impl(
      const tnsr::I<DataType, 3, Frame::Inertial>& x,
      std::optional<std::reference_wrapper<const Mesh<3>>> mesh,
      std::optional<std::reference_wrapper<const InverseJacobian<
          DataType, 3, Frame::ElementLogical, Frame::Inertial>>>
          inv_jacobian,
      tmpl::list<RequestedTags...> /*meta*/) const {
    std::array<tnsr::I<DataVector, 3>, 2> x_isolated{{x, x}};
    const std::array<std::array<double, 3>, 2> coords_isolated{
        {{{xcoords_[0], y_offset_, z_offset_}},
         {{xcoords_[1], y_offset_, z_offset_}}}};
    std::array<DataVector, 2> euclidean_distance{};
    std::array<DataVector, 2> windows{};
    // Possible optimization: Only retrieve those superposed tags from the
    // isolated solutions that are actually needed. This needs some dependency
    // logic, because some of the non-superposed tags depend on superposed tags.
    using VarsComputer = detail::BinaryVariables<DataType>;
    using requested_superposed_tags = typename VarsComputer::superposed_tags;
    std::array<tuples::tagged_tuple_from_typelist<requested_superposed_tags>, 2>
        isolated_vars;
    for (size_t i = 0; i < 2; ++i) {
      for (size_t dim = 0; dim < 3; dim++) {
        gsl::at(x_isolated, i).get(dim) -= gsl::at(coords_isolated, i)[dim];
      }
      gsl::at(euclidean_distance, i) = get(magnitude(gsl::at(x_isolated, i)));
      if (falloff_widths_.has_value()) {
        gsl::at(windows, i) = exp(-square(gsl::at(euclidean_distance, i)) /
                                  square(gsl::at(*falloff_widths_, i)));
      } else {
        gsl::at(windows, i) = make_with_value<DataVector>(x, 1.);
      }
      gsl::at(isolated_vars, i) = get_isolated_vars<requested_superposed_tags>(
          *gsl::at(superposed_objects_, i), gsl::at(x_isolated, i));
    }
    std::optional<std::array<tnsr::i<DataVector, 3>, 2>> deriv_windows{};
    if (tanh_step_weights_.has_value()) {
      windows = tanh_step_weights_->weights(euclidean_distance);
      deriv_windows =
          tanh_step_weights_->deriv_weights(x_isolated, euclidean_distance);
    } else if (two_scale_weights_.has_value()) {
      windows = two_scale_weights_->weights(euclidean_distance);
      deriv_windows =
          two_scale_weights_->deriv_weights(x_isolated, euclidean_distance);
    }
    auto flat_vars = flatness_.variables(x, requested_superposed_tags{});
    typename VarsComputer::Cache cache{get_size(*x.begin())};
    const VarsComputer computer{std::move(mesh),
                                std::move(inv_jacobian),
                                x,
                                angular_velocity_,
                                expansion_,
                                linear_velocity_,
                                falloff_widths_,
                                std::move(x_isolated),
                                std::move(windows),
                                std::move(deriv_windows),
                                std::move(flat_vars),
                                std::move(isolated_vars)};
    return {cache.get_var(computer, RequestedTags{})...};
  }

  template <typename TagsList, typename... Args>
  tuples::tagged_tuple_from_typelist<TagsList> get_isolated_vars(
      const IsolatedObjectBase& isolated_object, const Args&... args) const {
    return call_with_dynamic_type<tuples::tagged_tuple_from_typelist<TagsList>,
                                  IsolatedObjectClasses>(
        &isolated_object, [&args...](const auto* const derived) {
          return derived->variables(args..., TagsList{});
        });
  }
};

/// \cond
template <typename IsolatedObjectBase, typename IsolatedObjectClasses>
PUP::able::PUP_ID Binary<IsolatedObjectBase, IsolatedObjectClasses>::my_PUP_ID =
    0;  // NOLINT
/// \endcond

}  // namespace Xcts::AnalyticData
