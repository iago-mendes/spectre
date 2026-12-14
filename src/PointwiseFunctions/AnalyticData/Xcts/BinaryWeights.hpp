// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Options/Context.hpp"
#include "Options/String.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

/*!
 * \brief Weights \f$W_\alpha\f$ of the two objects in the superposition of
 * `Xcts::AnalyticData::Binary`, other than its Gaussians.
 *
 * In the functions of this namespace, `distances` are the Euclidean coordinate
 * distances \f$r_\alpha\f$ from the centers of the left and the right object,
 * and `x_isolated` are the coordinates relative to these centers.
 */
namespace Xcts::AnalyticData::BinaryWeights {

/*!
 * \brief Weights that step from one to zero at a distance \f$c_\alpha\f$ from
 * each object.
 *
 * \f{equation}
 * W_\alpha = \frac{1}{2} - \frac{1}{2}
 * \tanh\left(\frac{r_\alpha - c_\alpha}{\sigma_\alpha}\right)
 * \f}
 *
 * where \f$r_\alpha\f$ is the Euclidean coordinate distance from the center of
 * each object, \f$c_\alpha\f$ are the `Centers` of the steps and
 * \f$\sigma_\alpha\f$ their `Widths`. The weight deviates from one by
 * \f$1 / (1 + e^{2 (c_\alpha - r_\alpha) / \sigma_\alpha})\f$ within the step,
 * so it is one to round-off for
 * \f$r_\alpha \lesssim c_\alpha - 18 \sigma_\alpha\f$, and it vanishes
 * exponentially outside the step. A Gaussian decreases as
 * \f$1 - r_\alpha^2 / w_\alpha^2\f$ from the center of the object instead.
 *
 * The gradient of the weight is not defined at the center of the object
 * (\f$r_\alpha = 0\f$), where the isolated solutions that are superposed are
 * typically singular as well.
 */
struct TanhStep {
  struct Centers {
    static constexpr Options::String help =
        "Distances from the left and the right object where their weights "
        "are one half.";
    using type = std::array<double, 2>;
  };
  struct Widths {
    static constexpr Options::String help =
        "Widths of the steps around the left and the right object.";
    using type = std::array<double, 2>;
  };
  using options = tmpl::list<Centers, Widths>;
  static constexpr Options::String help =
      "Weights '1/2 - 1/2 tanh((r - Center) / Width)', with 'r' the distance "
      "from each object.";

  TanhStep() = default;
  TanhStep(const std::array<double, 2>& local_centers,
           const std::array<double, 2>& local_widths,
           const Options::Context& context = {});

  /*!
   * \brief The weights of the left and the right object.
   *
   * With a `length_scale` \f$\lambda\f$ the weights are evaluated at
   * \f$r_\alpha / \lambda\f$, so they are \f$\lambda\f$ times wider.
   */
  std::array<DataVector, 2> weights(const std::array<DataVector, 2>& distances,
                                    double length_scale = 1.) const;

  /// The gradients \f$\partial_i W_\alpha\f$ of the weights.
  std::array<tnsr::i<DataVector, 3>, 2> deriv_weights(
      const std::array<tnsr::I<DataVector, 3>, 2>& x_isolated,
      const std::array<DataVector, 2>& distances) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  std::array<double, 2> centers{};
  std::array<double, 2> widths{};
};

bool operator==(const TanhStep& lhs, const TanhStep& rhs);
bool operator!=(const TanhStep& lhs, const TanhStep& rhs);

/*!
 * \brief Weights with two scales: each object extends to a large radius
 * \f$R\f$, and is removed only close to the other object.
 *
 * \f{equation}
 * W_\alpha = \left[\frac{1}{2} - \frac{1}{2}
 * \tanh\left(\frac{r_\alpha - R}{\sigma_R}\right)\right]
 * \left[1 - e^{-(r_\beta / s_\beta)^4}\right]
 * \f}
 *
 * where \f$r_\alpha\f$ is the Euclidean coordinate distance from the center of
 * the object, \f$r_\beta\f$ the distance from the center of the other object,
 * \f$R\f$ is the `OuterRadius`, \f$\sigma_R\f$ the `OuterWidth`, and
 * \f$s_\beta\f$ are the `ExclusionRadii`. The first factor makes the conformal
 * metric flat far from the objects, as `TanhStep` weights with
 * \f$c_\alpha = R\f$ do. The second factor removes each object within the
 * distance \f$s_\beta\f$ of the other, which is the attenuation function of
 * \cite Lovelace2008tw (who cite Marronetti and Matzner for it). A single
 * Gaussian or step sets both scales with one parameter.
 *
 * The gradient of the weight is not defined at the center of the object
 * (\f$r_\alpha = 0\f$), where the isolated solutions that are superposed are
 * typically singular as well.
 */
struct TwoScale {
  struct OuterRadius {
    static constexpr Options::String help =
        "Distance from each object where its weight steps to zero.";
    using type = double;
  };
  struct OuterWidth {
    static constexpr Options::String help =
        "Width of the step at the 'OuterRadius'.";
    using type = double;
  };
  struct ExclusionRadii {
    static constexpr Options::String help =
        "Radii around the left and the right object within which the other "
        "object is removed.";
    using type = std::array<double, 2>;
  };
  using options = tmpl::list<OuterRadius, OuterWidth, ExclusionRadii>;
  static constexpr Options::String help =
      "Weights '[1/2 - 1/2 tanh((r - OuterRadius) / OuterWidth)] * [1 - "
      "exp(-(r_other / ExclusionRadius)^4)]', with 'r' the distance from the "
      "object and 'r_other' the distance from the other object.";

  TwoScale() = default;
  TwoScale(double local_outer_radius, double local_outer_width,
           const std::array<double, 2>& local_exclusion_radii,
           const Options::Context& context = {});

  /*!
   * \brief The weights of the left and the right object.
   *
   * With a `length_scale` \f$\lambda\f$ the weights are evaluated at
   * \f$r_\alpha / \lambda\f$ and \f$r_\beta / \lambda\f$, so they are
   * \f$\lambda\f$ times wider.
   */
  std::array<DataVector, 2> weights(const std::array<DataVector, 2>& distances,
                                    double length_scale = 1.) const;

  /// The gradients \f$\partial_i W_\alpha\f$ of the weights.
  std::array<tnsr::i<DataVector, 3>, 2> deriv_weights(
      const std::array<tnsr::I<DataVector, 3>, 2>& x_isolated,
      const std::array<DataVector, 2>& distances) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  double outer_radius{};
  double outer_width{};
  std::array<double, 2> exclusion_radii{};
};

bool operator==(const TwoScale& lhs, const TwoScale& rhs);
bool operator!=(const TwoScale& lhs, const TwoScale& rhs);

}  // namespace Xcts::AnalyticData::BinaryWeights
