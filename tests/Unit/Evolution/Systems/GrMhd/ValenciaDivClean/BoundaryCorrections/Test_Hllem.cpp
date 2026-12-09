// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include "Parallel/Printf/Printf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hllem.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Characteristics.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/ConservativeFromPrimitive.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Fluxes.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/System.hpp"
#include "Framework/TestCreation.hpp"
#include "Helpers/Evolution/DiscontinuousGalerkin/BoundaryCorrections.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/IdealFluid.hpp"
#include "PointwiseFunctions/Hydro/SpecificEnthalpy.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"

// HLLEM is the HLL flux plus an eigenvector-based anti-diffusion that restores
// selected intermediate waves; in flat space it is active and in curved space
// it falls back to the (conservative) HLL flux, so this checks conservation,
// factory creation, serialization and option equality across wave-set choices.
// The anti-diffusion itself is exercised / compared against PLUTO on flat-space
// runs outside the unit tests.
namespace {
namespace helpers = TestHelpers::evolution::dg;
namespace bc = grmhd::ValenciaDivClean::BoundaryCorrections;

// One side of an interface: primitives, conserved variables, and the normal
// dot fluxes, all built from primitives in flat space.
struct InterfaceState {
  Scalar<DataVector> rest_mass_density{};
  Scalar<DataVector> electron_fraction{};
  Scalar<DataVector> specific_internal_energy{};
  Scalar<DataVector> pressure{};
  Scalar<DataVector> temperature{};
  Scalar<DataVector> lorentz_factor{};
  tnsr::I<DataVector, 3> spatial_velocity{};
  tnsr::i<DataVector, 3> spatial_velocity_one_form{};
  tnsr::I<DataVector, 3> magnetic_field{};

  Scalar<DataVector> tilde_d{};
  Scalar<DataVector> tilde_ye{};
  Scalar<DataVector> tilde_tau{};
  tnsr::i<DataVector, 3> tilde_s{};
  tnsr::I<DataVector, 3> tilde_b{};
  Scalar<DataVector> tilde_phi{};

  tnsr::I<DataVector, 3> flux_tilde_d{};
  tnsr::I<DataVector, 3> flux_tilde_ye{};
  tnsr::I<DataVector, 3> flux_tilde_tau{};
  tnsr::Ij<DataVector, 3> flux_tilde_s{};
  tnsr::IJ<DataVector, 3> flux_tilde_b{};
  tnsr::I<DataVector, 3> flux_tilde_phi{};
};

// Build a flat-space state at rest (v = 0) with the given density, uniform
// pressure and uniform magnetic field. With v = 0 and p, B continuous across
// the interface, the physical fluxes on the two sides are IDENTICAL and the
// jump is a pure contact (entropy) jump carried by TildeD and TildeTau.
InterfaceState make_state_at_rest(const double rest_mass_density,
                                  const double pressure,
                                  const std::array<double, 3>& magnetic_field,
                                  const double adiabatic_index,
                                  const size_t num_points) {
  InterfaceState state{};
  state.rest_mass_density = Scalar<DataVector>{num_points, rest_mass_density};
  state.electron_fraction = Scalar<DataVector>{num_points, 0.5};
  state.pressure = Scalar<DataVector>{num_points, pressure};
  const double specific_internal_energy =
      pressure / ((adiabatic_index - 1.0) * rest_mass_density);
  state.specific_internal_energy =
      Scalar<DataVector>{num_points, specific_internal_energy};
  // Ideal fluid: T = (Gamma - 1) * epsilon
  state.temperature = Scalar<DataVector>{
      num_points, (adiabatic_index - 1.0) * specific_internal_energy};
  state.lorentz_factor = Scalar<DataVector>{num_points, 1.0};
  state.spatial_velocity = tnsr::I<DataVector, 3>{num_points, 0.0};
  state.spatial_velocity_one_form = tnsr::i<DataVector, 3>{num_points, 0.0};
  state.magnetic_field = tnsr::I<DataVector, 3>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    state.magnetic_field.get(i) =
        DataVector{num_points, gsl::at(magnetic_field, i)};
  }

  const Scalar<DataVector> sqrt_det_spatial_metric{num_points, 1.0};
  const Scalar<DataVector> divergence_cleaning_field{num_points, 0.0};
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto spatial_metric = tnsr::ii<DataVector, 3>{num_points, 0.0};
  auto inv_spatial_metric = tnsr::II<DataVector, 3>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    spatial_metric.get(i, i) = DataVector{num_points, 1.0};
    inv_spatial_metric.get(i, i) = DataVector{num_points, 1.0};
  }

  grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
      make_not_null(&state.tilde_d), make_not_null(&state.tilde_ye),
      make_not_null(&state.tilde_tau), make_not_null(&state.tilde_s),
      make_not_null(&state.tilde_b), make_not_null(&state.tilde_phi),
      state.rest_mass_density, state.electron_fraction,
      state.specific_internal_energy, state.pressure, state.spatial_velocity,
      state.lorentz_factor, state.magnetic_field, sqrt_det_spatial_metric,
      spatial_metric, divergence_cleaning_field);

  grmhd::ValenciaDivClean::ComputeFluxes::apply(
      make_not_null(&state.flux_tilde_d), make_not_null(&state.flux_tilde_ye),
      make_not_null(&state.flux_tilde_tau), make_not_null(&state.flux_tilde_s),
      make_not_null(&state.flux_tilde_b), make_not_null(&state.flux_tilde_phi),
      state.tilde_d, state.tilde_ye, state.tilde_tau, state.tilde_s,
      state.tilde_b, state.tilde_phi, lapse, shift, sqrt_det_spatial_metric,
      spatial_metric, inv_spatial_metric, state.pressure,
      state.spatial_velocity, state.lorentz_factor, state.magnetic_field);
  return state;
}

// The identity spatial metric, for the flat backgrounds of these tests.
tnsr::ii<DataVector, 3> flat_spatial_metric(const size_t num_points) {
  tnsr::ii<DataVector, 3> spatial_metric{num_points, 0.0};
  for (size_t d = 0; d < 3; ++d) {
    spatial_metric.get(d, d) = 1.0;
  }
  return spatial_metric;
}

// Everything dg_package_data hands to dg_boundary_terms for one side.
struct Packaged {
  Scalar<DataVector> tilde_d{}, tilde_ye{}, tilde_tau{}, tilde_phi{};
  tnsr::i<DataVector, 3> tilde_s{};
  tnsr::I<DataVector, 3> tilde_b{};
  Scalar<DataVector> nf_tilde_d{}, nf_tilde_ye{}, nf_tilde_tau{},
      nf_tilde_phi{};
  tnsr::i<DataVector, 3> nf_tilde_s{};
  tnsr::I<DataVector, 3> nf_tilde_b{};
  Scalar<DataVector> largest_outgoing{}, largest_ingoing{}, fast_outgoing{},
      fast_ingoing{}, lapse{};
  tnsr::I<DataVector, 3> shift{};
  tnsr::ii<DataVector, 3> spatial_metric{};
  tnsr::i<DataVector, 3> interface_unit_normal{};
  tnsr::I<DataVector, 3> interface_unit_normal_vector{};
  Scalar<DataVector> rest_mass_density{}, pressure{}, lorentz_factor{},
      specific_internal_energy{};
  tnsr::I<DataVector, 3> spatial_velocity{};
};

Packaged package_interface_state(
    const bc::Hllem& solver, const InterfaceState& state,
    const tnsr::i<DataVector, 3>& normal_covector,
    const tnsr::I<DataVector, 3>& normal_vector,
    const Scalar<DataVector>& lapse, const tnsr::I<DataVector, 3>& shift,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const std::optional<tnsr::ii<DataVector, 3>>& spatial_metric = {}) {
  Packaged packaged{};
  solver.dg_package_data(
      make_not_null(&packaged.tilde_d), make_not_null(&packaged.tilde_ye),
      make_not_null(&packaged.tilde_tau), make_not_null(&packaged.tilde_s),
      make_not_null(&packaged.tilde_b), make_not_null(&packaged.tilde_phi),
      make_not_null(&packaged.nf_tilde_d), make_not_null(&packaged.nf_tilde_ye),
      make_not_null(&packaged.nf_tilde_tau),
      make_not_null(&packaged.nf_tilde_s), make_not_null(&packaged.nf_tilde_b),
      make_not_null(&packaged.nf_tilde_phi),
      make_not_null(&packaged.largest_outgoing),
      make_not_null(&packaged.largest_ingoing),
      make_not_null(&packaged.fast_outgoing),
      make_not_null(&packaged.fast_ingoing),
      make_not_null(&packaged.interface_unit_normal),
      make_not_null(&packaged.interface_unit_normal_vector),
      make_not_null(&packaged.lapse), make_not_null(&packaged.shift),
      make_not_null(&packaged.spatial_metric),
      make_not_null(&packaged.rest_mass_density),
      make_not_null(&packaged.spatial_velocity),
      make_not_null(&packaged.pressure),
      make_not_null(&packaged.lorentz_factor),
      make_not_null(&packaged.specific_internal_energy), state.tilde_d,
      state.tilde_ye, state.tilde_tau, state.tilde_s, state.tilde_b,
      state.tilde_phi, state.flux_tilde_d, state.flux_tilde_ye,
      state.flux_tilde_tau, state.flux_tilde_s, state.flux_tilde_b,
      state.flux_tilde_phi, lapse, shift, state.spatial_velocity_one_form,
      spatial_metric.value_or(flat_spatial_metric(get(lapse).size())),
      state.rest_mass_density, state.electron_fraction, state.temperature,
      state.spatial_velocity, state.specific_internal_energy, state.pressure,
      state.lorentz_factor, normal_covector, normal_vector, {}, {},
      equation_of_state);
  return packaged;
}

// The same for `Hll`, whose `dg_package_data` fills the same first seventeen
// outputs, then the raised normal (it does not package the primitives that
// `Hllem` needs for its averaged interface state). It takes the spatial metric,
// the identity here, and not eps, p and W.
Packaged package_interface_state_hll(
    const bc::Hll& solver, const InterfaceState& state,
    const tnsr::i<DataVector, 3>& normal_covector,
    const tnsr::I<DataVector, 3>& normal_vector,
    const Scalar<DataVector>& lapse, const tnsr::I<DataVector, 3>& shift,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const std::optional<tnsr::ii<DataVector, 3>>& spatial_metric_in = {}) {
  Packaged packaged{};
  const tnsr::ii<DataVector, 3> spatial_metric =
      spatial_metric_in.value_or(flat_spatial_metric(get(lapse).size()));
  solver.dg_package_data(
      make_not_null(&packaged.tilde_d), make_not_null(&packaged.tilde_ye),
      make_not_null(&packaged.tilde_tau), make_not_null(&packaged.tilde_s),
      make_not_null(&packaged.tilde_b), make_not_null(&packaged.tilde_phi),
      make_not_null(&packaged.nf_tilde_d), make_not_null(&packaged.nf_tilde_ye),
      make_not_null(&packaged.nf_tilde_tau),
      make_not_null(&packaged.nf_tilde_s), make_not_null(&packaged.nf_tilde_b),
      make_not_null(&packaged.nf_tilde_phi),
      make_not_null(&packaged.largest_outgoing),
      make_not_null(&packaged.largest_ingoing),
      make_not_null(&packaged.fast_outgoing),
      make_not_null(&packaged.fast_ingoing),
      make_not_null(&packaged.interface_unit_normal),
      make_not_null(&packaged.interface_unit_normal_vector), state.tilde_d,
      state.tilde_ye, state.tilde_tau, state.tilde_s, state.tilde_b,
      state.tilde_phi, state.flux_tilde_d, state.flux_tilde_ye,
      state.flux_tilde_tau, state.flux_tilde_s, state.flux_tilde_b,
      state.flux_tilde_phi, lapse, shift, state.spatial_velocity_one_form,
      spatial_metric, state.rest_mass_density, state.electron_fraction,
      state.temperature, state.spatial_velocity, normal_covector, normal_vector,
      {}, {}, equation_of_state);
  return packaged;
}

// A whole single-point boundary correction, flattened so that two solvers can
// be compared component by component: d, ye, tau, phi, s_i, b_i.
std::array<double, 10> flatten_correction(
    const Scalar<DataVector>& tilde_d, const Scalar<DataVector>& tilde_ye,
    const Scalar<DataVector>& tilde_tau, const Scalar<DataVector>& tilde_phi,
    const tnsr::i<DataVector, 3>& tilde_s,
    const tnsr::I<DataVector, 3>& tilde_b) {
  return std::array<double, 10>{
      {get(tilde_d)[0], get(tilde_ye)[0], get(tilde_tau)[0], get(tilde_phi)[0],
       tilde_s.get(0)[0], tilde_s.get(1)[0], tilde_s.get(2)[0],
       tilde_b.get(0)[0], tilde_b.get(1)[0], tilde_b.get(2)[0]}};
}

// As make_state_at_rest but with a non-zero spatial velocity. The strong-blast
// crashes happen mid-evolution, where the fluid is moving fast, so the at-rest
// states alone do not probe the failing corner.
InterfaceState make_state(const double rest_mass_density, const double pressure,
                          const std::array<double, 3>& velocity,
                          const std::array<double, 3>& magnetic_field,
                          const double adiabatic_index,
                          const size_t num_points) {
  InterfaceState state = make_state_at_rest(
      rest_mass_density, pressure, magnetic_field, adiabatic_index, num_points);
  double v_squared = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    v_squared += gsl::at(velocity, i) * gsl::at(velocity, i);
  }
  const double lorentz_factor = 1.0 / sqrt(1.0 - v_squared);
  state.lorentz_factor = Scalar<DataVector>{num_points, lorentz_factor};
  for (size_t i = 0; i < 3; ++i) {
    state.spatial_velocity.get(i) =
        DataVector{num_points, gsl::at(velocity, i)};
    state.spatial_velocity_one_form.get(i) =
        DataVector{num_points, gsl::at(velocity, i)};
  }

  const Scalar<DataVector> sqrt_det_spatial_metric{num_points, 1.0};
  const Scalar<DataVector> divergence_cleaning_field{num_points, 0.0};
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto spatial_metric = tnsr::ii<DataVector, 3>{num_points, 0.0};
  auto inv_spatial_metric = tnsr::II<DataVector, 3>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    spatial_metric.get(i, i) = DataVector{num_points, 1.0};
    inv_spatial_metric.get(i, i) = DataVector{num_points, 1.0};
  }
  grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
      make_not_null(&state.tilde_d), make_not_null(&state.tilde_ye),
      make_not_null(&state.tilde_tau), make_not_null(&state.tilde_s),
      make_not_null(&state.tilde_b), make_not_null(&state.tilde_phi),
      state.rest_mass_density, state.electron_fraction,
      state.specific_internal_energy, state.pressure, state.spatial_velocity,
      state.lorentz_factor, state.magnetic_field, sqrt_det_spatial_metric,
      spatial_metric, divergence_cleaning_field);
  grmhd::ValenciaDivClean::ComputeFluxes::apply(
      make_not_null(&state.flux_tilde_d), make_not_null(&state.flux_tilde_ye),
      make_not_null(&state.flux_tilde_tau), make_not_null(&state.flux_tilde_s),
      make_not_null(&state.flux_tilde_b), make_not_null(&state.flux_tilde_phi),
      state.tilde_d, state.tilde_ye, state.tilde_tau, state.tilde_s,
      state.tilde_b, state.tilde_phi, lapse, shift, sqrt_det_spatial_metric,
      spatial_metric, inv_spatial_metric, state.pressure,
      state.spatial_velocity, state.lorentz_factor, state.magnetic_field);
  return state;
}

// Sweep the corner the strong-blast runs actually explore: fast flow, extreme
// pressure ratio, and a small-or-zero tangential field. Reports the FIRST
// combination that produces a non-finite boundary correction, which is the
// state to hand to the debugger.
void test_strong_blast_states_stay_finite() {
  const size_t num_points = 1;
  const double adiabatic_index = 4.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_int) = DataVector{num_points, 1.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_int) = DataVector{num_points, 1.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_ext) = DataVector{num_points, -1.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_ext) = DataVector{num_points, -1.0};

  size_t nonfinite_count = 0;
  for (const double normal_velocity : {0.0, 0.5, 0.9, 0.99, -0.9}) {
    for (const double tangential_velocity : {0.0, 0.3, 0.7}) {
      for (const double tangential_b : {0.0, 1.0e-9, 1.0e-3, 0.1, 1.0}) {
        for (const double pressure_ratio : {1.0, 100.0, 1000.0}) {
          const double v_squared = normal_velocity * normal_velocity +
                                   tangential_velocity * tangential_velocity;
          if (v_squared >= 0.99) {
            continue;
          }
          // The two sides must differ in velocity as well: a blast forms
          // interfaces where the two sides move at each other, which is the
          // configuration a matched-velocity sweep never reaches.
          const std::array<double, 3> velocity_int{
              {normal_velocity, tangential_velocity, 0.0}};
          const std::array<double, 3> velocity_ext{
              {-normal_velocity, tangential_velocity, 0.0}};
          const std::array<double, 3> magnetic_field{{1.0, tangential_b, 0.0}};
          const auto state_int =
              make_state(1.0, pressure_ratio, velocity_int, magnetic_field,
                         adiabatic_index, num_points);
          const auto state_ext =
              make_state(0.1, 1.0, velocity_ext, magnetic_field,
                         adiabatic_index, num_points);
          const bc::Hllem solver{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8};
          const auto interior = package_interface_state(
              solver, state_int, normal_covector_int, normal_vector_int, lapse,
              shift, *equation_of_state);
          const auto exterior = package_interface_state(
              solver, state_ext, normal_covector_ext, normal_vector_ext, lapse,
              shift, *equation_of_state);
          Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
              c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
          tnsr::i<DataVector, 3> c_s{num_points, 0.0};
          tnsr::I<DataVector, 3> c_b{num_points, 0.0};
          solver.dg_boundary_terms(
              make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
              make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
              interior.tilde_d, interior.tilde_ye, interior.tilde_tau,
              interior.tilde_s, interior.tilde_b, interior.tilde_phi,
              interior.nf_tilde_d, interior.nf_tilde_ye, interior.nf_tilde_tau,
              interior.nf_tilde_s, interior.nf_tilde_b, interior.nf_tilde_phi,
              interior.largest_outgoing, interior.largest_ingoing,
              interior.fast_outgoing, interior.fast_ingoing,
              interior.interface_unit_normal,
              interior.interface_unit_normal_vector, interior.lapse,
              interior.shift, interior.spatial_metric,
              interior.rest_mass_density, interior.spatial_velocity,
              interior.pressure, interior.lorentz_factor,
              interior.specific_internal_energy, exterior.tilde_d,
              exterior.tilde_ye, exterior.tilde_tau, exterior.tilde_s,
              exterior.tilde_b, exterior.tilde_phi, exterior.nf_tilde_d,
              exterior.nf_tilde_ye, exterior.nf_tilde_tau, exterior.nf_tilde_s,
              exterior.nf_tilde_b, exterior.nf_tilde_phi,
              exterior.largest_outgoing, exterior.largest_ingoing,
              exterior.fast_outgoing, exterior.fast_ingoing,
              exterior.interface_unit_normal,
              exterior.interface_unit_normal_vector, exterior.lapse,
              exterior.shift, exterior.spatial_metric,
              exterior.rest_mass_density, exterior.spatial_velocity,
              exterior.pressure, exterior.lorentz_factor,
              exterior.specific_internal_energy,
              ::dg::Formulation::StrongInertial, *equation_of_state);
          bool finite = std::isfinite(get(c_d)[0]) and
                        std::isfinite(get(c_tau)[0]) and
                        std::isfinite(get(c_phi)[0]);
          for (size_t i = 0; i < 3; ++i) {
            finite = finite and std::isfinite(c_s.get(i)[0]) and
                     std::isfinite(c_b.get(i)[0]);
          }
          if (not finite) {
            ++nonfinite_count;
            CAPTURE(normal_velocity);
            CAPTURE(tangential_velocity);
            CAPTURE(tangential_b);
            CAPTURE(pressure_ratio);
            CHECK(finite);
          }
        }
      }
    }
  }
  CHECK(nonfinite_count == 0);
}

// WHEN do the denominator floors in the characteristic decomposition actually
// bind? A floor that never binds is inert; one that binds says the eigensystem
// is being evaluated where it is not meaningful. This sweeps representative
// regimes and reports the count for each, which is the diagnostic that tells us
// whether a solver's answer in that regime can be trusted.
void report_when_denominator_floors_bind() {
  const size_t num_points = 1;
  const double adiabatic_index = 4.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto n_cov = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(n_cov) = DataVector{num_points, 1.0};
  auto n_vec = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(n_vec) = DataVector{num_points, 1.0};
  auto n_cov_e = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(n_cov_e) = DataVector{num_points, -1.0};
  auto n_vec_e = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(n_vec_e) = DataVector{num_points, -1.0};
  const bc::Hllem solver{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8};

  struct Regime {
    std::string name;
    double density;
    double pressure;
    std::array<double, 3> velocity;
    std::array<double, 3> magnetic_field;
  };
  const std::vector<Regime> regimes{
      {"ordinary fluid", 1.0, 1.0, {{0.2, 0.1, 0.0}}, {{1.0, 0.5, 0.3}}},
      {"strong blast", 1.0, 1000.0, {{0.0, 0.0, 0.0}}, {{1.0, 0.5, 0.3}}},
      {"zero tangential B", 1.0, 1.0, {{0.2, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}},
      {"ultrarelativistic", 1.0, 1.0, {{0.99, 0.0, 0.0}}, {{1.0, 0.5, 0.3}}},
      {"near-atmosphere",
       1.0e-12,
       1.0e-14,
       {{0.0, 0.0, 0.0}},
       {{1.0, 0.5, 0.3}}},
      {"cold (p -> 0)", 1.0, 1.0e-20, {{0.1, 0.0, 0.0}}, {{1.0, 0.5, 0.3}}}};

  for (const auto& regime : regimes) {
    const auto state_int =
        make_state(regime.density, regime.pressure, regime.velocity,
                   regime.magnetic_field, adiabatic_index, num_points);
    const auto state_ext =
        make_state(0.5 * regime.density, regime.pressure, regime.velocity,
                   regime.magnetic_field, adiabatic_index, num_points);
    grmhd::ValenciaDivClean::reset_denominator_floor_count();
    const auto interior = package_interface_state(
        solver, state_int, n_cov, n_vec, lapse, shift, *equation_of_state);
    const auto exterior = package_interface_state(
        solver, state_ext, n_cov_e, n_vec_e, lapse, shift, *equation_of_state);
    Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
        c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
    tnsr::i<DataVector, 3> c_s{num_points, 0.0};
    tnsr::I<DataVector, 3> c_b{num_points, 0.0};
    solver.dg_boundary_terms(
        make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
        make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
        interior.tilde_d, interior.tilde_ye, interior.tilde_tau,
        interior.tilde_s, interior.tilde_b, interior.tilde_phi,
        interior.nf_tilde_d, interior.nf_tilde_ye, interior.nf_tilde_tau,
        interior.nf_tilde_s, interior.nf_tilde_b, interior.nf_tilde_phi,
        interior.largest_outgoing, interior.largest_ingoing,
        interior.fast_outgoing, interior.fast_ingoing,
        interior.interface_unit_normal, interior.interface_unit_normal_vector,
        interior.lapse, interior.shift, interior.spatial_metric,
        interior.rest_mass_density, interior.spatial_velocity,
        interior.pressure, interior.lorentz_factor,
        interior.specific_internal_energy, exterior.tilde_d, exterior.tilde_ye,
        exterior.tilde_tau, exterior.tilde_s, exterior.tilde_b,
        exterior.tilde_phi, exterior.nf_tilde_d, exterior.nf_tilde_ye,
        exterior.nf_tilde_tau, exterior.nf_tilde_s, exterior.nf_tilde_b,
        exterior.nf_tilde_phi, exterior.largest_outgoing,
        exterior.largest_ingoing, exterior.fast_outgoing, exterior.fast_ingoing,
        exterior.interface_unit_normal, exterior.interface_unit_normal_vector,
        exterior.lapse, exterior.shift, exterior.spatial_metric,
        exterior.rest_mass_density, exterior.spatial_velocity,
        exterior.pressure, exterior.lorentz_factor,
        exterior.specific_internal_energy, ::dg::Formulation::StrongInertial,
        *equation_of_state);
    Parallel::printf("  floors bound %5zu times : %s\n",
                     grmhd::ValenciaDivClean::denominator_floor_count(),
                     regime.name);
  }
}

// HLLEM crashes with a floating-point exception on strong-blast problems whose
// tangential magnetic field (nearly) vanishes: Komissarov shock tube 1
// (B = (1,0,0), so B_t is EXACTLY zero) and Balsara test 3 (B_t/B_n ~ 0.1 on
// the right state) both die, while Balsara test 2 (B_t/B_n ~ 0.14) survives.
// B_t -> 0 is a known degeneracy of the RMHD eigensystem: the Alfven and slow
// waves collapse onto the entropy wave and the analytic eigenvectors become
// singular. The solver is supposed to survive this via its degeneracy guard, so
// pin that down: the boundary correction must stay FINITE all the way to
// B_t = 0 exactly, for every wave set.
void test_vanishing_tangential_field_stays_finite() {
  const size_t num_points = 1;
  const double adiabatic_index = 4.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();

  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_int) = DataVector{num_points, 1.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_int) = DataVector{num_points, 1.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_ext) = DataVector{num_points, -1.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_ext) = DataVector{num_points, -1.0};

  // Komissarov shock tube 1 pressures/densities, with the tangential field
  // taken down to zero. B_t = 0 is the exact Komissarov ST1 configuration.
  for (const double tangential_b :
       {1.0, 1.0e-1, 1.0e-3, 1.0e-6, 1.0e-9, 1.0e-13, 0.0}) {
    const std::array<double, 3> magnetic_field{{1.0, tangential_b, 0.0}};
    const auto state_int = make_state_at_rest(1.0, 1000.0, magnetic_field,
                                              adiabatic_index, num_points);
    const auto state_ext = make_state_at_rest(0.1, 1.0, magnetic_field,
                                              adiabatic_index, num_points);
    for (const auto waves :
         {bc::HllemWaves::All, bc::HllemWaves::ContactSlow,
          bc::HllemWaves::ContactAlfven, bc::HllemWaves::AllWithFast}) {
      const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
      CAPTURE(tangential_b);
      CAPTURE(waves);
      const auto interior = package_interface_state(
          solver, state_int, normal_covector_int, normal_vector_int, lapse,
          shift, *equation_of_state);
      const auto exterior = package_interface_state(
          solver, state_ext, normal_covector_ext, normal_vector_ext, lapse,
          shift, *equation_of_state);

      Scalar<DataVector> correction_tilde_d{num_points, 0.0};
      Scalar<DataVector> correction_tilde_ye{num_points, 0.0};
      Scalar<DataVector> correction_tilde_tau{num_points, 0.0};
      tnsr::i<DataVector, 3> correction_tilde_s{num_points, 0.0};
      tnsr::I<DataVector, 3> correction_tilde_b{num_points, 0.0};
      Scalar<DataVector> correction_tilde_phi{num_points, 0.0};
      solver.dg_boundary_terms(
          make_not_null(&correction_tilde_d),
          make_not_null(&correction_tilde_ye),
          make_not_null(&correction_tilde_tau),
          make_not_null(&correction_tilde_s),
          make_not_null(&correction_tilde_b),
          make_not_null(&correction_tilde_phi), interior.tilde_d,
          interior.tilde_ye, interior.tilde_tau, interior.tilde_s,
          interior.tilde_b, interior.tilde_phi, interior.nf_tilde_d,
          interior.nf_tilde_ye, interior.nf_tilde_tau, interior.nf_tilde_s,
          interior.nf_tilde_b, interior.nf_tilde_phi, interior.largest_outgoing,
          interior.largest_ingoing, interior.fast_outgoing,
          interior.fast_ingoing, interior.interface_unit_normal,
          interior.interface_unit_normal_vector, interior.lapse, interior.shift,
          interior.spatial_metric, interior.rest_mass_density,
          interior.spatial_velocity, interior.pressure, interior.lorentz_factor,
          interior.specific_internal_energy, exterior.tilde_d,
          exterior.tilde_ye, exterior.tilde_tau, exterior.tilde_s,
          exterior.tilde_b, exterior.tilde_phi, exterior.nf_tilde_d,
          exterior.nf_tilde_ye, exterior.nf_tilde_tau, exterior.nf_tilde_s,
          exterior.nf_tilde_b, exterior.nf_tilde_phi, exterior.largest_outgoing,
          exterior.largest_ingoing, exterior.fast_outgoing,
          exterior.fast_ingoing, exterior.interface_unit_normal,
          exterior.interface_unit_normal_vector, exterior.lapse, exterior.shift,
          exterior.spatial_metric, exterior.rest_mass_density,
          exterior.spatial_velocity, exterior.pressure, exterior.lorentz_factor,
          exterior.specific_internal_energy, ::dg::Formulation::StrongInertial,
          *equation_of_state);

      CHECK(std::isfinite(get(correction_tilde_d)[0]));
      CHECK(std::isfinite(get(correction_tilde_tau)[0]));
      CHECK(std::isfinite(get(correction_tilde_phi)[0]));
      for (size_t i = 0; i < 3; ++i) {
        CHECK(std::isfinite(correction_tilde_s.get(i)[0]));
        CHECK(std::isfinite(correction_tilde_b.get(i)[0]));
      }
    }
  }
}

// `Slow` and `Alfven` restore ONE pair each -- and this asserts WHICH pair,
// rather than merely that something changed.
//
// The lever is that the HLLEM anti-diffusion is a SUM over the restored waves,
//
//   G(S) = G_HLL - K * sum_{k in S} delta_k (l_k . dU) r_k ,
//
// with each wave's term depending only on that wave, as long as no two speeds
// coincide (no wave cluster). The wave sets are then
// linearly related, and with restored_wave_indices as claimed --
// Contact = {4}, Slow = {3,5}, Alfven = {2,6}, ContactSlow = {3,4,5},
// ContactAlfven = {2,4,6}, All = {2,3,4,5,6}, None = {} -- the identities
//
//   ContactSlow   = Contact + Slow   - None
//   ContactAlfven = Contact + Alfven - None
//   All           = Contact + Slow   + Alfven - 2 * None
//
// hold component by component to roundoff. They pin the index sets down: give
// `Slow` the Alfven pair, or one slow root and one fast one, or three waves
// instead of two, and the first two identities break immediately.
void test_single_wave_pairs(
    const InterfaceState& state_int, const InterfaceState& state_ext,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const std::array<double, 3>& normal_direction, const std::string& what,
    const bool expect_degenerate_pairs) {
  const size_t num_points = 1;
  CAPTURE(what);
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    normal_covector_int.get(i) =
        DataVector{num_points, gsl::at(normal_direction, i)};
    normal_vector_int.get(i) =
        DataVector{num_points, gsl::at(normal_direction, i)};
    normal_covector_ext.get(i) =
        DataVector{num_points, -gsl::at(normal_direction, i)};
    normal_vector_ext.get(i) =
        DataVector{num_points, -gsl::at(normal_direction, i)};
  }

  const auto run = [&](const bc::HllemWaves waves) {
    const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
    const auto interior = package_interface_state(
        solver, state_int, normal_covector_int, normal_vector_int, lapse, shift,
        equation_of_state);
    const auto exterior = package_interface_state(
        solver, state_ext, normal_covector_ext, normal_vector_ext, lapse, shift,
        equation_of_state);
    Scalar<DataVector> correction_tilde_d{num_points, 0.0};
    Scalar<DataVector> correction_tilde_ye{num_points, 0.0};
    Scalar<DataVector> correction_tilde_tau{num_points, 0.0};
    tnsr::i<DataVector, 3> correction_tilde_s{num_points, 0.0};
    tnsr::I<DataVector, 3> correction_tilde_b{num_points, 0.0};
    Scalar<DataVector> correction_tilde_phi{num_points, 0.0};
    solver.dg_boundary_terms(
        make_not_null(&correction_tilde_d), make_not_null(&correction_tilde_ye),
        make_not_null(&correction_tilde_tau),
        make_not_null(&correction_tilde_s), make_not_null(&correction_tilde_b),
        make_not_null(&correction_tilde_phi), interior.tilde_d,
        interior.tilde_ye, interior.tilde_tau, interior.tilde_s,
        interior.tilde_b, interior.tilde_phi, interior.nf_tilde_d,
        interior.nf_tilde_ye, interior.nf_tilde_tau, interior.nf_tilde_s,
        interior.nf_tilde_b, interior.nf_tilde_phi, interior.largest_outgoing,
        interior.largest_ingoing, interior.fast_outgoing, interior.fast_ingoing,
        interior.interface_unit_normal, interior.interface_unit_normal_vector,
        interior.lapse, interior.shift, interior.spatial_metric,
        interior.rest_mass_density, interior.spatial_velocity,
        interior.pressure, interior.lorentz_factor,
        interior.specific_internal_energy, exterior.tilde_d, exterior.tilde_ye,
        exterior.tilde_tau, exterior.tilde_s, exterior.tilde_b,
        exterior.tilde_phi, exterior.nf_tilde_d, exterior.nf_tilde_ye,
        exterior.nf_tilde_tau, exterior.nf_tilde_s, exterior.nf_tilde_b,
        exterior.nf_tilde_phi, exterior.largest_outgoing,
        exterior.largest_ingoing, exterior.fast_outgoing, exterior.fast_ingoing,
        exterior.interface_unit_normal, exterior.interface_unit_normal_vector,
        exterior.lapse, exterior.shift, exterior.spatial_metric,
        exterior.rest_mass_density, exterior.spatial_velocity,
        exterior.pressure, exterior.lorentz_factor,
        exterior.specific_internal_energy, ::dg::Formulation::StrongInertial,
        equation_of_state);
    return flatten_correction(correction_tilde_d, correction_tilde_ye,
                              correction_tilde_tau, correction_tilde_phi,
                              correction_tilde_s, correction_tilde_b);
  };

  const auto none = run(bc::HllemWaves::None);
  const auto contact = run(bc::HllemWaves::Contact);
  const auto slow = run(bc::HllemWaves::Slow);
  const auto alfven = run(bc::HllemWaves::Alfven);
  const auto contact_slow = run(bc::HllemWaves::ContactSlow);
  const auto contact_alfven = run(bc::HllemWaves::ContactAlfven);
  const auto all = run(bc::HllemWaves::All);

  // The scale every comparison below is measured against: the largest
  // anti-diffusion any wave set applies on this interface. If this were tiny
  // the identities would be trivially satisfied, so it is checked, not assumed.
  double scale = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    scale = std::max(scale, std::abs(gsl::at(all, n) - gsl::at(none, n)));
    scale = std::max(scale, std::abs(gsl::at(none, n)));
  }
  CAPTURE(scale);
  CHECK(scale > 1.0e-8);
  Approx sum_approx = Approx::custom().epsilon(1.0e-11).scale(scale);

  if (expect_degenerate_pairs) {
    // B_n = 0 is Anton et al.'s Type I degeneracy: alfven- = slow- = entropy =
    // slow+ = alfven+. The five fluid waves form ONE cluster, restored as a
    // unit (by the complementary projection, which never uses the cluster's
    // own, singular, analytic eigenvectors) only if the set restores all five.
    // A set that leaves one of them out leaves the cluster on the HLL flux.
    double cluster_deviation = 0.0;
    for (size_t n = 0; n < 10; ++n) {
      CAPTURE(n);
      CHECK(std::isfinite(gsl::at(all, n)));
      CHECK(gsl::at(contact, n) == gsl::at(none, n));
      CHECK(gsl::at(slow, n) == gsl::at(none, n));
      CHECK(gsl::at(alfven, n) == gsl::at(none, n));
      CHECK(gsl::at(contact_slow, n) == gsl::at(none, n));
      CHECK(gsl::at(contact_alfven, n) == gsl::at(none, n));
      cluster_deviation = std::max(
          cluster_deviation, std::abs(gsl::at(all, n) - gsl::at(none, n)));
    }
    CAPTURE(cluster_deviation);
    CHECK(cluster_deviation > 1.0e-3 * scale);
    return;
  }
  double slow_deviation = 0.0;
  double alfven_deviation = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    CAPTURE(n);
    CHECK(std::isfinite(gsl::at(slow, n)));
    CHECK(std::isfinite(gsl::at(alfven, n)));
    CHECK(
        gsl::at(contact_slow, n) ==
        sum_approx(gsl::at(contact, n) + gsl::at(slow, n) - gsl::at(none, n)));
    CHECK(gsl::at(contact_alfven, n) ==
          sum_approx(gsl::at(contact, n) + gsl::at(alfven, n) -
                     gsl::at(none, n)));
    CHECK(gsl::at(all, n) ==
          sum_approx(gsl::at(contact, n) + gsl::at(slow, n) +
                     gsl::at(alfven, n) - 2.0 * gsl::at(none, n)));
    slow_deviation =
        std::max(slow_deviation, std::abs(gsl::at(slow, n) - gsl::at(none, n)));
    alfven_deviation = std::max(
        alfven_deviation, std::abs(gsl::at(alfven, n) - gsl::at(none, n)));
  }
  CAPTURE(slow_deviation);
  CAPTURE(alfven_deviation);

  {
    // The slow pair is live here: `Slow` is not a relabelling of `None`.
    CHECK(slow_deviation > 1.0e-3 * scale);
    CHECK(alfven_deviation > 1.0e-3 * scale);
    // ... and the two pairs are not the same pair under another name.
    double slow_vs_alfven = 0.0;
    for (size_t n = 0; n < 10; ++n) {
      slow_vs_alfven = std::max(
          slow_vs_alfven, std::abs(gsl::at(slow, n) - gsl::at(alfven, n)));
    }
    CAPTURE(slow_vs_alfven);
    CHECK(slow_vs_alfven > 1.0e-3 * scale);
  }
}

// The HLLEM anti-diffusion is built so that a wave sitting exactly at
// lambda = 0 gets the full Einfeldt weight delta = 1 (Mattia & Mignone 2022,
// eq. 61), which exactly cancels the HLL diffusion for a jump lying entirely
// along that wave's eigenvector. An isolated STATIONARY CONTACT is precisely
// that situation: v = 0 with p and B continuous, so the physical fluxes agree
// on the two sides and the whole jump is the entropy mode. HLLEM must then
// return the common physical flux exactly, while HLL smears it. This is the
// property that makes HLLEM competitive with HLLC/HLLD on contact-dominated
// problems, so it is worth pinning down in a unit test.
void test_stationary_contact_is_exact(const double density_ratio,
                                      const bool require_exact) {
  const size_t num_points = 1;
  const double adiabatic_index = 5.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();

  // Density jumps by `density_ratio`; pressure, velocity (zero) and the
  // magnetic field (with a non-zero normal component) are continuous.
  const double pressure = 1.0;
  const std::array<double, 3> magnetic_field{{0.5, 0.3, 0.2}};
  const auto state_int = make_state_at_rest(1.0, pressure, magnetic_field,
                                            adiabatic_index, num_points);
  const auto state_ext = make_state_at_rest(
      density_ratio, pressure, magnetic_field, adiabatic_index, num_points);

  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};

  // Interface normal along x for the interior; the exterior packages its data
  // with the opposite (its own outward) normal.
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_int) = DataVector{num_points, 1.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_int) = DataVector{num_points, 1.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_ext) = DataVector{num_points, -1.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_ext) = DataVector{num_points, -1.0};

  // Restoring the contact must give the exact flux; restoring only the Alfven
  // waves must NOT (the contact jump is then left to the HLL diffusion). That
  // contrast is the point of the test: it shows the cancellation comes from the
  // restored contact eigenvector and not from the test being trivial.
  for (const auto waves :
       {bc::HllemWaves::Contact, bc::HllemWaves::ContactSlow,
        bc::HllemWaves::ContactAlfven, bc::HllemWaves::All}) {
    const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
    const auto interior = package_interface_state(
        solver, state_int, normal_covector_int, normal_vector_int, lapse, shift,
        *equation_of_state);
    const auto exterior = package_interface_state(
        solver, state_ext, normal_covector_ext, normal_vector_ext, lapse, shift,
        *equation_of_state);

    Scalar<DataVector> correction_tilde_d{num_points, 0.0};
    Scalar<DataVector> correction_tilde_ye{num_points, 0.0};
    Scalar<DataVector> correction_tilde_tau{num_points, 0.0};
    tnsr::i<DataVector, 3> correction_tilde_s{num_points, 0.0};
    tnsr::I<DataVector, 3> correction_tilde_b{num_points, 0.0};
    Scalar<DataVector> correction_tilde_phi{num_points, 0.0};

    solver.dg_boundary_terms(
        make_not_null(&correction_tilde_d), make_not_null(&correction_tilde_ye),
        make_not_null(&correction_tilde_tau),
        make_not_null(&correction_tilde_s), make_not_null(&correction_tilde_b),
        make_not_null(&correction_tilde_phi), interior.tilde_d,
        interior.tilde_ye, interior.tilde_tau, interior.tilde_s,
        interior.tilde_b, interior.tilde_phi, interior.nf_tilde_d,
        interior.nf_tilde_ye, interior.nf_tilde_tau, interior.nf_tilde_s,
        interior.nf_tilde_b, interior.nf_tilde_phi, interior.largest_outgoing,
        interior.largest_ingoing, interior.fast_outgoing, interior.fast_ingoing,
        interior.interface_unit_normal, interior.interface_unit_normal_vector,
        interior.lapse, interior.shift, interior.spatial_metric,
        interior.rest_mass_density, interior.spatial_velocity,
        interior.pressure, interior.lorentz_factor,
        interior.specific_internal_energy, exterior.tilde_d, exterior.tilde_ye,
        exterior.tilde_tau, exterior.tilde_s, exterior.tilde_b,
        exterior.tilde_phi, exterior.nf_tilde_d, exterior.nf_tilde_ye,
        exterior.nf_tilde_tau, exterior.nf_tilde_s, exterior.nf_tilde_b,
        exterior.nf_tilde_phi, exterior.largest_outgoing,
        exterior.largest_ingoing, exterior.fast_outgoing, exterior.fast_ingoing,
        exterior.interface_unit_normal, exterior.interface_unit_normal_vector,
        exterior.lapse, exterior.shift, exterior.spatial_metric,
        exterior.rest_mass_density, exterior.spatial_velocity,
        exterior.pressure, exterior.lorentz_factor,
        exterior.specific_internal_energy, ::dg::Formulation::StrongInertial,
        *equation_of_state);

    // The HLL diffusion that must be cancelled: coeff * (u_ext - u_int) in
    // TildeD. If this were tiny the test would pass trivially.
    // In the STRONG formulation the interior flux is already subtracted, so
    // the boundary correction of an exactly-resolved interface is ZERO: the
    // two sides carry the same physical flux (nf_ext = -nf_int) and only the
    // diffusion term survives. HLLEM's anti-diffusion must cancel it.
    const DataVector lambda_max = max(0.0, get(interior.largest_outgoing),
                                      -get(exterior.largest_ingoing));
    const DataVector lambda_min = min(0.0, get(interior.largest_ingoing),
                                      -get(exterior.largest_outgoing));
    const DataVector hll_diffusion_tilde_d =
        lambda_max * lambda_min / (lambda_max - lambda_min) *
        (get(exterior.tilde_d) - get(interior.tilde_d));
    // Residuals relative to the HLL diffusion this interface would otherwise
    // suffer: 0 means the contact is preserved exactly, 1 means no better than
    // HLL. TildeTau is normalized the same way even though its own HLL
    // diffusion vanishes here (the state has Delta(TildeTau) = 0 exactly), so a
    // non-zero TildeTau residual is anti-diffusion LEAKING out of the density
    // jump into the energy -- an error plain HLL does not make.
    const double scale = fabs(hll_diffusion_tilde_d[0]);
    const double residual_tilde_d = fabs(get(correction_tilde_d)[0]) / scale;
    const double residual_tilde_tau =
        fabs(get(correction_tilde_tau)[0]) / scale;
    CAPTURE(waves);
    CAPTURE(density_ratio);
    CAPTURE(scale);
    CAPTURE(residual_tilde_d);
    CAPTURE(residual_tilde_tau);
    // Guard against a trivially-passing test: plain HLL really does smear this
    // interface by an O(1) amount.
    CHECK(scale >
          0.1 * fabs(get(exterior.tilde_d)[0] - get(interior.tilde_d)[0]));
    if (require_exact) {
      CHECK(residual_tilde_d < 1.0e-10);
      CHECK(residual_tilde_tau < 1.0e-10);
    }
  }
}

// The outer MHD bounds must be built from the two sides' OWN fast
// magnetosonic speeds, not from the averaged interface state alone. An average
// is an interior point of the two states, so it can sit INSIDE the true signal
// range -- the one thing the HLL construction requires its bounds not to do --
// and umbrella G's derivation shows no state function admits an unmargined
// average-state estimate at all. This checks the half of that which is
// checkable at a single interface: each side packages ITS OWN fast speeds, so
// `dg_boundary_terms` has something two-sided to take a min/max over.
void test_fast_speeds_are_packaged_per_side() {
  const size_t num_points = 1;
  const double adiabatic_index = 5.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector) = DataVector{num_points, 1.0};
  auto normal_vector = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector) = DataVector{num_points, 1.0};

  // A dense (slow) side and a light (fast) side at the same pressure and
  // velocity: the two fast speeds differ by O(1), which is the configuration in
  // which a single averaged-state estimate cannot bound both.
  const std::array<double, 3> magnetic_field{{0.5, 0.3, 0.2}};
  const std::array<double, 3> velocity{{0.2, 0.0, 0.0}};
  const auto state_dense = make_state(10.0, 1.0, velocity, magnetic_field,
                                      adiabatic_index, num_points);
  const auto state_light = make_state(0.1, 1.0, velocity, magnetic_field,
                                      adiabatic_index, num_points);

  const bc::Hllem solver{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8};
  const auto dense =
      package_interface_state(solver, state_dense, normal_covector,
                              normal_vector, lapse, shift, *equation_of_state);
  const auto light =
      package_interface_state(solver, state_light, normal_covector,
                              normal_vector, lapse, shift, *equation_of_state);

  // That side's own fast speeds, computed here rather than read from the
  // solver: {ingoing, outgoing}.
  const auto own_fast_speeds = [&](const InterfaceState& state) {
    tnsr::ii<DataVector, 3> flat_metric{num_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      flat_metric.get(i, i) = DataVector{num_points, 1.0};
    }
    const Scalar<DataVector> specific_enthalpy =
        hydro::relativistic_specific_enthalpy(state.rest_mass_density,
                                              state.specific_internal_energy,
                                              state.pressure);
    std::array<DataVector, 9> speeds{};
    grmhd::ValenciaDivClean::characteristic_speeds_approximate_mhd(
        make_not_null(&speeds), state.rest_mass_density,
        state.electron_fraction, state.specific_internal_energy,
        specific_enthalpy, state.spatial_velocity, state.lorentz_factor,
        state.magnetic_field, lapse, shift, flat_metric, normal_covector,
        *equation_of_state);
    return std::array<double, 2>{{speeds[1][0], speeds[7][0]}};
  };
  const auto fast_dense = own_fast_speeds(state_dense);
  const auto fast_light = own_fast_speeds(state_light);

  CHECK(get(dense.fast_ingoing)[0] == approx(fast_dense[0]));
  CHECK(get(dense.fast_outgoing)[0] == approx(fast_dense[1]));
  CHECK(get(light.fast_ingoing)[0] == approx(fast_light[0]));
  CHECK(get(light.fast_outgoing)[0] == approx(fast_light[1]));

  // The two sides really do disagree, so a bound that ignores one of them is
  // not a bound; without this the checks above could pass trivially.
  CHECK(fast_light[1] - fast_dense[1] > 0.1);
  CHECK(fast_dense[0] - fast_light[0] > 0.1);

  // And these are the MHD speeds, not the +/-c divergence-cleaning ones the
  // Largest tags carry.
  CHECK(get(dense.fast_outgoing)[0] < get(dense.largest_outgoing)[0]);
  CHECK(get(dense.fast_ingoing)[0] > get(dense.largest_ingoing)[0]);
}

// `Hllem` with `WavesToRestore: None` is HLLEM with every Einfeldt coefficient
// delta_k set to zero, and that is identically the HLL flux: an algebraic
// identity in all nine components, for an arbitrary invertible eigenvector
// matrix R and arbitrary lambda_-, lambda_+, U and F, with no state, no
// eigensystem and no equation of state entering it. `None` therefore doubles
// as a consistency check on the anti-diffusion -- if the solver does not reduce
// to `Hll`, the HLLEM implementation is wrong, and THAT is the finding.
//
// The reduction is close but NOT bitwise, and the one permitted difference is
// known in advance: `Hll` builds its outer MHD bounds two-sidedly from the two
// sides' own fast speeds, while `Hllem` uses the three-sided envelope that also
// carries the averaged interface state's fast speed. The envelope can only
// widen the fan, so HLLEM-None is slightly MORE dissipative than `Hll`, never
// less.
//
// So this test does not compare against a tolerance pulled out of the air. It
// reconstructs BOTH bound sets here and predicts the correction exactly:
//   * the prediction with the NARROW (two-sided) bounds must reproduce `Hll`,
//     which is what validates the reference implementation below, and
//   * the prediction with the WIDE (three-sided) bounds must reproduce
//     `Hllem`-`None`.
// Anything the envelope difference does not account for -- of either sign --
// fails. The dissipation coefficient is checked to have moved in the
// more-dissipative direction, and every other wave set is checked to deviate
// from `Hll` by orders of magnitude more than `None` does, so the test would
// fail if any wave were left restored.
void test_no_restored_waves_reduces_to_hll(
    const InterfaceState& state_int, const InterfaceState& state_ext,
    const double adiabatic_index,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state) {
  const size_t num_points = 1;
  // The two implementations differ only in the order of a couple of
  // floating-point operations (`* (1/dl)` against `/ dl`), so roundoff is
  // the only slack the identity checks below need.
  Approx local_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_int) = DataVector{num_points, 1.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_int) = DataVector{num_points, 1.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_ext) = DataVector{num_points, -1.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_ext) = DataVector{num_points, -1.0};

  const bc::Hll hll_solver{1.0e-30, 1.0e-8};
  const bc::Hllem hllem_none{bc::HllemWaves::None, 1.0e-10, 1.0e-30, 1.0e-8};

  const auto hllem_int = package_interface_state(
      hllem_none, state_int, normal_covector_int, normal_vector_int, lapse,
      shift, equation_of_state);
  const auto hllem_ext = package_interface_state(
      hllem_none, state_ext, normal_covector_ext, normal_vector_ext, lapse,
      shift, equation_of_state);
  const auto hll_int = package_interface_state_hll(
      hll_solver, state_int, normal_covector_int, normal_vector_int, lapse,
      shift, equation_of_state);
  const auto hll_ext = package_interface_state_hll(
      hll_solver, state_ext, normal_covector_ext, normal_vector_ext, lapse,
      shift, equation_of_state);

  // Premise 1: the two solvers package the SAME data, so the comparison below
  // is of the two flux formulas and nothing else. (If the packaged speeds
  // differed, an agreement -- or a disagreement -- would say nothing about the
  // anti-diffusion.)
  CHECK(get(hllem_int.largest_outgoing)[0] ==
        approx(get(hll_int.largest_outgoing)[0]));
  CHECK(get(hllem_int.largest_ingoing)[0] ==
        approx(get(hll_int.largest_ingoing)[0]));
  CHECK(get(hllem_int.fast_outgoing)[0] ==
        approx(get(hll_int.fast_outgoing)[0]));
  CHECK(get(hllem_int.fast_ingoing)[0] == approx(get(hll_int.fast_ingoing)[0]));
  CHECK(get(hllem_ext.fast_outgoing)[0] ==
        approx(get(hll_ext.fast_outgoing)[0]));
  CHECK(get(hllem_ext.fast_ingoing)[0] == approx(get(hll_ext.fast_ingoing)[0]));

  // The solvers' own bounds, rebuilt here.
  // Narrow (what `Hll` uses): the two sides' own fast speeds.
  const double fast_max_narrow = std::max(
      {0.0, get(hllem_int.fast_outgoing)[0], -get(hllem_ext.fast_ingoing)[0]});
  const double fast_min_narrow = std::min(
      {0.0, get(hllem_int.fast_ingoing)[0], -get(hllem_ext.fast_outgoing)[0]});
  const double light_max = std::max({0.0, get(hllem_int.largest_outgoing)[0],
                                     -get(hllem_ext.largest_ingoing)[0]});
  const double light_min = std::min({0.0, get(hllem_int.largest_ingoing)[0],
                                     -get(hllem_ext.largest_outgoing)[0]});

  // Wide (what `Hllem` uses): the same envelope plus the averaged interface
  // state's own fast speeds. The averaged state is rebuilt exactly as
  // `Hllem::dg_boundary_terms` builds it -- rho and p averaged, eps taken from
  // the equation of state at (rho_avg, p_avg), which for this ideal fluid is
  // the closed form below (the solver's secant is exact in one step there).
  const double rho_avg = 0.5 * (get(state_int.rest_mass_density)[0] +
                                get(state_ext.rest_mass_density)[0]);
  const double p_avg =
      0.5 * (get(state_int.pressure)[0] + get(state_ext.pressure)[0]);
  const double eps_avg = p_avg / ((adiabatic_index - 1.0) * rho_avg);
  const Scalar<DataVector> rho_avg_dv{num_points, rho_avg};
  const Scalar<DataVector> eps_avg_dv{num_points, eps_avg};
  const Scalar<DataVector> ye_avg_dv{
      num_points, 0.5 * (get(state_int.electron_fraction)[0] +
                         get(state_ext.electron_fraction)[0])};
  tnsr::I<DataVector, 3> v_avg{num_points, 0.0};
  tnsr::I<DataVector, 3> b_avg{num_points, 0.0};
  double v_sq_avg = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    v_avg.get(i) =
        DataVector{num_points, 0.5 * (state_int.spatial_velocity.get(i)[0] +
                                      state_ext.spatial_velocity.get(i)[0])};
    // B = TildeB in flat space, and `Hllem` averages TildeB.
    b_avg.get(i) = DataVector{num_points, 0.5 * (state_int.tilde_b.get(i)[0] +
                                                 state_ext.tilde_b.get(i)[0])};
    v_sq_avg += v_avg.get(i)[0] * v_avg.get(i)[0];
  }
  const Scalar<DataVector> w_avg{num_points, 1.0 / sqrt(1.0 - v_sq_avg)};
  const Scalar<DataVector> enthalpy_avg = hydro::relativistic_specific_enthalpy(
      rho_avg_dv, eps_avg_dv,
      equation_of_state.pressure_from_density_and_energy(rho_avg_dv, eps_avg_dv,
                                                         ye_avg_dv));
  tnsr::ii<DataVector, 3> flat_metric{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    flat_metric.get(i, i) = DataVector{num_points, 1.0};
  }
  tnsr::i<DataVector, 9> speeds_avg{num_points, 0.0};
  grmhd::ValenciaDivClean::characteristic_speeds_mhd(
      make_not_null(&speeds_avg), v_avg, b_avg, rho_avg_dv, eps_avg_dv, w_avg,
      enthalpy_avg, flat_metric, hllem_int.interface_unit_normal,
      equation_of_state);
  const double fast_max_wide = std::max(fast_max_narrow, speeds_avg.get(7)[0]);
  const double fast_min_wide = std::min(fast_min_narrow, speeds_avg.get(1)[0]);

  // The envelope only ever widens the fan, hence only ever adds dissipation:
  // the HLL diffusion coefficient -l_max l_min / (l_max - l_min) must not go
  // DOWN. A `None` that were less dissipative than `Hll` would be a bug.
  const auto dissipation_coefficient = [](const double l_max,
                                          const double l_min) {
    return -l_max * l_min / std::max(l_max - l_min, 1.0e-30);
  };
  CHECK(fast_max_wide >= fast_max_narrow);
  CHECK(fast_min_wide <= fast_min_narrow);
  CHECK(dissipation_coefficient(fast_max_wide, fast_min_wide) >=
        dissipation_coefficient(fast_max_narrow, fast_min_narrow) - 1.0e-15);

  // Reference HLL flux (strong formulation) for one component, given bounds.
  const auto hll_component = [](const double l_max, const double l_min,
                                const double u_int, const double nf_int,
                                const double u_ext, const double nf_ext) {
    const double dl = std::max(l_max - l_min, 1.0e-30);
    return (l_min * (nf_int + nf_ext) + l_max * l_min * (u_ext - u_int)) / dl;
  };
  // The whole boundary correction, flattened: d, ye, tau, phi, s_i, b_i. The
  // GLM subsystem (Phi and the NORMAL magnetic field) rides the light bounds;
  // the MHD variables (D, Ye, Tau, S and the TANGENTIAL magnetic field) ride
  // the fast bounds. Both solvers do this; only the fast bounds differ.
  const auto reference_correction = [&](const double fast_max,
                                        const double fast_min) {
    std::array<double, 10> correction{};
    correction[0] =
        hll_component(fast_max, fast_min, get(hllem_int.tilde_d)[0],
                      get(hllem_int.nf_tilde_d)[0], get(hllem_ext.tilde_d)[0],
                      get(hllem_ext.nf_tilde_d)[0]);
    correction[1] =
        hll_component(fast_max, fast_min, get(hllem_int.tilde_ye)[0],
                      get(hllem_int.nf_tilde_ye)[0], get(hllem_ext.tilde_ye)[0],
                      get(hllem_ext.nf_tilde_ye)[0]);
    correction[2] = hll_component(
        fast_max, fast_min, get(hllem_int.tilde_tau)[0],
        get(hllem_int.nf_tilde_tau)[0], get(hllem_ext.tilde_tau)[0],
        get(hllem_ext.nf_tilde_tau)[0]);
    correction[3] = hll_component(
        light_max, light_min, get(hllem_int.tilde_phi)[0],
        get(hllem_int.nf_tilde_phi)[0], get(hllem_ext.tilde_phi)[0],
        get(hllem_ext.nf_tilde_phi)[0]);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(correction, 4 + i) = hll_component(
          fast_max, fast_min, hllem_int.tilde_s.get(i)[0],
          hllem_int.nf_tilde_s.get(i)[0], hllem_ext.tilde_s.get(i)[0],
          hllem_ext.nf_tilde_s.get(i)[0]);
    }
    double bn_int = 0.0;
    double bn_ext = 0.0;
    double nfbn_int = 0.0;
    double nfbn_ext = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      const double n_i = hllem_int.interface_unit_normal.get(i)[0];
      bn_int += hllem_int.tilde_b.get(i)[0] * n_i;
      bn_ext += hllem_ext.tilde_b.get(i)[0] * n_i;
      nfbn_int += hllem_int.nf_tilde_b.get(i)[0] * n_i;
      nfbn_ext += hllem_ext.nf_tilde_b.get(i)[0] * n_i;
    }
    const double g_bn =
        hll_component(light_max, light_min, bn_int, nfbn_int, bn_ext, nfbn_ext);
    for (size_t i = 0; i < 3; ++i) {
      const double n_i = hllem_int.interface_unit_normal.get(i)[0];
      const double g_bt = hll_component(
          fast_max, fast_min, hllem_int.tilde_b.get(i)[0] - bn_int * n_i,
          hllem_int.nf_tilde_b.get(i)[0] - nfbn_int * n_i,
          hllem_ext.tilde_b.get(i)[0] - bn_ext * n_i,
          hllem_ext.nf_tilde_b.get(i)[0] - nfbn_ext * n_i);
      gsl::at(correction, 7 + i) = g_bn * n_i + g_bt;
    }
    return correction;
  };
  const std::array<double, 10> predicted_hll =
      reference_correction(fast_max_narrow, fast_min_narrow);
  // `Hllem` takes `Hll`'s bounds, so `None` is predicted by the same narrow
  // fan (the wide envelope above is what it used before; kept to show the
  // difference it made).
  const std::array<double, 10> predicted_none =
      reference_correction(fast_max_narrow, fast_min_narrow);

  // Run the two solvers on the same packaged data.
  const auto run_hll = [&]() {
    Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
        c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
    tnsr::i<DataVector, 3> c_s{num_points, 0.0};
    tnsr::I<DataVector, 3> c_b{num_points, 0.0};
    bc::Hll::dg_boundary_terms(
        make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
        make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
        hll_int.tilde_d, hll_int.tilde_ye, hll_int.tilde_tau, hll_int.tilde_s,
        hll_int.tilde_b, hll_int.tilde_phi, hll_int.nf_tilde_d,
        hll_int.nf_tilde_ye, hll_int.nf_tilde_tau, hll_int.nf_tilde_s,
        hll_int.nf_tilde_b, hll_int.nf_tilde_phi, hll_int.largest_outgoing,
        hll_int.largest_ingoing, hll_int.fast_outgoing, hll_int.fast_ingoing,
        hll_int.interface_unit_normal, hll_int.interface_unit_normal_vector,
        hll_ext.tilde_d, hll_ext.tilde_ye, hll_ext.tilde_tau, hll_ext.tilde_s,
        hll_ext.tilde_b, hll_ext.tilde_phi, hll_ext.nf_tilde_d,
        hll_ext.nf_tilde_ye, hll_ext.nf_tilde_tau, hll_ext.nf_tilde_s,
        hll_ext.nf_tilde_b, hll_ext.nf_tilde_phi, hll_ext.largest_outgoing,
        hll_ext.largest_ingoing, hll_ext.fast_outgoing, hll_ext.fast_ingoing,
        hll_ext.interface_unit_normal, hll_ext.interface_unit_normal_vector,
        ::dg::Formulation::StrongInertial);
    return flatten_correction(c_d, c_ye, c_tau, c_phi, c_s, c_b);
  };
  const auto run_hllem = [&](const bc::HllemWaves waves) {
    const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
    Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
        c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
    tnsr::i<DataVector, 3> c_s{num_points, 0.0};
    tnsr::I<DataVector, 3> c_b{num_points, 0.0};
    solver.dg_boundary_terms(
        make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
        make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
        hllem_int.tilde_d, hllem_int.tilde_ye, hllem_int.tilde_tau,
        hllem_int.tilde_s, hllem_int.tilde_b, hllem_int.tilde_phi,
        hllem_int.nf_tilde_d, hllem_int.nf_tilde_ye, hllem_int.nf_tilde_tau,
        hllem_int.nf_tilde_s, hllem_int.nf_tilde_b, hllem_int.nf_tilde_phi,
        hllem_int.largest_outgoing, hllem_int.largest_ingoing,
        hllem_int.fast_outgoing, hllem_int.fast_ingoing,
        hllem_int.interface_unit_normal, hllem_int.interface_unit_normal_vector,
        hllem_int.lapse, hllem_int.shift, hllem_int.spatial_metric,
        hllem_int.rest_mass_density, hllem_int.spatial_velocity,
        hllem_int.pressure, hllem_int.lorentz_factor,
        hllem_int.specific_internal_energy, hllem_ext.tilde_d,
        hllem_ext.tilde_ye, hllem_ext.tilde_tau, hllem_ext.tilde_s,
        hllem_ext.tilde_b, hllem_ext.tilde_phi, hllem_ext.nf_tilde_d,
        hllem_ext.nf_tilde_ye, hllem_ext.nf_tilde_tau, hllem_ext.nf_tilde_s,
        hllem_ext.nf_tilde_b, hllem_ext.nf_tilde_phi,
        hllem_ext.largest_outgoing, hllem_ext.largest_ingoing,
        hllem_ext.fast_outgoing, hllem_ext.fast_ingoing,
        hllem_ext.interface_unit_normal, hllem_ext.interface_unit_normal_vector,
        hllem_ext.lapse, hllem_ext.shift, hllem_ext.spatial_metric,
        hllem_ext.rest_mass_density, hllem_ext.spatial_velocity,
        hllem_ext.pressure, hllem_ext.lorentz_factor,
        hllem_ext.specific_internal_energy, ::dg::Formulation::StrongInertial,
        equation_of_state);
    return flatten_correction(c_d, c_ye, c_tau, c_phi, c_s, c_b);
  };

  const std::array<double, 10> hll_correction = run_hll();
  const std::array<double, 10> none_correction =
      run_hllem(bc::HllemWaves::None);

  // The scale every deviation is measured against: the HLL diffusion this
  // interface actually suffers. If it were tiny the test would pass trivially.
  double scale = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    scale = std::max(scale, std::abs(gsl::at(hll_correction, n)));
  }
  CAPTURE(scale);
  CHECK(scale > 1.0e-3);

  // The reference implementation above reproduces `Hll` exactly, which is what
  // licenses using it to predict `Hllem`-`None`.
  for (size_t n = 0; n < 10; ++n) {
    CAPTURE(n);
    CHECK(gsl::at(hll_correction, n) ==
          local_approx(gsl::at(predicted_hll, n)));
  }
  // And `Hllem`-`None` is that same HLL flux, with the same bounds -- no
  // anti-diffusion anywhere in it.
  double none_deviation = 0.0;
  double envelope_difference = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    CAPTURE(n);
    CHECK(gsl::at(none_correction, n) ==
          local_approx(gsl::at(predicted_none, n)));
    none_deviation = std::max(
        none_deviation,
        std::abs(gsl::at(none_correction, n) - gsl::at(hll_correction, n)));
    envelope_difference = std::max(
        envelope_difference,
        std::abs(gsl::at(predicted_none, n) - gsl::at(predicted_hll, n)));
  }
  CAPTURE(fast_max_narrow);
  CAPTURE(fast_max_wide);
  CAPTURE(fast_min_narrow);
  CAPTURE(fast_min_wide);
  CAPTURE(none_deviation);
  CAPTURE(envelope_difference);
  // Nothing beyond the envelope difference, in either direction.
  CHECK(none_deviation <= envelope_difference + 1.0e-12 * scale);
  // Reported rather than just asserted: this is the measurement that says HOW
  // far HLLEM-None is from HLL on this interface, and how much of that the
  // three-sided envelope accounts for.
  Parallel::printf(
      "  HLLEM(None) vs HLL: max deviation %.3e, envelope difference %.3e, "
      "HLL diffusion scale %.3e\n",
      none_deviation, envelope_difference, scale);

  // DISCRIMINATION. A test that would also pass with the waves still switched
  // on is worthless, so check that every other wave set moves the flux by
  // orders of magnitude more than the envelope does. If `None` accidentally
  // left a wave restored, or if the empty-list path were not reached, this is
  // the check that fails.
  for (const auto waves :
       {bc::HllemWaves::Contact, bc::HllemWaves::ContactAlfven,
        bc::HllemWaves::ContactSlow, bc::HllemWaves::All,
        bc::HllemWaves::AllWithFast}) {
    const std::array<double, 10> restored = run_hllem(waves);
    double deviation = 0.0;
    for (size_t n = 0; n < 10; ++n) {
      deviation = std::max(deviation, std::abs(gsl::at(restored, n) -
                                               gsl::at(hll_correction, n)));
    }
    CAPTURE(waves);
    CAPTURE(deviation);
    CHECK(deviation > 1.0e-3 * scale);
    CHECK(deviation > 100.0 * none_deviation);
  }
}

std::array<double, 10> hllem_correction(
    const bc::Hllem& solver, const InterfaceState& state_int,
    const InterfaceState& state_ext,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const std::array<double, 3>& normal_direction,
    const size_t num_points = 1) {
  const Scalar<DataVector> lapse{num_points, 1.0};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    normal_covector_int.get(i) =
        DataVector{num_points, gsl::at(normal_direction, i)};
    normal_vector_int.get(i) =
        DataVector{num_points, gsl::at(normal_direction, i)};
    normal_covector_ext.get(i) =
        DataVector{num_points, -gsl::at(normal_direction, i)};
    normal_vector_ext.get(i) =
        DataVector{num_points, -gsl::at(normal_direction, i)};
  }
  const auto interior = package_interface_state(
      solver, state_int, normal_covector_int, normal_vector_int, lapse, shift,
      equation_of_state);
  const auto exterior = package_interface_state(
      solver, state_ext, normal_covector_ext, normal_vector_ext, lapse, shift,
      equation_of_state);
  Scalar<DataVector> c_d{num_points, 0.0};
  Scalar<DataVector> c_ye{num_points, 0.0};
  Scalar<DataVector> c_tau{num_points, 0.0};
  tnsr::i<DataVector, 3> c_s{num_points, 0.0};
  tnsr::I<DataVector, 3> c_b{num_points, 0.0};
  Scalar<DataVector> c_phi{num_points, 0.0};
  solver.dg_boundary_terms(
      make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
      make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
      interior.tilde_d, interior.tilde_ye, interior.tilde_tau, interior.tilde_s,
      interior.tilde_b, interior.tilde_phi, interior.nf_tilde_d,
      interior.nf_tilde_ye, interior.nf_tilde_tau, interior.nf_tilde_s,
      interior.nf_tilde_b, interior.nf_tilde_phi, interior.largest_outgoing,
      interior.largest_ingoing, interior.fast_outgoing, interior.fast_ingoing,
      interior.interface_unit_normal, interior.interface_unit_normal_vector,
      interior.lapse, interior.shift, interior.spatial_metric,
      interior.rest_mass_density, interior.spatial_velocity, interior.pressure,
      interior.lorentz_factor, interior.specific_internal_energy,
      exterior.tilde_d, exterior.tilde_ye, exterior.tilde_tau, exterior.tilde_s,
      exterior.tilde_b, exterior.tilde_phi, exterior.nf_tilde_d,
      exterior.nf_tilde_ye, exterior.nf_tilde_tau, exterior.nf_tilde_s,
      exterior.nf_tilde_b, exterior.nf_tilde_phi, exterior.largest_outgoing,
      exterior.largest_ingoing, exterior.fast_outgoing, exterior.fast_ingoing,
      exterior.interface_unit_normal, exterior.interface_unit_normal_vector,
      exterior.lapse, exterior.shift, exterior.spatial_metric,
      exterior.rest_mass_density, exterior.spatial_velocity, exterior.pressure,
      exterior.lorentz_factor, exterior.specific_internal_energy,
      ::dg::Formulation::StrongInertial, equation_of_state);
  return flatten_correction(c_d, c_ye, c_tau, c_phi, c_s, c_b);
}

// The HLLEM correction minus the HLL one, built here from the numerical
// eigensystem of the flux Jacobian at the averaged state
// (`numerical_characteristics`), which has a valid basis inside a degenerate
// cluster:
//   -K sum_{k restored} delta(lambda_k) r_k (l_k.dU) / (l_k.r_k).
// For one face point on a flat background with the normal along x and an ideal
// fluid. The slots are those of `flatten_correction`.
std::array<double, 10> reference_anti_diffusion(
    const std::vector<size_t>& restored_waves, const InterfaceState& state_int,
    const InterfaceState& state_ext,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const Scalar<DataVector> lapse{size_t{1}, 1.0};
  const tnsr::I<DataVector, 3> shift{size_t{1}, 0.0};
  tnsr::i<DataVector, 3> normal{size_t{1}, 0.0};
  tnsr::I<DataVector, 3> normal_vector{size_t{1}, 0.0};
  get<0>(normal) = 1.0;
  get<0>(normal_vector) = 1.0;
  tnsr::i<DataVector, 3> minus_normal{size_t{1}, 0.0};
  tnsr::I<DataVector, 3> minus_normal_vector{size_t{1}, 0.0};
  get<0>(minus_normal) = -1.0;
  get<0>(minus_normal_vector) = -1.0;
  const bc::Hllem solver{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8};
  const auto interior =
      package_interface_state(solver, state_int, normal, normal_vector, lapse,
                              shift, equation_of_state);
  const auto exterior = package_interface_state(solver, state_ext, minus_normal,
                                                minus_normal_vector, lapse,
                                                shift, equation_of_state);
  // the bounds of the fan and the coefficient K
  const double lambda_r = std::max(
      {0.0, get(interior.fast_outgoing)[0], -get(exterior.fast_ingoing)[0]});
  const double lambda_l = std::min(
      {0.0, get(interior.fast_ingoing)[0], -get(exterior.fast_outgoing)[0]});
  const double coefficient = lambda_r * lambda_l / (lambda_r - lambda_l);
  // the averaged state: rho, p, v and B are averaged, eps follows from the
  // equation of state
  const Scalar<DataVector> rho{0.5 * (get(state_int.rest_mass_density) +
                                      get(state_ext.rest_mass_density))};
  const Scalar<DataVector> pressure{
      0.5 * (get(state_int.pressure) + get(state_ext.pressure))};
  const Scalar<DataVector> eps{get(pressure) /
                               ((adiabatic_index - 1.0) * get(rho))};
  const Scalar<DataVector> electron_fraction{size_t{1}, 0.5};
  tnsr::I<DataVector, 3> velocity{size_t{1}};
  tnsr::I<DataVector, 3> magnetic_field{size_t{1}};
  DataVector velocity_squared{size_t{1}, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    velocity.get(i) = 0.5 * (state_int.spatial_velocity.get(i) +
                             state_ext.spatial_velocity.get(i));
    magnetic_field.get(i) = 0.5 * (state_int.magnetic_field.get(i) +
                                   state_ext.magnetic_field.get(i));
    velocity_squared += square(velocity.get(i));
  }
  const Scalar<DataVector> lorentz_factor{1.0 / sqrt(1.0 - velocity_squared)};
  const Scalar<DataVector> enthalpy{1.0 + get(eps) + get(pressure) / get(rho)};
  const auto spatial_metric = flat_spatial_metric(1);
  tnsr::II<DataVector, 3> inv_spatial_metric{size_t{1}, 0.0};
  for (size_t d = 0; d < 3; ++d) {
    inv_spatial_metric.get(d, d) = 1.0;
  }
  tnsr::i<DataVector, 9> speeds{size_t{1}};
  tnsr::ij<DataVector, 9> right{size_t{1}};
  tnsr::IJ<DataVector, 9> left{size_t{1}};
  grmhd::ValenciaDivClean::numerical_characteristics(
      make_not_null(&speeds), make_not_null(&right), make_not_null(&left),
      velocity, magnetic_field, rho, eps, electron_fraction, lorentz_factor,
      enthalpy, spatial_metric, inv_spatial_metric, normal, equation_of_state);
  // the jump in the eigenvector order [S_i, B^i, D, tau, phi]
  std::array<double, 9> delta_u{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(delta_u, i) =
        state_ext.tilde_s.get(i)[0] - state_int.tilde_s.get(i)[0];
    gsl::at(delta_u, 3 + i) =
        state_ext.tilde_b.get(i)[0] - state_int.tilde_b.get(i)[0];
  }
  delta_u[6] = get(state_ext.tilde_d)[0] - get(state_int.tilde_d)[0];
  delta_u[7] = get(state_ext.tilde_tau)[0] - get(state_int.tilde_tau)[0];
  delta_u[8] = get(state_ext.tilde_phi)[0] - get(state_int.tilde_phi)[0];
  std::array<double, 9> restored_jump{};
  for (const size_t k : restored_waves) {
    const double lambda = speeds.get(k)[0];
    const double delta =
        lambda < 0.0 ? 1.0 - lambda / lambda_l : 1.0 - lambda / lambda_r;
    double l_dot_du = 0.0;
    double l_dot_r = 0.0;
    for (size_t n = 0; n < 9; ++n) {
      l_dot_du += left.get(k, n)[0] * gsl::at(delta_u, n);
      l_dot_r += left.get(k, n)[0] * right.get(k, n)[0];
    }
    for (size_t n = 0; n < 9; ++n) {
      gsl::at(restored_jump, n) +=
          delta * right.get(k, n)[0] * l_dot_du / l_dot_r;
    }
  }
  std::array<double, 10> result{};
  result[0] = -coefficient * restored_jump[6];
  result[2] = -coefficient * restored_jump[7];
  result[3] = -coefficient * restored_jump[8];
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, 4 + i) = -coefficient * gsl::at(restored_jump, i);
    gsl::at(result, 7 + i) = -coefficient * gsl::at(restored_jump, 3 + i);
  }
  return result;
}

// Checks the HLLEM correction of `waves` against `reference_anti_diffusion`
// with the given restored waves.
void check_against_numerical_eigensystem(
    const bc::HllemWaves waves, const std::vector<size_t>& restored_waves,
    const InterfaceState& state_int, const InterfaceState& state_ext,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index, const double tolerance) {
  CAPTURE(waves);
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const auto none = hllem_correction(
      bc::Hllem{bc::HllemWaves::None, 1.0e-10, 1.0e-30, 1.0e-8}, state_int,
      state_ext, equation_of_state, normal);
  const auto hllem =
      hllem_correction(bc::Hllem{waves, 1.0e-10, 1.0e-30, 1.0e-8}, state_int,
                       state_ext, equation_of_state, normal);
  const auto reference = reference_anti_diffusion(
      restored_waves, state_int, state_ext, equation_of_state, adiabatic_index);
  double scale = 0.0;
  double restored = 0.0;
  double difference = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    CHECK(std::isfinite(gsl::at(hllem, n)));
    scale = std::max(scale, std::abs(gsl::at(none, n)));
    restored =
        std::max(restored, std::abs(gsl::at(hllem, n) - gsl::at(none, n)));
    difference = std::max(
        difference,
        std::abs(gsl::at(hllem, n) - gsl::at(none, n) - gsl::at(reference, n)));
  }
  CAPTURE(scale);
  CAPTURE(restored);
  CAPTURE(difference);
  // the interface restores something, so the agreement discriminates
  CHECK(restored > 1.0e-3 * scale);
  CHECK(difference < tolerance * scale);
}

// On a generic interface the eigenvalues are simple and every restored wave
// uses its own analytic eigenvectors.
void test_no_cluster_matches_numerical_eigensystem(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const auto state_int = make_state(1.0, 1.0, {{0.2, -0.3, 0.1}},
                                    {{0.5, 0.3, 0.2}}, adiabatic_index, 1);
  const auto state_ext = make_state(4.0, 0.2, {{-0.1, 0.25, -0.4}},
                                    {{0.3, -0.2, 0.4}}, adiabatic_index, 1);
  check_against_numerical_eigensystem(bc::HllemWaves::All, {2, 3, 4, 5, 6},
                                      state_int, state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-9);
  check_against_numerical_eigensystem(bc::HllemWaves::ContactSlow, {3, 4, 5},
                                      state_int, state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-9);
  check_against_numerical_eigensystem(bc::HllemWaves::ContactAlfven, {2, 4, 6},
                                      state_int, state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-9);
  check_against_numerical_eigensystem(bc::HllemWaves::Contact, {4}, state_int,
                                      state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-9);
}

// One cluster on the face: the averaged normal field is zero, so the Alfven,
// slow and entropy waves share one speed, and dU_{C_1} = dU_deg (paper
// App. C, Eq. C20).
void test_one_cluster_matches_numerical_eigensystem(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const auto state_int = make_state(1.0, 1.0, {{0.1, 0.2, -0.3}},
                                    {{0.05, 0.4, 0.2}}, adiabatic_index, 1);
  const auto state_ext = make_state(4.0, 0.2, {{-0.1, -0.1, 0.25}},
                                    {{-0.05, 0.3, -0.2}}, adiabatic_index, 1);
  check_against_numerical_eigensystem(bc::HllemWaves::All, {2, 3, 4, 5, 6},
                                      state_int, state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-12);
}

// Two clusters on the face: the averaged field and velocity are along the
// normal, with the Alfven speed below the sound speed, so the slow and Alfven
// waves coincide on each side of the entropy wave, at v_n -+ the Alfven speed.
// With normal_velocity = 0 the cluster speeds have opposite signs (paper
// App. C, Eqs. C21 and C22); with 0.5 both are positive (Eq. C23). A wave set
// without the Alfven or the slow waves leaves both clusters on the HLL flux
// and restores only the entropy wave.
void test_two_clusters_match_numerical_eigensystem(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index, const double normal_velocity) {
  CAPTURE(normal_velocity);
  const auto state_int =
      make_state(1.0, 1.0, {{normal_velocity + 0.1, 0.1, -0.2}},
                 {{0.3, 0.1, -0.05}}, adiabatic_index, 1);
  const auto state_ext =
      make_state(4.0, 0.2, {{normal_velocity - 0.1, -0.1, 0.2}},
                 {{0.3, -0.1, 0.05}}, adiabatic_index, 1);
  check_against_numerical_eigensystem(bc::HllemWaves::All, {2, 3, 4, 5, 6},
                                      state_int, state_ext, equation_of_state,
                                      adiabatic_index, 1.0e-12);
  for (const auto waves :
       {bc::HllemWaves::ContactSlow, bc::HllemWaves::ContactAlfven}) {
    check_against_numerical_eigensystem(waves, {4}, state_int, state_ext,
                                        equation_of_state, adiabatic_index,
                                        1.0e-12);
  }
}

// The flux Jacobian is evaluated only at the face points with two clusters.
// At a point at rest with zero pressure (an atmosphere point) the equation of
// state's kappa is 0/0, and the Jacobian must not be evaluated there: such a
// point next to a two-cluster point on the same face leaves that point's
// correction unchanged and raises no floating-point exception.
void test_two_clusters_next_to_zero_pressure(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const bc::Hllem solver{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8};
  const auto with_zero_pressure_point = [&adiabatic_index](
                                            const double density,
                                            const double pressure,
                                            const std::array<double, 3>& v,
                                            const std::array<double, 3>& b) {
    auto state = make_state(density, pressure, v, b, adiabatic_index, 2);
    const auto atmosphere = make_state(1.0e-15, 0.0, {{0.0, 0.0, 0.0}},
                                       {{0.0, 0.01, 0.0}}, adiabatic_index, 1);
    const auto set_second_point = [](const auto tensor,
                                     const auto& atmosphere_tensor) {
      for (size_t c = 0; c < tensor->size(); ++c) {
        (*tensor)[c][1] = atmosphere_tensor[c][0];
      }
    };
    set_second_point(&state.rest_mass_density, atmosphere.rest_mass_density);
    set_second_point(&state.electron_fraction, atmosphere.electron_fraction);
    set_second_point(&state.specific_internal_energy,
                     atmosphere.specific_internal_energy);
    set_second_point(&state.pressure, atmosphere.pressure);
    set_second_point(&state.temperature, atmosphere.temperature);
    set_second_point(&state.lorentz_factor, atmosphere.lorentz_factor);
    set_second_point(&state.spatial_velocity, atmosphere.spatial_velocity);
    set_second_point(&state.spatial_velocity_one_form,
                     atmosphere.spatial_velocity_one_form);
    set_second_point(&state.magnetic_field, atmosphere.magnetic_field);
    set_second_point(&state.tilde_d, atmosphere.tilde_d);
    set_second_point(&state.tilde_ye, atmosphere.tilde_ye);
    set_second_point(&state.tilde_tau, atmosphere.tilde_tau);
    set_second_point(&state.tilde_s, atmosphere.tilde_s);
    set_second_point(&state.tilde_b, atmosphere.tilde_b);
    set_second_point(&state.tilde_phi, atmosphere.tilde_phi);
    set_second_point(&state.flux_tilde_d, atmosphere.flux_tilde_d);
    set_second_point(&state.flux_tilde_ye, atmosphere.flux_tilde_ye);
    set_second_point(&state.flux_tilde_tau, atmosphere.flux_tilde_tau);
    set_second_point(&state.flux_tilde_s, atmosphere.flux_tilde_s);
    set_second_point(&state.flux_tilde_b, atmosphere.flux_tilde_b);
    set_second_point(&state.flux_tilde_phi, atmosphere.flux_tilde_phi);
    return state;
  };
  const std::array<double, 3> v_int{{0.1, 0.1, -0.2}};
  const std::array<double, 3> b_int{{0.3, 0.1, -0.05}};
  const std::array<double, 3> v_ext{{-0.1, -0.1, 0.2}};
  const std::array<double, 3> b_ext{{0.3, -0.1, 0.05}};
  const auto one_point = hllem_correction(
      solver, make_state(1.0, 1.0, v_int, b_int, adiabatic_index, 1),
      make_state(4.0, 0.2, v_ext, b_ext, adiabatic_index, 1), equation_of_state,
      normal);
  const auto two_points =
      hllem_correction(solver, with_zero_pressure_point(1.0, 1.0, v_int, b_int),
                       with_zero_pressure_point(4.0, 0.2, v_ext, b_ext),
                       equation_of_state, normal, 2);
  CHECK_ITERABLE_APPROX(two_points, one_point);
}

// A cold state (p = 0) with the magnetic field along the normal: the slow
// waves coincide with the entropy wave and each Alfven wave with a fast wave.
// A cluster that holds a wave that is not restored stays on the HLL flux, and
// two clusters are separated only if both are restored, so the flux Jacobian
// (which needs a positive pressure) is not evaluated and the flux is HLL's.
void test_cold_state_with_normal_field_is_hll(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const std::array<double, 3> v{{0.5, 0.0, 0.0}};
  const std::array<double, 3> b{{1.0, 0.0, 0.0}};
  const auto state_int = make_state(1.0, 0.0, v, b, adiabatic_index, 1);
  const auto state_ext = make_state(2.0, 0.0, v, b, adiabatic_index, 1);
  const auto hll = hllem_correction(
      bc::Hllem{bc::HllemWaves::None, 1.0e-10, 1.0e-30, 1.0e-8}, state_int,
      state_ext, equation_of_state, normal);
  const auto hllem =
      hllem_correction(bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8},
                       state_int, state_ext, equation_of_state, normal);
  CHECK_ITERABLE_APPROX(hllem, hll);
}

// The complementary projection restores only the fluid subspace. In flat
// space the B_n and phi rows of the flux Jacobian couple only to each other
// (the GLM waves), so every fluid right eigenvector has zero B_n and phi
// components, and the projected anti-diffusion must leave B_n and phi on the
// HLL flux. B_n = +-0.05 on the two sides makes the averaged B_n exactly 0
// (all five fluid waves form one cluster) while dU has a GLM part, which the
// projection must remove together with the fast waves.
void test_complementary_projection_keeps_glm_on_hll(
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state,
    const double adiabatic_index) {
  const auto state_int = make_state(1.0, 1.0, {{0.0, 0.2, -0.3}},
                                    {{0.05, 0.4, 0.2}}, adiabatic_index, 1);
  const auto state_ext = make_state(4.0, 0.2, {{0.0, -0.1, 0.25}},
                                    {{-0.05, 0.3, -0.2}}, adiabatic_index, 1);
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const auto none = hllem_correction(
      bc::Hllem{bc::HllemWaves::None, 1.0e-10, 1.0e-30, 1.0e-8}, state_int,
      state_ext, equation_of_state, normal);
  const auto block =
      hllem_correction(bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8},
                       state_int, state_ext, equation_of_state, normal);
  double scale = 0.0;
  double restored = 0.0;
  for (size_t n = 0; n < 10; ++n) {
    CHECK(std::isfinite(gsl::at(block, n)));
    scale = std::max(scale, std::abs(gsl::at(none, n)));
    restored =
        std::max(restored, std::abs(gsl::at(block, n) - gsl::at(none, n)));
  }
  CAPTURE(scale);
  CAPTURE(restored);
  // the block is applied: the fluid anti-diffusion is not negligible
  CHECK(restored > 1.0e-3 * scale);
  // ... and leaves phi (slot 3) and B_x = B_n (slot 7) on the HLL flux
  Approx approx = Approx::custom().epsilon(1.0e-13).scale(scale);
  CHECK(block[3] == approx(none[3]));
  CHECK(block[7] == approx(none[7]));
}

// The fan admissibility guard (2026-11-09) is always on: it scales the
// anti-diffusion by the largest theta in [0, 1] that keeps both half-fan
// averages physical. Without a switch to turn it off its scaling cannot be
// compared against the unguarded flux here (that check used the
// SPECTRE_HLLEM_FAN_GUARD switch, removed 2026-11-12); what remains is that on
// the hard faces it was built for -- near-vacuum faces from the MUB09 jet's
// axis, strong blasts, a cold magnetized gas next to a near vacuum -- the
// correction is finite.
void test_fan_admissibility_guard() {
  const double adiabatic_index = 5.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  const bc::Hllem all{bc::HllemWaves::All, 1.0e-10, 1.0e-16, 1.0e-8};
  // Near-vacuum faces from the MUB09 jet's axis (a cell at the density floor
  // beside a beam cell), in both orientations and with the field along and
  // across the normal; then strong blasts and a cold, strongly magnetized
  // gas next to a near vacuum.
  std::vector<std::pair<InterfaceState, InterfaceState>> candidates{};
  const auto add = [&candidates](InterfaceState first, InterfaceState second) {
    candidates.emplace_back(first, second);
    candidates.emplace_back(std::move(second), std::move(first));
  };
  add(make_state(1.72, 0.468, {{-0.017, 0.425, 0.0}}, {{0.0046, 1.27, 0.716}},
                 adiabatic_index, 1),
      make_state(1.0e-15, 1.0e-30, {{0.0, 0.0, 0.0}}, {{0.0092, 1.25, 0.475}},
                 adiabatic_index, 1));
  add(make_state(1.72, 0.468, {{0.425, -0.017, 0.0}}, {{1.27, 0.0046, 0.716}},
                 adiabatic_index, 1),
      make_state(1.0e-15, 1.0e-30, {{0.0, 0.0, 0.0}}, {{1.25, 0.0092, 0.475}},
                 adiabatic_index, 1));
  add(make_state(0.33, 0.33, {{-0.0137, 0.49, 0.0}}, {{-0.0246, 1.24, 0.634}},
                 adiabatic_index, 1),
      make_state(1.0e-15, 1.0e-30, {{0.0, 0.0, 0.0}}, {{-0.0025, 1.28, 0.72}},
                 adiabatic_index, 1));
  add(make_state(1.0, 1000.0, {{0.0, 0.0, 0.0}}, {{0.5, 1.0, 0.0}},
                 adiabatic_index, 1),
      make_state(1.0, 0.01, {{0.0, 0.0, 0.0}}, {{0.5, 1.0, 0.0}},
                 adiabatic_index, 1));
  add(make_state(1.0, 1.0e3, {{0.9, 0.0, 0.0}}, {{0.1, 4.0, 2.0}},
                 adiabatic_index, 1),
      make_state(1.0e-6, 1.0e-6, {{-0.9, 0.0, 0.0}}, {{0.1, 4.0, 2.0}},
                 adiabatic_index, 1));
  add(make_state(1.0, 1.0e-4, {{0.0, 0.0, 0.0}}, {{0.5, 1.0, 0.0}},
                 adiabatic_index, 1),
      make_state(1.0e-12, 1.0e-16, {{0.0, 0.0, 0.0}}, {{0.5, 1.2, 0.3}},
                 adiabatic_index, 1));

  for (size_t c = 0; c < candidates.size(); ++c) {
    CAPTURE(c);
    const auto& [state_int, state_ext] = candidates[c];
    const auto result =
        hllem_correction(all, state_int, state_ext, *equation_of_state, normal);
    for (size_t n = 0; n < 10; ++n) {
      CAPTURE(n);
      CHECK(std::isfinite(gsl::at(result, n)));
    }
  }
}

// `Hllem`'s HLL part is `Hll`'s flux on every face, so with no restored waves
// it equals `Hll` on curved faces too, built from each side's own lapse, shift
// and spatial metric. The oracle is `Hll` itself, packaging the same inputs.
// Two faces: one curved through the lapse and shift, one only through the
// spatial metric.
void test_curved_face_is_hll() {
  const double adiabatic_index = 5.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const size_t num_points = 1;
  const auto state_int = make_state(1.0, 1.0, {{0.3, -0.1, 0.05}},
                                    {{0.6, 0.4, -0.2}}, adiabatic_index, 1);
  const auto state_ext = make_state(0.4, 0.3, {{-0.2, 0.15, 0.0}},
                                    {{0.6, -0.3, 0.25}}, adiabatic_index, 1);
  auto normal_covector_int = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_int) = DataVector{num_points, 1.0};
  auto normal_vector_int = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_int) = DataVector{num_points, 1.0};
  auto normal_covector_ext = tnsr::i<DataVector, 3>{num_points, 0.0};
  get<0>(normal_covector_ext) = DataVector{num_points, -1.0};
  auto normal_vector_ext = tnsr::I<DataVector, 3>{num_points, 0.0};
  get<0>(normal_vector_ext) = DataVector{num_points, -1.0};

  struct Background {
    Scalar<DataVector> lapse;
    tnsr::I<DataVector, 3> shift;
    tnsr::ii<DataVector, 3> spatial_metric;
  };
  std::vector<Background> backgrounds{};
  {
    Background lapse_and_shift{Scalar<DataVector>{num_points, 1.3},
                               tnsr::I<DataVector, 3>{num_points, 0.0},
                               flat_spatial_metric(num_points)};
    get<0>(lapse_and_shift.shift) = 0.1;
    get<1>(lapse_and_shift.shift) = -0.05;
    get<2>(lapse_and_shift.shift) = 0.02;
    backgrounds.push_back(std::move(lapse_and_shift));
    Background metric_only{Scalar<DataVector>{num_points, 1.0},
                           tnsr::I<DataVector, 3>{num_points, 0.0},
                           flat_spatial_metric(num_points)};
    get<0, 0>(metric_only.spatial_metric) = 1.2;
    get<0, 1>(metric_only.spatial_metric) = 0.1;
    backgrounds.push_back(std::move(metric_only));
  }

  const bc::Hll hll_solver{1.0e-30, 1.0e-8};
  for (const auto& background : backgrounds) {
    const auto hll_int = package_interface_state_hll(
        hll_solver, state_int, normal_covector_int, normal_vector_int,
        background.lapse, background.shift, *equation_of_state,
        background.spatial_metric);
    const auto hll_ext = package_interface_state_hll(
        hll_solver, state_ext, normal_covector_ext, normal_vector_ext,
        background.lapse, background.shift, *equation_of_state,
        background.spatial_metric);
    Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
        c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
    tnsr::i<DataVector, 3> c_s{num_points, 0.0};
    tnsr::I<DataVector, 3> c_b{num_points, 0.0};
    bc::Hll::dg_boundary_terms(
        make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
        make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
        hll_int.tilde_d, hll_int.tilde_ye, hll_int.tilde_tau, hll_int.tilde_s,
        hll_int.tilde_b, hll_int.tilde_phi, hll_int.nf_tilde_d,
        hll_int.nf_tilde_ye, hll_int.nf_tilde_tau, hll_int.nf_tilde_s,
        hll_int.nf_tilde_b, hll_int.nf_tilde_phi, hll_int.largest_outgoing,
        hll_int.largest_ingoing, hll_int.fast_outgoing, hll_int.fast_ingoing,
        hll_int.interface_unit_normal, hll_int.interface_unit_normal_vector,
        hll_ext.tilde_d, hll_ext.tilde_ye, hll_ext.tilde_tau, hll_ext.tilde_s,
        hll_ext.tilde_b, hll_ext.tilde_phi, hll_ext.nf_tilde_d,
        hll_ext.nf_tilde_ye, hll_ext.nf_tilde_tau, hll_ext.nf_tilde_s,
        hll_ext.nf_tilde_b, hll_ext.nf_tilde_phi, hll_ext.largest_outgoing,
        hll_ext.largest_ingoing, hll_ext.fast_outgoing, hll_ext.fast_ingoing,
        hll_ext.interface_unit_normal, hll_ext.interface_unit_normal_vector,
        ::dg::Formulation::StrongInertial);
    const auto hll_correction =
        flatten_correction(c_d, c_ye, c_tau, c_phi, c_s, c_b);
    double scale = 0.0;
    for (size_t n = 0; n < 10; ++n) {
      scale = std::max(scale, std::abs(gsl::at(hll_correction, n)));
    }
    CHECK(scale > 1.0e-3);
    Approx approx = Approx::custom().epsilon(1.0e-14).scale(scale);

    for (const auto waves : {bc::HllemWaves::None}) {
      {
        CAPTURE(waves);
        const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
        const auto hllem_int = package_interface_state(
            solver, state_int, normal_covector_int, normal_vector_int,
            background.lapse, background.shift, *equation_of_state,
            background.spatial_metric);
        const auto hllem_ext = package_interface_state(
            solver, state_ext, normal_covector_ext, normal_vector_ext,
            background.lapse, background.shift, *equation_of_state,
            background.spatial_metric);
        Scalar<DataVector> e_d{num_points, 0.0}, e_ye{num_points, 0.0},
            e_tau{num_points, 0.0}, e_phi{num_points, 0.0};
        tnsr::i<DataVector, 3> e_s{num_points, 0.0};
        tnsr::I<DataVector, 3> e_b{num_points, 0.0};
        solver.dg_boundary_terms(
            make_not_null(&e_d), make_not_null(&e_ye), make_not_null(&e_tau),
            make_not_null(&e_s), make_not_null(&e_b), make_not_null(&e_phi),
            hllem_int.tilde_d, hllem_int.tilde_ye, hllem_int.tilde_tau,
            hllem_int.tilde_s, hllem_int.tilde_b, hllem_int.tilde_phi,
            hllem_int.nf_tilde_d, hllem_int.nf_tilde_ye, hllem_int.nf_tilde_tau,
            hllem_int.nf_tilde_s, hllem_int.nf_tilde_b, hllem_int.nf_tilde_phi,
            hllem_int.largest_outgoing, hllem_int.largest_ingoing,
            hllem_int.fast_outgoing, hllem_int.fast_ingoing,
            hllem_int.interface_unit_normal,
            hllem_int.interface_unit_normal_vector, hllem_int.lapse,
            hllem_int.shift, hllem_int.spatial_metric,
            hllem_int.rest_mass_density, hllem_int.spatial_velocity,
            hllem_int.pressure, hllem_int.lorentz_factor,
            hllem_int.specific_internal_energy, hllem_ext.tilde_d,
            hllem_ext.tilde_ye, hllem_ext.tilde_tau, hllem_ext.tilde_s,
            hllem_ext.tilde_b, hllem_ext.tilde_phi, hllem_ext.nf_tilde_d,
            hllem_ext.nf_tilde_ye, hllem_ext.nf_tilde_tau, hllem_ext.nf_tilde_s,
            hllem_ext.nf_tilde_b, hllem_ext.nf_tilde_phi,
            hllem_ext.largest_outgoing, hllem_ext.largest_ingoing,
            hllem_ext.fast_outgoing, hllem_ext.fast_ingoing,
            hllem_ext.interface_unit_normal,
            hllem_ext.interface_unit_normal_vector, hllem_ext.lapse,
            hllem_ext.shift, hllem_ext.spatial_metric,
            hllem_ext.rest_mass_density, hllem_ext.spatial_velocity,
            hllem_ext.pressure, hllem_ext.lorentz_factor,
            hllem_ext.specific_internal_energy,
            ::dg::Formulation::StrongInertial, *equation_of_state);
        const auto hllem_correction =
            flatten_correction(e_d, e_ye, e_tau, e_phi, e_s, e_b);
        for (size_t n = 0; n < 10; ++n) {
          CAPTURE(n);
          CHECK(gsl::at(hllem_correction, n) ==
                approx(gsl::at(hll_correction, n)));
        }
      }
    }
  }
}

// The stationary contact on a CURVED face: a state at rest (v = 0, zero shift)
// with uniform pressure and magnetic field and a density jump, on a background
// with lapse 1.3 and a non-diagonal spatial metric. The two sides' physical
// fluxes are equal, so the exact flux has no diffusion; restoring the contact
// must cancel `Hll`'s diffusion of the density jump to round-off, as it does
// in flat space (test_stationary_contact_is_exact). This needs the averaged
// state and its eigensystem built with the face's metric.
void test_curved_stationary_contact_is_exact() {
  const double adiabatic_index = 5.0 / 3.0;
  const auto equation_of_state =
      EquationsOfState::IdealFluid<true>{adiabatic_index}.promote_to_3d_eos();
  const size_t num_points = 1;
  const Scalar<DataVector> lapse{num_points, 1.3};
  const tnsr::I<DataVector, 3> shift{num_points, 0.0};
  tnsr::ii<DataVector, 3> spatial_metric = flat_spatial_metric(num_points);
  get<0, 0>(spatial_metric) = 1.2;
  get<0, 1>(spatial_metric) = 0.1;
  get<1, 2>(spatial_metric) = -0.05;
  const auto [det_spatial_metric, inv_spatial_metric] =
      determinant_and_inverse(spatial_metric);
  const Scalar<DataVector> sqrt_det_spatial_metric{
      sqrt(get(det_spatial_metric))};

  const auto make_curved_state_at_rest = [&](const double rest_mass_density) {
    const double pressure = 1.0;
    InterfaceState state{};
    state.rest_mass_density = Scalar<DataVector>{num_points, rest_mass_density};
    state.electron_fraction = Scalar<DataVector>{num_points, 0.5};
    state.pressure = Scalar<DataVector>{num_points, pressure};
    const double specific_internal_energy =
        pressure / ((adiabatic_index - 1.0) * rest_mass_density);
    state.specific_internal_energy =
        Scalar<DataVector>{num_points, specific_internal_energy};
    state.temperature = Scalar<DataVector>{
        num_points, (adiabatic_index - 1.0) * specific_internal_energy};
    state.lorentz_factor = Scalar<DataVector>{num_points, 1.0};
    state.spatial_velocity = tnsr::I<DataVector, 3>{num_points, 0.0};
    state.spatial_velocity_one_form = tnsr::i<DataVector, 3>{num_points, 0.0};
    state.magnetic_field = tnsr::I<DataVector, 3>{num_points, 0.0};
    get<0>(state.magnetic_field) = 0.5;
    get<1>(state.magnetic_field) = 0.3;
    get<2>(state.magnetic_field) = 0.2;
    const Scalar<DataVector> divergence_cleaning_field{num_points, 0.0};
    grmhd::ValenciaDivClean::ConservativeFromPrimitive::apply(
        make_not_null(&state.tilde_d), make_not_null(&state.tilde_ye),
        make_not_null(&state.tilde_tau), make_not_null(&state.tilde_s),
        make_not_null(&state.tilde_b), make_not_null(&state.tilde_phi),
        state.rest_mass_density, state.electron_fraction,
        state.specific_internal_energy, state.pressure, state.spatial_velocity,
        state.lorentz_factor, state.magnetic_field, sqrt_det_spatial_metric,
        spatial_metric, divergence_cleaning_field);
    grmhd::ValenciaDivClean::ComputeFluxes::apply(
        make_not_null(&state.flux_tilde_d), make_not_null(&state.flux_tilde_ye),
        make_not_null(&state.flux_tilde_tau),
        make_not_null(&state.flux_tilde_s), make_not_null(&state.flux_tilde_b),
        make_not_null(&state.flux_tilde_phi), state.tilde_d, state.tilde_ye,
        state.tilde_tau, state.tilde_s, state.tilde_b, state.tilde_phi, lapse,
        shift, sqrt_det_spatial_metric, spatial_metric, inv_spatial_metric,
        state.pressure, state.spatial_velocity, state.lorentz_factor,
        state.magnetic_field);
    return state;
  };
  const auto state_int = make_curved_state_at_rest(1.0);
  const auto state_ext = make_curved_state_at_rest(10.0);

  // The unit normal along x: n_i = (1, 0, 0) / sqrt(gamma^xx), n^i = gamma^ij
  // n_j.
  tnsr::i<DataVector, 3> normal_covector_int{num_points, 0.0};
  get<0>(normal_covector_int) = 1.0 / sqrt(get<0, 0>(inv_spatial_metric));
  tnsr::I<DataVector, 3> normal_vector_int{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    normal_vector_int.get(i) =
        inv_spatial_metric.get(i, 0) * get<0>(normal_covector_int);
  }
  tnsr::i<DataVector, 3> normal_covector_ext{num_points, 0.0};
  tnsr::I<DataVector, 3> normal_vector_ext{num_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    normal_covector_ext.get(i) = -normal_covector_int.get(i);
    normal_vector_ext.get(i) = -normal_vector_int.get(i);
  }

  for (const auto waves :
       {bc::HllemWaves::Contact, bc::HllemWaves::ContactSlow,
        bc::HllemWaves::ContactAlfven, bc::HllemWaves::All}) {
    CAPTURE(waves);
    const bc::Hllem solver{waves, 1.0e-10, 1.0e-30, 1.0e-8};
    const auto interior = package_interface_state(
        solver, state_int, normal_covector_int, normal_vector_int, lapse, shift,
        *equation_of_state, spatial_metric);
    const auto exterior = package_interface_state(
        solver, state_ext, normal_covector_ext, normal_vector_ext, lapse, shift,
        *equation_of_state, spatial_metric);
    Scalar<DataVector> c_d{num_points, 0.0}, c_ye{num_points, 0.0},
        c_tau{num_points, 0.0}, c_phi{num_points, 0.0};
    tnsr::i<DataVector, 3> c_s{num_points, 0.0};
    tnsr::I<DataVector, 3> c_b{num_points, 0.0};
    solver.dg_boundary_terms(
        make_not_null(&c_d), make_not_null(&c_ye), make_not_null(&c_tau),
        make_not_null(&c_s), make_not_null(&c_b), make_not_null(&c_phi),
        interior.tilde_d, interior.tilde_ye, interior.tilde_tau,
        interior.tilde_s, interior.tilde_b, interior.tilde_phi,
        interior.nf_tilde_d, interior.nf_tilde_ye, interior.nf_tilde_tau,
        interior.nf_tilde_s, interior.nf_tilde_b, interior.nf_tilde_phi,
        interior.largest_outgoing, interior.largest_ingoing,
        interior.fast_outgoing, interior.fast_ingoing,
        interior.interface_unit_normal, interior.interface_unit_normal_vector,
        interior.lapse, interior.shift, interior.spatial_metric,
        interior.rest_mass_density, interior.spatial_velocity,
        interior.pressure, interior.lorentz_factor,
        interior.specific_internal_energy, exterior.tilde_d, exterior.tilde_ye,
        exterior.tilde_tau, exterior.tilde_s, exterior.tilde_b,
        exterior.tilde_phi, exterior.nf_tilde_d, exterior.nf_tilde_ye,
        exterior.nf_tilde_tau, exterior.nf_tilde_s, exterior.nf_tilde_b,
        exterior.nf_tilde_phi, exterior.largest_outgoing,
        exterior.largest_ingoing, exterior.fast_outgoing, exterior.fast_ingoing,
        exterior.interface_unit_normal, exterior.interface_unit_normal_vector,
        exterior.lapse, exterior.shift, exterior.spatial_metric,
        exterior.rest_mass_density, exterior.spatial_velocity,
        exterior.pressure, exterior.lorentz_factor,
        exterior.specific_internal_energy, ::dg::Formulation::StrongInertial,
        *equation_of_state);
    // `Hll`'s diffusion of the density jump, with its fast bounds.
    const double fast_max = std::max(
        {0.0, get(interior.fast_outgoing)[0], -get(exterior.fast_ingoing)[0]});
    const double fast_min = std::min(
        {0.0, get(interior.fast_ingoing)[0], -get(exterior.fast_outgoing)[0]});
    const double scale =
        std::abs(fast_max * fast_min / (fast_max - fast_min) *
                 (get(exterior.tilde_d)[0] - get(interior.tilde_d)[0]));
    CAPTURE(scale);
    CHECK(scale > 0.1);
    CAPTURE(get(c_d)[0]);
    CAPTURE(get(c_tau)[0]);
    CHECK(std::abs(get(c_d)[0]) < 1.0e-10 * scale);
    CHECK(std::abs(get(c_tau)[0]) < 1.0e-10 * scale);
  }
}

SPECTRE_TEST_CASE("Unit.GrMhd.ValenciaDivClean.BoundaryCorrections.Hllem",
                  "[Unit][GrMhd]") {
  PUPable_reg(bc::Hllem);
  MAKE_GENERATOR(gen);

  using system = grmhd::ValenciaDivClean::System;

  // Physical states: HLLEM builds its eigensystem on every face, curved or not,
  // so the random states must be ones it accepts (positive density, energy,
  // pressure and temperature; subluminal velocity with a consistent Lorentz
  // factor), as in Test_Marquina.
  const tuples::TaggedTuple<
      helpers::Tags::Range<hydro::Tags::RestMassDensity<DataVector>>,
      helpers::Tags::Range<hydro::Tags::SpecificInternalEnergy<DataVector>>,
      helpers::Tags::Range<hydro::Tags::Pressure<DataVector>>,
      helpers::Tags::Range<hydro::Tags::Temperature<DataVector>>,
      helpers::Tags::Range<
          hydro::Tags::SpatialVelocity<DataVector, 3, Frame::Inertial>>,
      helpers::Tags::Range<gr::Tags::Lapse<DataVector>>,
      helpers::Tags::Range<gr::Tags::Shift<DataVector, 3>>>
      ranges{std::array{0.1, 1.0},  std::array{0.1, 1.0}, std::array{0.1, 1.0},
             std::array{0.1, 1.0},  std::array{0.0, 0.3}, std::array{0.3, 1.0},
             std::array{0.01, 0.02}};
  const tuples::TaggedTuple<hydro::Tags::GrmhdEquationOfState> volume_data{
      EquationsOfState::IdealFluid<true>{4.0 / 3.0}.promote_to_3d_eos()};

  for (const auto waves :
       {bc::HllemWaves::Contact, bc::HllemWaves::ContactSlow,
        bc::HllemWaves::ContactAlfven, bc::HllemWaves::All,
        bc::HllemWaves::None, bc::HllemWaves::Slow, bc::HllemWaves::Alfven}) {
    TestHelpers::evolution::dg::test_boundary_correction_conservation<system>(
        make_not_null(&gen), bc::Hllem{waves, 1.0e-10, 1.0e-30, 1.0e-8},
        Mesh<2>{5, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss},
        volume_data, ranges, helpers::ZeroOnSmoothSolution::Yes, 1.0e-12, true);
  }

  const auto hllem =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection,
                                         bc::Hllem>(
          "Hllem:\n"
          "  WavesToRestore: ContactSlow\n"
          "  DegeneracyTolerance: 1.0e-4\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  TestHelpers::evolution::dg::test_boundary_correction_conservation<system>(
      make_not_null(&gen), dynamic_cast<const bc::Hllem&>(*hllem),
      Mesh<2>{5, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss},
      volume_data, ranges, helpers::ZeroOnSmoothSolution::Yes, 1.0e-12, true);

  // `None` is reachable from an input file, and it really is a distinct
  // option value (not silently aliased onto another wave set).
  const auto hllem_none =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection,
                                         bc::Hllem>(
          "Hllem:\n"
          "  WavesToRestore: None\n"
          "  DegeneracyTolerance: 1.0e-4\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  CHECK_FALSE(dynamic_cast<const bc::Hllem&>(*hllem_none) !=
              bc::Hllem{bc::HllemWaves::None, 1.0e-4, 1.0e-30, 1.0e-8});
  CHECK(bc::Hllem{bc::HllemWaves::None, 1.0e-10, 1.0e-30, 1.0e-8} !=
        bc::Hllem{bc::HllemWaves::Contact, 1.0e-10, 1.0e-30, 1.0e-8});

  // `Slow` and `Alfven` are reachable from an input file too, and are distinct
  // option values -- from each other and from every set that contains them.
  const auto hllem_slow =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection,
                                         bc::Hllem>(
          "Hllem:\n"
          "  WavesToRestore: Slow\n"
          "  DegeneracyTolerance: 1.0e-4\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  CHECK_FALSE(dynamic_cast<const bc::Hllem&>(*hllem_slow) !=
              bc::Hllem{bc::HllemWaves::Slow, 1.0e-4, 1.0e-30, 1.0e-8});
  const auto hllem_alfven =
      TestHelpers::test_factory_creation<evolution::BoundaryCorrection,
                                         bc::Hllem>(
          "Hllem:\n"
          "  WavesToRestore: Alfven\n"
          "  DegeneracyTolerance: 1.0e-4\n"
          "  MagneticFieldMagnitudeForHydro: 1.0e-30\n"
          "  LightSpeedDensityCutoff: 1.0e-8\n");
  CHECK_FALSE(dynamic_cast<const bc::Hllem&>(*hllem_alfven) !=
              bc::Hllem{bc::HllemWaves::Alfven, 1.0e-4, 1.0e-30, 1.0e-8});
  for (const auto other :
       {bc::HllemWaves::None, bc::HllemWaves::Contact,
        bc::HllemWaves::ContactSlow, bc::HllemWaves::ContactAlfven,
        bc::HllemWaves::All, bc::HllemWaves::Alfven}) {
    CHECK(bc::Hllem{bc::HllemWaves::Slow, 1.0e-10, 1.0e-30, 1.0e-8} !=
          bc::Hllem{other, 1.0e-10, 1.0e-30, 1.0e-8});
  }
  for (const auto other :
       {bc::HllemWaves::None, bc::HllemWaves::Contact,
        bc::HllemWaves::ContactSlow, bc::HllemWaves::ContactAlfven,
        bc::HllemWaves::All, bc::HllemWaves::Slow}) {
    CHECK(bc::Hllem{bc::HllemWaves::Alfven, 1.0e-10, 1.0e-30, 1.0e-8} !=
          bc::Hllem{other, 1.0e-10, 1.0e-30, 1.0e-8});
  }

  // What `Slow` and `Alfven` actually restore, asserted by the additivity of
  // the per-wave anti-diffusion. Two interfaces: a generic one where both
  // pairs are live, and one whose field is purely tangential to the face
  // (B_n = 0), where Type I degeneracy collapses the Alfven AND the slow pair
  // onto the entropy speed and the guard drops all four.
  {
    const double pair_adiabatic_index = 5.0 / 3.0;
    const auto pair_eos =
        EquationsOfState::IdealFluid<true>{pair_adiabatic_index}
            .promote_to_3d_eos();
    test_single_wave_pairs(
        make_state(1.0, 1.0, {{0.2, -0.3, 0.1}}, {{0.5, 0.3, 0.2}},
                   pair_adiabatic_index, 1),
        make_state(4.0, 0.2, {{-0.1, 0.25, -0.4}}, {{0.3, -0.2, 0.4}},
                   pair_adiabatic_index, 1),
        *pair_eos, {{1.0, 0.0, 0.0}}, "generic interface, B_n != 0", false);
    test_single_wave_pairs(
        make_state(1.0, 1.0, {{0.0, 0.2, -0.3}}, {{0.0, 0.4, 0.2}},
                   pair_adiabatic_index, 1),
        make_state(4.0, 0.2, {{0.0, -0.1, 0.25}}, {{0.0, 0.3, -0.2}},
                   pair_adiabatic_index, 1),
        *pair_eos, {{1.0, 0.0, 0.0}}, "purely tangential field, B_n = 0", true);
    test_no_cluster_matches_numerical_eigensystem(*pair_eos,
                                                  pair_adiabatic_index);
    test_one_cluster_matches_numerical_eigensystem(*pair_eos,
                                                   pair_adiabatic_index);
    test_complementary_projection_keeps_glm_on_hll(*pair_eos,
                                                   pair_adiabatic_index);
    // cluster speeds of opposite signs, and both positive
    test_two_clusters_match_numerical_eigensystem(*pair_eos,
                                                  pair_adiabatic_index, 0.0);
    test_two_clusters_match_numerical_eigensystem(*pair_eos,
                                                  pair_adiabatic_index, 0.5);
    test_two_clusters_next_to_zero_pressure(*pair_eos, pair_adiabatic_index);
    test_cold_state_with_normal_field_is_hll(*pair_eos, pair_adiabatic_index);
  }

  CHECK_FALSE(bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8} !=
              bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8});
  CHECK(bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8} !=
        bc::Hllem{bc::HllemWaves::ContactSlow, 1.0e-10, 1.0e-30, 1.0e-8});
  CHECK(bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8} !=
        bc::Hllem{bc::HllemWaves::All, 1.0e-9, 1.0e-30, 1.0e-8});
  // per-wave (non-CPM) path is also conservative
  TestHelpers::evolution::dg::test_boundary_correction_conservation<system>(
      make_not_null(&gen),
      bc::Hllem{bc::HllemWaves::All, 1.0e-3, 1.0e-30, 1.0e-8},
      Mesh<2>{5, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss},
      volume_data, ranges, helpers::ZeroOnSmoothSolution::Yes, 1.0e-12, true);
  // ... and so is the conditioning guard
  TestHelpers::evolution::dg::test_boundary_correction_conservation<system>(
      make_not_null(&gen),
      bc::Hllem{bc::HllemWaves::All, 1.0e-10, 1.0e-30, 1.0e-8},
      Mesh<2>{5, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss},
      volume_data, ranges, helpers::ZeroOnSmoothSolution::Yes, 1.0e-12, true);

  // HLLEM must preserve a stationary contact exactly at ANY jump strength, not
  // just in the linear limit -- that is the property that puts it on the same
  // footing as HLLC/HLLD on contact-dominated problems. It only holds because
  // the eigensystem is built at a thermodynamically consistent average state;
  // with independently averaged (rho, eps, p) the 10:1 case leaves ~18% of the
  // HLL diffusion in place.
  for (const double density_ratio :
       {1.0 + 1.0e-6, 1.0 + 1.0e-3, 1.1, 2.0, 10.0}) {
    test_stationary_contact_is_exact(density_ratio, true);
  }

  // `None` restores nothing, so it must BE the HLL flux -- the consistency
  // check on the anti-diffusion. Checked on a stationary contact (where the
  // restored contact wave changes the flux by 100% of the HLL diffusion, so
  // the discrimination is unmistakable) and on a moving, asymmetric, fully
  // three-dimensional interface.
  {
    const double reduction_adiabatic_index = 5.0 / 3.0;
    const auto reduction_eos =
        EquationsOfState::IdealFluid<true>{reduction_adiabatic_index}
            .promote_to_3d_eos();
    const std::array<double, 3> uniform_magnetic_field{{0.5, 0.3, 0.2}};
    test_no_restored_waves_reduces_to_hll(
        make_state_at_rest(1.0, 1.0, uniform_magnetic_field,
                           reduction_adiabatic_index, 1),
        make_state_at_rest(10.0, 1.0, uniform_magnetic_field,
                           reduction_adiabatic_index, 1),
        reduction_adiabatic_index, *reduction_eos);
    test_no_restored_waves_reduces_to_hll(
        make_state(1.0, 1.0, {{0.3, 0.1, -0.05}}, {{0.5, 0.3, 0.2}},
                   reduction_adiabatic_index, 1),
        make_state(0.125, 0.1, {{-0.2, 0.05, 0.1}}, {{0.5, -0.4, 0.15}},
                   reduction_adiabatic_index, 1),
        reduction_adiabatic_index, *reduction_eos);
  }

  test_fast_speeds_are_packaged_per_side();
  report_when_denominator_floors_bind();
  test_vanishing_tangential_field_stays_finite();
  test_strong_blast_states_stay_finite();
  test_fan_admissibility_guard();
  test_curved_face_is_hll();
  test_curved_stationary_contact_is_exact();
}
}  // namespace
