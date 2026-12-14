# Distributed under the MIT License.
# See LICENSE.txt for details.

import logging
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Union

import click
import numpy as np
import yaml
from rich.pretty import pretty_repr

from SimulationSupport.EccentricityControl.InitialOrbitalParameters import (
    initial_orbital_parameters,
)
from spectre.Pipelines.EccentricityControl.DirectoryStructure import (
    EccIteration,
)
from spectre.support.Schedule import schedule, scheduler_options

logger = logging.getLogger(__name__)

ID_INPUT_FILE_TEMPLATE = Path(__file__).parent / "InitialData.yaml"

# Minimum thickness of the spherical shell around each object, as a multiple of
# that object's excision radius. The shell is the layer that resolves the
# horizon, and the domain creator cannot build a shell thinner than 1. See
# 'id_parameters' for how this floors the objects' outer radii at small
# separations.
MIN_SHELL_THICKNESS = 1.6

TargetParams = Literal[
    "MassRatio",
    "MassA",
    "MassB",
    "DimensionlessSpinA",
    "DimensionlessSpinB",
    "CenterOfMass",
    "AdmLinearMomentum",
    "AdmMass",
    "AdmAngularMomentumZ",
    "Eccentricity",
    "EccentricityAbsoluteTolerance",
    "MeanAnomalyFraction",
    "NumOrbits",
    "TimeToMerger",
    "EvolutionLev",
]

DEFAULT_TARGET_PARAMS: Dict[TargetParams, float] = {
    "EccentricityAbsoluteTolerance": 1e-3,
}


def L1_distance(m1, m2, separation):
    """Distance of the L1 Lagrangian point from m1, in Newtonian gravity"""
    return separation * (0.5 - 0.227 * np.log10(m2 / m1))


def newtonian_L1_distance(m1, m2, separation):
    """Distance of the L1 Lagrangian point from m1, in Newtonian gravity

    Solves the balance of the two attractions and the centrifugal force on the
    line between the masses, for a circular orbit,

        m1 / d^2 - m2 / (D - d)^2 = (m1 + m2) (d - D m2 / (m1 + m2)) / D^3,

    by bisection. 'L1_distance' is a fit to it that holds for mass ratios up
    to about 10.
    """
    total_mass = m1 + m2

    def net_force(d):
        return (
            m1 / d**2
            - m2 / (separation - d) ** 2
            - total_mass * (d - separation * m2 / total_mass) / separation**3
        )

    # The net force decreases monotonically from +inf at m1 to -inf at m2
    lower, upper = 0.0, separation
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if middle == lower or middle == upper:
            break
        if net_force(middle) > 0.0:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def background_weights_parameters(
    background_weights: Optional[str],
    mass_a: float,
    mass_b: float,
    separation: float,
    excision_radius_a: float,
    excision_radius_b: float,
) -> dict:
    """Parameters of the weights of the superposed background.

    These parameters fill the 'ID_INPUT_FILE_TEMPLATE'. The Gaussians' widths
    are not set here (see 'id_parameters').

    Arguments:
      background_weights: One of
        - None or "gaussian": The Gaussians exp(-r^2 / w^2).
        - "tanh:width=<w>[,center=<f>]" or
          "tanh:width_base=<s>,width_power=<k>[,center=<f>]": The steps
          1/2 - 1/2 tanh((r - c) / sigma). Their centers are c = f d_L1 with
          d_L1 the distance of each hole to the Newtonian L1 point and f = 0.6
          by default, which is where the Gaussians' widths are set. Their
          widths are either the fraction w of their centers, sigma = w c, or
          sigma = s D (M / D)^k with D the separation: the same fraction s of
          the separation for both holes with k = 0, and the multiple s of
          each hole's mass M with k = 1. The widths have no default.
        - "two-scale[:radius=<R/D>,width=<fraction>,exclusion=<multiple>]":
          Each hole extends to the radius R = 10 D by default, where it steps
          to zero over the width R / 4 by default (the fraction of R), and
          is removed within the distance of 4 excision radii of the other
          hole by default (the multiple).
      mass_a: Target mass of the larger black hole.
      mass_b: Target mass of the smaller black hole.
      separation: Coordinate separation D of the black holes.
      excision_radius_a: Excision radius of the larger black hole.
      excision_radius_b: Excision radius of the smaller black hole.
    """
    shape, _, options_string = (background_weights or "gaussian").partition(":")
    options = {}
    for option in filter(None, options_string.split(",")):
        name, _, value = option.partition("=")
        options[name.strip()] = float(value)
    allowed_options = {
        "gaussian": [],
        "tanh": ["center", "width", "width_base", "width_power"],
        "two-scale": ["radius", "width", "exclusion"],
    }
    if shape not in allowed_options:
        raise ValueError(
            f"Unknown background weights '{shape}'. Choose one of"
            f" {list(allowed_options)}."
        )
    unknown_options = set(options) - set(allowed_options[shape])
    if unknown_options:
        raise ValueError(
            f"Unknown options {sorted(unknown_options)} for the '{shape}'"
            f" background weights. Available: {allowed_options[shape]}."
        )
    params = {"BackgroundWeights": shape}
    if shape == "tanh":
        if ("width" in options) == (
            "width_base" in options or "width_power" in options
        ) or ("width_base" in options) != ("width_power" in options):
            raise ValueError(
                "The 'tanh' background weights need either 'width' or both"
                " 'width_base' and 'width_power', e.g. 'tanh:width=0.25' or"
                " 'tanh:width_base=0.1,width_power=0'."
            )
        center_factor = options.get("center", 0.6)
        L1_dist_A = newtonian_L1_distance(mass_a, mass_b, separation)
        for label, mass, L1_dist, excision_radius in [
            ("Right", mass_a, L1_dist_A, excision_radius_a),
            ("Left", mass_b, separation - L1_dist_A, excision_radius_b),
        ]:
            center = center_factor * L1_dist
            width = (
                options["width"] * center
                if "width" in options
                else options["width_base"]
                * separation
                * (mass / separation) ** options["width_power"]
            )
            if center <= excision_radius:
                raise ValueError(
                    f"The tanh step of the {label.lower()} hole is at"
                    f" {center:g}, inside its excision radius"
                    f" {excision_radius:g}."
                )
            # What the hole loses at its own excision
            weight_deficit = 0.5 + 0.5 * np.tanh(
                (excision_radius - center) / width
            )
            logger.info(
                f"Tanh weight of the {label.lower()} hole: center {center:g},"
                f" width {width:g}, 1 - W at its excision radius"
                f" {excision_radius:g}: {weight_deficit:.1e}"
            )
            params[f"TanhStepCenter{label}"] = center
            params[f"TanhStepWidth{label}"] = width
    elif shape == "two-scale":
        outer_radius = options.get("radius", 10.0) * separation
        params["TwoScaleOuterRadius"] = outer_radius
        params["TwoScaleOuterWidth"] = options.get("width", 0.25) * outer_radius
        exclusion = options.get("exclusion", 4.0)
        params["TwoScaleExclusionRadiusRight"] = exclusion * excision_radius_a
        params["TwoScaleExclusionRadiusLeft"] = exclusion * excision_radius_b
    return params


def id_parameters(
    conformal_mass_a: float,
    conformal_mass_b: float,
    horizon_rotation_a: Sequence[float],
    horizon_rotation_b: Sequence[float],
    center_of_mass_offset: Sequence[float],
    linear_velocity: Sequence[float],
    separation: float,
    orbital_angular_velocity: float,
    radial_expansion_velocity: float,
    refinement_level: int,
    polynomial_order: int,
    negative_expansion_bc: bool,
    target_params: Dict[TargetParams, Union[float, Sequence[float]]],
    conformal_spin_a: Optional[Sequence[float]] = None,
    conformal_spin_b: Optional[Sequence[float]] = None,
    excision_spin_a: Optional[Sequence[float]] = None,
    excision_spin_b: Optional[Sequence[float]] = None,
    background_weights: Optional[str] = None,
):
    """Determine initial data parameters from options.

    These parameters fill the 'ID_INPUT_FILE_TEMPLATE'.

    Arguments:
      conformal_mass_a: Mass parameter of the larger black hole.
      conformal_mass_b: Mass parameter of the smaller black hole.
      horizon_rotation_a: Rotation parameter of the larger black hole, Omega_A.
      horizon_rotation_b: Rotation parameter of the smaller black hole, Omega_B.
      center_of_mass_offset: Offset from the Newtonian center of mass.
      linear_velocity: Velocity added to the shift boundary condition.
      separation: Coordinate separation D of the black holes.
      orbital_angular_velocity: Omega_0.
      radial_expansion_velocity: adot_0.
      refinement_level: h-refinement level.
      polynomial_order: p-refinement level.
      negative_expansion_bc: Place the excision boundaries inside of the
        apparent horizons.
      target_params: Target parameters for the initial data control loop.
      conformal_spin_a: Spin of the larger black hole's Kerr background, which
        also sets its excision radius. Defaults to the target spin.
      conformal_spin_b: Same for the smaller black hole.
      excision_spin_a: Spin that sets the excision radius of the larger black
        hole in place of its background spin, which then sets only the Kerr
        background. Defaults to the background spin. For testing whether the
        background spin or the excision radius it implies matters.
      excision_spin_b: Same for the smaller black hole.
      background_weights: Weights of the two holes in the superposed
        background (see 'background_weights_parameters'). Defaults to the
        Gaussians.
    """
    for required_target in [
        "MassA",
        "MassB",
        "DimensionlessSpinA",
        "DimensionlessSpinB",
    ]:
        assert (
            required_target in target_params
        ), f"{required_target} must be specified in 'target_params'."

    x_A = (
        target_params["MassB"]
        / (target_params["MassA"] + target_params["MassB"])
        * separation
        + center_of_mass_offset[0]
    )
    x_B = x_A - separation

    # Spins
    chi_A = np.asarray(
        target_params["DimensionlessSpinA"]
        if conformal_spin_a is None
        else conformal_spin_a
    )
    chi_A_excision = (
        chi_A if excision_spin_a is None else np.asarray(excision_spin_a)
    )
    r_plus_A = conformal_mass_a * (
        1.0 + np.sqrt(1 - np.dot(chi_A_excision, chi_A_excision))
    )
    Omega_A = list(horizon_rotation_a)
    Omega_A[2] += orbital_angular_velocity
    chi_B = np.asarray(
        target_params["DimensionlessSpinB"]
        if conformal_spin_b is None
        else conformal_spin_b
    )
    chi_B_excision = (
        chi_B if excision_spin_b is None else np.asarray(excision_spin_b)
    )
    r_plus_B = conformal_mass_b * (
        1.0 + np.sqrt(1 - np.dot(chi_B_excision, chi_B_excision))
    )
    Omega_B = list(horizon_rotation_b)
    Omega_B[2] += orbital_angular_velocity
    if negative_expansion_bc:
        # For high spins, we need to place the excisions closer to the outer
        # horizon in order to avoid the inner horizon.
        excision_factor = (
            0.97
            if max(np.linalg.norm(chi_A), np.linalg.norm(chi_B)) > 0.9
            else 0.93
        )
        # Above spin ~0.9995 the factor alone would excise inside the inner
        # horizon, so the excision is at least halfway between r_- and r_+
        r_minus_A = conformal_mass_a * (
            1.0 - np.sqrt(1 - np.dot(chi_A_excision, chi_A_excision))
        )
        r_minus_B = conformal_mass_b * (
            1.0 - np.sqrt(1 - np.dot(chi_B_excision, chi_B_excision))
        )
        excision_radius_a = max(
            excision_factor * r_plus_A, 0.5 * (r_plus_A + r_minus_A)
        )
        excision_radius_b = max(
            excision_factor * r_plus_B, 0.5 * (r_plus_B + r_minus_B)
        )
    else:
        excision_radius_a = r_plus_A
        excision_radius_b = r_plus_B
    # Falloff widths of superposition
    L1_dist_A = L1_distance(conformal_mass_a, conformal_mass_b, separation)
    L1_dist_B = separation - L1_dist_A
    falloff_width_A = 3.0 / 5.0 * L1_dist_A
    falloff_width_B = 3.0 / 5.0 * L1_dist_B
    # Other weights than the Gaussians
    background_weights_params = background_weights_parameters(
        background_weights,
        mass_a=target_params["MassA"],
        mass_b=target_params["MassB"],
        separation=separation,
        excision_radius_a=excision_radius_a,
        excision_radius_b=excision_radius_b,
    )
    # Extra radial refinement and object B's cube log map strength scale
    # logarithmically with mass ratio to resolve the small black hole.
    q = target_params["MassA"] / target_params["MassB"]
    object_b_cube_log_map_strength = 1.0 + 0.15 * np.log(q)
    extra_radial_refinement_l = round(0.3 * np.log(q))
    extra_radial_refinement_p = round(0.9 * np.log(q))
    max_extra_radial_refinement_p = 20 - polynomial_order - 2
    if extra_radial_refinement_p > max_extra_radial_refinement_p:
        logger.warning(
            "Clipping extra radial refinement p from"
            f" {extra_radial_refinement_p} to"
            f" {max_extra_radial_refinement_p} because polynomial order"
            f" {polynomial_order} + 2 + extra radial p must not exceed 20."
        )
        extra_radial_refinement_p = max_extra_radial_refinement_p
    horizon_l_max = (
        40 if max(np.linalg.norm(chi_A), np.linalg.norm(chi_B)) > 0.9 else 20
    )
    # Outer radius of the spherical shell around each object, which is also the
    # inner radius of the surrounding cube. The historical choice is a fixed
    # fraction of the separation, 'separation / 3.75' (and an extra 1/q for
    # object B so that it tracks M_B). That ignores the excision radius, so in
    # units of the excision radius the shell thickness is
    #     outer_radius / excision_radius = separation / (3.75 * excision / M)
    # which depends on the separation alone -- q cancels for object B, because
    # both its excision radius and its outer radius scale as 1/q. Shrinking the
    # separation therefore thins the shell and eventually inverts it, so that
    # the domain cannot be built at all.
    #
    # Keep the historical choice wherever it is already thick enough, and
    # otherwise anchor the outer radius to the excision radius. Since the
    # excision radius of object B scales as 1/q, so does the floor, and the
    # cube around B keeps its 1/q inner radius and the dynamic range that
    # 'object_b_cube_log_map_strength' is chosen for.
    outer_radius_a = max(
        separation / 3.75, MIN_SHELL_THICKNESS * excision_radius_a
    )
    outer_radius_b = max(
        separation / 3.75 / q, MIN_SHELL_THICKNESS * excision_radius_b
    )
    # The domain creator requires the outer radius to stay inside the cube
    # surrounding each object, i.e. below 'separation / 2', the distance to the
    # face that the two object cubes share. Object A binds, since its excision
    # radius is much larger than object B's. Stay below the limit, because the
    # wedge maps degrade as the shell approaches the cube face.
    max_outer_radius = 0.9 * separation / 2.0
    if outer_radius_a > max_outer_radius:
        logger.warning(
            f"Clipping ObjectA outer radius from {outer_radius_a} to"
            f" {max_outer_radius} because the separation {separation} is too"
            " small to fit a shell of thickness"
            f" {MIN_SHELL_THICKNESS} x {excision_radius_a} around it. The"
            " shell will be thinner than requested, which costs radial"
            " resolution at the horizon. The smallest separation that fits the"
            " requested shell is"
            f" {MIN_SHELL_THICKNESS * excision_radius_a / 0.45}."
        )
        outer_radius_a = max_outer_radius
    if outer_radius_b > max_outer_radius:
        logger.warning(
            f"Clipping ObjectB outer radius from {outer_radius_b} to"
            f" {max_outer_radius}."
        )
        outer_radius_b = max_outer_radius
    return {
        "ConformalMassRight": conformal_mass_a,
        "ConformalMassLeft": conformal_mass_b,
        "XRight": x_A,
        "XLeft": x_B,
        "CenterOfMassOffset_y": center_of_mass_offset[1],
        "CenterOfMassOffset_z": center_of_mass_offset[2],
        "LinearVelocity_x": linear_velocity[0],
        "LinearVelocity_y": linear_velocity[1],
        "LinearVelocity_z": linear_velocity[2],
        "ExcisionRadiusRight": excision_radius_a,
        "ExcisionRadiusLeft": excision_radius_b,
        "ObjectAOuterRadius": outer_radius_a,
        "ObjectBOuterRadius": outer_radius_b,
        "CubeScale": 1.0,
        "ObjectBCubeLogMapStrength": object_b_cube_log_map_strength,
        "OrbitalAngularVelocity": orbital_angular_velocity,
        "RadialExpansionVelocity": radial_expansion_velocity,
        "ConformalSpinRight_x": chi_A[0],
        "ConformalSpinRight_y": chi_A[1],
        "ConformalSpinRight_z": chi_A[2],
        "ConformalSpinLeft_x": chi_B[0],
        "ConformalSpinLeft_y": chi_B[1],
        "ConformalSpinLeft_z": chi_B[2],
        "HorizonRotationRight_x": Omega_A[0],
        "HorizonRotationRight_y": Omega_A[1],
        "HorizonRotationRight_z": Omega_A[2],
        "HorizonRotationLeft_x": Omega_B[0],
        "HorizonRotationLeft_y": Omega_B[1],
        "HorizonRotationLeft_z": Omega_B[2],
        "FalloffWidthRight": falloff_width_A,
        "FalloffWidthLeft": falloff_width_B,
        **background_weights_params,
        "EnvelopeRadius": 4.0 * separation,
        # Resolution
        "L": refinement_level,
        "P": polynomial_order,
        "ExtraRadRef": extra_radial_refinement_l,
        "ExtraRadPoints": extra_radial_refinement_p,
        "HorizonLMax": horizon_l_max,
    }


def generate_id(
    target_params: Dict[TargetParams, Union[float, Sequence[float]]],
    # Orbital parameters
    separation: Optional[float] = None,
    orbital_angular_velocity: Optional[float] = None,
    radial_expansion_velocity: Optional[float] = None,
    # Control parameters
    conformal_mass_a: Optional[float] = None,
    conformal_mass_b: Optional[float] = None,
    horizon_rotation_a: Optional[Sequence[float]] = None,
    horizon_rotation_b: Optional[Sequence[float]] = None,
    conformal_spin_a: Optional[Sequence[float]] = None,
    conformal_spin_b: Optional[Sequence[float]] = None,
    excision_spin_a: Optional[Sequence[float]] = None,
    excision_spin_b: Optional[Sequence[float]] = None,
    center_of_mass_offset: Sequence[float] = [0.0, 0.0, 0.0],
    linear_velocity: Sequence[float] = [0.0, 0.0, 0.0],
    # Resolution
    refinement_level: int = 1,
    polynomial_order: int = 9,
    # Scheduling options
    id_input_file_template: Union[str, Path] = ID_INPUT_FILE_TEMPLATE,
    control: bool = False,
    evolve: bool = False,
    eccentricity_control: bool = False,
    negative_expansion_bc: bool = True,
    run_convergence_tests: bool = False,
    numeric_initial_guess: bool = False,
    numeric_initial_guess_in_tests: bool = False,
    elliptic_absolute_residual: Optional[float] = None,
    elliptic_max_iterations: Optional[int] = None,
    isolated_horizon_lapse: bool = False,
    monopole_guess: bool = False,
    background_weights: Optional[str] = None,
    numeric_initial_guess_max_control_residual: Optional[float] = None,
    numeric_initial_guess_max_excision_move: Optional[float] = None,
    numeric_initial_guess_fallback: bool = False,
    control_broyden_update: str = "paper",
    control_globalization: str = "none",
    control_max_step: Optional[float] = None,
    control_globalization_fallback: str = "reset",
    control_uphill_detection: bool = False,
    control_trust_region_internal_doubling: bool = False,
    control_trust_region_step: str = "dogleg",
    control_infeasible_step: str = "shorten",
    control_initial_finite_difference: bool = False,
    control_near_singular_step: str = "none",
    control_condition_threshold: Optional[float] = None,
    initial_guess_file_glob: Optional[str] = None,
    pipeline_dir: Optional[Union[str, Path]] = None,
    run_dir: Optional[Union[str, Path]] = None,
    segments_dir: Optional[Union[str, Path]] = None,
    out_file_name: str = "spectre.out",
    **scheduler_kwargs,
):
    """Generate initial data for a BBH simulation.

    Parameters for the initial data will be inserted into the
    'id_input_file_template'. The remaining options are forwarded to the
    'schedule' command. See 'schedule' docs for details.

    The 'target_params' are the parameters that the simulation should converge
    to. These values will never change during the simulation. Two control loops
    will try to drive the simulation towards these values, i.e., ID control
    (enable with 'control=True') and eccentricity control (enable with
    'eccentricity_control=True').

    ## ID control

    The ID control loop adjusts the conformal masses and spins to drive the
    horizon masses and spins to the specified values in a series of consecutive
    initial data solves. See 'support.Pipelines.Bbh.ControlId' for details. If
    unspecified, initial guesses for the conformal masses and horizon rotations
    are computed from fits to the converged values over a range of mass ratios
    and spins. The spins of the Kerr backgrounds, 'conformal_spin_a' and
    'conformal_spin_b', default to the target spins; the control loop keeps
    them fixed.

    ## Eccentricity control

    The eccentricity control loop adjusts the orbital parameters (initial
    coordinate separation D_0, orbital angular velocity Omega_0, and radial
    expansion velocity adot_0) to drive the eccentricity to the specified value
    in a series of short evolutions. See
    'support.Pipelines.Bbh.EccentricityControl' for details. If unspecified,
    initial guesses for the orbital parameters are obtained with the function
    'initial_orbital_parameters' in
    'SimulationSupport.EccentricityControl.InitialOrbitalParameters'.

    Scheduling options:
      id_input_file_template: Input file template where parameters are inserted.
      control: If set to True, a postprocessing control loop will adjust the
        input parameters to drive the horizon masses and spins to the specified
        values. If set to False, the horizon masses and spins in the generated
        data will differ from the input parameters. (default: False)
      evolve: Set to True to evolve the initial data after generation.
      eccentricity_control: If set to True, an eccentricity reduction script is
        run on the initial data to correct the initial orbital parameters.
      negative_expansion_bc: If set to True, the excision boundaries are set to
        be inside of the apparent horizons. This helps to find horizons and
        start an evolution from the initial data without extrapolation.
        (default: True)
      run_convergence_tests: If set to True, run resolution convergence tests
        in the control loop. A test before the control loop selects the
        polynomial order, and a test after the control loop checks that it was
        appropriate. See 'support.Pipelines.Bbh.ControlId' for details.
        (default: False)
      numeric_initial_guess: If set to True, every solve of the control loop
        after the first starts from the solution of the previous solve instead
        of the superposed Kerr-Schild background. The volume data then also
        holds the fields the next solve imports. (default: False)
      numeric_initial_guess_in_tests: If set to True, every solve of the
        convergence tests starts from the solution at the nearest polynomial
        order that is already solved instead of the background. The volume data
        then also holds the fields the next solve imports. (default: False)
      elliptic_absolute_residual: Absolute residual at which the elliptic
        solver's Newton iterations stop. The linear solver's absolute residual
        is set ten times smaller. Every solve of the control loop and of the
        convergence tests uses it. (default: None, i.e., the input file
        template's values, 1e-8 and 1e-9)
      elliptic_max_iterations: Maximum number of the elliptic solver's Newton
        iterations, in every solve of the control loop and of the convergence
        tests. (default: None, i.e., the input file template's, 40)
      isolated_horizon_lapse: Set the excision lapse condition of both holes to
        each hole's isolated Kerr lapse instead of the superposed background
        lapse, in every solve of the control loop and the convergence tests.
        (default: False, the superposed lapse)
      background_weights: Weights of the two holes in the superposed
        background, in every solve (see 'background_weights_parameters').
        "gaussian": the Gaussians. "tanh:width=<w>" or
        "tanh:width_base=<s>,width_power=<k>" (optionally ",center=<f>"): a
        tanh step. "two-scale" (optionally ":radius=<R/D>,width=<fraction of
        the radius>,exclusion=<multiple of the excision radius>"). (default:
        None, the Gaussians)
      monopole_guess: Start every solve that does not start from a
        previous solution from the superposed background plus the
        monopoles M / 2r of the target masses that its windows remove
        (SolveXcts' 'MonopoleGuess'), instead of the background alone.
        (default: False, the background)
      numeric_initial_guess_max_control_residual: With 'numeric_initial_guess',
        start a solve of the control loop from the previous solution only if
        the control residual of the previous solve is below this value,
        otherwise from the background. See 'support.Pipelines.Bbh.ControlId'.
        (default: None, i.e., no condition on the control residual)
      numeric_initial_guess_max_excision_move: With 'numeric_initial_guess',
        start a solve of the control loop from the previous solution only if
        the new domain reaches less deep than this fraction of the excision
        radii into the old excisions. See 'support.Pipelines.Bbh.ControlId'.
        (default: None, i.e., no condition on the excision move)
      numeric_initial_guess_fallback: With 'numeric_initial_guess', redo a
        solve of the control loop that started from the previous solution
        from the background if it fails. See 'support.Pipelines.Bbh.ControlId'.
        (default: False)
      control_broyden_update: How Broyden's method of the control loop
        updates the Jacobian, 'paper' or 'secant'. See
        'support.Pipelines.Bbh.ControlId'. (default: 'paper')
      control_globalization: Globalization of the steps of the control loop,
        'none', 'line_search' or 'trust_region'. See
        'support.Pipelines.Bbh.ControlId'. (default: 'none')
      control_max_step: Longest step of the scaled free data of the control
        loop's globalization. See 'support.Pipelines.Bbh.ControlId'.
        (default: None, Numerical Recipes' bound)
      control_globalization_fallback: What the control loop's globalization
        does when it finds no acceptable step, 'reset' or 'finite_difference'.
        See 'support.Pipelines.Bbh.ControlId'. (default: 'reset')
      control_uphill_detection: Go to that fallback as soon as two rejected
        solves show an uphill direction. See 'support.Pipelines.Bbh.ControlId'.
        (default: False)
      control_trust_region_internal_doubling: With the 'trust_region', try
        twice the radius with the same model after a step that the model
        predicted well (Dennis & Schnabel's internal doubling). See
        'support.Pipelines.Bbh.ControlId'. (default: False)
      control_trust_region_step: Step of the 'trust_region', 'dogleg' or
        'hook' (Dennis & Schnabel's locally constrained optimal step). See
        'support.Pipelines.Bbh.ControlId'. (default: 'dogleg')
      control_infeasible_step: What a globalization does with a trial point
        outside the domain, 'shorten' or 'reject'. See
        'support.Pipelines.Bbh.ControlId'. (default: 'shorten')
      control_initial_finite_difference: Before the first step of the control
        loop, recompute the columns of the initial Jacobian that dominate its
        Newton step by finite differences. See
        'support.Pipelines.Bbh.ControlId'. (default: False)
      control_near_singular_step: Safeguard of the globalization's Newton
        step when the scaled Jacobian is nearly singular, 'none',
        'levenberg_marquardt' or 'truncated_svd'. See
        'support.Pipelines.Bbh.ControlId'. (default: 'none')
      control_condition_threshold: Condition number of the scaled Jacobian
        above which that safeguard acts. (default: None, Dennis & Schnabel's
        macheps^(-1/2))
      initial_guess_file_glob: Volume data files of a previous solve to
        interpolate the initial guess of this solve from. If not set, the
        initial guess is the background. Set by the control loop when
        'numeric_initial_guess' is True.
      pipeline_dir: Directory of the simulation, in which the pipeline
        creates its runs. Required when 'evolve' is set to True. The initial
        data runs in the 'ID' directory of the next eccentricity-control
        iteration, e.g. 'Ecc0/ID/0000_InitialData'.
      run_dir: Directory where the initial data is generated. Mutually exclusive
        with 'pipeline_dir'.
      segments_dir: Directory in which the initial-data run is created. Every
        run of the control loop is a new segment in it. Mutually exclusive with
        'pipeline_dir' and 'run_dir'.
      out_file_name: Optional. Name of the log file. (Default: "spectre.out")
    """
    logger.warning(
        "The BBH pipeline is still experimental. Please review the"
        " generated input files."
    )

    # Resolve directories
    if pipeline_dir:
        pipeline_dir = Path(pipeline_dir).resolve()
    if evolve:
        assert pipeline_dir is not None, (
            "Specify a '--pipeline-dir' / '-d' to evolve the initial data."
            " Don't specify a '--run-dir' / '-o' because it will be created in"
            " the 'pipeline_dir' automatically."
        )
        assert run_dir is None and segments_dir is None, (
            "Specify the '--pipeline-dir' / '-d' rather than '--run-dir' / '-o'"
            " or '--segments-dir' / '-O' when evolving the initial data."
            " Directories for the initial data, evolution, etc will be created"
            " in the 'pipeline_dir' automatically."
        )
    # If there is a pipeline directory, set the segments directory as well. The
    # initial data starts a new eccentricity-control iteration.
    if pipeline_dir and not run_dir and not segments_dir:
        segments_dir = EccIteration.next(pipeline_dir).id_dir
    if control:
        # Every run of the control loop is a segment, so the initial data runs
        # in a segment rather than directly in the 'run_dir'
        if run_dir and not segments_dir:
            segments_dir = run_dir
            run_dir = None
        # Collect the logs of all runs in the control loop in a single file
        out_file_name = f"../{out_file_name}"

    # Determine orbital parameters
    if (
        separation is None
        or orbital_angular_velocity is None
        or radial_expansion_velocity is None
    ):
        separation, orbital_angular_velocity, radial_expansion_velocity = (
            initial_orbital_parameters(
                target_params,
                separation=separation,
                orbital_angular_velocity=orbital_angular_velocity,
                radial_expansion_velocity=radial_expansion_velocity,
            )
        )
    if eccentricity_control:
        assert (
            target_params["Eccentricity"] is not None
        ), "For eccentricity control the target eccentricity must be set."

    # Initial guesses for the free data, fit to the converged free data of BBH
    # initial data covering q = 1 to 1e6 and chi = 0 to 0.999, with both the
    # negative-expansion and the zero-expansion excision boundary conditions.
    #
    # The mass and rotation factors share a parallel structure: the factor of
    # the larger black hole depends on log10(q), and the factor of the smaller
    # black hole on (1 - 1/q), so it saturates at an isolated-black-hole
    # plateau as q -> infinity. Both factors have the same q = 1 limit, so the
    # guesses are symmetric under exchange of the black holes at equal mass.
    q = max(target_params["MassA"] / target_params["MassB"], 1.0)
    log10q = np.log10(q)
    if conformal_mass_a is None:
        chi_a_sq = np.dot(
            np.asarray(target_params["DimensionlessSpinA"]),
            np.asarray(target_params["DimensionlessSpinA"]),
        )
        conformal_mass_a = (
            0.826 + 0.012 * log10q + 0.021 * chi_a_sq
        ) * target_params["MassA"]
    if conformal_mass_b is None:
        chi_b_sq = np.dot(
            np.asarray(target_params["DimensionlessSpinB"]),
            np.asarray(target_params["DimensionlessSpinB"]),
        )
        conformal_mass_b = (
            0.826 + 0.134 * (1.0 - 1.0 / q) + 0.021 * chi_b_sq
        ) * target_params["MassB"]

    # The apparent-horizon boundary condition needs the horizon rotation. For
    # a Kerr black hole with the conformal mass Mbar it would be
    #
    #     Omega_Kerr = -chi / (2 * Mbar * (1 + sqrt(1 - chi^2))).
    #
    # The converged horizon rotation deviates from this at high spins by a
    # factor f that depends on the boundary condition, so we set
    # Omega = f * Omega_Kerr with
    #
    #     f = 1 + chi^2 (alpha + beta * g(q) + gamma * chi^2),
    #
    # where alpha and gamma are shared between the black holes and
    # g_A = log10(q) and g_B = 1 - 1/q.
    if horizon_rotation_a is None:
        chi_a = np.asarray(target_params["DimensionlessSpinA"])
        chi_a_sq = float(np.dot(chi_a, chi_a))
        if negative_expansion_bc:
            rotation_initial_guess_factor = 1.0 + chi_a_sq * (
                0.341 + 0.018 * log10q - 0.496 * chi_a_sq
            )
        else:
            rotation_initial_guess_factor = 1.0 + chi_a_sq * (
                -0.399 + 0.016 * log10q + 0.234 * chi_a_sq
            )
        horizon_rotation_a = (
            -rotation_initial_guess_factor
            * 0.5
            * chi_a
            / (conformal_mass_a * (1.0 + np.sqrt(1 - chi_a_sq)))
        )
    if horizon_rotation_b is None:
        chi_b = np.asarray(target_params["DimensionlessSpinB"])
        chi_b_sq = float(np.dot(chi_b, chi_b))
        if negative_expansion_bc:
            rotation_initial_guess_factor = 1.0 + chi_b_sq * (
                0.341 + 0.074 * (1.0 - 1.0 / q) - 0.496 * chi_b_sq
            )
        else:
            rotation_initial_guess_factor = 1.0 + chi_b_sq * (
                -0.399 + 0.059 * (1.0 - 1.0 / q) + 0.234 * chi_b_sq
            )
        horizon_rotation_b = (
            -rotation_initial_guess_factor
            * 0.5
            * chi_b
            / (conformal_mass_b * (1.0 + np.sqrt(1 - chi_b_sq)))
        )

    # Determine initial data parameters from options
    id_params = id_parameters(
        conformal_mass_a=conformal_mass_a,
        conformal_mass_b=conformal_mass_b,
        horizon_rotation_a=horizon_rotation_a,
        horizon_rotation_b=horizon_rotation_b,
        separation=separation,
        orbital_angular_velocity=orbital_angular_velocity,
        radial_expansion_velocity=radial_expansion_velocity,
        center_of_mass_offset=center_of_mass_offset,
        linear_velocity=linear_velocity,
        refinement_level=refinement_level,
        polynomial_order=polynomial_order,
        negative_expansion_bc=negative_expansion_bc,
        target_params=target_params,
        conformal_spin_a=conformal_spin_a,
        conformal_spin_b=conformal_spin_b,
        excision_spin_a=excision_spin_a,
        excision_spin_b=excision_spin_b,
        background_weights=background_weights,
    )
    logger.debug(f"Initial data parameters: {pretty_repr(id_params)}")

    # Store target parameters in the input file
    id_params["TargetParams"] = yaml.safe_dump(
        {"TargetParams": target_params}
    ).strip()

    # Schedule!
    return schedule(
        id_input_file_template,
        **id_params,
        **scheduler_kwargs,
        control=control,
        evolve=evolve,
        eccentricity_control=eccentricity_control,
        negative_expansion_bc=negative_expansion_bc,
        run_convergence_tests=run_convergence_tests,
        numeric_initial_guess=numeric_initial_guess,
        numeric_initial_guess_in_tests=numeric_initial_guess_in_tests,
        elliptic_absolute_residual=elliptic_absolute_residual,
        elliptic_max_iterations=elliptic_max_iterations,
        isolated_horizon_lapse=isolated_horizon_lapse,
        monopole_guess=monopole_guess,
        background_weights=background_weights,
        # Masses of the monopole guess: the target masses, left (B) and
        # right (A)
        MonopoleMassLeft=target_params["MassB"],
        MonopoleMassRight=target_params["MassA"],
        numeric_initial_guess_max_control_residual=(
            numeric_initial_guess_max_control_residual
        ),
        numeric_initial_guess_max_excision_move=(
            numeric_initial_guess_max_excision_move
        ),
        numeric_initial_guess_fallback=numeric_initial_guess_fallback,
        control_broyden_update=control_broyden_update,
        control_globalization=control_globalization,
        control_max_step=control_max_step,
        control_globalization_fallback=control_globalization_fallback,
        control_uphill_detection=control_uphill_detection,
        control_trust_region_internal_doubling=(
            control_trust_region_internal_doubling
        ),
        control_trust_region_step=control_trust_region_step,
        control_infeasible_step=control_infeasible_step,
        control_initial_finite_difference=control_initial_finite_difference,
        control_near_singular_step=control_near_singular_step,
        control_condition_threshold=control_condition_threshold,
        initial_guess_file_glob=initial_guess_file_glob,
        pipeline_dir=pipeline_dir,
        run_dir=run_dir,
        segments_dir=segments_dir,
        out_file_name=out_file_name,
    )


@click.command(name="generate-id", help=generate_id.__doc__)
@click.option(
    "--mass-ratio",
    "-q",
    type=click.FloatRange(1.0, None),
    help="Mass ratio of the binary, defined as q = M_A / M_B >= 1.",
    required=True,
)
@click.option(
    "--dimensionless-spin-A",
    "--chi-A",
    type=click.FloatRange(-1.0, 1.0),
    nargs=3,
    help="Dimensionless spin of the larger black hole, chi_A.",
    required=True,
)
@click.option(
    "--dimensionless-spin-B",
    "--chi-B",
    type=click.FloatRange(-1.0, 1.0),
    nargs=3,
    help="Dimensionless spin of the smaller black hole, chi_B.",
    required=True,
)
# Orbital parameters
@click.option(
    "--separation",
    "-D",
    type=click.FloatRange(0.0, None, min_open=True),
    help="Coordinate separation D of the black holes.",
)
@click.option(
    "--orbital-angular-velocity",
    "-w",
    type=float,
    help="Orbital angular velocity Omega_0.",
)
@click.option(
    "--radial-expansion-velocity",
    "-a",
    type=float,
    help=(
        "Radial expansion velocity adot0 which is radial velocity over radius."
    ),
)
@click.option(
    "--eccentricity",
    "-e",
    type=click.FloatRange(0.0, 1.0),
    help=(
        "Eccentricity of the orbit. Specify together with _one_ of the other"
        " orbital parameters. Currently only an eccentricity of 0 is supported"
        " (circular orbit)."
    ),
)
@click.option(
    "--eccentricity-abs-tol",
    type=click.FloatRange(0.0, 1.0),
    default=DEFAULT_TARGET_PARAMS["EccentricityAbsoluteTolerance"],
    show_default=True,
    help="Absolute tolerance for eccentricity control.",
)
@click.option(
    "--mean-anomaly-fraction",
    "-l",
    type=click.FloatRange(0.0, 1.0, max_open=True),
    help=(
        "Mean anomaly of the orbit divided by 2 pi, so it is a number between 0"
        " and 1. The value 0 corresponds to the pericenter of the orbit"
        " (closest approach), and the value 0.5 corresponds to the apocenter of"
        " the orbit (farthest distance)."
    ),
)
@click.option(
    "--num-orbits",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Number of orbits until merger. Specify together with a zero"
        " eccentricity to compute initial orbital parameters for a circular"
        " orbit."
    ),
)
@click.option(
    "--time-to-merger",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Time to merger. Specify together with a zero eccentricity to compute"
        " initial orbital parameters for a circular orbit."
    ),
)
# Resolution
@click.option(
    "--evolution-lev",
    "--lev",
    type=int,
    help=(
        "Resolution level for the evolution. See 'start-inspiral' for details."
    ),
    default=1,
    show_default=True,
)
@click.option(
    "--refinement-level",
    "-L",
    type=click.IntRange(0, None),
    help="h-refinement level for the initial data.",
    default=1,
    show_default=True,
)
@click.option(
    "--polynomial-order",
    "-P",
    type=click.IntRange(1, None),
    help="p-refinement level for the initial data.",
    default=9,
    show_default=True,
)
# Scheduling options
@click.option(
    "--id-input-file-template",
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    default=ID_INPUT_FILE_TEMPLATE,
    help="Input file template for the initial data.",
    show_default=True,
)
@click.option(
    "--control/--no-control",
    default=True,
    show_default=True,
    help="Control BBH physical parameters.",
)
@click.option(
    "--evolve",
    is_flag=True,
    help=(
        "Evolve the initial data after generation. When this flag"
        "is specified, you must also specify a pipeline directory (-d),"
        "instead of a run directory (-o)."
    ),
)
@click.option(
    "--eccentricity-control",
    is_flag=True,
    help=(
        "Perform eccentricity reduction script that finds current eccentricity"
        "and better guesses for the input orbital parameters."
    ),
)
@click.option(
    "--negative-expansion-bc/--no-negative-expansion-bc",
    default=True,
    show_default=True,
    help=(
        "Use negative expansion boundary condition so that the excision"
        "boundaries are inside of the apparent horizons. This helps to find"
        "horizons and start an evolution from the initial data without"
        "extrapolation."
    ),
)
@click.option(
    "--run-convergence-tests",
    is_flag=True,
    help=(
        "Run resolution convergence tests in the control loop. A test before"
        " the control loop selects the polynomial order, and a test after the"
        " control loop checks that it was appropriate."
    ),
)
@click.option(
    "--numeric-initial-guess",
    is_flag=True,
    help=(
        "Start every solve of the control loop after the first from the"
        " solution of the previous solve instead of the background."
    ),
)
@click.option(
    "--numeric-initial-guess-in-tests",
    is_flag=True,
    help=(
        "Start every solve of the convergence tests from the solution at the"
        " nearest polynomial order that is already solved instead of the"
        " background."
    ),
)
@click.option(
    "--elliptic-absolute-residual",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Absolute residual at which the elliptic solver's Newton iterations"
        " stop, in every solve of the control loop and the convergence tests."
        " The linear solver's is set ten times smaller."
    ),
    show_default="the input file template's, 1e-8",
)
@click.option(
    "--isolated-horizon-lapse",
    is_flag=True,
    help=(
        "Set the excision lapse condition of both holes to each hole's"
        " isolated Kerr lapse instead of the superposed background lapse,"
        " in every solve of the control loop and the convergence tests."
    ),
)
@click.option(
    "--background-weights",
    help=(
        "Weights of the two holes in the superposed background, in every"
        " solve. 'gaussian' (default): the Gaussians of width 0.6 times the"
        " distance to the L1 point. 'tanh:width=<w>' or"
        " 'tanh:width_base=<s>,width_power=<k>': steps 1/2 - 1/2 tanh((r - c)"
        " / sigma) with c = 0.6 times the distance to the Newtonian L1 point"
        " (another factor with ',center=<f>') and sigma = w * c or sigma = s"
        " * D * (M / D)^k. 'two-scale': each"
        " hole out to 10 D and removed within 4 excision radii of the other"
        " (change with ':radius=<R/D>,width=<fraction of the"
        " radius>,exclusion=<multiple of the excision radius>')."
    ),
)
@click.option(
    "--monopole-guess",
    is_flag=True,
    help=(
        "Start every solve that does not start from a previous"
        " solution from the superposed background plus the monopoles"
        " M / 2r of the target masses that its windows remove,"
        " instead of the background alone."
    ),
)
@click.option(
    "--elliptic-max-iterations",
    type=click.IntRange(1, None),
    help=(
        "Maximum number of the elliptic solver's Newton iterations, in every"
        " solve of the control loop and the convergence tests."
    ),
    show_default="the input file template's, 40",
)
@click.option(
    "--numeric-initial-guess-max-control-residual",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "With '--numeric-initial-guess', start a solve of the control loop"
        " from the previous solution only if the control residual of the"
        " previous solve is below this value, otherwise from the background."
    ),
    show_default="no condition",
)
@click.option(
    "--numeric-initial-guess-max-excision-move",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "With '--numeric-initial-guess', start a solve of the control loop"
        " from the previous solution only if the new domain reaches less deep"
        " than this fraction of the excision radii into the old excisions,"
        " otherwise from the background."
    ),
    show_default="no condition",
)
@click.option(
    "--numeric-initial-guess-fallback",
    is_flag=True,
    help=(
        "With '--numeric-initial-guess', redo a solve of the control loop"
        " that started from the previous solution from the background if it"
        " fails (a full Newton step raises the residual more than tenfold, the"
        " Newton solver doesn't converge, or the solve fails)."
    ),
)
@click.option(
    "--control-broyden-update",
    type=click.Choice(["paper", "secant"]),
    default="paper",
    show_default=True,
    help=(
        "How Broyden's method of the control loop updates the Jacobian:"
        " 'paper' assumes full Newton steps, 'secant' is the general form of"
        " Numerical Recipes (Eq. 9.7.17) with a noise guard and a stop on steps"
        " that change no residual measurably."
    ),
)
@click.option(
    "--control-globalization",
    type=click.Choice(["none", "line_search", "trust_region"]),
    default="none",
    show_default=True,
    help=(
        "Globalization of the steps of the control loop: a line search or a"
        " trust region on |F|^2 / 2, which rejects (and re-solves) steps that"
        " don't improve the control residual."
    ),
)
@click.option(
    "--control-max-step",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Longest step of the scaled free data of the control loop's"
        " globalization."
    ),
    show_default="Numerical Recipes' bound",
)
@click.option(
    "--control-globalization-fallback",
    type=click.Choice(["reset", "finite_difference"]),
    default="reset",
    show_default=True,
    help=(
        "What the control loop's globalization does when it finds no"
        " acceptable step: reset the Jacobian, or recompute some of its"
        " columns by finite differences."
    ),
)
@click.option(
    "--control-uphill-detection",
    is_flag=True,
    help=(
        "Go to the globalization's fallback as soon as two rejected solves"
        " show an uphill direction."
    ),
)
@click.option(
    "--control-trust-region-internal-doubling",
    is_flag=True,
    help=(
        "With the trust region, try twice the radius with the same model after"
        " a step that the model predicted well (Dennis & Schnabel's internal"
        " doubling)."
    ),
)
@click.option(
    "--control-trust-region-step",
    type=click.Choice(["dogleg", "hook"]),
    default="dogleg",
    show_default=True,
    help=(
        "Step of the trust region: the dogleg, or the hook"
        " (Levenberg-Marquardt) step that minimizes the linear model in the"
        " trust region exactly (Dennis & Schnabel, Sec. 6.4.1)."
    ),
)
@click.option(
    "--control-infeasible-step",
    type=click.Choice(["shorten", "reject"]),
    default="shorten",
    show_default=True,
    help=(
        "What a globalization does with a trial point outside the domain:"
        " shorten the step by the step-size constraints, or reject the trial"
        " before its solve and shorten the line search or the trust region."
    ),
)
@click.option(
    "--control-initial-finite-difference",
    is_flag=True,
    help=(
        "Before the first step of the control loop, recompute the columns of"
        " the initial Jacobian that dominate its Newton step by finite"
        " differences (one solve each)."
    ),
)
@click.option(
    "--control-near-singular-step",
    type=click.Choice(["none", "levenberg_marquardt", "truncated_svd"]),
    default="none",
    show_default=True,
    help=(
        "Safeguard of the control loop's Newton step when the scaled Jacobian"
        " is nearly singular: a Levenberg-Marquardt step, or a truncated-SVD"
        " step that leaves out the nearly null directions."
    ),
)
@click.option(
    "--control-condition-threshold",
    type=click.FloatRange(1.0, None, min_open=True),
    help=(
        "Condition number of the scaled Jacobian above which the near-singular"
        " safeguard acts."
    ),
    show_default="Dennis & Schnabel's macheps^(-1/2)",
)
@click.option(
    "--pipeline-dir",
    "-d",
    type=click.Path(
        writable=True,
        path_type=Path,
    ),
    help="Directory of the simulation, in which the pipeline creates its runs.",
)
@scheduler_options
def generate_id_command(
    mass_ratio,
    dimensionless_spin_a,
    dimensionless_spin_b,
    separation,
    orbital_angular_velocity,
    radial_expansion_velocity,
    eccentricity,
    eccentricity_abs_tol,
    mean_anomaly_fraction,
    num_orbits,
    time_to_merger,
    evolution_lev,
    **kwargs,
):
    _rich_traceback_guard = True  # Hide traceback until here
    target_params = {
        "MassRatio": mass_ratio,
        "MassA": mass_ratio / (1.0 + mass_ratio),
        "MassB": 1.0 / (1.0 + mass_ratio),
        "DimensionlessSpinA": dimensionless_spin_a,
        "DimensionlessSpinB": dimensionless_spin_b,
        "Eccentricity": eccentricity,
        "EccentricityAbsoluteTolerance": eccentricity_abs_tol,
        "MeanAnomalyFraction": mean_anomaly_fraction,
        "NumOrbits": num_orbits,
        "TimeToMerger": time_to_merger,
        "CenterOfMass": [0.0, 0.0, 0.0],
        "AdmLinearMomentum": [0.0, 0.0, 0.0],
        "EvolutionLev": evolution_lev,
    }
    if kwargs["eccentricity_control"]:
        # Only circular orbits are currently supported for eccentricity control,
        # so set target eccentricity to zero
        target_params["Eccentricity"] = 0.0

    generate_id(
        target_params,
        separation=separation,
        orbital_angular_velocity=orbital_angular_velocity,
        radial_expansion_velocity=radial_expansion_velocity,
        **kwargs,
    )


if __name__ == "__main__":
    generate_id_command(help_option_names=["-h", "--help"])
