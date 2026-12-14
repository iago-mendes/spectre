# Distributed under the MIT License.
# See LICENSE.txt for details.

import glob
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Union

import click
import yaml

from spectre.IO.H5 import open_volfiles, select_observation
from spectre.Pipelines.Bbh.ControlId import (
    DEFAULT_BROYDEN_UPDATE,
    DEFAULT_CONTROL_DELAY,
    DEFAULT_CONVERGENCE_TEST_TOLERANCE,
    DEFAULT_GLOBALIZATION,
    DEFAULT_GLOBALIZATION_FALLBACK,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_NEAR_SINGULAR_STEP,
    DEFAULT_RESIDUAL_TOLERANCE,
    DEFAULT_STEP_SIZE_CONSTRAINTS,
    DEFAULT_TRUST_REGION_STEP,
    BroydenUpdate,
    Globalization,
    GlobalizationFallback,
    NearSingularStep,
    StepSizeConstraint,
    TargetParams,
    TrustRegionStep,
    check_elliptic_solve_converged,
    control_id,
)
from spectre.Pipelines.Bbh.FindHorizon import (
    find_horizon,
    use_excision_as_horizon,
    vec_to_string,
)
from spectre.Strahlkorper import Frame, Strahlkorper
from spectre.support.Schedule import schedule, scheduler_options
from spectre.Visualization.ReadInputFile import find_event

logger = logging.getLogger(__name__)


def postprocess_id(
    id_input_file_path: Union[str, Path],
    id_run_dir: Optional[Union[str, Path]] = None,
    horizon_l_max: int = 16,
    horizons_file: Optional[Union[str, Path]] = None,
    control: bool = True,
    control_residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    control_max_iterations: int = DEFAULT_MAX_ITERATIONS,
    control_refinement_level: int = 1,
    control_polynomial_order: int = 6,
    control_delay: int = DEFAULT_CONTROL_DELAY,
    control_params: List[TargetParams] = [],
    control_step_size_constraints: Sequence[
        StepSizeConstraint
    ] = DEFAULT_STEP_SIZE_CONSTRAINTS,
    control_broyden_update: BroydenUpdate = DEFAULT_BROYDEN_UPDATE,
    control_globalization: Globalization = DEFAULT_GLOBALIZATION,
    control_max_step: Optional[float] = None,
    control_globalization_fallback: GlobalizationFallback = (
        DEFAULT_GLOBALIZATION_FALLBACK
    ),
    control_uphill_detection: bool = False,
    control_trust_region_internal_doubling: bool = False,
    control_trust_region_step: TrustRegionStep = DEFAULT_TRUST_REGION_STEP,
    control_infeasible_step: str = "shorten",
    control_initial_finite_difference: bool = False,
    control_near_singular_step: NearSingularStep = DEFAULT_NEAR_SINGULAR_STEP,
    control_condition_threshold: Optional[float] = None,
    excision_spin_a: Optional[Sequence[float]] = None,
    excision_spin_b: Optional[Sequence[float]] = None,
    evolve: bool = False,
    eccentricity_control: bool = False,
    negative_expansion_bc: bool = True,
    pipeline_dir: Optional[Union[str, Path]] = None,
    run_convergence_tests: bool = False,
    convergence_test_tolerance: float = DEFAULT_CONVERGENCE_TEST_TOLERANCE,
    initial_convergence_test_max_polynomial_order: Optional[int] = None,
    final_convergence_test_tolerance: Optional[float] = None,
    final_convergence_test_max_polynomial_order: Optional[int] = None,
    numeric_initial_guess: bool = False,
    numeric_initial_guess_in_tests: bool = False,
    elliptic_absolute_residual: Optional[float] = None,
    elliptic_max_iterations: Optional[int] = None,
    isolated_horizon_lapse: bool = False,
    monopole_guess: bool = False,
    background_weights: Optional[str] = None,
    numeric_initial_guess_max_excision_move: Optional[float] = None,
    numeric_initial_guess_fallback: bool = False,
    numeric_initial_guess_max_control_residual: Optional[float] = None,
    require_converged_solve: bool = True,
    **scheduler_kwargs,
):
    """Postprocess initial data after generation.

    This function is called automatically after the initial data has been
    generated (see the 'Next' section in the 'InitialData.yaml' input file), or
    manually by pointing the ID_INPUT_FILE_PATH to the input file of the initial
    data run. Also specify 'id_run_dir' if the initial data was run in a
    different directory than where the input file is.

    This function does the following:

    - Check that the elliptic solve of the initial data converged (see
      'elliptic_solve_convergence' in ControlId.py). If it didn't, stop with
      an 'UnconvergedSolveError' that names the residual reached, the
      tolerances and the number of iterations, before finding horizons or
      controlling: horizons and parameters measured in an unconverged solution
      are meaningless. Note that the solver reports reaching its
      'MaxIterations' as "has converged", which is not convergence.

    - Find apparent horizons in the data to determine quantities like the masses
      and spins of the black holes. These quantities are stored in the given
      'horizons_file' in subfiles 'Ah{A,B}.dat'. In addition, the horizon
      surface coordinates and coefficients are written to the 'horizons_file' in
      subfiles 'Ah{A,B}/Coordinates' and 'Ah{A,B}/Coefficients'.

    - If 'control' is set to True, run a control loop such that masses and
      spins of the horizons match the input parameters. See ControlId.py for
      details.

    - Start the inspiral if 'evolve' is set to True.

    Arguments:
      id_input_file_path: Path to the input file of the initial data run.
      id_run_dir: Directory of the initial data run. Paths in the input file are
        relative to this directory. If not provided, the directory of the input
        file is used.
      horizon_l_max: Maximum l-mode for the horizon search.
      horizons_file: Path to the file where the horizon data is written to.
        Default is 'Horizons.h5' in the 'id_run_dir'.
      control: Control BBH physical parameters (default: True).
      control_residual_tolerance: Residual tolerance used for control.
      control_max_iterations: Maximum of iterations allowed for control.
      control_refinement_level: h-refinement used for control.
      control_polynomial_order: p-refinement used for control.
      control_delay: Minimum number of iterations before control of delayed
        parameters starts. See ControlId.py for details.
      control_params: List of parameters to control. See ControlId.py
        for details.
      control_step_size_constraints: Step-size constraints to enforce in the
        control loop, any of 'mass', 'com' and 'spin'. See ControlId.py for
        details. (Default: ['spin'])
      control_broyden_update: How Broyden's method of the control loop
        updates the Jacobian, 'paper' or 'secant'. See ControlId.py for
        details. (Default: 'paper')
      control_globalization: Globalization of the steps of the control loop,
        'none', 'line_search' or 'trust_region'. See ControlId.py for details.
        (Default: 'none')
      control_max_step: Longest step of the scaled free data of the control
        loop's globalization. See ControlId.py for details. (Default: None)
      control_globalization_fallback: What the control loop's globalization
        does when it finds no acceptable step, 'reset' or 'finite_difference'.
        See ControlId.py for details. (Default: 'reset')
      control_uphill_detection: Go to that fallback as soon as two rejected
        solves show an uphill direction. See ControlId.py. (Default: False)
      control_trust_region_internal_doubling: With the 'trust_region', try
        twice the radius with the same model after a step that the model
        predicted well (Dennis & Schnabel's internal doubling). See
        ControlId.py. (Default: False)
      control_trust_region_step: Step of the 'trust_region', 'dogleg' or
        'hook'. See ControlId.py. (Default: 'dogleg')
      control_infeasible_step: What a globalization does with a trial point
        outside the domain, 'shorten' or 'reject'. See ControlId.py.
        (Default: 'shorten')
      control_initial_finite_difference: Before the first step, recompute
        the columns of the initial Jacobian that dominate its Newton step by
        finite differences. See ControlId.py. (Default: False)
      control_near_singular_step: Safeguard of the globalization's Newton
        step when the scaled Jacobian is nearly singular, 'none',
        'levenberg_marquardt' or 'truncated_svd'. See ControlId.py.
        (Default: 'none')
      control_condition_threshold: Condition number above which that
        safeguard acts. See ControlId.py. (Default: None, Dennis & Schnabel's
        macheps^(-1/2))
      excision_spin_a: Spin that sets the excision radius of black hole A in
        every solve of the control loop, in place of its background spin. See
        'id_parameters' in InitialData.py. (Default: None, the background spin)
      excision_spin_b: Same for black hole B.
      evolve: Evolve the initial data after postprocessing (default: False).
      negative_expansion_bc: Place the excisions inside of apparent horizons.
      pipeline_dir: Directory of the simulation, in which the pipeline
        creates its runs.
        Required if 'evolve' is set to True.
      run_convergence_tests: Run resolution convergence tests in the control
        loop. See ControlId.py for details. (Default: False)
      convergence_test_tolerance: Tolerance of the convergence tests.
        (Default: 1e-5)
      final_convergence_test_tolerance: Tolerance of the convergence test
        after the control loop. (Default: the 'convergence_test_tolerance')
      initial_convergence_test_max_polynomial_order: Highest polynomial order
        of the convergence test before the control loop. See ControlId.py for
        details. (Default: 12)
      final_convergence_test_max_polynomial_order: Highest polynomial order
        that the convergence test after the control loop climbs to if none
        meets its tolerance. See ControlId.py for details. (Default: no climb)
      numeric_initial_guess: Start every solve of the control loop after the
        first from the solution of the previous solve. (Default: False)
      numeric_initial_guess_in_tests: Start every solve of the convergence
        tests from the solution at the nearest polynomial order that is already
        solved. (Default: False)
      elliptic_absolute_residual: Absolute residual at which the elliptic
        solver's Newton iterations stop in every later solve. (Default: the
        input file template's)
      elliptic_max_iterations: Maximum number of the elliptic solver's Newton
        iterations in every later solve. (Default: the input file template's)
      isolated_horizon_lapse: Set the excision lapse condition of both holes to
        each hole's isolated Kerr lapse instead of the superposed background
        lapse, in every solve of the control loop and the convergence tests.
        (Default: False)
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
        (Default: False, the background)
      numeric_initial_guess_max_excision_move: Start a control solve from the
        previous solution only if the excisions move by less than this fraction
        of their radii. See ControlId.py. (Default: None, no threshold)
      numeric_initial_guess_fallback: Redo a control solve that started from
        the previous solution from the background if it fails. See
        ControlId.py. (Default: False)
      numeric_initial_guess_max_control_residual: Start a control solve from
        the previous solution only if the control residual of the previous
        solve is below this value. See ControlId.py. (Default: None, no
        threshold)
      require_converged_solve: Stop with an error if the elliptic solve didn't
        converge (see above). Disable only to inspect an unconverged solution.
        (Default: True)
    """
    # Read input file
    with open(id_input_file_path, "r") as open_input_file:
        id_metadata, id_input_file = yaml.safe_load_all(open_input_file)
    if id_run_dir is None:
        id_run_dir = Path(id_input_file_path).resolve().parent

    # Stop if the elliptic solve didn't converge
    if require_converged_solve:
        check_elliptic_solve_converged(id_input_file, id_run_dir)

    target_params = id_metadata["TargetParams"]
    x_B, x_A = id_input_file["Background"]["Binary"]["XCoords"]
    y_offset, z_offset = id_input_file["Background"]["Binary"][
        "CenterOfMassOffset"
    ]
    id_domain = id_input_file["DomainCreator"]["BinaryCompactObject"]
    excision_radius_A = id_domain[f"ObjectA"]["InnerRadius"]
    excision_radius_B = id_domain[f"ObjectB"]["InnerRadius"]
    volfile_name = id_input_file["Observers"]["VolumeFileName"]
    id_subfile_name = find_event(
        "ObserveFields", "EventsAndTriggersAtIterations", id_input_file
    )["SubfileName"]

    # Find latest observation in output data
    id_volfiles = glob.glob(str(Path(id_run_dir) / (volfile_name + "*.h5")))
    obs_id, obs_time = select_observation(
        open_volfiles(id_volfiles, id_subfile_name), step=-1
    )

    # Find horizons and write to the output file
    if not horizons_file:
        horizons_file = Path(id_run_dir) / "Horizons.h5"
    for object_label, xcoord, excision_radius in zip(
        ["AhA", "AhB"], [x_A, x_B], [excision_radius_A, excision_radius_B]
    ):
        if negative_expansion_bc:
            _, horizon_quantities = find_horizon(
                id_volfiles,
                subfile_name=id_subfile_name,
                obs_id=obs_id,
                obs_time=obs_time,
                initial_guess=Strahlkorper[Frame.Inertial](
                    l_max=horizon_l_max,
                    radius=excision_radius * 1.5,
                    center=[xcoord, y_offset, z_offset],
                ),
                output_surfaces_file=horizons_file,
                output_coeffs_subfile=f"{object_label}/Coefficients",
                output_coords_subfile=f"{object_label}/Coordinates",
                output_reductions_file=horizons_file,
                output_quantities_subfile=object_label,
            )
        else:
            _, horizon_quantities = use_excision_as_horizon(
                id_volfiles,
                subfile_name=id_subfile_name,
                obs_id=obs_id,
                obs_time=obs_time,
                l_max=horizon_l_max,
                radius=excision_radius,
                center=[xcoord, y_offset, z_offset],
                output_reductions_file=horizons_file,
                output_quantities_subfile=object_label,
            )
        logger.info(
            f"{object_label} has mass"
            f" {horizon_quantities['ChristodoulouMass']:g} and spin"
            f" {vec_to_string(horizon_quantities['DimensionlessSpinVector'])}."
        )
    logger.info(f"Horizons found and written to {horizons_file}.")

    if control:
        last_control_run_dir = control_id(
            id_input_file_path=id_input_file_path,
            control_params=control_params,
            id_run_dir=id_run_dir,
            residual_tolerance=control_residual_tolerance,
            max_iterations=control_max_iterations,
            control_delay=control_delay,
            refinement_level=control_refinement_level,
            polynomial_order=control_polynomial_order,
            negative_expansion_bc=negative_expansion_bc,
            step_size_constraints=control_step_size_constraints,
            broyden_update=control_broyden_update,
            globalization=control_globalization,
            max_step=control_max_step,
            globalization_fallback=control_globalization_fallback,
            uphill_detection=control_uphill_detection,
            trust_region_internal_doubling=(
                control_trust_region_internal_doubling
            ),
            trust_region_step=control_trust_region_step,
            infeasible_step=control_infeasible_step,
            initial_finite_difference=control_initial_finite_difference,
            near_singular_step=control_near_singular_step,
            condition_threshold=control_condition_threshold,
            excision_spin_a=excision_spin_a,
            excision_spin_b=excision_spin_b,
            run_convergence_tests=run_convergence_tests,
            convergence_test_tolerance=convergence_test_tolerance,
            initial_convergence_test_max_polynomial_order=(
                initial_convergence_test_max_polynomial_order
            ),
            final_convergence_test_tolerance=final_convergence_test_tolerance,
            final_convergence_test_max_polynomial_order=(
                final_convergence_test_max_polynomial_order
            ),
            numeric_initial_guess=numeric_initial_guess,
            numeric_initial_guess_in_tests=numeric_initial_guess_in_tests,
            elliptic_absolute_residual=elliptic_absolute_residual,
            elliptic_max_iterations=elliptic_max_iterations,
            isolated_horizon_lapse=isolated_horizon_lapse,
            monopole_guess=monopole_guess,
            background_weights=background_weights,
            numeric_initial_guess_max_excision_move=(
                numeric_initial_guess_max_excision_move
            ),
            numeric_initial_guess_fallback=numeric_initial_guess_fallback,
            numeric_initial_guess_max_control_residual=(
                numeric_initial_guess_max_control_residual
            ),
        )
        id_run_dir = last_control_run_dir
        id_input_file_path = f"{last_control_run_dir}/InitialData.yaml"

    # Start the inspiral from the ID if requested
    if evolve:
        from spectre.Pipelines.Bbh.Inspiral import start_inspiral

        start_inspiral(
            id_input_file_path,
            id_run_dir=id_run_dir,
            id_subfile_name="VolumeData",
            continue_with_ringdown=not eccentricity_control,
            eccentricity_control=eccentricity_control,
            pipeline_dir=pipeline_dir,
            lev=target_params["EvolutionLev"],
            **scheduler_kwargs,
        )


@click.command(name="postprocess-id", help=postprocess_id.__doc__)
@click.argument(
    "id_input_file_path",
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
)
@click.option(
    "-i",
    "--id-run-dir",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        path_type=Path,
    ),
    help=(
        "Directory of the initial data run. Paths in the input file are"
        " relative to this directory."
    ),
    show_default="directory of the ID_INPUT_FILE_PATH",
)
@click.option(
    "--control",
    default=True,
    show_default=True,
    help="Control BBH physical parameters during postprocessing.",
)
@click.option(
    "--evolve",
    is_flag=True,
    help="Evolve the initial data after postprocessing.",
)
@click.option(
    "--pipeline-dir",
    "-d",
    type=click.Path(writable=True, path_type=Path),
    help="Directory of the simulation, in which the pipeline creates its runs.",
)
@click.option(
    "--horizon-l-max",
    type=click.IntRange(0, None),
    help="Maximum l-mode for the horizon search.",
    default=16,
    show_default=True,
)
@click.option(
    "--horizons-file",
    type=click.Path(writable=True, path_type=Path),
    help="Path to the file where the horizon data is written to.",
    show_default="Horizons.h5 in the ID_RUN_DIR",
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
    "--convergence-test-tolerance",
    type=float,
    default=DEFAULT_CONVERGENCE_TEST_TOLERANCE,
    show_default=True,
    help="Tolerance of the resolution convergence tests.",
)
@click.option(
    "--final-convergence-test-tolerance",
    type=float,
    help="Tolerance of the resolution convergence test after the control loop.",
    show_default="the --convergence-test-tolerance",
)
@click.option(
    "--final-convergence-test-max-polynomial-order",
    type=click.IntRange(1, None),
    help=(
        "If no polynomial order of the resolution convergence test after the"
        " control loop meets its tolerance, climb up to this polynomial order"
        " until one does."
    ),
    show_default="max(8, P + 2), i.e., no climb",
)
@click.option(
    "--elliptic-absolute-residual",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Absolute residual at which the elliptic solver's Newton iterations"
        " stop in every later solve."
    ),
    show_default="the input file template's, 1e-8",
)
@click.option(
    "--isolated-horizon-lapse",
    is_flag=True,
    help=(
        "Set the excision lapse condition of both holes to each hole's"
        " isolated Kerr lapse instead of the superposed background lapse in"
        " every later solve."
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
        "Maximum number of the elliptic solver's Newton iterations in every"
        " later solve."
    ),
    show_default="the input file template's, 40",
)
@click.option(
    "--require-converged-solve/--allow-unconverged-solve",
    default=True,
    show_default=True,
    help=(
        "Stop with an error if the elliptic solve didn't converge, before"
        " finding horizons. Allow it only to inspect an unconverged solution."
    ),
)
@scheduler_options
def postprocess_id_command(**kwargs):
    _rich_traceback_guard = True  # Hide traceback until here
    postprocess_id(**kwargs)


if __name__ == "__main__":
    postprocess_id_command(help_option_names=["-h", "--help"])
