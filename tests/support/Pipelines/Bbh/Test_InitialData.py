# Distributed under the MIT License.
# See LICENSE.txt for details.

import logging
import shutil
import unittest
from pathlib import Path

import numpy as np
import numpy.testing as npt
import yaml
from click.testing import CliRunner

from spectre.Informer import unit_test_build_path
from spectre.Pipelines.Bbh.InitialData import (
    MIN_SHELL_THICKNESS,
    L1_distance,
    background_weights_parameters,
    generate_id,
    generate_id_command,
    id_parameters,
    newtonian_L1_distance,
)
from spectre.support.Logging import configure_logging


class TestInitialData(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(
            unit_test_build_path(), "support/Pipelines/Bbh/InitialData"
        )
        shutil.rmtree(self.test_dir, ignore_errors=True)
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir = Path(unit_test_build_path(), "../../bin").resolve()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_generate_id(self):
        params = id_parameters(
            conformal_mass_a=0.6,
            conformal_mass_b=0.4,
            horizon_rotation_a=[-0.04, -0.08, -0.1],
            horizon_rotation_b=[-0.3, -0.4, -0.4],
            center_of_mass_offset=[0.1, 0.2, 0.3],
            linear_velocity=[0.1, 0.2, 0.3],
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            refinement_level=1,
            polynomial_order=5,
            negative_expansion_bc=True,
            target_params={
                "MassA": 0.6,
                "MassB": 0.4,
                "DimensionlessSpinA": [0.1, 0.2, 0.3],
                "DimensionlessSpinB": [0.4, 0.5, 0.6],
            },
        )
        self.assertEqual(params["ConformalMassRight"], 0.6)
        self.assertEqual(params["ConformalMassLeft"], 0.4)
        self.assertEqual(params["XRight"], 8.0 + 0.1)
        self.assertEqual(params["XLeft"], -12.0 + 0.1)
        self.assertEqual(
            [params[f"CenterOfMassOffset_{yz}"] for yz in "yz"],
            [0.2, 0.3],
        )
        self.assertEqual(
            [params[f"LinearVelocity_{xyz}"] for xyz in "xyz"],
            [0.1, 0.2, 0.3],
        )
        self.assertAlmostEqual(params["ExcisionRadiusRight"], 1.07546791205)
        self.assertAlmostEqual(params["ExcisionRadiusLeft"], 0.5504049327)
        self.assertEqual(params["OrbitalAngularVelocity"], 0.01)
        self.assertEqual(params["RadialExpansionVelocity"], -1.0e-5)
        self.assertEqual(
            [params[f"ConformalSpinRight_{xyz}"] for xyz in "xyz"],
            [0.1, 0.2, 0.3],
        )
        self.assertEqual(
            [params[f"ConformalSpinLeft_{xyz}"] for xyz in "xyz"],
            [0.4, 0.5, 0.6],
        )
        npt.assert_allclose(
            [params[f"HorizonRotationRight_{xyz}"] for xyz in "xyz"],
            [-0.04, -0.08, -0.1 + 0.01],
        )
        npt.assert_allclose(
            [params[f"HorizonRotationLeft_{xyz}"] for xyz in "xyz"],
            [-0.3, -0.4, -0.4 + 0.01],
        )
        # The shells are thick enough at this separation, so the outer radii
        # are the historical fractions of the separation
        self.assertAlmostEqual(params["ObjectAOuterRadius"], 20.0 / 3.75)
        self.assertAlmostEqual(params["ObjectBOuterRadius"], 20.0 / 3.75 / 1.5)
        self.assertAlmostEqual(params["FalloffWidthRight"], 6.479672589667676)
        self.assertAlmostEqual(params["FalloffWidthLeft"], 5.520327410332324)
        self.assertEqual(params["L"], 1)
        self.assertEqual(params["P"], 5)
        # Newtonian center of mass (without offset) is zero
        self.assertAlmostEqual(
            params["ConformalMassRight"] * (params["XRight"] - 0.1)
            + params["ConformalMassLeft"] * (params["XLeft"] - 0.1),
            0.0,
        )

    def test_conformal_spins(self):
        # The Kerr backgrounds take the target spins unless given, and a given
        # background spin changes only the background and its excision
        options = dict(
            conformal_mass_a=0.6,
            conformal_mass_b=0.4,
            horizon_rotation_a=[-0.04, -0.08, -0.1],
            horizon_rotation_b=[-0.3, -0.4, -0.4],
            center_of_mass_offset=[0.1, 0.2, 0.3],
            linear_velocity=[0.1, 0.2, 0.3],
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            refinement_level=1,
            polynomial_order=5,
            negative_expansion_bc=True,
            target_params={
                "MassA": 0.6,
                "MassB": 0.4,
                "DimensionlessSpinA": [0.0, 0.0, 0.999],
                "DimensionlessSpinB": [0.4, 0.5, 0.6],
            },
        )
        default = id_parameters(**options)
        self.assertEqual(
            id_parameters(
                **options,
                conformal_spin_a=[0.0, 0.0, 0.999],
                conformal_spin_b=[0.4, 0.5, 0.6],
            ),
            default,
        )
        background = id_parameters(
            **options, conformal_spin_a=[0.0, 0.0, 0.995]
        )
        self.assertEqual(
            [background[f"ConformalSpinRight_{xyz}"] for xyz in "xyz"],
            [0.0, 0.0, 0.995],
        )
        # r_+ = Mbar (1 + sqrt(1 - chi^2)), excised at 0.97 r_+ for high spins
        self.assertAlmostEqual(
            background["ExcisionRadiusRight"],
            0.97 * 0.6 * (1.0 + np.sqrt(1.0 - 0.995**2)),
        )
        self.assertNotAlmostEqual(
            background["ExcisionRadiusRight"], default["ExcisionRadiusRight"]
        )
        # Nothing else of object B changes
        for key in default:
            if key.startswith("ConformalSpinLeft") or key in [
                "ExcisionRadiusLeft",
                "ConformalMassLeft",
                "XLeft",
            ]:
                self.assertEqual(background[key], default[key], key)
        # An excision spin sets the excision radius instead of the background
        # spin; the background stays. Given equal to the background spin, it
        # changes nothing.
        self.assertEqual(
            id_parameters(
                **options,
                conformal_spin_a=[0.0, 0.0, 0.995],
                excision_spin_a=[0.0, 0.0, 0.995],
            ),
            background,
        )
        decoupled = id_parameters(
            **options,
            conformal_spin_a=[0.0, 0.0, 0.995],
            excision_spin_a=[0.0, 0.0, 0.999],
        )
        self.assertEqual(
            decoupled["ExcisionRadiusRight"], default["ExcisionRadiusRight"]
        )
        for key in default:
            if key not in ["ExcisionRadiusRight", "ObjectAOuterRadius"]:
                self.assertEqual(decoupled[key], background[key], key)
        decoupled_b = id_parameters(**options, excision_spin_b=[0.0, 0.0, 0.0])
        self.assertAlmostEqual(
            decoupled_b["ExcisionRadiusLeft"], 0.97 * 0.4 * 2.0
        )
        self.assertEqual(
            decoupled_b["ExcisionRadiusRight"], default["ExcisionRadiusRight"]
        )
        # Near extremality 0.97 r_+ < r_-, so the excision is halfway between
        # r_- and r_+, which is Mbar
        r_plus = 0.6 * (1.0 + np.sqrt(1.0 - 0.9999**2))
        r_minus = 0.6 * (1.0 - np.sqrt(1.0 - 0.9999**2))
        self.assertLess(0.97 * r_plus, r_minus)
        near_extremal = id_parameters(
            **options, conformal_spin_a=[0.0, 0.0, 0.9999]
        )
        self.assertAlmostEqual(near_extremal["ExcisionRadiusRight"], 0.6)
        self.assertGreater(near_extremal["ExcisionRadiusRight"], r_minus)

    def test_small_separation(self):
        mass_ratio = 1.0e4
        mass_a = mass_ratio / (1.0 + mass_ratio)
        mass_b = 1.0 / (1.0 + mass_ratio)

        def params_at(separation):
            return id_parameters(
                conformal_mass_a=0.82 * mass_a,
                conformal_mass_b=0.82 * mass_b,
                horizon_rotation_a=[0.0, 0.0, 0.0],
                horizon_rotation_b=[0.0, 0.0, 0.0],
                center_of_mass_offset=[0.0, 0.0, 0.0],
                linear_velocity=[0.0, 0.0, 0.0],
                separation=separation,
                orbital_angular_velocity=0.01,
                radial_expansion_velocity=0.0,
                refinement_level=1,
                polynomial_order=5,
                negative_expansion_bc=True,
                target_params={
                    "MassA": mass_a,
                    "MassB": mass_b,
                    "DimensionlessSpinA": [0.0, 0.0, 0.0],
                    "DimensionlessSpinB": [0.0, 0.0, 0.0],
                },
            )

        # The shells are floored at MIN_SHELL_THICKNESS excision radii
        params = params_at(5.5)
        self.assertAlmostEqual(
            params["ObjectAOuterRadius"],
            MIN_SHELL_THICKNESS * params["ExcisionRadiusRight"],
        )
        self.assertAlmostEqual(
            params["ObjectBOuterRadius"],
            MIN_SHELL_THICKNESS * params["ExcisionRadiusLeft"],
        )
        # At even smaller separations the shell around object A is clipped to
        # stay inside its cube
        with self.assertLogs(level="WARNING"):
            params = params_at(5.0)
        self.assertAlmostEqual(params["ObjectAOuterRadius"], 0.9 * 5.0 / 2.0)
        self.assertAlmostEqual(
            params["ObjectBOuterRadius"],
            MIN_SHELL_THICKNESS * params["ExcisionRadiusLeft"],
        )

    def test_extra_radial_points_clip(self):
        mass_ratio = 1.0e6
        mass_a = mass_ratio / (1.0 + mass_ratio)
        mass_b = 1.0 / (1.0 + mass_ratio)

        def params_at(polynomial_order):
            return id_parameters(
                conformal_mass_a=0.82 * mass_a,
                conformal_mass_b=0.82 * mass_b,
                horizon_rotation_a=[0.0, 0.0, 0.0],
                horizon_rotation_b=[0.0, 0.0, 0.0],
                center_of_mass_offset=[0.0, 0.0, 0.0],
                linear_velocity=[0.0, 0.0, 0.0],
                separation=20.0,
                orbital_angular_velocity=0.01,
                radial_expansion_velocity=0.0,
                refinement_level=1,
                polynomial_order=polynomial_order,
                negative_expansion_bc=True,
                target_params={
                    "MassA": mass_a,
                    "MassB": mass_b,
                    "DimensionlessSpinA": [0.0, 0.0, 0.0],
                    "DimensionlessSpinB": [0.0, 0.0, 0.0],
                },
            )

        # The extra radial points round(0.9 * ln(q)) = 12 fit below the
        # maximum of 20 points at low polynomial order
        self.assertEqual(params_at(5)["ExtraRadPoints"], 12)
        # At higher polynomial order they are clipped instead of failing
        with self.assertLogs(level="WARNING") as logs:
            params = params_at(8)
        self.assertTrue(
            any(
                "Clipping extra radial refinement p" in line
                for line in logs.output
            )
        )
        self.assertEqual(params["ExtraRadPoints"], 20 - 8 - 2)

    def test_cli(self):
        common_args = [
            "--mass-ratio",
            "1.5",
            "--chi-A",
            "0.1",
            "0.2",
            "0.3",
            "--chi-B",
            "0.4",
            "0.5",
            "0.6",
            "--separation",
            "20",
            "--orbital-angular-velocity",
            "0.01",
            "--radial-expansion-velocity",
            "-1.0e-5",
            "--refinement-level",
            "1",
            "--polynomial-order",
            "5",
            "-E",
            str(self.bin_dir / "SolveXcts"),
            "--no-schedule",
        ]
        # Not using `CliRunner.invoke()` because it runs in an isolated
        # environment and doesn't work with MPI in the container.
        try:
            generate_id_command(
                common_args
                + [
                    "-o",
                    str(self.test_dir),
                    "--no-submit",
                ]
            )
        except SystemExit as e:
            self.assertEqual(e.code, 0)
        self.assertTrue(
            (self.test_dir / "0000_InitialData/InitialData.yaml").exists()
        )
        # Test with pipeline directory
        try:
            generate_id_command(
                common_args
                + [
                    "-d",
                    str(self.test_dir / "Pipeline"),
                    "--evolve",
                    "--eccentricity-control",
                    "--run-convergence-tests",
                    "--no-submit",
                ]
            )
        except SystemExit as e:
            self.assertEqual(e.code, 0)
        with open(
            self.test_dir
            / "Pipeline/Ecc0/ID/0000_InitialData/InitialData.yaml",
            "r",
        ) as open_input_file:
            metadata = next(yaml.safe_load_all(open_input_file))
        self.assertEqual(
            metadata["TargetParams"],
            {
                "MassRatio": 1.5,
                "MassA": 0.6,
                "MassB": 0.4,
                "DimensionlessSpinA": [0.1, 0.2, 0.3],
                "DimensionlessSpinB": [0.4, 0.5, 0.6],
                "CenterOfMass": [0.0, 0.0, 0.0],
                "AdmLinearMomentum": [0.0, 0.0, 0.0],
                "Eccentricity": 0.0,
                "EccentricityAbsoluteTolerance": 1e-3,
                "MeanAnomalyFraction": None,
                "NumOrbits": None,
                "TimeToMerger": None,
                "EvolutionLev": 1,
            },
        )
        self.assertEqual(
            metadata["Next"],
            {
                "Run": "spectre.Pipelines.Bbh.PostprocessId:postprocess_id",
                "With": {
                    "id_input_file_path": "__file__",
                    "id_run_dir": "./",
                    "pipeline_dir": str(self.test_dir.resolve() / "Pipeline"),
                    "horizon_l_max": 20,
                    "control": True,
                    "control_delay": 2,
                    "control_refinement_level": 1,
                    "control_polynomial_order": 5,
                    "control_params": [
                        "MassA",
                        "MassB",
                        "DimensionlessSpinA",
                        "DimensionlessSpinB",
                        "CenterOfMass",
                        "AdmLinearMomentum",
                    ],
                    "evolve": True,
                    "eccentricity_control": True,
                    "negative_expansion_bc": True,
                    "run_convergence_tests": True,
                    "scheduler": "None",
                    "copy_executable": "None",
                    "submit_script_template": "None",
                    "submit": True,
                },
            },
        )

    def test_numeric_initial_guess(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            numeric_initial_guess=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_input_file(run_dir):
            with open(run_dir / "InitialData.yaml", "r") as open_input_file:
                return list(yaml.safe_load_all(open_input_file))

        # The first solve starts from the background, but observes the fields
        # that the next solve imports and tells the control loop to use them
        generate_id(
            target_params,
            control=True,
            run_dir=self.test_dir / "First",
            **common_kwargs,
        )
        metadata, input_file = read_input_file(
            self.test_dir / "First/0000_InitialData"
        )
        self.assertTrue(metadata["Next"]["With"]["numeric_initial_guess"])
        self.assertEqual(input_file["InitialGuess"], input_file["Background"])
        observed_fields = input_file["EventsAndTriggersAtIterations"][0][
            "Events"
        ][0]["ObserveFields"]["VariablesToObserve"]
        self.assertIn("ConformalFactorMinusOne", observed_fields)
        self.assertIn("LapseTimesConformalFactorMinusOne", observed_fields)
        self.assertIn("ShiftExcess", observed_fields)
        # A later solve of the control loop starts from the previous solve
        generate_id(
            target_params,
            control=False,
            run_dir=self.test_dir / "Next",
            initial_guess_file_glob="/previous/BbhVolume*.h5",
            **common_kwargs,
        )
        _, input_file = read_input_file(self.test_dir / "Next")
        self.assertEqual(
            input_file["InitialGuess"],
            {
                "NumericData": {
                    "FileGlob": "/previous/BbhVolume*.h5",
                    "Subgroup": "VolumeData",
                    "ObservationStep": -1,
                    "ExtrapolateIntoExcisions": True,
                }
            },
        )
        # Seeding only the convergence tests also observes the fields
        common_kwargs["numeric_initial_guess"] = False
        generate_id(
            target_params,
            control=True,
            run_dir=self.test_dir / "Tests",
            numeric_initial_guess_in_tests=True,
            **common_kwargs,
        )
        metadata, input_file = read_input_file(
            self.test_dir / "Tests/0000_InitialData"
        )
        self.assertNotIn("numeric_initial_guess", metadata["Next"]["With"])
        self.assertTrue(
            metadata["Next"]["With"]["numeric_initial_guess_in_tests"]
        )
        observed_fields = input_file["EventsAndTriggersAtIterations"][0][
            "Events"
        ][0]["ObserveFields"]["VariablesToObserve"]
        self.assertIn("ConformalFactorMinusOne", observed_fields)
        self.assertIn("LapseTimesConformalFactorMinusOne", observed_fields)

    def test_elliptic_absolute_residual(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            control=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_tolerances(run_dir):
            with open(
                run_dir / "0000_InitialData/InitialData.yaml", "r"
            ) as open_input_file:
                metadata, input_file = yaml.safe_load_all(open_input_file)
            return (
                metadata["Next"]["With"].get("elliptic_absolute_residual"),
                input_file["NonlinearSolver"]["NewtonRaphson"][
                    "ConvergenceCriteria"
                ]["AbsoluteResidual"],
                input_file["LinearSolver"]["Gmres"]["ConvergenceCriteria"][
                    "AbsoluteResidual"
                ],
            )

        # By default the input file template's tolerances are used
        generate_id(
            target_params, run_dir=self.test_dir / "Default", **common_kwargs
        )
        self.assertEqual(
            read_tolerances(self.test_dir / "Default"), (None, 1.0e-8, 1.0e-9)
        )
        # The option sets the Newton tolerance, the linear solver's ten times
        # smaller, and passes it on to the control loop
        generate_id(
            target_params,
            run_dir=self.test_dir / "Tight",
            elliptic_absolute_residual=1.0e-10,
            **common_kwargs,
        )
        self.assertEqual(
            read_tolerances(self.test_dir / "Tight"),
            (1.0e-10, 1.0e-10, 1.0e-11),
        )

    def test_elliptic_max_iterations(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            control=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_max_iterations(run_dir):
            with open(
                run_dir / "0000_InitialData/InitialData.yaml", "r"
            ) as open_input_file:
                metadata, input_file = yaml.safe_load_all(open_input_file)
            return (
                metadata["Next"]["With"].get("elliptic_max_iterations"),
                input_file["NonlinearSolver"]["NewtonRaphson"][
                    "ConvergenceCriteria"
                ]["MaxIterations"],
            )

        # By default the input file template's cap, not passed on
        generate_id(
            target_params, run_dir=self.test_dir / "Default", **common_kwargs
        )
        self.assertEqual(
            read_max_iterations(self.test_dir / "Default"), (None, 40)
        )
        # The option sets the Newton cap and passes it on to the control loop
        generate_id(
            target_params,
            run_dir=self.test_dir / "Higher",
            elliptic_max_iterations=80,
            **common_kwargs,
        )
        self.assertEqual(
            read_max_iterations(self.test_dir / "Higher"), (80, 80)
        )

    def test_isolated_horizon_lapse(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            control=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_lapse(run_dir):
            input_file_path = run_dir / "0000_InitialData/InitialData.yaml"
            lapse_lines = [
                line.strip()
                for line in input_file_path.read_text().splitlines()
                if line.strip().startswith("Lapse:")
            ]
            with open(input_file_path, "r") as open_input_file:
                metadata, _ = yaml.safe_load_all(open_input_file)
            return (
                metadata["Next"]["With"].get("isolated_horizon_lapse"),
                lapse_lines,
            )

        # By default the superposed background lapse, not passed on
        generate_id(
            target_params, run_dir=self.test_dir / "Default", **common_kwargs
        )
        self.assertEqual(
            read_lapse(self.test_dir / "Default"),
            (None, ["Lapse: *background", "Lapse: *background"]),
        )
        # The option sets each hole's own Kerr lapse and passes it on to the
        # control loop
        generate_id(
            target_params,
            run_dir=self.test_dir / "Isolated",
            isolated_horizon_lapse=True,
            **common_kwargs,
        )
        self.assertEqual(
            read_lapse(self.test_dir / "Isolated"),
            (True, ["Lapse: *kerr_right", "Lapse: *kerr_left"]),
        )

    def test_newtonian_L1_distance(self):
        # Equal masses: halfway
        self.assertAlmostEqual(newtonian_L1_distance(0.5, 0.5, 10.0), 5.0)
        # The distances from the two masses add up to the separation
        self.assertAlmostEqual(
            newtonian_L1_distance(0.9, 0.1, 8.0)
            + newtonian_L1_distance(0.1, 0.9, 8.0),
            8.0,
        )
        # A small mass: its Hill radius D (m / 3 M)^(1/3), to leading order
        small_mass = 1.0e-9
        self.assertAlmostEqual(
            newtonian_L1_distance(small_mass, 1.0, 1.0)
            / (small_mass / 3.0) ** (1.0 / 3.0),
            1.0,
            places=3,
        )
        # The force balance holds at the root
        m1, m2, separation = 100.0 / 101.0, 1.0 / 101.0, 6.0
        d = newtonian_L1_distance(m1, m2, separation)
        self.assertAlmostEqual(
            m1 / d**2 - m2 / (separation - d) ** 2,
            (m1 + m2) * (d - separation * m2 / (m1 + m2)) / separation**3,
        )
        # The fit 'L1_distance' is close to it up to mass ratios of about 10
        for mass_ratio in [1.0, 2.0, 5.0, 10.0]:
            m1, m2 = mass_ratio / (1.0 + mass_ratio), 1.0 / (1.0 + mass_ratio)
            self.assertLess(
                abs(
                    L1_distance(m1, m2, 10.0)
                    / newtonian_L1_distance(m1, m2, 10.0)
                    - 1.0
                ),
                0.04,
            )

    def test_background_weights_parameters(self):
        geometry = dict(
            mass_a=0.75,
            mass_b=0.25,
            separation=8.0,
            excision_radius_a=1.4,
            excision_radius_b=0.45,
        )
        # The Gaussians set no parameters here
        for background_weights in [None, "gaussian"]:
            self.assertEqual(
                background_weights_parameters(background_weights, **geometry),
                {"BackgroundWeights": "gaussian"},
            )
        # Tanh steps: centers at a fraction of the Newtonian L1 distances
        # (default 0.6), widths a fraction of the centers or s D (M / D)^k
        params = background_weights_parameters("tanh:width=0.25", **geometry)
        self.assertAlmostEqual(
            params["TanhStepWidthRight"], 0.25 * params["TanhStepCenterRight"]
        )
        self.assertAlmostEqual(
            params["TanhStepWidthLeft"], 0.25 * params["TanhStepCenterLeft"]
        )
        L1_dist_A = newtonian_L1_distance(0.75, 0.25, 8.0)
        params = background_weights_parameters(
            "tanh:width_base=0.05,width_power=0", **geometry
        )
        self.assertEqual(params["BackgroundWeights"], "tanh")
        self.assertAlmostEqual(params["TanhStepCenterRight"], 0.6 * L1_dist_A)
        self.assertAlmostEqual(
            params["TanhStepCenterLeft"], 0.6 * (8.0 - L1_dist_A)
        )
        self.assertAlmostEqual(params["TanhStepWidthRight"], 0.05 * 8.0)
        self.assertAlmostEqual(params["TanhStepWidthLeft"], 0.05 * 8.0)
        params = background_weights_parameters(
            "tanh:center=0.8,width_base=0.5,width_power=1", **geometry
        )
        self.assertAlmostEqual(params["TanhStepCenterRight"], 0.8 * L1_dist_A)
        self.assertAlmostEqual(params["TanhStepWidthRight"], 0.5 * 0.75)
        self.assertAlmostEqual(params["TanhStepWidthLeft"], 0.5 * 0.25)
        # Two scales: defaults and options
        self.assertEqual(
            background_weights_parameters("two-scale", **geometry),
            {
                "BackgroundWeights": "two-scale",
                "TwoScaleOuterRadius": 80.0,
                "TwoScaleOuterWidth": 20.0,
                "TwoScaleExclusionRadiusRight": 4.0 * 1.4,
                "TwoScaleExclusionRadiusLeft": 4.0 * 0.45,
            },
        )
        self.assertEqual(
            background_weights_parameters(
                "two-scale:radius=5,width=0.5,exclusion=2", **geometry
            ),
            {
                "BackgroundWeights": "two-scale",
                "TwoScaleOuterRadius": 40.0,
                "TwoScaleOuterWidth": 20.0,
                "TwoScaleExclusionRadiusRight": 2.0 * 1.4,
                "TwoScaleExclusionRadiusLeft": 2.0 * 0.45,
            },
        )
        # Errors
        with self.assertRaisesRegex(ValueError, "Unknown background weights"):
            background_weights_parameters("flat", **geometry)
        with self.assertRaisesRegex(ValueError, "Unknown options"):
            background_weights_parameters("tanh:radius=1", **geometry)
        for incomplete_widths in [
            "tanh",
            "tanh:width_base=0.1",
            "tanh:width=0.25,width_base=0.1,width_power=0",
        ]:
            with self.assertRaisesRegex(ValueError, "need either"):
                background_weights_parameters(incomplete_widths, **geometry)
        with self.assertRaisesRegex(ValueError, "inside its excision"):
            background_weights_parameters(
                "tanh:center=0.1,width_base=0.1,width_power=0", **geometry
            )

    def test_background_weights(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            control=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_weights(run_dir):
            input_file_path = run_dir / "0000_InitialData/InitialData.yaml"
            with open(input_file_path, "r") as open_input_file:
                metadata, input_file = yaml.safe_load_all(open_input_file)
            binary = input_file["Background"]["Binary"]
            return (
                metadata["Next"]["With"].get("background_weights"),
                {
                    option: binary[option]
                    for option in [
                        "FalloffWidths",
                        "TanhStepWeights",
                        "TwoScaleWeights",
                    ]
                    if option in binary
                },
            )

        # By default the Gaussians, not passed on
        generate_id(
            target_params, run_dir=self.test_dir / "Default", **common_kwargs
        )
        passed_on, weights = read_weights(self.test_dir / "Default")
        self.assertIsNone(passed_on)
        self.assertEqual(list(weights), ["FalloffWidths"])
        # The option replaces the Gaussians (left: B, right: A) and passes
        # itself on to the control loop
        L1_dist_A = newtonian_L1_distance(0.6, 0.4, 20.0)
        generate_id(
            target_params,
            run_dir=self.test_dir / "Tanh",
            background_weights="tanh:width_base=0.05,width_power=0",
            **common_kwargs,
        )
        passed_on, weights = read_weights(self.test_dir / "Tanh")
        self.assertEqual(passed_on, "tanh:width_base=0.05,width_power=0")
        self.assertEqual(list(weights), ["TanhStepWeights"])
        npt.assert_allclose(
            weights["TanhStepWeights"]["Centers"],
            [0.6 * (20.0 - L1_dist_A), 0.6 * L1_dist_A],
        )
        npt.assert_allclose(weights["TanhStepWeights"]["Widths"], [1.0, 1.0])
        generate_id(
            target_params,
            run_dir=self.test_dir / "TwoScale",
            background_weights="two-scale",
            **common_kwargs,
        )
        passed_on, weights = read_weights(self.test_dir / "TwoScale")
        self.assertEqual(passed_on, "two-scale")
        self.assertEqual(list(weights), ["TwoScaleWeights"])
        self.assertEqual(weights["TwoScaleWeights"]["OuterRadius"], 200.0)
        self.assertEqual(weights["TwoScaleWeights"]["OuterWidth"], 50.0)
        # With the monopole guess the superposition has the same weights
        generate_id(
            target_params,
            run_dir=self.test_dir / "TanhMonopole",
            background_weights="tanh:width_base=0.05,width_power=0",
            monopole_guess=True,
            **common_kwargs,
        )
        with open(
            self.test_dir / "TanhMonopole/0000_InitialData/InitialData.yaml",
            "r",
        ) as open_input_file:
            _, input_file = yaml.safe_load_all(open_input_file)
        self.assertEqual(
            input_file["InitialGuess"]["MonopoleGuess"]["Superposition"],
            input_file["Background"],
        )

    def test_monopole_guess(self):
        target_params = {
            "MassA": 0.6,
            "MassB": 0.4,
            "DimensionlessSpinA": [0.0, 0.0, 0.0],
            "DimensionlessSpinB": [0.0, 0.0, 0.0],
        }
        common_kwargs = dict(
            separation=20.0,
            orbital_angular_velocity=0.01,
            radial_expansion_velocity=-1.0e-5,
            polynomial_order=5,
            control=True,
            executable=str(self.bin_dir / "SolveXcts"),
            scheduler=None,
            submit=False,
        )

        def read_guess(run_dir):
            input_file_path = run_dir / "0000_InitialData/InitialData.yaml"
            with open(input_file_path, "r") as open_input_file:
                metadata, input_file = yaml.safe_load_all(open_input_file)
            return (
                metadata["Next"]["With"].get("monopole_guess"),
                input_file["Background"],
                input_file["InitialGuess"],
            )

        # By default the background, not passed on
        generate_id(
            target_params, run_dir=self.test_dir / "Default", **common_kwargs
        )
        passed_on, background, guess = read_guess(self.test_dir / "Default")
        self.assertIsNone(passed_on)
        self.assertEqual(guess, background)
        # The option adds the monopoles of the target masses (left: B, right:
        # A) to the background and passes it on to the control loop
        generate_id(
            target_params,
            run_dir=self.test_dir / "Monopole",
            monopole_guess=True,
            **common_kwargs,
        )
        passed_on, background, guess = read_guess(self.test_dir / "Monopole")
        self.assertTrue(passed_on)
        self.assertEqual(
            guess,
            {
                "MonopoleGuess": {
                    "Superposition": background,
                    "Masses": [0.4, 0.6],
                }
            },
        )
        # A previous solution as initial guess takes precedence
        generate_id(
            target_params,
            run_dir=self.test_dir / "FromFile",
            monopole_guess=True,
            initial_guess_file_glob="Previous/BbhVolume*.h5",
            **common_kwargs,
        )
        _, _, guess = read_guess(self.test_dir / "FromFile")
        self.assertEqual(list(guess), ["NumericData"])

    def test_numeric_initial_guess_options(self):
        common_args = [
            "--mass-ratio",
            "1.5",
            "--chi-A",
            "0.0",
            "0.0",
            "0.0",
            "--chi-B",
            "0.0",
            "0.0",
            "0.0",
            "--separation",
            "20",
            "--orbital-angular-velocity",
            "0.01",
            "--radial-expansion-velocity",
            "-1.0e-5",
            "--polynomial-order",
            "5",
            "-E",
            str(self.bin_dir / "SolveXcts"),
            "--no-schedule",
            "--no-submit",
        ]
        options = (
            "numeric_initial_guess_max_control_residual",
            "numeric_initial_guess_max_excision_move",
            "numeric_initial_guess_fallback",
        )

        def read_options(run_dir):
            with open(
                run_dir / "0000_InitialData/InitialData.yaml", "r"
            ) as open_input_file:
                metadata, _ = yaml.safe_load_all(open_input_file)
            return tuple(metadata["Next"]["With"].get(key) for key in options)

        # Not using `CliRunner.invoke()`, see 'test_cli'
        for name, extra_args, expected in (
            ("Default", [], (None, None, None)),
            (
                "Set",
                [
                    "--numeric-initial-guess",
                    "--numeric-initial-guess-max-control-residual",
                    "1e-2",
                    "--numeric-initial-guess-max-excision-move",
                    "0.05",
                    "--numeric-initial-guess-fallback",
                ],
                (1.0e-2, 0.05, True),
            ),
        ):
            try:
                generate_id_command(
                    common_args + ["-o", str(self.test_dir / name)] + extra_args
                )
            except SystemExit as e:
                self.assertEqual(e.code, 0)
            self.assertEqual(read_options(self.test_dir / name), expected)


if __name__ == "__main__":
    configure_logging(log_level=logging.DEBUG)
    unittest.main(verbosity=2)
