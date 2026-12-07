# Distributed under the MIT License.
# See LICENSE.txt for details.

import logging
import os
import re
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import click
import h5py
import numpy as np
import yaml

import spectre.IO.H5 as spectre_h5
from spectre.IO.H5 import to_dataframe
from spectre.Pipelines.Bbh.InitialData import (
    TargetParams,
    generate_id,
    id_parameters,
)
from spectre.Pipelines.Bbh.TrustRegion import hook_step
from spectre.support.DirectoryStructure import Segment, list_segments

logger = logging.getLogger(__name__)

# The default tolerance is just below the effect of junk radiation on the
# controlled paramaters, which  is about 1.0e-3.
DEFAULT_RESIDUAL_TOLERANCE = 1.0e-4
DEFAULT_MAX_ITERATIONS = 30
DEFAULT_CONTROL_DELAY = 2
# Control of the asymptotic quantities (ADM mass, ADM momenta, and center of
# mass) starts only once the horizon masses and spins are within this residual
# of their targets
HORIZON_RESIDUAL_FOR_ASYMPTOTIC_CONTROL = 5.0e-3

# Step-size constraints of the control loop. Each constraint limits the step of
# the free data to a fraction alpha in [0, 1] of the quasi-Newton step:
# - mass: the step of each conformal mass is at most MAX_RELATIVE_MASS_STEP
#   times its current value.
# - com: the x-coordinate of the larger black hole stays above MIN_X_A, so the
#   black hole does not cross the origin.
# - spin: the effective spin of each black hole stays below MAX_EFFECTIVE_SPIN
#   (see 'spin_step_size_constraint').
StepSizeConstraint = Literal["mass", "com", "spin"]
STEP_SIZE_CONSTRAINTS: List[StepSizeConstraint] = ["mass", "com", "spin"]
DEFAULT_STEP_SIZE_CONSTRAINTS: Sequence[StepSizeConstraint] = ("spin",)
MAX_RELATIVE_MASS_STEP = 0.2
MIN_X_A = 1.0e-10
MAX_EFFECTIVE_SPIN = 1.0 - 1.0e-4
DEFAULT_CONVERGENCE_TEST_TOLERANCE = 1.0e-5
CONVERGENCE_TEST_MAX_POLYNOMIAL_ORDER = 12

# Broyden updates of the control's Jacobian (see 'control_id'):
# - paper: J += F_k (x) du / (du . du), exact only for full Newton steps.
# - secant: the general form of Numerical Recipes 3e, Eq. 9.7.17, with the
#   noise guard and the stop of its routine 'broydn' (Sec. 9.7.3).
BroydenUpdate = Literal["paper", "secant"]
DEFAULT_BROYDEN_UPDATE: BroydenUpdate = "paper"
# Noise floor of the scaled residuals F / f_scale for the 'secant' update.
# Re-solves of the same free data agree to 1e-9 in every scaled residual
# (largest: the small black hole's spin at mass ratio 1e6), so changes below
# 1e-8 carry no information. Numerical Recipes uses the machine epsilon,
# relative to |F|, because its F is exact to rounding.
BROYDEN_RESIDUAL_NOISE = 1.0e-8
BROYDEN_UPDATES: List[BroydenUpdate] = ["paper", "secant"]

# Globalizations of the control's quasi-Newton steps (see 'control_id'):
# - none: every step is taken, as in the papers.
# - line_search: backtracking line search on f = |F|^2 / 2 (Numerical Recipes
#   3e, Sec. 9.7.1, routine 'lnsrch').
# - trust_region: dogleg steps in a trust region (Dennis & Schnabel, Numerical
#   Methods for Unconstrained Optimization and Nonlinear Equations, Sec. 6.4).
Globalization = Literal["none", "line_search", "trust_region"]
GLOBALIZATIONS: List[Globalization] = ["none", "line_search", "trust_region"]
DEFAULT_GLOBALIZATION: Globalization = "none"
# Sufficient decrease of the line search: f_new <= f + c grad(f) . du
LINE_SEARCH_SUFFICIENT_DECREASE = 1.0e-4
# Shortest fraction of a step that the line search solves at
LINE_SEARCH_MIN_ALPHA = 1.0e-2
# A trust-region step is accepted if the ratio rho of the actual to the
# predicted reduction of f exceeds this (Dennis & Schnabel's 1e-4)
TRUST_REGION_ACCEPTANCE_RATIO = 1.0e-4
# The trust radius shrinks to this factor times the step if rho is below the
# shrink ratio, and grows by the grow factor if rho exceeds the grow ratio
# and the step reached the radius
TRUST_REGION_SHRINK_RATIO = 0.25
TRUST_REGION_SHRINK_FACTOR = 0.25
TRUST_REGION_GROW_RATIO = 0.75
TRUST_REGION_GROW_FACTOR = 2.0
# Internal doubling of the trust region (option 'trust_region_internal_doubling';
# Dennis & Schnabel, Algorithm A6.4.5 TRUSTREGUP, book p. 341, step 9c.3): an
# accepted step whose actual reduction of f agrees with the model's within this
# relative error is kept while the same model is tried at twice the radius
TRUST_REGION_DOUBLING_AGREEMENT = 0.1
# ... if the radius is at most this fraction of the largest step
TRUST_REGION_DOUBLING_MAX_RADIUS_FRACTION = 0.99
# Steps of the trust region (option 'trust_region_step', see 'control_id')
TrustRegionStep = Literal["dogleg", "hook"]
TRUST_REGION_STEPS: List[TrustRegionStep] = ["dogleg", "hook"]
DEFAULT_TRUST_REGION_STEP: TrustRegionStep = "dogleg"
# Default longest step in scaled free data, as Numerical Recipes' 'newt':
# this factor times max(|u|, number of free data)
DEFAULT_MAX_STEP_FACTOR = 100.0
# Solves along one direction (line search) or from one Jacobian (trust
# region) before the Jacobian is reset
GLOBALIZATION_MAX_TRIALS = 4
# Largest condition number of a reset Jacobian updated with a rejected step
MAX_RESET_JACOBIAN_CONDITION = 1.0e12
# What a globalization does when it finds no acceptable step (see
# 'control_id'):
# - reset: reset the Jacobian to the initial approximation at the current free
#   data, updated with the shortest rejected step.
# - finite_difference: recompute the columns of the Jacobian of the free data
#   that dominate the rejected step by one-sided finite differences, one solve
#   per column.
GlobalizationFallback = Literal["reset", "finite_difference"]
GLOBALIZATION_FALLBACKS: List[GlobalizationFallback] = [
    "reset",
    "finite_difference",
]
DEFAULT_GLOBALIZATION_FALLBACK: GlobalizationFallback = "reset"
# Step of a finite-difference column in scaled free data (as the
# finite-difference checks of the Jacobian, 'experiments/fd_jacobian')
FINITE_DIFFERENCE_STEP = 1.0e-4
# Columns of the finite-difference fallback: the free data whose component of
# the rejected step is at least this fraction of its largest, at most this many
FINITE_DIFFERENCE_COLUMN_FRACTION = 0.1
FINITE_DIFFERENCE_MAX_COLUMNS = 6
# Uphill detection: two rejected steps along one direction (line search) or
# from one Jacobian (trust region) that both raise f, whose rise per unit step
# differs by at most this factor, and grows slower than the square root of
# their length ratio (a rise linear in the step, not the quadratic one of an
# overshoot). The lengths must differ by at least the minimum ratio.
UPHILL_MAX_RATE_RATIO = 3.0
UPHILL_MIN_LENGTH_RATIO = 1.5
# Safeguard of the globalizations' Newton step when the scaled Jacobian is
# nearly singular, i.e., when its condition number sigma_max / sigma_min
# exceeds a threshold (see 'near_singular_newton_step'):
# - none: the Newton step -J^{-1} F.
# - levenberg_marquardt: -(J^T J + mu I)^{-1} J^T F (Dennis & Schnabel, Sec.
#   6.5).
# - truncated_svd: -J^+ F over the singular directions with sigma >=
#   sigma_max / threshold, i.e., the step leaves out the nearly null ones.
NearSingularStep = Literal["none", "levenberg_marquardt", "truncated_svd"]
NEAR_SINGULAR_STEPS: List[NearSingularStep] = [
    "none",
    "levenberg_marquardt",
    "truncated_svd",
]
DEFAULT_NEAR_SINGULAR_STEP: NearSingularStep = "none"
# Dennis & Schnabel's threshold of the condition number, macheps^(-1/2)
DEFAULT_CONDITION_THRESHOLD = float(np.finfo(float).eps ** -0.5)
# Columns of 'Globalization.dat', one row per solve with a globalization or
# the 'secant' update. Codes: index in GLOBALIZATIONS and BROYDEN_UPDATES. NaN
# where a column doesn't apply.
GLOBALIZATION_LEGEND = [
    "Solve",
    "Iteration",
    "Trial",
    "Globalization",
    "BroydenUpdate",
    "MaxStep",
    "StepLength",
    "LineSearchAlpha",
    "TrustRadius",
    "FBefore",
    "FModel",
    "FAfter",
    "Rho",
    "Slope",
    "Accepted",
    "JacobianReset",
    # Appended later: loops that predate them have none of these columns
    "Fallback",
    "UphillDetection",
    # 0: a trial step, 1: a finite-difference solve
    "Kind",
    # Whether the direction counted as uphill after this solve
    "Uphill",
    # Appended later: the near-singular safeguard of the Newton step (codes:
    # index in NEAR_SINGULAR_STEPS), its threshold, the condition number of
    # the scaled Jacobian of the controlled rows, whether the step was
    # regularized, its mu (Levenberg-Marquardt) or the number of singular
    # directions kept (truncated SVD). NaN where it doesn't apply.
    "NearSingularStep",
    "ConditionThreshold",
    "Condition",
    "Regularized",
    "Mu",
    "Rank",
    # Appended later: the internal doubling of the trust region (option
    # 'trust_region_internal_doubling'). 0: none, 1: an accepted step kept
    # while the same model is tried at twice the radius (the first one of the
    # iteration, or a trial at a doubled radius that replaced the kept step),
    # 2: the last trial at a doubled radius (accepted: it is the iterate;
    # rejected: the kept step before it is the iterate)
    "InternalDoubling",
    # Appended later: option 'trust_region_step' (index in
    # TRUST_REGION_STEPS), and the mu of a hook step (else NaN)
    "TrustRegionStep",
    "HookMu",
]
# Columns of 'Globalization.dat' before the finite-difference fallback
LEGACY_GLOBALIZATION_COLUMNS = 16

# Free data choices associated with each physical parameter
# Note 1: the values below need to match the argument names of `generate_id`.
# Note 2: conformal_mass_a/b and conformal_spin_a/b refer to the Kerr masses and
#         spins used in the background.
FreeDataFromParams: Dict[TargetParams, str] = {
    "MassA": "conformal_mass_a",
    "MassB": "conformal_mass_b",
    "DimensionlessSpinA": "horizon_rotation_a",
    "DimensionlessSpinB": "horizon_rotation_b",
    "CenterOfMass": "center_of_mass_offset",
    "AdmLinearMomentum": "linear_velocity",
    "AdmMass": "radial_expansion_velocity",
    "AdmAngularMomentumZ": "orbital_angular_velocity",
}

# Quantites (free data or parameters) that are scalars
# Note: this is useful for switching between dictionaries and arrays below.
ScalarQuantities = [
    "MassA",
    "MassB",
    "conformal_mass_a",
    "conformal_mass_b",
    "AdmMass",
    "AdmAngularMomentumZ",
    "radial_expansion_velocity",
    "orbital_angular_velocity",
]


def control_scales(
    control_params: List[TargetParams],
    param_index_map: Dict[str, int],
    target_params: Dict[TargetParams, Union[float, Sequence[float]]],
    u: np.ndarray,
    num_params: int,
    conformal_spins: Optional[Dict[TargetParams, Sequence[float]]] = None,
):
    """Natural magnitudes of the free data and of the residuals.

    The control problem is posed in raw free data, whose components differ in
    magnitude by powers of the mass ratio: conformal_mass_b ~ 1/q, while
    horizon_rotation_b ~ chi_B / (2 rbar_B) ~ q. The Jacobian inherits this, so
    d(chi_B)/d(Omega_B) = 2 rbar_B ~ 1/q and d(chi_B)/d(conformal_mass_b) ~ q,
    and its condition number grows like q (chi_B = 0) or q^3 (chi_B > 0).

    This hurts Broyden's method: its update 'J += outer(F, du) / (du . du)'
    writes its correction into the columns of J in proportion to 'du', so a
    step dominated by Omega_B pollutes the Omega_B column of every row,
    including rows that should not couple to it at all. Inverting the polluted
    Jacobian then leaks the chi_B residual into the conformal-mass step.

    Dividing each free-data component by the scale below makes the spin control
    the effective spin 'chi_eff_a = 2 rbar_a Omega_a', where
    'rbar_a = Mbar_a (1 + sqrt(1 - chi_a^2))' is the horizon radius of the
    conformal Kerr solution, and each mass control a fraction of its target.
    The mass residuals are measured relative to their targets as well, and the
    spin residuals are already dimensionless. The scaled Jacobian is then O(1)
    in every entry.

    The same rule extends to the controls of hyperbolic encounters: the ADM
    mass and the ADM angular momentum are divided by their targets, and the
    free data that control them (the radial expansion velocity and the orbital
    angular velocity) by their own initial magnitudes. Without this, the
    largest Jacobian entry is d(J_ADM^z)/d(Omega_0) = eta D^2, so the condition
    number grows as the square of the separation D.

    The scales are computed once from the initial free data and held fixed, so
    that the Jacobian accumulated by Broyden's method keeps a single consistent
    meaning across iterations.

    Arguments:
      control_params: List of parameters to control.
      param_index_map: Index of each control parameter, and of its free data,
        in the vectors of residuals and free data.
      target_params: Target values of the control parameters.
      u: Initial free data.
      num_params: Length of the vectors of residuals and free data.
      conformal_spins: Spin of each black hole's Kerr background, keyed by
        its spin parameter ("DimensionlessSpinA", "DimensionlessSpinB").
        Defaults to the target spins.

    Returns: (u_scale, f_scale), both of length 'num_params', such that the
      dimensionless free data is 'u / u_scale' and the dimensionless residual
      is 'F / f_scale'. Components without a natural scale are set to 1.
    """
    u_scale = np.ones(num_params)
    f_scale = np.ones(num_params)

    def set_scale(param_key, free_data_key):
        # Only the controlled quantities are in the 'param_index_map'
        if (
            param_key not in control_params
            or param_key not in param_index_map
            or free_data_key not in param_index_map
        ):
            return
        idx = param_index_map[param_key]
        u_value = u[param_index_map[free_data_key]]
        f_value = target_params.get(param_key)
        if u_value and np.isfinite(u_value):
            u_scale[idx] = abs(u_value)
        if f_value and np.isfinite(f_value):
            f_scale[idx] = abs(f_value)

    # Controls of hyperbolic encounters
    set_scale("AdmMass", "radial_expansion_velocity")
    set_scale("AdmAngularMomentumZ", "orbital_angular_velocity")

    # Horizon masses and spins
    for mass_key, spin_key in zip(
        ["MassA", "MassB"], ["DimensionlessSpinA", "DimensionlessSpinB"]
    ):
        if mass_key in control_params:
            idx = param_index_map[mass_key]
            # Fall back to the conformal mass if the target is unusable, so the
            # scale is never zero
            target_mass = abs(target_params.get(mass_key, 0.0))
            if target_mass == 0.0:
                target_mass = abs(u[idx])
            if target_mass > 0.0:
                u_scale[idx] = target_mass
                f_scale[idx] = target_mass
        if spin_key in control_params and mass_key in control_params:
            conformal_spin = (
                target_params[spin_key]
                if conformal_spins is None
                else conformal_spins[spin_key]
            )
            spin_term = 1.0 + np.sqrt(
                1.0 - np.dot(conformal_spin, conformal_spin)
            )
            rbar = abs(u[param_index_map[mass_key]]) * spin_term
            if rbar > 0.0:
                idx = param_index_map[spin_key]
                # Omega -> 2 rbar Omega, i.e. the effective spin
                u_scale[idx : idx + 3] = 1.0 / (2.0 * rbar)
    return u_scale, f_scale


def effective_spin(
    conformal_mass: float,
    horizon_rotation: Sequence[float],
    conformal_spin: Sequence[float],
) -> float:
    """Effective spin 'chi_eff = 2 rbar |Omega|' of a black hole.

    Here 'rbar = Mbar (1 + sqrt(1 - chi^2))' is the horizon radius of the
    conformal Kerr solution with mass Mbar and dimensionless spin chi, and Omega
    is the horizon rotation. The apparent-horizon boundary condition has no
    solution for chi_eff >= 1.
    """
    spin_term = 1.0 + np.sqrt(1.0 - np.dot(conformal_spin, conformal_spin))
    return (
        2.0
        * spin_term
        * abs(conformal_mass)
        * np.linalg.norm(np.asarray(horizon_rotation))
    )


def spin_step_size_constraint(
    conformal_mass: float,
    delta_conformal_mass: float,
    horizon_rotation: Sequence[float],
    delta_horizon_rotation: Sequence[float],
    conformal_spin: Sequence[float],
    max_effective_spin: float = MAX_EFFECTIVE_SPIN,
) -> float:
    """Largest fraction of a step that keeps the effective spin below a limit.

    The step changes the conformal mass Mbar by 'delta_conformal_mass' and the
    horizon rotation Omega by 'delta_horizon_rotation'. Both are scaled by the
    same alpha, so the effective spin along the step (see 'effective_spin') is

        chi_eff(alpha) = 2 S |Mbar + alpha dMbar| |Omega + alpha dOmega|,

    with S = 1 + sqrt(1 - chi^2). This function returns the largest alpha in
    [0, 1] such that chi_eff stays below 'max_effective_spin' along the whole
    step from 0 to alpha. Note that the change of the mass must be taken into
    account: solving for alpha with the mass held at another value can
    overshoot the limit.

    The condition chi_eff(alpha)^2 = max_effective_spin^2 is a quartic
    polynomial equation in alpha. Its real roots in [0, 1] bracket the
    admissible interval, and the crossing is refined by bisection so that the
    returned alpha is guaranteed to satisfy the limit.

    Returns 0 if the effective spin already exceeds the limit at alpha = 0.
    """
    spin_term = 1.0 + np.sqrt(1.0 - np.dot(conformal_spin, conformal_spin))
    rotation = np.asarray(horizon_rotation, dtype=float)
    delta_rotation = np.asarray(delta_horizon_rotation, dtype=float)
    mass_poly = np.polynomial.Polynomial([conformal_mass, delta_conformal_mass])
    rotation_sq_poly = np.polynomial.Polynomial(
        [
            np.dot(rotation, rotation),
            2.0 * np.dot(rotation, delta_rotation),
            np.dot(delta_rotation, delta_rotation),
        ]
    )
    # Positive where the effective spin exceeds the limit
    excess = (
        4.0 * spin_term**2 * mass_poly**2 * rotation_sq_poly
        - max_effective_spin**2
    ).trim()

    if excess(0.0) > 0.0:
        return 0.0

    def first_crossing(safe_alpha, unsafe_alpha):
        # Bisect between an alpha that satisfies the limit and one that
        # doesn't, keeping the one that does
        for _ in range(200):
            mid = 0.5 * (safe_alpha + unsafe_alpha)
            if mid <= safe_alpha or mid >= unsafe_alpha:
                break
            if excess(mid) > 0.0:
                unsafe_alpha = mid
            else:
                safe_alpha = mid
        return safe_alpha

    # The sign of the excess can only change at its real roots, so check it
    # once between consecutive roots
    roots = excess.roots() if excess.degree() > 0 else []
    crossings = sorted(
        root.real
        for root in roots
        if abs(root.imag) <= 1.0e-10 * max(1.0, abs(root))
        and 0.0 < root.real < 1.0
    )
    safe_alpha = 0.0
    lower = 0.0
    for upper in crossings + [1.0]:
        mid = 0.5 * (lower + upper)
        if excess(mid) > 0.0:
            return first_crossing(safe_alpha, mid)
        safe_alpha = mid
        lower = upper
    if excess(1.0) > 0.0:
        return first_crossing(safe_alpha, 1.0)
    return 1.0


# A solve that starts from a numeric initial guess counts as failed if a full
# Newton step raises the residual more than this factor above the residual of
# the initial guess (see '_seeded_solve_failure'). Healthy solves from the
# background have raised it by up to 1.2 (q = 20 with spins, first step), the
# stalled solve from a numeric guess by 2e5.
SEEDED_SOLVE_MAX_RESIDUAL_GROWTH = 10.0


def near_singular_newton_step(
    jacobian: np.ndarray,
    residual: np.ndarray,
    method: NearSingularStep = DEFAULT_NEAR_SINGULAR_STEP,
    condition_threshold: float = DEFAULT_CONDITION_THRESHOLD,
) -> Tuple[np.ndarray, Dict]:
    """Newton step -J^{-1} F of the scaled control variables, safeguarded when
    J is nearly singular.

    The safeguard acts when the condition number kappa = sigma_max / sigma_min
    of J (its singular values) exceeds the 'condition_threshold':
    - 'levenberg_marquardt': the step -(J^T J + mu I)^{-1} J^T F of Dennis &
      Schnabel (Sec. 6.5, p. 151), with mu = max((n macheps)^{1/2}
      |J^T J|_1, (sigma_max / threshold)^2). The first is their mu; the
      second damps the singular directions with sigma < sigma_max / threshold
      by sigma^2 / (sigma^2 + mu) <= 1/2, so a threshold below theirs
      (macheps^{-1/2}) damps more.
    - 'truncated_svd': the pseudo-inverse step -sum_i v_i (u_i . F) / sigma_i
      over the singular directions with sigma_i >= sigma_max / threshold.
    Both are descent directions of f = |F|^2 / 2. Dennis & Schnabel estimate
    the condition number of J from its QR factorization; here it is computed
    exactly, since J is small.

    Returns the step and a dict with the 'condition' number, whether the step
    was 'regularized', and the 'mu' (Levenberg-Marquardt) or the 'rank' (the
    number of singular directions kept by the truncated SVD), NaN otherwise.
    """
    assert method in NEAR_SINGULAR_STEPS, (
        f"Unknown near-singular step '{method}'. Choose from"
        f" {NEAR_SINGULAR_STEPS}."
    )
    jacobian = np.asarray(jacobian, dtype=float)
    residual = np.asarray(residual, dtype=float)
    U, singular_values, Vt = np.linalg.svd(jacobian)
    condition = (
        singular_values[0] / singular_values[-1]
        if singular_values[-1] > 0.0
        else np.inf
    )
    info = dict(condition=condition, regularized=False, mu=np.nan, rank=np.nan)
    if method == "none" or condition <= condition_threshold:
        return -np.linalg.solve(jacobian, residual), info
    info["regularized"] = True
    if method == "levenberg_marquardt":
        normal_matrix = np.dot(jacobian.T, jacobian)
        size = len(residual)
        mu = max(
            np.sqrt(size * np.finfo(float).eps)
            * np.linalg.norm(normal_matrix, 1),
            (singular_values[0] / condition_threshold) ** 2,
        )
        info["mu"] = mu
        step = -np.linalg.solve(
            normal_matrix + mu * np.identity(size),
            np.dot(jacobian.T, residual),
        )
    else:
        kept = singular_values >= singular_values[0] / condition_threshold
        info["rank"] = int(np.count_nonzero(kept))
        step = -np.dot(
            Vt[kept].T, np.dot(U[:, kept].T, residual) / singular_values[kept]
        )
    return step, info


def excision_move(previous_id_params: Dict, id_params: Dict) -> float:
    """How deep the new domain reaches into the old excisions

    Returns max over both black holes of
    (|c_new - c_old| + max(0, r_old - r_new)) / r_new, where c is the center and
    r the radius of the excision: a bound on the depth, in units of the new
    excision radius, of the part of the new domain that lies inside the old
    excision. A numeric initial guess from the old solution is extrapolated
    there. The arguments are the parameters of the two solves as
    'id_parameters' (in 'InitialData.py') computes them from the free data. The
    radii change with the conformal masses, the centers with the
    center-of-mass offset. A growing excision with a fixed center reaches into
    nothing (0).
    """
    moves = []
    for side in ["Right", "Left"]:
        center = lambda params: np.array(
            [
                params[f"X{side}"],
                params["CenterOfMassOffset_y"],
                params["CenterOfMassOffset_z"],
            ]
        )
        radius, previous_radius = (
            id_params[f"ExcisionRadius{side}"],
            previous_id_params[f"ExcisionRadius{side}"],
        )
        moves.append(
            (
                np.linalg.norm(center(id_params) - center(previous_id_params))
                + max(0.0, previous_radius - radius)
            )
            / radius
        )
    return max(moves)


class UnconvergedSolveError(RuntimeError):
    """The elliptic solve of an initial data run did not converge"""


@dataclass
class EllipticSolveConvergence:
    """Convergence of the nonlinear (Newton-Raphson) solve of an ID run

    See 'elliptic_solve_convergence'.
    """

    run_dir: str
    converged: bool
    residual: float
    initial_residual: float
    iterations: int
    absolute_residual: float
    relative_residual: float
    max_iterations: int

    def __str__(self) -> str:
        status = "converged" if self.converged else "did not converge"
        text = (
            f"The elliptic solve in '{self.run_dir}' {status}: the"
            f" Newton-Raphson residual is {self.residual:e} after"
            f" {self.iterations} iterations (initial residual"
            f" {self.initial_residual:e}); the tolerances are AbsoluteResidual"
            f" = {self.absolute_residual:e} and RelativeResidual ="
            f" {self.relative_residual:g}, with MaxIterations ="
            f" {self.max_iterations}."
        )
        if not self.converged:
            if self.iterations >= self.max_iterations:
                text += (
                    " The solver stopped at MaxIterations (it reports this as"
                    " 'has converged ...: Reached the maximum number of"
                    " iterations', which is not convergence)."
                )
            else:
                text += (
                    " The solver stopped before MaxIterations without meeting"
                    " a tolerance (e.g., a globalization failure)."
                )
        return text


def elliptic_solve_convergence(
    id_input_file: Dict, id_run_dir: Union[str, Path]
) -> EllipticSolveConvergence:
    """Whether the nonlinear elliptic solve of an initial data run converged

    Reads the residuals that the nonlinear solver observed in every iteration
    from the reductions file of the run (subfile '<solver>Residuals.dat', e.g.
    'NewtonRaphsonResiduals.dat' in 'BbhReductions.h5') and compares the
    residual after the last iteration with the solver's 'ConvergenceCriteria'
    in the input file, like the solver does: the solve converged if the
    residual is at most the 'AbsoluteResidual', or the residual relative to
    the initial residual is at most the 'RelativeResidual'. Stopping at
    'MaxIterations' is not convergence, although the solver reports it as
    "has converged ...: Reached the maximum number of iterations". A NaN
    residual is not convergence either.

    If the run solved more than once (e.g., several AMR iterations), only its
    last solve is checked.

    Arguments:
      id_input_file: The (second) document of the input file of the run.
      id_run_dir: Directory of the run. The reductions file is in it.

    Returns: An 'EllipticSolveConvergence'. Raises an 'UnconvergedSolveError'
      if the run's reductions file or the solver's residuals are missing.
    """
    (solver_name, solver_options), *_ = id_input_file["NonlinearSolver"].items()
    criteria = solver_options["ConvergenceCriteria"]
    absolute_residual = float(criteria["AbsoluteResidual"])
    relative_residual = float(criteria["RelativeResidual"])
    max_iterations = int(criteria["MaxIterations"])
    reductions_file = (
        Path(id_run_dir)
        / f"{id_input_file['Observers']['ReductionFileName']}.h5"
    )
    subfile_name = f"{solver_name}Residuals.dat"
    try:
        with h5py.File(reductions_file, "r") as open_h5_file:
            dataset = open_h5_file[subfile_name]
            legend = [
                column.decode() if isinstance(column, bytes) else str(column)
                for column in dataset.attrs["Legend"]
            ]
            data = np.atleast_2d(dataset[()])
    except (OSError, KeyError) as error:
        raise UnconvergedSolveError(
            f"Found no {solver_name} residuals ('{subfile_name}') in"
            f" '{reductions_file}', so the elliptic solve did not run or did"
            f" not finish: {error}"
        ) from error
    if data.size == 0:
        raise UnconvergedSolveError(
            f"The {solver_name} residuals in '{reductions_file}' are empty,"
            " so the elliptic solve did not run or did not finish."
        )
    iteration = data[:, legend.index("Iteration")]
    globalization_step = data[:, legend.index("GlobalizationStep")]
    residual = data[:, legend.index("Residual")]
    # The last solve starts at the last row of iteration 0 (the initial guess)
    starts = np.flatnonzero((iteration == 0) & (globalization_step == 0))
    first = starts[-1] if len(starts) > 0 else 0
    iteration = iteration[first:]
    globalization_step = globalization_step[first:]
    residual = residual[first:]
    # The residual after the last iteration is the one of its last
    # globalization step
    last = np.lexsort((globalization_step, iteration))[-1]
    final_residual = float(residual[last])
    initial_residual = float(residual[0])
    converged = bool(
        final_residual <= absolute_residual
        or (
            initial_residual > 0.0
            and final_residual / initial_residual <= relative_residual
        )
    )
    return EllipticSolveConvergence(
        run_dir=str(Path(id_run_dir).resolve()),
        converged=converged,
        residual=final_residual,
        initial_residual=initial_residual,
        iterations=int(iteration[last]),
        absolute_residual=absolute_residual,
        relative_residual=relative_residual,
        max_iterations=max_iterations,
    )


def check_elliptic_solve_converged(
    id_input_file: Dict, id_run_dir: Union[str, Path]
) -> EllipticSolveConvergence:
    """Raise an 'UnconvergedSolveError' if the elliptic solve of the initial
    data run didn't converge (see 'elliptic_solve_convergence')"""
    convergence = elliptic_solve_convergence(id_input_file, id_run_dir)
    if not convergence.converged:
        raise UnconvergedSolveError(str(convergence))
    logger.info(str(convergence))
    return convergence


def _seeded_solve_failure(out_text: str) -> Optional[str]:
    """Whether a solve that started from a numeric initial guess overshot

    Reads the solver output of the running solve ('out_text'). Returns a
    description of the failure if a full Newton step raised the residual more
    than 'SEEDED_SOLVE_MAX_RESIDUAL_GROWTH' times above the residual of the
    initial guess (the step overshot far: the guess is far from the solution,
    where the Newton linearization doesn't hold), or 'None' otherwise.

    Whether a finished solve converged is decided from its observed residuals
    instead (see 'elliptic_solve_convergence').
    """
    start = re.search(
        r"NewtonRaphson initialized with residual: (\S+)", out_text
    )
    if start is None:
        return None
    start_residual = float(start.group(1))
    for match in re.finditer(
        r"NewtonRaphson\((\d+)\): Step with length 1 didn't sufficiently"
        r" decrease the residual.*?Residual:"
        r" ([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
        out_text,
    ):
        trial_residual = float(match.group(2))
        if trial_residual > SEEDED_SOLVE_MAX_RESIDUAL_GROWTH * start_residual:
            return (
                f"the full step of Newton iteration {match.group(1)} raised the"
                f" residual to {trial_residual:e}, more than"
                f" {SEEDED_SOLVE_MAX_RESIDUAL_GROWTH:g} times the residual"
                f" {start_residual:e} of the initial guess"
            )
    return None


def _stop_solves_in(run_dir: Path):
    """Terminate the executables that run in the 'run_dir' (Linux only)"""
    run_dir = Path(run_dir).resolve()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if Path(os.readlink(proc / "cwd")).resolve() != run_dir:
                continue
            # The executable, or a wrapper or launcher that runs it
            cmdline = (proc / "cmdline").read_bytes().split(b"\0")
            if not any(
                os.path.basename(arg) == b"SolveXcts" for arg in cmdline
            ):
                continue
            os.kill(int(proc.name), signal.SIGTERM)
            logger.warning(f"Stopped process {proc.name} in '{run_dir}'.")
        except (OSError, ValueError):
            continue


def _watch_seeded_solve(
    segments_dir: Path,
    previous_segment: Optional[Path],
    stop: threading.Event,
    failure: List[str],
    poll_interval: float = 2.0,
):
    """Stop a seeded solve as soon as '_seeded_solve_failure' detects a failure

    Runs in a thread while the solve runs. The solve is the first segment in
    the 'segments_dir' after the 'previous_segment', and it writes its output
    to 'spectre.out' in its directory. A detected failure is appended to the
    'failure' list.
    """
    while not stop.wait(poll_interval):
        last = Segment.last(segments_dir)
        if last is None or (
            previous_segment is not None
            and Path(last.path).resolve() == Path(previous_segment).resolve()
        ):
            continue
        out_file = Path(last.path) / "spectre.out"
        if not out_file.exists():
            continue
        reason = _seeded_solve_failure(out_file.read_text(errors="replace"))
        if reason is not None:
            failure.append(reason)
            _stop_solves_in(Path(last.path))
            return


def _measured_params(
    run_dir: Union[str, Path], control_params: List[TargetParams]
) -> Dict[TargetParams, Union[float, np.ndarray]]:
    """Physical parameters measured in an initial data run

    Reads the horizon quantities from 'Horizons.h5' and the ADM integrals from
    'BbhReductions.h5' in the 'run_dir'. Returns the measured value (scalar or
    3-vector) of each parameter in 'control_params'.
    """
    measured_params: Dict[TargetParams, Union[float, np.ndarray]] = {}

    # Get black hole physical parameters
    with spectre_h5.H5File(f"{run_dir}/Horizons.h5", "r") as horizons_file:
        AhA_quantities = to_dataframe(horizons_file.get_dat("AhA.dat")).iloc[-1]

        if "MassA" in control_params:
            measured_params["MassA"] = AhA_quantities["ChristodoulouMass"]
        if "DimensionlessSpinA" in control_params:
            measured_params["DimensionlessSpinA"] = np.array(
                [
                    AhA_quantities["DimensionlessSpinVector_x"],
                    AhA_quantities["DimensionlessSpinVector_y"],
                    AhA_quantities["DimensionlessSpinVector_z"],
                ]
            )

        horizons_file.close_current_object()
        AhB_quantities = to_dataframe(horizons_file.get_dat("AhB.dat")).iloc[-1]

        if "MassB" in control_params:
            measured_params["MassB"] = AhB_quantities["ChristodoulouMass"]
        if "DimensionlessSpinB" in control_params:
            measured_params["DimensionlessSpinB"] = np.array(
                [
                    AhB_quantities["DimensionlessSpinVector_x"],
                    AhB_quantities["DimensionlessSpinVector_y"],
                    AhB_quantities["DimensionlessSpinVector_z"],
                ]
            )

    # Get ADM integrals
    with spectre_h5.H5File(
        f"{run_dir}/BbhReductions.h5", "r"
    ) as reductions_file:
        adm_integrals = to_dataframe(
            reductions_file.get_dat("AdmIntegrals.dat")
        ).iloc[-1]

        if "CenterOfMass" in control_params:
            measured_params["CenterOfMass"] = np.array(
                [
                    adm_integrals["CenterOfMass_x"],
                    adm_integrals["CenterOfMass_y"],
                    adm_integrals["CenterOfMass_z"],
                ]
            )
        if "AdmLinearMomentum" in control_params:
            measured_params["AdmLinearMomentum"] = np.array(
                [
                    adm_integrals["AdmLinearMomentum_x"],
                    adm_integrals["AdmLinearMomentum_y"],
                    adm_integrals["AdmLinearMomentum_z"],
                ]
            )
        if "AdmMass" in control_params:
            measured_params["AdmMass"] = adm_integrals["AdmMass"]
        if "AdmAngularMomentumZ" in control_params:
            measured_params["AdmAngularMomentumZ"] = adm_integrals[
                "AdmAngularMomentum_z"
            ]

    return measured_params


def _convergence_errors(
    measured_params_by_order: Dict[
        int, Dict[TargetParams, Union[float, np.ndarray]]
    ],
    params: List[TargetParams],
) -> Dict[int, float]:
    """Convergence error of every polynomial order below the highest one

    The convergence error at polynomial order P is

        error(P) = max | measured_param(P) - measured_param(P_ref) |,

    where P_ref is the highest measured polynomial order and the maximum is
    taken over all components of all 'params'.
    """
    P_ref = max(measured_params_by_order)
    ref = measured_params_by_order[P_ref]
    return {
        P: max(
            float(
                np.max(
                    np.abs(
                        np.atleast_1d(measured_params[key])
                        - np.atleast_1d(ref[key])
                    )
                )
            )
            for key in params
        )
        for P, measured_params in sorted(measured_params_by_order.items())
        if P != P_ref
    }


def _optimal_polynomial_order(
    errors: Dict[int, float], tolerance: float
) -> Optional[int]:
    """Smallest polynomial order with a convergence error below 'tolerance'

    Returns 'None' if there is no such polynomial order.
    """
    for P in sorted(errors):
        if errors[P] < tolerance:
            return P
    return None


def _write_convergence_test(
    output_filename: Union[str, Path],
    subfile_name: str,
    measured_params_by_order: Dict[
        int, Dict[TargetParams, Union[float, np.ndarray]]
    ],
    control_params: List[TargetParams],
):
    """Write the convergence errors of every parameter component to a dat file

    Writes one row per measured polynomial order P with the absolute
    differences | measured_param(P) - measured_param(P_ref) | of every component
    of the 'control_params', where P_ref is the highest measured polynomial
    order. The columns are named like the ones of the 'Residuals' subfile.
    """
    P_ref = max(measured_params_by_order)
    ref = measured_params_by_order[P_ref]
    legend = ["PolynomialOrder"]
    for key in control_params:
        if key in ScalarQuantities:
            legend.append(key)
        else:
            legend.extend([f"{key}_{xyz}" for xyz in "xyz"])
    with spectre_h5.H5File(str(output_filename), "a") as output_file:
        dat_file = output_file.try_insert_dat(subfile_name, legend, 0)
        for P, measured_params in sorted(measured_params_by_order.items()):
            row = [float(P)]
            for key in control_params:
                row.extend(
                    np.abs(
                        np.atleast_1d(measured_params[key])
                        - np.atleast_1d(ref[key])
                    )
                )
            dat_file.append(row)


def _convergence_test(
    run_dir: Union[str, Path],
    test_dir: Union[str, Path],
    polynomial_order: int,
    target_params: Dict,
    free_data: Dict,
    separation: float,
    refinement_level: int,
    negative_expansion_bc: bool,
    control_params: List[TargetParams],
    tolerance: float,
    mode: Literal["initial", "final"],
    output_filename: Union[str, Path],
    max_polynomial_order: Optional[int] = None,
    numeric_initial_guess: bool = False,
    elliptic_absolute_residual: Optional[float] = None,
    elliptic_max_iterations: Optional[int] = None,
    isolated_horizon_lapse: bool = False,
    monopole_guess: bool = False,
    reuse_solves: bool = False,
    dry_run: bool = False,
    excision_spins: Optional[Dict] = None,
) -> Optional[int]:
    """Test the convergence of the physical parameters with polynomial order

    Solves the initial data problem with the same 'free_data' at several
    polynomial orders P and compares the measured physical parameters to those
    at the highest measured P (see '_convergence_errors'). The optimal P is the
    smallest P whose convergence error is below the 'tolerance'.

    The 'run_dir' holds the solve at 'polynomial_order' that this test starts
    from. The solves at the other polynomial orders run in the 'test_dir', in
    directories named 'P{P:02d}'. The 'P' directory of the 'polynomial_order'
    is a link to the 'run_dir', so the 'test_dir' holds all solves of the test.
    Each solve writes its output to the 'spectre.out' file in its directory.
    The convergence error of every parameter component is written to the
    'output_filename' in a subfile named 'InitialConvergenceTest' or
    'FinalConvergenceTest', depending on the 'mode'.

    Modes:

    - "initial": selects the polynomial order for the control loop. Probes one
      P below the 'polynomial_order' and then climbs up one P at a time until
      an optimal P is found or the 'max_polynomial_order' is reached. The
      center of mass is recorded but doesn't enter the selection, because it
      converges slowly with P when it is far from zero (as before control).
      Returns the optimal P, or the 'max_polynomial_order' if none was found.
      The 'max_polynomial_order' defaults to
      'CONVERGENCE_TEST_MAX_POLYNOMIAL_ORDER'.

    - "final": checks the polynomial order that the control loop used. Solves
      at every P from 4 to max(8, polynomial_order + 2) and uses all
      'control_params' for the selection. If no P meets the 'tolerance', it
      then climbs up one P at a time until one does or the
      'max_polynomial_order' is reached. By default it doesn't climb. The
      result is informational. Returns the optimal P, or 'None' if none was
      found.

    A solve that fails or doesn't converge (see 'elliptic_solve_convergence')
    is skipped: its P enters neither the convergence errors nor the selection.

    With 'numeric_initial_guess', every solve starts from the solution at the
    nearest P that is already solved (the higher one on a tie), interpolated to
    its grid, instead of from the background. The domain is the same at every
    P, so the interpolation stays within the same elements, and it is exact
    from a lower to a higher P.

    With 'reuse_solves', the solves whose 'P' directories are already in the
    'test_dir' are not solved again (e.g., a restarted control loop links the
    solves that its previous loop finished; see 'restart_control_id').

    With 'dry_run', the test renders and checks the input file of its first
    solve that is not reused, and stops there without solving (a dry run of a
    restart, see 'restart_control_id').
    """
    is_initial = mode == "initial"
    label = "Initial" if is_initial else "Final"
    test_dir = Path(test_dir).resolve()
    test_dir.mkdir(parents=True, exist_ok=True)
    baseline_link = test_dir / f"P{polynomial_order:02d}"
    if not baseline_link.exists():
        baseline_link.symlink_to(
            os.path.relpath(Path(run_dir).resolve(), test_dir)
        )

    # The center of mass is excluded from the selection in the initial mode
    # (see docstring)
    selection_params = [
        key
        for key in control_params
        if not (is_initial and key == "CenterOfMass")
    ] or list(control_params)

    # Polynomial orders to solve at in addition to the 'polynomial_order'. The
    # test stops at the first P that meets the tolerance once it has solved at
    # every P up to 'stop_after_order'.
    if is_initial:
        if max_polynomial_order is None:
            max_polynomial_order = CONVERGENCE_TEST_MAX_POLYNOMIAL_ORDER
        stop_after_order = -1
        logger.info(
            f"{label} convergence test: start at P={polynomial_order}, up to"
            f" P={max_polynomial_order}, tolerance={tolerance:.2e}."
        )
        if polynomial_order > max_polynomial_order:
            logger.warning(
                f"{label} convergence test: P={polynomial_order} exceeds the"
                f" maximum P={max_polynomial_order}. Skipping the test."
            )
            return polynomial_order
        candidate_orders = (
            [polynomial_order - 1] if polynomial_order > 1 else []
        )
        candidate_orders += list(
            range(polynomial_order + 1, max_polynomial_order + 1)
        )
    else:
        min_order, max_order = 4, max(8, polynomial_order + 2)
        if max_polynomial_order is None:
            max_polynomial_order = max_order
        stop_after_order = max_order
        logger.info(
            f"{label} convergence test: control used P={polynomial_order},"
            f" solve at P={min_order}..{max_order}"
            + (
                f", then up to P={max_polynomial_order} until the tolerance"
                " is met"
                if max_polynomial_order > max_order
                else ""
            )
            + f", tolerance={tolerance:.2e}."
        )
        candidate_orders = [
            P
            for P in range(min_order, max(max_order, max_polynomial_order) + 1)
            if P != polynomial_order
        ]

    run_dir_by_order = {polynomial_order: Path(run_dir).resolve()}
    try:
        measured_params_by_order = {
            polynomial_order: _measured_params(run_dir, control_params)
        }
    except Exception as e:
        logger.warning(
            f"{label} convergence test: could not read the parameters at"
            f" P={polynomial_order}: {e}"
        )
        return polynomial_order if is_initial else None

    optimal_order = None
    for P in candidate_orders:
        if optimal_order is not None and P > stop_after_order:
            break
        P_run_dir = test_dir / f"P{P:02d}"
        reuse = reuse_solves and P_run_dir.exists()
        initial_guess_file_glob = None
        if reuse:
            logger.info(
                f"{label} convergence test: reusing the solve at P={P} in"
                f" '{P_run_dir.resolve()}'."
            )
        elif numeric_initial_guess:
            seed_order = min(
                run_dir_by_order, key=lambda P_i: (abs(P_i - P), -P_i)
            )
            initial_guess_file_glob = str(
                run_dir_by_order[seed_order] / "BbhVolume*.h5"
            )
            logger.info(
                f"{label} convergence test: P={P} starts from the solution at"
                f" P={seed_order}."
            )
        try:
            if not reuse:
                generate_id(
                    target_params,
                    **free_data,
                    separation=separation,
                    run_dir=P_run_dir,
                    control=False,
                    evolve=False,
                    scheduler=None,
                    refinement_level=refinement_level,
                    polynomial_order=P,
                    negative_expansion_bc=negative_expansion_bc,
                    numeric_initial_guess_in_tests=numeric_initial_guess,
                    elliptic_absolute_residual=elliptic_absolute_residual,
                    elliptic_max_iterations=elliptic_max_iterations,
                    isolated_horizon_lapse=isolated_horizon_lapse,
                    monopole_guess=monopole_guess,
                    initial_guess_file_glob=initial_guess_file_glob,
                    redirect_output=True,
                    **(excision_spins or {}),
                    **(dict(submit=False) if dry_run else {}),
                )
                if dry_run:
                    logger.info(
                        "Dry run of the restart: the replay reproduces the"
                        f" previous loop, and the input file of the {label}"
                        f" convergence test at P={P} is in '{P_run_dir}'."
                        " Not solving."
                    )
                    raise _RestartDryRun(P_run_dir)
            measured_params_by_order[P] = _measured_params(
                P_run_dir, control_params
            )
            run_dir_by_order[P] = P_run_dir
        except _RestartDryRun:
            raise
        except UnconvergedSolveError as e:
            # Raised by the postprocessing of the solve before it finds
            # horizons (see 'PostprocessId.py')
            logger.warning(
                f"{label} convergence test: solve at P={P} did not converge,"
                f" skipping it: {e}"
            )
            continue
        except Exception as e:
            # A dry run checks the input file: an error there is the result
            if dry_run:
                raise
            logger.warning(
                f"{label} convergence test: solve at P={P} failed: {e}"
            )
            continue
        errors = _convergence_errors(measured_params_by_order, selection_params)
        logger.info(
            f"{label} convergence test: solved at P={P}. Errors relative to"
            f" P={max(measured_params_by_order)}: "
            + ", ".join(
                f"P={P_i}: {error:.2e}" for P_i, error in errors.items()
            )
        )
        optimal_order = _optimal_polynomial_order(errors, tolerance)

    if len(measured_params_by_order) > 1:
        _write_convergence_test(
            output_filename,
            subfile_name=f"{label}ConvergenceTest",
            measured_params_by_order=measured_params_by_order,
            control_params=control_params,
        )

    measured_orders = sorted(measured_params_by_order)
    if is_initial:
        if optimal_order is not None:
            logger.info(
                f"{label} convergence test: selected P={optimal_order}"
                f" (solved at P={measured_orders})."
            )
            return optimal_order
        logger.warning(
            f"{label} convergence test: no P up to {max_polynomial_order} meets"
            f" the tolerance {tolerance:.2e}. Using P={max_polynomial_order}."
        )
        return max_polynomial_order

    if len(measured_params_by_order) < 2:
        logger.warning(
            f"{label} convergence test: not enough solves succeeded."
        )
    elif optimal_order is None:
        logger.warning(
            f"{label} convergence test: no P in {measured_orders} meets the"
            f" tolerance {tolerance:.2e}."
        )
    elif optimal_order == polynomial_order:
        logger.info(
            f"{label} convergence test: P={polynomial_order} is optimal."
        )
    else:
        logger.warning(
            f"{label} convergence test: control used P={polynomial_order}, but"
            f" P={optimal_order} is optimal."
        )
    return optimal_order


def _free_data_from_input_file(
    id_metadata: Dict, id_input_file: Dict
) -> Tuple[Dict, float]:
    """Free data and separation of an initial data run, from its input file

    'id_metadata' and 'id_input_file' are the two documents of the input file.
    Returns the free data as the keyword arguments of 'generate_id' take it,
    and the coordinate separation of the black holes.
    """
    target_params = id_metadata["TargetParams"]
    binary_data = id_input_file["Background"]["Binary"]
    domain_data = id_input_file["DomainCreator"]["BinaryCompactObject"]

    # Get initial xyz offset
    # Note: CenterOfMassOffset contains only the yz offsets, so we need to get
    # the x offset from XCoords
    x_B, x_A = binary_data["XCoords"]
    separation = x_A - x_B
    Newtonian_x_A = (
        target_params["MassB"]
        / (target_params["MassA"] + target_params["MassB"])
        * separation
    )
    x_offset = x_A - Newtonian_x_A
    y_offset, z_offset = binary_data["CenterOfMassOffset"]

    # Get initial horizon rotations
    orbital_angular_velocity = binary_data["AngularVelocity"]
    horizon_rotation_a = list(
        domain_data["ObjectA"]["Interior"]["ExciseWithBoundaryCondition"][
            "ApparentHorizon"
        ]["Rotation"]
    )
    horizon_rotation_a[2] -= orbital_angular_velocity
    horizon_rotation_b = list(
        domain_data["ObjectB"]["Interior"]["ExciseWithBoundaryCondition"][
            "ApparentHorizon"
        ]["Rotation"]
    )
    horizon_rotation_b[2] -= orbital_angular_velocity

    # Combine initial choices of free data in a dictionary
    free_data = dict(
        conformal_mass_a=binary_data["ObjectRight"]["KerrSchild"]["Mass"],
        conformal_mass_b=binary_data["ObjectLeft"]["KerrSchild"]["Mass"],
        horizon_rotation_a=horizon_rotation_a,
        horizon_rotation_b=horizon_rotation_b,
        # Spins of the Kerr backgrounds (the target spins unless given)
        conformal_spin_a=list(
            binary_data["ObjectRight"]["KerrSchild"].get(
                "Spin", target_params["DimensionlessSpinA"]
            )
        ),
        conformal_spin_b=list(
            binary_data["ObjectLeft"]["KerrSchild"].get(
                "Spin", target_params["DimensionlessSpinB"]
            )
        ),
        center_of_mass_offset=[x_offset, y_offset, z_offset],
        linear_velocity=binary_data["LinearVelocity"],
        radial_expansion_velocity=binary_data["Expansion"],
        orbital_angular_velocity=orbital_angular_velocity,
    )
    return free_data, separation


# A restarted control loop replays the recorded iterations of the previous loop
# (see 'control_id'). Every quantity that the replay recomputes must match the
# recorded one to this relative tolerance (plus RESTART_ABSOLUTE_TOLERANCE),
# or the restart stops: the previous loop then ran other code or other options.
# The replay on the same machine is exact. The tolerance admits the roundoff of
# the free data read back from the input files (where, e.g., the center-of-mass
# offset is the difference of two coordinates) and of linear algebra libraries
# on other machines.
RESTART_RELATIVE_TOLERANCE = 1.0e-10
RESTART_ABSOLUTE_TOLERANCE = 1.0e-14


def _read_dat(h5_file: Union[str, Path], subfile_name: str) -> np.ndarray:
    """All rows of a dat subfile, or an empty array if there is none"""
    with h5py.File(h5_file, "r") as open_h5_file:
        if f"{subfile_name}.dat" not in open_h5_file:
            return np.zeros((0, 0))
        return np.atleast_2d(open_h5_file[f"{subfile_name}.dat"][()])


def _control_runs(
    id_dir: Union[str, Path], control_params: List[TargetParams]
) -> Tuple[List[Segment], List[Segment]]:
    """The runs of a control loop in its directory

    Returns all segments of the 'id_dir', and the segments whose parameters
    could be measured, i.e., the runs of the completed iterations of the control
    loop, in order. The others are solves that failed or didn't converge (e.g.,
    a solve from the previous solution that was redone from the background).
    """
    segments = [
        segment
        for segment in list_segments(id_dir)
        if (segment.path / "InitialData.yaml").exists()
    ]
    completed = []
    for segment in segments:
        try:
            _measured_params(segment.path, control_params)
        except Exception:
            continue
        completed.append(segment)
    return segments, completed


# Options of a restarted control loop that may differ from the previous loop's:
# they act only on iterations after the restart (and the restart refuses if
# they would have changed a replayed one). Keys are the arguments of
# 'control_id', values the keys of the 'Next' section of the input files (see
# 'postprocess_id').
RESTART_OPTIONS = {
    "step_size_constraints": "control_step_size_constraints",
    "max_iterations": "control_max_iterations",
    # Lower only (see 'restart_control_id')
    "residual_tolerance": "control_residual_tolerance",
    "final_convergence_test_tolerance": "final_convergence_test_tolerance",
    "final_convergence_test_max_polynomial_order": (
        "final_convergence_test_max_polynomial_order"
    ),
    "broyden_update": "control_broyden_update",
    "globalization": "control_globalization",
    "max_step": "control_max_step",
    "globalization_fallback": "control_globalization_fallback",
    "uphill_detection": "control_uphill_detection",
    "trust_region_step": "control_trust_region_step",
    "near_singular_step": "control_near_singular_step",
    "condition_threshold": "control_condition_threshold",
    # Acts on the seeding of the solves after the restart iteration only (the
    # replayed solves aren't solved again)
    "numeric_initial_guess_max_control_residual": (
        "numeric_initial_guess_max_control_residual"
    ),
}
# Options that the input file template renders itself when 'generate_id' gets
# them, so a restart passes them to 'generate_id' instead of adding them to
# the template
RESTART_OPTIONS_IN_TEMPLATE = {
    "control_broyden_update",
    "control_globalization",
    "control_max_step",
    "control_globalization_fallback",
    "control_uphill_detection",
    "control_trust_region_step",
    "control_near_singular_step",
    "control_condition_threshold",
    "numeric_initial_guess_max_control_residual",
}
# The line of the input file template after which a restart records the
# options it changed
RESTART_TEMPLATE_ANCHOR = (
    "    run_convergence_tests: {{ run_convergence_tests }}\n"
)
# Subdirectory of a scheduled restart's directory, in which the restart is
# checked before it is scheduled (see 'restart_control_id')
RESTART_CHECK_DIR = "RestartCheck"


class _RestartDryRun(Exception):
    """Ends a dry run of a restart before its first solve"""

    def __init__(self, run_dir: Optional[Path]):
        super().__init__(run_dir)
        self.run_dir = run_dir


def _yaml_value(value) -> str:
    """A value as YAML on one line (flow style, without the document end)"""
    text = yaml.safe_dump(value, default_flow_style=True)
    return text.removesuffix("...\n").strip()


def _restart_input_file_template(directory: Path, options: Dict) -> Path:
    """The pipeline's input file template with the 'options' (keys of the
    'Next' section) added to its 'Next' section, so the input files of the
    restarted runs record them"""
    from spectre.Pipelines.Bbh.InitialData import ID_INPUT_FILE_TEMPLATE

    text = Path(ID_INPUT_FILE_TEMPLATE).read_text()
    assert text.count(RESTART_TEMPLATE_ANCHOR) == 1, (
        f"Can't find the line '{RESTART_TEMPLATE_ANCHOR.strip()}' in the input"
        f" file template '{ID_INPUT_FILE_TEMPLATE}'."
    )
    for key in options:
        assert f"    {key}:" not in text, (
            f"The input file template '{ID_INPUT_FILE_TEMPLATE}' already sets"
            f" '{key}'."
        )
    lines = "".join(
        f"    {key}: {_yaml_value(value)}\n" for key, value in options.items()
    )
    template = directory / "RestartTemplate" / Path(ID_INPUT_FILE_TEMPLATE).name
    template.parent.mkdir(parents=True, exist_ok=True)
    template.write_text(
        text.replace(RESTART_TEMPLATE_ANCHOR, RESTART_TEMPLATE_ANCHOR + lines)
    )
    return template


def _residual_tolerance_history(
    restart_from: Path, first_tolerance: float
) -> List[Tuple[int, float]]:
    """Residual tolerances with which the solves of the control loop in
    'restart_from' ran, as (first solve, tolerance) pairs: the
    'first_tolerance' of its first run's input file from solve 0, and the
    tolerance of each restart in its chain (their 'Restart.yaml') from the
    solve after the one it restarted from"""
    record_file = Path(restart_from) / "Restart.yaml"
    if not record_file.exists():
        return [(0, first_tolerance)]
    with open(record_file, "r") as open_record:
        record = yaml.safe_load(open_record)
    restart_iteration = int(record["restart_iteration"])
    history = [
        (first_solve, tolerance)
        for first_solve, tolerance in _residual_tolerance_history(
            Path(record["restart_from"]), first_tolerance
        )
        if first_solve <= restart_iteration
    ]
    return history + [
        (
            restart_iteration + 1,
            float(
                record["options"].get(
                    "residual_tolerance", DEFAULT_RESIDUAL_TOLERANCE
                )
            ),
        )
    ]


def _restart_control_options(
    restart_from: Path, overrides: Dict
) -> Tuple[Dict, Dict, List[Segment], List[Segment], List[Tuple[int, float]]]:
    """Options of the restarted control loop: the previous loop's (from the
    'Next' section of its first run's input file), with the 'overrides'.
    Returns the options as the arguments of 'control_id', the changed options
    as keys of the 'Next' section with their old and new values, the
    segments and completed runs of the previous loop, and the residual
    tolerances of its solves (see '_residual_tolerance_history'), the last of
    which is the previous loop's tolerance (also when it was a restart that
    changed it)."""
    unknown = set(overrides) - set(RESTART_OPTIONS)
    if unknown:
        raise ValueError(
            f"A restart can't change the options {sorted(unknown)}, because"
            " they would change the replayed iterations. It can change"
            f" {sorted(RESTART_OPTIONS)}."
        )
    segments = list_segments(restart_from)
    assert segments, f"Found no runs in '{restart_from}'."
    first_input_file = segments[0].path / "InitialData.yaml"
    with open(first_input_file, "r") as open_input_file:
        id_metadata, _ = yaml.safe_load_all(open_input_file)
    options = {
        key: None if value == "None" else value
        for key, value in id_metadata["Next"]["With"].items()
    }
    assert options.get("control", False), (
        f"The first run '{first_input_file}' didn't run a control loop"
        " ('control' is not set in its 'Next' section)."
    )
    if options.get("evolve", False):
        logger.warning(
            "The previous control loop was set to start an evolution. The"
            " restart only runs the control loop."
        )
    # The options of 'postprocess_id' (see 'PostprocessId.py') that it passes
    # on to 'control_id', with the same defaults
    option_names = {
        "control_params": "control_params",
        "control_residual_tolerance": "residual_tolerance",
        "control_max_iterations": "max_iterations",
        "control_delay": "control_delay",
        "control_refinement_level": "refinement_level",
        "control_polynomial_order": "polynomial_order",
        "negative_expansion_bc": "negative_expansion_bc",
        "control_step_size_constraints": "step_size_constraints",
        "control_broyden_update": "broyden_update",
        "control_globalization": "globalization",
        "control_max_step": "max_step",
        "control_globalization_fallback": "globalization_fallback",
        "control_uphill_detection": "uphill_detection",
        "control_trust_region_internal_doubling": (
            "trust_region_internal_doubling"
        ),
        "control_trust_region_step": "trust_region_step",
        "control_initial_finite_difference": "initial_finite_difference",
        "control_near_singular_step": "near_singular_step",
        "control_condition_threshold": "condition_threshold",
        "run_convergence_tests": "run_convergence_tests",
        "convergence_test_tolerance": "convergence_test_tolerance",
        "initial_convergence_test_max_polynomial_order": (
            "initial_convergence_test_max_polynomial_order"
        ),
        "final_convergence_test_tolerance": "final_convergence_test_tolerance",
        "final_convergence_test_max_polynomial_order": (
            "final_convergence_test_max_polynomial_order"
        ),
        "numeric_initial_guess": "numeric_initial_guess",
        "numeric_initial_guess_in_tests": "numeric_initial_guess_in_tests",
        "elliptic_absolute_residual": "elliptic_absolute_residual",
        "elliptic_max_iterations": "elliptic_max_iterations",
        "isolated_horizon_lapse": "isolated_horizon_lapse",
        "monopole_guess": "monopole_guess",
        "numeric_initial_guess_max_excision_move": (
            "numeric_initial_guess_max_excision_move"
        ),
        "numeric_initial_guess_fallback": "numeric_initial_guess_fallback",
        "numeric_initial_guess_max_control_residual": (
            "numeric_initial_guess_max_control_residual"
        ),
        "excision_spin_a": "excision_spin_a",
        "excision_spin_b": "excision_spin_b",
    }
    control_options = {
        option: options[key]
        for key, option in option_names.items()
        if key in options
    }
    residual_tolerance_history = _residual_tolerance_history(
        restart_from,
        float(
            control_options.get(
                "residual_tolerance", DEFAULT_RESIDUAL_TOLERANCE
            )
        ),
    )
    control_options["residual_tolerance"] = residual_tolerance_history[-1][1]
    defaults = dict(
        step_size_constraints=list(DEFAULT_STEP_SIZE_CONSTRAINTS),
        max_iterations=DEFAULT_MAX_ITERATIONS,
        residual_tolerance=DEFAULT_RESIDUAL_TOLERANCE,
        final_convergence_test_tolerance=None,
        final_convergence_test_max_polynomial_order=None,
        broyden_update=DEFAULT_BROYDEN_UPDATE,
        globalization=DEFAULT_GLOBALIZATION,
        max_step=None,
        globalization_fallback=DEFAULT_GLOBALIZATION_FALLBACK,
        uphill_detection=False,
        trust_region_step=DEFAULT_TRUST_REGION_STEP,
        near_singular_step=DEFAULT_NEAR_SINGULAR_STEP,
        condition_threshold=None,
        numeric_initial_guess_max_control_residual=None,
    )
    changed = {}
    for option, value in overrides.items():
        if option == "step_size_constraints":
            value = list(value)
        old_value = control_options.get(option, defaults[option])
        if value != old_value:
            changed[RESTART_OPTIONS[option]] = dict(old=old_value, new=value)
        control_options[option] = value

    _, completed = _control_runs(
        restart_from, control_options["control_params"]
    )
    assert completed and completed[0].id == segments[0].id, (
        f"The first run of the control loop in '{restart_from}' didn't"
        " complete, so there is nothing to restart from."
    )
    return (
        control_options,
        changed,
        segments,
        completed,
        residual_tolerance_history,
    )


def _link_finished_test_solves(
    test_dir: Path, new_test_dir: Path, control_params: List[TargetParams]
):
    """Link the solves of a convergence test that finished into the test
    directory of a restart, so that the restart reuses them"""
    new_test_dir.mkdir(parents=True, exist_ok=True)
    for P_dir in sorted(test_dir.glob("P[0-9][0-9]")):
        # The link to the run that the test starts from is made by the test
        if P_dir.is_symlink():
            continue
        try:
            _measured_params(P_dir, control_params)
        except Exception:
            continue
        (new_test_dir / P_dir.name).symlink_to(P_dir.resolve())


def _render_restart_submit_script(
    id_dir: Path,
    restart_command: List[str],
    submit_script_template: Union[str, Path],
    job_name: str,
    extra_params: Dict,
    **context,
) -> Path:
    """Render the submit script of a restart from a submit script template
    (e.g., the machine's), replacing its 'run_command' block by the
    'restart_command'"""
    import shlex
    import shutil

    import jinja2

    from spectre.support import Schedule

    submit_script_template = Path(submit_script_template).resolve()
    template_env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(submit_script_template.parent),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    # The restart runs in place of the executable. It ends the job, so the
    # template's 'Next' entrypoint (or resubmission) doesn't run.
    child = template_env.from_string(
        "{% extends parent_template %}\n{% block run_command %}\n"
        + shlex.join(restart_command).replace(
            "'${SPECTRE_CLI}'", "${SPECTRE_CLI}"
        )
        + "\nexit $?\n{% endblock %}\n"
    )
    executable = shutil.which("SolveXcts") or "SolveXcts"
    rendered = child.render(
        parent_template=submit_script_template.name,
        job_name=job_name,
        run_dir=str(id_dir),
        out_file=str(id_dir / "spectre.out"),
        input_file="Restart.yaml",
        executable=executable,
        spectre_cli=str(
            Path(Schedule.__file__).parent.parent.parent.parent / "spectre"
        ),
        **{key: value for key, value in context.items() if value is not None},
        **extra_params,
    )
    submit_script = id_dir / "Submit.sh"
    submit_script.write_text(rendered)
    return submit_script


def restart_control_id(
    restart_from: Union[str, Path],
    id_dir: Union[str, Path],
    restart_iteration: Optional[int] = None,
    dry_run: bool = False,
    final_test_only: bool = False,
    scheduler: Optional[Union[str, Sequence[str]]] = None,
    submit_script_template: Optional[Union[str, Path]] = None,
    job_name: Optional[str] = None,
    queue: Optional[str] = None,
    time_limit: Optional[str] = None,
    extra_params: Optional[Dict] = None,
    submit: Optional[bool] = None,
    **overrides,
):
    """Restart a control loop from an iteration of a previous control loop.

    Continues the control loop in the 'restart_from' directory (the directory
    of its runs and its 'ControlParams.h5') from its iteration
    'restart_iteration' (default: the last completed iteration), instead of
    starting it again from the first solve. The control loop then runs in the
    new directory 'id_dir', with the options of the previous one (the 'Next'
    section of its first run's input file). The previous directory is only
    read. See 'control_id' for how the restart replays the previous loop, and
    'restart_from' there for what it checks.

    The new directory holds links to the runs of the previous loop up to the
    restart iteration (so the numbering of the runs continues), a complete
    'ControlParams.h5', and a record of the restart in 'Restart.yaml'. If the
    previous loop had converged and died in its final convergence test, the
    restart skips the control loop and reuses the solves of the test that
    finished. If the previous loop died in its convergence test before the
    control loop, the restart runs that test again and reuses its solves that
    finished.

    Options that act only after the restart iteration can be changed (the
    'overrides', see 'RESTART_OPTIONS'): 'step_size_constraints',
    'max_iterations', 'residual_tolerance', 'final_convergence_test_tolerance',
    'final_convergence_test_max_polynomial_order', 'broyden_update',
    'globalization', 'max_step', 'globalization_fallback',
    'uphill_detection', 'near_singular_step', 'condition_threshold' and
    'numeric_initial_guess_max_control_residual' (e.g., to start the new
    solves from the previous solution where the previous loop's threshold
    started them from the background). The
    'residual_tolerance' can only be lowered, e.g. to continue a loop that
    converged: the replay accepts and ends on the solves as the previous loop
    did with its tolerance, and only a solve that meets the new tolerance
    ends the restarted loop (see 'restart_previous_options' in
    'control_id'). The restart refuses if the new
    step-size constraints would have changed a replayed iteration (e.g., a
    constraint that binds on a replayed step), and names it. The new
    'broyden_update', 'globalization' and 'max_step' act on the solves after
    the restart iteration only: the replay runs with the previous loop's (see
    'restart_previous_options' in 'control_id'). So a loop that ran without
    a globalization can be restarted with one from any of its iterations,
    e.g., the one before its control residual jumped. The input files of the
    new runs record the changed options in their 'Next' section.

    In a loop with a globalization, every solve is a run, including the
    rejected ones (see 'globalization' in 'control_id'), and the
    'restart_iteration' counts solves. A restart from a rejected solve
    continues the iteration that it was part of.

    With 'final_test_only', the restart replays the previous loop up to the
    'restart_iteration', ends the control loop there and runs only the
    convergence test after it (see 'run_convergence_tests' in 'control_id'),
    at the free data of the last accepted solve up to there. This measures
    how well a loop that stopped without converging is resolved. The previous
    loop must have run with 'run_convergence_tests'.

    With 'dry_run', the restart replays and checks the previous loop, renders
    the input file of its first solve (and checks it with the executable's
    '--check-options'), and stops without solving. The first solve can be one
    of the convergence test before the control loop.

    With a 'scheduler', the restart first runs dry in the subdirectory
    'RestartCheck' of the 'id_dir', then writes a submit script 'Submit.sh'
    from the 'submit_script_template' (with the 'job_name', 'queue',
    'time_limit' and 'extra_params', like 'schedule') that runs the restart
    in the 'id_dir', and submits it unless 'submit' is False.

    Returns the directory of the last run of the control loop (with
    'dry_run': of the rendered run, or None if the replay finished the
    control loop; with a 'scheduler': the submit script).
    """
    restart_from = Path(restart_from).resolve()
    id_dir = Path(id_dir).absolute()
    assert id_dir.resolve() != restart_from, (
        "Restart the control loop in a new directory, not in the directory"
        " of the previous one."
    )
    overrides = {key: value for key, value in overrides.items() if value}
    (
        control_options,
        changed,
        segments,
        completed,
        residual_tolerance_history,
    ) = _restart_control_options(restart_from, overrides)
    last_iteration = len(completed) - 1
    if restart_iteration is None:
        restart_iteration = last_iteration
    assert 0 <= restart_iteration <= last_iteration, (
        "Can restart only from a completed iteration (0 to"
        f" {last_iteration}), not from {restart_iteration}."
    )
    if final_test_only:
        if not control_options.get("run_convergence_tests", False):
            raise ValueError(
                "The previous loop ran without convergence tests, so a restart"
                " can't run only its final convergence test."
            )
        if "max_iterations" in overrides:
            raise ValueError(
                "A restart that runs only the final convergence test does no"
                " control iterations: don't change 'max_iterations'."
            )
        # The replay ends the control loop at the restart iteration
        control_options["max_iterations"] = restart_iteration
    elif control_options.get("max_iterations", DEFAULT_MAX_ITERATIONS) <= (
        restart_iteration
    ):
        raise ValueError(
            "The maximum number of iterations"
            f" {control_options.get('max_iterations', DEFAULT_MAX_ITERATIONS)}"
            " would end the control loop"
            f" in the replayed iterations (up to {restart_iteration})."
        )
    if "control_residual_tolerance" in changed and (
        changed["control_residual_tolerance"]["new"]
        > changed["control_residual_tolerance"]["old"]
    ):
        raise ValueError(
            "A restart can only lower the residual tolerance: a higher one"
            " could end the control loop in the replayed iterations."
        )
    for key, values in changed.items():
        logger.info(
            f"Restart changes '{key}' from {values['old']} to {values['new']}."
        )
    # The previous loop's methods, with which the replay steps to its solves
    # (unless it recorded them in 'Globalization.dat'). The new ones act after
    # the restart iteration.
    previous_options = {}
    for option, default in [
        ("broyden_update", DEFAULT_BROYDEN_UPDATE),
        ("globalization", DEFAULT_GLOBALIZATION),
        ("max_step", None),
        ("globalization_fallback", DEFAULT_GLOBALIZATION_FALLBACK),
        ("uphill_detection", False),
        ("near_singular_step", DEFAULT_NEAR_SINGULAR_STEP),
        ("condition_threshold", None),
        ("residual_tolerance", DEFAULT_RESIDUAL_TOLERANCE),
    ]:
        key = RESTART_OPTIONS[option]
        previous_options[option] = (
            changed[key]["old"]
            if key in changed
            else control_options.get(option, default)
        )
    previous_options["residual_tolerance_history"] = residual_tolerance_history

    if scheduler:
        # Check the restart before scheduling it
        restart_control_id(
            restart_from,
            id_dir / RESTART_CHECK_DIR,
            restart_iteration=restart_iteration,
            dry_run=True,
            final_test_only=final_test_only,
            **overrides,
        )
        restart_command = (
            ["${SPECTRE_CLI}", "bbh", "restart-id", str(restart_from)]
            + ["-o", str(id_dir), "-i", str(restart_iteration)]
            + [
                f"--step-size-constraint={constraint}"
                for constraint in overrides.get("step_size_constraints", [])
            ]
            + [
                f"--{option.replace('_', '-')}={overrides[option]}"
                for option in [
                    "max_iterations",
                    "residual_tolerance",
                    "final_convergence_test_tolerance",
                    "final_convergence_test_max_polynomial_order",
                    "broyden_update",
                    "globalization",
                    "max_step",
                    "globalization_fallback",
                    "trust_region_step",
                    "near_singular_step",
                    "condition_threshold",
                    "numeric_initial_guess_max_control_residual",
                ]
                if option in overrides
            ]
            + (
                ["--uphill-detection"]
                if overrides.get("uphill_detection")
                else []
            )
            + (["--final-test-only"] if final_test_only else [])
            + ["--no-schedule"]
        )
        submit_script = _render_restart_submit_script(
            id_dir,
            restart_command,
            submit_script_template,
            job_name=job_name or f"restart-{restart_from.name}",
            extra_params=extra_params or {},
            queue=queue,
            time_limit=time_limit,
        )
        logger.info(f"Wrote the submit script '{submit_script}'.")
        if submit or (
            submit is None
            and click.confirm(f"Submit '{submit_script}'?", default=True)
        ):
            if isinstance(scheduler, str):
                scheduler = [scheduler]
            process = subprocess.run(
                list(scheduler) + [submit_script.name],
                cwd=id_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            logger.info(f"Submitted '{submit_script}': {process.stdout}")
        return submit_script

    # Link the runs up to the restart iteration
    id_dir.mkdir(parents=True, exist_ok=True)
    assert (
        not list_segments(id_dir) and not (id_dir / "ControlParams.h5").exists()
    ), f"The directory '{id_dir}' already holds a control loop."
    for segment in segments:
        if segment.id > completed[restart_iteration].id:
            break
        (id_dir / segment.path.name).symlink_to(segment.path.resolve())
    # Link the solves of the convergence test before the control loop (unless
    # the restart runs it again, see 'restart_from' in 'control_id'), and
    # those of the convergence test after the control loop that finished. The
    # final test ran with the free data of the last iteration only if the
    # control loop converged there.
    tests_dir = restart_from / "ConvergenceTest"
    has_control_runs = any(
        (segment.path / "InitialData.yaml").exists() for segment in segments[1:]
    )
    if (tests_dir / "Initial").exists() and has_control_runs:
        (id_dir / "ConvergenceTest").mkdir(exist_ok=True)
        (id_dir / "ConvergenceTest" / "Initial").symlink_to(
            (tests_dir / "Initial").resolve()
        )
    elif (tests_dir / "Initial").exists():
        # The previous loop died in the test before the control loop: the
        # restart runs the test again and reuses the solves that finished
        _link_finished_test_solves(
            tests_dir / "Initial",
            id_dir / "ConvergenceTest" / "Initial",
            control_options["control_params"],
        )
    residuals = _read_dat(restart_from / "ControlParams.h5", "Residuals")
    converged = len(residuals) > 0 and np.max(np.abs(residuals[-1])) < (
        control_options.get("residual_tolerance", DEFAULT_RESIDUAL_TOLERANCE)
    )
    if (
        (tests_dir / "Final").exists()
        and restart_iteration == last_iteration
        and converged
    ):
        _link_finished_test_solves(
            tests_dir / "Final",
            id_dir / "ConvergenceTest" / "Final",
            control_options["control_params"],
        )

    # Record the restart and the options it runs with
    with open(id_dir / "Restart.yaml", "w") as open_record:
        yaml.safe_dump(
            dict(
                restart_from=str(restart_from),
                restart_iteration=restart_iteration,
                restart_run=str(completed[restart_iteration].path.resolve()),
                dry_run=dry_run,
                final_test_only=final_test_only,
                changed_options=changed,
                options=control_options,
            ),
            open_record,
        )
    template_options = {
        key: values["new"]
        for key, values in changed.items()
        if key not in RESTART_OPTIONS_IN_TEMPLATE
    }
    id_input_file_template = (
        _restart_input_file_template(id_dir, template_options)
        if template_options
        else None
    )

    first_run_dir = id_dir / segments[0].path.name
    try:
        return control_id(
            id_input_file_path=first_run_dir / "InitialData.yaml",
            id_run_dir=first_run_dir,
            restart_from=restart_from,
            restart_iteration=restart_iteration,
            restart_dry_run=dry_run,
            restart_input_file_template=id_input_file_template,
            restart_previous_options=previous_options,
            **control_options,
        )
    except _RestartDryRun as dry_run_end:
        return dry_run_end.run_dir


def control_id(
    id_input_file_path: Union[str, Path],
    control_params: List[TargetParams],
    id_run_dir: Optional[Union[str, Path]] = None,
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    control_delay: int = DEFAULT_CONTROL_DELAY,
    refinement_level: int = 1,
    polynomial_order: int = 6,
    negative_expansion_bc: bool = True,
    step_size_constraints: Sequence[
        StepSizeConstraint
    ] = DEFAULT_STEP_SIZE_CONSTRAINTS,
    broyden_update: BroydenUpdate = DEFAULT_BROYDEN_UPDATE,
    globalization: Globalization = DEFAULT_GLOBALIZATION,
    max_step: Optional[float] = None,
    globalization_fallback: GlobalizationFallback = (
        DEFAULT_GLOBALIZATION_FALLBACK
    ),
    uphill_detection: bool = False,
    trust_region_internal_doubling: bool = False,
    trust_region_step: TrustRegionStep = DEFAULT_TRUST_REGION_STEP,
    initial_finite_difference: bool = False,
    near_singular_step: NearSingularStep = DEFAULT_NEAR_SINGULAR_STEP,
    condition_threshold: Optional[float] = None,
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
    numeric_initial_guess_max_excision_move: Optional[float] = None,
    numeric_initial_guess_fallback: bool = False,
    numeric_initial_guess_max_control_residual: Optional[float] = None,
    restart_from: Optional[Union[str, Path]] = None,
    restart_iteration: Optional[int] = None,
    restart_dry_run: bool = False,
    restart_input_file_template: Optional[Union[str, Path]] = None,
    restart_previous_options: Optional[Dict] = None,
    excision_spin_a: Optional[Sequence[float]] = None,
    excision_spin_b: Optional[Sequence[float]] = None,
):
    """Control BBH physical parameters.

    This function is called after initial data has been generated and horizons
    have been found in 'PostprocessId.py'. It uses an iterative scheme to drive
    the black hole physical parameters (e.g., masses and spins) closer to the
    desired values.

    For each iteration, this function does the following:

    - Determine new guesses for ID input parameters.

    - Generate initial data using these guesses and post-process it.

    - Compute the difference between the measured physical parameters and their
      desired values.

    Supported control parameters:
      MassA: Mass of the larger black hole.
      MassB: Mass of the smaller black hole.
      DimensionlessSpinA: Dimensionless spin of the larger black hole.
      DimensionlessSpinB: Dimensionless spin of the smaller black hole.
      CenterOfMass: Center of mass integral in general relativity.
      AdmLinearMomentum: ADM linear momentum.
      AdmMass: ADM mass / energy (useful for hyperbolic encounters).
      AdmAngularMomentumZ: ADM angular momentum along the z-axis (useful for
        hyperbolic encounters).

    A subset of these parameters can be chosen as the 'control_params'. The
    input file metadata must contain a 'TargetParams' dictionary with the
    corresponding target values.
    Example of control_params for an equal-mass non-spinning run with minimal
    drift of the center of mass:
    ```yaml
    TargetParams:
        MassA: 0.5
        MassB: 0.5
        DimensionlessSpinA: [0., 0., 0.]
        DimensionlessSpinB: [0., 0., 0.]
        CenterOfMass: [0., 0., 0.]
        AdmLinearMomentum: [0., 0., 0.]
    ```

    The free data is updated with Broyden's method, a quasi-Newton method,
    which is posed in non-dimensional variables (see 'control_scales').
    Diagnostic data is written to 'ControlParams.h5' in the initial-data
    directory: the residuals of the control parameters in 'Residuals.dat', the
    non-dimensional Jacobian in 'Jacobian.dat' (one row per iteration), and the
    scales of the free data and of the residuals, in this order, in
    'ControlScales.dat'. A Jacobian entry in raw units is the non-dimensional
    entry times the residual scale divided by the free-data scale.

    Every solve of the control loop must converge: its postprocessing checks
    the residual of the elliptic solver (see 'elliptic_solve_convergence') and
    raises an 'UnconvergedSolveError' if it didn't converge, before finding
    horizons. The control loop then stops with this error (after the fallback
    to the background, if enabled), because the parameters measured in an
    unconverged solution would steer it with noise.

    Each step of the free data can be shortened by step-size constraints, which
    scale the whole step by a factor alpha in [0, 1] so that its direction is
    preserved:

    - 'mass': the step of each conformal mass is at most 20% of its value.
    - 'com': the larger black hole stays at positive x, i.e., it does not cross
      the origin.
    - 'spin': the effective spin 2 rbar |Omega| of each black hole stays below
      1 - 1e-4, where the apparent-horizon boundary condition has solutions
      (see 'spin_step_size_constraint').

    The alpha of every constraint is computed, logged and written to
    'StepSizeConstraints.dat' in 'ControlParams.h5' in every iteration, along
    with the alpha that was applied and the effective spins after the step.
    Only the constraints listed in 'step_size_constraints' limit the step. If
    they allow no step at all (alpha = 0) the control loop stops with an error.

    Arguments:
      control_params: List of parameters to control.
      id_input_file_path: Path to the input file of the first initial data run.
      id_run_dir: Directory of the first initial data run. If not provided, the
        directory of the input file is used.
      residual_tolerance: Residual tolerance used for termination condition.
        (Default: 1.e-4)
      max_iterations: Maximum of iterations allowed. Note: each iteration is
        very expensive as it needs to solve an entire initial data problem.
        (Default: 30)
      control_delay: Minimum number of iterations before control of delayed
        parameters starts. We have found that delaying the control of
        asymptotic quantities (ADM mass, ADM momenta, and center of mass) helps
        convergence. In addition, their control starts only once the maximum
        residual of the horizon masses and spins is below
        'HORIZON_RESIDUAL_FOR_ASYMPTOTIC_CONTROL' (5e-3). (Default: 2)
      refinement_level: h-refinement used in control loop.
      polynomial_order: p-refinement used in control loop.
      negative_expansion_bc: Place the excisions inside of apparent horizons.
      step_size_constraints: Step-size constraints to enforce, any of 'mass',
        'com' and 'spin' (see above). All of them are computed and reported
        regardless. (Default: ['spin'])
      broyden_update: How Broyden's method updates the Jacobian after a step
        du = u_k - u_{k-1}, in scaled variables. 'paper':
        J += F_k (x) du / (du . du), which assumes that the step was the full
        Newton step, J du = -F_{k-1}. 'secant': the general form of Numerical
        Recipes 3e (Eq. 9.7.17), J += w (x) du / (du . du), where
        w = F_k - (F_{k-1} + J du) is the measured minus the predicted
        residual, so that J du = F_k - F_{k-1} after the update for any step,
        e.g., one shortened by the step-size constraints. Components of w
        below the noise of the residuals, 'BROYDEN_RESIDUAL_NOISE', are set to
        zero, as are those whose control is delayed. A step whose predicted
        change J du of every residual is below that noise can't make progress,
        so the control loop then stops with an error. The two coincide for full
        Newton steps. With a 'globalization', the update is always 'secant'.
        (Default: 'paper')
      globalization: Accept a step of the free data only if it improves the
        solution, measured by f = |F|^2 / 2 of the scaled residuals F / f_scale
        of the parameters whose control is not delayed. Their scaled free data
        is the variable; the delayed free data stays fixed, so the Newton step
        solves the block of the Jacobian of these rows and columns. A rejected
        solve (a 'trial') keeps the free data, and the next solve steps from
        it again. Every solve is a run of the initial-data directory and a row
        of 'Residuals.dat', 'FreeData.dat', 'StepSizeConstraints.dat' and
        'Jacobian.dat' (the Jacobian that the step after it starts from), and
        of 'Globalization.dat', which says whether it was accepted (see
        'GLOBALIZATION_LEGEND'). An iteration of the control loop is an
        accepted step: the delay of the asymptotic controls counts
        iterations, the 'max_iterations' counts solves. A solve that meets the
        'residual_tolerance' is always accepted. The step-size constraints
        shorten every trial step as above, and the Broyden update is 'secant'.
        Options:
        - 'none': every step is taken.
        - 'line_search': backtracking line search of Numerical Recipes 3e
          (Sec. 9.7.1, routine 'lnsrch'). The direction is the Newton step,
          shortened to at most 'max_step' and by the step-size constraints.
          The first trial is the whole direction (alpha = 1), and a trial is
          accepted if f decreases sufficiently,
          f(u + alpha du) <= f(u) + c alpha grad(f) . du, with grad(f) = J^T F
          and c = LINE_SEARCH_SUFFICIENT_DECREASE (1e-4). Otherwise alpha is
          the minimum of a quadratic (first backtrack) or cubic model of f,
          within [0.1, 0.5] times the last alpha.
        - 'trust_region': dogleg steps in a trust region of radius Delta
          (Dennis & Schnabel, Secs. 6.4.2-6.4.3): the Newton step if it is
          shorter than Delta, else the point at distance Delta on the path
          from 0 to the Cauchy point and on to the Newton step. A trial is
          accepted if the ratio rho of the actual to the predicted reduction
          of f, f(u) - |F + J du|^2 / 2, exceeds
          TRUST_REGION_ACCEPTANCE_RATIO (1e-4). Then Delta becomes 1/4 of the
          step if rho < 1/4, or twice Delta (at most 'max_step') if rho > 3/4
          and the step reached Delta. The first Delta is the length of the
          first Newton step, or twice the last accepted step if that is
          shorter (e.g., in a restart), and at most 'max_step'. With
          'trust_region_internal_doubling', an accepted step also tries a
          longer one first (see there).
        Both globalizations reject at most GLOBALIZATION_MAX_TRIALS (4) solves
        along a direction (line search) or from a Jacobian (trust region),
        and stop at a line-search alpha below LINE_SEARCH_MIN_ALPHA (0.01), at
        a step that is not a descent direction of f, or at a step whose
        predicted change of every residual is below BROYDEN_RESIDUAL_NOISE
        (the last two cost no solve), or, with 'uphill_detection', at an
        uphill direction. Then the 'globalization_fallback' acts, once per
        iteration. By default ('reset'), the Jacobian is reset to the
        initial approximation evaluated at the current free data, updated
        with the shortest rejected step of the iteration (the 'secant'
        update), and the globalization tries again from the current free
        data; the trust radius stays. If that fails too, the control loop
        stops with an error. (Default: 'none')
      globalization_fallback: What a globalization does when it finds no
        acceptable step (above): 'reset' the Jacobian, or 'finite_difference':
        recompute the columns j of the Jacobian of the free data that dominate
        the first rejected step du of the current direction (|du_j| >= 10 % of
        max |du_j| over the controlled free data, at most 6, largest first),
        J_ij = (F_i(u + h e_j) - F_i(u)) / h in scaled variables with
        h = 1e-4 along du_j (or against it if a step-size constraint forbids
        that). Each column is a solve, seeded like a trial, that is a run and
        a row of 'Globalization.dat' ('Kind' 1); it is not a step. After the
        last column the method steps again from the same free data (the trust
        radius restarts as at the first iteration). If that fails too, the
        control loop stops. (Default: 'reset')
      uphill_detection: Go to the fallback as soon as the last two rejected
        solves of a direction (line search) or of a Jacobian (trust region)
        both raised f, by amounts whose ratio to the step length differs by
        at most a factor 3 and less than the square root of the ratio of the
        step lengths (which must be >= 1.5): f rises linearly with the step,
        i.e., the direction is uphill, rather than quadratically, as after an
        overshoot. Shrinking the step can't help then. (Default: False)
      trust_region_internal_doubling: The internal doubling of Dennis &
        Schnabel's trust region (Algorithm A6.4.5 TRUSTREGUP, book p. 341,
        step 9c.3, and its step 9a, p. 340): when a trial is accepted, its
        radius was not decreased in this iteration, the step is not the full
        Newton step, the radius is at most 0.99 'max_step', and the model
        predicted the reduction of f within a relative error of 0.1 (or f
        fell faster than the initial slope, a sign of negative curvature),
        the step is kept and the same model (the same Jacobian) is tried at
        twice the radius (at most 'max_step') in the same iteration, which
        costs a solve but no Jacobian update. If the longer step lowers f
        further and is accepted, it replaces the kept one, and may double
        again; otherwise the kept step becomes the iterate and the radius is
        halved back. Such solves are marked in the 'InternalDoubling' column
        of 'Globalization.dat'. Without it, the radius grows only once per
        iteration, so a radius that collapsed takes as many iterations to
        recover as doublings it needs. Needs the 'trust_region'.
        (Default: False)
      trust_region_step: The step of the 'trust_region' when the Newton step
        is longer than Delta: 'dogleg' (above), or 'hook' (see
        'TrustRegion.hook_step'), whose mu is recorded in the 'HookMu' column
        of 'Globalization.dat'. Needs the 'trust_region'. (Default: 'dogleg')
      initial_finite_difference: Before the first step of the loop, recompute
        the columns of the initial Jacobian that dominate its Newton step by
        finite differences, as the 'finite_difference' fallback does for a
        rejected step (same columns, step and records, 'Kind' 1 in
        'Globalization.dat'), and step with the measured columns. The
        initial approximation leaves out how the solution responds to the
        free data, e.g., that near-extremal masses grow several times faster
        with the conformal mass than the identity says, so its first step can
        overshoot. Costs up to 6 solves at the first iteration, which keeps
        its fallback. Needs a 'globalization'. (Default: False)
      near_singular_step: Safeguard of a globalization's Newton step when the
        scaled Jacobian of the controlled rows is nearly singular, i.e., when
        its condition number exceeds the 'condition_threshold' (see
        'near_singular_newton_step'): 'levenberg_marquardt' takes
        -(J^T J + mu I)^{-1} J^T F (Dennis & Schnabel, Sec. 6.5), and
        'truncated_svd' the pseudo-inverse step over the singular directions
        with sigma >= sigma_max / threshold, leaving out the nearly null ones.
        The safeguarded step replaces the Newton step everywhere: it is the
        direction of the line search, and the end of the trust region's
        dogleg path (the Cauchy point and the model f of the acceptance test
        keep J^T J, whereas Dennis & Schnabel's perturbed model uses
        J^T J + mu I for both). At a near-null direction of the true Jacobian
        a Broyden Jacobian can put the residual along that direction, so that
        the Newton step goes almost only along it. 'Globalization.dat' records
        the condition number at every trial. Needs a 'globalization'.
        (Default: 'none')
      condition_threshold: Condition number above which the
        'near_singular_step' acts. (Default: None, i.e., Dennis & Schnabel's
        macheps^(-1/2), about 6.7e7)
      max_step: Longest step of the scaled free data u / u_scale of a
        globalization: the line search shortens longer Newton steps to it, and
        the trust radius never exceeds it. (Default: None, i.e., 100 times
        max(|u / u_scale|, number of free data), as Numerical Recipes'
        'newt', which only guards against absurd steps)
      run_convergence_tests: Run resolution convergence tests. A test before
        the control loop selects the polynomial order for the control loop,
        and a test after the control loop checks that it was appropriate. The
        test after the control loop also runs when the loop runs out of
        solves or a globalization stops it, at the free data of the last
        accepted solve. The solves of the tests run in the
        'ConvergenceTest/Initial' and 'ConvergenceTest/Final' directories next
        to the control-loop runs, and the convergence errors are written to
        'ControlParams.h5'. See '_convergence_test' for details.
        (Default: False)
      convergence_test_tolerance: Tolerance of the convergence tests.
        (Default: 1e-5)
      initial_convergence_test_max_polynomial_order: Highest polynomial order
        of the convergence test before the control loop. If no polynomial
        order up to it meets the tolerance, the control loop runs at it.
        (Default: 'CONVERGENCE_TEST_MAX_POLYNOMIAL_ORDER', 12)
      final_convergence_test_tolerance: Tolerance of the convergence test
        after the control loop. (Default: the 'convergence_test_tolerance')
      final_convergence_test_max_polynomial_order: If no polynomial order of
        the convergence test after the control loop meets its tolerance, the
        test climbs up to this polynomial order until one does. (Default:
        max(8, P + 2), where P is the polynomial order of the control loop,
        i.e., no climb)
      numeric_initial_guess: Start every solve after the first from the
        solution of the previous solve, interpolated to the new grid and
        extrapolated into the parts of the excisions that the new domain
        covers, instead of from the background. (Default: False)
      numeric_initial_guess_in_tests: Start every solve of the convergence
        tests from the solution at the nearest polynomial order that is already
        solved. See '_convergence_test'. (Default: False)
      elliptic_absolute_residual: Absolute residual at which the elliptic
        solver's Newton iterations stop in every solve of the control loop and
        the convergence tests (the linear solver's is ten times smaller).
        (Default: None, i.e., the input file template's)
      elliptic_max_iterations: Maximum number of the elliptic solver's Newton
        iterations in every solve of the control loop and the convergence
        tests. (Default: None, i.e., the input file template's, 40)
      isolated_horizon_lapse: Set the excision lapse condition of both holes to
        each hole's isolated Kerr lapse instead of the superposed background
        lapse, in every solve of the control loop and the convergence tests.
        (Default: False, the superposed lapse)
      monopole_guess: Start every solve that does not start from a
        previous solution from the superposed background plus the
        monopoles M / 2r of the target masses that its windows remove
        (SolveXcts' 'MonopoleGuess'), instead of the background alone.
        (Default: False, the background)
      numeric_initial_guess_max_excision_move: With 'numeric_initial_guess',
        start a solve from the previous solution only if the step of the free
        data makes the new domain reach less deep than this fraction of the
        excision radii into the old excisions (see 'excision_move'); otherwise
        start it from the background. Deep reaches happen in the first
        iterations (shrinking excisions) and when the control of the center of
        mass starts (moving centers); there the extrapolation of the old
        solution into the old excisions can be a worse guess than the
        background. (Default: None, i.e., always start from the previous
        solution)
      excision_spin_a: Spin that sets the excision radius of black hole A in
        every solve (also of the convergence tests), in place of its background
        spin (see 'id_parameters' in InitialData.py). Held fixed. (Default:
        None, the background spin)
      excision_spin_b: Same for black hole B.
      numeric_initial_guess_fallback: With 'numeric_initial_guess', watch every
        solve that starts from the previous solution, and redo it from the
        background if a full Newton step raises the residual more than
        'SEEDED_SOLVE_MAX_RESIDUAL_GROWTH' times above the residual of the
        initial guess (the solve is stopped as soon as this happens), if its
        Newton solver doesn't converge (see 'elliptic_solve_convergence'), or
        if it fails. The output of these
        solves goes to 'spectre.out' in their directory. (Default: False)
      numeric_initial_guess_max_control_residual: With 'numeric_initial_guess',
        start a solve from the previous solution only if the control residual
        of the previous solve (the maximum over all controlled parameters of
        |measured - target|, the number compared with the
        'residual_tolerance', including the parameters whose control is still
        delayed) is below this value; otherwise start it from the background.
        A large control residual means a large step of the free data, for
        which the previous solution can be a worse guess than the background.
        Combines with 'numeric_initial_guess_max_excision_move': a solve starts
        from the previous solution only if both allow it. (Default: None,
        i.e., no condition on the control residual)
      restart_from: Directory of a previous control loop of the same initial
        data with the same options, to continue from its iteration
        'restart_iteration' instead of starting from the first solve. Use
        'restart_control_id', which sets up the new directory: the
        'id_run_dir' is then a link to the first run of the previous loop in
        the new directory, which holds links to its runs up to the restart
        iteration. The control loop replays the previous loop up to the
        restart iteration: it runs its own steps, but instead of solving it
        measures the parameters in the recorded runs. It stops with an error
        unless the replay reproduces the recorded free data (in the input
        files of the runs, and in 'FreeData.dat' if the previous loop wrote
        it), residuals, scales, Jacobians, and step sizes (in its
        'ControlParams.h5') to 'RESTART_RELATIVE_TOLERANCE'. So the restarted
        loop continues with the state of the previous one: free data,
        residuals, Jacobian, delayed controls, and the run to start the next
        solve from. With 'run_convergence_tests', the polynomial order of
        the control loop is the one of the previous loop's control runs
        (the test before the control loop runs again only if the previous
        loop has no run after its first), and the test after the control
        loop reuses the solves at the polynomial orders that are already in
        its directory. (Default: None, i.e., no restart)
      restart_iteration: Iteration of the previous loop to restart from (see
        'restart_from'). The new control loop solves again none of the
        iterations up to and including this one. (Default: the last
        completed iteration)
      restart_dry_run: Stop a restart before its first solve, after
        rendering and checking its input file (see 'restart_control_id').
      restart_input_file_template: Input file template of the solves after
        the restart iteration (see 'restart_control_id'). (Default: the
        pipeline's)
      restart_previous_options: The 'broyden_update', 'globalization',
        'max_step', 'globalization_fallback', 'uphill_detection',
        'near_singular_step', 'condition_threshold' and
        'residual_tolerance' (or 'residual_tolerance_history', the tolerance
        of each solve, see '_residual_tolerance_history') of the previous
        loop
        (see 'restart_from'), with which the replay steps to and updates with
        its solves if it recorded no 'Globalization.dat'. Otherwise the
        replay takes each solve's methods from that table. The
        'broyden_update', 'globalization' and 'max_step' of this loop act on
        the solves after the restart iteration only. (Default: this loop's
        options)
    """

    assert (
        len(control_params) > 0
    ), "At least one control parameter must be specified."
    for constraint in step_size_constraints:
        assert constraint in STEP_SIZE_CONSTRAINTS, (
            f"Unknown step-size constraint '{constraint}'. Choose from"
            f" {STEP_SIZE_CONSTRAINTS}."
        )
    assert broyden_update in BROYDEN_UPDATES, (
        f"Unknown Broyden update '{broyden_update}'. Choose from"
        f" {BROYDEN_UPDATES}."
    )
    assert (
        globalization in GLOBALIZATIONS
    ), f"Unknown globalization '{globalization}'. Choose from {GLOBALIZATIONS}."
    assert max_step is None or max_step > 0.0, "The 'max_step' must be > 0."
    assert globalization_fallback in GLOBALIZATION_FALLBACKS, (
        f"Unknown globalization fallback '{globalization_fallback}'. Choose"
        f" from {GLOBALIZATION_FALLBACKS}."
    )
    assert near_singular_step in NEAR_SINGULAR_STEPS, (
        f"Unknown near-singular step '{near_singular_step}'. Choose from"
        f" {NEAR_SINGULAR_STEPS}."
    )
    assert near_singular_step == "none" or globalization != "none", (
        "The 'near_singular_step' safeguards the Newton step of a"
        " globalization, so it needs a 'globalization'."
    )
    assert (
        condition_threshold is None or condition_threshold > 1.0
    ), "The 'condition_threshold' must be > 1."
    assert not trust_region_internal_doubling or (
        globalization == "trust_region"
    ), "The 'trust_region_internal_doubling' needs the 'trust_region'."
    assert trust_region_step in TRUST_REGION_STEPS, (
        f"Unknown trust-region step '{trust_region_step}'. Choose from"
        f" {TRUST_REGION_STEPS}."
    )
    assert trust_region_step == DEFAULT_TRUST_REGION_STEP or (
        globalization == "trust_region"
    ), "The 'trust_region_step' needs the 'trust_region'."
    assert not initial_finite_difference or (
        globalization != "none"
    ), "The 'initial_finite_difference' needs a 'globalization'."
    resolved_condition_threshold = (
        DEFAULT_CONDITION_THRESHOLD
        if condition_threshold is None
        else float(condition_threshold)
    )
    if restart_previous_options is None:
        restart_previous_options = {}
    # A restart may lower the residual tolerance (see 'restart_control_id'):
    # the replayed solves are accepted and end the loop as with the previous
    # loop's tolerance, and only the new one ends the restarted loop
    residual_tolerance_history = restart_previous_options.get(
        "residual_tolerance_history",
        [
            (
                0,
                restart_previous_options.get(
                    "residual_tolerance", residual_tolerance
                ),
            )
        ],
    )

    def previous_residual_tolerance(solve):
        """Tolerance with which the previous loop ran the 'solve'"""
        return [
            tolerance
            for first_solve, tolerance in residual_tolerance_history
            if first_solve <= solve
        ][-1]

    # Spins that set the excision radii in place of the background spins, if
    # given (passed to every 'generate_id' and 'id_parameters')
    excision_spins = {
        key: list(value)
        for key, value in dict(
            excision_spin_a=excision_spin_a, excision_spin_b=excision_spin_b
        ).items()
        if value is not None
    }
    # The input files of the solves record the options that differ from the
    # defaults (see 'generate_id')
    globalization_options = {}
    if broyden_update != DEFAULT_BROYDEN_UPDATE:
        globalization_options["control_broyden_update"] = broyden_update
    if globalization != DEFAULT_GLOBALIZATION:
        globalization_options["control_globalization"] = globalization
    if max_step is not None:
        globalization_options["control_max_step"] = max_step
    if globalization_fallback != DEFAULT_GLOBALIZATION_FALLBACK:
        globalization_options["control_globalization_fallback"] = (
            globalization_fallback
        )
    if uphill_detection:
        globalization_options["control_uphill_detection"] = True
    if trust_region_internal_doubling:
        globalization_options["control_trust_region_internal_doubling"] = True
    if trust_region_step != DEFAULT_TRUST_REGION_STEP:
        globalization_options["control_trust_region_step"] = trust_region_step
    if initial_finite_difference:
        globalization_options["control_initial_finite_difference"] = True
    if near_singular_step != DEFAULT_NEAR_SINGULAR_STEP:
        globalization_options["control_near_singular_step"] = near_singular_step
    if condition_threshold is not None:
        globalization_options["control_condition_threshold"] = (
            condition_threshold
        )

    # Read input file
    if id_run_dir is None:
        id_run_dir = Path(id_input_file_path).resolve().parent
    with open(id_input_file_path, "r") as open_input_file:
        id_metadata, id_input_file = yaml.safe_load_all(open_input_file)
    target_params = id_metadata["TargetParams"]
    initial_free_data, separation = _free_data_from_input_file(
        id_metadata, id_input_file
    )
    # Spins of the Kerr backgrounds (by default the target spins). They stay
    # fixed, and the Kerr relations of the initial Jacobian, the scales and
    # the step-size constraints use them.
    conformal_spins = {
        "DimensionlessSpinA": initial_free_data["conformal_spin_a"],
        "DimensionlessSpinB": initial_free_data["conformal_spin_b"],
    }
    Newtonian_x_A = (
        target_params["MassB"]
        / (target_params["MassA"] + target_params["MassB"])
        * separation
    )

    # Prepare file and legends to output diagnostic data. Every run of the
    # control loop is a segment in the initial-data directory, so the diagnostic
    # data goes next to them. A restarted control loop runs in a new directory,
    # whose first runs are links to the runs of the previous loop.
    if restart_from is None:
        id_dir = Path(id_run_dir).resolve().parent
    else:
        id_dir = Path(id_run_dir).absolute().parent
    output_filename = str(id_dir / "ControlParams.h5")
    residual_legend = []
    free_data_legend = []
    jacobian_legend = []
    step_size_legend = [
        "MassAlpha",
        "CenterOfMassAlpha",
        "SpinAlpha",
        "AppliedAlpha",
        "EffectiveSpinA",
        "EffectiveSpinB",
    ]
    for param in control_params:
        free_data = FreeDataFromParams[param]
        if param in ScalarQuantities:
            residual_legend.append(param)
            free_data_legend.append(free_data)
        else:
            residual_legend.extend([f"{param}_{xyz}" for xyz in "xyz"])
            free_data_legend.extend([f"{free_data}_{xyz}" for xyz in "xyz"])
    for residual in residual_legend:
        for free_data in [
            FreeDataFromParams[param] for param in control_params
        ]:
            if free_data in ScalarQuantities:
                jacobian_legend.append(f"d{residual} / d{free_data}")
            else:
                jacobian_legend.extend(
                    [f"d{residual} / d{free_data}_{xyz}" for xyz in "xyz"]
                )

    # Restart: the recorded runs and diagnostic data of the previous loop
    recorded_runs: List[Segment] = []
    recorded_data: Dict[str, np.ndarray] = {}
    if restart_from is not None:
        restart_from = Path(restart_from).resolve()
        assert restart_from != id_dir.resolve(), (
            "Restart the control loop in a new directory, not in the"
            " directory of the previous one."
        )
        assert not Path(output_filename).exists(), (
            f"'{output_filename}' exists. Restart the control loop in a new"
            " directory."
        )
        _, recorded_runs = _control_runs(restart_from, control_params)
        for subfile_name in [
            "Residuals",
            "FreeData",
            "ControlScales",
            "Jacobian",
            "StepSizeConstraints",
            "Globalization",
        ]:
            recorded_data[subfile_name] = _read_dat(
                restart_from / "ControlParams.h5", subfile_name
            )
        assert len(recorded_runs) == len(recorded_data["Residuals"]), (
            f"The previous control loop in '{restart_from}' has"
            f" {len(recorded_runs)} runs whose parameters can be measured, but"
            f" its 'ControlParams.h5' records {len(recorded_data['Residuals'])}"
            " residuals."
        )
        if restart_iteration is None:
            restart_iteration = len(recorded_runs) - 1
        assert 0 <= restart_iteration < len(recorded_runs), (
            "Can restart only from a completed iteration (0 to"
            f" {len(recorded_runs) - 1}), not from {restart_iteration}."
        )
        logger.info(
            f"Restarting the control loop in '{restart_from}' from its"
            f" iteration {restart_iteration}: replaying iterations 0 to"
            f" {restart_iteration} from its runs."
        )

    def replaying(iteration):
        return restart_from is not None and iteration <= restart_iteration

    def check_replay(
        subfile_name, row, values, first_columns=False, equal_nan=False
    ):
        """Stop the restart if the replay doesn't reproduce the 'row' of the
        previous loop's subfile (if it has that row), or only its first
        columns"""
        recorded = recorded_data.get(subfile_name)
        if recorded is None or row >= len(recorded):
            return
        values = np.asarray(values, dtype=float)
        if first_columns:
            recorded = recorded[:, : values.size]
        if recorded[row].shape != values.shape or not np.allclose(
            values,
            recorded[row],
            rtol=RESTART_RELATIVE_TOLERANCE,
            atol=RESTART_ABSOLUTE_TOLERANCE,
            equal_nan=equal_nan,
        ):
            raise RuntimeError(
                f"The restart doesn't reproduce row {row} of '{subfile_name}'"
                f" of the control loop in '{restart_from}': replayed {values},"
                f" recorded {recorded[row]}. Did the previous loop run other"
                " code or other options?"
            )
        logger.info(
            f"Replayed row {row} of '{subfile_name}' (max deviation"
            f" {np.max(np.abs(values - recorded[row]), initial=0.0):e})."
        )

    def check_replayed_free_data(free_data, run_dir):
        """Stop the restart if the free data doesn't match the input file of
        the recorded run"""
        with open(Path(run_dir) / "InitialData.yaml", "r") as open_input_file:
            run_metadata, run_input_file = yaml.safe_load_all(open_input_file)
        recorded_free_data, _ = _free_data_from_input_file(
            run_metadata, run_input_file
        )
        for key, value in free_data.items():
            if not np.allclose(
                value,
                recorded_free_data[key],
                rtol=RESTART_RELATIVE_TOLERANCE,
                atol=RESTART_ABSOLUTE_TOLERANCE,
            ):
                raise RuntimeError(
                    "The restart doesn't reproduce the free data of the run"
                    f" '{run_dir}': replayed {key} = {value}, the run has"
                    f" {recorded_free_data[key]}. Did the previous loop run"
                    " other code or other options?"
                )

    # Index of the last solve, i.e., of its row in 'Residuals.dat'. Without a
    # globalization (see 'globalization') every solve is an iteration.
    solve = -1
    # Run of the last solve
    control_run_dir = id_run_dir
    # Free data and control residual (max |F|, as compared with the
    # 'residual_tolerance') of the last solve
    solve_free_data = initial_free_data.copy()
    solve_control_residual = None
    # Run, free data and control residual of the last accepted solve, i.e.,
    # of the free data that the control loop steps from. Without a
    # globalization every solve is accepted.
    accepted_run_dir = control_run_dir
    previous_free_data = initial_free_data.copy()
    previous_control_residual = None

    def accept_solve():
        nonlocal accepted_run_dir
        nonlocal previous_control_residual
        accepted_run_dir = control_run_dir
        previous_free_data.clear()
        previous_free_data.update(solve_free_data)
        previous_control_residual = solve_control_residual

    def residual_of_run(run_dir):
        """Residual of the physical parameters measured in the run 'run_dir'"""
        measured_params = _measured_params(run_dir, control_params)
        residual = np.array([])
        for key in control_params:
            target = target_params[key]
            assert target is not None, (
                f"Attempting to control parameter '{key}' but no target value"
                " is provided."
            )
            if key in ScalarQuantities:
                residual = np.append(residual, [measured_params[key] - target])
            else:
                residual = np.append(residual, measured_params[key] - target)
        return residual

    # Function to be minimized
    def Residual(u):
        nonlocal solve
        nonlocal control_run_dir
        nonlocal solve_control_residual

        solve += 1
        if solve > 0:
            logger.info(
                "\n"
                "=========================================="
                f" Control of BBH Parameters ({solve}) "
                "=========================================="
            )
            # Start with initial free data choices and update the ones being
            # controlled in `control_params` with the numeric value from `u`
            free_data = initial_free_data.copy()
            u_iterator = iter(u)
            for key in [FreeDataFromParams[param] for param in control_params]:
                if key in ScalarQuantities:
                    free_data[key] = next(u_iterator)
                else:
                    free_data[key] = [next(u_iterator) for _ in range(3)]

            # Start from the solution of the previous solve, unless the
            # previous control residual or the step of the free data is too
            # large. The excisions move between solves, so the importer
            # extrapolates into them.
            seed = numeric_initial_guess
            # One entry per condition: (description, whether it allows seeding)
            seed_conditions = []
            if (
                numeric_initial_guess
                and numeric_initial_guess_max_control_residual is not None
            ):
                allowed = (
                    previous_control_residual
                    < numeric_initial_guess_max_control_residual
                )
                seed_conditions.append(
                    (
                        (
                            "previous control residual ="
                            f" {previous_control_residual:e}"
                            f" ({'<' if allowed else '>='}"
                            f" {numeric_initial_guess_max_control_residual:e})"
                        ),
                        allowed,
                    )
                )
            if (
                numeric_initial_guess
                and numeric_initial_guess_max_excision_move is not None
            ):
                geometry = lambda free_data: id_parameters(
                    **free_data,
                    **excision_spins,
                    separation=separation,
                    refinement_level=refinement_level,
                    polynomial_order=polynomial_order,
                    negative_expansion_bc=negative_expansion_bc,
                    target_params=target_params,
                )
                move = excision_move(
                    geometry(previous_free_data), geometry(free_data)
                )
                allowed = move < numeric_initial_guess_max_excision_move
                seed_conditions.append(
                    (
                        (
                            f"excision move = {move:e}"
                            f" ({'<' if allowed else '>='}"
                            f" {numeric_initial_guess_max_excision_move:e})"
                        ),
                        allowed,
                    )
                )
            if seed_conditions:
                seed = all(allowed for _, allowed in seed_conditions)
                logger.info(
                    "Numeric initial guess: "
                    + ", ".join(text for text, _ in seed_conditions)
                    + ": start from the "
                    + ("previous solution." if seed else "background.")
                )

            if replaying(solve):
                # Measure the parameters in the recorded run of the previous
                # control loop instead of solving
                control_run_dir = str(id_dir / recorded_runs[solve].path.name)
                check_replayed_free_data(free_data, control_run_dir)
                logger.info(
                    f"Replayed control iteration {solve} from the run"
                    f" '{Path(control_run_dir).resolve()}'."
                )
            else:
                # Run ID and find horizons. The run continues the sequence of
                # initial-data runs in the 'id_dir', like any other run.
                guess_in_tests = numeric_initial_guess_in_tests

                def run_id(initial_guess_file_glob, **kwargs):
                    generate_id(
                        target_params,
                        **free_data,
                        separation=separation,
                        segments_dir=id_dir,
                        control=False,
                        evolve=False,
                        scheduler=None,
                        refinement_level=refinement_level,
                        polynomial_order=polynomial_order,
                        negative_expansion_bc=negative_expansion_bc,
                        numeric_initial_guess=numeric_initial_guess,
                        numeric_initial_guess_in_tests=guess_in_tests,
                        elliptic_absolute_residual=elliptic_absolute_residual,
                        elliptic_max_iterations=elliptic_max_iterations,
                        isolated_horizon_lapse=isolated_horizon_lapse,
                        monopole_guess=monopole_guess,
                        numeric_initial_guess_max_control_residual=(
                            numeric_initial_guess_max_control_residual
                        ),
                        initial_guess_file_glob=initial_guess_file_glob,
                        **excision_spins,
                        **(
                            dict(
                                id_input_file_template=(
                                    restart_input_file_template
                                )
                            )
                            if restart_input_file_template is not None
                            else {}
                        ),
                        **globalization_options,
                        **kwargs,
                    )

                seed_glob = str(
                    Path(accepted_run_dir).resolve() / "BbhVolume*.h5"
                )
                if restart_dry_run:
                    # Render and check the input file, but don't solve
                    run_id(seed_glob if seed else None, submit=False)
                    run_dir = Segment.last(id_dir).path
                    logger.info(
                        "Dry run of the restart: the replay reproduces the"
                        " previous loop, and the input file of iteration"
                        f" {solve} is in '{run_dir}'. Not solving."
                    )
                    raise _RestartDryRun(run_dir)
                try:
                    if not seed:
                        run_id(None)
                    elif not numeric_initial_guess_fallback:
                        run_id(seed_glob)
                    else:
                        previous_segment = Segment.last(id_dir)
                        stop, failure = threading.Event(), []
                        watcher = threading.Thread(
                            target=_watch_seeded_solve,
                            args=(
                                id_dir,
                                (
                                    previous_segment.path
                                    if previous_segment
                                    else None
                                ),
                                stop,
                                failure,
                            ),
                            daemon=True,
                        )
                        watcher.start()
                        try:
                            run_id(seed_glob, redirect_output=True)
                        except subprocess.CalledProcessError as error:
                            if not failure:
                                failure.append(
                                    "the solve exited with code"
                                    f" {error.returncode}"
                                )
                        except UnconvergedSolveError as error:
                            # Raised by the postprocessing of the solve (see
                            # 'PostprocessId.py')
                            failure.append(str(error))
                        finally:
                            stop.set()
                            watcher.join()
                        if failure:
                            logger.warning(
                                "The solve from the previous solution failed:"
                                f" {failure[0].rstrip('.')}. Solving again from"
                                " the background."
                            )
                            run_id(None)
                except UnconvergedSolveError as error:
                    # The postprocessing of the solve stops before finding
                    # horizons if the solve didn't converge. The measured
                    # parameters of an unconverged solve would steer the
                    # control loop with noise.
                    raise UnconvergedSolveError(
                        f"Control iteration {solve}: {error} Stopping the"
                        " control loop."
                    ) from error
                control_run_dir = str(Segment.last(id_dir).path)
            solve_free_data.clear()
            solve_free_data.update(free_data)

        residual = residual_of_run(control_run_dir)
        solve_control_residual = float(np.max(np.abs(residual)))
        logger.info(f"Control Residual = {solve_control_residual:e}")
        if replaying(solve):
            check_replay("Residuals", solve, residual)
            check_replay("FreeData", solve, u)
        with spectre_h5.H5File(output_filename, "a") as output_file:
            dat_file = output_file.try_insert_dat(
                "Residuals", residual_legend, 0
            )
            dat_file.append(residual)
            output_file.close_current_object()
            # The free data of the solve, at full precision
            dat_file = output_file.try_insert_dat(
                "FreeData", free_data_legend, 0
            )
            dat_file.append(np.asarray(u, dtype=float))

        return residual

    # Initial guess for free data
    u = np.array([])
    for key in [FreeDataFromParams[param] for param in control_params]:
        if key in ScalarQuantities:
            u = np.append(u, [initial_free_data[key]])
        else:
            u = np.append(u, initial_free_data[key])

    # Initial residual. 'F' has the delayed components zeroed while their
    # control is delayed, 'F_measured' doesn't.
    F = Residual(u)
    F_measured = F.copy()
    accept_solve()

    # A restart takes the polynomial order that the previous loop selected
    # from its control runs (the first run after the first), if it has any
    restarted_polynomial_order = None
    if run_convergence_tests and restart_from is not None:
        for segment in list_segments(restart_from)[1:]:
            if not (segment.path / "InitialData.yaml").exists():
                continue
            with open(segment.path / "InitialData.yaml", "r") as open_file:
                run_metadata, _ = yaml.safe_load_all(open_file)
            restarted_polynomial_order = int(
                run_metadata["Next"]["With"]["control_polynomial_order"]
            )
            logger.info(
                "Restart: the previous loop's control runs used"
                f" P={restarted_polynomial_order} (from '{segment.path}')."
            )
            # The errors of the previous loop's convergence test
            with h5py.File(restart_from / "ControlParams.h5", "r") as source:
                if "InitialConvergenceTest.dat" in source:
                    with h5py.File(output_filename, "a") as target:
                        source.copy(
                            source["InitialConvergenceTest.dat"],
                            target,
                            "InitialConvergenceTest.dat",
                        )
            break

    # Select the polynomial order for the control loop
    solve_0_polynomial_order = polynomial_order
    if restarted_polynomial_order is not None:
        polynomial_order = restarted_polynomial_order
    elif run_convergence_tests:
        polynomial_order = _convergence_test(
            run_dir=control_run_dir,
            test_dir=id_dir / "ConvergenceTest" / "Initial",
            polynomial_order=polynomial_order,
            target_params=target_params,
            free_data=initial_free_data.copy(),
            separation=separation,
            refinement_level=refinement_level,
            negative_expansion_bc=negative_expansion_bc,
            control_params=control_params,
            tolerance=convergence_test_tolerance,
            max_polynomial_order=initial_convergence_test_max_polynomial_order,
            mode="initial",
            output_filename=output_filename,
            numeric_initial_guess=numeric_initial_guess_in_tests,
            elliptic_absolute_residual=elliptic_absolute_residual,
            elliptic_max_iterations=elliptic_max_iterations,
            isolated_horizon_lapse=isolated_horizon_lapse,
            monopole_guess=monopole_guess,
            # A restart of a loop that died in this test (before any control
            # run) reuses the solves that finished, and a dry run stops at the
            # first solve that it would run
            reuse_solves=restart_from is not None,
            dry_run=restart_dry_run,
            excision_spins=excision_spins,
        )

    # The control loop runs at the selected polynomial order. If it differs
    # from that of solve 0, the residuals of the two orders differ by the
    # truncation error at the same free data, and a globalization would
    # compare the f of its trials with that of solve 0 across that difference
    # (a loop whose source had converged the controlled residuals at the order
    # of solve 0 can then find no step that decreases f). So the loop steps
    # from the solve of the initial convergence test at the selected order,
    # which has the free data of solve 0. Its residual is recorded in
    # 'SelectedOrderResidual.dat'. A restart does so only if the previous loop
    # did (loops before this change didn't), so that it replays the same steps.
    selected_order_run_dir = (
        id_dir / "ConvergenceTest" / "Initial" / f"P{polynomial_order:02d}"
    )
    step_from_selected_order = (
        run_convergence_tests
        and polynomial_order != solve_0_polynomial_order
        and selected_order_run_dir.exists()
    )
    if step_from_selected_order and restart_from is not None:
        with h5py.File(restart_from / "ControlParams.h5", "r") as source:
            step_from_selected_order = "SelectedOrderResidual.dat" in source
    if step_from_selected_order:
        control_run_dir = str(selected_order_run_dir.resolve())
        F = residual_of_run(control_run_dir)
        F_measured = F.copy()
        solve_control_residual = float(np.max(np.abs(F)))
        accept_solve()
        logger.info(
            f"The control loop steps from the solve at P={polynomial_order}"
            f" of the initial convergence test ('{control_run_dir}'), which"
            f" has the free data of solve 0 (P={solve_0_polynomial_order}):"
            f" Control Residual = {solve_control_residual:e}."
        )
        with spectre_h5.H5File(output_filename, "a") as output_file:
            dat_file = output_file.try_insert_dat(
                "SelectedOrderResidual",
                ["PolynomialOrder"] + residual_legend,
                0,
            )
            dat_file.append(np.concatenate([[polynomial_order], F]))

    # Prepare map between parameters and their indices so that we can specify
    # Jacobian terms below
    param_index_map = dict()
    param_index = 0
    for param in control_params:
        param_index_map[param] = param_index
        param_index_map[FreeDataFromParams[param]] = param_index
        param_index += 1 if param in ScalarQuantities else 3

    def free_data_at(u, key):
        """Free data 'key' at the controlled free data 'u'. Free data that is
        not controlled keeps its initial value."""
        if key not in param_index_map:
            return initial_free_data[key]
        idx = param_index_map[key]
        return u[idx] if key in ScalarQuantities else u[idx : idx + 3]

    def initial_jacobian(u):
        """The approximate Jacobian of the papers, in raw units, evaluated at
        the free data 'u'. The control loop starts from it at the initial
        free data, and a globalization resets to it (see 'globalization')."""
        # Initialize Jacobian as an identity matrix
        J = np.identity(len(u))

        # Adjust non-unity components of the Jacobian
        #
        # The expressions below come from differentiating the Kerr expressions
        # chi = - 2 r Omega and r = M (1 + sqrt(1 - chi^2)), where chi is the
        # dimensionless spin, r is the horizon radius, Omega is the horizon
        # rotation, and M is the mass. A spin that is not controlled has no
        # row, and a mass that is not controlled has no column.
        for spin_key, mass_key, horizon_rotation in zip(
            ["DimensionlessSpinA", "DimensionlessSpinB"],
            ["conformal_mass_a", "conformal_mass_b"],
            [
                free_data_at(u, "horizon_rotation_a"),
                free_data_at(u, "horizon_rotation_b"),
            ],
        ):
            if spin_key not in control_params:
                continue
            conformal_mass = free_data_at(u, mass_key)
            conformal_spin = conformal_spins[spin_key]
            spin_term = 1.0 + np.sqrt(
                1 - np.dot(conformal_spin, conformal_spin)
            )
            for i in range(3):
                if mass_key in param_index_map:
                    J[
                        param_index_map[spin_key] + i,
                        param_index_map[mass_key],
                    ] = (
                        -2.0 * horizon_rotation[i] * spin_term
                    )
                J[
                    param_index_map[spin_key] + i,
                    param_index_map[spin_key] + i,
                ] = (
                    -2.0 * conformal_mass * spin_term
                )
        # The expression below is the reduced mass of the system, which shows up
        # in the Newtonian expressions further below.
        q = target_params["MassRatio"]
        eta = q / (q + 1) ** 2
        # The expressions below come from differentiating the Newtonian
        # approximation E_ADM ~ M + 1/2 eta adot0^2 D0^2, where adot0 is the
        # initial radial expansion velocity and D0 is the initial
        # separation. They are evaluated under the conditions M=1 and q=MA/MB,
        # which holds (at least approximately) for the initial guess of the
        # free data.
        if "AdmMass" in control_params:
            adot0 = free_data_at(u, "radial_expansion_velocity")
            J[
                param_index_map["AdmMass"],
                param_index_map["radial_expansion_velocity"],
            ] = (
                eta * adot0 * separation**2
            )
            if "MassA" in control_params:
                J[
                    param_index_map["AdmMass"],
                    param_index_map["conformal_mass_a"],
                ] = (
                    1.0 + 0.5 * eta / q * adot0**2 * separation**2
                )
            if "MassB" in control_params:
                J[
                    param_index_map["AdmMass"],
                    param_index_map["conformal_mass_b"],
                ] = (
                    1.0 + 0.5 * q * eta * adot0**2 * separation**2
                )
        # The expressions below come from differentiating the Newtonian
        # approximation J_ADM ~ eta D0^2 Omega0, where D0 is the initial
        # separation and Omega0 is the initial angular orbital velocity.
        if "AdmAngularMomentumZ" in control_params:
            OmegaZ0 = free_data_at(u, "orbital_angular_velocity")
            J[
                param_index_map["AdmAngularMomentumZ"],
                param_index_map["orbital_angular_velocity"],
            ] = (
                eta * separation**2
            )
            if "MassA" in control_params:
                J[
                    param_index_map["AdmAngularMomentumZ"],
                    param_index_map["conformal_mass_a"],
                ] = (
                    eta / q * separation**2 * OmegaZ0
                )
            if "MassB" in control_params:
                J[
                    param_index_map["AdmAngularMomentumZ"],
                    param_index_map["conformal_mass_b"],
                ] = (
                    q * eta * separation**2 * OmegaZ0
                )
        return J

    J = initial_jacobian(u)

    # Non-dimensionalize the Newton system. From here on J is the Jacobian of
    # the scaled residual F / f_scale with respect to the scaled free data
    # u / u_scale, so that all of its entries are O(1); see 'control_scales'.
    # Only the linear algebra (the Newton step and the Broyden update) works in
    # scaled variables. Everything else keeps working in raw units.
    u_scale, f_scale = control_scales(
        control_params,
        param_index_map,
        target_params,
        u,
        len(u),
        conformal_spins=conformal_spins,
    )
    J *= u_scale[np.newaxis, :] / f_scale[:, np.newaxis]
    if restart_from is not None:
        check_replay("ControlScales", 0, np.concatenate([u_scale, f_scale]))
        check_replay("Jacobian", 0, J.flatten())
    with spectre_h5.H5File(output_filename, "a") as output_file:
        dat_file = output_file.try_insert_dat(
            "ControlScales", free_data_legend + residual_legend, 0
        )
        dat_file.append(np.concatenate([u_scale, f_scale]))
        output_file.close_current_object()
        dat_file = output_file.try_insert_dat("Jacobian", jacobian_legend, 0)
        dat_file.append(J.flatten())

    # Indices of parameters for which the control is delayed in the first
    # iterations, until the horizon parameters have settled, to avoid going
    # off-bounds
    #
    # Note: We have experimented with other modifications to Broyden's
    # method, including damping the initial updates of the free data / Jacobian
    # and enforcing a diagonal Jacobian. None of them converged as fast as the
    # delay approach used here. When doing a more complete study in parameter
    # space, we should try to find a more robust approach that works for
    # multiple configurations.
    delayed_indices = np.array([], dtype=bool)
    delayed_params = [
        "CenterOfMass",
        "AdmLinearMomentum",
        "AdmMass",
        "AdmAngularMomentumZ",
    ]
    for key in control_params:
        if key in ScalarQuantities:
            delayed_indices = np.append(
                delayed_indices, [key in delayed_params]
            )
        else:
            delayed_indices = np.append(
                delayed_indices, [key in delayed_params] * 3
            )
    # Indices of the horizon parameters, whose residual decides when the control
    # of the delayed parameters starts
    horizon_indices = np.array([], dtype=bool)
    for key in control_params:
        is_horizon_param = key in [
            "MassA",
            "MassB",
            "DimensionlessSpinA",
            "DimensionlessSpinB",
        ]
        if key in ScalarQuantities:
            horizon_indices = np.append(horizon_indices, [is_horizon_param])
        else:
            horizon_indices = np.append(horizon_indices, [is_horizon_param] * 3)
    delay_control = np.any(delayed_indices)

    def horizon_free_data(u, Delta_u):
        """Conformal mass, horizon rotation, and their steps for each black
        hole, along with its conformal spin. Free data that is not controlled
        keeps its initial value."""
        result = []
        for mass_key, spin_key in zip(
            ["MassA", "MassB"], ["DimensionlessSpinA", "DimensionlessSpinB"]
        ):
            if mass_key in control_params:
                idx = param_index_map[mass_key]
                mass, delta_mass = u[idx], Delta_u[idx]
            else:
                mass = initial_free_data[FreeDataFromParams[mass_key]]
                delta_mass = 0.0
            if spin_key in control_params:
                idx = param_index_map[spin_key]
                rotation = u[idx : idx + 3]
                delta_rotation = Delta_u[idx : idx + 3]
            else:
                rotation = initial_free_data[FreeDataFromParams[spin_key]]
                delta_rotation = np.zeros(3)
            result.append(
                (
                    mass,
                    delta_mass,
                    rotation,
                    delta_rotation,
                    conformal_spins[spin_key],
                )
            )
        return result

    def step_size_alphas(u, Delta_u):
        """The alpha of every step-size constraint, whether it is enforced or
        not, for the step 'Delta_u' from the free data 'u'."""
        alphas = {constraint: 1.0 for constraint in STEP_SIZE_CONSTRAINTS}
        # Step of each conformal mass is at most MAX_RELATIVE_MASS_STEP times
        # its current value
        for mass_key in ["MassA", "MassB"]:
            if mass_key not in control_params:
                continue
            idx = param_index_map[mass_key]
            max_delta = MAX_RELATIVE_MASS_STEP * abs(u[idx])
            if abs(Delta_u[idx]) > max_delta:
                alphas["mass"] = min(
                    alphas["mass"], max_delta / abs(Delta_u[idx])
                )
        # The larger black hole stays at x_A > MIN_X_A
        if "CenterOfMass" in control_params:
            idx = param_index_map["center_of_mass_offset"]
            x_A = Newtonian_x_A + u[idx]
            if x_A + Delta_u[idx] < MIN_X_A:
                alphas["com"] = float(
                    np.clip((MIN_X_A - x_A) / Delta_u[idx], 0.0, 1.0)
                )
        # Effective spin of each black hole stays below MAX_EFFECTIVE_SPIN
        for (
            mass,
            delta_mass,
            rotation,
            delta_rotation,
            conformal_spin,
        ) in horizon_free_data(u, Delta_u):
            if delta_mass == 0.0 and not np.any(delta_rotation):
                continue
            alphas["spin"] = min(
                alphas["spin"],
                spin_step_size_constraint(
                    mass, delta_mass, rotation, delta_rotation, conformal_spin
                ),
            )
        return alphas

    def method_of(step_solve):
        """Globalization, Broyden update, maximum step (option), fallback,
        uphill detection, near-singular step and condition threshold of the
        solve 'step_solve', i.e., of the step to it,
        of its acceptance, of the Jacobian update with it, and of what follows
        its rejection. A restarted loop replays the solves of the previous
        loop with the methods they ran with: the ones recorded in its
        'Globalization.dat', or its options if it has no such table. Rows
        without the later columns ran with their defaults."""
        if not replaying(step_solve):
            return (
                globalization,
                broyden_update,
                max_step,
                globalization_fallback,
                uphill_detection,
                near_singular_step,
                resolved_condition_threshold,
                trust_region_step,
            )
        recorded = recorded_data.get("Globalization")
        if recorded is None or recorded.size == 0:
            previous = restart_previous_options
            return (
                previous.get("globalization", globalization),
                previous.get("broyden_update", broyden_update),
                previous.get("max_step", max_step),
                previous.get("globalization_fallback", globalization_fallback),
                previous.get("uphill_detection", uphill_detection),
                previous.get("near_singular_step", near_singular_step),
                previous.get("condition_threshold", condition_threshold)
                or DEFAULT_CONDITION_THRESHOLD,
                previous.get("trust_region_step", trust_region_step),
            )
        rows = recorded[recorded[:, 0] == step_solve]
        if len(rows) == 0:
            return (
                DEFAULT_GLOBALIZATION,
                DEFAULT_BROYDEN_UPDATE,
                None,
                DEFAULT_GLOBALIZATION_FALLBACK,
                False,
                DEFAULT_NEAR_SINGULAR_STEP,
                DEFAULT_CONDITION_THRESHOLD,
                DEFAULT_TRUST_REGION_STEP,
            )
        row = dict(zip(GLOBALIZATION_LEGEND, rows[0]))
        return (
            GLOBALIZATIONS[int(row["Globalization"])],
            BROYDEN_UPDATES[int(row["BroydenUpdate"])],
            None if np.isnan(row["MaxStep"]) else float(row["MaxStep"]),
            GLOBALIZATION_FALLBACKS[int(row.get("Fallback", 0))],
            bool(row.get("UphillDetection", 0.0)),
            NEAR_SINGULAR_STEPS[int(row.get("NearSingularStep", 0))],
            float(row.get("ConditionThreshold", DEFAULT_CONDITION_THRESHOLD)),
            TRUST_REGION_STEPS[int(row.get("TrustRegionStep", 0))],
        )

    def constrain_step(Delta_u):
        """Shorten the step to satisfy the enforced step-size constraints. The
        whole step is scaled by the same alpha to preserve its direction.
        Returns the shortened step, alpha, the binding constraints, and the
        row of 'StepSizeConstraints.dat'."""
        alphas = step_size_alphas(u, Delta_u)
        alpha = min(
            [1.0] + [alphas[constraint] for constraint in step_size_constraints]
        )
        binding = [
            constraint
            for constraint in step_size_constraints
            if alphas[constraint] <= alpha < 1.0
        ]
        logger.info(
            "Step-size constraints: "
            + ", ".join(
                f"{constraint} alpha = {alphas[constraint]:g}"
                + (" (enforced)" if constraint in step_size_constraints else "")
                for constraint in STEP_SIZE_CONSTRAINTS
            )
            + f". Applied alpha = {alpha:g}."
        )
        Delta_u *= alpha
        effective_spins_after_step = [
            effective_spin(mass, rotation, conformal_spin)
            for mass, _, rotation, _, conformal_spin in horizon_free_data(
                u + Delta_u, Delta_u
            )
        ]
        if 0.0 < alpha < 1.0:
            logger.warning(
                f"Step of the free data limited by {binding} to alpha ="
                f" {alpha:g}. Effective spins after the step:"
                f" {effective_spins_after_step}."
            )
        step_size_row = (
            [alphas[constraint] for constraint in STEP_SIZE_CONSTRAINTS]
            + [alpha]
            + effective_spins_after_step
        )
        return Delta_u, alpha, binding, alphas, step_size_row

    # The row of 'Jacobian.dat' of a solve is the Jacobian that the step after
    # it starts from, so it is written before that step (or at the end), once
    # the Jacobian can no longer change (see 'globalization')
    pending_jacobian_row = False

    def write_jacobian_row():
        nonlocal pending_jacobian_row
        if not pending_jacobian_row:
            return
        pending_jacobian_row = False
        if replaying(solve):
            check_replay("Jacobian", solve, J.flatten())
        with spectre_h5.H5File(output_filename, "a") as output_file:
            dat_file = output_file.try_insert_dat(
                "Jacobian", jacobian_legend, 0
            )
            dat_file.append(J.flatten())

    def record_step(alpha, binding, alphas, step_size_row):
        """Write the row of 'StepSizeConstraints.dat' of the next solve, and
        stop if the constraints allow no step"""
        write_jacobian_row()
        step_solve = solve + 1
        # A replayed step must be the recorded one. The enforced constraints
        # may differ from the previous loop's, but not change a replayed step.
        if replaying(step_solve):
            recorded_steps = recorded_data["StepSizeConstraints"]
            if step_solve - 1 < len(recorded_steps) and not np.isclose(
                alpha,
                recorded_steps[step_solve - 1][3],
                rtol=RESTART_RELATIVE_TOLERANCE,
                atol=RESTART_ABSOLUTE_TOLERANCE,
            ):
                raise RuntimeError(
                    f"The step-size constraints {list(step_size_constraints)}"
                    " change the replayed step of control iteration"
                    f" {step_solve}: they apply alpha = {alpha:g} (binding:"
                    f" {binding}), the previous loop applied alpha ="
                    f" {recorded_steps[step_solve - 1][3]:g}. Restart from an"
                    " earlier iteration, or with other constraints."
                )
            check_replay("StepSizeConstraints", step_solve - 1, step_size_row)
        elif replaying(step_solve - 1) and (
            [method_of(step_solve)[i] for i in (0, 2, 5, 6, 7)]
            == [method_of(step_solve - 1)[i] for i in (0, 2, 5, 6, 7)]
        ):
            # The first new step: its alphas (of every constraint, enforced
            # or not) are computed from the replayed state, so they are the
            # recorded ones. The applied alpha may differ. A new
            # globalization, maximum step or near-singular step changes the
            # step itself.
            check_replay(
                "StepSizeConstraints",
                step_solve - 1,
                step_size_row[: len(STEP_SIZE_CONSTRAINTS)],
                first_columns=True,
            )
        with spectre_h5.H5File(output_filename, "a") as output_file:
            dat_file = output_file.try_insert_dat(
                "StepSizeConstraints", step_size_legend, 0
            )
            dat_file.append(step_size_row)
        if alpha <= 0.0:
            raise RuntimeError(
                f"The step-size constraints {binding} allow no step of the"
                " free data (alpha = 0), so the control loop cannot make"
                f" progress. Step-size constraints: {alphas}."
            )

    def record_globalization(row):
        """Write the row of 'Globalization.dat' of the last solve"""
        if replaying(solve):
            recorded = recorded_data.get("Globalization")
            if recorded is not None and recorded.size > 0:
                rows = np.flatnonzero(recorded[:, 0] == solve)
                if len(rows) > 0:
                    # A loop from before the later columns has fewer
                    check_replay(
                        "Globalization",
                        int(rows[0]),
                        row[: recorded.shape[1]],
                        equal_nan=True,
                    )
        with spectre_h5.H5File(output_filename, "a") as output_file:
            dat_file = output_file.try_insert_dat(
                "Globalization", GLOBALIZATION_LEGEND, 0
            )
            dat_file.append(row)

    def secant_update(
        J, scaled_step, scaled_F_after, scaled_F_before, predicted_change
    ):
        """Broyden's update in the general form of Numerical Recipes 3e
        (Eq. 9.7.17), with the noise guard of its routine 'broydn': the
        measured scaled residual after the step minus the one that the
        Jacobian predicted, except in components below their noise or whose
        control is delayed. Returns the updated Jacobian."""
        w = scaled_F_after - (scaled_F_before + predicted_change)
        if delay_control:
            w[delayed_indices] = 0.0
        w[np.abs(w) < BROYDEN_RESIDUAL_NOISE] = 0.0
        logger.info(
            "Broyden update (secant) of the rows"
            f" {list(np.flatnonzero(w))}; the others changed as predicted,"
            f" within the noise {BROYDEN_RESIDUAL_NOISE:g}."
        )
        return J + np.outer(w, scaled_step) / np.dot(scaled_step, scaled_step)

    def dogleg_step(newton_step, gradient, active_jacobian, active, radius):
        """Dogleg step of length at most 'radius' (Dennis & Schnabel, Sec.
        6.4.2): the Newton step if it is that short, else the point at
        distance 'radius' on the path from 0 to the Cauchy point (the minimum
        of the linear model along the steepest descent -gradient) and on to
        the Newton step. All in scaled variables. Returns the step and whether
        it is the Newton step."""
        if np.linalg.norm(newton_step) <= radius:
            return newton_step, True
        gradient_image = np.dot(active_jacobian, gradient[active])
        cauchy_step = (
            -np.dot(gradient, gradient)
            / np.dot(gradient_image, gradient_image)
            * gradient
        )
        if np.linalg.norm(cauchy_step) >= radius:
            return -radius / np.linalg.norm(gradient) * gradient, False
        # The point s = cauchy + tau (newton - cauchy) with |s| = radius
        difference = newton_step - cauchy_step
        a = np.dot(difference, difference)
        b = 2.0 * np.dot(cauchy_step, difference)
        c = np.dot(cauchy_step, cauchy_step) - radius**2
        tau = (-b + np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
        return cauchy_step + tau * difference, False

    def backtrack(line_search, f_after):
        """Next fraction alpha of the line search after a trial at alpha with
        'f_after' failed the sufficient decrease: the minimum of a quadratic
        (first backtrack) or cubic (later ones) model of f(alpha), kept in
        [0.1, 0.5] times the last alpha (Numerical Recipes 3e, routine
        'lnsrch')."""
        alpha, slope = line_search["alpha"], line_search["slope"]
        f_before = line_search["f_before"]
        if line_search["previous"] is None:
            next_alpha = -slope / (2.0 * (f_after - f_before - slope))
        else:
            previous_alpha, previous_f = line_search["previous"]
            rhs1 = f_after - f_before - alpha * slope
            rhs2 = previous_f - f_before - previous_alpha * slope
            a = (rhs1 / alpha**2 - rhs2 / previous_alpha**2) / (
                alpha - previous_alpha
            )
            b = (
                -previous_alpha * rhs1 / alpha**2
                + alpha * rhs2 / previous_alpha**2
            ) / (alpha - previous_alpha)
            if a == 0.0:
                next_alpha = -slope / (2.0 * b)
            else:
                discriminant = b**2 - 3.0 * a * slope
                if discriminant < 0.0:
                    next_alpha = 0.5 * alpha
                elif b <= 0.0:
                    next_alpha = (-b + np.sqrt(discriminant)) / (3.0 * a)
                else:
                    next_alpha = -slope / (b + np.sqrt(discriminant))
            next_alpha = min(next_alpha, 0.5 * alpha)
        line_search["previous"] = (alpha, f_after)
        line_search["alpha"] = max(next_alpha, 0.1 * alpha)

    def final_convergence_test(control_run_dir):
        """Check the polynomial order that the control loop used, at the
        free data of its last accepted solve"""
        if not run_convergence_tests:
            return
        final_free_data = initial_free_data.copy()
        u_iterator = iter(u)
        for key in [FreeDataFromParams[param] for param in control_params]:
            if key in ScalarQuantities:
                final_free_data[key] = next(u_iterator)
            else:
                final_free_data[key] = [next(u_iterator) for _ in range(3)]
        _convergence_test(
            run_dir=control_run_dir,
            test_dir=id_dir / "ConvergenceTest" / "Final",
            polynomial_order=polynomial_order,
            target_params=target_params,
            free_data=final_free_data,
            separation=separation,
            refinement_level=refinement_level,
            negative_expansion_bc=negative_expansion_bc,
            control_params=control_params,
            tolerance=(
                convergence_test_tolerance
                if final_convergence_test_tolerance is None
                else final_convergence_test_tolerance
            ),
            mode="final",
            output_filename=output_filename,
            max_polynomial_order=final_convergence_test_max_polynomial_order,
            numeric_initial_guess=numeric_initial_guess_in_tests,
            elliptic_absolute_residual=elliptic_absolute_residual,
            elliptic_max_iterations=elliptic_max_iterations,
            isolated_horizon_lapse=isolated_horizon_lapse,
            monopole_guess=monopole_guess,
            reuse_solves=restart_from is not None,
            excision_spins=excision_spins,
        )

    iteration = 0
    # Radius of the trust region in scaled free data
    trust_radius = None
    # Length of the last accepted step in scaled free data
    previous_step_length = None
    converged = False
    out_of_solves = False
    while solve < max_iterations and not (converged or out_of_solves):
        iteration += 1

        # Start the control of the delayed parameters once a minimum number of
        # iterations has passed and the horizon parameters have settled.
        # Controlling the asymptotic quantities while the horizon masses and
        # spins are still far from their targets can drive the free data
        # off-bounds.
        if delay_control:
            max_horizon_residual = (
                np.max(np.abs(F[horizon_indices]))
                if np.any(horizon_indices)
                else 0.0
            )
            if (
                iteration >= control_delay
                and max_horizon_residual
                < HORIZON_RESIDUAL_FOR_ASYMPTOTIC_CONTROL
            ):
                delay_control = False
            logger.info(
                "Max residual of horizon parameters ="
                f" {max_horizon_residual:e}."
                f" {'Delaying' if delay_control else 'Starting'} control of"
                " asymptotic parameters."
            )

        # The globalizations minimize f = |F|^2 / 2 of the scaled residuals of
        # the parameters whose control is not delayed, over the scaled free
        # data of the same parameters (the others stay fixed)
        active = (
            ~delayed_indices if delay_control else np.ones(len(u), dtype=bool)
        )
        scaled_F = F_measured / f_scale
        f_before = 0.5 * np.dot(scaled_F[active], scaled_F[active])
        # Solves of this iteration, and of its current direction
        trial = 0
        direction_trials = 0
        # Scaled steps and measured residuals of the rejected solves
        rejected = []
        # Scaled steps and rises of f of the rejected solves of the current
        # direction
        direction_rejected = []
        # Whether the fallback ran in this iteration
        jacobian_reset = False
        # Whether the Jacobian was reset since the last solve
        reset_before_step = False
        line_search = None
        # Finite-difference solves still to run (free-data index and scaled
        # step), and the columns measured so far
        probes = []
        probe_columns = {}
        # Internal doubling of the trust region: whether a trial of this
        # iteration was rejected (the radius was decreased), and the accepted
        # step kept while the same model is tried at twice the radius
        radius_decreased = False
        kept_step = None

        def queue_finite_difference_columns(reference_step):
            """Queues a finite-difference solve for each column of the
            Jacobian of the free data that dominates the scaled
            'reference_step' (see 'globalization_fallback' in 'control_id').
            Returns the columns."""
            magnitudes = np.where(active, np.abs(reference_step), 0.0)
            columns = [
                int(j)
                for j in np.argsort(-magnitudes, kind="stable")
                if magnitudes[j] > 0.0
                and magnitudes[j]
                >= FINITE_DIFFERENCE_COLUMN_FRACTION * np.max(magnitudes)
            ][:FINITE_DIFFERENCE_MAX_COLUMNS]
            for j in columns:
                # Along the reference step, unless a step-size constraint
                # forbids it
                step = FINITE_DIFFERENCE_STEP * (
                    -1.0 if reference_step[j] < 0.0 else 1.0
                )
                unit_step = np.zeros(len(u))
                unit_step[j] = step * u_scale[j]
                alphas = step_size_alphas(u, unit_step)
                if any(
                    alphas[constraint] < 1.0
                    for constraint in step_size_constraints
                ):
                    step = -step
                probes.append((j, step))
            return columns

        def fallback(method, fallback_method, reason, reference_step):
            """When a globalization finds no acceptable step from the current
            free data: reset the Jacobian or recompute some of its columns by
            finite differences (see 'globalization_fallback' in 'control_id'),
            and try again once. Stop if that fails too."""
            nonlocal J, jacobian_reset, reset_before_step
            nonlocal line_search, direction_trials, direction_rejected
            if jacobian_reset:
                stop = RuntimeError(
                    f"The {method.replace('_', ' ')} found no step that"
                    f" decreases f = |F|^2 / 2 (now {f_before:e}) from the"
                    " free data of control iteration"
                    f" {iteration - 1}, neither with Broyden's Jacobian nor"
                    + (
                        " after resetting it"
                        if fallback_method == "reset"
                        else (
                            " after recomputing its columns by finite"
                            " differences"
                        )
                    )
                    + f": {reason} Stopping the control loop."
                )
                # Measure how well the last accepted solve is resolved
                # before stopping, as a loop that runs out of solves does
                write_jacobian_row()
                if not restart_dry_run:
                    try:
                        final_convergence_test(accepted_run_dir)
                    except Exception as test_error:
                        logger.error(
                            "The final convergence test of the stopped"
                            f" control loop failed: {test_error}"
                        )
                raise stop
            jacobian_reset = True
            line_search = None
            direction_trials = 0
            direction_rejected = []
            if fallback_method == "finite_difference":
                columns = queue_finite_difference_columns(reference_step)
                logger.warning(
                    f"The {method.replace('_', ' ')} found no acceptable step:"
                    f" {reason} Recomputing the columns {columns} of the"
                    " Jacobian by finite differences, one solve each."
                )
                return
            logger.warning(
                f"The {method.replace('_', ' ')} found no acceptable step:"
                f" {reason} Resetting the Jacobian to the initial"
                " approximation at the current free data"
                + (
                    ", updated with the shortest rejected step."
                    if rejected
                    else "."
                )
            )
            J = initial_jacobian(u) * (
                u_scale[np.newaxis, :] / f_scale[:, np.newaxis]
            )
            if rejected:
                scaled_step, trial_F = min(
                    rejected, key=lambda entry: np.linalg.norm(entry[0])
                )
                updated_J = secant_update(
                    J,
                    scaled_step,
                    trial_F / f_scale,
                    F_measured / f_scale,
                    np.dot(J, scaled_step),
                )
                # E.g., a step that changed no residual makes the update
                # singular along it
                if np.linalg.cond(updated_J[np.ix_(active, active)]) < (
                    MAX_RESET_JACOBIAN_CONDITION
                ):
                    J = updated_J
                else:
                    logger.warning(
                        "The update with the shortest rejected step makes"
                        " the Jacobian singular. Using the initial"
                        " approximation alone."
                    )
            reset_before_step = True

        def uphill_direction():
            """Whether the last two rejected solves of the current direction
            both raised f by an amount proportional to their step (see
            UPHILL_MAX_RATE_RATIO)"""
            if len(direction_rejected) < 2:
                return False
            (step_1, rise_1), (step_2, rise_2) = sorted(
                direction_rejected[-2:],
                key=lambda entry: -np.linalg.norm(entry[0]),
            )
            length_1, length_2 = (
                np.linalg.norm(step_1),
                np.linalg.norm(step_2),
            )
            if not (rise_1 > 0.0 and rise_2 > 0.0 and length_2 > 0.0):
                return False
            length_ratio = length_1 / length_2
            rate_ratio = (rise_1 / length_1) / (rise_2 / length_2)
            return bool(
                length_ratio >= UPHILL_MIN_LENGTH_RATIO
                and 1.0 / UPHILL_MAX_RATE_RATIO
                <= rate_ratio
                <= min(UPHILL_MAX_RATE_RATIO, np.sqrt(length_ratio))
            )

        if initial_finite_difference and iteration == 1:
            # Measure the columns of the initial Jacobian that dominate its
            # Newton step before taking the first step (see
            # 'initial_finite_difference')
            initial_newton_step = np.zeros(len(u))
            initial_newton_step[active] = np.linalg.solve(
                J[np.ix_(active, active)], -scaled_F[active]
            )
            columns = queue_finite_difference_columns(initial_newton_step)
            logger.info(
                "Recomputing the columns"
                f" {columns} of the initial Jacobian by finite differences"
                " before the first step, one solve each."
            )

        while True:
            (
                method,
                update,
                max_step_option,
                fallback_method,
                detect_uphill,
                near_singular_method,
                near_singular_threshold,
                trust_region_step_method,
            ) = method_of(solve + 1)
            # The mu of a hook step (see 'trust_region_step')
            hook_mu = np.nan
            if probes:
                # A finite-difference solve: one column of the Jacobian
                j, step = probes.pop(0)
                offered_step = np.zeros(len(u))
                offered_step[j] = step
                Delta_u, alpha, binding, alphas, step_size_row = constrain_step(
                    offered_step * u_scale
                )
                record_step(alpha, binding, alphas, step_size_row)
                scaled_Delta_u = Delta_u / u_scale
                trial_F = Residual(u + Delta_u)
                trial += 1
                scaled_trial_F = trial_F / f_scale
                f_after = 0.5 * np.dot(
                    scaled_trial_F[active], scaled_trial_F[active]
                )
                probe_columns[j] = (scaled_trial_F - scaled_F) / (
                    scaled_Delta_u[j]
                )
                converged = np.max(np.abs(trial_F)) < residual_tolerance
                if (
                    replaying(solve)
                    and not converged
                    and np.max(np.abs(trial_F))
                    < previous_residual_tolerance(solve)
                ):
                    raise ValueError(
                        f"The previous control loop ended at solve {solve}, a"
                        " finite-difference solve that met its residual"
                        " tolerance. A restart with a lower tolerance can't"
                        " continue from there."
                    )
                logger.info(
                    f"Control iteration {iteration}, solve {solve}:"
                    f" finite-difference column {j} (scaled step"
                    f" {scaled_Delta_u[j]:e}), f = {f_after:e}."
                )
                record_globalization(
                    [
                        solve,
                        iteration,
                        trial - 1,
                        GLOBALIZATIONS.index(method),
                        BROYDEN_UPDATES.index(update),
                        (
                            np.nan
                            if max_step_option is None
                            else max_step_option
                        ),
                        np.linalg.norm(scaled_Delta_u),
                        np.nan,
                        np.nan,
                        f_before,
                        np.nan,
                        f_after,
                        np.nan,
                        np.nan,
                        float(converged),
                        0.0,
                        GLOBALIZATION_FALLBACKS.index(fallback_method),
                        float(detect_uphill),
                        1.0,
                        0.0,
                        NEAR_SINGULAR_STEPS.index(near_singular_method),
                        near_singular_threshold,
                        np.nan,
                        0.0,
                        np.nan,
                        np.nan,
                        0.0,
                        TRUST_REGION_STEPS.index(trust_region_step_method),
                        np.nan,
                    ]
                )
                pending_jacobian_row = True
                if converged:
                    # The solve meets the tolerance: the control loop ends
                    # there
                    u += Delta_u
                    F = trial_F
                    accept_solve()
                    break
                if not probes:
                    # Replace the columns, and step again from the current
                    # free data with the method (the trust region restarts
                    # its radius)
                    for j, column in probe_columns.items():
                        J[:, j] = column
                    probe_columns.clear()
                    trust_radius = None
                    reset_before_step = True
                if solve >= max_iterations:
                    out_of_solves = True
                    break
                continue
            # A shortened step needs the general form of Broyden's update
            if method != "none":
                update = "secant"
            largest_step = (
                max_step_option
                if max_step_option is not None
                else DEFAULT_MAX_STEP_FACTOR
                * max(np.linalg.norm(u / u_scale), len(u))
            )
            line_search_alpha = np.nan
            radius = np.nan
            near_singular = dict(
                condition=np.nan, regularized=False, mu=np.nan, rank=np.nan
            )
            if method == "none":
                # Update the free parameters using a quasi-Newton-Raphson
                # method
                write_jacobian_row()
                Delta_u = -np.dot(np.linalg.inv(J), F / f_scale) * u_scale
                if delay_control:
                    Delta_u[delayed_indices] = 0.0
                Delta_u, alpha, binding, alphas, step_size_row = constrain_step(
                    Delta_u
                )
                record_step(alpha, binding, alphas, step_size_row)
                scaled_Delta_u = Delta_u / u_scale
                if update == "secant":
                    # Change of the scaled residual that the linear model
                    # predicts. A full Newton step solves J du = -F, so it is
                    # -F by construction.
                    predicted_change = (
                        -F / f_scale
                        if alpha == 1.0 and not delay_control
                        else np.dot(J, scaled_Delta_u)
                    )
                    max_change = np.max(np.abs(predicted_change))
                    if (
                        not delay_control
                        and max_change < BROYDEN_RESIDUAL_NOISE
                    ):
                        raise RuntimeError(
                            "The step of the free data (alpha ="
                            f" {alpha:g}, binding: {binding}) changes no"
                            " residual by more than their noise"
                            f" {BROYDEN_RESIDUAL_NOISE:g} (the largest"
                            f" predicted change is {max_change:e}), so the"
                            " control loop cannot make progress."
                        )
            else:
                # Newton step and gradient of f of the controlled rows
                active_jacobian = J[np.ix_(active, active)]
                newton_step = np.zeros(len(u))
                newton_step[active], near_singular = near_singular_newton_step(
                    active_jacobian,
                    scaled_F[active],
                    near_singular_method,
                    near_singular_threshold,
                )
                if near_singular["regularized"]:
                    logger.info(
                        "The scaled Jacobian is nearly singular (condition"
                        f" number {near_singular['condition']:e} >"
                        f" {near_singular_threshold:e}): the Newton step is"
                        f" replaced by the {near_singular_method} step"
                        + (
                            f" (mu = {near_singular['mu']:e})."
                            if near_singular_method == "levenberg_marquardt"
                            else (
                                f" ({near_singular['rank']} of"
                                f" {np.count_nonzero(active)} singular"
                                " directions kept)."
                            )
                        )
                    )
                gradient = np.zeros(len(u))
                gradient[active] = np.dot(active_jacobian.T, scaled_F[active])
                if method == "line_search":
                    if line_search is None:
                        # A new direction: the Newton step, at most
                        # 'largest_step' long, shortened by the step-size
                        # constraints
                        offered_step = newton_step.copy()
                        is_newton_step = True
                        if np.linalg.norm(offered_step) > largest_step:
                            offered_step *= largest_step / np.linalg.norm(
                                offered_step
                            )
                            is_newton_step = False
                    else:
                        offered_step = (
                            line_search["alpha"] * line_search["direction"]
                        )
                        is_newton_step = False
                else:
                    if trust_radius is None:
                        # The first trust region: the Newton step, unless a
                        # previous step was shorter (e.g., in a restarted
                        # loop), in which case twice that
                        trust_radius = min(
                            np.linalg.norm(newton_step), largest_step
                        )
                        if previous_step_length is not None:
                            trust_radius = min(
                                trust_radius, 2.0 * previous_step_length
                            )
                        logger.info(f"Initial trust radius: {trust_radius:e}.")
                    radius = trust_radius
                    if trust_region_step_method == "hook":
                        offered_step, is_newton_step, hook_mu = hook_step(
                            newton_step,
                            active_jacobian,
                            scaled_F[active],
                            active,
                            radius,
                            near_singular,
                        )
                    else:
                        offered_step, is_newton_step = dogleg_step(
                            newton_step,
                            gradient,
                            active_jacobian,
                            active,
                            radius,
                        )
                Delta_u, alpha, binding, alphas, step_size_row = constrain_step(
                    offered_step * u_scale
                )
                scaled_Delta_u = Delta_u / u_scale
                if method == "line_search":
                    if line_search is None:
                        line_search = dict(
                            direction=scaled_Delta_u.copy(),
                            alpha=1.0,
                            slope=np.dot(gradient, scaled_Delta_u),
                            f_before=f_before,
                            previous=None,
                        )
                    line_search_alpha = line_search["alpha"]
                # Checks before the solve, which cost no solve
                predicted_change = np.dot(J, scaled_Delta_u)
                failure = None
                if alpha > 0.0 and np.dot(gradient, scaled_Delta_u) >= 0.0:
                    failure = (
                        "the step is not a descent direction of f (the"
                        " slope is"
                        f" {np.dot(gradient, scaled_Delta_u):e})."
                    )
                elif (
                    alpha > 0.0
                    and not delay_control
                    and np.max(np.abs(predicted_change))
                    < BROYDEN_RESIDUAL_NOISE
                ):
                    failure = (
                        "the step changes no residual by more than their"
                        f" noise {BROYDEN_RESIDUAL_NOISE:g} (the largest"
                        " predicted change is"
                        f" {np.max(np.abs(predicted_change)):e})."
                    )
                if failure is not None:
                    fallback(method, fallback_method, failure, scaled_Delta_u)
                    continue
                record_step(alpha, binding, alphas, step_size_row)
                is_newton_step = (
                    is_newton_step
                    and alpha == 1.0
                    and not delay_control
                    and not near_singular["regularized"]
                )
                if is_newton_step:
                    # A full Newton step solves J du = -F, so the linear model
                    # predicts the change -F by construction
                    predicted_change = -scaled_F
            # The model of f after the step, and its slope along the step
            active_jacobian = J[np.ix_(active, active)]
            model_F = scaled_F[active] + np.dot(
                active_jacobian, scaled_Delta_u[active]
            )
            f_model = 0.5 * np.dot(model_F, model_F)
            slope = np.dot(
                np.dot(active_jacobian.T, scaled_F[active]),
                scaled_Delta_u[active],
            )

            trial_u = u + Delta_u
            jacobian_of_step = J
            reset_of_step = reset_before_step
            reset_before_step = False

            # Compute residual and check stopping condition
            trial_F = Residual(trial_u)
            trial += 1
            direction_trials += 1
            scaled_trial_F = trial_F / f_scale
            f_after = 0.5 * np.dot(
                scaled_trial_F[active], scaled_trial_F[active]
            )
            predicted_reduction = f_before - f_model
            rho = (
                (f_before - f_after) / predicted_reduction
                if predicted_reduction > 0.0
                else -np.inf
            )
            converged = np.max(np.abs(trial_F)) < residual_tolerance
            # A replayed solve that met the previous loop's tolerance was
            # accepted there (and ended it)
            meets_tolerance = converged or (
                replaying(solve)
                and np.max(np.abs(trial_F)) < previous_residual_tolerance(solve)
            )
            if meets_tolerance and not converged:
                logger.info(
                    f"Solve {solve} met the previous loop's residual tolerance"
                    f" {previous_residual_tolerance(solve):e}, not the"
                    " restart's"
                    f" {residual_tolerance:e}: the control loop continues."
                )
            if meets_tolerance or method == "none":
                accepted = True
            elif method == "line_search":
                # Sufficient decrease (Armijo)
                accepted = bool(
                    f_after
                    <= f_before + LINE_SEARCH_SUFFICIENT_DECREASE * slope
                )
            else:
                accepted = bool(rho > TRUST_REGION_ACCEPTANCE_RATIO)
            if method == "trust_region":
                step_length = np.linalg.norm(scaled_Delta_u)
                if rho < TRUST_REGION_SHRINK_RATIO:
                    trust_radius = TRUST_REGION_SHRINK_FACTOR * step_length
                elif (
                    rho > TRUST_REGION_GROW_RATIO
                    and step_length >= 0.99 * radius
                ):
                    trust_radius = min(
                        TRUST_REGION_GROW_FACTOR * trust_radius, largest_step
                    )
            # Internal doubling of the trust region (Dennis & Schnabel,
            # Algorithm A6.4.5, steps 9a and 9c.3)
            internal_doubling = 0.0
            restore_kept_step = False
            if kept_step is not None:
                # A trial at the doubled radius: it replaces the kept step if
                # it is accepted and lowers f further (step 9a)
                internal_doubling = 2.0
                if not meets_tolerance and (
                    not accepted or f_after >= kept_step["f_after"]
                ):
                    accepted = False
                    restore_kept_step = True
                    trust_radius = 0.5 * radius
            actual_reduction = f_after - f_before
            if (
                trust_region_internal_doubling
                and method == "trust_region"
                and accepted
                and not meets_tolerance
                and not radius_decreased
                and not is_newton_step
                and radius
                <= TRUST_REGION_DOUBLING_MAX_RADIUS_FRACTION * largest_step
                and solve < max_iterations
                and (
                    abs((f_model - f_before) - actual_reduction)
                    <= TRUST_REGION_DOUBLING_AGREEMENT * abs(actual_reduction)
                    or actual_reduction <= slope
                )
            ):
                # Keep the step and try the same model at twice the radius
                # (step 9c.3)
                internal_doubling = 1.0
                kept_step = dict(
                    Delta_u=Delta_u.copy(),
                    scaled_Delta_u=scaled_Delta_u.copy(),
                    trial_F=trial_F.copy(),
                    f_after=f_after,
                    predicted_change=predicted_change.copy(),
                    jacobian_of_step=jacobian_of_step,
                    update=update,
                    run_dir=control_run_dir,
                    free_data=dict(solve_free_data),
                    control_residual=solve_control_residual,
                )
                trust_radius = min(2.0 * radius, largest_step)
            elif internal_doubling == 2.0:
                kept_step_of_trial = kept_step
                kept_step = None
            if (
                method == "trust_region"
                and not accepted
                and not (restore_kept_step)
            ):
                radius_decreased = True
            uphill = False
            if not accepted and method != "none" and not restore_kept_step:
                direction_rejected.append((scaled_Delta_u, f_after - f_before))
                uphill = detect_uphill and uphill_direction()
            if method != "none" or update != "paper":
                logger.info(
                    f"Control iteration {iteration}, solve {solve} ({method},"
                    f" {update} update): step length"
                    f" {np.linalg.norm(scaled_Delta_u):e}"
                    + (
                        f", line search alpha {line_search_alpha:g}"
                        if method == "line_search"
                        else ""
                    )
                    + (
                        f", trust radius {radius:e}"
                        if method == "trust_region"
                        else ""
                    )
                    + f", f = {f_before:e} -> {f_after:e} (model {f_model:e},"
                    f" rho = {rho:g}): "
                    + ("accepted" if accepted else "rejected")
                    + (
                        "; kept while the same model tries twice the radius."
                        if internal_doubling == 1.0
                        else (
                            "; the step kept before the doubling is the"
                            " iterate."
                            if restore_kept_step
                            else "."
                        )
                    )
                )
                record_globalization(
                    [
                        solve,
                        iteration,
                        trial - 1,
                        GLOBALIZATIONS.index(method),
                        BROYDEN_UPDATES.index(update),
                        (
                            np.nan
                            if max_step_option is None
                            else max_step_option
                        ),
                        np.linalg.norm(scaled_Delta_u),
                        line_search_alpha,
                        radius,
                        f_before,
                        f_model,
                        f_after,
                        rho,
                        slope,
                        float(accepted),
                        float(reset_of_step),
                        GLOBALIZATION_FALLBACKS.index(fallback_method),
                        float(detect_uphill),
                        0.0,
                        float(uphill),
                        NEAR_SINGULAR_STEPS.index(near_singular_method),
                        near_singular_threshold,
                        near_singular["condition"],
                        float(near_singular["regularized"]),
                        near_singular["mu"],
                        near_singular["rank"],
                        internal_doubling,
                        TRUST_REGION_STEPS.index(trust_region_step_method),
                        hook_mu,
                    ]
                )

            if internal_doubling == 1.0:
                # The next trial steps from the same free data with the same
                # model at the doubled radius
                pending_jacobian_row = True
                continue
            if restore_kept_step:
                # The kept step is the iterate (its solve's run and measured
                # residuals)
                Delta_u = kept_step_of_trial["Delta_u"]
                scaled_Delta_u = kept_step_of_trial["scaled_Delta_u"]
                trial_F = kept_step_of_trial["trial_F"]
                predicted_change = kept_step_of_trial["predicted_change"]
                jacobian_of_step = kept_step_of_trial["jacobian_of_step"]
                update = kept_step_of_trial["update"]
                control_run_dir = kept_step_of_trial["run_dir"]
                solve_free_data.clear()
                solve_free_data.update(kept_step_of_trial["free_data"])
                solve_control_residual = kept_step_of_trial["control_residual"]
                accepted = True

            if accepted:
                u += Delta_u
                F = trial_F
                accept_solve()
                previous_step_length = np.linalg.norm(scaled_Delta_u)
                if converged:
                    break
                F_measured = F.copy()
                if delay_control:
                    F[delayed_indices] = 0.0

                # Update the Jacobian using Broyden's method, in scaled
                # variables so that no single control can dominate the update
                if update == "secant":
                    J = secant_update(
                        jacobian_of_step,
                        scaled_Delta_u,
                        F_measured / f_scale,
                        scaled_F,
                        predicted_change,
                    )
                else:
                    w = F / f_scale
                    J += np.outer(w, scaled_Delta_u) / np.dot(
                        scaled_Delta_u, scaled_Delta_u
                    )
                pending_jacobian_row = True
                break

            # The solve is rejected: the free data stays, and the next trial
            # steps from it again
            pending_jacobian_row = True
            rejected.append((scaled_Delta_u, trial_F))
            if solve >= max_iterations:
                out_of_solves = True
                break
            failure = None
            if uphill:
                failure = (
                    "f rose in proportion to the step in the last two solves"
                    " (by"
                    f" {direction_rejected[-2][1]:e} and"
                    f" {direction_rejected[-1][1]:e}), so the direction is"
                    " uphill."
                )
            elif direction_trials >= GLOBALIZATION_MAX_TRIALS:
                failure = (
                    f"{direction_trials} solves along this direction were"
                    " rejected."
                )
            elif method == "line_search":
                backtrack(line_search, f_after)
                if line_search["alpha"] < LINE_SEARCH_MIN_ALPHA:
                    failure = (
                        "the line search needs alpha ="
                        f" {line_search['alpha']:g}, below"
                        f" {LINE_SEARCH_MIN_ALPHA:g}."
                    )
            if failure is not None:
                fallback(
                    method, fallback_method, failure, direction_rejected[0][0]
                )

    write_jacobian_row()
    # The control loop ends at the last accepted solve
    control_run_dir = accepted_run_dir

    if restart_dry_run:
        logger.info(
            "Dry run of the restart: the replay reproduces the previous loop"
            " and ends the control loop. Not running the final convergence"
            " test."
        )
        raise _RestartDryRun(None)

    final_convergence_test(control_run_dir)

    return control_run_dir


def _restart_cli_scheduler_defaults():
    from spectre.support.Schedule import default_submit_script_template

    return default_submit_script_template


@click.command(name="restart-id", help=restart_control_id.__doc__)
@click.argument(
    "restart_from",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        path_type=Path,
    ),
)
@click.option(
    "--id-dir",
    "-o",
    type=click.Path(writable=True, path_type=Path),
    required=True,
    help="New directory in which the restarted control loop runs.",
)
@click.option(
    "--restart-iteration",
    "-i",
    type=click.IntRange(0, None),
    help="Iteration of the previous control loop to restart from.",
    show_default="the last completed iteration",
)
@click.option(
    "--step-size-constraint",
    "step_size_constraints",
    type=click.Choice(STEP_SIZE_CONSTRAINTS),
    multiple=True,
    help=(
        "Step-size constraints to enforce after the restart (repeat for"
        " several), instead of the previous loop's."
    ),
    show_default="the previous loop's",
)
@click.option(
    "--max-iterations",
    type=click.IntRange(1, None),
    help="Maximum number of control iterations, instead of the previous's.",
)
@click.option(
    "--residual-tolerance",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Residual tolerance of the control loop, instead of the previous's."
        " Lower only, e.g. to continue a loop that converged."
    ),
)
@click.option(
    "--final-convergence-test-tolerance",
    type=click.FloatRange(0.0, None),
    help="Tolerance of the final convergence test, instead of the previous's.",
)
@click.option(
    "--final-convergence-test-max-polynomial-order",
    type=click.IntRange(1, None),
    help=(
        "Polynomial order that the final convergence test climbs to, instead"
        " of the previous's."
    ),
)
@click.option(
    "--broyden-update",
    type=click.Choice(BROYDEN_UPDATES),
    help=(
        "How Broyden's method updates the Jacobian after the restart, instead"
        " of the previous loop's: 'paper' assumes full Newton steps, 'secant'"
        " is the general form of Numerical Recipes (Eq. 9.7.17)."
    ),
)
@click.option(
    "--globalization",
    type=click.Choice(GLOBALIZATIONS),
    help=(
        "Globalization of the control steps after the restart, instead of the"
        " previous loop's: a line search or a trust region on |F|^2 / 2, which"
        " rejects (and re-solves) steps that don't improve the control"
        " residual."
    ),
)
@click.option(
    "--max-step",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Longest step of the scaled free data of a globalization after the"
        " restart, instead of the previous loop's."
    ),
)
@click.option(
    "--globalization-fallback",
    type=click.Choice(GLOBALIZATION_FALLBACKS),
    help=(
        "What a globalization does after the restart when it finds no"
        " acceptable step, instead of the previous loop's: reset the Jacobian"
        " to the initial approximation, or recompute the columns of the"
        " rejected step's dominant free data by finite differences."
    ),
)
@click.option(
    "--trust-region-step",
    type=click.Choice(TRUST_REGION_STEPS),
    help="Step of the trust region after the restart: dogleg or hook.",
)
@click.option(
    "--uphill-detection",
    is_flag=True,
    default=None,
    help=(
        "After the restart, go to the globalization's fallback as soon as two"
        " rejected solves show that f rises in proportion to the step."
    ),
)
@click.option(
    "--near-singular-step",
    type=click.Choice(NEAR_SINGULAR_STEPS),
    help=(
        "Safeguard of the globalization's Newton step after the restart when"
        " the scaled Jacobian is nearly singular, instead of the previous"
        " loop's: a Levenberg-Marquardt step or a truncated-SVD step."
    ),
)
@click.option(
    "--condition-threshold",
    type=click.FloatRange(1.0, None, min_open=True),
    help=(
        "Condition number of the scaled Jacobian above which the"
        " near-singular safeguard acts after the restart, instead of the"
        " previous loop's."
    ),
)
@click.option(
    "--numeric-initial-guess-max-control-residual",
    type=click.FloatRange(0.0, None, min_open=True),
    help=(
        "Start a solve after the restart from the previous solution only if"
        " the control residual of the previous solve is below this value,"
        " instead of the previous loop's threshold."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help=(
        "Replay and check the previous loop and render the input file of the"
        " first solve, without solving."
    ),
)
@click.option(
    "--final-test-only",
    is_flag=True,
    help=(
        "End the control loop at the restart iteration and run only the"
        " convergence test after it, at the free data of the last accepted"
        " solve up to there."
    ),
)
@click.option(
    "--scheduler",
    default=("sbatch" if _restart_cli_scheduler_defaults().exists() else None),
    show_default=True,
    help=(
        "The scheduler invoked to queue the restart. The restart is checked"
        " with a dry run in the 'RestartCheck' subdirectory first."
    ),
)
@click.option(
    "--no-schedule",
    is_flag=True,
    help="Run the restart directly, without scheduling it.",
)
@click.option(
    "--submit-script-template",
    default=str(_restart_cli_scheduler_defaults()),
    show_default=True,
    help=(
        "Submit script template (e.g., the machine's). Its 'run_command' block"
        " is replaced by the restart."
    ),
)
@click.option("--job-name", "-J", help="A short name for the job.")
@click.option("--queue", help="Name of the queue.")
@click.option("--time-limit", "-t", help="Wall time limit.")
@click.option(
    "--param",
    "-p",
    "extra_params",
    multiple=True,
    callback=lambda ctx, param, values: dict(
        value.split("=", 1) for value in values
    ),
    help=(
        "Forward an additional 'key=value' parameter to the submit script"
        " template. Can be specified multiple times."
    ),
)
@click.option(
    "--submit/--no-submit",
    default=None,
    help=(
        "Submit the restart automatically. If neither option is specified, a"
        " prompt asks for confirmation."
    ),
)
def restart_control_id_command(no_schedule, **kwargs):
    _rich_traceback_guard = True  # Hide traceback until here
    if no_schedule:
        kwargs["scheduler"] = None
    restart_control_id(**kwargs)


if __name__ == "__main__":
    restart_control_id_command(help_option_names=["-h", "--help"])
