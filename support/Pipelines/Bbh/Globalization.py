# Distributed under the MIT License.
# See LICENSE.txt for details.

"""Steps of the globalizations of the BBH initial data control loop (see
'ControlId.control_id')."""

from typing import Dict, List, Literal, Tuple

import numpy as np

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

# What a globalization does with a trial step whose point is outside the
# domain of the free data (option 'infeasible_step', see 'control_id'):
# - shorten: scale the step by the enforced step-size constraints after the
#   globalization chose it (the trial is never rejected for it).
# - reject: reject the trial before its solve, as a trial point where f is
#   undefined (f = inf). Dennis & Schnabel's backtracking then cuts the line
#   search's lambda and the trust radius to the lower bound 0.1 of their
#   quadratic fit (Algorithms A6.3.1, step 4, book p. 326, and A6.4.5, step
#   9b, pp. 339-341), since the fit's minimum is at 0. The domain is the
#   conformal masses > 0, effective spins <= MAX_EFFECTIVE_SPIN, and x_A >
#   MIN_X_A at the trial point; the step-size constraints are not applied.
InfeasibleStep = Literal["shorten", "reject"]
INFEASIBLE_STEPS: List[InfeasibleStep] = ["shorten", "reject"]
DEFAULT_INFEASIBLE_STEP: InfeasibleStep = "shorten"
INFEASIBLE_SHRINK_FACTOR = 0.1
# The trust region stops after this many infeasible trials in a row
MAX_INFEASIBLE_TRIALS = 20

# The hook step's mu is solved until |s(mu)| is within this relative error of
# the radius (Dennis & Schnabel accept [0.75, 1.5] times the radius to save
# factorizations; here the SVD makes every iteration cheap)
HOOK_STEP_TOLERANCE = 1.0e-10
HOOK_STEP_MAX_ITERATIONS = 200


def hook_step(
    newton_step, active_jacobian, active_F, active, radius, near_singular
):
    """Hook step of the trust region, of length at most 'radius'.

    Dennis & Schnabel's locally constrained optimal ("hook") step (Numerical
    Methods for Unconstrained Optimization and Nonlinear Equations, Sec.
    6.4.1, book p. 134): the Newton step if it is that short, else
    s(mu) = -(J^T J + mu I)^{-1} J^T F with |s(mu)| = radius. It minimizes the
    linear model |F + J s|^2 / 2 in the trust region exactly, so it predicts
    at least the reduction of f of the dogleg (Sec. 6.4.2). All in the scaled
    variables of the controlled rows ('active'), through the SVD of their
    Jacobian, with mu solved to a relative error HOOK_STEP_TOLERANCE of
    'radius' by Hebden's and More's iteration (Newton's method on
    1/|s(mu)| - 1/radius, kept within a bracket of mu). With a near-singular
    safeguard ('near_singular', see 'ControlId.near_singular_newton_step'),
    the hook follows the safeguarded step: mu >= its Levenberg-Marquardt mu,
    or only the singular directions that its truncated SVD keeps.

    Returns the step (of all free data, zero outside 'active'), whether it
    is the Newton step, and mu (NaN for the Newton step).
    """
    if np.linalg.norm(newton_step) <= radius:
        return newton_step, True, np.nan
    U, singular_values, Vt = np.linalg.svd(active_jacobian)
    # The safeguarded Newton step is s(mu_min) (see 'trust_region_step')
    mu_min = 0.0
    kept = len(singular_values)
    if near_singular["regularized"]:
        if np.isfinite(near_singular["mu"]):
            mu_min = near_singular["mu"]
        else:
            kept = int(near_singular["rank"])
    sigma = singular_values[:kept]
    sigma_c = sigma * np.dot(U[:, :kept].T, active_F)

    def length(mu):
        coefficients = sigma_c / (sigma**2 + mu)
        norm = np.linalg.norm(coefficients)
        # d|s|/dmu
        slope = -np.dot(coefficients**2, 1.0 / (sigma**2 + mu)) / norm
        return coefficients, norm, slope

    # |s(mu)| decreases from |s(mu_min)| > radius, and is below radius
    # at mu = |J^T F| / radius
    lower = mu_min
    upper = max(np.linalg.norm(sigma_c) / radius, mu_min)
    mu = mu_min
    for _ in range(HOOK_STEP_MAX_ITERATIONS):
        coefficients, norm, slope = length(mu)
        if abs(norm - radius) <= HOOK_STEP_TOLERANCE * radius:
            break
        if norm > radius:
            lower = mu
        else:
            upper = mu
        # Newton's method on 1/|s(mu)| - 1/radius (More's iteration),
        # which converges from below, kept within the bracket
        next_mu = mu + (norm / radius) * (norm - radius) / -slope
        if not lower < next_mu < upper:
            next_mu = np.sqrt(lower * upper) if lower > 0.0 else 0.5 * upper
        mu = next_mu
    else:
        raise RuntimeError(
            f"The hook step's mu did not converge: |s(mu = {mu:e})| ="
            f" {norm:e}, radius {radius:e}."
        )
    step = np.zeros(len(newton_step))
    step[active] = -np.dot(Vt[:kept].T, coefficients)
    return step, False, mu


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
            -previous_alpha * rhs1 / alpha**2 + alpha * rhs2 / previous_alpha**2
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
