# Distributed under the MIT License.
# See LICENSE.txt for details.

"""Steps of the trust region of the BBH initial data control loop (see
'ControlId.control_id', option 'trust_region_step')."""

import numpy as np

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
