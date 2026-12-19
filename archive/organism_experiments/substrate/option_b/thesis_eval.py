import os
import sys

import numpy as np

_THESIS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thesis_experiment"))

LAMBDA_PENALTY = 10.0
N = 32
MODEL = "gray_scott"


def _thesis_modules():
    if _THESIS_DIR not in sys.path:
        sys.path.insert(0, _THESIS_DIR)
    from reward import TAU  # noqa: E402
    from runner import (  # noqa: E402
        DEFAULT_G,
        DEFAULT_KAPPA,
        burn_to_ness,
        evaluate_reloaded,
        uniform_T,
    )
    return TAU, DEFAULT_G, DEFAULT_KAPPA, burn_to_ness, evaluate_reloaded, uniform_T


def penalized_objective(theta, seed):
    TAU, DEFAULT_G, DEFAULT_KAPPA, burn_to_ness, evaluate_reloaded, uniform_T = _thesis_modules()
    u, v = burn_to_ness(theta, seed, model=MODEL)
    phi_ness = evaluate_reloaded(theta, u, v, 0.0, 0.0, seed=seed, model=MODEL)["Phi"]
    phi_grad = evaluate_reloaded(theta, u, v, DEFAULT_G, 0.0, seed=seed + 1, model=MODEL)["Phi"]
    phi_coup = evaluate_reloaded(
        theta, u, v, 0.0, DEFAULT_KAPPA, seed=seed + 2, T_field=uniform_T(N, 0.5), model=MODEL
    )["Phi"]
    phi_inter = evaluate_reloaded(
        theta, u, v, DEFAULT_G, DEFAULT_KAPPA, seed=seed + 3, model=MODEL
    )["Phi"]
    delta_phi = phi_inter - phi_ness
    loss = -delta_phi
    loss += LAMBDA_PENALTY * max(0.0, phi_ness - TAU)
    loss += LAMBDA_PENALTY * max(0.0, phi_grad - TAU)
    loss += LAMBDA_PENALTY * max(0.0, phi_coup - TAU)
    detail = {
        "theta": np.array([0.035, 0.065, 0.16, 0.08]),
        "delta_phi": delta_phi,
        "delta_r": delta_phi,
        "Phi_ness": phi_ness,
        "Phi_grad": phi_grad,
        "Phi_coup": phi_coup,
        "Phi_inter": phi_inter,
        "R_driven": phi_inter,
        "R_control": phi_ness,
        "model": MODEL,
    }
    return loss, detail
