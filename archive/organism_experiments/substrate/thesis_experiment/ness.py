import os

import numpy as np

from material import GRAY_SCOTT_SPOTS
from reward import TAU
from runner import _t_burn, _t_measure, burn_to_ness, evaluate_reloaded

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
NESS_STATE_PATH = os.path.join(RESULTS_DIR, "ness_state.npz")


def run_ness_certificate(theta=None, seed=42, model="gray_scott", T_burn=None, T_measure=None):
    if T_burn is None:
        T_burn = _t_burn(model)
    if T_measure is None:
        T_measure = _t_measure(model)
    u, v = burn_to_ness(theta, seed, model=model, T_burn=T_burn)
    result = evaluate_reloaded(
        theta, u, v, G=0.0, kappa=0.0, seed=seed, T_measure=T_measure, model=model
    )
    eligible = result["Phi"] < TAU
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_kw = {
        "u": u,
        "v": v,
        "Phi_ness": result["Phi"],
        "attractor": result["attractor_type"],
        "eligible": eligible,
        "model": model,
    }
    if model == "gray_scott":
        save_kw["F"] = GRAY_SCOTT_SPOTS["F"]
        save_kw["k"] = GRAY_SCOTT_SPOTS["k"]
    else:
        save_kw["theta"] = np.asarray(theta, dtype=np.float64)
    np.savez(NESS_STATE_PATH, **save_kw)
    return {
        "theta": theta,
        "u": u,
        "v": v,
        "Phi_ness": result["Phi"],
        "metrics": result["metrics"],
        "attractor_type": result["attractor_type"],
        "u_bar": result["u_bar"],
        "eligible": eligible,
        "model": model,
        "material": GRAY_SCOTT_SPOTS if model == "gray_scott" else None,
        "path": NESS_STATE_PATH,
    }
