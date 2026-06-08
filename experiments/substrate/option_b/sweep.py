import os
import pickle

import numpy as np
from joblib import Parallel, delayed

from reward import TAU, evaluate_single

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

G_SWEEP_VALUES = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.25, 1.5, 1.75, 2.0,
]


def gradient_sweep(theta, seed_base=0):
    g_curve = []
    for gi, G in enumerate(G_SWEEP_VALUES):
        driven = evaluate_single(theta, G=G, seed=seed_base + gi)
        control = evaluate_single(theta, G=0.0, seed=seed_base + gi + 1000)
        delta_r = driven["R"] - control["R"]
        g_curve.append({
            "G": G,
            "R_driven": driven["R"],
            "R_control": control["R"],
            "delta_r": delta_r,
            "metrics_driven": driven["metrics"],
            "metrics_control": control["metrics"],
            "attractor_driven": driven["attractor_type"],
            "attractor_control": control["attractor_type"],
        })
    g_star = None
    for point in g_curve:
        if point["delta_r"] > TAU:
            g_star = point["G"]
            break
    return {"g_curve": g_curve, "g_star": g_star}


def local_parameter_sweep(theta_star, n_points=20, seed_base=50000):
    theta_star = np.asarray(theta_star, dtype=np.float64)
    slices = {}
    for dim in range(4):
        grid = np.linspace(theta_star[dim] - 0.5, theta_star[dim] + 0.5, n_points)
        slice_results = []
        for i, val in enumerate(grid):
            theta = theta_star.copy()
            theta[dim] = val
            driven = evaluate_single(theta, G=1.0, seed=seed_base + dim * n_points + i)
            control = evaluate_single(theta, G=0.0, seed=seed_base + dim * n_points + i + 5000)
            slice_results.append({
                "param_value": val,
                "delta_r": driven["R"] - control["R"],
                "R_driven": driven["R"],
                "R_control": control["R"],
            })
        dim_names = ["a", "b", "c", "d"]
        slices[dim_names[dim]] = slice_results
    return slices


def run_local_sweep_parallel(theta_star, n_points=20):
    dim_names = ["a", "b", "c", "d"]
    theta_star = np.asarray(theta_star, dtype=np.float64)
    slices = {}
    for dim in range(4):
        grid = np.linspace(theta_star[dim] - 0.5, theta_star[dim] + 0.5, n_points)

        def eval_point(val, idx):
            theta = theta_star.copy()
            theta[dim] = val
            driven = evaluate_single(theta, G=1.0, seed=60000 + dim * n_points + idx)
            control = evaluate_single(theta, G=0.0, seed=65000 + dim * n_points + idx)
            return {
                "param_value": val,
                "delta_r": driven["R"] - control["R"],
                "R_driven": driven["R"],
                "R_control": control["R"],
            }

        slice_results = Parallel(n_jobs=-1)(
            delayed(eval_point)(val, i) for i, val in enumerate(grid)
        )
        slices[dim_names[dim]] = slice_results
    return slices


def save_sweep_results(gradient_result, local_slices, path=None):
    if path is None:
        path = os.path.join(RESULTS_DIR, "post_opt_sweeps.pkl")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"gradient": gradient_result, "local_slices": local_slices}, f)
    return path
