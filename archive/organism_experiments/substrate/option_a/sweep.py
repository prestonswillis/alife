import os
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats.qmc import LatinHypercube

from reward import TAU, evaluate_single

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PKL_PATH = os.path.join(RESULTS_DIR, "sweep_results.pkl")
CSV_PATH = os.path.join(RESULTS_DIR, "sweep_results.csv")

G_SWEEP_VALUES = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.25, 1.5, 1.75, 2.0,
]


def evaluate(theta, seed):
    r_driven = evaluate_single(theta, G=1.0, seed=seed)
    r_control = evaluate_single(theta, G=0.0, seed=seed)
    delta_r = r_driven["R"] - r_control["R"]
    return {
        "theta": np.asarray(theta, dtype=np.float64),
        "driven": _summary(r_driven),
        "control": _summary(r_control),
        "delta_r": delta_r,
        "u_bar_driven": r_driven["u_bar"],
        "u_bar_control": r_control["u_bar"],
    }


def _summary(result):
    m = result["metrics"]
    return {
        "R": result["R"],
        "TE": m["TE"],
        "AIS": m["AIS"],
        "lambda": m["lambda"],
        "SC": m["SC"],
        "attractor_type": result["attractor_type"],
    }


def run_sweep(n_samples=5000):
    sampler = LatinHypercube(d=4)
    samples = sampler.random(n=n_samples)
    theta_samples = -2.0 + 4.0 * samples

    results = Parallel(n_jobs=-1)(
        delayed(evaluate)(theta, seed=i) for i, theta in enumerate(theta_samples)
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(PKL_PATH, "wb") as f:
        pickle.dump(results, f)
    _save_csv(results)
    return results


def _save_csv(results):
    rows = []
    for r in results:
        theta = r["theta"]
        rows.append({
            "a": theta[0],
            "b": theta[1],
            "c": theta[2],
            "d": theta[3],
            "delta_r": r["delta_r"],
            "R_driven": r["driven"]["R"],
            "R_control": r["control"]["R"],
            "TE_driven": r["driven"]["TE"],
            "TE_control": r["control"]["TE"],
            "AIS_driven": r["driven"]["AIS"],
            "AIS_control": r["control"]["AIS"],
            "lambda_driven": r["driven"]["lambda"],
            "lambda_control": r["control"]["lambda"],
            "SC_driven": r["driven"]["SC"],
            "SC_control": r["control"]["SC"],
            "attractor_driven": r["driven"]["attractor_type"],
            "attractor_control": r["control"]["attractor_type"],
        })
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)


def gradient_sweep_top(results, top_n=10):
    sorted_results = sorted(results, key=lambda r: r["delta_r"], reverse=True)
    top = sorted_results[:top_n]
    gradient_results = []
    for entry in top:
        theta = entry["theta"]
        g_curve = []
        for gi, G in enumerate(G_SWEEP_VALUES):
            driven = evaluate_single(theta, G=G, seed=int(abs(hash(tuple(theta))) % 10000) + gi)
            control = evaluate_single(theta, G=0.0, seed=int(abs(hash(tuple(theta))) % 10000) + gi + 1000)
            delta_r = driven["R"] - control["R"]
            g_curve.append({"G": G, "R": driven["R"], "delta_r": delta_r})
        g_star = _find_g_star(g_curve)
        gradient_results.append({
            "theta": theta,
            "g_curve": g_curve,
            "g_star": g_star,
        })
    return gradient_results


def _find_g_star(g_curve):
    for point in g_curve:
        if point["delta_r"] > TAU:
            return point["G"]
    return None


def load_results():
    with open(PKL_PATH, "rb") as f:
        return pickle.load(f)
