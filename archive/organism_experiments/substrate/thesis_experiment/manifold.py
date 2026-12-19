import os
import pickle

import numpy as np
from joblib import Parallel, delayed

from reward import TAU
from runner import evaluate_reloaded

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
MANIFOLD_PATH = os.path.join(RESULTS_DIR, "manifold.pkl")

G_VALUES = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.25, 1.5, 1.75, 2.0,
]
KAPPA_VALUES = [round(x * 0.05, 2) for x in range(21)]


def _grid_point(theta, u, v, G, kappa, seed, model):
    result = evaluate_reloaded(theta, u, v, G, kappa, seed=seed, model=model)
    return {
        "G": G,
        "kappa": kappa,
        "Phi": result["Phi"],
        "metrics": result["metrics"],
        "attractor_type": result["attractor_type"],
    }


def run_manifold(theta, u, v, seed_base=1000, model="gray_scott"):
    theta = np.asarray(theta, dtype=np.float64)
    tasks = []
    for gi, G in enumerate(G_VALUES):
        for ki, kappa in enumerate(KAPPA_VALUES):
            tasks.append((G, kappa, seed_base + gi * 100 + ki))

    results = Parallel(n_jobs=-1)(
        delayed(_grid_point)(theta, u, v, G, kappa, s, model) for G, kappa, s in tasks
    )

    phi_grid = np.full((len(G_VALUES), len(KAPPA_VALUES)), np.nan)
    for r in results:
        gi = G_VALUES.index(r["G"])
        ki = KAPPA_VALUES.index(r["kappa"])
        phi_grid[gi, ki] = r["Phi"]

    kappa_star_by_g = {}
    for gi, G in enumerate(G_VALUES):
        if G == 0.0:
            continue
        k_star = None
        for ki, kappa in enumerate(KAPPA_VALUES):
            if phi_grid[gi, ki] >= TAU:
                k_star = kappa
                break
        kappa_star_by_g[G] = k_star

    g_star = None
    kappa_star = None
    max_phi = -np.inf
    for r in results:
        if r["Phi"] > max_phi:
            max_phi = r["Phi"]
            g_star = r["G"]
            kappa_star = r["kappa"]

    out = {
        "results": results,
        "G_values": G_VALUES,
        "kappa_values": KAPPA_VALUES,
        "phi_grid": phi_grid,
        "kappa_star_by_g": kappa_star_by_g,
        "G_star": g_star,
        "kappa_star": kappa_star,
        "Phi_max": max_phi,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(MANIFOLD_PATH, "wb") as f:
        pickle.dump(out, f)
    return out
