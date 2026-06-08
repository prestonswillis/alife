import os
import pickle

import cma
import numpy as np
from joblib import Parallel, delayed

from thesis_eval import penalized_objective

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
TRAJECTORY_PATH = os.path.join(RESULTS_DIR, "optimization_trajectory.pkl")

LOG_GENERATIONS = 30
TOP_K = 5

X0_CANDIDATES = [
    [0, 0, 0, 0],
    [1, -1, 0.5, -0.5],
    [-1, 1, -0.5, 0.5],
    [0.5, 0.5, -1, -1],
    [-0.5, -0.5, 1, 1],
]


def _evaluate_for_cma(theta, seed):
    loss, detail = penalized_objective(theta, seed)
    return loss, detail


def _trajectory_entry(run_id, generation, detail, fitness):
    return {
        "run_id": run_id,
        "generation": generation,
        "theta": detail["theta"],
        "delta_r": detail["delta_phi"],
        "delta_phi": detail["delta_phi"],
        "R_driven": detail["Phi_inter"],
        "R_control": detail["Phi_ness"],
        "Phi_ness": detail["Phi_ness"],
        "Phi_grad": detail["Phi_grad"],
        "Phi_coup": detail["Phi_coup"],
        "Phi_inter": detail["Phi_inter"],
        "fitness": fitness,
    }


def _log_generation_summary(run_id, generation, outputs):
    from reward import TAU

    details = [out[1] for out in outputs]
    delta_phis = [d["delta_phi"] for d in details]
    max_delta = max(delta_phis)
    top = sorted(details, key=lambda d: d["delta_phi"], reverse=True)[:TOP_K]
    r_control_top = [d["Phi_ness"] for d in top]
    frac_low = sum(1 for r in r_control_top if r < TAU) / len(r_control_top)
    print(
        f"  run {run_id} gen {generation}: max ΔΦ={max_delta:.4f} | "
        f"top{TOP_K} Φ(NESS)=[{', '.join(f'{r:.4f}' for r in r_control_top)}] | "
        f"Φ(NESS)<τ: {frac_low:.0%}"
    )


def run_single_optimization(x0, run_id):
    es = cma.CMAEvolutionStrategy(
        x0=x0,
        sigma0=0.5,
        inopts={
            "popsize": 20,
            "maxiter": 200,
            "bounds": [[-2, -2, -2, -2], [2, 2, 2, 2]],
            "tolx": 1e-4,
            "tolfun": 1e-4,
            "verbose": 1,
        },
    )
    trajectory = []
    generation = 0
    eval_counter = 0
    while not es.stop():
        solutions = es.ask()
        outputs = Parallel(n_jobs=-1)(
            delayed(_evaluate_for_cma)(sol, run_id * 100000 + eval_counter + i)
            for i, sol in enumerate(solutions)
        )
        fitnesses = [out[0] for out in outputs]
        es.tell(solutions, fitnesses)
        for out in outputs:
            trajectory.append(_trajectory_entry(run_id, generation, out[1], out[0]))
            eval_counter += 1
        if generation < LOG_GENERATIONS:
            _log_generation_summary(run_id, generation, outputs)
        generation += 1
    best = max(trajectory, key=lambda t: t["delta_phi"])
    return {
        "run_id": run_id,
        "x0": x0,
        "trajectory": trajectory,
        "best": best,
        "final_mean": es.result.xfavorite,
    }


def run_all_optimizations():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    runs = []
    for run_id, x0 in enumerate(X0_CANDIDATES):
        print(f"CMA-ES run {run_id + 1}/5 from x0={x0} (thesis penalized L)")
        runs.append(run_single_optimization(x0, run_id))
    with open(TRAJECTORY_PATH, "wb") as f:
        pickle.dump(runs, f)
    best_overall = max(runs, key=lambda r: r["best"]["delta_phi"])
    return runs, best_overall["best"]
