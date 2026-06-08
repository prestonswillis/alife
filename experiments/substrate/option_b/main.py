"""
Option B: CMA-ES theta prospecting. Thesis objective & protocols: ../THESIS_SPEC.md
Legacy: minimizes -delta_R only (see option_b/SPEC.md).
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

from computation import assign_computation_source
from controls import run_controls_for_candidate
from reward import TAU, evaluate_single
from sweep import gradient_sweep, run_local_sweep_parallel, save_sweep_results
from inspect_generations import main as inspect_generations
from visualize import generate_all_figures

from optimizer import TRAJECTORY_PATH, run_all_optimizations

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "summary.json")
BEST_PATH = os.path.join(RESULTS_DIR, "best_theta.pkl")


def _record_with_source(payload, computation_source):
    payload["computation_source"] = computation_source
    return payload


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Running 5 independent CMA-ES optimizations...")
    runs, best = run_all_optimizations()
    print("\n--- Generation 1-30 inspection (gens 0-29) ---")
    inspect_generations()
    theta_star = best["theta"]
    print(f"Best θ* ΔR={best['delta_r']:.4f} θ={theta_star}")

    with open(BEST_PATH, "wb") as f:
        pickle.dump(_record_with_source(best, "pending"), f)

    print("Step 1 — thesis experiment on θ* (skip manifold grid; run thesis_experiment/main.py for full Protocol C)...")
    import importlib.util
    import sys

    thesis_dir = os.path.join(os.path.dirname(__file__), "..", "thesis_experiment")
    if thesis_dir not in sys.path:
        sys.path.insert(0, thesis_dir)
    _path = os.path.join(thesis_dir, "main.py")
    _spec = importlib.util.spec_from_file_location("thesis_exp_main", _path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    thesis_summary = _mod.run_experiment(
        theta=None, seed=42, skip_manifold=True, model="gray_scott"
    )
    print(f"Thesis verdict: {thesis_summary['verdict']}")

    print("Step 1b — legacy single-eval check...")
    r_driven = evaluate_single(theta_star, G=1.0, seed=42)
    r_control = evaluate_single(theta_star, G=0.0, seed=42)

    print("Step 2 — gradient sweep...")
    gradient_result = gradient_sweep(theta_star, seed_base=2000)

    print("Step 3 — local parameter sweep (±0.5, 20 points/dim)...")
    local_slices = run_local_sweep_parallel(theta_star, n_points=20)
    save_sweep_results(gradient_result, local_slices)

    print("Step 4 — controls...")
    controls = run_controls_for_candidate(theta_star, seed=30000)
    computation_source = assign_computation_source(r_driven, r_control, controls)

    verification = {
        "R_driven": r_driven["R"],
        "R_control": r_control["R"],
        "delta_r": r_driven["R"] - r_control["R"],
        "g_star": gradient_result["g_star"],
        "pass_driven": r_driven["R"] > TAU,
        "pass_control": r_control["R"] < TAU,
    }

    summary = _record_with_source({
        "theta_star": theta_star.tolist(),
        "best_delta_r": float(best["delta_r"]),
        "verification": verification,
        "computation_source": computation_source,
        "n_optimization_runs": len(runs),
        "trajectory_path": TRAJECTORY_PATH,
    }, computation_source)

    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    with open(BEST_PATH, "wb") as f:
        pickle.dump(_record_with_source(best, computation_source), f)

    traj_rows = []
    for run in runs:
        for t in run["trajectory"]:
            th = t["theta"]
            traj_rows.append({
                "run_id": t["run_id"],
                "generation": t["generation"],
                "a": th[0],
                "b": th[1],
                "c": th[2],
                "d": th[3],
                "delta_r": t["delta_r"],
                "R_driven": t["R_driven"],
                "R_control": t["R_control"],
                "attractor_driven": t["attractor_driven"],
                "attractor_control": t["attractor_control"],
                "computation_source": computation_source,
            })
    pd.DataFrame(traj_rows).to_csv(
        os.path.join(RESULTS_DIR, "optimization_trajectory.csv"), index=False
    )

    controls_export = _record_with_source(
        {"theta": theta_star.tolist(), "controls": controls},
        computation_source,
    )
    with open(os.path.join(RESULTS_DIR, "controls_results.pkl"), "wb") as f:
        pickle.dump(controls_export, f)

    print("Generating figures...")
    generate_all_figures(
        runs, theta_star, r_driven, r_control, gradient_result, local_slices, controls
    )

    print(f"\ncomputation_source: {computation_source}")
    print(json.dumps(verification, indent=2))
    if computation_source == "gradient_driven":
        print("Gradient alone drives computational attractor at θ*.")
    elif computation_source == "substrate_intrinsic":
        print("Computation intrinsic to substrate (G=0 exceeds τ).")
    else:
        print("ΔR > τ but controls indicate ambiguous / substrate-computational coupling.")


if __name__ == "__main__":
    main()
