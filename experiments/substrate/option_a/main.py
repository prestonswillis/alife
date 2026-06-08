"""
Option A: theta-space LHS screen. Primary thesis protocol: ../THESIS_SPEC.md
"""
import json
import os
import pickle

from controls import CONTROLS_PATH, run_controls, summarize_outcome
from sweep import (
    PKL_PATH,
    gradient_sweep_top,
    run_sweep,
)
from visualize import generate_all_figures

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "summary.json")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Running Latin hypercube sweep (5000 × 2 evaluations)...")
    sweep_results = run_sweep(n_samples=5000)
    print(f"Sweep complete. Saved to {PKL_PATH}")

    print("Running controls for candidates with ΔR > τ...")
    control_outputs = run_controls(sweep_results)

    print("Running gradient sweep for top 10 θ...")
    gradient_results = gradient_sweep_top(sweep_results, top_n=10)
    gradient_path = os.path.join(RESULTS_DIR, "gradient_sweep.pkl")
    with open(gradient_path, "wb") as f:
        pickle.dump(gradient_results, f)

    print("Generating figures...")
    generate_all_figures(sweep_results, gradient_results)

    outcome, details = summarize_outcome(sweep_results, control_outputs)
    g_stars = [g["g_star"] for g in gradient_results]
    summary = {
        "outcome": outcome,
        "details": details,
        "n_controls_run": len(control_outputs),
        "g_stars_top10": g_stars,
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResult: {outcome}")
    print(json.dumps(details, indent=2))
    if outcome == "positive":
        print("∃ θ with ΔR > τ and all controls pass (gradient-dependent).")
    elif outcome == "ambiguous":
        print("ΔR > τ but controls failed — substrate-computational.")
    else:
        print("sup_θ ΔR < τ — no gradient-dependent region found.")


if __name__ == "__main__":
    main()
