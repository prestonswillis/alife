"""
Thesis experiment: Protocols A–D per ../THESIS_SPEC.md
Default material: Gray-Scott spot NESS (F=0.035, k=0.065).
"""
import argparse
import json
import os
import pickle

import numpy as np

from arms import run_four_arms
from controls import run_controls
from manifold import run_manifold
from material import GRAY_SCOTT_SPOTS
from ness import run_ness_certificate
from runner import DEFAULT_G, DEFAULT_KAPPA
from verdict import assign_verdict
from visualize import generate_all

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "summary.json")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def run_experiment(
    theta=None,
    seed=42,
    G_arm=DEFAULT_G,
    kappa_arm=DEFAULT_KAPPA,
    skip_manifold=False,
    model="gray_scott",
):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if model == "custom":
        theta = np.asarray(theta, dtype=np.float64)

    if model == "gray_scott":
        print(f"Material: Gray-Scott spots F={GRAY_SCOTT_SPOTS['F']}, k={GRAY_SCOTT_SPOTS['k']}")
    else:
        print(f"Material: custom theta={theta.tolist()}")

    print("Protocol A — NESS certificate...")
    ness = run_ness_certificate(theta, seed=seed, model=model)
    print(f"  Φ_NESS={ness['Phi_ness']:.4f} attractor={ness['attractor_type']} eligible={ness['eligible']}")

    if not ness["eligible"]:
        label, details = assign_verdict(
            ness,
            {"necessity_pass": False, "sufficiency_pass": False, "phis": {}},
            {"phi_grid": np.zeros((1, 1))},
            {"controls": {}, "interaction": {"Phi": 0}},
        )
        summary = {
            "verdict": label,
            "details": details,
            "model": model,
            "material": GRAY_SCOTT_SPOTS if model == "gray_scott" else {"theta": theta.tolist()},
        }
        with open(SUMMARY_PATH, "w") as f:
            json.dump(_json_safe(summary), f, indent=2)
        return summary

    u, v = ness["u"], ness["v"]

    print("Protocol B — four arms (NESS reload)...")
    arms_result = run_four_arms(
        theta, u, v, seed=seed + 100, G_arm=G_arm, kappa_arm=kappa_arm, model=model
    )
    for name, phi in arms_result["phis"].items():
        print(f"  {name}: Φ={phi:.4f}")

    manifold = {"phi_grid": np.zeros((1, 1)), "G_star": G_arm, "kappa_star": kappa_arm}
    if not skip_manifold:
        print("Protocol C — Φ(G, κ) manifold (parallel)...")
        manifold = run_manifold(theta, u, v, seed_base=seed + 1000, model=model)
        print(f"  Φ_max={manifold['Phi_max']:.4f} at G={manifold['G_star']}, κ={manifold['kappa_star']}")

    G_star = manifold["G_star"]
    kappa_star = manifold["kappa_star"]
    if G_star is None:
        G_star = G_arm
    if kappa_star is None:
        kappa_star = kappa_arm

    print(f"Protocol D — controls at G*={G_star}, κ*={kappa_star}...")
    controls_result = run_controls(
        theta, u, v, G_star, kappa_star, seed=seed + 20000, model=model
    )

    label, details = assign_verdict(ness, arms_result, manifold, controls_result)
    print(f"\nVerdict: {label}")
    print(json.dumps(details, indent=2))

    print("Generating figures...")
    generate_all(ness, arms_result, manifold, controls_result)

    summary = {
        "verdict": label,
        "details": details,
        "model": model,
        "material": GRAY_SCOTT_SPOTS if model == "gray_scott" else {"theta": theta.tolist()},
        "Phi_ness": ness["Phi_ness"],
        "arms_phis": arms_result["phis"],
        "G_star": G_star,
        "kappa_star": kappa_star,
        "necessity_pass": arms_result["necessity_pass"],
        "sufficiency_pass": arms_result["sufficiency_pass"],
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(_json_safe(summary), f, indent=2)

    bundle_path = os.path.join(RESULTS_DIR, "experiment_bundle.pkl")
    with open(bundle_path, "wb") as f:
        pickle.dump(
            {
                "ness": ness,
                "arms": arms_result,
                "manifold": manifold,
                "controls": controls_result,
                "verdict": label,
            },
            f,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Thesis substrate experiment")
    parser.add_argument(
        "--model",
        choices=["gray_scott", "custom"],
        default="gray_scott",
        help="gray_scott: F=0.035 k=0.065 spot NESS (default)",
    )
    parser.add_argument(
        "--theta",
        type=float,
        nargs=4,
        default=None,
        help="Required for --model custom (a b c d)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--G", type=float, default=DEFAULT_G)
    parser.add_argument("--kappa", type=float, default=DEFAULT_KAPPA)
    parser.add_argument("--skip-manifold", action="store_true")
    args = parser.parse_args()
    if args.model == "custom" and args.theta is None:
        parser.error("--theta a b c d required for --model custom")
    run_experiment(
        theta=args.theta,
        seed=args.seed,
        G_arm=args.G,
        kappa_arm=args.kappa,
        skip_manifold=args.skip_manifold,
        model=args.model,
    )


if __name__ == "__main__":
    main()
