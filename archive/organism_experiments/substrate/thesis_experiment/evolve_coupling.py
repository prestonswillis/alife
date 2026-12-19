"""
Evolve coupling strength κ only (fixed Gray-Scott NESS, fixed G).
Does not run the Φ(G, κ) manifold grid.
"""
import argparse
import json
import os
import pickle

import cma
import numpy as np

from material import GRAY_SCOTT_SPOTS
from ness import run_ness_certificate
from reward import TAU
from runner import DEFAULT_G, evaluate_reloaded, uniform_T

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
KAPPA_BOUNDS = [0.0, 1.0]
LAMBDA_PENALTY = 10.0
N = 32


def evaluate_kappa(kappa, u, v, G, seed, theta=None):
    kappa = float(kappa)
    phi_ness = evaluate_reloaded(theta, u, v, 0.0, 0.0, seed=seed, model="gray_scott")["Phi"]
    phi_grad = evaluate_reloaded(theta, u, v, G, 0.0, seed=seed + 1, model="gray_scott")["Phi"]
    phi_coup = evaluate_reloaded(
        theta, u, v, 0.0, kappa, seed=seed + 2, T_field=uniform_T(N, 0.5), model="gray_scott"
    )["Phi"]
    phi_inter = evaluate_reloaded(theta, u, v, G, kappa, seed=seed + 3, model="gray_scott")["Phi"]
    delta_phi = phi_inter - phi_ness
    loss = -delta_phi
    loss += LAMBDA_PENALTY * max(0.0, phi_ness - TAU)
    loss += LAMBDA_PENALTY * max(0.0, phi_grad - TAU)
    loss += LAMBDA_PENALTY * max(0.0, phi_coup - TAU)
    return {
        "loss": loss,
        "kappa": kappa,
        "delta_phi": delta_phi,
        "Phi_ness": phi_ness,
        "Phi_grad": phi_grad,
        "Phi_coup": phi_coup,
        "Phi_inter": phi_inter,
    }


def evolve_coupling(
    G=DEFAULT_G,
    seed=42,
    kappa0=0.05,
    sigma0=0.15,
    popsize=12,
    maxiter=60,
    kappa_bounds=None,
):
    if kappa_bounds is None:
        kappa_bounds = KAPPA_BOUNDS
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("NESS certificate (Gray-Scott spots)...")
    ness = run_ness_certificate(seed=seed, model="gray_scott")
    print(f"  Φ_NESS={ness['Phi_ness']:.4f} eligible={ness['eligible']}")
    if not ness["eligible"]:
        print("NESS not sub-computational — fix material before evolving κ.")
        return None

    u, v = ness["u"], ness["v"]
    trajectory = []
    eval_id = 0

    es = cma.CMAEvolutionStrategy(
        [kappa0],
        sigma0,
        inopts={
            "popsize": popsize,
            "maxiter": maxiter,
            "bounds": [kappa_bounds[0], kappa_bounds[1]],
            "verbose": 1,
        },
    )

    print(f"Evolving κ ∈ [{kappa_bounds[0]}, {kappa_bounds[1]}] at fixed G={G}")
    generation = 0
    while not es.stop():
        candidates = es.ask()
        fitnesses = []
        for kappa_vec in candidates:
            out = evaluate_kappa(kappa_vec[0], u, v, G, seed=seed + eval_id)
            eval_id += 1
            fitnesses.append(out["loss"])
            trajectory.append({"generation": generation, **out})
        es.tell(candidates, fitnesses)
        best = min(trajectory[-len(candidates) :], key=lambda t: t["loss"])
        print(
            f"  gen {generation}: best κ={best['kappa']:.4f} ΔΦ={best['delta_phi']:.4f} "
            f"Φ_inter={best['Phi_inter']:.4f} Φ_coup={best['Phi_coup']:.4f}"
        )
        generation += 1

    best_overall = min(trajectory, key=lambda t: t["loss"])
    result = {
        "material": GRAY_SCOTT_SPOTS,
        "G": G,
        "kappa_star": best_overall["kappa"],
        "delta_phi_star": best_overall["delta_phi"],
        "Phi_ness": best_overall["Phi_ness"],
        "Phi_inter": best_overall["Phi_inter"],
        "Phi_grad": best_overall["Phi_grad"],
        "Phi_coup": best_overall["Phi_coup"],
        "trajectory": trajectory,
    }
    with open(os.path.join(RESULTS_DIR, "kappa_evolution.pkl"), "wb") as f:
        pickle.dump(result, f)
    with open(os.path.join(RESULTS_DIR, "kappa_evolution.json"), "w") as f:
        json.dump(
            {
                "G": G,
                "kappa_star": result["kappa_star"],
                "delta_phi_star": result["delta_phi_star"],
                "Phi_ness": result["Phi_ness"],
                "Phi_inter": result["Phi_inter"],
                "Phi_grad": result["Phi_grad"],
                "Phi_coup": result["Phi_coup"],
            },
            f,
            indent=2,
        )
    print(f"\nκ*={result['kappa_star']:.4f}  ΔΦ*={result['delta_phi_star']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Evolve coupling κ on Gray-Scott NESS")
    parser.add_argument("--G", type=float, default=DEFAULT_G)
    parser.add_argument("--kappa0", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--kappa-max", type=float, default=1.0)
    args = parser.parse_args()
    evolve_coupling(
        G=args.G,
        seed=args.seed,
        kappa0=args.kappa0,
        maxiter=args.maxiter,
        kappa_bounds=[0.0, args.kappa_max],
    )


if __name__ == "__main__":
    main()
