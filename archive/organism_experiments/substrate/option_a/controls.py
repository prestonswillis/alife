import os
import pickle

import numpy as np

from metrics import compute_all_metrics
from reward import TAU, compute_reward
from substrate import Substrate

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CONTROLS_PATH = os.path.join(RESULTS_DIR, "controls_results.pkl")


def _run_control(theta, G, alpha, seed, T_field=None):
    sub_kwargs = {"theta": theta, "G": G, "alpha": alpha, "seed": seed}
    if T_field is not None:
        sub_kwargs["T_field"] = T_field

    def factory():
        return Substrate(**sub_kwargs)

    sub = Substrate(**sub_kwargs)
    run_result = sub.run()
    metrics = compute_all_metrics(run_result["history"], factory, seed=seed)
    R = compute_reward(metrics)
    return {
        "R": R,
        "metrics": metrics,
        "attractor_type": run_result["attractor_type"],
        "G": G,
        "alpha": alpha,
    }


def run_controls_for_candidate(theta, seed):
    N = 32
    rng = np.random.default_rng(seed)
    random_T = rng.uniform(-1.0, 1.0, size=(N, N))

    return {
        "baseline": _run_control(theta, G=0.0, alpha=0.05, seed=seed),
        "reversed_gradient": _run_control(theta, G=-1.0, alpha=0.05, seed=seed + 1),
        "decoupled": _run_control(theta, G=1.0, alpha=0.0, seed=seed + 2),
        "half_gradient": _run_control(theta, G=0.5, alpha=0.05, seed=seed + 3),
        "random_gradient": _run_control(
            theta, G=1.0, alpha=0.05, seed=seed + 4, T_field=random_T
        ),
    }


def controls_pass(controls, driven_R, control_R):
    if control_R > TAU:
        return False
    if controls["baseline"]["R"] > TAU:
        return False
    if controls["decoupled"]["R"] > TAU:
        return False
    if controls["half_gradient"]["R"] > driven_R:
        return False
    if driven_R > TAU and controls["random_gradient"]["R"] > 0.8 * driven_R:
        return False
    if driven_R > TAU and abs(controls["reversed_gradient"]["R"] - driven_R) < 0.01 * abs(driven_R):
        return False
    return True


def classify_candidate(entry, controls):
    if entry["delta_r"] <= TAU:
        return "negative"
    if controls_pass(controls, entry["driven"]["R"], entry["control"]["R"]):
        return "gradient_dependent"
    return "substrate_computational"


def run_controls(sweep_results):
    candidates = [r for r in sweep_results if r["delta_r"] > TAU]
    control_outputs = []
    for i, entry in enumerate(candidates):
        theta = entry["theta"]
        controls = run_controls_for_candidate(theta, seed=10000 + i)
        label = classify_candidate(entry, controls)
        control_outputs.append({
            "theta": theta,
            "delta_r": entry["delta_r"],
            "controls": controls,
            "label": label,
        })
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(CONTROLS_PATH, "wb") as f:
        pickle.dump(control_outputs, f)
    return control_outputs


def summarize_outcome(sweep_results, control_outputs):
    max_delta = max((r["delta_r"] for r in sweep_results), default=0.0)
    positive = [c for c in control_outputs if c["label"] == "gradient_dependent"]
    ambiguous = [c for c in control_outputs if c["label"] == "substrate_computational"]

    if len(positive) > 0:
        return "positive", {
            "n_gradient_dependent": len(positive),
            "max_delta_r": max_delta,
        }
    if max_delta > TAU and len(ambiguous) > 0:
        return "ambiguous", {
            "n_substrate_computational": len(ambiguous),
            "max_delta_r": max_delta,
        }
    return "negative", {
        "max_delta_r": max_delta,
        "n_samples": len(sweep_results),
    }
