import numpy as np

from metrics import compute_all_metrics
from substrate import Substrate

TAU = 0.05


def compute_reward(metrics):
    te = metrics["TE"]
    ais = metrics["AIS"]
    lam = metrics["lambda"]
    sc = metrics["SC"]
    indicator = 1.0 if 0.2 < sc < 0.95 else 0.0
    return te + ais - 0.5 * abs(lam) + 0.3 * sc * indicator


def evaluate_single(theta, G, seed=42, T_burn=1000, T_measure=2000):
    theta = np.asarray(theta, dtype=np.float64)

    def substrate_factory():
        return Substrate(theta, G, seed=seed)

    sub = Substrate(theta, G, seed=seed)
    run_result = sub.run(T_burn=T_burn, T_measure=T_measure)
    history = run_result["history"]
    attractor_type = run_result["attractor_type"]

    metrics = compute_all_metrics(history, substrate_factory, seed=seed)
    R = compute_reward(metrics)

    return {
        "R": R,
        "metrics": metrics,
        "attractor_type": attractor_type,
        "u_bar": np.mean(history, axis=0),
        "history": history,
        "G": G,
        "theta": theta,
    }
