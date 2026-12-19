import numpy as np

from reward import TAU
from runner import evaluate_reloaded, uniform_T


def run_controls(theta, u, v, G_star, kappa_star, seed=20000, model="gray_scott"):
    N = 32
    rng = np.random.default_rng(seed)
    random_T = rng.uniform(-1.0, 1.0, size=(N, N))

    interaction = evaluate_reloaded(theta, u, v, G_star, kappa_star, seed=seed, model=model)

    controls = {
        "baseline": evaluate_reloaded(theta, u, v, 0.0, 0.0, seed=seed + 1, model=model),
        "reversed_gradient": evaluate_reloaded(
            theta, u, v, -G_star, kappa_star, seed=seed + 2, model=model
        ),
        "decoupled": evaluate_reloaded(theta, u, v, G_star, 0.0, seed=seed + 3, model=model),
        "half_gradient": evaluate_reloaded(
            theta, u, v, G_star / 2.0, kappa_star, seed=seed + 4, model=model
        ),
        "random_gradient": evaluate_reloaded(
            theta, u, v, G_star, kappa_star, seed=seed + 5, T_field=random_T, model=model
        ),
    }
    return {"interaction": interaction, "controls": controls}


def controls_pass(interaction_phi, controls):
    baseline = controls["baseline"]["Phi"]
    reversed_g = controls["reversed_gradient"]["Phi"]
    decoupled = controls["decoupled"]["Phi"]
    half_g = controls["half_gradient"]["Phi"]
    random_g = controls["random_gradient"]["Phi"]

    if baseline > TAU:
        return False
    if decoupled > TAU:
        return False
    if half_g > interaction_phi:
        return False
    if interaction_phi > TAU and random_g > 0.8 * interaction_phi:
        return False
    if interaction_phi > TAU and abs(reversed_g - interaction_phi) < 0.01 * abs(interaction_phi):
        return False
    return True
