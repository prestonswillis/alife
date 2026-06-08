import numpy as np

from material import GRAY_SCOTT_SPOTS, T_BURN_GRAY_SCOTT, T_MEASURE_GRAY_SCOTT
from metrics import compute_all_metrics
from reward import compute_reward
from substrate import Substrate

DEFAULT_G = 1.0
DEFAULT_KAPPA = 0.05


def structured_T(N, G):
    x = np.arange(N, dtype=np.float64)
    return G * (x / (N - 1))[:, np.newaxis] * np.ones((N, N))


def uniform_T(N, value=0.5):
    return np.full((N, N), value, dtype=np.float64)


def _t_burn(model):
    if model == "gray_scott":
        return T_BURN_GRAY_SCOTT
    return 1000


def _t_measure(model):
    if model == "gray_scott":
        return T_MEASURE_GRAY_SCOTT
    return 2000


def make_substrate(theta, G, kappa, seed, T_field=None, model="gray_scott"):
    if model == "gray_scott":
        return Substrate(
            G=G,
            alpha=kappa,
            seed=seed,
            T_field=T_field,
            model="gray_scott",
        )
    theta = np.asarray(theta, dtype=np.float64)
    return Substrate(theta, G, alpha=kappa, seed=seed, T_field=T_field, model="custom")


def burn_to_ness(theta, seed, model="gray_scott", T_burn=None):
    if T_burn is None:
        T_burn = _t_burn(model)
    sub = make_substrate(theta, G=0.0, kappa=0.0, seed=seed, model=model)
    for _ in range(T_burn):
        sub.step()
    u, v = sub.copy_state()
    return u, v


def evaluate_reloaded(
    theta,
    u0,
    v0,
    G,
    kappa,
    seed,
    T_field=None,
    T_burn=0,
    T_measure=None,
    model="gray_scott",
):
    if T_measure is None:
        T_measure = _t_measure(model)

    def factory():
        return make_substrate(theta, G, kappa, seed, T_field=T_field, model=model)

    sub = make_substrate(theta, G, kappa, seed, T_field=T_field, model=model)
    sub.load_state(u0, v0)
    u_prev = sub.u.copy()
    for _ in range(T_burn):
        sub.step()
        u_prev = sub.u.copy()
    history = np.zeros((T_measure, sub.N, sub.N), dtype=np.float64)
    delta_series = []
    for t in range(T_measure):
        sub.step()
        history[t] = sub.u.copy()
        delta_series.append(np.mean(np.abs(sub.u - u_prev)))
        u_prev = sub.u.copy()
    attractor_type = sub._classify_attractor(np.array(delta_series))
    metrics = compute_all_metrics(history, factory, seed=seed)
    phi = compute_reward(metrics)
    return {
        "Phi": phi,
        "R": phi,
        "metrics": metrics,
        "attractor_type": attractor_type,
        "u_bar": np.mean(history, axis=0),
        "history": history,
        "G": G,
        "kappa": kappa,
        "model": model,
        "material": GRAY_SCOTT_SPOTS if model == "gray_scott" else {"theta": list(np.asarray(theta).tolist())},
    }
