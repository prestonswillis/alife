import numpy as np

K_BINS = 8
INTERIOR_START = 4
N_SURROGATES = 20
AIS_HISTORY = 3


def _interior_slice(N):
    end = N - 3
    return slice(INTERIOR_START, end), slice(INTERIOR_START, end)


def _discretize(values, edges):
    return np.digitize(values, edges[1:-1])


def _bin_edges(history_interior):
    flat = history_interior.ravel()
    u_min = float(np.min(flat))
    u_max = float(np.max(flat))
    if u_max == u_min:
        u_max = u_min + 1e-6
    return np.linspace(u_min, u_max, K_BINS + 1)


def _joint_hist3(a, b, c, edges):
    ha = _discretize(a, edges)
    hb = _discretize(b, edges)
    hc = _discretize(c, edges)
    idx = ha * K_BINS * K_BINS + hb * K_BINS + hc
    joint = np.bincount(idx, minlength=K_BINS**3).astype(np.float64)
    joint = joint.reshape(K_BINS, K_BINS, K_BINS)
    total = joint.sum()
    if total > 0:
        joint /= total
    return joint


def _joint_hist2(a, b, edges):
    ha = _discretize(a, edges)
    hb = _discretize(b, edges)
    idx = ha * K_BINS + hb
    joint = np.bincount(idx, minlength=K_BINS**2).astype(np.float64)
    joint = joint.reshape(K_BINS, K_BINS)
    total = joint.sum()
    if total > 0:
        joint /= total
    return joint


def _te_from_joint(joint3, joint2_ab):
    te = 0.0
    p_b = joint2_ab.sum(axis=0)
    for a in range(K_BINS):
        for b in range(K_BINS):
            for c in range(K_BINS):
                p_abc = joint3[a, b, c]
                if p_abc <= 0:
                    continue
                p_ab = joint2_ab[a, b]
                p_bc = joint3[:, b, c].sum()
                p_b_val = p_b[b]
                if p_ab > 0 and p_bc > 0 and p_b_val > 0:
                    te += p_abc * np.log2((p_abc / p_ab) / (p_bc / p_b_val))
    return te


def _te_from_series(x_i, x_j, edges):
    joint3 = _joint_hist3(x_j[1:], x_j[:-1], x_i[:-1], edges)
    joint2 = _joint_hist2(x_j[1:], x_j[:-1], edges)
    return _te_from_joint(joint3, joint2)


def _ais_cell(x, edges):
    l = AIS_HISTORY
    n = len(x)
    if n <= l + 1:
        return 0.0
    samples_next = x[l + 1 :]
    hist_bins = np.zeros((len(samples_next), l), dtype=np.int64)
    for k in range(l):
        hist_bins[:, k] = _discretize(x[l - k : n - 1 - k], edges)[: len(samples_next)]
    multipliers = K_BINS ** np.arange(l - 1, -1, -1, dtype=np.int64)
    state_idx = (hist_bins * multipliers).sum(axis=1)
    next_bins = _discretize(samples_next, edges)
    n_states = int(state_idx.max()) + 1 if len(state_idx) > 0 else 0
    if n_states == 0:
        return 0.0
    idx = next_bins * n_states + state_idx
    joint = np.bincount(idx, minlength=K_BINS * n_states).astype(np.float64)
    joint = joint.reshape(K_BINS, n_states)
    total = joint.sum()
    if total > 0:
        joint /= total
    p_next = joint.sum(axis=1)
    ais = 0.0
    for a in range(K_BINS):
        for s in range(n_states):
            p_as = joint[a, s]
            if p_as <= 0:
                continue
            p_s = joint[:, s].sum()
            p_a = p_next[a]
            if p_s > 0 and p_a > 0:
                ais += p_as * np.log2((p_as / p_s) / p_a)
    return ais


def _entropy_from_probs(p):
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def _shuffle_surrogate_mean(fn, rng, *args):
    values = []
    for _ in range(N_SURROGATES):
        shuffled = [rng.permutation(a) if isinstance(a, np.ndarray) else a for a in args]
        values.append(fn(*shuffled))
    return float(np.mean(values))


def compute_te(history, seed=42):
    N = history.shape[1]
    sl_x, sl_y = _interior_slice(N)
    interior = history[:, sl_x, sl_y]
    edges = _bin_edges(interior)
    rng = np.random.default_rng(seed)
    te_values = []
    h, w = interior.shape[1], interior.shape[2]
    for i in range(h):
        for j in range(w):
            if i + 1 < h:
                x_i = interior[:, i, j]
                x_j = interior[:, i + 1, j]
                te = _te_from_series(x_i, x_j, edges)
                surr = _shuffle_surrogate_mean(
                    lambda a, b: _te_from_series(a, b, edges), rng, x_i.copy(), x_j.copy()
                )
                te_values.append(te - surr)
            if j + 1 < w:
                x_i = interior[:, i, j]
                x_j = interior[:, i, j + 1]
                te = _te_from_series(x_i, x_j, edges)
                surr = _shuffle_surrogate_mean(
                    lambda a, b: _te_from_series(a, b, edges), rng, x_i.copy(), x_j.copy()
                )
                te_values.append(te - surr)
    if len(te_values) == 0:
        return 0.0
    return float(np.mean(te_values))


def compute_ais(history, seed=42):
    N = history.shape[1]
    sl_x, sl_y = _interior_slice(N)
    interior = history[:, sl_x, sl_y]
    edges = _bin_edges(interior)
    rng = np.random.default_rng(seed)
    ais_values = []
    for i in range(interior.shape[1]):
        for j in range(interior.shape[2]):
            x = interior[:, i, j]
            ais = _ais_cell(x, edges)
            surr = _shuffle_surrogate_mean(lambda a: _ais_cell(a, edges), rng, x.copy())
            ais_values.append(ais - surr)
    return float(np.mean(ais_values))


def compute_lambda(substrate_factory, seed=42):
    rng = np.random.default_rng(seed)
    sub = substrate_factory()
    for _ in range(1000):
        sub.step()
    u0, v0 = sub.copy_state()
    sl_x, sl_y = _interior_slice(sub.N)
    interior_x = int(rng.integers(sl_x.start, sl_x.stop))
    interior_y = int(rng.integers(sl_y.start, sl_y.stop))

    sub_u = substrate_factory()
    sub_u.load_state(u0, v0)
    sub_p = substrate_factory()
    sub_p.load_state(u0, v0)
    sub_p.u[interior_x, interior_y] += 1e-6

    T_lambda = 200
    log_ratios = []
    delta_prev = None
    for _ in range(T_lambda):
        sub_u.step()
        sub_p.step()
        delta = np.sum(np.abs(sub_p.u - sub_u.u))
        if delta_prev is not None and delta_prev > 0 and delta > 0:
            log_ratios.append(np.log2(delta / delta_prev))
        delta_prev = delta
    if len(log_ratios) == 0:
        return 0.0
    return float(np.mean(log_ratios))


def compute_sc(history):
    N = history.shape[1]
    sl_x, sl_y = _interior_slice(N)
    interior = history[:, sl_x, sl_y]
    u_bar = np.mean(interior, axis=0)
    edges = _bin_edges(interior)
    flat = u_bar.ravel()
    disc = _discretize(flat, edges)
    counts = np.bincount(disc, minlength=K_BINS)[:K_BINS].astype(np.float64)
    total = counts.sum()
    if total > 0:
        counts = counts / total
    h = _entropy_from_probs(counts)
    h_max = np.log2(K_BINS)
    sc = h / h_max
    if sc < 0.2 or sc > 0.95:
        return sc, 0.0
    return sc, sc


def compute_all_metrics(history, substrate_factory, seed=42):
    te = compute_te(history, seed=seed)
    ais = compute_ais(history, seed=seed + 1)
    lam = compute_lambda(substrate_factory, seed=seed + 2)
    sc, sc_contrib = compute_sc(history)
    return {
        "TE": te,
        "AIS": ais,
        "lambda": lam,
        "SC": sc,
        "SC_contrib": sc_contrib,
    }
