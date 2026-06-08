import numpy as np


class Substrate:
    def __init__(self, theta, G, N=32, D_u=0.2, D_v=0.1, alpha=0.05, seed=42, T_field=None):
        self.a, self.b, self.c, self.d = theta
        self.G = G
        self.N = N
        self.D_u = D_u
        self.D_v = D_v
        self.alpha = alpha
        rng = np.random.default_rng(seed)
        self.u = rng.uniform(0.0, 0.1, size=(N, N))
        self.v = rng.uniform(0.0, 0.1, size=(N, N))
        if T_field is not None:
            self.T = T_field
        else:
            x = np.arange(N, dtype=np.float64)
            self.T = G * (x / (N - 1))[:, np.newaxis] * np.ones((N, N))

    def _laplacian(self, field):
        up = np.roll(field, -1, axis=0)
        down = np.roll(field, 1, axis=0)
        left = np.roll(field, 1, axis=1)
        right = np.roll(field, -1, axis=1)
        return up + down + left + right - 4.0 * field

    def _f(self, u, v):
        return -u + self.a * u * v**2 + self.c * (u - u**3)

    def _g(self, u, v):
        return -self.b * v + self.d * u * v**2

    def _enforce_boundaries(self, u):
        u[0, :] = 1.0
        u[-1, :] = 0.0

    def _clip(self):
        self.u = np.clip(self.u, -10.0, 10.0)
        self.v = np.clip(self.v, -10.0, 10.0)

    def step(self):
        lap_u = self._laplacian(self.u)
        lap_v = self._laplacian(self.v)
        f_uv = self._f(self.u, self.v)
        g_uv = self._g(self.u, self.v)
        self.u = self.u + self.D_u * lap_u - f_uv + self.alpha * self.T
        self.v = self.v + self.D_v * lap_v + g_uv
        self._enforce_boundaries(self.u)
        self._clip()

    def _delta(self, u_prev, u_curr):
        return np.mean(np.abs(u_curr - u_prev))

    def _classify_attractor(self, delta_series):
        if len(delta_series) < 100:
            return "aperiodic"
        consecutive = 0
        for d in delta_series:
            if d < 1e-4:
                consecutive += 1
                if consecutive >= 100:
                    return "fixed_point"
            else:
                consecutive = 0
        centered = delta_series - np.mean(delta_series)
        if np.std(centered) < 1e-12:
            return "aperiodic"
        acf = np.correlate(centered, centered, mode="full")
        acf = acf[len(acf) // 2 :]
        acf = acf / acf[0]
        if len(acf) > 1:
            peak_lag = int(np.argmax(acf[1:20]) + 1) if len(acf) > 1 else 0
            if 1 <= peak_lag <= 20 and acf[peak_lag] > 0.3:
                return "periodic"
        return "aperiodic"

    def run(self, T_burn=1000, T_measure=2000):
        u_prev = self.u.copy()
        for _ in range(T_burn):
            self.step()
            u_prev = self.u.copy()
        history = np.zeros((T_measure, self.N, self.N), dtype=np.float64)
        delta_series = []
        for t in range(T_measure):
            self.step()
            history[t] = self.u.copy()
            delta_series.append(self._delta(u_prev, self.u))
            u_prev = self.u.copy()
        attractor_type = self._classify_attractor(np.array(delta_series))
        return {"history": history, "attractor_type": attractor_type, "u": self.u.copy(), "v": self.v.copy()}

    def run_steps(self, n_steps, record_delta=False):
        delta_series = []
        u_prev = self.u.copy()
        for _ in range(n_steps):
            self.step()
            if record_delta:
                delta_series.append(self._delta(u_prev, self.u))
            u_prev = self.u.copy()
        return np.array(delta_series) if record_delta else None

    def copy_state(self):
        return self.u.copy(), self.v.copy()

    def load_state(self, u, v):
        self.u = u.copy()
        self.v = v.copy()
