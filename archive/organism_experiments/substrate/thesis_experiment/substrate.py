import numpy as np

from material import GRAY_SCOTT_SPOTS


class Substrate:
    def __init__(
        self,
        theta=None,
        G=0.0,
        N=32,
        D_u=0.2,
        D_v=0.1,
        alpha=0.05,
        seed=42,
        T_field=None,
        model="custom",
        F=None,
        k_gs=None,
    ):
        self.G = G
        self.N = N
        self.alpha = alpha
        self.model = model
        rng = np.random.default_rng(seed)

        if model == "gray_scott":
            preset = GRAY_SCOTT_SPOTS
            self.F = F if F is not None else preset["F"]
            self.k_gs = k_gs if k_gs is not None else preset["k"]
            self.D_u = preset["D_u"]
            self.D_v = preset["D_v"]
            self.theta = np.array([self.F, self.k_gs, self.D_u, self.D_v])
            self.u = np.ones((N, N), dtype=np.float64)
            self.v = np.zeros((N, N), dtype=np.float64)
            self.u -= rng.uniform(0.0, 0.02, size=(N, N))
            self.v += rng.uniform(0.0, 0.02, size=(N, N))
        else:
            self.a, self.b, self.c, self.d = theta
            self.theta = np.asarray(theta, dtype=np.float64)
            self.D_u = D_u
            self.D_v = D_v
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

    def _step_custom(self):
        lap_u = self._laplacian(self.u)
        lap_v = self._laplacian(self.v)
        f_uv = self._f(self.u, self.v)
        g_uv = self._g(self.u, self.v)
        self.u = self.u + self.D_u * lap_u - f_uv + self.alpha * self.T
        self.v = self.v + self.D_v * lap_v + g_uv
        self._enforce_boundaries(self.u)
        self._clip()

    def _step_gray_scott(self):
        lap_u = self._laplacian(self.u)
        lap_v = self._laplacian(self.v)
        uv2 = self.u * self.v**2
        self.u = self.u + self.D_u * lap_u - uv2 + self.F * (1.0 - self.u) + self.alpha * self.T
        self.v = self.v + self.D_v * lap_v + uv2 - (self.F + self.k_gs) * self.v
        self._clip()

    def step(self):
        if self.model == "gray_scott":
            self._step_gray_scott()
        else:
            self._step_custom()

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
        return {
            "history": history,
            "attractor_type": attractor_type,
            "u": self.u.copy(),
            "v": self.v.copy(),
        }

    def copy_state(self):
        return self.u.copy(), self.v.copy()

    def load_state(self, u, v):
        self.u = u.copy()
        self.v = v.copy()
