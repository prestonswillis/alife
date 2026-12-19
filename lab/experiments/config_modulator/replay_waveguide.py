"""The Dec 4 waveguide routers and the config + modulator transistor, on their recovered code.

P fires a beacon wave during warm-up; a CA latches it and lays down a guide field (g, theta) that steers
A's and B's pulses on one shared channel. OR router: P should fire if A or B fires. Transistor (6d91): a
modulator CA gates the wires at run time, so P fires iff A fires and B does not.

Code sources (see each snapshot's SNAPSHOT.txt): waveguide_v2 (4873, 0954) and transistor_v4 (6d91)
reproduce their recorded scores exactly. 5572 (task waveguide_or, v1.0) ran before any saved session;
its two-channel warm-up is rebuilt from the v2 code and is approximate.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

import render as paint
from sim_base import snapshot
from sim_base import Case, Marker, Sim

_KEYS = ("hidden_dim", "mlp_dim", "warmup_steps", "route_steps", "pulse_radius", "g_max", "theta_min",
         "theta_max", "default_g", "default_theta", "event_threshold")


def _v1_router(blob):
    """5572: v2's router with a two-channel warm-up observation (beacon wave + P's mark) on V1's medium."""
    R = snapshot("waveguide_v2", "excitable_ca.routing")
    M = snapshot("v1_xor", "excitable_ca.model")
    Me = snapshot("v1_xor", "excitable_ca.media")

    class V1Router(R.WaveguideRouter):
        def __init__(self, sp):
            super().__init__(**{k: sp[k] for k in _KEYS}, use_checkpoint=False)
            self.media = Me.ExcitableMediaSimulator()
            self.hidden_ca = M.HiddenCA(n_in=2, hidden_dim=sp["hidden_dim"], mlp_dim=sp["mlp_dim"], residual_scale=0.5)
            self._mark = None

        def _beacon_step(self, h, u_p, r_p, pulse_p):
            B, _, H, W = u_p.shape
            g_iso = u_p.new_full((B, 1, 4, H, W), self.default_g)
            th_iso = u_p.new_full((B, 1, H, W), self.default_theta)
            u_n, r_n = self.media.step_input(u_p, r_p, g_iso, th_iso, pulse=pulse_p)
            h_prop = self.hidden_ca(h, torch.cat([u_n, self._mark], 1))
            u_local = F.max_pool2d(F.pad(u_n, (1, 1, 1, 1), mode="circular"), 3, 1)
            return h + u_local * (h_prop - h), u_n, r_n

    m = V1Router(blob["spec"])
    m.load_state_dict(blob["state_dict"], strict=False)
    return R, m


class WaveguideSim(Sim):
    backend = "waveguide"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        self.family = family
        spec = blob["spec"]
        self.approx = spec.get("task") == "waveguide_or"
        if spec.get("arch") == "config_modulator_v4":
            self.R = snapshot("transistor_v4", "excitable_ca.routing")
            self.model = self.R.routing_model_from_blob(blob, device=torch.device("cpu"))
            self.transistor = True
        else:
            self.transistor = False
            if self.approx:
                self.R, self.model = _v1_router(blob)
            else:
                self.R = snapshot("waveguide_v2", "excitable_ca.routing")
                self.model = self.R.WaveguideRouter(**{k: spec[k] for k in _KEYS}, use_checkpoint=False)
                self.model.load_state_dict(blob["state_dict"], strict=False)
        self.model.eval()
        self.grid = 64
        self.ticks = int(spec["route_steps"])
        want = (lambda a, b: a and not b) if self.transistor else (lambda a, b: a or b)
        label = {(1, 0): "A", (0, 1): "B", (1, 1): "A + B", (0, 0): "nothing"}
        self._cases = []
        for a, b in ((1, 0), (1, 1), (0, 1), (0, 0)):
            fire = bool(want(a, b))
            self._cases.append(Case(f"{a}{b}", f"{label[(a, b)]} → {'P fires' if fire else 'P quiet'}",
                                    {"A": float(a), "B": float(b)}, "P" if fire else "—", {"P": 1.0 if fire else 0.0}))
        self.layout = "fixed"
        self.reset(self._cases[0].id)

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family,
                "arch": "config CA + modulator gate" if self.transistor else "beacon-latched waveguide CA",
                "task": "wave transistor (P iff A and not B)" if self.transistor else "OR router (P if A or B)",
                "grid": self.grid, "ticks": self.ticks, "warmup": int(self.blob["spec"]["warmup_steps"]),
                "threshold": 0.5, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"],
                "layers": ["waves", "port_glow", "threshold", "conducts"],
                "fidelity": "approximate" if self.approx else "exact",
                "fidelity_note": "5572 trained before any saved session; its two-channel warm-up is rebuilt from the "
                                 "next version's code. Accuracy and coverage match its record; latency is ~1 tick off."
                                 if self.approx else ""}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        if layout:
            self.layout = layout
        H = self.grid
        if self.layout == "random":
            gen = int(seed if seed is not None else np.random.randint(1 << 30))
            _, _, pos, port = self.R.sample_routing_batch(1, H, seed=gen, device=torch.device("cpu"))
            a, b, p = tuple(pos[0, 0].tolist()), tuple(pos[0, 1].tolist()), tuple(port[0].view(-1)[:2].tolist())
        else:
            a, b, p = self.R.fixed_sites(H)
        self.sites = {"A": tuple(a), "B": tuple(b), "P": tuple(p)}
        port = torch.tensor([p], dtype=torch.long)
        if hasattr(self.model, "_mark"):
            self.model._mark = self.model._encode_port_pulse(port, (H, H), torch.device("cpu"))
        self.state = self.model.init_state(1, H, torch.device("cpu"), port_positions=port)
        bits = torch.tensor([[self.case.inputs["A"], self.case.inputs["B"]]], dtype=torch.float32)
        self.pulse0 = self.model.encode_shared_pulse(bits, torch.tensor([[a, b]]), (H, H), torch.device("cpu"))
        self.tick, self.peak = 0, 0.0

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            self.state = self.model.step_state(self.state, self.pulse0 if self.tick == 0 else None)
            self.tick += 1
            self.peak = max(self.peak, self._now())

    def _now(self) -> float:
        return float(paint.window_peak(self.state["u"][0, 0].float().numpy(), self.sites["P"]))

    def frame(self, layers=None):
        layers = layers or {"waves": True}
        u = self.state["u"][0, 0].float().numpy()
        under = None
        if layers.get("conducts"):
            under = paint.normalize(self.state["g"][0, 0].mean(0).float().numpy(), 0.0, float(self.model.g_max))
        elif layers.get("threshold"):
            under = paint.normalize(self.state["theta"][0, 0].float().numpy())
        now = self._now()
        glows = [(self.sites["P"], paint.GLOW_P, min(1.0, now))] if layers.get("port_glow", True) and now > 0.05 else []
        rgba = paint.compose(a=u if layers.get("waves", True) else None, underlay=under, glows=glows, shape=u.shape)
        tgt = self.case.targets["P"]
        markers = [Marker("A", self.sites["A"], "input", self.case.inputs["A"] > 0),
                   Marker("B", self.sites["B"], "input", self.case.inputs["B"] > 0),
                   Marker("P", self.sites["P"], "output", self.peak >= 0.5)]
        return rgba, {"tick": self.tick, "ticks": self.ticks, "case": self.case.id, "layout": self.layout,
                      "markers": [m.to_json() for m in markers], "threshold": 0.5,
                      "err": abs(float(self.peak >= 0.5) - tgt),
                      "readouts": {"P": {"now": now, "peak": self.peak, "target": tgt}},
                      "inputs": {"A": float(self.pulse0.max()) if self.case.inputs["A"] else 0.0,
                                 "B": float(self.pulse0.max()) if self.case.inputs["B"] else 0.0}}

    def outcome(self):
        if not self.done():
            return None
        return {"peak": self.peak, "correct": (self.peak >= 0.5) == (self.case.targets["P"] > 0.5)}


def make(path, blob, dev, family):
    return WaveguideSim(path, blob, dev, family)
