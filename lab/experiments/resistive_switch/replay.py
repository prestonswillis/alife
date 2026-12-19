"""Replays a resistive-medium switch checkpoint with this experiment's own code (code/excitable_ca, commit cd33dcb).

The episode: a configuration warmup from the port beacons, then A (signal) and B (control) run for
route_steps ticks on the resistive medium; P and S read A's channel. Checkpoints saved before the decoder
was scaled ×10 (no decoder_logit_scale in their spec) load with the old scale, 8, as this code does.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from excitable_ca import routing  # code/excitable_ca: this experiment's frozen model and physics

import render

COLORS = {"A": "#34d399", "B": "#b4bcc6", "P": "#fb7185", "S": "#c084fc"}


@dataclass
class Case:
    id: str
    label: str
    inputs: Dict[str, float]
    want: str = ""
    targets: Dict[str, float] = field(default_factory=dict)


def _marker(mid, pos, role, on):
    return {"id": mid, "label": mid, "pos": [int(pos[0]), int(pos[1])], "role": role, "on": bool(on),
            "color": COLORS.get(mid[:1], "#e6edf3")}


def _pos(t) -> Tuple[int, int]:
    return tuple(int(v) for v in t)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# B flips between the two cases (A is always on in the cases this switch trained on). Key only, no button.
CONTROLS = [{"id": "B", "label": "B", "key": "b", "button": False, "title": "Control input B: on diverts A to S"}]
# Episode charts: each series is a key of the frame's meta["series"], recorded every tick.
EPISODE_CHARTS = [
    {"label": "Error", "min": 0, "max": 1.05, "series": [{"key": "err", "label": "err", "color": "#f07178", "fill": True}]},
    {"label": "Channels", "min": -0.05, "max": 1.05, "series": [
        {"key": "A", "label": "A", "color": "#34d399"}, {"key": "B", "label": "B", "color": "#b4bcc6"},
        {"key": "P", "label": "P", "color": "#fb7185"}, {"key": "S", "label": "S", "color": "#c084fc"}]},
]

CASES = [Case("10", "A → P", {"A": 1, "B": 0}, "P", {"P": 1.0, "S": 0.0}),
         Case("11", "A + B → S", {"A": 1, "B": 1}, "S", {"P": 0.0, "S": 1.0})]


class Replay:
    def __init__(self, path: str, dev: Optional[torch.device] = None):
        self.path = path
        self.device = dev or device()
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.model = routing.routing_model_from_blob(blob, device=self.device).to(self.device).eval()
        self.spec = dict(blob.get("spec") or {})
        self.grid = int(self.spec.get("grid") or 64)
        self.ticks = int(self.model.route_steps)
        self.rng = np.random.default_rng(0)
        self.past_end = False
        self.case = None
        self.use_random(7770)
        self.reset(CASES[0].id)

    # -- what this is -----------------------------------------------------------------------------------
    @property
    def info(self) -> Dict[str, Any]:
        m = self.model
        return {"backend": "resistive_switch", "family": "V3 — learned CA switch on a resistive medium",
                "arch": self.spec.get("arch"), "task": "wave switch on a resistive medium", "grid": self.grid,
                "ticks": self.ticks, "warmup": int(getattr(m, "warmup_steps", 0)),
                "threshold": float(m.event_threshold), "cases": [c.__dict__ for c in CASES],
                "layouts": ["random", "fixed"], "layers": ["waves", "port_glow", "conducts", "threshold"],
                "fidelity": "exact", "fidelity_note": "",
                # what the viewer offers for this experiment: its controls and its episode charts
                "controls": CONTROLS, "episode_charts": EPISODE_CHARTS}

    def cases(self) -> List[Case]:
        return CASES

    # -- layout -----------------------------------------------------------------------------------------
    def use_fixed(self) -> None:
        a, b, p = routing.fixed_sites(self.grid)
        self.sites = {"A": _pos(a), "B": _pos(b), "P": _pos(p), "S": _pos(routing.fixed_sink(self.grid))}
        self.layout = "fixed"

    def use_random(self, seed: Optional[int] = None) -> None:
        g = torch.Generator().manual_seed(int(seed if seed is not None else self.rng.integers(1 << 30)))
        kw = {"generator": g}
        if "route_steps" in inspect.signature(routing.sample_layouts).parameters:
            kw["route_steps"] = self.ticks
        pos, port = routing.sample_layouts(1, self.grid, **kw)
        self.sites = {"A": _pos(pos[0, 0]), "B": _pos(pos[0, 1]), "P": _pos(port[0, 0]), "S": _pos(port[0, 1])}
        self.layout = "random"

    def _ports(self):
        s = self.sites
        return torch.tensor([[s["P"], s["S"]]], dtype=torch.long, device=self.device)

    def _inputs(self):
        return torch.tensor([[self.sites["A"], self.sites["B"]]], dtype=torch.long, device=self.device)

    def _bits(self):
        i = self.case.inputs
        return torch.tensor([[float(i["A"]), float(i["B"])]], dtype=torch.float32, device=self.device)

    # -- episode ----------------------------------------------------------------------------------------

    @torch.no_grad()
    def _setup(self):
        """The model's state after its setup phase on this layout (the configuration network building the wires),
        computed once per layout and reused: it depends only on the layout, and repeats exactly, so a restart or a
        change of case starts from the same state without recomputing it."""
        key = (tuple(self._ports().flatten().tolist()), tuple(self._inputs().flatten().tolist()))
        memo = self.__dict__.setdefault("_setups", {})
        if key not in memo:
            st = self.model.init_state(1, self.grid, device=self.device, port_positions=self._ports(),
                                       input_positions=self._inputs())
            if not (isinstance(st, dict) and all(torch.is_tensor(v) for v in st.values())):
                return st  # not a plain set of tensors: don't keep it
            if len(memo) >= 16:
                memo.pop(next(iter(memo)))
            memo[key] = {k: v.clone() for k, v in st.items()}
        return {k: v.clone() for k, v in memo[key].items()}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        if layout == "random":
            self.use_random(seed)
        elif layout == "fixed":
            self.use_fixed()
        want = case if case is not None else (self.case.id if self.case else None)
        self.case = next((c for c in CASES if c.id == want), CASES[0])
        self.state = self._setup()
        kw = {"port_positions": self._ports()} if "port_positions" in inspect.signature(self.model.encode_inputs).parameters else {}
        self.pulse = self.model.encode_inputs(self._bits(), self._inputs(), self.grid, self.device, **kw)
        self.tick = 0
        self.peaks = {k: 0.0 for k in self.case.targets}
        self._verdict = None

    def control(self, cid: str, value=None) -> None:
        if cid == "B":
            want_b = (not self.case.inputs["B"]) if value is None else bool(value)
            self.reset(next(c.id for c in CASES if bool(c.inputs["B"]) == want_b))

    def done(self) -> bool:
        return self.tick >= self.ticks

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not self.past_end:
                return
            self.state = self.model.step_state(self.state, pulse=self.pulse)
            self.tick += 1
            if self.tick <= self.ticks:  # the score is the episode's: peaks stop at its last tick
                a = self.state["u"][0, 0]
                for k in self.peaks:
                    y, x = self.sites[k]
                    win = torch.roll(a, shifts=(1 - y, 1 - x), dims=(0, 1))[:3, :3]
                    self.peaks[k] = max(self.peaks[k], float(win.max()))

    @torch.no_grad()
    def frame(self, layers=None):
        layers = layers or {"waves": True, "port_glow": True}
        st = self.state
        u = st["u"][0].detach().float().cpu().numpy()
        a, b = u[0], (u[1] if u.shape[0] > 1 else None)
        under = None
        if layers.get("conducts") and "g" in st:
            g = st["g"][0].detach().float().cpu().numpy()
            g = g.reshape(-1, *g.shape[-2:]).mean(axis=0)
            under = render.normalize(g, 0.0, float(getattr(self.model, "g_max", g.max())))
        elif layers.get("threshold") and "theta" in st:
            under = render.normalize(st["theta"][0].detach().float().cpu().numpy().reshape(-1, *u.shape[-2:]).mean(axis=0))
        thr = float(self.model.event_threshold)
        now = {k: render.window_peak(a, self.sites[k]) for k in self.case.targets}
        glows = []
        if layers.get("port_glow", True):
            for k, col in (("P", render.GLOW_P), ("S", render.GLOW_S)):
                glows.append((self.sites[k], col, min(1.0, now[k] / max(thr, 1e-6) * 0.5)))
        waves = layers.get("waves", True)
        rgba = render.compose(a=a if waves else None, b=b if waves else None, underlay=under, glows=glows,
                              shape=a.shape)
        markers = [_marker("A", self.sites["A"], "input", self.case.inputs["A"]),
                   _marker("B", self.sites["B"], "input", self.case.inputs["B"])]
        markers += [_marker(k, self.sites[k], "output", self.peaks[k] >= thr) for k in self.case.targets]
        err = max(abs(self.peaks[k] - t) for k, t in self.case.targets.items())
        return rgba, {
            "tick": self.tick, "ticks": self.ticks, "case": self.case.id, "layout": self.layout,
            "markers": markers, "threshold": thr, "err": err,
            "readouts": {k: {"now": now[k], "peak": self.peaks[k], "target": t} for k, t in self.case.targets.items()},
            "inputs": {"A": float(a.max()), "B": float(b.max()) if b is not None else 0.0},
            "score": max(0.0, min(1.0, 1.0 - err)),  # this case's live score in the episode list
            "series": {"err": err, "A": float(a.max()), "B": float(b.max()) if b is not None else 0.0,
                       "P": now["P"], "S": now["S"]},
        }

    @torch.no_grad()
    def outcome(self) -> Optional[Dict[str, Any]]:
        """The model's own decoder on this case and layout (what training evaluation scores)."""
        if self._verdict is None:
            out = self.model(self._bits(), self._inputs(), port_positions=self._ports(), grid_size=self.grid)
            act = out["active"][0].detach().float().cpu().tolist()
            fired = {n: bool(v > 0.5) for n, v in zip(["P", "S"], act)}
            want = {k: bool(v > 0.5) for k, v in self.case.targets.items()}
            self._verdict = {"fired": fired, "correct": all(fired.get(k) == v for k, v in want.items())}
        return self._verdict
