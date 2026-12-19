"""Wave-switch routers, V2 (v13) through V3 (v14-v18): one adapter over every snapshot's WaveguideRouter.

All of them share the episode shape: a configuration warmup from port beacons, then A (signal) and
B (control) run for route_steps ticks; P and S read A's channel. What differs (the medium, the CAs,
how pulses are injected) stays inside each snapshot's own code: the adapter only calls its public
init_state / encode_inputs / step_state / forward.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import render as paint
from sim_base import COLORS, Case, Marker, Sim


def _pos(t) -> Tuple[int, int]:
    return tuple(int(v) for v in t)


class RouterSim(Sim):
    backend = "router"

    def __init__(self, path, blob, device, *, module, family: str, model=None, cases: str = "active"):
        super().__init__(path, blob, device)
        self.mod = module
        self.family = family
        self.model = (model if model is not None else module.routing_model_from_blob(blob, device=device)).to(device).eval()
        self.spec = dict(blob.get("spec") or {})
        self.grid = int(self.spec.get("grid") or 64)
        # V2 (v13) fires A/B once at tick 0 with P/S marker pulses; V3 holds a standing pulse every tick.
        src = inspect.getsource(type(self.model).forward)
        self.one_shot = "pulse0 if t == 0" in src
        self.has_sink = "S" in (self.spec.get("beacons") or self.spec.get("channels") or ["S"])
        # The XOR variant (842394a) adds a second control C: A goes to S iff B xor C.
        self.task = str(self.spec.get("task") or "transistor")
        self.names = ("A", "B", "C") if self.task == "xor" else ("A", "B")
        if self.task == "xor":
            self.has_sink = True
        self._cases = self._make_cases(cases)
        self.rng = np.random.default_rng(0)
        self.use_fixed()
        self.reset(self._cases[0].id)

    # -- metadata ---------------------------------------------------------------------------
    def _make_cases(self, which: str) -> List[Case]:
        if self.task == "xor":  # A always on; the controls pick the exit
            out = []
            for b, cc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                d = b ^ cc
                out.append(Case(f"1{b}{cc}", f"B={b}, C={cc}: A → {'S' if d else 'P'}", {"A": 1, "B": b, "C": cc},
                                "S" if d else "P", {"P": float(not d), "S": float(d)}))
            return out

        def c(a, b):
            want = ("P" if a and not b else "S" if a and b and self.has_sink else "")
            tg = {"P": float(a and not b)}
            if self.has_sink:
                tg["S"] = float(a and b)
            lab = {"10": "A → P", "11": "A + B → S" if self.has_sink else "A + B → nothing",
                   "01": "B only → nothing", "00": "nothing"}[f"{a}{b}"]
            return Case(f"{a}{b}", lab, {"A": a, "B": b}, want, tg)
        base = [c(1, 0), c(1, 1)]
        return base + [c(0, 1), c(0, 0)] if which == "all" else base

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict[str, Any]:
        m = self.model
        return {
            "backend": self.backend, "family": self.family, "arch": self.spec.get("arch") or "waveguide router",
            "task": "wave XOR switch" if self.task == "xor" else "wave switch", "grid": self.grid, "ticks": int(m.route_steps),
            "warmup": int(getattr(m, "warmup_steps", 0)), "threshold": float(m.event_threshold),
            "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"],
            "layers": ["waves", "port_glow", "conducts", "threshold"],
        }

    # -- layout -----------------------------------------------------------------------------
    def use_fixed(self) -> None:
        a, b, p = self.mod.fixed_sites(self.grid)
        self.sites = {"A": _pos(a), "B": _pos(b), "P": _pos(p)}
        if self.task == "xor":
            self.sites["C"] = _pos(self.mod.fixed_inputs(self.grid, task="xor")[2])
        if self.has_sink and hasattr(self.mod, "fixed_sink"):
            self.sites["S"] = _pos(self.mod.fixed_sink(self.grid))
        self.layout = "fixed"

    def use_random(self, seed: Optional[int] = None) -> None:
        g = torch.Generator().manual_seed(int(seed if seed is not None else self.rng.integers(1 << 30)))
        kw = {"generator": g}
        if "route_steps" in inspect.signature(self.mod.sample_layouts).parameters:
            kw["route_steps"] = int(self.model.route_steps)
        if self.task == "xor":
            kw["task"] = "xor"
        pos, port = self.mod.sample_layouts(1, self.grid, **kw)
        self.sites = {"A": _pos(pos[0, 0]), "B": _pos(pos[0, 1]), "P": _pos(port[0, 0])}
        if self.task == "xor":
            self.sites["C"] = _pos(pos[0, 2])
        if self.has_sink and port.shape[1] > 1:
            self.sites["S"] = _pos(port[0, 1])
        self.layout = "random"

    def _ports(self) -> torch.Tensor:
        s = self.sites
        return torch.tensor([[s["P"], s.get("S", s["P"])]], dtype=torch.long, device=self.device)

    def _inputs(self) -> torch.Tensor:
        return torch.tensor([[self.sites[k] for k in self.names]], dtype=torch.long, device=self.device)

    def _bits(self) -> torch.Tensor:
        i = self.case.inputs
        return torch.tensor([[float(i[k]) for k in self.names]], dtype=torch.float32, device=self.device)

    # -- episode ----------------------------------------------------------------------------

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
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        self.state = self._setup()
        kw = {"port_positions": self._ports()} if "port_positions" in inspect.signature(self.model.encode_inputs).parameters else {}
        self.pulse = self.model.encode_inputs(self._bits(), self._inputs(), self.grid, self.device, **kw)
        self.tick = 0
        self.peaks = {k: 0.0 for k in self.case.targets}
        self._verdict = None

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            pulse = self.pulse if (self.tick == 0 or not self.one_shot) else torch.zeros_like(self.pulse)
            self.state = self.model.step_state(self.state, pulse=pulse)
            self.tick += 1
            a = self.state["u"][0, 0]
            for k in (self.peaks if self.tick <= int(self.model.route_steps) else ()):  # the score stays the episode's
                y, x = self.sites[k]
                win = torch.roll(a, shifts=(1 - y, 1 - x), dims=(0, 1))[:3, :3]
                self.peaks[k] = max(self.peaks[k], float(win.max()))

    def frame(self, layers=None):
        layers = layers or {"waves": True, "port_glow": True}
        st = self.state
        u = st["u"][0].detach().float().cpu().numpy()
        a, b = u[0], (u[1] if u.shape[0] > 1 else None)
        under = None
        if layers.get("conducts") and "g" in st:
            g = st["g"][0].detach().float().cpu().numpy()
            g = g.reshape(-1, *g.shape[-2:]).mean(axis=0)
            under = paint.normalize(g, 0.0, float(getattr(self.model, "g_max", g.max())))
        elif layers.get("threshold") and "theta" in st:
            under = paint.normalize(st["theta"][0].detach().float().cpu().numpy().reshape(-1, *u.shape[-2:]).mean(axis=0))
        glows = []
        thr = float(self.model.event_threshold)
        now = {k: paint.window_peak(a, self.sites[k]) for k in self.case.targets}
        if layers.get("port_glow", True):
            for k, col in (("P", paint.GLOW_P), ("S", paint.GLOW_S)):
                if k in now:
                    glows.append((self.sites[k], col, min(1.0, now[k] / max(thr, 1e-6) * 0.5)))
        rgba = paint.compose(a=a if layers.get("waves", True) else None, b=b if layers.get("waves", True) else None,
                             underlay=under, glows=glows, shape=a.shape)
        markers = [Marker("A", self.sites["A"], "input", bool(self.case.inputs["A"])),
                   Marker("B", self.sites["B"], "input", bool(self.case.inputs["B"]))]
        if "C" in self.sites:
            markers.append(Marker("C", self.sites["C"], "input", bool(self.case.inputs["C"])))
        for k in self.case.targets:
            markers.append(Marker(k, self.sites[k], "output", self.peaks[k] >= thr))
        err = max(abs(self.peaks[k] - t) for k, t in self.case.targets.items()) if self.case.targets else None
        return rgba, {
            "tick": self.tick, "ticks": int(self.model.route_steps), "case": self.case.id, "layout": self.layout,
            "markers": [m.to_json() for m in markers], "threshold": thr, "err": err,
            "readouts": {k: {"now": now[k], "peak": self.peaks[k], "target": t} for k, t in self.case.targets.items()},
            "inputs": {"A": a.max().item() if hasattr(a.max(), "item") else float(a.max()),
                       "B": float(b.max()) if b is not None else 0.0},
        }

    @torch.no_grad()
    def outcome(self) -> Optional[Dict[str, Any]]:
        """The model's own decoder on this case and layout (exactly what training evaluation scores)."""
        if self._verdict is None:
            out = self.model(self._bits(), self._inputs(), port_positions=self._ports(), grid_size=self.grid)
            act = out["active"][0].detach().float().cpu().tolist()
            names = ["P", "S"][: len(act)]
            fired = {n: bool(v > 0.5) for n, v in zip(names, act)}
            want = {k: bool(v > 0.5) for k, v in self.case.targets.items()}
            self._verdict = {"fired": fired, "correct": all(fired.get(k) == v for k, v in want.items())}
        return self._verdict
