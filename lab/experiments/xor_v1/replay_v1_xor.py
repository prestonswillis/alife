"""V1.0 (c911c2d): a hidden CA reads A's and B's waves on a fixed excitable medium and drives an output
excitation Y over the whole grid; Y is read at a port P. Task: Y = A XOR B. Layouts are random."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

import render as paint
from sim_base import snapshot
from sim_base import Case, Marker, Sim

_XOR = [("10", 1, 0), ("01", 0, 1), ("11", 1, 1), ("00", 0, 0)]


class XorSim(Sim):
    backend = "v1_xor"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        self.family = family
        self.tr = snapshot("v1_xor", "excitable_ca.training")
        self.media = snapshot("v1_xor", "excitable_ca.media")
        self.model = self.tr.model_from_blob(blob, device=device).to(device).eval()
        self.grid = 64
        self._cases = [Case(cid, f"{'A' if a else ''}{' + ' if a and b else ''}{'B' if b else ''}{' → ' if a or b else ''}"
                            f"{'Y' if a ^ b else 'Y quiet'}" if (a or b) else "nothing → Y quiet",
                            {"A": a, "B": b}, "Y" if a ^ b else "", {"Y": float(a ^ b)}) for cid, a, b in _XOR]
        self.layout_seed = self.tr.HELDOUT_SEED
        self.reset("10", layout="fixed")

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict[str, Any]:
        return {"backend": self.backend, "family": self.family, "arch": "learned CA + excitable media (V1.0)",
                "task": "XOR", "grid": self.grid, "ticks": int(self.model.unroll_steps), "warmup": 0,
                "threshold": float(self.model.event_threshold), "cases": [c.__dict__ for c in self._cases],
                "layouts": ["fixed", "random"], "layers": ["waves", "port_glow"]}

    def _layout(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        pos = self.media.InputEncoder.sample_positions(1, 2, self.grid, generator=gen)
        port = self.media.InputEncoder.sample_positions(1, 1, self.grid, generator=gen)[:, 0, :]
        self.sites = {"A": tuple(int(v) for v in pos[0, 0]), "B": tuple(int(v) for v in pos[0, 1]),
                      "Y": tuple(int(v) for v in port[0])}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        if layout == "random":
            self.layout, self.layout_seed = "random", int(seed if seed is not None else np.random.randint(1 << 30))
        elif layout == "fixed":
            self.layout, self.layout_seed = "fixed", self.tr.HELDOUT_SEED
        self._layout(self.layout_seed)
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        i = self.case.inputs
        self.bits = torch.tensor([[float(i["A"]), float(i["B"])]], device=self.device)
        self.pos = torch.tensor([[self.sites["A"], self.sites["B"]]], dtype=torch.long, device=self.device)
        self.pulse = self.media.InputEncoder(self.model.pulse_radius).encode_batch(self.bits, self.pos, self.grid).to(self.device)
        self.state = self.model.init_state(1, self.grid, device=self.device)
        self.tick = 0
        self.peak = 0.0
        self._verdict = None

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        T = int(self.model.unroll_steps)
        t0 = min(T - 1, int(round(self.model.eval_start_frac * T)))
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            pulse = self.pulse if self.tick == 0 else torch.zeros_like(self.pulse)
            self.state, _ = self.model.step_state(self.state, pulse=pulse)
            if self.tick >= t0:  # the decoder reads Y only in its evaluation window
                y = self.state["u_out"][0, 0].float().cpu().numpy()
                self.peak = max(self.peak, paint.window_peak(y, self.sites["Y"]))
            self.tick += 1

    def frame(self, layers=None):
        layers = layers or {"waves": True, "port_glow": True}
        st = self.state
        u = st["u_in"][0].float().cpu().numpy()
        y = st["u_out"][0, 0].float().cpu().numpy()
        wave = layers.get("waves", True)
        rgba = paint.compose(a=u[0] if wave else None, b=u[1] if wave else None,
                             extra=[(y * 0.8, paint.GLOW_P)] if wave else [], shape=y.shape)
        thr = float(self.model.event_threshold)
        now = paint.window_peak(y, self.sites["Y"])
        markers = [Marker("A", self.sites["A"], "input", bool(self.case.inputs["A"])),
                   Marker("B", self.sites["B"], "input", bool(self.case.inputs["B"])),
                   Marker("Y", self.sites["Y"], "output", self.peak >= thr)]
        tgt = self.case.targets["Y"]
        return rgba, {"tick": self.tick, "ticks": int(self.model.unroll_steps), "case": self.case.id,
                      "layout": self.layout, "markers": [m.to_json() for m in markers], "threshold": thr,
                      "err": abs(self.peak - tgt), "readouts": {"Y": {"now": now, "peak": self.peak, "target": tgt}},
                      "inputs": {"A": float(u[0].max()), "B": float(u[1].max())}}

    @torch.no_grad()
    def outcome(self):
        if self._verdict is None:
            port = torch.tensor([self.sites["Y"]], dtype=torch.long, device=self.device)
            out = self.model(self.bits, self.pos, port_positions=port, grid_size=self.grid)
            fired = bool(out["active"][0, 0] > 0.5)
            self._verdict = {"fired": {"Y": fired}, "correct": fired == bool(self.case.targets["Y"] > 0.5)}
        return self._verdict


def make(path, blob, dev, family):
    return XorSim(path, blob, dev, family)
