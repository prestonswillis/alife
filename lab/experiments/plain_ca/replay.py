"""How a checkpoint of this experiment plays: the switch's task on a plain neural CA, with no medium.

reset() runs the setup phase (the setup CA reading the P, A, B, S sites for 128 ticks); tick 0 is the start
of the run, where the run CA takes over and A's and B's pulses arrive. The frame is the run CA's hidden
channel 0 as P and S read it (Q), or how far each cell's hidden state has moved since the run began (H)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Marker, Sim, device

from excitable_ca.routing import routing_model_from_blob, sample_routing_batch

CASE_DEFS = [("10", "A only: P fires", {"A": 1.0, "B": 0.0}, "P"), ("11", "A and B: S fires", {"A": 1.0, "B": 1.0}, "S")]


class PlainCASim(Sim):
    backend = "plain_ca"

    def __init__(self, path, blob, dev, family):
        super().__init__(path, blob, dev)
        self.family = family
        self.dev = torch.device("cpu")
        self.model = routing_model_from_blob(blob, device=self.dev)
        self.model.eval()
        self.size, self.ticks_n = 64, int(self.model.route_steps)
        self.thr = float(self.model.event_threshold)
        self._cases = [Case(i, label, inp, want) for i, label, inp, want in CASE_DEFS]
        self._setups: Dict = {}
        self.layout = "fixed"
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "plain neural CA, no medium",
                "task": "P fires iff A and not B; S fires iff A and B", "grid": self.size, "ticks": self.ticks_n,
                "warmup": int(self.model.warmup_steps), "threshold": self.thr,
                "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"],
                "layers": ["activity"],  # the readout shows unless H swaps it for the hidden state
                "layer_defs": [{"key": "activity", "hotkey": "h", "label": "H", "title": "Hidden state: how far each cell has moved since the run began (off: the readout, channel 0)"}],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 0 if self.layout == "fixed" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        key = (self.layout, s)
        if key not in self._setups:
            bits, tgt, pos, port = sample_routing_batch(2, self.size, seed=s, layout=self.layout, cases="active")
            h0 = self.model.setup(pos[:1], port[:1], (self.size, self.size), self.dev)
            self._setups[key] = (bits, tgt, pos[0], port[0], h0)
            while len(self._setups) > 16:
                self._setups.pop(next(iter(self._setups)))
        bits, tgt, self.pos, self.port, h0 = self._setups[key]
        j = [c.id for c in self._cases].index(self.case.id)
        self.bits, self.target = bits[j:j + 1], tgt[j]
        self.inp = self.model.encode_inputs(self.bits, self.pos.unsqueeze(0), (self.size, self.size), self.dev)
        self.h0 = h0
        self.h = h0.clone()
        self.tick = 0
        self.peak = np.zeros(2)

    def _ports_now(self):
        r = self.model.readout(self.h)[0, 0].numpy()
        return r, [paint.window_peak(r, tuple(int(v) for v in self.port[k])) for k in range(2)]

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.h = self.model.ca(self.h, self.inp)
            self.tick += 1
            if self.tick <= self.ticks_n:
                self.peak = np.maximum(self.peak, self._ports_now()[1])

    def frame(self, layers=None):
        layers = layers or {"waves": True}
        r, now = self._ports_now()
        if layers.get("activity"):
            moved = (self.h - self.h0)[0].abs().mean(0).numpy()
            img = paint.compose(underlay=paint.normalize(moved, 0.0, max(1e-3, float(moved.max()))), underlay_strength=1.0, shape=r.shape)
        else:
            img = paint.compose(underlay=paint.normalize(r, 0.0, 2 * self.thr), underlay_strength=1.0, shape=r.shape)
        a_on, b_on = (bool(self.bits[0, i] > 0.5) for i in range(2))
        (ay, ax), (by, bx) = (tuple(int(v) for v in self.pos[i]) for i in range(2))
        (py, px), (sy, sx) = (tuple(int(v) for v in self.port[i]) for i in range(2))
        return img, {"tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout,
                     "markers": [Marker("A", (ay, ax), "input", a_on).to_json(), Marker("B", (by, bx), "input", b_on).to_json(),
                                 Marker("P", (py, px), "output", now[0] >= self.thr).to_json(),
                                 Marker("S", (sy, sx), "output", now[1] >= self.thr).to_json()],
                     "threshold": self.thr,
                     # as in the switch: the largest gap between an output's peak so far and its target (1 / 0)
                     "err": float(max(abs(self.peak[k] - float(self.target[k])) for k in range(2))),
                     "readouts": {"P": {"now": float(now[0]), "peak": float(self.peak[0]), "target": float(self.target[0])},
                                  "S": {"now": float(now[1]), "peak": float(self.peak[1]), "target": float(self.target[1])}},
                     "inputs": {"A": float(a_on), "B": float(b_on)}}

    def outcome(self):
        if not self.done():
            return None
        fired = [bool(p >= self.thr) for p in self.peak]
        want = [bool(t > 0.5) for t in self.target.tolist()]
        return {"correct": fired == want, "fired": "".join(n for n, f in zip("PS", fired) if f)}


def build(path, blob, family, run):
    return PlainCASim(path, blob, device(), family)
