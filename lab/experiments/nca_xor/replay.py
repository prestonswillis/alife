"""How a checkpoint of this experiment plays: the neural CA alone (no medium) computing XOR of A and B at P.

Layouts: "fixed" is the first held-out layout (seed 777, never seen in training); "random" places A, B and P
anywhere (at least 8 cells apart). The frame is hidden channel 0, the one read at P (blue low, yellow high)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Marker, Sim, device

from nca_xor.model import CASES, NCA, episodes, layouts

CASE_DEFS = [("00", "neither on: P stays off", ""), ("01", "B only: P fires", "P"),
             ("10", "A only: P fires", "P"), ("11", "both on: P stays off", "")]


class NCAXorSim(Sim):
    backend = "nca_xor"

    def __init__(self, path, blob, dev, family):
        super().__init__(path, blob, dev)
        self.family = family
        self.cfg = blob["cfg"]
        self.size, self.ticks_n = int(self.cfg["size"]), int(self.cfg["t"])
        self.tail = 8
        self.dev = torch.device("cpu")
        self.model = NCA(hidden=int(self.cfg["hidden"])).to(self.dev)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self._fixed = layouts(1, self.size, torch.Generator().manual_seed(777))
        self._cases = [Case(i, label, {"A": float(i[0]), "B": float(i[1])}, want) for i, label, want in CASE_DEFS]
        self.layout = "fixed"
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "neural CA, no medium",
                "task": "P fires iff exactly one of A, B is on (XOR), wherever they are placed", "grid": self.size,
                "ticks": self.ticks_n, "warmup": 0, "threshold": 0.5,
                "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"], "layers": [],  # one picture: nothing to switch
                "layer_defs": [],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        if self.layout == "random":
            s = int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,)))
            lay = layouts(1, self.size, torch.Generator().manual_seed(s))
        else:
            lay = self._fixed
        self.lay = lay[0]
        inp, tgt, _, _ = episodes(lay, self.size, self.dev)
        j = [c.id for c in self._cases].index(self.case.id)
        self.inputs, self.target = inp[j:j + 1], float(tgt[j])
        self.h = torch.zeros(1, self.model.hidden, self.size, self.size)
        self.tick, self.logit_sum = 0, 0.0

    def _p_now(self) -> float:
        sp = self.inputs[0, 2]
        return float((self.h[0, 0] * sp).sum() / sp.sum())

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.h = self.model(self.inputs, self.h)
            self.tick += 1
            if self.tick > self.ticks_n - self.tail and self.tick <= self.ticks_n:
                self.logit_sum += self._p_now()

    def frame(self, layers=None):
        h0 = self.h[0, 0].numpy()
        img = paint.compose(underlay=paint.normalize(h0, -3.0, 3.0), underlay_strength=1.0, shape=h0.shape)
        p = 1 / (1 + np.exp(-self._p_now()))
        a, b = (int(x) for x in self.case.id)
        (ay, ax), (by, bx), (py, px) = (tuple(int(v) for v in self.lay[i]) for i in range(3))
        return img, {"tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout,
                     "markers": [Marker("A", (ay, ax), "input", bool(a)).to_json(),
                                 Marker("B", (by, bx), "input", bool(b)).to_json(),
                                 Marker("P", (py, px), "output", p > 0.5).to_json()],
                     "threshold": 0.5, "err": float(abs(p - self.target)),  # P's gap from its target (1 / 0)
                     "readouts": {"P": {"now": float(p), "peak": float(p), "target": self.target}},
                     "inputs": {"A": float(a), "B": float(b)}}

    def outcome(self):
        if not self.done():
            return None
        fired = self.logit_sum / self.tail > 0
        return {"correct": fired == (self.target > 0.5), "fired": "P" if fired else ""}


def build(path, blob, family, run):
    return NCAXorSim(path, blob, device(), family)
