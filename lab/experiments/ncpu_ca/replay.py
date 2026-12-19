"""How a checkpoint of this experiment plays: the switch's task on a medium-free CA trained the NCPU way.

A and B are discs (+1 when on, -1 when off); P's and S's discs are marked. The frame is channel 0, the one
P and S read (blue -1, yellow +1); an output is on when its disc's mean is positive on the last tick."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Marker, Sim, device

from excitable_ca.routing import routing_model_from_blob, sample_routing_batch
from excitable_ca.ncpu_ca import disc_mask

CASE_DEFS = [("10", "A only: P fires", {"A": 1.0, "B": 0.0}, "P"), ("11", "A and B: S fires", {"A": 1.0, "B": 1.0}, "S")]


class NCPUSim(Sim):
    backend = "ncpu_ca"

    def __init__(self, path, blob, dev, family):
        super().__init__(path, blob, dev)
        self.family = family
        self.dev = torch.device("cpu")
        self.model = routing_model_from_blob(blob, device=self.dev)
        self.model.eval()
        self.size, self.ticks_n = 64, int(self.model.route_steps)
        self._cases = [Case(i, label, inp, want) for i, label, inp, want in CASE_DEFS]
        self.layout = "fixed"
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "medium-free CA, NCPU training",
                "task": "P fires iff A and not B; S fires iff A and B", "grid": self.size, "ticks": self.ticks_n,
                "warmup": 0, "threshold": 0.0, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"],
                "layers": [],  # one picture: nothing to switch
                "layer_defs": [],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 0 if self.layout == "fixed" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        bits, tgt, pos, port = sample_routing_batch(2, self.size, seed=s, layout=self.layout, cases="active")
        j = [c.id for c in self._cases].index(self.case.id)
        self.bits, self.target, self.pos, self.port = bits[j:j + 1], tgt[j], pos[j:j + 1], port[j:j + 1]
        self.inp = self.model.encode(self.bits, self.pos, self.port, (self.size, self.size), self.dev)
        self.masks = torch.cat([disc_mask(self.port[:, 0], (self.size, self.size)), disc_mask(self.port[:, 1], (self.size, self.size))], 1)
        self.h = torch.zeros(1, self.model.hidden_dim, self.size, self.size)
        self.tick = 0

    def _means(self):
        return [float((self.h[0, 0] * self.masks[0, k]).sum() / self.masks[0, k].sum()) for k in range(2)]

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.h = self.model.update(self.h, self.inp)
            self.tick += 1

    def frame(self, layers=None):
        h0 = self.h[0, 0].numpy()
        img = paint.compose(underlay=paint.normalize(h0, -1.0, 1.0), underlay_strength=1.0, shape=h0.shape)
        now = self._means()
        a_on, b_on = (bool(self.bits[0, i] > 0.5) for i in range(2))
        (ay, ax), (by, bx) = (tuple(int(v) for v in self.pos[0, i]) for i in range(2))
        (py, px), (sy, sx) = (tuple(int(v) for v in self.port[0, i]) for i in range(2))
        tgt = [float(t) for t in self.target.tolist()]
        return img, {"tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout,
                     "markers": [Marker("A", (ay, ax), "input", a_on).to_json(), Marker("B", (by, bx), "input", b_on).to_json(),
                                 Marker("P", (py, px), "output", now[0] > 0).to_json(), Marker("S", (sy, sx), "output", now[1] > 0).to_json()],
                     "threshold": 0.0,
                     # each output's disc mean against its target (+1 fire / -1 silent), as a 0..1 gap
                     "err": float(max(abs(now[k] - (1.0 if tgt[k] > 0.5 else -1.0)) / 2 for k in range(2))),
                     "readouts": {"P": {"now": now[0], "peak": now[0], "target": tgt[0]},
                                  "S": {"now": now[1], "peak": now[1], "target": tgt[1]}},
                     "inputs": {"A": float(a_on), "B": float(b_on)}}

    def outcome(self):
        if not self.done():
            return None
        on = [m > 0 for m in self._means()]
        return {"correct": on == [t > 0.5 for t in self.target.tolist()], "fired": "".join(n for n, f in zip("PS", on) if f)}


def build(path, blob, family, run):
    return NCPUSim(path, blob, device(), family)
