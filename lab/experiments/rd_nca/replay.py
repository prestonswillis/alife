"""How a checkpoint of this experiment plays: the Gray-Scott medium with the trained NCA steering it.

Cases are held-out episodes (spot patterns the medium formed on its own, bank seed 777, never seen in
training), each with a beacon; "alone" plays episode 1 with no NCA, so the medium's own behaviour shows.
The frame is the medium's v field (its spots); the disc the NCA should keep spots in is outlined."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Marker, Sim, device

from rd_nca.model import NCA, SPOT, GrayScott, beacon_map, disc_mask, score

N_CASES = 4


class RDNCASim(Sim):
    backend = "rd_nca"

    def __init__(self, path, blob, dev, family):
        super().__init__(path, blob, dev)
        self.family = family
        self.cfg = blob["cfg"]
        self.size, self.ticks_n, self.radius = int(self.cfg["size"]), int(self.cfg["t"]), float(self.cfg["radius"])
        self.base_density = float(blob["base_density"])
        self.dev = torch.device("cpu")  # small grid: cpu keeps frames exact and the GPU free
        self.medium = GrayScott().to(self.dev)
        self.model = NCA(hidden=int(self.cfg["hidden"]), h_clip=self.cfg.get("h_clip")).to(self.dev)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self._bank = self.medium.self_organize(64, self.size, seed=777, device=self.dev)
        g = torch.Generator().manual_seed(777)
        self._eps = [(int(torch.randint(0, 64, (1,), generator=g)),
                      tuple(int(x) for x in torch.randint(0, self.size, (2,), generator=g)),
                      tuple(int(x) for x in torch.randint(0, self.size, (2,), generator=g))) for _ in range(N_CASES)]
        self._cases = [Case(str(i + 1), f"held-out episode {i + 1}", {}, "") for i in range(N_CASES)]
        self._cases.append(Case("alone", "episode 1 with no NCA: the medium on its own", {}, ""))
        self.layout = "fixed"
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "neural CA steering a Gray-Scott medium",
                "task": "keep spots inside the disc around the beacon, clear them elsewhere", "grid": self.size,
                "ticks": self.ticks_n, "warmup": 0, "threshold": None,
                "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed", "random"], "layers": [],  # one picture: nothing to switch
                "layer_defs": [],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        if self.layout == "random":
            g = torch.Generator().manual_seed(int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
            ep = (int(torch.randint(0, 64, (1,), generator=g)),
                  tuple(int(x) for x in torch.randint(0, self.size, (2,), generator=g)),
                  tuple(int(x) for x in torch.randint(0, self.size, (2,), generator=g)))
        else:
            ep = self._eps[0 if self.case.id == "alone" else int(self.case.id) - 1]
        idx, shift, center = ep
        u, v = self._bank
        self.u = torch.roll(u[idx:idx + 1], shifts=shift, dims=(-2, -1)).clone()
        self.v = torch.roll(v[idx:idx + 1], shifts=shift, dims=(-2, -1)).clone()
        self.center = center
        c = torch.tensor([center])
        self.beacon = beacon_map(c, self.size)
        self.mask = disc_mask(c, self.size, self.radius)
        self.h = torch.zeros(1, self.model.hidden, self.size, self.size)
        self.tick = 0

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            df = dk = None
            if self.case.id != "alone":
                self.h, df, dk = self.model(self.u, self.v, self.beacon, self.h)
            self.u, self.v = self.medium.step(self.u, self.v, df, dk)
            self.tick += 1

    def _score(self):
        s = score(self.v, self.mask, self.base_density)
        return float(s["inside"]), float(s["outside"]), bool(s["success"])

    def frame(self, layers=None):
        v = self.v[0, 0].numpy()
        m = self.mask[0, 0].numpy()
        ring = (m > 0) & ~((np.roll(m, 1, 0) > 0) & (np.roll(m, -1, 0) > 0) & (np.roll(m, 1, 1) > 0) & (np.roll(m, -1, 1) > 0))
        img = paint.compose(underlay=paint.normalize(v, 0.0, 0.45), underlay_strength=1.0, shape=v.shape)
        img[ring] = (img[ring].astype(np.float32) * 0.4 + np.array([255, 214, 102, 255]) * 0.6).astype(np.uint8)
        inside, outside, _ = self._score()
        return img, {"tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout,
                     "markers": [Marker("beacon", self.center, "site", True, "#fbbf24").to_json()],
                     "threshold": None, "err": 0.0,
                     "readouts": {"spots inside": {"now": inside, "peak": inside, "target": 1.0},
                                  "spots outside": {"now": outside, "peak": outside, "target": 0.0}},
                     "inputs": {}}

    def outcome(self):
        if not self.done():
            return None
        inside, outside, ok = self._score()
        return {"correct": ok, "inside": inside, "outside": outside}


def build(path, blob, family, run):
    return RDNCASim(path, blob, device(), family)
