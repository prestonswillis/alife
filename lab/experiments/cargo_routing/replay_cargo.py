"""CNN-ES cargo routing (fcd27be): an oriented CNN hands cargo cell to cell across the lattice, from the
source at the centre to a destination pad on an orbit; delivering ends the episode."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import torch

import render as paint
from sim_base import snapshot
from sim_base import Case, Marker, Sim

_PAD_NAMES = {0: "east", 1: "south", 2: "west", 3: "north"}


def _job_map(path: str) -> Optional[str]:
    m = re.search(r"cnn_es_([0-9a-f]{4})_", os.path.basename(path))
    if not m:
        return None
    root = os.path.dirname(os.path.abspath(path))
    for p in glob.glob(os.path.join(root, "jobs", "*.json")):
        try:
            j = json.load(open(p))
        except Exception:
            continue
        if j.get("run") == m.group(1):
            return j.get("map")
    return None


class CargoSim(Sim):
    backend = "cargo"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        self.family = family
        self.m = snapshot("cargo", "main")
        self.cnn = self.m.CargoCNN(self.m.device)
        conv = {k: v for k, v in blob.items() if isinstance(k, str) and k.startswith(("conv1.", "conv2."))}
        self.cnn.load_state_dict(conv, strict=False)
        self.cnn.eval()
        self.grid = int(self.m.TRAIN_WORLD_SIZE)
        self.max_time = int(self.m.CNN_TRAINING_MAX_TIME)
        self.map = self.m.train_map_by_id(_job_map(path) or "near") or self.m.train_map_specs()[0]
        self._cases = [Case(_PAD_NAMES.get(p, str(p)), f"source → {_PAD_NAMES.get(p, p)} pad", {"pad": p}, "P", {"P": 1.0})
                       for p in self.map["pads"]]
        self.reset(self._cases[0].id)

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "oriented CNN cargo hand-off (CNN-ES)",
                "task": f"cargo delivery · {self.map['name']} map", "grid": self.grid, "ticks": self.max_time,
                "warmup": 0, "threshold": None, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed"],
                "layers": ["waves", "threshold"]}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        self.sim = self.m.Simulation(enable_debug=False, world_size=self.grid)
        om = self.om = self.sim.organism_manager
        om.cargo_cnn = self.cnn
        om.freeze_orbit = True
        self.m._set_orbit_pad(om, int(self.case.inputs["pad"]))
        self.m._apply_orbit_radius(om, self.map["radius"])
        self.tick = 0
        self.delivered_at = None

    def done(self) -> bool:
        return self.tick >= self.max_time or self.delivered_at is not None

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            before = int(self.om.deposits)
            self.sim.update_simulation()
            self.tick += 1
            if int(self.om.deposits) > before:
                self.delivered_at = self.tick

    def frame(self, layers=None):
        layers = layers or {"waves": True}
        om = self.om
        cargo = om.cargo.detach().float().cpu().numpy()
        under = None
        if layers.get("threshold"):
            under = paint.normalize(om.hidden_channels[0].detach().float().cpu().numpy())
        rgba = paint.compose(a=np.clip(cargo, 0, 1), underlay=under, shape=cargo.shape)
        sx, sy = om.source_xy
        dx, dy = om.dest_xy
        ok = self.delivered_at is not None
        markers = [Marker("A", (int(sy), int(sx)), "input", True),
                   Marker("P", (int(dy), int(dx)), "output", ok)]
        return rgba, {"tick": self.tick, "ticks": self.max_time, "case": self.case.id, "layout": "fixed",
                      "markers": [m.to_json() for m in markers], "threshold": None, "err": 0.0 if ok else 1.0,
                      "readouts": {"P": {"now": float(ok), "peak": float(ok), "target": 1.0}},
                      "inputs": {"A": float(cargo.max()), "B": 0.0}}

    def outcome(self):
        if not self.done():
            return None
        return {"delivered_at": self.delivered_at, "correct": self.delivered_at is not None}

    def fitness(self) -> float:
        """The score in the checkpoint's file name: training's fitness over this map's pads."""
        sd = {k: v for k, v in self.blob.items() if isinstance(k, str) and k.startswith(("conv1.", "conv2."))}
        self.m._worker_device = self.m.device
        fit, _, _, _ = self.m._evaluate_cnn_worker((sd, self.grid, self.max_time, None, False, None, self.map))
        return fit


def make(path, blob, dev, family):
    return CargoSim(path, blob, dev, family)
