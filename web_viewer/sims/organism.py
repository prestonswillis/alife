"""The organism experiments before the cargo task (Dec 2025 – Jun 2026): a CPPN writes the weights of a small
CNN; every cell of the organism runs that CNN on its neighbourhood to decide where its energy goes and where
it grows. A genetic algorithm evolved the CPPNs for one score (cells kept alive, or entropy produced).

Each checkpoint replays with the frozen code of the commit that saved it (sims/vendor/org_*). The viewer
shows the organism (green, brighter = more energy) over the energy terrain (heat map)."""
from __future__ import annotations

import importlib
import re
from typing import Dict, List, Optional

import numpy as np
import torch

from . import paint
from .base import Case, Marker, Sim

_VENDOR = "web_viewer.sims.vendor"


def _mod(sid: str, name: str):
    try:
        return importlib.import_module(f"{_VENDOR}.{sid}.{name}" if _VENDOR else f"{sid}.{name}")
    except ModuleNotFoundError:
        return None


class OrganismSim(Sim):
    backend = "organism"

    def __init__(self, path, blob, device, family, sid: str, mode: Optional[str] = None,
                 fidelity: str = "exact", note: str = ""):
        super().__init__(path, blob, device)
        self.family, self.sid, self.mode, self.fidelity, self.note = family, sid, mode, fidelity, note
        self.main = _mod(sid, "main")
        split = _mod(sid, "simulation") is not None  # 2a9d967 split main.py into modules
        self.cfg = _mod(sid, "config")
        self.ev = _mod(sid, "evolution") if split else self.main
        self.CNN = (_mod(sid, "cnn") if split else self.main).EnergyDistributionCNN
        self.Simulation = (_mod(sid, "simulation") if split else self.main).Simulation
        if split:
            rt = _mod(sid, "runtime")
            self.dev = rt.get_device()
        else:
            self.dev = getattr(self.main, "device", torch.device("cpu"))
        self.grid = int(self.cfg.WORLD_SIZE)
        self.max_time = int(self.cfg.CNN_TRAINING_MAX_TIME)
        self.sd = {k: v for k, v in blob.items()} if isinstance(blob, dict) else blob
        self._cases = [Case("grow", "grow from the seed cells", {}, "")]
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "CPPN-written CNN per cell",
                "task": "keep an organism alive" if (self.mode or "cell_count") == "cell_count"
                else f"organism · {self.mode.replace('_', ' ')} fitness",
                "grid": self.grid, "ticks": self.max_time, "warmup": 0, "threshold": None,
                "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed"], "layers": ["waves", "threshold"],
                "fidelity": self.fidelity, "fidelity_note": self.note}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self._cases[0]
        cnn = self.CNN(self.dev)
        cnn.load_state_dict(self.sd)
        if hasattr(cnn, "_zero_hidden_channel_bias") and "_zero_hidden_channel_bias" in _src(self.ev):
            cnn._zero_hidden_channel_bias()
        cnn.eval()
        self.sim = self.Simulation(enable_debug=False)
        self.om = self.sim.organism_manager
        self.om.energy_distribution_cnn = cnn
        if self.mode and hasattr(self.ev, "_configure_fitness_environment"):
            self.ev._configure_fitness_environment(self.sim, self.mode)
        self.tick = 0
        self.cells = float(torch.sum(self.om.topology_matrix).item())
        self.cum_cells = 0.0
        self.peak = self.cells
        self.died_at = None

    def done(self) -> bool:
        return self.tick >= self.max_time or self.died_at is not None

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done():
                return
            self.sim.update_simulation()
            self.tick += 1
            self.cells = float(torch.sum(self.om.topology_matrix).item())
            self.cum_cells += self.cells
            self.peak = max(self.peak, self.cells)
            if self.cells == 0:
                self.died_at = self.tick

    def frame(self, layers=None):
        layers = layers or {"waves": True}
        om = self.om
        topo = om.topology_matrix.detach().float().cpu().numpy()
        energy = om.energy_matrix.detach().float().cpu().numpy()
        terrain = self.sim.environment.terrain.detach().float().cpu().numpy()
        e = paint.normalize(energy, 0.0, max(1e-6, float(energy.max())))
        body = np.clip(topo, 0, 1) * (0.35 + 0.65 * e)
        under = paint.normalize(terrain, 0.0, max(1e-6, float(terrain.max()))) * 0.55
        rgba = paint.compose(a=body, underlay=under, underlay_strength=0.7, shape=topo.shape)
        alive = self.cells > 0
        return rgba, {"tick": self.tick, "ticks": self.max_time, "case": "grow", "layout": "fixed",
                      "markers": [], "threshold": None, "err": 0.0 if alive else 1.0,
                      "readouts": {"cells": {"now": self.cells, "peak": self.peak, "target": None}},
                      "inputs": {}}

    def outcome(self):
        if not self.done():
            return None
        return {"correct": None, "cells": self.cells, "peak": self.peak, "died_at": self.died_at,
                "cell_ticks": self.cum_cells}

    def fitness(self) -> float:
        """Training's own score for this checkpoint, with its own evaluation code."""
        if hasattr(self.ev, "_evaluate_cnn_worker"):
            self.ev._worker_device = self.dev
            n = len(re.search(r"\n\s*(.*?)= args", _src(self.ev._evaluate_cnn_worker)).group(1).split(","))
            args = (self.sd, self.grid, self.max_time, None, False) + ((self.mode,) if n == 6 else ())
            r = self.ev._evaluate_cnn_worker(args)
            return float(r[0] if isinstance(r, tuple) else r)
        self.reset()
        while not self.done():
            self.step(1)
        return self.cum_cells


def _src(obj) -> str:
    import inspect
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return ""


# Which frozen code replays each run, and how faithfully. A checkpoint loads with the code of the commit that
# saved it; where the score in its file name doesn't come back, the code that trained it was edited before
# being committed, and the replay is labelled approximate.
RUNS: Dict[str, Dict] = {
    "1f1b": {"sid": "org_gpu", "mode": None, "fidelity": "exact", "note": ""},
    "6b9d": {"sid": "org_polished", "mode": None, "fidelity": "exact", "note": ""},
    # saved by 194a2be, which changed one config line after training; the commit before replays it exactly
    "439b": {"sid": "org_advanced", "mode": None, "fidelity": "exact", "note": ""},
    "728a": {"sid": "org_spectral", "mode": "life_like", "fidelity": "exact",
             "note": "replays 3177.27 of the saved 3177.47 (GPU rounding)"},
    "297f": {"sid": "org_first", "mode": None, "fidelity": "exact", "note": ""},
    "bad5": {"sid": "org_updates", "mode": None, "fidelity": "exact", "note": ""},
    "1f21": {"sid": "org_signals", "mode": None, "fidelity": "exact", "note": ""},
    "b991": {"sid": "org_signals", "mode": None, "fidelity": "exact", "note": ""},
    "b44c": {"sid": "org_400", "mode": None, "fidelity": "exact", "note": ""},
    "ae16": {"sid": "org_400b", "mode": None, "fidelity": "exact", "note": ""},
    # no commit reproduces these: 5bf6, c529 and 9ec1 use the commit that saved them; d614's saving commit
    # can't load it, so it uses the code whose replay comes closest
    "0e91": {"sid": "org_insulation", "mode": None, "fidelity": "approximate",
             "note": "scores 260,217 here; it was saved at 14,441"},
    "9ec1": {"sid": "org_neworg", "mode": None, "fidelity": "approximate",
             "note": "scores 23,353 here; it was saved at 37,355"},
    "d614": {"sid": "org_selforg", "mode": None, "fidelity": "approximate",
             "note": "scores 22,833 here; it was saved at 15,652"},
    "c529": {"sid": "org_advanced", "mode": None, "fidelity": "approximate",
             "note": "scores 3,543 here; it was saved at 3,934"},
    "5bf6": {"sid": "org_advanced", "mode": None, "fidelity": "approximate",
             "note": "scores 4,277 here; it was saved at 3,190"},
}


def make(path, blob, dev, family):
    m = re.search(r"cnn_([0-9a-f]{4})_gen", path)
    spec = RUNS.get(m.group(1) if m else "", {})
    if not spec:
        raise ValueError("no organism code registered for this checkpoint")
    return OrganismSim(path, blob, dev, family, spec["sid"], spec["mode"], spec["fidelity"], spec["note"])
