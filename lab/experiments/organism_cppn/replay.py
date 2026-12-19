"""Replays a CPPN-written-CNN organism with this experiment's own code (code/main.py, commit 9c5692a).

A CPPN writes the weights of a small CNN; every cell runs that CNN on its neighbourhood to decide where its
energy goes and where it grows. Each frame is drawn by the code's own Renderer.render (its OpenGL window is
never opened), so the organism looks as it did when it was trained.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import re
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import config  # code/config.py
import main as org  # code/main.py: CNN, Simulation, Renderer, training's own scoring

import render


class Case:
    def __init__(self):
        self.id, self.label, self.inputs, self.want, self.targets = "grow", "grow from the seed cell", {}, "", {}


CASES = [Case()]
# The episode: how many cells are alive, and the score training sums (cells alive, every tick).
EPISODE_CHARTS = [
    {"label": "Cells alive", "min": 0, "max": None, "series": [{"key": "cells", "label": "cells", "color": "#3dd68c", "fill": True}]},
    {"label": "Score so far (cell-ticks)", "min": 0, "max": None, "series": [{"key": "score", "label": "score", "color": "#fbbf24"}]},
]


class Replay:
    def __init__(self, path: str):
        self.path = path
        self.dev = getattr(org, "device", torch.device("cpu"))
        self.sd = torch.load(path, map_location="cpu", weights_only=False)
        self.grid = int(config.WORLD_SIZE)
        self.ticks = int(config.CNN_TRAINING_MAX_TIME)
        self.past_end = False
        self.reset()

    @property
    def info(self) -> Dict[str, Any]:
        return {"backend": "organism_cppn", "family": "Organism — CPPN-written weights",
                "arch": "CPPN-written CNN per cell", "task": "keep an organism alive", "grid": self.grid,
                "ticks": self.ticks, "warmup": 0, "threshold": None, "cases": [vars(c) for c in CASES],
                "layouts": ["fixed"], "layers": [], "fidelity": "exact", "fidelity_note": "",
                "controls": [], "episode_charts": EPISODE_CHARTS}

    def cases(self) -> List[Case]:
        return CASES

    def randomize_weights(self) -> None:
        """A freshly initialised CNN of this code (what training starts each genome from), in place of the trained one."""
        self._trained = getattr(self, "_trained", None) or self.sd
        self.sd = org.EnergyDistributionCNN(self.dev).state_dict()
        self.reset()

    def restore_weights(self) -> None:
        if getattr(self, "_trained", None) is not None:
            self.sd, self._trained = self._trained, None
        self.reset()

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = CASES[0]
        cnn = org.EnergyDistributionCNN(self.dev)
        cnn.load_state_dict(self.sd)
        cnn.eval()
        self.sim = org.Simulation(enable_debug=False)
        self.om = self.sim.organism_manager
        self.om.energy_distribution_cnn = cnn
        self.tick = 0
        self.cells = float(torch.sum(self.om.topology_matrix).item())
        self.cum_cells = 0.0
        self.peak = self.cells
        self.died_at = None

    def done(self) -> bool:
        return self.tick >= self.ticks or self.died_at is not None

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not self.past_end:
                return
            self.sim.update_simulation()
            self.tick += 1
            self.cells = float(torch.sum(self.om.topology_matrix).item())
            if self.tick <= self.ticks:  # the score is the episode's
                self.cum_cells += self.cells
                self.peak = max(self.peak, self.cells)
            if self.cells == 0 and self.died_at is None:
                self.died_at = self.tick

    def _original_image(self):
        """This frame drawn by the code's own Renderer.render (pure torch), blended over black as its window was."""
        R = org.Renderer
        r = R.__new__(R)  # its __init__ opens a window: set only the view settings it starts with
        for name, val in _view_defaults(R).items():
            setattr(r, name, val)
        r.world_size = self.grid
        om = self.om
        data = {"new_cell_candidates": getattr(om, "new_cell_candidates", None),
                "sharing_rate": getattr(om, "sharing_rate_matrix", None),
                "hidden_channels": getattr(om, "hidden_channels", None)}
        params = list(inspect.signature(R.render).parameters)[1:]
        args = [self.sim.environment.terrain, om.topology_matrix, torch.clamp(om.energy_matrix, 0, 1)]
        kw = {}
        for name in params[3:]:
            if name in data:
                kw[name] = data[name]
            elif hasattr(r, f"{name}_enabled"):
                kw[name] = getattr(r, f"{name}_enabled")
        with contextlib.redirect_stdout(io.StringIO()):
            img = R.render(r, *args, **kw)
        img = np.nan_to_num(img.detach().float().cpu().numpy(), nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1)
        rgb = np.transpose(img[:3] * (img[3:4] if img.shape[0] > 3 else 1.0), (1, 2, 0))
        rgba = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
        rgba[..., :3] = (rgb * 255).astype(np.uint8)
        rgba[..., 3] = 255
        return rgba

    def frame(self, layers=None):
        try:
            rgba = self._original_image()
        except Exception:  # something this replay lacks: the fallback colours
            topo = self.om.topology_matrix.detach().float().cpu().numpy()
            energy = self.om.energy_matrix.detach().float().cpu().numpy()
            terrain = self.sim.environment.terrain.detach().float().cpu().numpy()
            body = np.clip(topo, 0, 1) * (0.35 + 0.65 * render.normalize(energy, 0.0, max(1e-6, float(energy.max()))))
            under = render.normalize(terrain, 0.0, max(1e-6, float(terrain.max()))) * 0.55
            rgba = render.compose(a=body, underlay=under, underlay_strength=0.7, shape=topo.shape)
        return rgba, {"tick": self.tick, "ticks": self.ticks, "case": "grow", "layout": "fixed", "markers": [],
                      "threshold": None, "err": 0.0 if self.cells > 0 else 1.0,
                      "readouts": {"cells": {"now": self.cells, "peak": self.peak, "target": None}}, "inputs": {},
                      "score": None, "series": {"cells": self.cells, "score": self.cum_cells}}

    def outcome(self):
        if not self.done():
            return None
        return {"correct": None, "cells": self.cells, "peak": self.peak, "died_at": self.died_at,
                "cell_ticks": self.cum_cells}


def fitness(path: str) -> float:
    """Training's own score for a checkpoint, with training's own scoring function."""
    org._worker_device = getattr(org, "device", torch.device("cpu"))
    sd = torch.load(path, map_location="cpu", weights_only=False)
    r = org._evaluate_cnn_worker((sd, int(config.WORLD_SIZE), int(config.CNN_TRAINING_MAX_TIME), None, False))
    return float(r[0] if isinstance(r, tuple) else r)


def _view_defaults(R) -> Dict:
    """The literal settings a Renderer's __init__ starts with (`self.render_mode = "org_energy"`, flags, ...)."""
    out = {}
    for m in re.finditer(r"(?m)^\s*self\.(\w+)\s*=\s*(.+?)\s*(?:#.*)?$", inspect.getsource(R.__init__)):
        try:
            out.setdefault(m.group(1), ast.literal_eval(m.group(2)))
        except (ValueError, SyntaxError):
            pass
    return out
