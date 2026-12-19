"""Continuous field adder (2ff5b95): an oriented 3x3 CNN updates a continuous field; two anodes clamp
drives a and b, and the field at the cathode C should settle at (a - b) / 2."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import snapshot
from sim_base import Case, Marker, Sim

TOL = 0.05  # a case counts as correct when the cathode's mean error over the read window is under this

_PAIRS = [(0.6, -0.6), (0.5, 0.1), (-0.2, 0.4), (0.3, 0.3), (0.0, 0.0)]
_MAINS: Dict[int, object] = {}


def _main(channels: int):
    """The snapshot's main module; for a field width other than its config's, a private copy built with
    HIDDEN_CHANNELS set to that width (main.py reads the constant when it is executed)."""
    base = snapshot("field", "main")
    if channels == int(base.HIDDEN_CHANNELS):
        return base
    if channels not in _MAINS:
        import importlib.util
        import sys
        cfg = snapshot("field", "config")
        name = f"main_h{channels}"
        spec = importlib.util.spec_from_file_location(name, base.__file__)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = ""
        sys.modules[name] = mod
        old = cfg.HIDDEN_CHANNELS
        cfg.HIDDEN_CHANNELS = channels
        try:
            spec.loader.exec_module(mod)
        finally:
            cfg.HIDDEN_CHANNELS = old
        _MAINS[channels] = mod
    return _MAINS[channels]


_SWEEP_START = 1796256000.0  # 2026-12-02 18:00 CST


class FieldSim(Sim):
    backend = "field"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        self.family = family
        # 27b0, the first adder run, used a 1-channel field (conv1 reads 3 + 1 channels); later runs use 2.
        channels = int(blob["conv2.weight"].shape[0]) if isinstance(blob, dict) and "conv2.weight" in blob else 2
        self.m = _main(channels)
        self.cnn = self.m.load_cnn_checkpoint(path)
        self.cnn.eval()
        self.grid = int(self.m.TRAIN_WORLD_SIZE)
        self.om = self.m.CargoManager(self.grid)
        self.om.cargo_cnn = self.cnn
        self.om.place_adder_ports()
        self.window = self.m._adder_window(self.grid, self.om.adder_gap)
        self._cases = [Case(f"{a:+.1f} {b:+.1f}", f"a {a:+.1f}, b {b:+.1f} → C {0.5 * (a - b):+.2f}",
                            {"a": a, "b": b}, "C", {"C": 0.5 * (a - b)}) for a, b in _PAIRS]
        self.reset(self._cases[0].id)

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "oriented 3x3 CNN field",
                "task": "field adder (a − b) / 2", "grid": self.grid, "ticks": int(self.window[1]), "warmup": 0,
                "threshold": None, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed"],
                "layers": ["waves"], "read_window": list(self.window),
                "fidelity": "exact" if self._exact() else "approximate",
                "fidelity_note": "" if self._exact() else
                ("This run used an earlier version of the adder code (different ticks, loss or field size); "
                 "the replay loads its weights into the committed code, so it shows roughly, not exactly, what it did.")}

    def _exact(self) -> bool:
        # The committed adder code (2 Dec, 19:04) matches runs from the sweep on (~18:00); earlier runs used
        # other tick counts, losses and a 1-channel field, so they replay only approximately.
        import os
        return self.m is snapshot("field", "main") and os.path.getmtime(self.path) >= _SWEEP_START

    def _yx(self, xy):
        return (int(xy[1]), int(xy[0]))

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        self.om.set_drive(self.case.inputs["a"], self.case.inputs["b"])
        self.om.begin_episode()
        self.tick = 0
        self.reads = []

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            self.om.step()
            self.tick += 1
            if self.tick >= self.window[0]:
                self.reads.append(self.om.read_cathode())

    def frame(self, layers=None):
        f = self.om.hidden_channels[0].detach().float().cpu().numpy()
        f = f - float(np.median(f))  # drawn relative to the resting level, so the signal stands out
        pos, neg = np.clip(f, 0, 1), np.clip(-f, 0, 1)
        rgba = paint.compose(a=pos, extra=[(neg, paint.GLOW_P)], shape=f.shape)
        a_xy, b_xy = self.om.anode_xy
        c = self._yx(self.om.cathode_xy)
        now = self.om.read_cathode()
        tgt = self.case.targets["C"]
        err = abs((float(np.mean(self.reads)) if self.reads else now) - tgt)
        markers = [Marker("A", self._yx(a_xy), "input", True), Marker("B", self._yx(b_xy), "input", True),
                   Marker("C", c, "output", err < TOL, "#fb7185")]
        return rgba, {"tick": self.tick, "ticks": int(self.window[1]), "case": self.case.id, "layout": "fixed",
                      "markers": [m.to_json() for m in markers], "threshold": None, "err": err,
                      "readouts": {"C": {"now": now, "peak": now, "target": tgt}},
                      "inputs": {"A": float(self.case.inputs["a"]), "B": float(self.case.inputs["b"])}}

    @torch.no_grad()
    def outcome(self):
        """Training's held-out rule: the cathode's mean |error| over the read window."""
        preds = self.m._cathode_window(self.cnn, self.om, self.case.inputs["a"], self.case.inputs["b"], *self.window)
        err = float((preds - self.case.targets["C"]).abs().mean())
        self.reset(self.case.id)
        return {"score": 1.0 - err, "error": err, "correct": err < TOL}

    def heldout_score(self) -> float:
        """The score in the checkpoint's file name: 1 − mean error on the 32 held-out pairs."""
        errs = []
        with torch.no_grad():
            for a, b in self.m._heldout_pairs():
                preds = self.m._cathode_window(self.cnn, self.om, a, b, *self.window)
                errs.append(float((preds - self.m._adder_target(a, b)).abs().mean()))
        self.reset(self.case.id)
        return 1.0 - sum(errs) / len(errs)


def make(path, blob, dev, family):
    return FieldSim(path, blob, dev, family)
