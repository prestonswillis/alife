"""The interface every simulation backend implements, independent of the physics behind it.

A backend wraps one generation of model code (live or a frozen snapshot in vendor/) and exposes
the same small surface, so the viewer, the hover previews and evals never touch model internals:

    sim = Backend(path, blob, device)
    sim.info          -> what this run is: task, cases, layouts, layers, grid, ticks
    sim.reset(case, layout, seed)
    sim.step(n)
    sim.frame(layers) -> (rgba HxWx4 uint8, meta)    meta: tick, markers, readouts, err
    sim.outcome()     -> the model's own verdict on the current case (its decoder), or None
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Marker colours by role, matched to the viewer's port palette.
COLORS = {"A": "#34d399", "B": "#b4bcc6", "P": "#fb7185", "S": "#c084fc", "Y": "#fb7185", "C": "#fbbf24"}


@dataclass
class Case:
    id: str                 # short name shown in the viewer, e.g. "10"
    label: str              # what should happen, e.g. "A → P"
    inputs: Dict[str, float]  # e.g. {"A": 1, "B": 0}
    want: str = ""          # the output that should fire ("" = none)
    targets: Dict[str, float] = field(default_factory=dict)  # per-output target levels


@dataclass
class Marker:
    id: str
    pos: Tuple[int, int]
    role: str = "output"    # "input" | "output" | "site"
    on: bool = True
    color: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {"id": self.id, "label": self.id, "pos": [int(self.pos[0]), int(self.pos[1])], "role": self.role,
                "on": bool(self.on), "color": self.color or COLORS.get(self.id[:1], "#e6edf3")}


class Sim:
    """Base class: subclasses set self.info and implement reset / step / frame."""

    backend = "base"

    def __init__(self, path: str, blob: Any, device):
        self.path = path
        self.blob = blob
        self.device = device
        self.tick = 0
        self.case: Optional[Case] = None
        self.layout = "fixed"

    # -- metadata ---------------------------------------------------------------------------
    @property
    def info(self) -> Dict[str, Any]:
        raise NotImplementedError

    def cases(self) -> List[Case]:
        raise NotImplementedError

    def case_by_id(self, cid: Optional[str]) -> Case:
        cs = self.cases()
        for c in cs:
            if c.id == cid:
                return c
        return cs[0]

    # -- episode ----------------------------------------------------------------------------
    def reset(self, case: Optional[str] = None, layout: Optional[str] = None, seed: Optional[int] = None) -> None:
        raise NotImplementedError

    def step(self, n: int = 1) -> None:
        raise NotImplementedError

    # The viewer sets past_end to keep stepping after the episode's last tick (step() stops there otherwise).
    past_end = False

    def done(self) -> bool:
        return self.tick >= int(self.info.get("ticks") or 0)

    def frame(self, layers: Optional[Dict[str, bool]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise NotImplementedError

    def outcome(self) -> Optional[Dict[str, Any]]:
        return None


# ---- this experiment's code ------------------------------------------------------------------------------
import importlib as _importlib
import json as _json
import os as _os

# The experiment this process serves (lab/worker.py and lab.command set LAB_EXP; this file is shared, in lab/kit/).
_HERE = _os.environ.get("LAB_EXP") or _os.getcwd()
_DEVICE = None


def device():
    """The device the old viewer replayed on (so frames match it exactly): cuda, else mps, else cpu."""
    global _DEVICE
    import torch
    if _DEVICE is None:
        if torch.cuda.is_available():
            _DEVICE = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            _DEVICE = torch.device("mps")
        else:
            _DEVICE = torch.device("cpu")
    return _DEVICE


def code_version():
    """Which of this experiment's code versions this process runs (the worker puts it on sys.path)."""
    code = _os.environ.get("LAB_CODE", _os.path.join(_HERE, "code"))
    return _os.path.basename(code) if _os.path.basename(_os.path.dirname(code)) == "versions" else None


def snapshot(sid, module):
    """A module of the frozen code that snapshot `sid` named in web_viewer/sims: here, this process's own
    code version, if it is that snapshot's code (it refuses another's rather than replay with the wrong code)."""
    meta = _json.load(open(_os.path.join(_HERE, "experiment.json")))
    vers = meta.get("versions", {})
    mine = code_version() or (next(iter(vers)) if len(vers) == 1 else None)
    covers = set(vers.get(mine, {}).get("covers", [mine]))
    if sid not in covers:
        raise RuntimeError(f"this run needs code {sid}; this process runs {mine}")
    try:
        return _importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name and (e.name == module or module.startswith(e.name + ".")):
            return None
        raise
