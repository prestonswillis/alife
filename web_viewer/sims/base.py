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

    def done(self) -> bool:
        return self.tick >= int(self.info.get("ticks") or 0)

    def frame(self, layers: Optional[Dict[str, bool]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise NotImplementedError

    def outcome(self) -> Optional[Dict[str, Any]]:
        return None
