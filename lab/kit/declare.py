"""What this experiment puts in the viewer around its sim: the toolbar (overlay layers, layout and weight
buttons, input keys), the episode charts and each tick's values. The viewer draws only what is declared here.
This experiment's own copy: change it freely, no other experiment uses it."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

LAYER_KEYS = {"waves": "q", "port_glow": "w", "threshold": "t", "modulation": "h", "conducts": "c"}
LAYER_TITLES = {"waves": "Waves", "port_glow": "Port glow at the outputs",
                "conducts": "Conductance heat map + flow field", "threshold": "Threshold heat map",
                "modulation": "Modulation heat map"}
COLORS = {"A": "#34d399", "B": "#b4bcc6", "C": "#fbbf24", "P": "#fb7185", "S": "#c084fc", "Y": "#fb7185"}
PALETTE = ["#3dd68c", "#58a6ff", "#fbbf24", "#f778ba", "#a5d6ff", "#ffa657"]


def _color(name: str, i: int) -> str:
    return COLORS.get(str(name)[:1], PALETTE[i % len(PALETTE)])


class Declared:
    """The replayed sim, plus what the viewer needs to draw its controls and metrics."""

    def __init__(self, sim, path: str):
        self.sim = sim
        self.path = path
        self._trained = None  # the checkpoint's weights while random weights are shown
        self.random_weights = False

    # the sim's own surface, unchanged
    def __getattr__(self, name):
        return getattr(self.sim, name)

    @property
    def past_end(self):
        return getattr(self.sim, "past_end", False)

    @past_end.setter
    def past_end(self, v):
        self.sim.past_end = bool(v)

    @property
    def tick(self):
        return self.sim.tick

    @property
    def case(self):
        return self.sim.case

    def cases(self):
        return self.sim.cases()

    def reset(self, case=None, layout=None, seed=None):
        self.sim.reset(case, layout, seed)

    def step(self, n=1):
        self.sim.step(n)

    def done(self):
        return self.sim.done()

    def outcome(self):
        return self.sim.outcome()

    # -- what the viewer offers -------------------------------------------------------------------------------
    @property
    def info(self) -> Dict[str, Any]:
        info = dict(self.sim.info)
        info.setdefault("layer_defs", None)
        info["layer_defs"] = info["layer_defs"] or [{"key": k, "hotkey": LAYER_KEYS.get(k), "label": (LAYER_KEYS.get(k) or k[:1]).upper(),
                               "title": LAYER_TITLES.get(k, k)} for k in info.get("layers", [])]
        own = [c for c in (info.get("controls") or []) if not str(c.get("id", "")).startswith(("layout:", "weights:"))]
        info["controls"] = own + self._controls(info, inputs=not own)  # the replay's own controls come first
        info["episode_charts"] = info.get("episode_charts") or self._charts()
        if self.__dict__.get("_fidelity"):
            info["fidelity"], info["fidelity_note"] = self._fidelity
        if self.random_weights:
            info["fidelity"], info["fidelity_note"] = "random", "random weights (untrained), this experiment's network"
        return info

    def _controls(self, info, inputs: bool = True) -> List[Dict[str, Any]]:
        out = []
        ins = sorted({k for c in self.sim.cases() for k in (c.inputs or {})}) if inputs else []
        for k in ins:  # an input key picks the case whose inputs match, with that input flipped
            if len({bool((c.inputs or {}).get(k)) for c in self.sim.cases()}) > 1:
                out.append({"id": f"input:{k}", "label": k, "key": k.lower(), "button": False,
                            "title": f"Flip input {k}"})
        lays = info.get("layouts") or []
        if "random" in lays:
            out.append({"id": "layout:random", "label": "random layout", "key": "n", "icon": "bi-dice-5",
                        "title": "New random layout"})
        if "fixed" in lays and len(lays) > 1:
            out.append({"id": "layout:fixed", "label": "fixed layout", "key": "f", "icon": "bi-pin-angle",
                        "title": "Fixed layout"})
        if self._net() is not None:
            out.append({"id": "weights:random" if not self.random_weights else "weights:trained",
                        "label": "weights", "icon": "bi-shuffle" if not self.random_weights else "bi-box-arrow-in-down",
                        "title": "Random weights (this experiment's untrained network)" if not self.random_weights
                        else "Back to the checkpoint's trained weights"})
        return out

    def _charts(self) -> List[Dict[str, Any]]:
        _, meta = self._last if hasattr(self, "_last") else (None, {})
        ro = meta.get("readouts") or {}
        charts = []
        if meta.get("err") is not None and any(v.get("target") is not None for v in ro.values()):
            charts.append({"label": "Error", "min": 0, "max": 1.05,
                           "series": [{"key": "err", "label": "err", "color": "#f07178", "fill": True}]})
        sig = [k for k in (meta.get("inputs") or {})] + [k for k, v in ro.items() if v.get("target") is not None]
        if sig:
            charts.append({"label": "Inputs and outputs", "min": -0.05, "max": 1.05,
                           "series": [{"key": k, "label": k, "color": _color(k, i)} for i, k in enumerate(sig)]})
        for i, (k, v) in enumerate(ro.items()):
            if v.get("target") is None:  # a quantity with no target (cells, entropy, ...): its own scale
                charts.append({"label": k, "min": None, "max": None,
                               "series": [{"key": k, "label": k, "color": PALETTE[i % len(PALETTE)], "fill": True}]})
        return charts

    # -- controls ---------------------------------------------------------------------------------------------
    def control(self, cid: str, value=None) -> None:
        if not cid.startswith(("input:", "layout:", "weights:")):
            self.sim.control(cid, value)  # the replay's own
        elif cid.startswith("input:"):
            k = cid[6:]
            cur = dict(self.sim.case.inputs or {})
            cur[k] = 0 if cur.get(k) else 1
            match = [c for c in self.sim.cases() if {x: bool(v) for x, v in (c.inputs or {}).items()} ==
                     {x: bool(v) for x, v in cur.items()}]
            if match:
                self.sim.reset(match[0].id)
        elif cid == "layout:random":
            self.sim.reset(self.sim.case.id, "random", None)
        elif cid == "layout:fixed":
            self.sim.reset(self.sim.case.id, "fixed", None)
        elif cid == "weights:random":
            self._randomize()
        elif cid == "weights:trained":
            self._restore()

    def _net(self):
        """The network this replay runs: its own randomize_weights()/restore_weights() if it has them, else a torch
        module it holds as model or cnn (re-initialised by this code's own layers)."""
        if callable(getattr(self.sim, "randomize_weights", None)):
            return ("hook", None)
        for name in ("model", "cnn"):
            m = getattr(self.sim, name, None)
            if isinstance(m, torch.nn.Module):
                return ("module", name)
        if isinstance(getattr(self.sim, "sd", None), dict) and getattr(self.sim, "CNN", None) is not None:
            return ("state", "sd")
        return None

    @torch.no_grad()
    def _randomize(self) -> None:
        kind, name = self._net()
        if kind == "hook":
            self.sim.randomize_weights()
        elif kind == "module":
            m = getattr(self.sim, name)
            if self._trained is None:
                self._trained = {k: v.detach().clone() for k, v in m.state_dict().items()}
            for sub in m.modules():  # this code's own layers, freshly initialised
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
        else:
            if self._trained is None:
                self._trained = self.sim.sd
            fresh = self.sim.CNN(getattr(self.sim, "dev", torch.device("cpu")))
            self.sim.sd = fresh.state_dict()
        self.random_weights = True
        self.sim.reset(self.sim.case.id)

    @torch.no_grad()
    def _restore(self) -> None:
        kind, name = self._net()
        if kind == "hook":
            self.sim.restore_weights()
        elif self._trained is None:
            return
        elif kind == "module":
            getattr(self.sim, name).load_state_dict(self._trained)
        else:
            self.sim.sd = self._trained
        self._trained = None
        self.random_weights = False
        self.sim.reset(self.sim.case.id)

    # -- each frame: the values the episode charts record -----------------------------------------------------
    def frame(self, layers=None):
        rgba, meta = self.sim.frame(layers)
        meta = dict(meta)
        if "series" in meta:  # the replay already says what its charts record
            self._last = (None, meta)
            return rgba, meta
        ro = meta.get("readouts") or {}
        series = {k: float(v) for k, v in (meta.get("inputs") or {}).items() if v is not None}
        for k, v in ro.items():
            if v.get("now") is not None:
                series[k] = float(v["now"])
        if meta.get("err") is not None:
            series["err"] = float(meta["err"])
        meta["series"] = series
        scored = meta.get("err") is not None and any(v.get("target") is not None for v in ro.values())
        meta["score"] = max(0.0, min(1.0, 1.0 - float(meta["err"]))) if scored else None
        self._last = (None, meta)
        return rgba, meta
