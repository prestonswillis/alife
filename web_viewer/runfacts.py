"""What each run worked on, for the graph's area tags: its layout (one fixed layout or random ones), its medium
(excitable, resistive, a continuous field, or none) and how many channels that medium has.

Read from the run's best checkpoint (its saved spec, or the field adder's weights), its job record, notes and log.
Loading a checkpoint is slow, so the answer is kept on disk per checkpoint and modification time.
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Dict, Optional

from web_viewer.runnotes import ROOT

CACHE = os.path.join(ROOT, "data", ".cache", "runfacts.json")
VERSION = 2
_lock = threading.Lock()
_mem: Optional[Dict[str, Any]] = None


def _load() -> Dict[str, Any]:
    global _mem
    if _mem is None:
        try:
            _mem = json.load(open(CACHE))
            if _mem.get("_v") != VERSION:
                _mem = {"_v": VERSION}
        except (OSError, ValueError):
            _mem = {"_v": VERSION}
    return _mem


def _save() -> None:
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = CACHE + ".tmp"
    json.dump(_mem, open(tmp, "w"))
    os.replace(tmp, CACHE)


def _from_checkpoint(ckpt: str) -> Dict[str, Any]:
    import torch

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    name = os.path.basename(ckpt)
    if not isinstance(blob, dict):
        return {}
    if name.startswith("cnn_es_"):  # cargo: a grid world, no medium; the program has one output channel
        return {"medium": None, "channels": None}
    if name.startswith("cnn_field_") and "conv2.weight" in blob:  # the analog adder's field
        return {"medium": "field", "channels": int(blob["conv2.weight"].shape[0])}
    if any(k in blob for k in ("_excitable_mux", "_excitable_xor", "_learned_ca_excitable")):
        return {"medium": "excitable", "channels": 1}  # one wave field the inputs share
    if "_waveguide_router" in blob:
        sp = blob.get("spec") or {}
        resistive = float(sp.get("event_threshold", 0.5)) < 0.2  # resistive runs read events at 0.05, excitable at 0.5
        medium = ("resistive, scalar" if sp.get("scalar_g") else "resistive") if resistive else "excitable"
        if sp.get("b_shared") or sp.get("n_run_channels") == 1:
            ch = 1
        elif sp.get("channels"):
            ch = len(sp["channels"])
        else:
            ch = 1  # the early routers and modulators: A's and B's pulses on one shared channel
        return {"medium": medium, "channels": ch}
    return {}


def _layout(run: str, job: Dict[str, Any]) -> Optional[str]:
    lay = job.get("layout")
    if not lay:
        try:
            m = re.search(r"^\|\s*layout\s*\|\s*`?([\w=. -]+?)`?\s*\|", open(os.path.join(ROOT, "data", "runs", f"{run}.md")).read(), re.M)
            lay = m.group(1) if m else None
        except OSError:
            lay = None
    if not lay:
        try:
            head = open(job["_path"][:-5] + ".log", errors="replace").read(3000)
            m = re.search(r"layout=(\w+)", head)
            lay = m.group(1) if m else None
        except (OSError, KeyError):
            lay = None
    if not lay:
        return None
    lay = lay.lower()
    if lay.startswith("curriculum"):
        # one layout first, then random ones: tested on random layouts, unless it never left the first one
        return "fixed" if job.get("stage") == "fixed" else "random"
    if lay.startswith("jitter"):
        return "jittered"
    return "random" if lay.startswith("random") else "fixed" if lay.startswith("fixed") else None


def facts(run: str, job: Dict[str, Any], ckpt: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"layout": _layout(run, job), "medium": None, "channels": None}
    if not ckpt:
        return out
    key = f"{os.path.basename(ckpt)}:{os.path.getmtime(ckpt):.0f}"
    with _lock:
        hit = _load().get(key)
    if hit is None:
        try:
            hit = _from_checkpoint(ckpt)
        except Exception:  # an unreadable checkpoint just gets no medium tags
            hit = {}
        with _lock:
            _load()[key] = hit
            _save()
    out.update({k: hit.get(k) for k in ("medium", "channels")})
    # a medium run with no recorded layout ran on the one built-in layout
    if out["layout"] is None and out["medium"] in ("excitable", "resistive", "resistive, scalar", "field"):
        out["layout"] = "fixed"
    return out
