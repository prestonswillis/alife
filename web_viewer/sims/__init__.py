"""Simulate any past run with the code that trained it.

    from web_viewer.sims import open_sim, describe
    sim = open_sim("data/route_7fae_gen250_0.9922_cov0.250.pt")
    sim.reset("10", layout="fixed"); sim.step(96); rgba, meta = sim.frame()

`describe(path)` says which backend a checkpoint needs without loading it. Backends live in this
package; the original code of each generation is frozen in vendor/ (see scripts/vendor_snapshots.py).
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from .base import Case, Marker, Sim

_DEVICE = None


def device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        if torch.cuda.is_available():
            _DEVICE = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            _DEVICE = torch.device("mps")
        else:
            _DEVICE = torch.device("cpu")
    return _DEVICE


def snapshot(sid: str, module: str):
    """A module from a frozen snapshot, e.g. snapshot("v13_switch", "excitable_ca.routing")."""
    return importlib.import_module(f"web_viewer.sims.vendor.{sid}.{module}")


def _load(path: str) -> Any:
    return torch.load(path, map_location="cpu", weights_only=False)


def _arch(blob: Any) -> str:
    if isinstance(blob, dict):
        spec = blob.get("spec")
        if isinstance(spec, dict) and spec.get("arch"):
            return str(spec["arch"])
    return ""


def detect(path: str, blob: Any) -> Tuple[str, str]:
    """(backend id, family) for a checkpoint."""
    name = os.path.basename(path)
    arch = _arch(blob)
    keys = set(blob) if isinstance(blob, dict) else set()
    spec = blob.get("spec") if isinstance(blob, dict) and isinstance(blob.get("spec"), dict) else {}
    if "/history/" in path.replace(os.sep, "/"):  # runs from before the run/job system, kept in data/history
        if name.startswith("quantum2_"):
            return "quantum2", "Quantum · regulated flow"
        if name.startswith("quantum_"):
            return "quantum", "Quantum · entanglement"
        if name.startswith("cnn_"):
            return "organism", "Organism"
    if arch == "config_plus_run_ca_sink_resistive_v14" and spec.get("task") == "xor":
        return "v14_xor", "V3 variant — three-input XOR"
    if arch == "config_plus_run_ca_sink_resistive_v14" and "b_g" in spec:
        return "v14_subcritical", "V3 variant — subcritical B channel"
    if arch in ("config_plus_run_ca_sink_resistive_v14", "config_plus_run_ca_sink_resistive_v15_lean",
                "config_plus_run_ca_sink_resistive_v16"):
        return "current", "V3 — learned CA switch on a resistive medium"
    if arch == "config_plus_run_ca_sink_shared_v17":
        return ("v17_bistable" if "hill_n" in spec else "v17_shared"), "V3 variant — shared B channel (v17)"
    if arch == "config_plus_run_ca_sink_scalar_v18":
        return "v18_scalar", "V3 variant — scalar conductance (v18)"
    if arch == "config_plus_run_ca_sink_v13":
        return "v13_switch", "V2 — wave switch with a sink (v13)"
    if arch in ("config_plus_run_ca_v12", "single_ca_v10"):
        return "v13_switch", "V2 — wave transistor (" + arch.rsplit("_", 1)[-1] + ")"
    if arch == "config_modulator_v4":
        return "modulator_v4", "Wave transistor — config + modulator"
    if "_waveguide_router" in keys:
        return "waveguide", "Waveguide router"
    if "_learned_ca_excitable" in keys:
        return "v1_xor", "V1 — learned CA with excitable-media interfaces"
    if "_excitable_xor" in keys:
        return "packet_xor", "V1 — learned CA with excitable-media interfaces"
    if "_excitable_mux" in keys:
        return "mux", "Excitable packet multiplexer"
    if name.startswith("cnn_field_"):
        return "field", "Continuous field adder"
    if name.startswith("cnn_es_"):
        return "cargo", "CNN-ES cargo routing"
    return "unknown", "unknown"


def _router(sid: str, cases: str = "active") -> Callable:
    def make(path, blob, dev, family):
        from .router import RouterSim
        mod = snapshot(sid, "excitable_ca.routing") if sid != "current" else importlib.import_module("excitable_ca.routing")
        return RouterSim(path, blob, dev, module=mod, family=family, cases=cases)
    return make


def _lazy(module: str, factory: str) -> Callable:
    def make(path, blob, dev, family):
        return getattr(importlib.import_module(f"web_viewer.sims.{module}"), factory)(path, blob, dev, family)
    return make


BACKENDS: Dict[str, Callable] = {
    "waveguide": _lazy("waveguide", "make"),
    "modulator_v4": _lazy("waveguide", "make"),
    "current": _router("current"),
    "v17_shared": _router("v17_shared"),
    "v17_bistable": _router("v17_bistable"),
    "v18_scalar": _router("v18_scalar"),
    "v13_switch": _lazy("legacy_switch", "make"),

    "v1_xor": _lazy("v1_xor", "make"),
    "mux": _lazy("mux", "make"),
    "field": _lazy("field", "make"),
    "cargo": _lazy("cargo", "make"),
    "v14_xor": _router("v14_xor"),
    "v14_subcritical": _router("v14_subcritical"),
    "organism": _lazy("organism", "make"),
    "quantum": _lazy("quantum", "make_modes"),
    "quantum2": _lazy("quantum", "make_flow"),
}


# Runs whose training code was never committed (no commit, stash or branch holds it). Their weights load,
# but rebuilding the physics from the layer names alone did not reproduce their recorded behaviour, so the
# viewer says so instead of showing a simulation that could be wrong.
UNAVAILABLE: Dict[str, str] = {
    "packet_xor": "the packet-XOR code was never committed and was deleted before V1, so this run can't be replayed",
}  # every backend now has a simulator (see sims/waveguide.py)


class NoSimulator(ValueError):
    pass


def describe(path: str) -> Dict[str, str]:
    blob = _load(path)
    bid, fam = detect(path, blob)
    return {"backend": bid, "family": fam, "arch": _arch(blob)}


def open_sim(path: str, dev: Optional[torch.device] = None) -> Sim:
    blob = _load(path)
    bid, fam = detect(path, blob)
    if bid in UNAVAILABLE:
        raise NoSimulator(f"No simulator: {UNAVAILABLE[bid]}.")
    if bid not in BACKENDS:
        raise NoSimulator(f"No simulator for {os.path.basename(path)}.")
    return BACKENDS[bid](path, blob, dev or device(), fam)
