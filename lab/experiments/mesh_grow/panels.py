"""This experiment's training panel (from its job file's history) and evaluations (scripts/eval_heldout.py)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional


def train_panel(status: str, log: Optional[str] = None) -> Dict[str, Any]:
    try:
        d = json.load(open(status))
    except (OSError, ValueError):
        d = {}
    hist = d.get("hist") or []  # [step, score, success, fit, faces, loss]
    xs = [r[0] for r in hist]
    best = d.get("best")
    return {"stats": [{"label": "step", "value": f"{d.get('gen', 0)}/{d.get('total', '—')}"},
                      {"label": "best shape", "value": f"{100 * float(best):.1f}%" if best is not None else "—"},
                      {"label": "triangles", "value": f"{hist[-1][4]:.0f}" if hist else "—"}],
            "verdict": {"text": "shape: 1 − fit error to the " + (
                                 "capped cylinder (in radii)" if (d.get("settings") or {}).get("target", "cylinder") == "cylinder"
                                 else "scanned figure (in its size)") + (
                                 ", surface to surface" if (d.get("settings") or {}).get("score") == "surface" else "")
                                 + "; shaped: error < 0.1",
                        "tone": "muted"},
            "charts": [{"label": "Held-out", "x": xs, "min": 0, "max": 1, "series": [
                {"label": "shape", "color": "#3dd68c", "fill": True, "data": [r[1] for r in hist]},
                {"label": "shaped", "color": "#fbbf24", "data": [r[2] for r in hist]}]},
                       {"label": "Loss", "x": xs, "min": 0, "max": None, "series": [
                {"label": "train", "color": "#9ca3af", "fill": True, "data": [_num(r[-1]) for r in hist]}]}] if hist else []}


def _num(v):
    """A loss for the chart: None for a missing one (step 0 has none; NaN can't be sent to the page)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


SECTIONS = ["Held-out"]
COLUMNS = [{"key": "cases", "label": "Shaped", "title": "Starts that end within 0.1 radii of the capped cylinder (95% CI)"},
           {"key": "rmsd", "label": "Error", "title": "Mean fit error, in radii (± sd)"},
           {"key": "faces", "label": "Triangles", "title": "Mean number of triangles at the end"}]


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    out = os.path.join(data, f"eval_{run}_gen{m.group(1) if m else 0}_grow.json")
    return [{"label": "held-out", "section": "Held-out", "argv": ["code/scripts/eval_heldout.py", ckpt, "--out", out],
             "out": out, "data": "shared"}]


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    rows = []
    for p in files:
        if not re.match(rf"eval_{run}_gen\d+_grow\.json$", os.path.basename(p)):
            continue
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        gen = int(re.search(r"_gen(\d+)_", os.path.basename(p)).group(1))
        for i, (name, c) in enumerate(d.get("conditions", {}).items()):
            s, lo, hi = c["cases"]
            rows.append({"section": "Held-out", "gen": gen, "n": d.get("n"), "file": os.path.basename(p),
                         "name": name, "order": i, "cases": c["cases"],
                         "cells": {"cases": {"text": f"{100 * s:.1f}%", "tip": f"95% CI {100 * lo:.1f}–{100 * hi:.1f}%"},
                                   "rmsd": {"text": f"{c['rmsd'][0]:.3f}", "tip": f"sd {c['rmsd'][1]:.3f}"},
                                   "faces": {"text": f"{c['faces'][0]:.0f}"}}})
    rows.sort(key=lambda r: (-(r["gen"] or 0), r["order"]))
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
