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
    hist = d.get("hist") or []  # [step, score, success, rmsd, seam, loss]
    xs = [r[0] for r in hist]
    best = d.get("best")
    return {"stats": [{"label": "step", "value": f"{d.get('gen', 0)}/{d.get('total', '—')}"},
                      {"label": "best shape", "value": f"{100 * float(best):.1f}%" if best is not None else "—"}],
            "verdict": {"text": ("shape: 1 − error from the open tube (in radii); rolled: error < 0.1, 95% of the tube covered"
                                 if int((d.get("settings") or {}).get("grow", 0)) == 1 else
                                 "shape: 1 − error from a cylinder (in radii); folded: grown to full size, error < 0.1, seam closed"
                                 if int((d.get("settings") or {}).get("grow", 0)) == 2 else
                                 "shape: 1 − error from a cylinder (in radii); folded: error < 0.1 and seam closed"
                                 if int((d.get("settings") or {}).get("grow", 0)) == 3
                                 and (d.get("settings") or {}).get("score", "pair") not in ("plane", "surface") else
                                 "shape: 1 − fit error to the tube (in radii); folded: error < 0.1 and 95% of the tube covered"
                                 if int((d.get("settings") or {}).get("grow", 0)) == 3 else
                                 "shape: 1 − error from a cylinder (in radii); folded: error < 0.1 and seam closed"
                                 if (d.get("settings") or {}).get("target", "cylinder") == "cylinder" else
                                 "shape: 1 − fit error to the scan (in its size); fitted: error < 0.07"),
                        "tone": "muted"},
            "charts": [{"label": "Held-out", "x": xs, "min": 0, "max": 1, "series": [
                {"label": "shape", "color": "#3dd68c", "fill": True, "data": [r[1] for r in hist]},
                {"label": "folded", "color": "#fbbf24", "data": [r[2] for r in hist]}]},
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
COLUMNS = [{"key": "cases", "label": "Folded", "title": "Starts that end as a closed cylinder (95% CI)"},
           {"key": "rmsd", "label": "Error", "title": "Mean distance from a cylinder, in radii (± sd)"},
           {"key": "seam", "label": "Seam", "title": "Mean gap between the two long edges, in cell spacings (1 = closed)"}]


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    out = os.path.join(data, f"eval_{run}_gen{m.group(1) if m else 0}_fold.json")
    return [{"label": "held-out", "section": "Held-out", "argv": ["code/scripts/eval_heldout.py", ckpt, "--out", out],
             "out": out, "data": "shared"}]


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    rows = []
    for p in files:
        if not re.match(rf"eval_{run}_gen\d+_fold\.json$", os.path.basename(p)):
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
                                   "seam": {"text": f"{100 * c['coverage'][0]:.0f}% covered" if d.get("grow") == 1
                                            else f"{c['seam'][0]:.2f}"}}})
    rows.sort(key=lambda r: (-(r["gen"] or 0), r["order"]))
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
