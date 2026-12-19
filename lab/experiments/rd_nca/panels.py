"""This experiment's training panel (from its job file's history) and evaluations (rd_nca.evaluate)."""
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
    hist = d.get("hist") or []  # [step, success, loss, outside, inside]
    xs = [r[0] for r in hist]
    best = d.get("best")
    return {"stats": [{"label": "step", "value": f"{d.get('gen', 0)}/{d.get('total', '—')}"},
                      {"label": "best success", "value": f"{100 * float(best):.1f}%" if best is not None else "—"}],
            "verdict": {"text": "held-out success: spots kept inside the disc, none outside", "tone": "muted"},
            "charts": [{"label": "Held-out", "x": xs, "min": 0, "max": 1, "series": [
                {"label": "success", "color": "#3dd68c", "fill": True, "data": [r[1] for r in hist]},
                {"label": "spots inside (rel.)", "color": "#fbbf24", "data": [min(1.5, r[4]) for r in hist]},
                {"label": "spots outside", "color": "#fb7185", "data": [r[3] for r in hist]}]}] if hist else []}


SECTIONS = ["Held-out"]
COLUMNS = [{"key": "success", "label": "Success", "title": "Episodes with the disc's spots kept and none outside (95% CI)"},
           {"key": "inside", "label": "Inside", "title": "Spot density in the disc, relative to the medium's own"},
           {"key": "outside", "label": "Outside", "title": "Fraction of cells outside the disc in spots"}]


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    out = os.path.join(data, f"eval_{run}_gen{m.group(1) if m else 0}_heldout.json")
    return [{"label": "held-out vs references", "section": "Held-out",
             "argv": ["scripts/eval_heldout.py", ckpt, "--out", out], "out": out, "data": "shared"}]


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    rows = []
    for p in files:
        if not re.match(rf"eval_{run}_gen\d+_heldout\.json$", os.path.basename(p)):
            continue
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        gen = int(re.search(r"_gen(\d+)_", os.path.basename(p)).group(1))
        for i, (name, a) in enumerate(d.get("arms", {}).items()):
            s, lo, hi = a["success"]
            rows.append({"section": "Held-out", "gen": gen, "n": d.get("n"), "file": os.path.basename(p),
                         "name": name, "order": i, "cases": s if name == "trained NCA" else None,
                         "cells": {"success": {"text": f"{100 * s:.1f}%", "tip": f"95% CI {100 * lo:.1f}–{100 * hi:.1f}%"},
                                   "inside": {"text": f"{a['inside']:.2f}"},
                                   "outside": {"text": f"{100 * a['outside']:.2f}%"}}})
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
