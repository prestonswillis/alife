"""This experiment's training panel (from its job file's history) and evaluations (nca_xor.evaluate)."""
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
    hist = d.get("hist") or []  # [step, cases, loss, layouts, q00, q01, q10, q11]
    xs = [r[0] for r in hist]
    best = d.get("best")
    return {"stats": [{"label": "step", "value": f"{d.get('gen', 0)}/{d.get('total', '—')}"},
                      {"label": "best cases", "value": f"{100 * float(best):.1f}%" if best is not None else "—"}],
            "verdict": {"text": "held-out cases: P right on new layouts (chance 50%)", "tone": "muted"},
            "charts": [{"label": "Held-out", "x": xs, "min": 0, "max": 1, "series": [
                {"label": "cases", "color": "#3dd68c", "fill": True, "data": [r[1] for r in hist]},
                {"label": "layouts solved", "color": "#fbbf24", "data": [r[3] for r in hist]},
                {"label": "case 11", "color": "#fb7185", "data": [r[7] for r in hist]}]}] if hist else []}


SECTIONS = ["Held-out"]
COLUMNS = [{"key": "cases", "label": "Cases", "title": "Episodes with P right (95% CI)"},
           {"key": "layouts", "label": "Layouts", "title": "Layouts with all four cases right"},
           {"key": "q11", "label": "11", "title": "Case 11: both on, P must stay off"}]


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
            s, lo, hi = a["cases"]
            rows.append({"section": "Held-out", "gen": gen, "n": d.get("n"), "file": os.path.basename(p),
                         "name": name, "order": i, "cases": s if name == "trained NCA" else None,
                         "cells": {"cases": {"text": f"{100 * s:.1f}%", "tip": f"95% CI {100 * lo:.1f}–{100 * hi:.1f}%"},
                                   "layouts": {"text": f"{100 * a['layouts'][0]:.1f}%"},
                                   "q11": {"text": f"{100 * a['q11'][0]:.1f}%"}}})
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
