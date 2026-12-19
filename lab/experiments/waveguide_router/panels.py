"""What this experiment shows beside the sim: its training progress and its evaluation. Its own copy.

Evaluation: kit/replay_eval.py (lab/kit/) plays every case to its end with this experiment's code and records the
model's own verdict (and, where the code has one, training's own score)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

_GEN = re.compile(r"(?:Generation|Gen|gen|Step|step)\s+(\d+)\s*/\s*(\d+)")
_BEST = re.compile(r"(?:[Bb]est(?: fitness)?[^:=\d-]*[:=]\s*)(-?[\d.]+)")


def train_panel(status: str, log: Optional[str] = None) -> Dict[str, Any]:
    """From the job's status file and its log: steps (or generations) and the best score each reported."""
    d = {}
    try:
        d = json.load(open(status))
    except (OSError, ValueError):
        pass
    try:
        text = open(log, errors="replace").read() if log else ""
    except OSError:
        text = ""
    xs, best, cur = [], [], None
    for line in text.splitlines():
        m = _GEN.search(line)
        if m:
            cur = int(m.group(1))
        b = _BEST.search(line)
        if b and cur is not None:
            xs.append(cur)
            best.append(float(b.group(1)))
    gen, total = d.get("gen", xs[-1] if xs else 0), d.get("total", "—")
    top = d.get("best", max(best) if best else None)
    return {"stats": [{"label": "step", "value": f"{gen}/{total}"},
                      {"label": "best", "value": f"{float(top):.3f}" if top is not None else "—"}],
            "verdict": {"text": d.get("notes") or "", "tone": "muted"},
            "charts": [{"label": "Best score", "x": xs, "min": None, "max": None,
                        "series": [{"label": "best", "color": "#3dd68c", "fill": True, "data": best}]}] if best else []}


SECTIONS = ["Replay"]
COLUMNS = [{"key": "result", "label": "Result", "title": "The model's own verdict, or training's own score"},
           {"key": "want", "label": "Wanted", "title": "What should happen (or the score saved with the checkpoint)"}]


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    out = os.path.join(data, f"eval_{run}{'_gen' + m.group(1) if m else ''}_replay.json")
    return [{"label": "replay every case", "section": "Replay", "argv": ["kit/replay_eval.py", ckpt, "--json", out],
             "out": out, "data": "shared"}]


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    rows = []
    for p in files:
        if not re.match(rf"eval_{run}(_gen\d+)?_replay\.json$", os.path.basename(p)):
            continue
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        m = re.search(r"_gen(\d+)_", os.path.basename(p))
        base = {"section": "Replay", "gen": int(m.group(1)) if m else None, "n": 1, "file": os.path.basename(p)}
        for i, c in enumerate(d.get("cases", [])):
            ok = c.get("correct")
            rows.append({**base, "name": f"case {c['id']}", "order": i,
                         "cells": {"result": {"text": "right" if ok else "wrong" if ok is False else "—",
                                              "tip": json.dumps(c.get("outcome"))[:200]},
                                   "want": {"text": c.get("label", "")}}})
        if d.get("fitness") is not None:
            rows.append({**base, "name": "score", "order": 99,
                         "cells": {"result": {"text": f"{d["fitness"]:,.0f}" if float(d["fitness"]).is_integer() else f"{d["fitness"]:,.3f}"},
                                   "want": {"text": f"{d['saved']:,.2f}" if d.get("saved") is not None else "—"}}})
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
