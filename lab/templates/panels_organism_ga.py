"""What this experiment shows beside the sim: its GA's progress and its evaluation. Its own copy."""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_GEN = re.compile(r"Generation (\d+)/(\d+)")
_BEST = re.compile(r"Best fitness \(cell count\): ([\d.]+)")
_ONE = re.compile(r"CNN \d+: fitness \(cell count\) = ([\d.]+)")


def train_panel(status: str, log: Optional[str] = None) -> Dict[str, Any]:
    """From the GA's own printout: each generation's best and mean fitness (cell-ticks)."""
    try:
        text = open(log or status, errors="replace").read()
    except OSError:
        text = ""
    gens, best, mean, total, cur = [], [], [], 0, []
    for line in text.splitlines():
        m = _GEN.search(line)
        if m:
            cur, total = [], int(m.group(2))
            gens.append(int(m.group(1)))
            continue
        m = _ONE.search(line)
        if m:
            cur.append(float(m.group(1)))
            continue
        m = _BEST.search(line)
        if m and gens:
            best.append(float(m.group(1)))
            mean.append(sum(cur) / len(cur) if cur else None)
    top = max(best) if best else None
    return {
        "stats": [{"label": "generation", "value": f"{gens[-1] if gens else 0}/{total}"},
                  {"label": "best", "value": f"{top:,.0f}" if top is not None else "—"}],
        "verdict": {"text": "cell-ticks: cells alive, summed over the episode", "tone": "muted"},
        "charts": [{"label": "Fitness (cell-ticks)", "x": gens[:len(best)], "min": 0, "max": None, "series": [
            {"label": "best", "color": "#3dd68c", "fill": True, "data": best},
            {"label": "mean", "color": "#8b949e", "data": mean}]}],
    }


SECTIONS = ["Replay"]
COLUMNS = [{"key": "replayed", "label": "Replayed", "title": "Training's own score, replayed with this code"},
           {"key": "saved", "label": "Saved", "title": "The score in the checkpoint's file name"}]


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    out = os.path.join(data, f"eval_{run}{'_gen' + m.group(1) if m else ''}_score.json")
    return [{"label": "replay score", "section": "Replay", "argv": ["scripts/score.py", ckpt, "--json", out],
             "out": out, "data": "shared"}]


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    rows = []
    for p in files:
        if not re.match(rf"eval_{run}(_gen\d+)?_score\.json$", os.path.basename(p)):
            continue
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        m = re.search(r"_gen(\d+)_", os.path.basename(p))
        rows.append({"section": "Replay", "name": "score", "gen": int(m.group(1)) if m else None, "n": 1,
                     "file": os.path.basename(p), "order": 0,
                     "cells": {"replayed": {"text": f"{d['replayed']:,.0f}"}, "saved": {"text": f"{d['saved']:,.0f}"}}})
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}
