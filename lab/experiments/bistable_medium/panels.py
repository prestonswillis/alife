"""What this experiment shows beside the sim: its training progress and its evaluations. Its own copy."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
GREEN, BLUE, PINK, VIOLET, GREY, AMBER = "#3dd68c", "#58a6ff", "#fb7185", "#c084fc", "#8b949e", "#fbbf24"


# -- training -------------------------------------------------------------------------------------------------
def _hist(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The status file's held-out history, by field (rows written by code/excitable_ca/routing.py)."""
    out = []
    for r in d.get("hist") or []:
        if not isinstance(r, (list, tuple)) or len(r) < 6:
            continue
        q10, q11, tl = (r[7], r[9], r[10]) if len(r) >= 11 else (r[6], r[7], r[8]) if len(r) >= 9 else (None, None, None)
        out.append({"step": int(r[0]), "cases": float(r[1]), "bce": float(r[2]), "cov": float(r[3]),
                    "q10": q10, "q11": q11, "train_loss": tl})
    return out


def _chart(label, x, series, lo=0.0, hi=1.05):
    return {"label": label, "x": x, "min": lo, "max": hi, "series": series}


def _verdict(h: List[Dict[str, Any]], cov) -> Dict[str, str]:
    last = next((r for r in reversed(h) if r["q10"] is not None), None)
    if not last:
        return {"text": "waiting for the first held-out test", "tone": "muted"}
    solved = sum(1 for k in ("q10", "q11") if float(last[k]) >= 0.99)
    now = f"latest held-out test: 10 → P {float(last['q10']):.2f}, 11 → S {float(last['q11']):.2f}"
    if solved < 2:
        return {"text": f"{now} ({solved}/2 solved)", "tone": "warn" if solved else "bad"}
    return {"text": f"{now}: solved (coverage {float(cov or 0):.2f})", "tone": "good"}


def train_panel(status: str, log: Optional[str] = None) -> Dict[str, Any]:
    d = json.load(open(status))
    if not log:  # f7ff's log is kept here (restored from commit 9ab59b1); data/jobs no longer has it
        kept = os.path.join(HERE, "logs", os.path.basename(status)[:-5] + ".log")
        log = kept if os.path.isfile(kept) else None
    h = _hist(d)
    x = [r["step"] for r in h]
    num = lambda v, f="{:.3f}": f.format(float(v)) if v is not None else "—"  # noqa: E731
    return {
        "stats": [{"label": "step", "value": f"{d.get('gen', 0)}/{d.get('total', 0)}"},
                  {"label": "cases", "value": num(d.get("best")), "score": d.get("best")},
                  {"label": "cover", "value": num(d.get("deps"))},
                  {"label": "loss", "value": num(d.get("train_loss"))}],
        "verdict": _verdict(h, d.get("deps")),
        "charts": [
            _chart("Held-out / coverage", x, [{"label": "cases", "color": GREEN, "fill": True, "data": [r["cases"] for r in h]},
                                              {"label": "cov", "color": BLUE, "data": [r["cov"] for r in h]}]),
            _chart("Case 10 / 11", x, [{"label": "10 → P", "color": PINK, "data": [r["q10"] for r in h]},
                                       {"label": "11 → S", "color": VIOLET, "data": [r["q11"] for r in h]}], -0.03),
            _chart("BCE", x, [{"label": "test", "color": GREEN, "fill": True, "data": [r["bce"] for r in h]},
                              {"label": "train", "color": GREY, "data": [r["train_loss"] for r in h]}], 0.0, None),
        ] + _extra_charts(log),
    }


_MEDIUM = re.compile(r"Step (\d+)/\d+.*?medium t=([\d.]+) n=([\d.]+) g_max=([\d.]+) beacon_g=([\d.]+)")


def _extra_charts(log: Optional[str]) -> List[Dict[str, Any]]:
    """The bistable ramp, from the training log: how far the medium has moved toward n = 2."""
    try:
        text = open(log, errors="replace").read() if log else ""
    except OSError:
        text = ""
    rows = [tuple(float(v) for v in m.groups()) for m in _MEDIUM.finditer(text)]
    if not rows:
        return []
    x = [int(r[0]) for r in rows]
    return [_chart("Medium ramp (t: 0 resistive → 1 bistable)", x, [
        {"label": "t", "color": AMBER, "fill": True, "data": [r[1] for r in rows]},
        {"label": "n − 1", "color": PINK, "data": [r[2] - 1 for r in rows]},
        {"label": "g_max / 2", "color": BLUE, "data": [r[3] / 2 for r in rows]}])]


# -- evaluations ----------------------------------------------------------------------------------------------
SECTIONS = ["Held-out", "Ablations", "B spread radius", "Grid size", "Port threshold", "Long run", "Other"]
# the parts of this model the fresh test can switch off (code/scripts/eval_fresh.py flags)
# (f7ff trained without run-time θ: no run θ ablation)
ABLATIONS = [("ablate", "--ablate-config", "no config CA"), ("ablate_run", "--ablate-run", "no run CA"),
             ("ablate_b", "--ablate-b", "no B"), ("ablate_b-spread", "--ablate-b-spread", "no B spread"),
             ("ablate_run-g", "--ablate-run-g", "no run g"), ("ablate_cfg-theta", "--ablate-cfg-theta", "no config θ")]
FRESH = "scripts/eval_fresh.py"  # this experiment's fixed copy
GENERALIZE = "code/scripts/eval_generalize.py"


def eval_suite(ckpt: str, run: str, data: str) -> List[Dict[str, Any]]:
    """Every evaluation of this experiment, in order: label, section, argv (scripts in this folder), output."""
    m = re.search(r"_gen(\d+)_", os.path.basename(ckpt))
    tag = f"_gen{m.group(1)}" if m else ""
    out = lambda kind, name: os.path.join(data, f"{kind}_{run}{tag}_{name}.json")  # noqa: E731
    steps = [{"label": "held-out", "section": "Held-out", "argv": [FRESH, ckpt, "--n", "1024"], "out": out("eval", "fresh")}]
    for key, flag, label in ABLATIONS:
        steps.append({"label": label, "section": "Ablations", "argv": [FRESH, ckpt, "--n", "1024", flag], "out": out("eval", key)})
    for r in (4, 8, 16, 24):
        steps.append({"label": f"B radius {r}", "section": "B spread radius",
                      "argv": [FRESH, ckpt, "--n", "1024", "--b-spread-radius", str(r)], "out": out("eval", f"bradius{r}")})
    for g in (48, 64, 96, 128):
        steps.append({"label": f"grid {g}", "section": "Grid size",
                      "argv": [FRESH, ckpt, "--n", "512", "--grid-size", str(g)], "out": out("gen", f"grid{g}")})
    steps.append({"label": "threshold", "section": "Port threshold", "argv": [GENERALIZE, ckpt, "threshold", "--n", "256"],
                  "out": out("gen", "threshold")})
    steps.append({"label": "long run", "section": "Long run", "argv": [GENERALIZE, ckpt, "long", "--n", "256"],
                  "out": out("gen", "long")})
    for s in steps:
        s["argv"] += ["--json", s["out"]]
        s["data"] = "shared"  # these scripts only write their --json file
    return steps


COLUMNS = [{"key": "cases", "label": "Cases", "title": "Episodes fully right"},
           {"key": "case10", "label": "10", "title": "Case 10 (pass to P)"},
           {"key": "case11", "label": "11", "title": "Case 11 (divert to S)"}]


def _cells(d):
    return {c["key"]: d.get({"cases": "cases"}.get(c["key"], c["key"])) for c in COLUMNS}


def eval_rows(run: str, files: List[str]) -> Dict[str, Any]:
    """This run's results, from the files its suite writes (and older ones of the same shape)."""
    rows = []
    for p in files:
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        stem = os.path.basename(p)[:-5]
        m = re.match(rf"(eval|gen)_{run}(?:_gen(\d+))?_?(.*)$", stem)
        if not m or not isinstance(d, dict):
            continue
        gen = int(m.group(2)) if m.group(2) else _gen(d.get("checkpoint"))
        suffix = m.group(3)
        base = {"gen": gen, "file": os.path.basename(p), "n": d.get("n_episodes", d.get("n"))}
        if isinstance(d.get("by_threshold"), dict):
            for i, (k, c) in enumerate(d["by_threshold"].items()):
                rows.append({**base, "section": "Port threshold", "name": f"θ {k}", "order": i, "cells": _cells(c)})
        elif isinstance(d.get("by_window"), dict):
            for i, (k, c) in enumerate(d["by_window"].items()):
                rows.append({**base, "section": "Long run", "name": f"ticks {k}", "order": i, "cells": _cells(c)})
        elif suffix in ("", "fresh"):
            rows.append({**base, "section": "Held-out", "name": "held-out", "order": 0, "cells": _cells(d)})
        elif any(suffix == k for k, _, _ in ABLATIONS):
            i = [k for k, _, _ in ABLATIONS].index(suffix)
            rows.append({**base, "section": "Ablations", "name": ABLATIONS[i][2], "order": i, "cells": _cells(d)})
        elif re.fullmatch(r"bradius(\d+)", suffix):
            r = int(suffix[7:])
            rows.append({**base, "section": "B spread radius", "name": f"radius {r}", "order": r, "cells": _cells(d)})
        elif re.fullmatch(r"grid(\d+)", suffix):
            g = int(suffix[4:])
            rows.append({**base, "section": "Grid size", "name": f"{g}×{g}", "order": g, "cells": _cells(d)})
        elif "smoke" not in suffix:
            rows.append({**base, "section": "Other", "name": suffix.replace("_", " "), "order": 0, "cells": _cells(d)})
    rows.sort(key=lambda r: (SECTIONS.index(r["section"]), -(r["gen"] or 0), r["order"], r["name"]))
    return {"sections": SECTIONS, "columns": COLUMNS, "rows": rows}


def _gen(ckpt) -> Optional[int]:
    m = re.search(r"_gen(\d+)_", os.path.basename(str(ckpt or "")))
    return int(m.group(1)) if m else None
