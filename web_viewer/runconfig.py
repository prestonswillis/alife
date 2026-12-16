"""A run's configuration for the viewer's Configuration pane.

Combines the job status file (task, layout plan, warm-start source), the header main.py prints at
the top of the job log (grid, batch, lr, curriculum, loss, ...), and the model spec stored in the
run's newest checkpoint.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

_memo: Dict[Tuple[str, float], Any] = {}

# Header keys shown in the Run section; the rest of the header goes in Training.
_RUN_KEYS = ("layout", "curriculum", "grid", "steps", "device")
_LABELS = {
    "hidden": "hidden dim", "warmup": "warmup ticks", "route": "route ticks", "lr": "learning rate",
    "fn_weight": "FN weight", "train_cases": "train cases", "default_g": "default g", "a_init_g": "A init g",
    "lean": "lean", "sharpness": "sharpness", "gradients": "gradients",
}


def _cached(path: str, fn):
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    if key not in _memo:
        try:
            _memo[key] = fn(path)
        except Exception as e:  # unreadable file: show what we have
            _memo[key] = {"_error": str(e)}
    return _memo[key]


def _read_log_header(path: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kv": [], "model": None, "warm": None, "heldout": None}
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [next(f, "") for _ in range(12)]
    for line in lines:
        line = line.strip()
        m = re.match(r"Warm-starting \w+ from (.+)$", line)
        if m:
            out["warm"] = os.path.basename(m.group(1))
        m = re.match(r"Held-out .*?: (\d+) episodes", line)
        if m:
            out["heldout"] = f"{m.group(1)} episodes, random layouts"
        m = re.match(r"Wave \w+ \S+: (.*)$", line)
        if m and not out["kv"]:
            parts = re.split(r"\s(?=[\w-]+=)", m.group(1))
            out["model"] = parts[0].strip()
            for p in parts[1:]:
                k, _, v = p.partition("=")
                out["kv"].append((k, v.strip()))
    return out


def _read_spec(path: str) -> Dict[str, Any]:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    spec = blob.get("spec") if isinstance(blob, dict) else None
    return {"spec": dict(spec) if isinstance(spec, dict) else {}, "gene": blob.get("gene_code"),
            "version": blob.get("version")}


def _newest_ckpt(run: str) -> Optional[str]:
    best, best_gen = None, -1
    for p in glob.glob(os.path.join(DATA, f"route_{run}_gen*.pt")):
        m = re.search(r"_gen(\d+)", os.path.basename(p))
        if m and int(m.group(1)) > best_gen:
            best, best_gen = p, int(m.group(1))
    return best


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return " ".join(map(str, v))
    return str(v)


def run_config(run: Optional[str], job_path: Optional[str]) -> Dict[str, Any]:
    if not run or run in ("—", "…"):
        return {"run": None, "sections": []}
    job: Dict[str, Any] = {}
    if job_path and os.path.isfile(job_path):
        try:
            with open(job_path, encoding="utf-8") as f:
                job = json.load(f) or {}
        except (OSError, ValueError):
            job = {}
    header = None
    if job_path:
        log = os.path.splitext(job_path)[0] + ".log"
        if os.path.isfile(log):
            header = _cached(log, _read_log_header)
    ckpt = _newest_ckpt(run)
    model = _cached(ckpt, _read_spec) if ckpt else None

    kv = dict(header["kv"]) if header and "kv" in header else {}
    run_rows: List[Tuple[str, str]] = [("run", run)]
    if job.get("logic"):
        run_rows.append(("task", str(job["logic"])))
    source = (header or {}).get("warm") or job.get("source")
    run_rows.append(("warm start", source or "fresh"))
    for k in _RUN_KEYS:
        if k in kv:
            run_rows.append((k, kv[k]))
        elif k == "layout" and job.get("layout"):
            run_rows.append(("layout", str(job["layout"])))
        elif k == "steps" and job.get("total"):
            run_rows.append(("steps", str(job["total"])))
    if (header or {}).get("heldout"):
        run_rows.append(("held-out test", header["heldout"]))

    spec = (model or {}).get("spec") or {}
    # Header keys that repeat a spec field are shown once, under Model.
    in_spec = {"hidden": "hidden_dim", "warmup": "warmup_steps", "route": "route_steps",
               "default_g": "default_g", "a_init_g": "a_init_g", "sharpness": "final_sharpness"}
    train_rows = [(_LABELS.get(k, k.replace("_", " ")), v) for k, v in kv.items()
                  if k not in _RUN_KEYS and in_spec.get(k) not in spec]
    if not kv and not spec:  # no log, no checkpoint: fall back to what the status file recorded
        train_rows = [(_LABELS.get(k, k), _fmt(job[k])) for k in ("default_g", "a_init_g") if k in job]

    model_rows: List[Tuple[str, str]] = []
    if header and header.get("model"):
        model_rows.append(("model", header["model"]))
    if model and "spec" in model:
        for k, v in model["spec"].items():
            if k == "task" or (k == "arch" and model_rows):
                continue  # task is under Run; arch is already in the model line
            model_rows.append((k.replace("_", " "), _fmt(v)))
        if model.get("gene"):
            model_rows.append(("gene code", str(model["gene"])))

    sections = [{"name": "Run", "rows": run_rows}]
    if train_rows:
        sections.append({"name": "Training", "rows": train_rows})
    if model_rows:
        sections.append({"name": "Model" + (f" · gen {re.search(r'_gen(\d+)', ckpt).group(1)}" if ckpt else ""),
                         "rows": model_rows})
    return {"run": run, "sections": sections,
            "log": os.path.basename(os.path.splitext(job_path)[0] + ".log") if job_path else None}
