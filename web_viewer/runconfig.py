"""A run's configuration for the viewer's Configuration pane, and the settings the Explorer compares.

Generic: the run's experiment reads its own files (lab/experiments/<id>/experiment.py run_config: its job file,
log header and checkpoint spec). A run no experiment owns shows only what its job file records. Answers are kept
on disk until the job file, its log, the run's checkpoints or the experiment's code change.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from lab import host as lab

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

CACHE = os.path.join(DATA, ".cache", "run_config.json")
VERSION = 1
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


def _mtime(path: Optional[str]) -> float:
    try:
        return os.path.getmtime(path) if path else 0.0
    except OSError:
        return 0.0


def _from_job(run: str, job_path: Optional[str]) -> Dict[str, Any]:
    """What any job file records: task, warm start, layout, steps."""
    job: Dict[str, Any] = {}
    if job_path and os.path.isfile(job_path):
        try:
            with open(job_path, encoding="utf-8") as f:
                job = json.load(f) or {}
        except (OSError, ValueError):
            job = {}
    rows: List[List[str]] = [["run", run]]
    if job.get("logic"):
        rows.append(["task", str(job["logic"])])
    rows.append(["warm start", str(job.get("source") or "fresh")])
    if job.get("layout"):
        rows.append(["layout", str(job["layout"])])
    if job.get("total"):
        rows.append(["steps", str(job["total"])])
    sections = [{"name": "Run", "rows": rows}]
    return {"sections": sections,
            "settings": {k: v for k, v in rows if k not in ("run", "warm start", "steps")}}


def _config(run: str, job_path: Optional[str]) -> Dict[str, Any]:
    eid = lab.owner_of_run(run)
    if not (eid and lab.has(eid, "run_config")):
        return _from_job(run, job_path)
    log = os.path.splitext(job_path)[0] + ".log" if job_path else None
    # the run's checkpoints are in the key too: the newest one's spec is part of the pane
    ckpts = sorted(f"{os.path.basename(p)}@{int(_mtime(p))}" for p in lab.checkpoints(run))
    key = "|".join(map(str, (run, os.path.basename(job_path or ""), lab.stamp(eid), int(_mtime(job_path)), int(_mtime(log)), *ckpts)))
    with _lock:
        hit = _load().get(key)
    if hit is None:
        try:
            hit = lab.call(eid, "run_config", version=lab.version_of(eid, run), run=run, job_path=job_path,
                           data=DATA)
        except Exception:  # noqa: BLE001 - show what the job file has
            return _from_job(run, job_path)
        with _lock:
            stale = [k for k in _mem if k.startswith(f"{run}|{os.path.basename(job_path or '')}|")]  # this run's older answers
            for k in stale:
                del _mem[k]
            _mem[key] = hit
            _save()
    return hit


def settings(run: str, job_path: Optional[str]) -> Dict[str, str]:
    """The run's settings as the Explorer compares them (label -> value)."""
    return dict(_config(run, job_path).get("settings") or {})


def run_config(run: Optional[str], job_path: Optional[str]) -> Dict[str, Any]:
    if not run or run in ("—", "…"):
        return {"run": None, "sections": []}
    c = _config(run, job_path)
    return {"run": run, "sections": [{"name": s["name"], "rows": [tuple(r) for r in s["rows"]]} for s in c["sections"]],
            "log": os.path.basename(os.path.splitext(job_path)[0] + ".log") if job_path else None}
