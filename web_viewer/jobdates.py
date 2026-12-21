"""When each training job ran, from data that travels with the repo.

A file's modification time can't say: git doesn't keep it, so in a fresh clone every job looks equally new and the
Explorer links and orders runs at random. A job launched now records its own "created" time in its job file; the
jobs from before that have theirs in data/job_dates.json (tracked by git: {"jobs": {job: time}, "runs": {run: start}})."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "data", "job_dates.json")
_mem: Dict[str, Any] = {"m": None, "d": {}}


def stamp() -> int:
    try:
        return os.stat(PATH).st_mtime_ns
    except OSError:
        return 0


def _recorded() -> Dict[str, Any]:
    m = stamp()
    if _mem["m"] != m:
        try:
            with open(PATH, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        _mem.update(m=m, d=d if isinstance(d, dict) else {})
    return _mem["d"]


def job_date(path: str, job: Dict[str, Any]) -> float:
    """The time that orders this job among the others: recorded, else its own "created", else the file's."""
    t = (_recorded().get("jobs") or {}).get(os.path.basename(path)[:-5]) or job.get("created")
    try:
        return float(t) if t else os.path.getmtime(path)
    except (TypeError, ValueError):
        return os.path.getmtime(path)


def run_started(run: str, job: Dict[str, Any]) -> Optional[float]:
    """When this run began, or None when nothing recorded it."""
    t = (_recorded().get("runs") or {}).get(run) or job.get("created")
    try:
        return float(t) if t else None
    except (TypeError, ValueError):
        return None
