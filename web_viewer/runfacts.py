"""What each run worked on, for the graph's area tags: its layout (fixed, random or jittered), its medium and how
many channels that medium has.

Generic: the run's experiment says (lab/experiments/<id>/experiment.py run_facts). A run no experiment owns gets
only the layout its job file records. Asking an experiment loads a checkpoint, so each answer is kept on disk until
the checkpoint, the job file, its log, the run's notes or the experiment's code change.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, Optional

from lab import host as lab
from web_viewer.runnotes import ROOT

CACHE = os.path.join(ROOT, "data", ".cache", "run_facts.json")
VERSION = 1
LAYOUTS = ("fixed", "random", "jittered")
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


def _mtime(path: Optional[str]) -> int:
    try:
        return int(os.path.getmtime(path)) if path else 0
    except OSError:
        return 0


def facts(run: str, job: Dict[str, Any], ckpt: Optional[str]) -> Dict[str, Any]:
    job_path = job.get("_path")
    eid = lab.owner_of_run(run)
    if not (eid and lab.has(eid, "run_facts")):
        lay = str(job.get("layout") or "").lower()
        return {"layout": lay if lay in LAYOUTS else None, "medium": None, "channels": None}
    log = job_path[:-5] + ".log" if job_path else None
    notes = os.path.join(ROOT, "data", "runs", f"{run}.md")
    key = ":".join(map(str, (run, lab.stamp(eid), os.path.basename(job_path or ""), os.path.basename(ckpt or ""), _mtime(ckpt), _mtime(job_path),
                             _mtime(log), _mtime(notes))))
    with _lock:
        hit = _load().get(key)
    if hit is None:
        try:
            hit = lab.call(eid, "run_facts", version=lab.version_of(eid, run), run=run, job_path=job_path,
                           ckpt=ckpt)
        except Exception:  # noqa: BLE001 - an experiment that can't answer just gives no tags
            return {"layout": None, "medium": None, "channels": None}
        with _lock:
            for k in [k for k in _mem if k.startswith(f"{run}:")]:  # this run's older answers
                del _mem[k]
            _mem[key] = hit
            _save()
    return {k: hit.get(k) for k in ("layout", "medium", "channels")}
