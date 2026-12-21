"""Train / runs panel helpers: job files, their checkpoints, the Library.

Generic: what a run trains for, its cases and its verdict come from its experiment (lab/experiments/<id>/
experiment.py train_panel, in the panel's "lab" field), never from here."""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from lab import host as lab
from web_viewer import jobdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
JOBS_DIR = os.path.join(DATA, "jobs")
LIBRARY_DIR = os.path.join(DATA, "library")
LIBRARY_INDEX = os.path.join(LIBRARY_DIR, "index.json")

CHECKPOINT_NAME_PATTERN = lab.CKPT_NAME  # <prefix>_<run>_gen<N>[_<score>...].pt


_started_memo: Dict[int, Any] = {}


def _proc_started(pid: int) -> Optional[float]:
    """When process pid started (epoch seconds), or None if unknown."""
    import subprocess
    from datetime import datetime
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=2).stdout.strip()
        return datetime.strptime(" ".join(out.split()), "%a %b %d %H:%M:%S %Y").timestamp() if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _pid_alive(pid: Any, job_path: Optional[str] = None) -> bool:
    """Is the job's process running? With job_path, also that this process is the job's: a job file that
    still says "running" after its process died must not come back to life when the system reuses its pid
    for another process (that one started after the job last wrote its file)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass
    except OSError:
        return False
    if job_path:
        try:
            mtime = os.path.getmtime(job_path)
        except OSError:
            return True
        hit = _started_memo.get(pid)
        if hit is None or time.time() - hit[1] > 30:
            hit = (_proc_started(pid), time.time())
            _started_memo[pid] = hit
        started = hit[0]
        if started is not None and started > mtime + 120:
            return False  # the pid now belongs to a process that started after this job went quiet
    return True


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


# ---- parse-once memo: a job/library file is only re-read when its mtime or size changes ----
_json_memo: Dict[str, Tuple[Tuple[int, int], Any]] = {}


def _file_sig(path: str) -> Optional[Tuple[int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _load_json_cached(path: str) -> Any:
    """json.load with a memo keyed on (mtime, size). Raises like json.load on bad files."""
    sig = _file_sig(path)
    if sig is None:
        raise OSError(f"missing: {path}")
    hit = _json_memo.get(path)
    if hit is not None and hit[0] == sig:
        return hit[1]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    _json_memo[path] = (sig, data)
    return data


_panel_memo: Dict[str, Tuple[Tuple[int, int], Dict[str, Any], str]] = {}


def panel_from_job(path: str) -> Dict[str, Any]:
    """Cached by file (mtime, size); pid liveness is re-checked on every call."""
    sig = _file_sig(path)
    hit = _panel_memo.get(path)
    if sig is not None and hit is not None and hit[0] == sig:
        panel = dict(hit[1])
        raw_status = hit[2]
    else:
        panel = _panel_from_job_uncached(path)
        raw_status = panel.get("_raw_status", panel.get("status"))
        if sig is not None:
            _panel_memo[path] = (sig, dict(panel), raw_status)
    panel.pop("_raw_status", None)
    panel["alive"] = _pid_alive(panel.get("pid"), path)
    panel["status"] = "stopped" if raw_status in ("starting", "running") and not panel["alive"] else raw_status
    return panel


def _panel_from_job_uncached(path: str) -> Dict[str, Any]:
    panel: Dict[str, Any] = {
        "run": "—", "status": "starting", "gen": 0, "total": 0,
        "best": 0.0, "hist": [], "notes": "", "kind": None, "logic": None, "path": path, "pid": None, "alive": False,
        "stage": None, "layout": None, "source": None,
    }
    try:
        data = _load_json_cached(path)
    except (OSError, json.JSONDecodeError):
        return panel
    if not isinstance(data, dict):
        return panel
    for key in ("run", "status", "notes", "kind", "stage", "layout", "source"):
        if data.get(key) is not None:
            panel[key] = str(data[key])
    panel["_raw_status"] = panel["status"]
    panel["logic"] = data.get("logic")
    panel["pid"] = data.get("pid")
    panel["alive"] = _pid_alive(data.get("pid"), path)
    if panel["status"] in ("starting", "running") and not panel["alive"]:
        panel["status"] = "stopped"
    for key in ("gen", "total"):
        if key in data:
            try:
                panel[key] = int(data[key])
            except (TypeError, ValueError):
                pass
    for key in ("best",):
        if key in data:
            try:
                panel[key] = float(data[key])
            except (TypeError, ValueError):
                pass
    # Every job's history row starts [step, score, ...]; what follows is the experiment's own (its train_panel).
    hist = []
    for row in data.get("hist") or []:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        try:
            hist.append([int(row[0]), float(row[1])])
        except (TypeError, ValueError):
            continue
    panel["hist"] = hist
    return _json_safe(panel)


_gen_cache: Dict[str, Any] = {"t": 0.0, "by_run": {}}


def indexed_gens(run_id: str, hist: Optional[List] = None, limit: int = 200) -> List[Dict[str, Any]]:
    try:
        dir_sig = os.stat(DATA).st_mtime_ns  # changes when files are added/removed/renamed
    except OSError:
        dir_sig = 0
    now = time.time()
    if dir_sig != _gen_cache.get("sig") or now - float(_gen_cache["t"]) >= 30.0:
        _gen_cache["sig"] = dir_sig
        by_run: Dict[str, Dict[int, Tuple[float, str]]] = {}
        if os.path.isdir(DATA):
            for name in os.listdir(DATA):
                m = CHECKPOINT_NAME_PATTERN.match(name)
                if not m:
                    continue
                try:
                    fit = float(m.group(3)) if m.group(3) else 0.0
                except ValueError:
                    fit = 0.0
                r, g = m.group(1), int(m.group(2))
                path = os.path.join(DATA, name)
                prev = by_run.setdefault(r, {}).get(g)
                if prev is None or fit > prev[0]:
                    by_run[r][g] = (fit, path)
        _gen_cache["t"] = now
        _gen_cache["by_run"] = by_run

    files = _gen_cache["by_run"].get(run_id, {})
    hist_by_gen = {int(h[0]): h for h in (hist or []) if isinstance(h, (list, tuple)) and h}
    rows = []
    for g in sorted(files):
        h = hist_by_gen.get(g)
        fit_file, path = files[g]
        fit = float(h[1]) if h is not None else float(fit_file or 0.0)
        rows.append({"gen": g, "fit": fit, "path": path, "id": f"{run_id}-{g}", "name": os.path.basename(path)})
    if limit and len(rows) > limit:
        rows = rows[-limit:]
    return _json_safe(rows)


def listed(job: Dict[str, Any], alive: bool = False) -> bool:
    """A job the viewer lists: one training now, one whose job file names its experiment, or one whose run an
    experiment owns (and so can play). Whatever its kind."""
    if alive or job.get("experiment"):
        return True
    from lab import host as lab
    run = job.get("run")
    return bool(run) and run not in ("—", "…") and lab.owner_of_run(str(run)) is not None


def _started(path: str, job: Dict[str, Any]) -> float:
    """When this job's run began (recorded in the repo; else its job's own date)."""
    try:
        return jobdates.run_started(str(job.get("run")), job) or jobdates.job_date(path, job)
    except OSError:
        return 0.0


def _newest_first(j: Dict[str, Any]) -> Tuple[float, str]:
    """The run lists' order: by when each run started, the latest at the top (run id settles a tie)."""
    return (-j["started"], j["run"])


def live_jobs() -> List[Dict[str, Any]]:
    if not os.path.isdir(JOBS_DIR):
        return []
    live = []
    for name in os.listdir(JOBS_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.abspath(os.path.join(JOBS_DIR, name))
        try:
            data = _load_json_cached(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if str(data.get("status", "")) not in ("starting", "running"):
            continue
        if not _pid_alive(data.get("pid"), path):
            continue  # every job training now is listed, whatever it trains
        live.append({
            "id": name.replace(".json", ""),
            "path": path,
            "pid": int(data["pid"]),
            "run": str(data.get("run") or "…"),
            "gen": int(data.get("gen") or 0),
            "total": int(data.get("total") or 0),
            "best": float(data.get("best") or 0.0),
            "source": str(data.get("source") or ""),
            "stage": data.get("stage"),
            "mtime": os.path.getmtime(path),
            "started": _started(path, data),
        })
    live.sort(key=_newest_first)
    return _json_safe(live)


def past_jobs(limit: int = 300) -> List[Dict[str, Any]]:
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.abspath(os.path.join(JOBS_DIR, name))
        panel = panel_from_job(path)
        try:
            job = _load_json_cached(path)
        except (OSError, json.JSONDecodeError):
            job = {}
        if not listed(job if isinstance(job, dict) else {}, alive=bool(panel.get("alive"))):
            continue
        if panel["status"] in ("starting", "running") and panel.get("alive"):
            continue
        try:
            mtime = jobdates.job_date(path, job if isinstance(job, dict) else {})
        except OSError:
            mtime = 0.0
        jobs.append({
            "id": name.replace(".json", ""),
            "path": path,
            "run": panel["run"],
            "status": panel["status"],
            "gen": panel["gen"],
            "total": panel["total"],
            "best": panel["best"],
            "mtime": mtime,
            "started": _started(path, job if isinstance(job, dict) else {}),
        })
    jobs.sort(key=_newest_first)
    return _json_safe(jobs[:limit])


def load_library() -> List[Dict[str, Any]]:
    if not os.path.isfile(LIBRARY_INDEX):
        return []
    try:
        data = _load_json_cached(LIBRARY_INDEX)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _named(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each past run's short name and family, from its notes (data/runs/<run>.md)."""
    from web_viewer.rungraph import _from_notes
    for r in rows:
        meta = _from_notes(str(r.get("run")))
        r["name"], r["family"] = meta["name"], meta["family"]
    return rows


def catalog() -> Dict[str, Any]:
    """ALL RUNS browser payload: running / past / library."""
    return {
        "live": live_jobs(),
        "past": _named(past_jobs()),
        "library": load_library(),
    }


def find_job_path_for_run(run_id: str) -> Optional[str]:
    if not os.path.isdir(JOBS_DIR):
        return None
    best = None
    best_m = -1.0
    for name in os.listdir(JOBS_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.join(JOBS_DIR, name)
        try:
            data = _load_json_cached(path)
        except (OSError, json.JSONDecodeError):
            continue
        if str(data.get("run")) != str(run_id):
            continue
        try:
            m = os.path.getmtime(path)
        except OSError:
            m = 0.0
        if m > best_m:
            best_m = m
            best = path
    return best


def enrich_panel(panel: Dict[str, Any]) -> Dict[str, Any]:
    verdict, tone, cases = "", "", []  # an experiment's own train_panel says these (panel["lab"])
    gens = indexed_gens(str(panel.get("run") or ""), panel.get("hist") or [])
    panel = dict(panel)
    panel["verdict"] = verdict
    panel["verdict_tone"] = tone
    panel["cases"] = cases
    panel["gens"] = gens
    panel["series"] = {
        "score": [h[1] for h in panel.get("hist") or []],
        "steps": [h[0] for h in panel.get("hist") or []],
    }
    return _json_safe(panel)
