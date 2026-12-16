"""Train / runs panel helpers — mirrors main.Renderer job + checkpoint indexing."""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from excitable_ca.routing import LOGIC_TARGETS, SINK_TARGET, TASK, checkpoint_id_of_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
JOBS_DIR = os.path.join(DATA, "jobs")
LIBRARY_DIR = os.path.join(DATA, "library")
LIBRARY_INDEX = os.path.join(LIBRARY_DIR, "index.json")

CHECKPOINT_NAME_PATTERN = re.compile(
    r"^route_([a-f0-9]+)_gen(\d+)_([-\d.]+)(?:_cov[-\d.]+)?\.pt$"
)


def _pid_alive(pid: Any) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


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


def _job_logic(data: Dict[str, Any]) -> str:
    logic = str(data.get("logic") or "").lower()
    return logic if logic in LOGIC_TARGETS else TASK


def route_cases(logic: str = TASK) -> List[Tuple[str, str]]:
    import torch

    out = []
    fn = LOGIC_TARGETS.get(logic, LOGIC_TARGETS[TASK])
    for name in ("10", "11"):
        a, b = (torch.tensor(float(c)) for c in name)
        to_p = float(fn(a, b)) > 0.5
        to_s = float(SINK_TARGET(a, b)) > 0.5
        out.append((name, "->P" if to_p else ("->S" if to_s else "none")))
    return out


def route_verdict(quad, coverage=None, logic: str = TASK) -> Tuple[str, str]:
    del logic
    if not quad:
        return "waiting for first step", "muted"
    scores = (quad[1], quad[3]) if len(quad) >= 4 else tuple(quad)[:2]
    n = max(1, len(scores))
    solved = sum(1 for v in scores if v is not None and float(v) >= 0.99)
    if solved < n:
        return f"SWITCH {solved}/{n} cases solved", "bad" if solved < max(1, n - 1) else "warn"
    if coverage is None:
        return "SWITCH solved (A->P, B diverts to S)", "good"
    return f"SWITCH solved (cov {float(coverage):.2f})", "good"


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
    panel["alive"] = _pid_alive(panel.get("pid"))
    panel["status"] = "stopped" if raw_status in ("starting", "running") and not panel["alive"] else raw_status
    return panel


def _panel_from_job_uncached(path: str) -> Dict[str, Any]:
    panel: Dict[str, Any] = {
        "run": "—", "status": "starting", "gen": 0, "total": 0,
        "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
        "train_loss": None, "hist": [], "notes": "", "kind": "route",
        "quad": [], "logic": TASK, "path": path, "pid": None, "alive": False,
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
    panel["logic"] = _job_logic(data)
    panel["pid"] = data.get("pid")
    panel["alive"] = _pid_alive(data.get("pid"))
    if panel["status"] in ("starting", "running") and not panel["alive"]:
        panel["status"] = "stopped"
    for key in ("gen", "total"):
        if key in data:
            try:
                panel[key] = int(data[key])
            except (TypeError, ValueError):
                pass
    for key in ("best", "deps", "rmsd", "train_loss", "pmin", "pmax"):
        if key in data:
            try:
                panel[key] = float(data[key])
            except (TypeError, ValueError):
                pass
    hist = []
    quad = []
    for row in data.get("hist") or []:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        if len(row) >= 11:
            quad_vals = (float(row[7]), float(row[9]))
            train_l = float(row[10])
        elif len(row) >= 9:
            quad_vals = (float(row[6]), float(row[7]))
            train_l = float(row[8])
        else:
            quad_vals = None
            train_l = float("nan")
        hist.append([
            int(row[0]), float(row[1]), float(row[2]), float(row[3]),
            float(row[4]), float(row[5]), train_l,
        ])
        quad.append(list(quad_vals) if quad_vals is not None else None)
    panel["hist"] = hist
    panel["quad"] = quad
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
                r, g, fit = m.group(1), int(m.group(2)), float(m.group(3))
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
        deps = float(h[2]) if h is not None else 0.0
        rmsd = float(h[3]) if h is not None else 0.0
        train_l = float(h[6]) if h is not None and len(h) > 6 else None
        cid = checkpoint_id_of_file(path) or f"{run_id}-{g}"
        rows.append({
            "gen": g, "fit": fit, "deps": deps, "rmsd": rmsd,
            "train_loss": train_l, "path": path, "id": cid,
            "name": os.path.basename(path),
        })
    if limit and len(rows) > limit:
        rows = rows[-limit:]
    return _json_safe(rows)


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
        if not isinstance(data, dict) or data.get("kind") not in (None, "route"):
            continue
        if str(data.get("status", "")) not in ("starting", "running"):
            continue
        if not _pid_alive(data.get("pid")):
            continue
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
        })
    live.sort(key=lambda j: j["mtime"], reverse=True)
    return _json_safe(live)


def past_jobs(limit: int = 80) -> List[Dict[str, Any]]:
    if not os.path.isdir(JOBS_DIR):
        return []
    jobs = []
    for name in os.listdir(JOBS_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.abspath(os.path.join(JOBS_DIR, name))
        panel = panel_from_job(path)
        if panel.get("kind") != "route":
            continue
        if panel["status"] in ("starting", "running") and panel.get("alive"):
            continue
        try:
            mtime = os.path.getmtime(path)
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
        })
    jobs.sort(key=lambda j: j["mtime"], reverse=True)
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
    logic = panel.get("logic") or TASK
    quads = panel.get("quad") or []
    quad_now = next((q for q in reversed(quads) if q), None)
    verdict, tone = route_verdict(quad_now, coverage=panel.get("deps"), logic=logic)
    cases = [{"name": n, "want": w, "score": (quad_now[i] if quad_now and i < len(quad_now) else None)}
             for i, (n, w) in enumerate(route_cases(logic))]
    gens = indexed_gens(str(panel.get("run") or ""), panel.get("hist") or [])
    panel = dict(panel)
    panel["verdict"] = verdict
    panel["verdict_tone"] = tone
    panel["cases"] = cases
    panel["gens"] = gens
    panel["series"] = {
        "cases": [h[1] for h in panel.get("hist") or []],
        "bce": [h[2] for h in panel.get("hist") or []],
        "cov": [h[3] for h in panel.get("hist") or []],
        "train_loss": [h[6] if len(h) > 6 else None for h in panel.get("hist") or []],
        "q10": [(q[0] if q else None) for q in quads],
        "q11": [(q[1] if q else None) for q in quads],
        "steps": [h[0] for h in panel.get("hist") or []],
    }
    return _json_safe(panel)
