"""Evaluation results for the viewer's Evaluations pane.

Generic: a run's experiment (lab/experiments/<id>/experiment.py) says which evaluations it has (eval_suite) and
how its result files read as a table (eval_rows); this module lists those rows and runs a suite in a background
thread (one suite at a time per run). A run no experiment owns has no evaluations here.
"""
from __future__ import annotations

import atexit
import glob
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from lab import host as lab  # noqa: E402
DATA = os.path.join(ROOT, "data")
LOG_DIR = os.path.join(DATA, "jobs")  # same folder the train jobs log to

_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


def _gen(path: Optional[str]) -> Optional[int]:
    m = re.search(r"_gen(\d+)", os.path.basename(path or ""))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- listing

def experiment_of(run: Optional[str]) -> Optional[str]:
    """The experiment (lab/experiments) that owns this run, if it defines its own evaluations."""
    if not run or run in ("—", "…"):
        return None
    eid = lab.owner_of_run(run)
    return eid if eid and lab.has(eid, "eval_rows") and lab.has(eid, "eval_suite") else None


# Each run's table, kept on disk (and in memory) until its eval files or its experiment's code change: the Explorer
# asks for every run, and asking an experiment means starting its process, so a fresh viewer would wait on all of them.
TABLE_CACHE = os.path.join(DATA, ".cache", "eval_tables.json")
TABLE_CACHE_VERSION = 1
_table_lock = threading.Lock()
_table_mem: Optional[Dict[str, Any]] = None


def _tables() -> Dict[str, Any]:
    global _table_mem
    if _table_mem is None:
        try:
            _table_mem = json.load(open(TABLE_CACHE))
            if _table_mem.get("_v") != TABLE_CACHE_VERSION:
                _table_mem = {"_v": TABLE_CACHE_VERSION}
        except (OSError, ValueError):
            _table_mem = {"_v": TABLE_CACHE_VERSION}
    return _table_mem


def lab_table(run: str) -> Optional[Dict[str, Any]]:
    """An experiment's own results table for this run: its sections, columns and rows."""
    eid = experiment_of(run)
    if not eid:
        return None
    files = sorted(os.path.join(DATA, f) for f in lab.listing(DATA)
                   if f.endswith(".json") and (f.startswith(f"eval_{run}") or f.startswith(f"gen_{run}")))
    key = "|".join([eid, lab.stamp(eid), *(f"{os.path.basename(f)}@{int(os.path.getmtime(f))}"
                                           for f in files if os.path.exists(f))])
    with _table_lock:
        hit = _tables().get(run)
    if hit and hit.get("key") == key:
        return hit["table"]
    table = lab.call(eid, "eval_rows", version=lab.version_of(eid, run), run=run, files=files)
    for r in table.get("rows", []):
        r["group"] = table["sections"].index(r["section"]) if r["section"] in table["sections"] else len(table["sections"])
    with _table_lock:
        _tables()[run] = {"key": key, "table": table}
        os.makedirs(os.path.dirname(TABLE_CACHE), exist_ok=True)
        tmp = TABLE_CACHE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_table_mem, f)
        os.replace(tmp, TABLE_CACHE)
    return table


def list_evals(run: Optional[str]) -> List[Dict[str, Any]]:
    if not run or run in ("—", "…"):
        return []
    table = lab_table(run)
    return table["rows"] if table is not None else []


# ---------------------------------------------------------------- running the suite

def _worker(run: str, job: Dict[str, Any]) -> None:
    log_path = job["log"]
    with open(log_path, "w", encoding="utf-8") as logf:
        for i, (label, argv, out) in enumerate(job["steps"]):
            if job["cancel"]:
                break
            with _lock:
                job["index"], job["current"] = i, label
            logf.write(f"\n=== [{i + 1}/{len(job['steps'])}] {label}\n")
            logf.flush()
            c = lab.command(job["experiment"], argv, job.get("version"))  # its scripts, its code on the path
            cmd, cwd, env = c["argv"], c["cwd"], c["env"]
            proc = subprocess.Popen(cmd, cwd=cwd, env=env,
                                    stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
            job["proc"] = proc
            if job["cancel"]:  # stop pressed while this step was launching
                _terminate(proc)
            code = proc.wait()
            job["proc"] = None
            if code != 0 and not job["cancel"]:
                job["failed"].append(label)
            elif code == 0:
                job["written"].append(os.path.basename(out))
    with open(log_path, encoding="utf-8") as f:
        job["log_tail"] = f.read()[-600:]
    job["finished"] = time.time()


def _terminate(proc: subprocess.Popen) -> None:
    """SIGTERM the step's whole process group (it runs in its own session), then SIGKILL if it lingers."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def stop_all() -> None:
    """Stop every suite this process started (server / desktop app shutdown), so no step is left orphaned."""
    for job in list(_jobs.values()):
        if not job.get("finished"):
            job["cancel"] = True
            proc = job.get("proc")
            if proc is not None:
                _terminate(proc)


atexit.register(stop_all)


# ---------------------------------------------------------------- evals started outside the viewer

# An evaluation step: a process given one of a run's checkpoints and writing its result with --json <file>.
_EVAL_RE = re.compile(r"\s--json\s+\S+\.json\s")
_suite_memo: Dict[Tuple[str, str], List[Tuple[str, Any, str]]] = {}


def _ckpt_arg(args: List[str]) -> Optional[str]:
    return next((a for a in args if a.endswith(".pt") and lab.run_of(a)), None)


def _suite_of(run: str, ckpt: str) -> List[Tuple[str, Any, str]]:
    """The run's experiment's suite for this checkpoint (label, step, output file), asked once."""
    key = (run, ckpt)
    if key not in _suite_memo:
        eid = experiment_of(run)
        try:
            _suite_memo[key] = [(st["label"], st, st["out"]) for st in lab.call(
                eid, "eval_suite", version=lab.version_of(eid, run), ckpt=os.path.abspath(ckpt), run=run,
                data=DATA)] if eid else []
        except Exception:  # noqa: BLE001 - progress is a nicety; never fail the status poll
            _suite_memo[key] = []
    return _suite_memo[key]


def _etime_secs(t: str) -> int:
    days, _, rest = t.strip().rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + sec


def _processes() -> Dict[int, Tuple[int, int, str]]:
    """pid -> (ppid, elapsed seconds, command) for this user's processes."""
    try:
        out = subprocess.run(["ps", "-xo", "pid=,ppid=,etime=,command="], capture_output=True, text=True,
                             timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    procs = {}
    for line in out.splitlines():
        bits = line.split(None, 3)
        if len(bits) == 4 and bits[0].isdigit():
            try:
                procs[int(bits[0])] = (int(bits[1]), _etime_secs(bits[2]), bits[3])
            except ValueError:
                continue
    return procs


def _external(run: str) -> Optional[Dict[str, Any]]:
    """An eval of this run's checkpoints that this viewer didn't start (e.g. scripts/whatif.py eval)."""
    ours = {j["proc"].pid for j in _jobs.values() if j.get("proc") is not None}
    procs = _processes()
    for pid, (ppid, secs, cmd) in procs.items():
        if pid in ours or not _EVAL_RE.search(cmd + " "):
            continue
        args = cmd.split()
        ckpt = _ckpt_arg(args)
        if not ckpt or lab.run_of(ckpt) != run:
            continue
        out = args[args.index("--json") + 1] if "--json" in args[:-1] else None
        steps = _suite_of(run, ckpt)
        names = [os.path.basename(o) for _, _, o in steps]
        idx = names.index(os.path.basename(out)) if out and os.path.basename(out) in names else None
        parent = procs.get(ppid)
        driver = ppid if parent and "whatif.py" in parent[2] and " eval " in parent[2] + " " else None
        label = steps[idx][0] if idx is not None else os.path.basename(out or args[0])
        return {"state": "running", "external": True, "gen": _gen(ckpt), "index": idx if idx is not None else 0,
                "total": len(steps) if idx is not None else 1, "current": label,
                "elapsed": float(procs[driver][1] if driver else secs), "step_elapsed": float(secs),
                "pids": [p for p in (driver, pid) if p], "failed": [], "written": [], "cancelling": False}
    return None


def running_runs() -> set:
    """Runs with an evaluation in progress: ones this viewer started plus any started elsewhere (one ps call)."""
    with _lock:
        out = {r for r, j in _jobs.items() if not j.get("finished")}
    for _pid, (_ppid, _secs, cmd) in _processes().items():
        if _EVAL_RE.search(cmd + " "):
            ckpt = _ckpt_arg(cmd.split())
            if ckpt:
                out.add(lab.run_of(ckpt))
    return out


def status(run: Optional[str]) -> Optional[Dict[str, Any]]:
    job = _jobs.get(run or "")
    if not job or job.get("finished") and job.get("reported"):
        ext = _external(run) if run else None
        if ext:
            return ext
    if not job:
        return None
    with _lock:
        n = len(job["steps"])
        base = {"gen": job["gen"], "total": n, "elapsed": round((job.get("finished") or time.time()) - job["started"], 1),
                "failed": list(job["failed"]), "written": list(job["written"])}
        if not job.get("finished"):
            return {**base, "state": "running", "index": job["index"], "current": job["current"],
                    "cancelling": job["cancel"]}
    state = "cancelled" if job["cancel"] else ("failed" if job["failed"] else "done")
    out = {**base, "state": state}
    if job["failed"]:
        out["error"] = job.get("log_tail", "")
    if job.get("reported"):
        _jobs.pop(run, None)  # report the outcome on one poll after it finishes, then forget it
    job["reported"] = True
    return out


def start(run: str, ckpt: Optional[str]) -> Dict[str, Any]:
    if not run or run in ("—", "…"):
        raise ValueError("no run selected")
    if not ckpt or not os.path.isfile(ckpt):
        raise ValueError("no checkpoint loaded")
    if lab.run_of(ckpt) != run:
        raise ValueError(f"loaded checkpoint is not from run {run}")
    job = _jobs.get(run)
    if job and not job.get("finished"):
        return status(run) or {}
    gen = _gen(ckpt)
    eid = experiment_of(run)
    if not eid:
        raise ValueError("no experiment owns this run, so it has no evaluations")
    ver = lab.version_of(eid, run)
    steps = [(st["label"], st, st["out"])
             for st in lab.call(eid, "eval_suite", version=ver, ckpt=os.path.abspath(ckpt), run=run, data=DATA)]
    os.makedirs(LOG_DIR, exist_ok=True)
    job = {
        "gen": gen, "steps": steps, "index": 0, "current": steps[0][0], "cancel": False, "proc": None,
        "failed": [], "written": [], "started": time.time(), "experiment": eid,
        "version": lab.version_of(eid, run),
        "log": os.path.join(LOG_DIR, f"eval_{run}{f'_gen{gen}' if gen is not None else ''}_suite.log"),
    }
    _jobs[run] = job
    threading.Thread(target=_worker, args=(run, job), daemon=True).start()
    return status(run) or {}


def stop(run: str) -> Optional[Dict[str, Any]]:
    job = _jobs.get(run)
    if job and not job.get("finished"):
        job["cancel"] = True
        proc = job.get("proc")
        if proc is not None:
            _terminate(proc)
        return status(run)
    ext = _external(run)
    if ext:  # the driver first, so it can't launch the next step, then the running step
        for pid in ext["pids"]:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.5)
        return _external(run) or {"state": "cancelled", "external": True, "total": ext["total"], "written": [],
                                  "failed": [], "gen": ext["gen"], "elapsed": ext["elapsed"]}
    return status(run)
