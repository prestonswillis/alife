"""Evaluation results for the viewer's Evaluations pane.

Lists data/eval_*.json and data/gen_*.json written by scripts/eval_fresh.py, eval_robustness.py and
eval_generalize.py, and runs the whole suite on a checkpoint in a background thread (one suite at a
time per run): held-out, ablations, B spread radii, grid sizes, noise/damage, threshold and long run.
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
DATA = os.path.join(ROOT, "data")
LOG_DIR = os.path.join(DATA, "jobs")  # same folder the train jobs log to
SCRIPTS = os.path.join(ROOT, "scripts")

SECTIONS = ["Held-out", "Ablations", "B spread radius", "Grid size", "Noise & damage",
            "Port threshold", "Long run", "Other"]

_ABLATE = {
    "ablate": ("--ablate-config", "no config CA"),
    "ablate_run": ("--ablate-run", "no run CA"),
    "ablate_b": ("--ablate-b", "no B"),
    "ablate_b-spread": ("--ablate-b-spread", "no B spread"),
    "ablate_run-g": ("--ablate-run-g", "no run g"),
    "ablate_run-theta": ("--ablate-run-theta", "no run θ"),
    "ablate_cfg-theta": ("--ablate-cfg-theta", "no config θ"),
    "ablate_decay": (None, "no decay"),  # older checkpoints only
}
B_RADII = (4, 8, 16, 24)
GRIDS = (48, 64, 96, 128)

_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


def _gen(path: Optional[str]) -> Optional[int]:
    m = re.search(r"_gen(\d+)", os.path.basename(path or ""))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- listing

def _cell(v) -> Optional[List[float]]:
    return [round(float(x), 4) for x in v] if isinstance(v, list) and len(v) == 3 else None


def _row(name: str, group: int, d: Dict[str, Any], gen: Optional[int], file: str, order: int = 0) -> Dict[str, Any]:
    return {
        "name": name, "group": group, "section": SECTIONS[group], "gen": gen, "file": file, "order": order,
        "n": d.get("n_episodes", d.get("n")),
        "cases": _cell(d.get("cases")), "case10": _cell(d.get("case10")), "case11": _cell(d.get("case11")),
        "layouts": _cell(d.get("layouts_solved")),
    }


def _belongs(run: str, stem: str, d: Dict[str, Any]) -> bool:
    if re.match(rf"(eval|gen)_{re.escape(run)}($|_)", stem):
        return True
    ck = os.path.basename(str(d.get("checkpoint") or d.get("ckpt") or ""))
    return ck.startswith(f"route_{run}_")


def _rows_for(run: str, stem: str, d: Dict[str, Any], file: str) -> List[Dict[str, Any]]:
    gen = _gen(d.get("checkpoint") or d.get("ckpt"))
    own = re.match(rf"(eval|gen)_{re.escape(run)}(.*)$", stem)
    suffix = re.sub(r"^_?gen\d+", "", own.group(2) if own else stem.split("_", 1)[1]).lstrip("_")
    if "smoke" in suffix or suffix.endswith(("_keys", "pertick")):
        return []
    if not own:  # another run's file that evaluated this checkpoint (e.g. eval_grid96_fresh64)
        return [_row(suffix.replace("_", " "), 7, d, gen, file)]
    if isinstance(d.get("conditions"), dict):  # eval_robustness.py
        return [_row("baseline" if k == "baseline" else k.replace("_", " "), 4, c, gen, file, i)
                for i, (k, c) in enumerate(d["conditions"].items()) if isinstance(c, dict)]
    if isinstance(d.get("by_threshold"), dict):  # eval_generalize.py threshold
        thr = d.get("trained_threshold")
        return [_row(f"θ {k}" + (" (train)" if thr is not None and abs(float(k) - thr) < 1e-9 else ""),
                     5, {**c, "n_episodes": d.get("n_episodes")}, gen, file, i)
                for i, (k, c) in enumerate(d["by_threshold"].items())]
    if isinstance(d.get("by_window"), dict):  # eval_generalize.py long
        return [_row(f"ticks {k}", 6, {**c, "n_episodes": d.get("n_episodes")}, gen, file, i)
                for i, (k, c) in enumerate(d["by_window"].items())]
    if suffix in ("", "fresh"):
        return [_row("held-out", 0, d, gen, file)]
    if suffix in _ABLATE:
        return [_row(_ABLATE[suffix][1], 1, d, gen, file, list(_ABLATE).index(suffix))]
    m = re.fullmatch(r"bradius(\d+)", suffix)
    if m:
        return [_row(f"radius {m.group(1)}", 2, d, gen, file, int(m.group(1)))]
    m = re.fullmatch(r"grid(\d+)", suffix)
    if m:
        return [_row(f"{m.group(1)}×{m.group(1)}", 3, d, gen, file, int(m.group(1)))]
    return [_row(suffix.replace("_", " "), 7, d, gen, file)]


def list_evals(run: Optional[str]) -> List[Dict[str, Any]]:
    if not run or run in ("—", "…"):
        return []
    rows: List[Dict[str, Any]] = []
    for path in glob.glob(os.path.join(DATA, "eval_*.json")) + glob.glob(os.path.join(DATA, "gen_*.json")):
        base = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and _belongs(run, base[:-5], d):
            rows.extend(_rows_for(run, base[:-5], d, base))
    rows.sort(key=lambda r: (r["group"], -(r["gen"] or 0), r["order"], r["name"]))
    return rows


# ---------------------------------------------------------------- running the suite

def suite(run: str, ckpt: str) -> List[Tuple[str, List[str], str]]:
    """(label, argv, output file) for every evaluation, in the order they run."""
    gen = _gen(ckpt)
    tag = f"_gen{gen}" if gen is not None else ""
    fresh = os.path.join(SCRIPTS, "eval_fresh.py")
    out = lambda kind, name: os.path.join(DATA, f"{kind}_{run}{tag}_{name}.json")  # noqa: E731
    steps = [("held-out", [fresh, ckpt, "--n", "1024"], out("eval", "fresh"))]
    for key, (flag, label) in _ABLATE.items():
        if flag:
            steps.append((label, [fresh, ckpt, "--n", "1024", flag], out("eval", key)))
    for r in B_RADII:
        steps.append((f"B radius {r}", [fresh, ckpt, "--n", "1024", "--b-spread-radius", str(r)], out("eval", f"bradius{r}")))
    for g in GRIDS:
        steps.append((f"grid {g}", [fresh, ckpt, "--n", "512", "--grid-size", str(g)], out("gen", f"grid{g}")))
    steps.append(("noise & damage", [os.path.join(SCRIPTS, "eval_robustness.py"), ckpt, "--n", "256"], out("eval", "robust")))
    gen_py = os.path.join(SCRIPTS, "eval_generalize.py")
    steps.append(("threshold", [gen_py, ckpt, "threshold", "--n", "256"], out("gen", "threshold")))
    steps.append(("long run", [gen_py, ckpt, "long", "--n", "256"], out("gen", "long")))
    return steps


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
            proc = subprocess.Popen([sys.executable, "-u", *argv, "--json", out], cwd=ROOT,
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

_EVAL_RE = re.compile(r"scripts/eval_(fresh|robustness|generalize)\.py\s")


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
        if pid in ours or not _EVAL_RE.search(cmd + " ") or f"/route_{run}_gen" not in cmd:
            continue
        args = cmd.split()
        ckpt = next((a for a in args if os.path.basename(a).startswith(f"route_{run}_gen")), None)
        out = args[args.index("--json") + 1] if "--json" in args[:-1] else None
        steps = suite(run, ckpt) if ckpt else []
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
            m = re.search(r"/route_([0-9a-f]{4})_gen", cmd)
            if m:
                out.add(m.group(1))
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
    if not os.path.basename(ckpt).startswith(f"route_{run}_"):
        raise ValueError(f"loaded checkpoint is not from run {run}")
    job = _jobs.get(run)
    if job and not job.get("finished"):
        return status(run) or {}
    gen = _gen(ckpt)
    steps = suite(run, ckpt)
    os.makedirs(LOG_DIR, exist_ok=True)
    job = {
        "gen": gen, "steps": steps, "index": 0, "current": steps[0][0], "cancel": False, "proc": None,
        "failed": [], "written": [], "started": time.time(),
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
