"""The shared side of the experiments: find them, run each in its own process, talk to it.

Shared code (viewer, previews, Explorer, training launcher) uses only this module. It never imports an
experiment's code; it reads each experiment.json and sends requests to the experiment's worker process.

    from lab import host
    host.owner("data/route_f7ff_gen1950_1.0000_cov0.918.pt")   # -> "bistable_medium" (or None)
    sim = host.open_sim(path)          # a sim: info, cases, reset, step, frame, control, outcome, close
    sim.reset(); sim.step(4); rgba, meta = sim.frame({"waves": True})
    host.train_command("bistable_medium", {"steps": 10})        # -> argv/cwd/env to launch its own training
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

LAB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB)
EXPERIMENTS = os.path.join(LAB, "experiments")
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit")  # code every experiment shares (lab/kit/README.md)
MAX_WORKERS = 4


# -- registry ------------------------------------------------------------------------------------------------
_listings: Dict[str, Any] = {}
_listings_lock = threading.Lock()


def listing(d: str) -> List[str]:
    """os.listdir(d), cached until the folder's own mtime moves (a file added, removed or renamed in it).
    data/ holds thousands of files, and the run graph asks about each run in turn."""
    try:
        m = os.stat(d).st_mtime_ns
    except OSError:
        return []
    with _listings_lock:
        hit = _listings.get(d)
        if hit and hit[0] == m:
            return hit[1]
    try:
        names = os.listdir(d)
    except OSError:
        return []
    with _listings_lock:
        _listings[d] = (m, names)
    return names


_exp_cache: Dict[str, Any] = {"key": None, "out": {}}


def experiments() -> Dict[str, Dict[str, Any]]:
    """Every experiment's experiment.json, by id (its folder name). Read again only when one of them changes."""
    paths = sorted(glob.glob(os.path.join(EXPERIMENTS, "*", "experiment.json")))
    key = []
    for p in paths:
        try:
            key.append((p, os.stat(p).st_mtime_ns))
        except OSError:
            pass
    key = tuple(key)
    if _exp_cache["key"] != key:
        out = {}
        for p, _ in key:
            try:
                meta = json.load(open(p))
            except (OSError, ValueError):
                continue
            eid = os.path.basename(os.path.dirname(p))
            meta["id"] = eid
            out[eid] = meta
        _exp_cache.update(key=key, out=out)
    return {eid: dict(meta) for eid, meta in _exp_cache["out"].items()}  # copies: callers may change theirs


# Every experiment names its checkpoints <prefix>_<run>_gen<N>[_<score>...].pt, in data/ or data/history/.
CKPT_NAME = re.compile(r"^[a-z][a-z0-9_]*?_([0-9a-f]{4})_gen(\d+)(?:_([-\d.]+?))?(?:_[a-z][^/]*)?\.pt$")


def run_of(path: str) -> Optional[str]:
    """The run id in a checkpoint's file name (<prefix>_<run>_gen<N>...)."""
    m = CKPT_NAME.match(os.path.basename(path))
    return m.group(1) if m else None


def checkpoints(run: str) -> List[str]:
    """Every checkpoint file of a run, in data/ and data/history/."""
    out = []
    for d in (os.path.join(ROOT, "data"), os.path.join(ROOT, "data", "history")):
        out += [os.path.join(d, f) for f in listing(d) if f"_{run}_gen" in f and run_of(f) == run]
    return out


def new_runs_experiment() -> Optional[str]:
    """The experiment new runs train with (its experiment.json says "new_runs": true)."""
    for eid, meta in experiments().items():
        if meta.get("new_runs"):
            return eid
    return None


def owner(path: str) -> Optional[str]:
    run = run_of(path)
    if not run:
        return None
    return owner_of_run(run)  # listed in an experiment.json, or trained by one (its job file says which)


def stamp(eid: str) -> str:
    """Changes whenever any file of the experiment changes (for caches of what it renders)."""
    newest = 0.0
    for top in (os.path.join(EXPERIMENTS, eid), KIT):  # its own files and the kit every experiment shares
        for dirpath, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in ("runs", "__pycache__")]
            for f in files:
                if f.endswith((".py", ".json")):
                    newest = max(newest, os.path.getmtime(os.path.join(dirpath, f)))
    return f"{eid}-{int(newest)}"


_hash_memo: Dict[str, Any] = {}


def _file_hash(path: str) -> str:
    """Content hash of a file, remembered by (mtime, size): touching a file doesn't count as changing it."""
    try:
        st = os.stat(path)
    except OSError:
        return "-"
    key = (st.st_mtime_ns, st.st_size)
    hit = _hash_memo.get(path)
    if hit and hit[0] == key:
        return hit[1]
    import hashlib
    h = hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]
    _hash_memo[path] = (key, h)
    return h


# What draws a run's frames: these files of its experiment, its code version, and its own experiment.json entry.
# Not panels.py, scripts/, declare.py (buttons, tooltips, charts) or the rest of experiment.json (wording).
# Each is the experiment's own file, or else the shared one in lab/kit/.
DRAWS = ("experiment.py", "replay.py", "render.py", "sim_base.py")


def render_stamp(eid: str, run: Optional[str]) -> str:
    """Changes only when something that can change this run's replayed frames changes (for thumbnail caches)."""
    import hashlib
    exp = os.path.join(EXPERIMENTS, eid)
    parts = []
    own = sorted(f for f in os.listdir(exp) if f.startswith("replay_") and f.endswith(".py"))
    src = "".join(open(os.path.join(exp, f)).read() for f in ("experiment.py", "replay.py") if os.path.isfile(os.path.join(exp, f)))
    shared = [f for f in sorted(os.listdir(KIT)) if f.startswith("replay_") and f.endswith(".py") and f not in own
              and re.search(rf"(?m)^\s*(from|import) {f[:-3]}\b", src)]  # the kit's adapters it replays with
    for f in list(DRAWS) + sorted(own + shared):
        p = os.path.join(exp, f) if os.path.isfile(os.path.join(exp, f)) else os.path.join(KIT, f)
        parts.append(f"{f}:{_file_hash(p)}")
    code = code_dir(eid, version_of(eid, run))
    for dirpath, dirs, files in os.walk(code):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(dirpath, f)
                parts.append(f"{os.path.relpath(p, code)}:{_file_hash(p)}")
    entry = experiments().get(eid, {}).get("runs", {}).get(run or "", {})
    parts.append(json.dumps(entry, sort_keys=True))
    return f"{eid}-{hashlib.sha1(chr(10).join(parts).encode()).hexdigest()[:12]}"


_jobs_cache: Dict[str, Any] = {"key": None, "runs": {}}


def trained_runs() -> Dict[str, Dict[str, Any]]:
    """Runs an experiment's own code trained after it was set up: the viewer's training launcher writes
    "experiment" (and "version") into the job file, and the job fills in its run id once it has one."""
    jobs = os.path.join(ROOT, "data", "jobs")
    try:
        key = os.stat(jobs).st_mtime_ns
    except OSError:
        return {}
    if _jobs_cache["key"] != key:
        out = {}
        for p in glob.glob(os.path.join(jobs, "*.json")):
            try:
                j = json.load(open(p))
            except (OSError, ValueError):
                continue
            if isinstance(j, dict) and j.get("experiment") and re.fullmatch(r"[0-9a-f]{4}", str(j.get("run", ""))):
                out[j["run"]] = {"experiment": j["experiment"], "version": j.get("version")}
        _jobs_cache.update(key=key, runs=out)
    return _jobs_cache["runs"]


def version_of(eid: str, run: Optional[str]) -> Optional[str]:
    """Which of the experiment's code versions a run uses (None: its only one, code/)."""
    meta = experiments().get(eid, {})
    if run in meta.get("runs", {}):
        return (meta["runs"][run] or {}).get("version")
    t = trained_runs().get(run or "")
    return t["version"] if t and t["experiment"] == eid else None


def code_dir(eid: str, version: Optional[str]) -> str:
    exp = os.path.join(EXPERIMENTS, eid)
    return os.path.join(exp, "versions", version) if version else os.path.join(exp, "code")


def owner_of_run(run: str) -> Optional[str]:
    for eid, meta in experiments().items():
        if run in meta.get("runs", {}):
            return eid
    t = trained_runs().get(run)
    return t["experiment"] if t and t["experiment"] in experiments() else None


# -- worker processes ----------------------------------------------------------------------------------------
class WorkerError(RuntimeError):
    pass


class WorkerGone(WorkerError):
    """The process stopped (or left the pool) before it answered: safe to retry on a fresh one."""


class Worker:
    def __init__(self, eid: str, version: Optional[str] = None):
        self.eid = eid
        self.version = version
        self.key = f"{eid}@{version}" if version else eid
        self.lock = threading.Lock()
        log = open(os.path.join(EXPERIMENTS, eid, "worker.log"), "ab")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.proc = subprocess.Popen([sys.executable, "-u", os.path.join(LAB, "worker.py"),
                                      os.path.join(EXPERIMENTS, eid), code_dir(eid, version)],
                                     cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        self.used = time.time()
        self.open_sims = 0  # RemoteSims open here: a process with any is never stopped to make room
        self.stamp = None
        self.retired = False  # taken out of the pool: stops as soon as the request it is serving ends

    def alive(self) -> bool:
        return self.proc.poll() is None

    def call(self, op: str, **kw):
        with self.lock:
            try:
                return self._call(op, kw)
            finally:
                if self.retired:
                    self._close()

    def _call(self, op: str, kw):
        self.used = time.time()
        gone = f"{self.eid}: its process stopped (see lab/experiments/{self.eid}/worker.log)"
        if self.retired or not self.alive():
            raise WorkerGone(gone)
        try:
            self.proc.stdin.write((json.dumps({"op": op, **kw}) + "\n").encode())
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:  # closed pipe
            raise WorkerGone(gone) from e
        line = self.proc.stdout.readline()
        if not line:
            raise WorkerGone(gone)
        head = json.loads(line)
        blob = self._read(int(head.get("bin") or 0))
        if not head.get("ok"):
            raise WorkerError(f"{self.eid}: {head.get('error')}")
        return head.get("result"), blob

    def _read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise WorkerError(f"{self.eid}: reply cut short")
            buf += chunk
        return buf

    def stop(self) -> None:
        """Stop now if idle, else right after the request it is serving (never cut a reply short)."""
        self.retired = True
        if self.lock.acquire(blocking=False):
            try:
                self._close()
            finally:
                self.lock.release()

    def _close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


_workers: Dict[str, Worker] = {}
_wlock = threading.Lock()


_stamps: Dict[str, Any] = {}  # eid -> (checked at, stamp)


def _stamp_now(eid: str) -> str:
    t, st = _stamps.get(eid, (0.0, None))
    if time.time() - t > 1.0:  # look at the files at most once a second
        st = stamp(eid)
        _stamps[eid] = (time.time(), st)
    return st


def worker(eid: str, version: Optional[str] = None) -> Worker:
    """The process for one code version of an experiment, restarted when any of its files changed."""
    key = f"{eid}@{version}" if version else eid
    with _wlock:
        w = _workers.get(key)
        now = _stamp_now(eid)
        if w is not None and w.alive() and w.stamp != now:
            w.stop()
            w = None
        if w is None or not w.alive():
            w = _workers[key] = Worker(eid, version)
            w.stamp = now
            while len(_workers) > MAX_WORKERS:  # stop the least recently used that has no sim open
                idle = [x for x in _workers.values() if x is not w and not x.open_sims]
                if not idle:
                    break  # every other process holds a sim someone is using (the viewer's): keep them all
                old = min(idle, key=lambda x: x.used)
                _workers.pop(old.key).stop()
        return w


def stop_all() -> None:
    with _wlock:
        for w in _workers.values():
            w.stop()
        _workers.clear()


# -- a sim in an experiment's process ---------------------------------------------------------------------
class RemoteSim:
    backend = "lab"

    def __init__(self, path: str, eid: Optional[str] = None, choose=None):
        self.path = os.path.abspath(path)
        self.eid = eid or owner(path)
        if not self.eid:
            raise WorkerError(f"no experiment owns {os.path.basename(path)}")
        self.version = version_of(self.eid, run_of(path))
        self.tick = 0
        self.case = None
        self.past_end = False
        self._done = False
        self._frame = None
        # Every op that changes the sim also draws it, with the layers the viewer last asked for: frame() with
        # those same layers then reuses that drawing instead of drawing it again.
        self._layers: Optional[Dict[str, bool]] = None
        self._fresh = False
        self._open()
        self.start = (choose(self.views) if choose and self.views else None) or (self.views[0] if self.views else {})
        self.reset(**{k: self.start.get(k) for k in ("case", "layout", "seed")})

    def _open(self) -> None:
        old = getattr(self, "w", None)
        self.w = worker(self.eid, self.version)
        res, _ = self.w.call("open", ckpt=self.path)
        if old is not self.w:
            if old is not None:
                old.open_sims = max(0, old.open_sims - 1)
            self.w.open_sims += 1
        self.h = res["h"]
        self._info = res["info"]
        self.views = res["views"]

    def _call(self, op: str, **kw):
        """A request to this sim; if its experiment's process restarted (its code changed), reopen it there
        on the same case and view first."""
        if worker(self.eid, self.version) is not self.w:
            self._reopen()
        try:
            return self.w.call(op, h=self.h, **kw)
        except WorkerError as e:
            if "LookupError: no open sim" not in str(e):
                raise
            self._reopen()  # its process lost this sim (restarted, or evicted and started again): open it again
            return self.w.call(op, h=self.h, **kw)

    def _reopen(self) -> None:
        case = getattr(self.case, "id", None)
        v = self.start
        self._open()
        self._take(*self.w.call("reset", h=self.h, case=case, layout=v.get("layout"), seed=v.get("seed"),
                                layers=self._layers))

    @property
    def info(self) -> Dict[str, Any]:
        return self._info

    def cases(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(**c) for c in self._info.get("cases", [])]

    def _take(self, res, blob) -> None:
        self.tick = int(res["tick"])
        self._done = bool(res["done"])
        c = res.get("case")
        self.case = SimpleNamespace(**c) if isinstance(c, dict) else c
        if "info" in res:
            self._info = res["info"]
        rgba = np.frombuffer(blob, dtype=np.uint8).reshape(res["h"], res["w"], 4)
        self._frame = (rgba, res["meta"])
        self._fresh = True  # drawn with self._layers, the sim's state since

    def reset(self, case=None, layout=None, seed=None) -> None:
        self._take(*self._call("reset", case=case, layout=layout, seed=seed, layers=self._layers))

    def step(self, n: int = 1) -> None:
        self._take(*self._call("step", n=int(n), past_end=bool(self.past_end), layers=self._layers))

    def frame(self, layers: Optional[Dict[str, bool]] = None):
        if self._fresh and self._frame is not None and layers == self._layers:
            return self._frame  # nothing changed since the last op drew it with these layers
        self._layers = dict(layers) if layers else layers
        self._take(*self._call("frame", layers=layers))
        return self._frame

    def done(self) -> bool:
        return self._done

    def open_on_a_right_view(self) -> Optional[Dict[str, Any]]:
        """For the viewer: start on the first of the experiment's views this checkpoint gets right (each played
        to its end once), so a run isn't always opened on the one case it misses. A sim with no verdict, or
        that gets none right, stays on its first view. Returns the view it starts on."""
        pick = self.views[0] if self.views else {}
        judged = any((c.get("targets") or {}) for c in self._info.get("cases", []))
        for v in self.views if judged else []:  # cases with no targets: no verdict to choose by
            self.reset(v.get("case"), v.get("layout"), v.get("seed"))
            while not self._done:
                self.step(max(1, int(self._info.get("ticks") or 64)))
            ok = (self.outcome() or {}).get("correct")
            if ok is None:
                break  # no verdict (e.g. an organism's score): nothing to choose by
            if ok:
                pick = v
                break
        self.start = pick
        self.reset(pick.get("case"), pick.get("layout"), pick.get("seed"))
        return pick

    def control(self, cid: str, value=None) -> None:
        self._take(*self._call("control", id=cid, value=value, layers=self._layers))

    def outcome(self):
        return self._call("outcome")[0]

    def close(self) -> None:
        self.w.open_sims = max(0, self.w.open_sims - 1)
        try:
            self.w.call("close", h=self.h)
        except WorkerError:
            pass


def open_sim(path: str, choose=None) -> RemoteSim:
    """choose(views) -> the view to start on (None: the experiment's first)."""
    return RemoteSim(path, choose=choose)


# -- training and evals, each with the experiment's own code -------------------------------------------------
def call(eid: str, name: str, version: Optional[str] = None, **kwargs):
    """One of the experiment's own functions, run in its process (train_panel, eval_suite, eval_rows, ...)."""
    try:
        return worker(eid, version).call("fn", name=name, kwargs=kwargs)[0]
    except WorkerGone:
        # its process was taken out of the pool (or died) just before this call: once more, on a fresh one
        return worker(eid, version).call("fn", name=name, kwargs=kwargs)[0]


def has(eid: str, name: str) -> bool:
    try:
        src = open(os.path.join(EXPERIMENTS, eid, "experiment.py")).read()
    except OSError:
        return False
    return re.search(rf"(?m)^def {name}\(", src) is not None


def _argv0(eid: str, version: Optional[str], a: str) -> str:
    """A path the experiment gave: "code/..." is in the run's code version, "kit/..." in the shared lab/kit/;
    anything else in its folder."""
    if a.startswith("code/"):
        return os.path.join(code_dir(eid, version), a[5:])
    if a.startswith("kit/"):
        return os.path.join(KIT, a[4:])
    return os.path.join(EXPERIMENTS, eid, a)


def _command(eid: str, op: str, version: Optional[str] = None, **kw) -> Dict[str, Any]:
    spec = call(eid, op, version=version, **kw)
    exp = os.path.join(EXPERIMENTS, eid)
    argv = [sys.executable, "-u"] + [_argv0(eid, version, a) if i == 0 else a for i, a in enumerate(spec["argv"])]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = code_dir(eid, version)  # its own code, nothing else
    env["LAB_CODE"] = code_dir(eid, version)  # which version (the experiment's sim_base.code_version)
    env.update(spec.get("env") or {})
    # Where it runs decides where its relative paths (data/...) land. By default the experiment's own runs/
    # folder, so old code can't touch shared data (the Dec 2025 organism code deletes data/cnn_*.pt when it
    # starts training). An experiment whose code is known to be safe there says "data": "shared", and its
    # runs then land in the repo's data/, where the Library lists them.
    if spec.get("data") == "shared":
        cwd = ROOT
    else:
        cwd = os.path.join(exp, "runs")
        os.makedirs(os.path.join(cwd, "data"), exist_ok=True)
    return {"argv": argv, "cwd": cwd, "env": env, "data": spec.get("data", "own"), "note": spec.get("note", "")}


def train_command(eid: str, opts: Optional[Dict[str, Any]] = None, version: Optional[str] = None) -> Dict[str, Any]:
    """How to train this experiment with its own code: argv, cwd, env (see _command for where runs land).
    version: which of its code versions (default: the one opts["model"]'s run uses, else its only one)."""
    opts = opts or {}
    version = version or (version_of(eid, run_of(opts["model"])) if opts.get("model") else None)
    return _command(eid, "train_command", version=version, opts=opts)


def eval_command(eid: str, ckpt: str, opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _command(eid, "eval_command", version=version_of(eid, run_of(ckpt)), ckpt=os.path.abspath(ckpt), opts=opts or {})


def command(eid: str, spec: Dict[str, Any], version: Optional[str] = None) -> Dict[str, Any]:
    """An argv spec the experiment returned (e.g. one step of its eval_suite), ready to launch."""
    argv = [sys.executable, "-u"] + [_argv0(eid, version, a) if i == 0 else a for i, a in enumerate(spec["argv"])]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([code_dir(eid, version), KIT])  # its code version, then the shared kit
    env["LAB_CODE"] = code_dir(eid, version)
    env["LAB_EXP"] = os.path.join(EXPERIMENTS, eid)
    env.update(spec.get("env") or {})
    cwd = ROOT if spec.get("data") == "shared" else os.path.join(EXPERIMENTS, eid, "runs")
    os.makedirs(os.path.join(cwd, "data"), exist_ok=True)
    return {"argv": argv, "cwd": cwd, "env": env}
