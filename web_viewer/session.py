"""The web viewer's session: which run is open, how it plays, the train panel, jobs and the Library.

A run plays only through the experiment that owns it (lab/experiments, in its own process with its own code).
Nothing here knows any experiment's model: a run no experiment owns shows an empty lattice and the reason."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from lab import host as lab
from web_viewer import train_panel as tp

VIEWER_WORLD_SIZE = 64  # the empty lattice shown when no experiment plays the open run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
LIBRARY_DIR = os.path.join(DATA, "library")
LIBRARY_INDEX = os.path.join(LIBRARY_DIR, "index.json")
JOBS_DIR = os.path.join(DATA, "jobs")


def checkpoint_id(path: Optional[str]) -> str:
    """<run>-<gen> from a checkpoint's file name ("—" when it has none)."""
    m = lab.CKPT_NAME.match(os.path.basename(path or ""))
    return f"{m.group(1)}-{m.group(2)}" if m else "—"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")



# Which view each checkpoint opens on (the first it gets right), once found by playing them: keyed by the
# checkpoint file and what draws it, so it is found again only when the replay code changes.
_START_VIEWS = os.path.join(DATA, ".cache", "start_views.json")
_start_mem: Optional[Dict[str, Any]] = None


def _start_views() -> Dict[str, Any]:
    global _start_mem
    if _start_mem is None:
        try:
            _start_mem = json.load(open(_START_VIEWS))
        except (OSError, ValueError):
            _start_mem = {}
    return _start_mem


def _remember_start(key: str, view: Optional[Dict[str, Any]]) -> None:
    if not view:
        return
    mem = _start_views()
    mem[key] = view
    try:
        os.makedirs(os.path.dirname(_START_VIEWS), exist_ok=True)
        tmp = _START_VIEWS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(mem, f)
        os.replace(tmp, _START_VIEWS)
    except OSError:
        pass

class WebSession:
    def __init__(self, world_size: int = VIEWER_WORLD_SIZE, device: Optional[torch.device] = None):
        self.device = device or pick_device()
        self.world_size = int(world_size)
        self.ckpt_path: Optional[str] = None
        self.ckpt_id = "—"
        self.model_label = "no run open"
        self.input_bits = [1, 0]
        self.tick = 0

        # Overlay flags (same defaults as GLUT Renderer)
        self.views = {
            "waves": True,       # Q
            "port_glow": True,   # W
            "threshold": False,  # T
            "modulation": False, # H
            "conducts": False,   # C
        }
        self.watching = False
        self.watched_run: Optional[str] = None
        self.paused = False
        self.library_open = False
        self.view_run: Optional[str] = None
        self.view_job_path: Optional[str] = None
        self.trace: List[Dict[str, float]] = []
        self._last_rgba: bytes = b""
        self._last_rgba_w = 0
        self._last_rgba_h = 0

        # A run an experiment owns plays in that experiment's process (lab/host.py RemoteSim).
        self.hosted: Optional[Any] = None
        self.hosted_error: Optional[str] = "No run is open."
        self._lab_panel: Tuple[Any, Any] = (None, None)  # an experiment's training panel, by file mtimes

    def set_view(self, name: str, enabled: Optional[bool] = None) -> Dict[str, bool]:
        if name not in self.views:
            declared = {d["key"]: d for d in (self.hosted.info.get("layer_defs") or [])} if self.hosted is not None else {}
            if name not in declared:  # a layer the loaded experiment declares is a view too
                raise KeyError(name)
            self.views[name] = bool(declared[name].get("on", False))
        self.views[name] = (not self.views[name]) if enabled is None else bool(enabled)
        return dict(self.views)

    # ---- layouts / inputs / episode ----

    def use_fixed_layout(self) -> None:
        if self.hosted is not None and "fixed" in self.hosted.info["layouts"]:
            self.hosted.reset(layout="fixed")

    def use_random_layout(self) -> None:
        if self.hosted is not None and "random" in self.hosted.info["layouts"]:
            self.hosted.reset(layout="random")

    def set_inputs(self, bit_a: int, bit_b: int) -> None:
        self.input_bits = [1 if bit_a else 0, 1 if bit_b else 0]
        if self.hosted is not None:
            self._hosted_bits_case(self.input_bits[0], self.input_bits[1])

    def toggle_input(self, idx: int) -> None:
        bits = list(self.input_bits)
        bits[idx] = 0 if bits[idx] else 1
        self.set_inputs(bits[0], bits[1])

    def begin_episode(self) -> None:
        if self.hosted is not None:
            self.hosted.reset()
        self.tick = 0
        self.trace = []

    def step(self, n: int = 1) -> None:
        if self.paused:
            return
        n = max(1, int(n))
        if self.hosted is not None:
            for _ in range(n):
                self.hosted.step(1)
                _, meta = self.hosted.frame(dict(self.views))  # the step already drew it with these layers
                self.tick = self.hosted.tick
                self._hosted_trace(meta)
    # ---- train panel / all-runs (GLUT right column) ----

    def show_run(self, run_id: str) -> Dict[str, Any]:
        self.view_run = str(run_id)
        self.view_job_path = tp.find_job_path_for_run(run_id)
        self.library_open = False
        return self.train_panel()

    def show_job(self, path: str) -> Dict[str, Any]:
        path = os.path.abspath(path)
        self.view_job_path = path
        self.view_run = None
        self.library_open = False
        panel = tp.panel_from_job(path)
        if panel.get("run") not in (None, "—", "…"):
            self.view_run = str(panel["run"])
        return self.train_panel()

    def set_library_open(self, open_: Optional[bool] = None) -> bool:
        self.library_open = (not self.library_open) if open_ is None else bool(open_)
        return self.library_open

    def train_panel(self) -> Dict[str, Any]:
        path = self.view_job_path
        if self.view_run:
            found = tp.find_job_path_for_run(self.view_run)
            if found:
                path = found
        if not path:
            live = tp.live_jobs()
            if live:
                path = live[0]["path"]
                self.view_job_path = path
        if path and os.path.isfile(path):
            panel = tp.enrich_panel(tp.panel_from_job(path))
            eid = lab.owner_of_run(str(panel.get("run") or ""))
            if eid and lab.has(eid, "train_panel"):  # the experiment reads its own training progress
                log = path[:-5] + ".log"
                key = (eid, path, tuple(os.path.getmtime(f) if os.path.isfile(f) else 0 for f in (path, log)))
                if self._lab_panel[0] != key:
                    try:
                        got = lab.call(eid, "train_panel", version=lab.version_of(eid, str(panel.get("run"))),
                                       status=path, log=log if os.path.isfile(log) else None)
                    except Exception as e:
                        got = {"error": str(e)[:200]}
                    self._lab_panel = (key, got)
                panel["lab"] = self._lab_panel[1]
        else:
            panel = tp.enrich_panel({
                "run": "—", "status": "idle", "gen": 0, "total": 0,
                "best": 0.0, "hist": [], "notes": "Click TRAIN or NEW JOB to start a run",
                "kind": None, "logic": None, "path": None, "alive": False,
            })
        if self.watching and self.watched_run and str(panel.get("run")) == str(self.watched_run):
            panel["watching"] = True
        else:
            panel["watching"] = False
        panel["library_open"] = self.library_open
        panel["catalog"] = tp.catalog() if self.library_open else None
        return panel

    def catalog(self) -> Dict[str, Any]:
        return tp.catalog()

    # ---- checkpoints / library ----

    def list_checkpoints(self, limit: int = 60) -> List[Dict[str, Any]]:
        """The newest checkpoints in data/ that an experiment plays."""
        paths = sorted((p for p in glob.glob(os.path.join(DATA, "*_gen*.pt")) if lab.owner(p)),
                       key=os.path.getmtime, reverse=True)
        return [
            {"path": p, "name": os.path.basename(p), "mtime": os.path.getmtime(p)}
            for p in paths[:limit]
        ]

    def load_checkpoint(self, path: str) -> str:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            alt = os.path.join(DATA, path)
            if os.path.isfile(alt):
                path = alt
            else:
                raise FileNotFoundError(path)
        if lab.owner(path):  # an experiment in lab/experiments: its own code, in its own process
            return self._load_hosted(path)
        return self._no_code(path)

    def _drop_hosted(self) -> None:
        if self.hosted is not None and hasattr(self.hosted, "close"):
            self.hosted.close()  # frees it in its experiment's process
        self.hosted = None
        self.hosted_error = None

    def _no_code(self, path: str) -> str:
        """A checkpoint no experiment owns and today's code can't load: say so instead of guessing."""
        self._drop_hosted()
        self.hosted_error = "No surviving code replays this run: no experiment in lab/experiments owns it."
        self._set_loaded(path)
        return path

    def _set_loaded(self, path: str) -> None:
        self.ckpt_path = path
        self.ckpt_id = checkpoint_id(path)
        self.model_label = os.path.basename(path)
        self.tick = 0
        self.trace = []

    @staticmethod
    def _start_key(path: str) -> str:
        eid = lab.owner(path)
        return f"{os.path.basename(path)}:{int(os.path.getmtime(path))}:{lab.render_stamp(eid, lab.run_of(path))}"

    @staticmethod
    def _thumbnail_verdicts(path: str) -> Optional[List[Any]]:
        """This checkpoint's verdict on each of its experiment's views, from its thumbnail (already played there,
        with the same code), or None when it has no thumbnail yet."""
        from web_viewer import preview
        hit = preview._disk_get(path)
        if not hit or not hit.get("ok") or os.path.basename(path) != hit.get("ckpt"):
            return None
        return [c.get("correct") for c in hit.get("cases", [])]

    @staticmethod
    def _right_view(views: List[Dict[str, Any]], verdicts: Optional[List[Any]]) -> Optional[Dict[str, Any]]:
        """Start on the first view this checkpoint gets right (not always the one case it misses)."""
        for v, ok in zip(views, verdicts or []):
            if ok:
                return v
        return None

    def _load_hosted(self, path: str) -> str:
        """Open a run an experiment owns, in that experiment's process (its frozen code + physics)."""
        if self.hosted is not None and hasattr(self.hosted, "close"):
            self.hosted.close()
        try:
            known = self._thumbnail_verdicts(path)
            remembered = _start_views().get(self._start_key(path)) if known is None else None
            sim = lab.open_sim(path, choose=lambda views: self._right_view(views, known) or remembered)
            if known is None and remembered is None:  # first time: find a right view by playing them, then remember it
                _remember_start(self._start_key(path), sim.open_on_a_right_view())
        except lab.WorkerError as e:
            msg = str(e)
            sim, self.hosted_error = None, msg.split("RuntimeError: ", 1)[1] if "RuntimeError: " in msg else msg
        self.hosted = sim
        if sim is not None:
            self.hosted_error = None
            for d in sim.info.get("layer_defs") or []:  # a layer the experiment starts switched on
                if "on" in d:
                    self.views.setdefault(d["key"], bool(d["on"]))
        self._set_loaded(path)
        return path

    def _hosted_bits_case(self, a: int, b: int) -> None:
        """The A/B toggles pick the case whose inputs match (when the task has A and B inputs)."""
        sim = self.hosted
        for c in sim.cases():
            if "A" in c.inputs and "B" in c.inputs and int(c.inputs["A"] > 0) == a and int(c.inputs["B"] > 0) == b:
                sim.reset(c.id)
                return

    def control(self, cid: str, value: Any = None) -> None:
        """A control the loaded experiment declares (info["controls"]): the experiment decides what it does."""
        if self.hosted is None or not hasattr(self.hosted, "control"):
            raise ValueError("this run has no controls")
        before = self.tick
        self.hosted.control(cid, value)
        self.tick = self.hosted.tick
        if self.tick != before or not cid.startswith("view:"):  # a view control (camera) keeps the episode going
            self.trace = []

    def set_case(self, case_id: str) -> None:
        if self.hosted is not None:
            self.hosted.reset(case_id)
        self.tick = 0
        self.trace = []

    def load_latest(self) -> Optional[str]:
        ckpts = self.list_checkpoints(1)
        if not ckpts:
            return None
        return self.load_checkpoint(ckpts[0]["path"])

    def _library(self) -> List[Dict[str, Any]]:
        if not os.path.isfile(LIBRARY_INDEX):
            return []
        try:
            with open(LIBRARY_INDEX, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_library(self, entries: List[Dict[str, Any]]) -> None:
        os.makedirs(LIBRARY_DIR, exist_ok=True)
        with open(LIBRARY_INDEX, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

    def list_library(self) -> List[Dict[str, Any]]:
        return self._library()

    def save_to_library(self, name: Optional[str] = None) -> Dict[str, Any]:
        os.makedirs(LIBRARY_DIR, exist_ok=True)
        entry_id = uuid.uuid4().hex[:8]
        if not (self.ckpt_path and os.path.isfile(self.ckpt_path)):
            raise FileNotFoundError("no checkpoint is open to save")
        # <the checkpoint's own name>_bookmark_<id>.pt: still names its run, so the run's experiment opens it
        stem = os.path.basename(self.ckpt_path)[:-3]
        named = f"{stem}_bookmark_{entry_id}.pt"
        dest = os.path.abspath(os.path.join(LIBRARY_DIR, named if lab.run_of(named) else f"{entry_id}.pt"))
        shutil.copy2(self.ckpt_path, dest)
        entries = self._library()
        base = (name or self.model_label or "model").strip() or "model"
        taken = {e.get("name") for e in entries}
        if base in taken:
            n = 2
            while f"{base} ({n})" in taken:
                n += 1
            base = f"{base} ({n})"
        session = None
        for text in (os.path.basename(self.ckpt_path or ""), base):
            m = re.search(r"route_([a-f0-9]+)_gen\d+", text)
            if m:
                session = m.group(1)
                break
        entry = {
            "id": entry_id,
            "name": base,
            "file": os.path.relpath(dest, ROOT),  # from the repo root, so it opens in any clone
            "checkpoint_id": checkpoint_id(self.ckpt_path),
            "session": session,
        }
        entries.insert(0, entry)
        self._write_library(entries)
        return entry

    @staticmethod
    def _library_file(entry: Dict[str, Any]) -> str:
        """Where this entry's checkpoint is here. Saved copies all sit in data/library/, so only the file's name
        counts: older entries hold the full path of the machine that saved them."""
        return os.path.join(LIBRARY_DIR, os.path.basename(str(entry.get("file") or "")))

    def load_library_entry(self, entry_id: str) -> str:
        for e in self._library():
            if e.get("id") == entry_id:
                return self.load_checkpoint(self._library_file(e))
        raise FileNotFoundError(entry_id)

    def rename_library_entry(self, entry_id: str, name: str) -> Dict[str, Any]:
        entries = self._library()
        clean = (name or "").strip() or "model"
        for entry in entries:
            if entry.get("id") == entry_id:
                entry["name"] = clean
                self._write_library(entries)
                return entry
        raise FileNotFoundError(entry_id)

    def delete_library_entry(self, entry_id: str) -> None:
        entries = self._library()
        keep = []
        removed = None
        for e in entries:
            if e.get("id") == entry_id:
                removed = e
            else:
                keep.append(e)
        if removed is None:
            raise FileNotFoundError(entry_id)
        self._write_library(keep)
        f = self._library_file(removed)
        if os.path.isfile(f):  # always inside data/library/
            try:
                os.remove(f)
            except OSError:
                pass

    # ---- training jobs (watch / spawn; does not kill existing) ----

    @staticmethod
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

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        """Replace NaN/Inf so FastAPI json.dumps does not blow up on job files."""
        if isinstance(obj, float):
            if obj != obj or obj in (float("inf"), float("-inf")):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: WebSession._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [WebSession._json_safe(v) for v in obj]
        return obj

    def list_jobs(self) -> List[Dict[str, Any]]:
        if not os.path.isdir(JOBS_DIR):
            return []
        out = []
        for name in sorted(os.listdir(JOBS_DIR), reverse=True):
            if not name.endswith(".json"):
                continue
            path = os.path.join(JOBS_DIR, name)
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(d, dict):
                continue
            if not tp.listed(d, alive=tp._pid_alive(d.get("pid"), path)):
                continue
            if d.get("run") is None and d.get("gen") is None and d.get("status") is None:
                continue
            hist = d.get("hist") or []
            if isinstance(hist, list) and len(hist) > 40:
                hist = hist[-40:]
            out.append(self._json_safe({
                "id": name.replace(".json", ""),
                "file": name,
                "path": path,
                "run": d.get("run"),
                "gen": d.get("gen"),
                "total": d.get("total"),
                "best": d.get("best"),
                "status": d.get("status"),
                "stage": d.get("stage"),
                "train_loss": d.get("train_loss"),
                "pid": d.get("pid"),
                "alive": tp._pid_alive(d.get("pid"), path),
                "source": d.get("source"),
                "hist": hist,
            }))
        return out

    def watch_job(self, run: Optional[str] = None) -> Dict[str, Any]:
        live = tp.live_jobs()
        jobs = live or self.list_jobs()
        picked = None
        if run:
            for j in jobs:
                if str(j.get("run")) == str(run) or str(j.get("id")) == str(run):
                    picked = j
                    break
            if picked is None:
                # allow viewing a past run id even if not live
                path = tp.find_job_path_for_run(str(run))
                if path:
                    self.show_run(str(run))
                    self.watching = True
                    self.watched_run = str(run)
                    return {"run": run, "path": path}
                raise FileNotFoundError(run)
        else:
            for j in jobs:
                if j.get("alive") and j.get("status") in ("running", "starting"):
                    picked = j
                    break
            if picked is None and jobs:
                picked = jobs[0]
        if not picked:
            self.watching = False
            self.watched_run = None
            return {}
        self.watching = True
        self.watched_run = str(picked.get("run") or picked.get("id"))
        if picked.get("path"):
            self.show_job(picked["path"])
        elif picked.get("run"):
            self.show_run(str(picked["run"]))
        return picked

    def unwatch(self) -> None:
        self.watching = False
        self.watched_run = None

    def sync_watch_checkpoint(self) -> Optional[str]:
        """If watching, load the run's newest checkpoint when a new one is saved (any experiment's naming)."""
        if not self.watching or not self.watched_run:
            return None
        paths = sorted(lab.checkpoints(self.watched_run), key=os.path.getmtime, reverse=True)
        if not paths:
            return None
        newest = paths[0]
        if newest != self.ckpt_path:
            self.load_checkpoint(newest)
            return newest
        return None

    @staticmethod
    def source_layout(seed: Optional[str]) -> Optional[str]:
        """The layout to keep training a checkpoint's run on: the run's own layout. A curriculum run that had
        already reached its random stage continues on random layouts (restarting it would go back to the
        single fixed layout and undo what it learned). None when the run's layout isn't known."""
        run = lab.run_of(seed or "")
        if not run:
            return None
        best = None
        for p in glob.glob(os.path.join(JOBS_DIR, "*.json")):
            try:
                j = json.load(open(p))
            except (OSError, ValueError):
                continue
            if j.get("run") == run and (best is None or (j.get("gen") or 0) > (best[0].get("gen") or 0)):
                best = (j, p)
        if not best:
            return None
        j, p = best
        layout = j.get("layout")
        if not layout:  # older jobs: the layout is only in the log header
            try:
                with open(p[:-5] + ".log", encoding="utf-8", errors="replace") as f:
                    lm = re.search(r"\blayout=(curriculum|random|fixed|jitter)\b", f.read(20000))
                layout = lm.group(1) if lm else None
            except OSError:
                layout = None
        if layout == "curriculum" and j.get("stage") == "random":
            return "random"
        return layout if layout in ("curriculum", "random", "fixed", "jitter") else None

    def spawn_train(
        self,
        *,
        layout: Optional[str] = None,
        steps: Optional[int] = None,
        seed_path: Optional[str] = None,
        warm_start: bool = True,
    ) -> Dict[str, Any]:
        """Start a headless training job (other jobs keep running). Continuing a run trains it with its own
        experiment's code version; a new run trains with the experiment that takes new runs, its working code
        frozen as a new version first, so the run replays with exactly the code that trained it."""
        os.makedirs(JOBS_DIR, exist_ok=True)
        job_id = uuid.uuid4().hex[:8]
        status_path = os.path.join(JOBS_DIR, f"{job_id}.json")
        log_path = os.path.join(JOBS_DIR, f"{job_id}.log")
        seed = seed_path
        if warm_start and not seed and self.ckpt_path and os.path.isfile(self.ckpt_path):
            seed = self.ckpt_path
        if seed and not os.path.isfile(seed):
            seed = None
        eid = lab.owner(seed) if seed else None
        if eid:  # continuing an experiment's run: only that experiment's own code trains it
            version = lab.version_of(eid, lab.run_of(seed))
        else:
            eid = lab.new_runs_experiment()
            if not eid:
                raise RuntimeError('no experiment takes new runs (none has "new_runs": true in experiment.json)')
            seed = None  # a checkpoint no experiment owns can't be continued with any code we know
            sys.path.insert(0, os.path.join(ROOT, "lab"))
            import freeze  # lab/freeze.py
            version = freeze.freeze_src(eid)
        if not layout:  # keep training on the layout the source run was trained on
            layout = self.source_layout(seed) or None
        opts = {"model": seed, "layout": layout}
        if steps:
            opts["steps"] = int(steps)
        c = lab.train_command(eid, opts, version=version)
        cmd, env, cwd = c["argv"], c["env"], c["cwd"]
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump({
                "run": "…", "created": time.time(), "status": "starting", "gen": 0, "total": int(steps or 0), "best": 0.0, "hist": [],
                "kind": "route", "source": os.path.basename(seed) if seed else f"fresh ({eid})",
                "notes": f"web viewer spawn layout={layout or 'default'}",
                "experiment": eid, "version": version,
            }, f)
        env["CARGO_JOB_STATUS"] = status_path
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env,
                stdin=subprocess.DEVNULL,
                stdout=logf, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        with open(status_path, encoding="utf-8") as f:
            d = json.load(f)
        d["pid"] = proc.pid
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump(d, f)
        self.watching = True
        self.watched_run = None  # filled once job writes run id
        self.view_job_path = status_path
        self.view_run = None
        self.library_open = False
        return {"id": job_id, "pid": proc.pid, "log": log_path, "status": status_path, "cmd": cmd}

    def stop_job(self, job_id: Optional[str] = None, pid: Optional[int] = None) -> Dict[str, Any]:
        import signal

        target_pid = pid
        status_path = None
        if job_id:
            status_path = os.path.join(JOBS_DIR, f"{job_id}.json")
            if not os.path.isfile(status_path):
                status_path = os.path.join(JOBS_DIR, job_id if job_id.endswith(".json") else f"{job_id}.json")
            if os.path.isfile(status_path):
                with open(status_path, encoding="utf-8") as f:
                    d = json.load(f)
                target_pid = target_pid or d.get("pid")
        if not target_pid:
            raise ValueError("no pid")
        target_pid = int(target_pid)
        if not tp._pid_alive(target_pid, status_path):
            # already gone (or its pid now belongs to another process): never signal that one
            if status_path and os.path.isfile(status_path):
                with open(status_path, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("status") in ("starting", "running"):
                    d["status"] = "stopped"
                    with open(status_path, "w", encoding="utf-8") as f:
                        json.dump(d, f)
            return {"ok": True, "pid": target_pid, "already_stopped": True}
        try:
            os.killpg(os.getpgid(target_pid), signal.SIGTERM)
        except OSError:
            try:
                os.kill(target_pid, signal.SIGTERM)
            except OSError as e:
                raise RuntimeError(str(e)) from e
        if status_path and os.path.isfile(status_path):
            try:
                with open(status_path, encoding="utf-8") as f:
                    d = json.load(f)
                d["status"] = "stopped"
                with open(status_path, "w", encoding="utf-8") as f:
                    json.dump(d, f)
            except (OSError, json.JSONDecodeError):
                pass
        if self.watched_run and status_path:
            try:
                with open(status_path, encoding="utf-8") as f:
                    d = json.load(f)
                if str(d.get("run")) == str(self.watched_run):
                    self.unwatch()
            except Exception:
                pass
        return {"ok": True, "pid": target_pid}

    def set_paused(self, paused: Optional[bool] = None) -> bool:
        self.paused = (not self.paused) if paused is None else bool(paused)
        return self.paused

    def list_run_gens(self, run: str, limit: int = 80) -> List[Dict[str, Any]]:
        paths = sorted(lab.checkpoints(run), key=os.path.getmtime, reverse=True)
        out = []
        for p in paths[:limit]:
            m = lab.CKPT_NAME.match(os.path.basename(p))
            out.append({
                "path": p,
                "name": os.path.basename(p),
                "gen": int(m.group(2)) if m else None,
                "score": float(m.group(3)) if m and m.group(3) not in (None, "", "-", ".") else None,  # its file name's score
                "mtime": os.path.getmtime(p),
            })
        return out

    # ---- frame payload ----

    def _hosted_trace(self, meta: Dict[str, Any]) -> None:
        if isinstance(meta.get("series"), dict):  # the experiment says what to record each tick
            self.trace.append({"tick": float(meta["tick"]), **{k: (None if v is None else float(v))
                                                               for k, v in meta["series"].items()}})
            if len(self.trace) > 200:
                del self.trace[0]
            return
        ro = list(meta.get("readouts", {}).items())
        p = ro[0][1] if ro else {"now": 0.0, "peak": 0.0, "target": 0.0}
        q = ro[1][1] if len(ro) > 1 else {"now": 0.0, "peak": 0.0, "target": 0.0}
        self.trace.append({"tick": float(meta["tick"]), "err": float(meta.get("err") or 0.0),
                           "P": float(p["now"] or 0), "S": float(q["now"] or 0),
                           "A": float(meta.get("inputs", {}).get("A", 0.0)), "B": float(meta.get("inputs", {}).get("B", 0.0)),
                           "tgt_P": float(p["target"] or 0), "tgt_S": float(q["target"] or 0)})
        if len(self.trace) > 200:
            del self.trace[0]

    def _hosted_frame(self, light: bool) -> Dict[str, Any]:
        """The viewer frame for a past generation: same schema, plus generic markers and cases."""
        sim = self.hosted
        if sim is None:  # no simulator for this run: an empty lattice and the reason
            H = 64
            rgba = np.zeros((H, H, 4), dtype=np.uint8)
            rgba[..., :3] = (13, 17, 24)
            rgba[..., 3] = 255
            meta, info = {"tick": 0, "ticks": 0, "markers": [], "readouts": {}, "err": None}, {
                "family": "", "arch": "", "task": "", "cases": [], "layers": [], "layouts": [], "ticks": 0, "warmup": 0,
                "grid": H, "threshold": None, "backend": "none"}
        else:
            info = sim.info
            rgba, meta = sim.frame(dict(self.views))
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        self._last_rgba = rgba.tobytes()
        self._last_rgba_h, self._last_rgba_w = int(rgba.shape[0]), int(rgba.shape[1])
        markers = meta.get("markers", [])
        ports = {m["id"]: m["pos"] for m in markers}
        ro = list(meta.get("readouts", {}).items())
        zero = {"now": 0.0, "peak": 0.0, "target": 0.0}
        p, q = (ro[0][1] if ro else zero), (ro[1][1] if len(ro) > 1 else zero)
        case = sim.case if sim is not None else None
        ins = case.inputs if case is not None else {}
        thr = info.get("threshold")
        panel, training = None, False
        if not light:
            try:
                panel = self.train_panel()
            except Exception:
                panel = None
            training = bool(tp.live_jobs())
        return {
            "tick": int(meta.get("tick", 0)), "route_steps": int(info.get("ticks") or 0),
            "warmup_steps": int(info.get("warmup") or 0), "grid": int(info.get("grid") or 64), "paused": self.paused,
            "bits": {"a": int(float(ins.get("A", 0)) > 0), "b": int(float(ins.get("B", 0)) > 0)},
            "ports": ports,
            "peaks": {"P": float(p["peak"] or 0), "S": float(q["peak"] or 0), "P_now": float(p["now"] or 0),
                      "S_now": float(q["now"] or 0),
                      "A_max": float(meta.get("inputs", {}).get("A", 0.0)), "B_max": float(meta.get("inputs", {}).get("B", 0.0))},
            "targets": {"P": float(p["target"] or 0), "S": float(q["target"] or 0)},  # an organism has none
            "active": {m["id"]: bool(m["on"]) for m in markers if m["role"] == "output"},
            "err": meta.get("err"), "threshold": thr if thr is not None else 0.5,
            "ckpt": os.path.basename(self.ckpt_path) if self.ckpt_path else None, "ckpt_path": self.ckpt_path,
            "ckpt_id": self.ckpt_id, "model_label": self.model_label, "arch": info.get("arch"),
            "views": dict(self.views), "notes": {}, "arrows": [], "arrow_stride": 1,
            "image_w": self._last_rgba_w, "image_h": self._last_rgba_h, "watching": self.watching,
            "watched_run": self.watched_run, "library_open": self.library_open, "training": training, "panel": panel,
            "trace": [] if light else self.trace, "logic": info.get("task"), "device": str(self.device),
            "time": time.time(), "light": light,
            # generic (any generation)
            "hosted": {
                "backend": info.get("backend"), "family": info.get("family"), "task": info.get("task"),
                "markers": markers, "case": case.id if case is not None else None,
                "cases": [{"id": c["id"], "label": c["label"], "want": c["want"]} for c in info.get("cases", [])],
                "layers": info.get("layers", []), "layouts": info.get("layouts", []),
                "layout": meta.get("layout"), "fidelity": info.get("fidelity", "exact"),
                "fidelity_note": info.get("fidelity_note", ""), "error": self.hosted_error,
                "outputs": [k for k, _ in ro],
                # declared by the experiment (lab/experiments): its controls, episode charts, this tick's values
                "controls": info.get("controls"), "episode_charts": info.get("episode_charts"),
                "layer_defs": info.get("layer_defs"),
                "drag": info.get("drag"),  # "turn": dragging the sim turns its camera (control view:turn)
                "series": meta.get("series"), "score": meta.get("score"),
            },
        }

    def frame(self, *, light: bool = False) -> Dict[str, Any]:
        """Build a viewer frame.

        light=True: skip train-panel / job scans / watch sync — used for smooth play.
        """
        if self.watching and not light:
            try:
                self.sync_watch_checkpoint()
            except Exception:
                pass
        return self._hosted_frame(light)

    def lattice_bytes(self) -> Tuple[bytes, int, int]:
        """Raw RGBA bytes for the last composed frame (calls frame() if needed)."""
        if not getattr(self, "_last_rgba", None):
            self.frame(light=True)
        return self._last_rgba, self._last_rgba_w, self._last_rgba_h

    def tick_packet(self, n: int = 1, *, light: bool = True, past_end: bool = False) -> bytes:
        """One round-trip play payload: header + JSON meta + raw RGBA.

        Layout (big-endian):
          u32 width | u32 height | u32 meta_len | meta_utf8 | rgba_u8[w*h*4]
        """
        if self.hosted is not None:
            self.hosted.past_end = bool(past_end)
        self.step(n)
        meta = self.frame(light=light)
        meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        w, h = self._last_rgba_w, self._last_rgba_h
        return struct.pack(">III", w, h, len(meta_b)) + meta_b + self._last_rgba
