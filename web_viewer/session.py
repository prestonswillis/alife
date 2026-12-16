"""Headless episode session for the web viewer — parity with ExcitableCASimulationManager."""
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

from config import (
    A_INIT_G,
    CA_RESIDUAL_SCALE,
    DEFAULT_G,
    HIDDEN_DIM,
    MLP_DIM,
    PULSE_RADIUS,
    ROUTE_STEPS,
    TRAINING_STEPS,
    VIEWER_WORLD_SIZE,
    WARMUP_STEPS,
)
from excitable_ca.routing import (
    LOGIC_TARGETS,
    SINK_TARGET,
    TASK,
    WaveguideRouter,
    checkpoint_id_of_file,
    fixed_sink,
    fixed_sites,
    routing_blob_from_model,
    routing_model_from_blob,
    sample_layouts,
)
from web_viewer.render import compose_rgba
from web_viewer import sims
from web_viewer import train_panel as tp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
LIBRARY_DIR = os.path.join(DATA, "library")
LIBRARY_INDEX = os.path.join(LIBRARY_DIR, "index.json")
JOBS_DIR = os.path.join(DATA, "jobs")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class WebSession:
    @property
    def model(self) -> WaveguideRouter:
        return self._model

    @model.setter
    def model(self, net: WaveguideRouter) -> None:
        # A new model gets a fresh cache key; load_checkpoint() replaces it with the file's
        # identity so revisiting a checkpoint reuses its configured states.
        self._model = net
        self._model_gen = getattr(self, "_model_gen", 0) + 1
        self._model_key = ("gen", self._model_gen)
        if not hasattr(self, "_cfg_cache"):
            self._cfg_cache = {}

    def __init__(self, world_size: int = VIEWER_WORLD_SIZE, device: Optional[torch.device] = None):
        self.device = device or pick_device()
        self.world_size = int(world_size)
        self.ckpt_path: Optional[str] = None
        self.ckpt_id = "—"
        self.model_label = "fresh waveguide router"
        self.model = WaveguideRouter(
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            warmup_steps=WARMUP_STEPS,
            route_steps=ROUTE_STEPS,
            pulse_radius=PULSE_RADIUS,
            ca_residual_scale=CA_RESIDUAL_SCALE,
            default_g=DEFAULT_G,
            a_init_g=A_INIT_G,
        ).to(self.device).eval()

        self.input_bits = [1, 0]
        a, b, p = fixed_sites(self.world_size)
        self.input_positions = [a, b]
        self.port_position = p
        self.sink_position = fixed_sink(self.world_size)
        self.tick = 0
        self.episode_peak_y = 0.0
        self.episode_peak_s = 0.0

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

        # A checkpoint the live code can't run is driven through its generation's backend (web_viewer.sims).
        self.hosted: Optional[sims.Sim] = None
        self.hosted_error: Optional[str] = None
        self._targets = (0.0, 0.0)
        self._targets_bits: Optional[Tuple[int, int]] = None
        self._win_key = None
        self.state = self._new_state()
        self.baseline = self._clone(self.state)
        self._baseline_tick = 0

    @staticmethod
    def _clone(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in state.items()}

    def _ports(self) -> torch.Tensor:
        return torch.tensor(
            [[self.port_position, self.sink_position]], dtype=torch.long, device=self.device
        )

    def _layout_key(self):
        return (
            getattr(self, "_model_key", None), self.world_size,
            tuple(tuple(int(v) for v in p) for p in self.input_positions),
            tuple(int(v) for v in self.port_position), tuple(int(v) for v in self.sink_position),
        )

    def _new_state(self) -> Dict[str, torch.Tensor]:
        """State after the configuration warmup. The warmup depends only on the model and
        the port layout (not the A/B bits), so it's computed once per (model, layout) and cloned."""
        key = self._layout_key()
        cached = self._cfg_cache.get(key)
        if cached is None:
            inputs = torch.tensor([self.input_positions], dtype=torch.long, device=self.device)
            cached = self.model.init_state(
                1, self.world_size, device=self.device,
                port_positions=self._ports(), input_positions=inputs,
            )
            if len(self._cfg_cache) >= 32:  # ~10 MB of GPU tensors at 64²
                self._cfg_cache.pop(next(iter(self._cfg_cache)))
            self._cfg_cache[key] = cached
        return self._clone(cached)

    def _port_windows(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flat indices of the 3x3 torus windows around P and S (built once per layout)."""
        key = (self.world_size, tuple(self.port_position), tuple(self.sink_position), str(self.device))
        if self._win_key != key:
            H = self.world_size
            idx = []
            for (y, x) in (self.port_position, self.sink_position):
                idx.append([((y + dy) % H) * H + ((x + dx) % H) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
            self._win_idx = torch.tensor(idx, dtype=torch.long, device=self.device)  # (2, 9)
            self._win_key = key
        return self._win_idx

    def _tick_stats(self) -> Tuple[float, float, float, float]:
        """(P peak, S peak, A max, B max) for the current state with ONE GPU->CPU transfer."""
        u = self.state["u"][0]
        a_field = u[0].reshape(-1)
        win = a_field[self._port_windows()].amax(dim=1)          # (2,)
        stats = torch.cat([win, u[0].amax().reshape(1), u[1].amax().reshape(1)])
        p, s, a, b = stats.float().cpu().tolist()
        return p, s, a, b

    def _current_targets(self) -> Tuple[float, float]:
        bits = (int(self.input_bits[0]), int(self.input_bits[1]))
        if self._targets_bits != bits:
            self._targets = (self.target_p(), self.target_s())
            self._targets_bits = bits
        return self._targets

    def _catch_up_baseline(self) -> None:
        """The pulse-free baseline is only needed for the H overlay; it is stepped lazily.
        Rebuild it to the current tick when it has fallen behind."""
        if self._baseline_tick == self.tick:
            return
        if self._baseline_tick > self.tick:
            self.baseline = self._new_state()
            self._baseline_tick = 0
        with torch.no_grad():
            while self._baseline_tick < self.tick:
                self.baseline = self.model.step_state(self.baseline, pulse=None)
                self._baseline_tick += 1

    def set_view(self, name: str, enabled: Optional[bool] = None) -> Dict[str, bool]:
        if name not in self.views:
            raise KeyError(name)
        self.views[name] = (not self.views[name]) if enabled is None else bool(enabled)
        return dict(self.views)

    # ---- layouts / inputs / episode ----

    def use_fixed_layout(self) -> None:
        if self.hosted is not None:
            if "fixed" in self.hosted.info["layouts"]:
                self.hosted.reset(layout="fixed")
            return
        a, b, p = fixed_sites(self.world_size)
        self.input_positions = [a, b]
        self.port_position = p
        self.sink_position = fixed_sink(self.world_size)

    def use_random_layout(self) -> None:
        if self.hosted is not None:
            if "random" in self.hosted.info["layouts"]:
                self.hosted.reset(layout="random")
            return
        pos, port = sample_layouts(1, self.world_size, route_steps=self.model.route_steps)
        self.input_positions = [
            tuple(int(v) for v in pos[0, 0]),
            tuple(int(v) for v in pos[0, 1]),
        ]
        self.port_position = tuple(int(v) for v in port[0, 0])
        self.sink_position = tuple(int(v) for v in port[0, 1])

    def set_inputs(self, bit_a: int, bit_b: int) -> None:
        self.input_bits = [1 if bit_a else 0, 1 if bit_b else 0]
        if self.hosted is not None:
            self._hosted_bits_case(self.input_bits[0], self.input_bits[1])

    def toggle_input(self, idx: int) -> None:
        bits = list(self.input_bits)
        bits[idx] = 0 if bits[idx] else 1
        self.set_inputs(bits[0], bits[1])

    def begin_episode(self) -> None:
        if self.hosted is not None or self.hosted_error:
            if self.hosted is not None:
                self.hosted.reset()
            self.tick = 0
            self.trace = []
            return
        self.state = self._new_state()
        self.baseline = self._clone(self.state)
        self._baseline_tick = 0
        self.tick = 0
        self.episode_peak_y = 0.0
        self.episode_peak_s = 0.0
        self.trace = []

    def _record_trace(self, stats: Optional[Tuple[float, float, float, float]] = None) -> None:
        p, s, a, b = stats if stats is not None else self._tick_stats()
        tgt_p, tgt_s = self._current_targets()
        self.trace.append({
            "tick": float(self.tick),
            "err": max(abs(self.episode_peak_y - tgt_p), abs(self.episode_peak_s - tgt_s)),
            "P": p,
            "S": s,
            "A": a,
            "B": b,
            "tgt_P": tgt_p,
            "tgt_S": tgt_s,
        })
        if len(self.trace) > 200:
            del self.trace[0]

    def _port_peak(self, where: Tuple[int, int]) -> float:
        y, x = where
        H = self.world_size
        field = self.state["u"][0, 0]
        peak = 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                peak = max(peak, float(field[(y + dy) % H, (x + dx) % H]))
        return peak

    def mod_delta(self) -> torch.Tensor:
        self._catch_up_baseline()
        return self.state["mod"][0, 0] - self.baseline["mod"][0, 0]

    def target_p(self) -> float:
        a, b = (torch.tensor(float(v)) for v in self.input_bits)
        return float(LOGIC_TARGETS[TASK](a, b))

    def target_s(self) -> float:
        a, b = (torch.tensor(float(v)) for v in self.input_bits)
        return float(SINK_TARGET(a, b))

    def step(self, n: int = 1) -> None:
        if self.paused:
            return
        n = max(1, int(n))
        if self.hosted is not None or self.hosted_error:
            if self.hosted is not None:
                for _ in range(n):
                    self.hosted.step(1)
                    _, meta = self.hosted.frame({"waves": False, "port_glow": False})
                    self.tick = self.hosted.tick
                    self._hosted_trace(meta)
            return
        pos = torch.tensor([self.input_positions], dtype=torch.long, device=self.device)
        bits = torch.tensor(
            [[float(self.input_bits[0]), float(self.input_bits[1])]],
            dtype=torch.float32, device=self.device,
        )
        pulse = None
        if float(bits.sum()) > 0.0:
            pulse = self.model.encode_inputs(bits, pos, self.world_size, self.device)
        track_baseline = bool(self.views.get("modulation"))
        if track_baseline:
            self._catch_up_baseline()
        with torch.no_grad():
            for _ in range(n):
                self.state = self.model.step_state(self.state, pulse=pulse)
                if track_baseline:
                    self.baseline = self.model.step_state(self.baseline, pulse=None)
                    self._baseline_tick += 1
                self.tick += 1
                stats = self._tick_stats()
                self.episode_peak_y = max(self.episode_peak_y, stats[0])
                self.episode_peak_s = max(self.episode_peak_s, stats[1])
                self._record_trace(stats)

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
        else:
            panel = tp.enrich_panel({
                "run": "—", "status": "idle", "gen": 0, "total": 0,
                "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
                "hist": [], "quad": [], "notes": "Click TRAIN or NEW JOB to start waveguide routing",
                "kind": "route", "logic": TASK, "path": None, "alive": False,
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
        paths = sorted(glob.glob(os.path.join(DATA, "route_*.pt")), key=os.path.getmtime, reverse=True)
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
        backend, _family = sims.detect(path, torch.load(path, map_location="cpu", weights_only=False))
        if backend != "current":
            return self._load_hosted(path)
        self.hosted = None
        self.hosted_error = None
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.model = routing_model_from_blob(blob, device=self.device)
        try:
            self._model_key = ("ckpt", path, os.stat(path).st_mtime_ns)
        except OSError:
            pass
        self.ckpt_path = path
        self.ckpt_id = checkpoint_id_of_file(path)
        self.model_label = os.path.basename(path)
        self.begin_episode()
        return path

    def _load_hosted(self, path: str) -> str:
        """Open a past generation's checkpoint through its own backend (frozen code + physics)."""
        try:
            sim = sims.open_sim(path, self.device)
        except sims.NoSimulator as e:
            sim, self.hosted_error = None, str(e)
        self.hosted = sim
        if sim is not None:
            self.hosted_error = None
        self.ckpt_path = path
        self.ckpt_id = checkpoint_id_of_file(path) if os.path.basename(path).startswith("route_") else \
            re.sub(r"^(cnn_field|cnn_es)_([0-9a-f]{4})_gen(\d+).*", r"\2-\3", os.path.basename(path))
        self.model_label = os.path.basename(path)
        self.tick = 0
        self.trace = []
        return path

    def _hosted_bits_case(self, a: int, b: int) -> None:
        """The A/B toggles pick the case whose inputs match (when the task has A and B inputs)."""
        sim = self.hosted
        for c in sim.cases():
            if "A" in c.inputs and "B" in c.inputs and int(c.inputs["A"] > 0) == a and int(c.inputs["B"] > 0) == b:
                sim.reset(c.id)
                return

    def set_case(self, case_id: str) -> None:
        if self.hosted is not None:
            self.hosted.reset(case_id)
            self.tick = 0
            self.trace = []
            return
        if len(case_id) == 2 and case_id.isdigit():
            self.set_inputs(int(case_id[0]), int(case_id[1]))
        self.begin_episode()

    def load_latest(self) -> Optional[str]:
        ckpts = self.list_checkpoints(1)
        if not ckpts:
            return None
        return self.load_checkpoint(ckpts[0]["path"])

    def load_random_weights(self, seed: Optional[int] = None) -> Dict[str, Any]:
        seed = int(seed if seed is not None else torch.randint(0, 10**6, (1,)).item())
        net = WaveguideRouter(
            hidden_dim=HIDDEN_DIM, mlp_dim=MLP_DIM,
            warmup_steps=WARMUP_STEPS, route_steps=ROUTE_STEPS,
            pulse_radius=PULSE_RADIUS, ca_residual_scale=CA_RESIDUAL_SCALE,
            default_g=DEFAULT_G, a_init_g=A_INIT_G,
        ).to(self.device)
        gen = torch.Generator().manual_seed(seed)
        scale = 10.0 ** (-1.3 + 0.8 * float(torch.rand(1, generator=gen)))
        with torch.no_grad():
            for p in net.parameters():
                if p.requires_grad:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype, device=p.device) * scale)
        self.model = net.eval()
        self.hosted = None
        self.hosted_error = None
        self.ckpt_path = None
        self.ckpt_id = f"rand-{seed:06d}"
        self.model_label = f"random WaveguideRouter (seed {seed:06d})"
        self.begin_episode()
        return {"seed": seed, "scale": scale}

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
        dest = os.path.abspath(os.path.join(LIBRARY_DIR, f"{entry_id}.pt"))
        if self.ckpt_path and os.path.isfile(self.ckpt_path):
            shutil.copy2(self.ckpt_path, dest)
        else:
            torch.save(routing_blob_from_model(self.model), dest)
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
            "file": dest,
            "checkpoint_id": checkpoint_id_of_file(dest),
            "session": session,
        }
        entries.insert(0, entry)
        self._write_library(entries)
        return entry

    def load_library_entry(self, entry_id: str) -> str:
        for e in self._library():
            if e.get("id") == entry_id:
                return self.load_checkpoint(e["file"])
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
        f = removed.get("file")
        if f and os.path.isfile(f) and os.path.abspath(f).startswith(os.path.abspath(LIBRARY_DIR)):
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
            kind = d.get("kind")
            if kind not in (None, "route"):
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
                "alive": self._pid_alive(d.get("pid")),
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
        """If watching, load newest matching route_{run}_*.pt when it advances."""
        if not self.watching or not self.watched_run:
            return None
        pattern = os.path.join(DATA, f"route_{self.watched_run}_gen*.pt")
        paths = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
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
        m = re.match(r"(?:route|cnn_field|cnn_es|cnn)_([0-9a-f]{4})_gen", os.path.basename(seed or ""))
        if not m:
            return None
        best = None
        for p in glob.glob(os.path.join(JOBS_DIR, "*.json")):
            try:
                j = json.load(open(p))
            except (OSError, ValueError):
                continue
            if j.get("run") == m.group(1) and (best is None or (j.get("gen") or 0) > (best[0].get("gen") or 0)):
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
        steps: int = TRAINING_STEPS,
        seed_path: Optional[str] = None,
        warm_start: bool = True,
    ) -> Dict[str, Any]:
        """Spawn a headless train job (does not stop other jobs)."""
        import signal  # noqa: F401 — kept for stop_job symmetry

        os.makedirs(JOBS_DIR, exist_ok=True)
        job_id = uuid.uuid4().hex[:8]
        status_path = os.path.join(JOBS_DIR, f"{job_id}.json")
        log_path = os.path.join(JOBS_DIR, f"{job_id}.log")
        seed = seed_path
        if warm_start and not seed and self.ckpt_path and os.path.isfile(self.ckpt_path):
            seed = self.ckpt_path
        if seed and not os.path.isfile(seed):
            seed = None
        if not layout:  # keep training on the layout the source run was trained on
            layout = self.source_layout(seed) or "curriculum"
        source_label = os.path.basename(seed) if seed else "fresh waveguide router"
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump({
                "run": "…",
                "status": "starting",
                "gen": 0,
                "total": int(steps),
                "best": 0.0,
                "hist": [],
                "kind": "route",
                "source": source_label,
                "logic": TASK,
                "notes": f"web viewer spawn layout={layout}",
            }, f)
        cmd = [
            sys.executable, "-u", os.path.join(ROOT, "main.py"),
            "--train",
            "--layout", layout,
            "--steps", str(int(steps)),
        ]
        if seed and os.path.isfile(seed):
            cmd.extend(["--model", seed])
        env = os.environ.copy()
        env["CARGO_JOB_STATUS"] = status_path
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env,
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
        paths = [p for pat in (f"route_{run}_gen*.pt", f"cnn_field_{run}_gen*.pt", f"cnn_es_{run}_gen*.pt")
                 for p in glob.glob(os.path.join(DATA, pat))]
        paths = sorted(paths, key=os.path.getmtime, reverse=True)
        out = []
        for p in paths[:limit]:
            m = re.search(r"_gen(\d+)_", os.path.basename(p))
            out.append({
                "path": p,
                "name": os.path.basename(p),
                "gen": int(m.group(1)) if m else None,
                "mtime": os.path.getmtime(p),
            })
        return out

    # ---- frame payload ----

    def sim_tensors(self) -> Dict[str, Any]:
        return {
            "u": self.state["u"][0, 0].detach().float().cpu(),
            "u_b": self.state["u"][0, 1].detach().float().cpu(),
            "g": self.state["g"][0, 0].detach().float().cpu(),
            "theta": self.state["theta"][0, 0].detach().float().cpu(),
            "mod_delta": (
                self.mod_delta().detach().float().cpu() if self.views.get("modulation")
                else torch.zeros_like(self.state["u"][0, 0], dtype=torch.float32, device="cpu")
            ),
            "port_position": self.port_position,
            "sink_position": self.sink_position,
            "input_positions": self.input_positions,
            "input_bits": self.input_bits,
            # Resistive-medium constants for the C overlay (u' = inflow / (inflow + 1 + leak*theta)).
            "leak_gain": float(getattr(getattr(self.model, "media", None), "leak_gain", 1.0)),
            "g_max": float(getattr(self.model, "g_max", 1.0)),
            "theta_min": float(getattr(self.model, "theta_min", 0.0)),
        }

    def _hosted_trace(self, meta: Dict[str, Any]) -> None:
        ro = list(meta.get("readouts", {}).items())
        p = ro[0][1] if ro else {"now": 0.0, "peak": 0.0, "target": 0.0}
        q = ro[1][1] if len(ro) > 1 else {"now": 0.0, "peak": 0.0, "target": 0.0}
        self.trace.append({"tick": float(meta["tick"]), "err": float(meta.get("err") or 0.0),
                           "P": float(p["now"]), "S": float(q["now"]),
                           "A": float(meta.get("inputs", {}).get("A", 0.0)), "B": float(meta.get("inputs", {}).get("B", 0.0)),
                           "tgt_P": float(p["target"]), "tgt_S": float(q["target"])})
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
            "peaks": {"P": float(p["peak"]), "S": float(q["peak"]), "P_now": float(p["now"]), "S_now": float(q["now"]),
                      "A_max": float(meta.get("inputs", {}).get("A", 0.0)), "B_max": float(meta.get("inputs", {}).get("B", 0.0))},
            "targets": {"P": float(p["target"]), "S": float(q["target"])},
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
        if self.hosted is not None or self.hosted_error:
            return self._hosted_frame(light)

        sim = self.sim_tensors()
        rgba, arrows, notes = compose_rgba(
            sim,
            waves=self.views["waves"],
            port_glow=self.views["port_glow"],
            threshold=self.views["threshold"],
            modulation=self.views["modulation"],
            conducts=self.views["conducts"],
        )
        # Stash raw RGBA for /api/lattice and /api/tick — never base64 in JSON.
        rgba_u8 = np.ascontiguousarray(rgba, dtype=np.uint8)
        self._last_rgba = rgba_u8.tobytes()
        self._last_rgba_w = int(rgba_u8.shape[1])
        self._last_rgba_h = int(rgba_u8.shape[0])

        thr = float(self.model.event_threshold)
        u_cpu = sim["u"]
        H = self.world_size
        def _peak_cpu(where):
            y, x = where
            return max(float(u_cpu[(y + dy) % H, (x + dx) % H]) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        peak_p = _peak_cpu(self.port_position)
        peak_s = _peak_cpu(self.sink_position)
        target, target_s = self._current_targets()
        err = max(abs(self.episode_peak_y - target), abs(self.episode_peak_s - target_s))

        panel = None
        training = False
        if not light:
            try:
                panel = self.train_panel()
                if self.watching and panel.get("run") not in (None, "—", "…"):
                    self.watched_run = str(panel["run"])
            except Exception:
                panel = None
            training = bool(tp.live_jobs())

        out = {
            "tick": self.tick,
            "route_steps": int(self.model.route_steps),
            "warmup_steps": int(self.model.warmup_steps),
            "grid": self.world_size,
            "paused": self.paused,
            "bits": {"a": self.input_bits[0], "b": self.input_bits[1]},
            "ports": {
                "A": list(self.input_positions[0]),
                "B": list(self.input_positions[1]),
                "P": list(self.port_position),
                "S": list(self.sink_position),
            },
            "peaks": {
                "P": self.episode_peak_y,
                "S": self.episode_peak_s,
                "P_now": peak_p,
                "S_now": peak_s,
                "A_max": float(sim["u"].max()),
                "B_max": float(sim["u_b"].max()),
            },
            "targets": {"P": target, "S": target_s},
            "active": {
                "P": self.episode_peak_y >= thr,
                "S": self.episode_peak_s >= thr,
            },
            "err": err,
            "threshold": thr,
            "ckpt": os.path.basename(self.ckpt_path) if self.ckpt_path else None,
            "ckpt_path": self.ckpt_path,
            "ckpt_id": self.ckpt_id,
            "model_label": self.model_label,
            "arch": self.model.spec().get("arch") if not light else None,
            "views": dict(self.views),
            "notes": notes if not light else {},
            # C's vector field is a fixed sparse grid (<= 16x16), cheap enough to send every tick.
            "arrows": [{"y": y, "x": x, "vx": round(vx, 3), "vy": round(vy, 3)} for y, x, vx, vy in arrows],
            "arrow_stride": int(notes.get("C_stride", 1)) if arrows else 1,
            "image_w": self._last_rgba_w,
            "image_h": self._last_rgba_h,
            "watching": self.watching,
            "watched_run": self.watched_run,
            "library_open": self.library_open,
            "training": training,
            "panel": panel,
            "trace": [] if light else self.trace,
            "logic": TASK,
            "device": str(self.device),
            "time": time.time(),
            "light": light,
        }
        return out

    def lattice_bytes(self) -> Tuple[bytes, int, int]:
        """Raw RGBA bytes for the last composed frame (calls frame() if needed)."""
        if not getattr(self, "_last_rgba", None):
            self.frame(light=True)
        return self._last_rgba, self._last_rgba_w, self._last_rgba_h

    def tick_packet(self, n: int = 1, *, light: bool = True) -> bytes:
        """One round-trip play payload: header + JSON meta + raw RGBA.

        Layout (big-endian):
          u32 width | u32 height | u32 meta_len | meta_utf8 | rgba_u8[w*h*4]
        """
        self.step(n)
        meta = self.frame(light=light)
        meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        w, h = self._last_rgba_w, self._last_rgba_h
        return struct.pack(">III", w, h, len(meta_b)) + meta_b + self._last_rgba
