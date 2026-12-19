"""Learned Cellular Automata with Excitable-Media Interfaces (V1.0) — Interactive OpenGL Viewer & Trainer."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from config import (
    BATCH_SIZE,
    DEBUG_PRINT_INTERVAL,
    DEVICE_TYPE,
    EVAL_EVERY,
    GRID_SIZE,
    HELDOUT_N,
    HIDDEN_DIM,
    LEARNING_RATE,
    MLP_DIM,
    OPENGL_CLEAR_COLOR_A,
    OPENGL_CLEAR_COLOR_B,
    OPENGL_CLEAR_COLOR_G,
    OPENGL_CLEAR_COLOR_R,
    PIXEL_SCALE_FACTOR,
    PULSE_RADIUS,
    RENDERING_BASE_FPS,
    RENDERING_FPS,
    SAVE_EVERY,
    TRAINING_EPISODES,
    UNROLL_STEPS,
    VIEWER_WORLD_SIZE,
)
from excitable_ca.media import InputEncoder
from excitable_ca import (
    LearnedCAExcitableSystem,
    XOR_INPUT_NAMES,
    XOR_OUTPUT_NAMES,
    blob_from_model,
    checkpoint_id_of_file,
    model_from_blob,
    train_xor_job,
)
from gpu_handler import GPUHandler
from input_handler import InputHandler
from logger import Logger

import OpenGL.GL as gl
import OpenGL.GLUT as glut
from OpenGL.GL import *  # noqa: F401,F403
from OpenGL.GLUT import *  # noqa: F401,F403

gpu_handler = GPUHandler()
device = gpu_handler.get_device()

XOR_CASES = (("00", "silent"), ("10", "fire"), ("01", "fire"), ("11", "silent"))


def xor_verdict(quad):
    """One plain-language line for per-case accuracy (q00, q10, q01, q11), each 0..1."""
    if not quad:
        return "waiting for first step", (0.55, 0.62, 0.74, 1.0)
    q00, q10, q01, q11 = (float(v) for v in quad)
    good, warn, bad = (0.30, 0.92, 0.60, 1.0), (0.98, 0.82, 0.35, 1.0), (0.95, 0.45, 0.42, 1.0)
    if min(quad) >= 0.99:
        return "XOR solved", good
    if q10 < 0.5 and q01 < 0.5:
        return "Y never fires on 1 input", bad
    if q10 < 0.9 or q01 < 0.9:
        return "single inputs unreliable", warn
    if q00 < 0.9:
        return "fires with no input", bad
    if q11 < 0.5:
        return "OR: 11 still fires", warn
    return "11 partly silenced", warn


def _xor_score_color(v):
    if v >= 0.99:
        return (0.30, 0.92, 0.60, 1.0)
    if v >= 0.5:
        return (0.98, 0.82, 0.35, 1.0)
    return (0.95, 0.45, 0.42, 1.0)


# ------------------------------------------------------------------ simulation


class ExcitableCASimulationManager:
    """Live single-episode manager for the V1.0 Learned CA + Excitable-Media system."""

    def __init__(self, world_size: int = VIEWER_WORLD_SIZE, model: LearnedCAExcitableSystem | None = None):
        self.world_size = int(world_size)
        self._model = model if model is not None else LearnedCAExcitableSystem(
            input_names=XOR_INPUT_NAMES,
            output_names=XOR_OUTPUT_NAMES,
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            unroll_steps=UNROLL_STEPS,
            pulse_radius=PULSE_RADIUS,
        ).to(device)
        self._model.eval()

        self.input_bits = [1, 0]  # logical {0, 1} for (A, B)
        self.input_positions = [
            (self.world_size // 3, self.world_size // 3),
            ((2 * self.world_size) // 3, (2 * self.world_size) // 3),
        ]
        self.port_position = (self.world_size // 2, self.world_size // 5)
        self._pulse_pending = [True, False]
        self.state = self._model.init_state(1, self.world_size, device=device)
        self.fields = self._default_fields()
        self.tick = 0
        self.episode_peak_y = 0.0

    def _default_fields(self):
        with torch.no_grad():
            e_out = self._model.out_gen(self.state["h"])
        return {"e_out": e_out}

    @property
    def model(self) -> LearnedCAExcitableSystem:
        return self._model

    @model.setter
    def model(self, new_model: LearnedCAExcitableSystem):
        self._model = new_model.to(device)
        self._model.eval()
        self.begin_episode()

    def set_inputs(self, bit_a: int, bit_b: int):
        new_bits = [1 if int(bit_a) else 0, 1 if int(bit_b) else 0]
        for i in range(2):
            if new_bits[i] == 1 and self.input_bits[i] == 0:
                self._pulse_pending[i] = True
            elif new_bits[i] == 0:
                self._pulse_pending[i] = False
        self.input_bits = new_bits

    def toggle_input(self, idx: int):
        idx = int(idx)
        if idx in (0, 1):
            bits = list(self.input_bits)
            bits[idx] = 0 if bits[idx] else 1
            self.set_inputs(bits[0], bits[1])

    def set_input_position(self, idx: int, y: int, x: int):
        idx = int(idx)
        if idx in (0, 1):
            H = self.world_size
            self.input_positions[idx] = (int(y) % H, int(x) % H)

    def randomize_positions(self, seed: int | None = None):
        rng = random.Random(seed) if seed is not None else random
        H = self.world_size
        self.input_positions = [
            (rng.randrange(H), rng.randrange(H)),
            (rng.randrange(H), rng.randrange(H)),
        ]
        self.port_position = (rng.randrange(H), rng.randrange(H))

    def port_peak(self) -> float:
        y, x = self.port_position
        H = self.world_size
        field = self.state["u_out"][0, 0]
        peak = 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                peak = max(peak, float(field[(y + dy) % H, (x + dx) % H]))
        return peak

    def begin_episode(self, randomize_pos: bool = False):
        if randomize_pos:
            self.randomize_positions()
        self.state = self._model.init_state(1, self.world_size, device=device)
        self.fields = self._default_fields()
        self._pulse_pending = [bool(self.input_bits[0]), bool(self.input_bits[1])]
        self.tick = 0
        self.episode_peak_y = 0.0

    def target_xor(self) -> float:
        return 1.0 if (self.input_bits[0] ^ self.input_bits[1]) == 1 else 0.0

    def step(self):
        pulse = None
        if any(self._pulse_pending):
            bits = torch.tensor(
                [[1.0 if flag else 0.0 for flag in self._pulse_pending]],
                dtype=torch.float32,
                device=device,
            )
            pos = torch.tensor([self.input_positions], dtype=torch.long, device=device)
            pulse = InputEncoder(self._model.pulse_radius).encode_batch(bits, pos, self.world_size)
            self._pulse_pending = [False, False]
        with torch.no_grad():
            self.state, self.fields = self._model.step_state(self.state, pulse=pulse)
        self.tick += 1
        cur_y = self.port_peak()
        score_from = int(round(self._model.eval_start_frac * max(1, self._model.unroll_steps)))
        if self.tick > score_from:
            self.episode_peak_y = max(self.episode_peak_y, cur_y)
        return cur_y

    def snapshot_state(self):
        return {
            "state": {k: v.detach().clone() for k, v in self.state.items()},
            "fields": {k: v.detach().clone() for k, v in self.fields.items()},
            "input_bits": list(self.input_bits),
            "input_positions": [tuple(p) for p in self.input_positions],
            "port_position": tuple(self.port_position),
            "pulse_pending": list(self._pulse_pending),
            "tick": int(self.tick),
            "episode_peak_y": float(self.episode_peak_y),
        }

    def restore_state(self, snap):
        for k, v in snap["state"].items():
            self.state[k].copy_(v)
        for k, v in snap["fields"].items():
            self.fields[k].copy_(v)
        self.input_bits = list(snap["input_bits"])
        self.input_positions = [tuple(p) for p in snap["input_positions"]]
        self.port_position = tuple(snap.get("port_position", self.port_position))
        self._pulse_pending = list(snap["pulse_pending"])
        self.tick = int(snap["tick"])
        self.episode_peak_y = float(snap["episode_peak_y"])


class Simulation:
    def __init__(self, enable_debug: bool = True, world_size: int | None = None):
        self.world_size = VIEWER_WORLD_SIZE if world_size is None else int(world_size)
        self.manager = ExcitableCASimulationManager(self.world_size)
        self.logger = Logger()
        self.tick = 0
        self.enable_debug = enable_debug

    def update_simulation(self):
        self.manager.step()
        self.logger.update_fps()
        data = self.frame()
        if self.enable_debug and self.tick % DEBUG_PRINT_INTERVAL == 0:
            self.logger.log_tick(
                self.tick, 0, self.logger.get_debug_info(), None, None,
                float(data["output_y"]), float(data["target"]), float(data["err"]),
            )
        self.tick += 1
        return data

    def frame(self):
        u_in = self.manager.state["u_in"][0]      # (2, H, W) input wave
        h = self.manager.state["h"][0]            # (16, H, W)
        u_out = self.manager.state["u_out"][0]    # (1, H, W)
        e_out = self.manager.fields["e_out"][0]   # (1, H, W)

        peak_a = float(u_in[0].max().item())
        peak_b = float(u_in[1].max().item())
        peak_y = self.manager.port_peak()
        target = self.manager.target_xor()
        err = abs(self.manager.episode_peak_y - target)
        return {
            "u_in": u_in,
            "h": h,
            "u_out": u_out,
            "e_out": e_out,
            "input_bits": tuple(self.manager.input_bits),
            "input_positions": tuple(self.manager.input_positions),
            "port_position": tuple(self.manager.port_position),
            "peak_a": peak_a,
            "peak_b": peak_b,
            "output_y": peak_y,
            "episode_peak_y": float(self.manager.episode_peak_y),
            "target": target,
            "err": err,
            "tick": int(self.manager.tick),
        }


# -------------------------------------------------------------------- renderer


class Renderer:
    def __init__(self, world_size: int):
        self.world_size = int(world_size)
        self.render_size = int(self.world_size * PIXEL_SCALE_FACTOR)
        self.texture_id = None
        self.opengl_initialized = False
        self.left_margin = 520
        self.top_margin = 50
        self.bottom_margin = 50
        self.right_margin = 50
        self.debug_text_enabled = True

        # Layer toggles
        self.input_view_enabled = True       # Q: input wave A (cyan) and B (orange)
        self.output_view_enabled = True      # W: Output Y (magenta)
        self.hidden_view_enabled = False     # G: Hidden CA norm ||h||

        self.last_image = None
        self.model_label = "random V1.0 CA"
        self.ckpt_id = "—"
        self._gen_rows = []
        self._gen_hits = []
        self._gen_sel = 0
        self._gen_scroll = 0
        self._gen_follow_sel = True
        self._gen_user_moved = False
        self._gen_jump_end = False
        self._gen_index_cache = {}
        self._gen_index_t = 0.0
        self._ckpt_cache = {}
        self._playing_path = None
        self.on_play = None
        self.trace = []
        self._frames = []
        self.trace_pos = 0
        self.paused = False
        self.speed = 1.0
        self._step = 0
        self._scrub_to = None
        self._scrub_rect = None
        self._scrubbing = False
        self._transport_hits = []
        self._restart = False
        self._randomize_pos_req = False
        self._toggle_input_req = None
        self._move_input_req = None
        self._next_step_at = 0.0
        self._range_tracks = []
        self._hist_to_row = []
        self._train_hit = None
        self._train_request = False
        self._train_proc = None
        self._train_jobs = []
        self._job_status = None
        self._view_run = None
        self._stop_request = False
        self._stop_pid = None
        self._new_job_request = False
        self._random_hit = None
        self._random_request = False
        self._live_jobs_cache = []
        self._live_jobs_t = 0.0
        self._past_jobs_cache = []
        self._past_jobs_t = 0.0
        self.watching = False
        self._watched_run = None
        self._watch_loaded = None
        self._watch_poll_t = 0.0
        self._watch_label = ""
        self.library_open = False
        self.session = None
        self._save_hit = None
        self._save_request = False
        self._lib_hits = []
        self._lib_scroll = 0
        self._lib_edit_id = None
        self._lib_edit = None
        self._load_library_id = None
        self._hud_list = None
        self._hud_t = 0.0
        self._train_panel = None
        self._train_panel_t = 0.0

    def toggle_input_view(self):
        self.input_view_enabled = not self.input_view_enabled
        print(f"Input marks (A/B): {'ON' if self.input_view_enabled else 'OFF'}")

    def toggle_output_view(self):
        self.output_view_enabled = not self.output_view_enabled
        print(f"Output Medium (Y): {'ON' if self.output_view_enabled else 'OFF'}")

    def toggle_hidden_view(self):
        self.hidden_view_enabled = not self.hidden_view_enabled
        print(f"Hidden CA ||h||: {'ON' if self.hidden_view_enabled else 'OFF'}")

    @staticmethod
    def _draw_rect(x, y, w, h, color):
        glColor4f(*color)
        glBegin(GL_QUADS)
        glVertex2f(x, y)
        glVertex2f(x + w, y)
        glVertex2f(x + w, y + h)
        glVertex2f(x, y + h)
        glEnd()

    @staticmethod
    def _draw_border(x, y, w, h, color):
        glColor4f(*color)
        glBegin(GL_LINE_LOOP)
        glVertex2f(x, y)
        glVertex2f(x + w, y)
        glVertex2f(x + w, y + h)
        glVertex2f(x, y + h)
        glEnd()

    @staticmethod
    def _text(x, y, text, color, max_chars=32, font=None, right=None):
        font = font or glut.GLUT_BITMAP_8_BY_13
        char_w = 9 if font == glut.GLUT_BITMAP_9_BY_15 else 8
        if right is not None:
            max_chars = min(max_chars, max(0, int((right - x) // char_w)))
        glColor4f(*color)
        glRasterPos2f(x, y)
        for ch in str(text)[:max_chars]:
            o = ord(ch)
            glut.glutBitmapCharacter(font, o if 32 <= o <= 126 else ord('?'))

    def _sparkline(self, x, y, w, h, values, ymin, ymax, color, fill_bg=True, cursor=None):
        if fill_bg:
            self._draw_rect(x, y, w, h, (0.045, 0.06, 0.09, 1.0))
        if len(values) < 2:
            return
        span = max(ymax - ymin, 1e-6)
        glColor4f(*color)
        glLineWidth(1.5)
        glBegin(GL_LINE_STRIP)
        n = len(values)
        for i, v in enumerate(values):
            vx = x + (i / (n - 1)) * w
            t = max(0.0, min(1.0, (v - ymin) / span))
            vy = y + h - t * h
            glVertex2f(vx, vy)
        glEnd()
        glLineWidth(1.0)
        if cursor is not None and 0 <= cursor < n:
            cx = x + (cursor / (n - 1)) * w
            glColor4f(0.95, 0.98, 1.0, 0.85)
            glBegin(GL_LINES)
            glVertex2f(cx, y)
            glVertex2f(cx, y + h)
            glEnd()

    def _mark_hist_range(self, x, y, w, h, n, i0, i1):
        if n < 2:
            return
        i0 = max(0, min(n - 1, int(i0)))
        i1 = max(i0, min(n - 1, int(i1)))
        a = x + (i0 / (n - 1)) * w
        b = x + (i1 / (n - 1)) * w
        span = max(3.0, b - a)
        self._draw_rect(a, y, span, h, (0.55, 0.82, 0.95, 0.14))
        ty = y + h + 5
        self._draw_rect(x, ty, w, 4, (0.10, 0.14, 0.20, 1.0))
        self._draw_rect(a, ty, span, 4, (0.55, 0.82, 0.95, 1.0))
        self._range_tracks.append((x, ty - 4, w, 12, n))

    def reset_trace(self, sim: Simulation):
        snap = sim.manager.snapshot_state()
        snap["sim_tick"] = int(sim.tick)
        self._frames = [snap]
        self.trace = [self._sample_trace(sim.frame())]
        self.trace_pos = 0

    def _sample_trace(self, data):
        if not data:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        return (
            float(data.get("err", 0.0)),
            float(data.get("output_y", 0.0)),
            float(data.get("target", 0.0)),
            float(data.get("peak_a", 0.0)),
            float(data.get("peak_b", 0.0)),
        )

    def _load_train_panel(self):
        now = time.time()
        cached = getattr(self, "_train_panel", None)
        if cached is not None and now - getattr(self, "_train_panel_t", 0.0) < 1.0:
            return cached
        self._train_panel_t = now
        view_run = getattr(self, "_view_run", None)
        if view_run:
            panel = self._panel_for_run(view_run)
            self._train_panel = panel
            return panel
        job = getattr(self, "_job_status", None)
        if job and os.path.isfile(job):
            panel = self._panel_from_job(job)
            self._train_panel = panel
            return panel
        panel = {
            "run": "—", "status": "idle", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "Click TRAIN or NEW JOB to start V1.0 XOR training",
            "kind": "xor", "quad": [],
        }
        self._train_panel = panel
        return panel

    def _panel_from_job(self, path):
        panel = {
            "run": "—", "status": "starting", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "", "kind": "xor", "quad": [],
        }
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return panel
        if not isinstance(data, dict):
            return panel
        for key in ("run", "status", "notes"):
            if data.get(key):
                panel[key] = str(data[key])
        if panel["status"] in ("starting", "running") and not _pid_alive(data.get("pid")):
            panel["status"] = "stopped"
        for key in ("gen", "total"):
            if key in data:
                panel[key] = int(data[key])
        for key in ("best", "deps", "rmsd", "pmin", "pmax"):
            if key in data:
                panel[key] = float(data[key])
        hist = []
        quad = []
        for row in data.get("hist") or []:
            if isinstance(row, (list, tuple)) and len(row) >= 6:
                hist.append((int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])))
                quad.append(tuple(float(v) for v in row[6:10]) if len(row) >= 10 else None)
        panel["hist"] = hist
        panel["quad"] = quad
        return panel

    def _indexed_gens(self, run_id, hist):
        now = time.time()
        if now - self._gen_index_t >= 2.0:
            self._gen_index_t = now
            self._gen_index_cache = {}
            by_run = {}
            if os.path.isdir("data"):
                pat = re.compile(r"^cnn_field_([a-f0-9]+)_gen(\d+)_([-\d.]+)\.pt$")
                for name in os.listdir("data"):
                    m = pat.match(name)
                    if not m:
                        continue
                    r, g, fit = m.group(1), int(m.group(2)), float(m.group(3))
                    path = os.path.join("data", name)
                    prev = by_run.setdefault(r, {}).get(g)
                    if prev is None or fit > prev[0]:
                        by_run[r][g] = (fit, path)
            self._gen_index_cache = by_run

        files = self._gen_index_cache.get(run_id, {})
        hist_by_gen = {h[0]: h for h in hist}
        rows = []
        for g in sorted(files):
            h = hist_by_gen.get(g)
            fit_file, path = files[g]
            fit = h[1] if h is not None else (fit_file or 0.0)
            deps = h[2] if h is not None else 0.0
            rmsd = h[3] if h is not None else 0.0
            cid = self._ckpt_cache.get(path)
            if not cid:
                cid = checkpoint_id_of_file(path) or f"{run_id}-{g}"
                self._ckpt_cache[path] = cid
            rows.append({"gen": g, "fit": fit, "deps": deps, "rmsd": rmsd, "path": path, "id": cid})
        return rows

    def move_gen(self, delta):
        if not self._gen_rows:
            return
        self._gen_sel = max(0, min(len(self._gen_rows) - 1, self._gen_sel + delta))
        self._gen_follow_sel = True
        self._gen_user_moved = True
        self._hud_t = 0.0

    def scroll_gens(self, delta):
        if not self._gen_rows:
            return
        self._gen_scroll = max(0, min(max(0, len(self._gen_rows) - 10), self._gen_scroll + delta))
        self._gen_follow_sel = False
        self._hud_t = 0.0

    def play_selected(self):
        if not self._gen_rows or not (0 <= self._gen_sel < len(self._gen_rows)):
            return
        row = self._gen_rows[self._gen_sel]
        path = row.get("path")
        if not path or not os.path.isfile(path) or self.on_play is None:
            return
        try:
            model = load_checkpoint(path)
            self._playing_path = path
            self.session = resolve_library_session(path, None, self.session)
            self.ckpt_id = row["id"]
            self.model_label = f"step {row['gen']}  {row['id']}"
            self.on_play(model)
            self._hud_t = 0.0
            print(f"Loaded step {row['gen']} ({row['id']}) from {path}")
        except Exception as e:
            print(f"Couldn't load {path}: {e}")

    def click_train(self, x, y):
        for hx, hy, hw, hh, idx in self._gen_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                self._gen_sel = idx
                self._gen_follow_sel = True
                self._gen_user_moved = True
                self.play_selected()
                return True
        return False

    def scroll_library(self, delta):
        self._lib_scroll = max(0, self._lib_scroll + int(delta))
        self._hud_t = 0.0

    def _reset_train_view(self):
        self._gen_sel = 0
        self._gen_scroll = 0
        self._gen_follow_sel = True
        self._gen_user_moved = False
        self._gen_jump_end = True
        self._train_panel_t = 0.0
        self._hud_t = 0.0
        self.library_open = False

    def show_job(self, path):
        self._view_run = None
        self._job_status = path
        self._reset_train_view()
        self._drop_watch_unless_viewed()

    def show_run(self, run_id):
        self._view_run = run_id
        self._reset_train_view()
        self._drop_watch_unless_viewed()

    def click_library(self, x, y):
        hit = self._train_hit
        if hit is not None and hit[0] <= x <= hit[0] + hit[2] and hit[1] <= y <= hit[1] + hit[3]:
            self._train_request = True
            return True
        hit = self._save_hit
        if hit is not None and hit[0] <= x <= hit[0] + hit[2] and hit[1] <= y <= hit[1] + hit[3]:
            self._save_request = True
            return True
        hit = self._random_hit
        if hit is not None and hit[0] <= x <= hit[0] + hit[2] and hit[1] <= y <= hit[1] + hit[3]:
            self._random_request = True
            return True
        for hx, hy, hw, hh, action, payload in self._lib_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                if self._lib_edit_id is not None and payload != self._lib_edit_id:
                    self._commit_lib_edit()
                if action in ("tab", "past"):
                    self.library_open = (not self.library_open) if payload == "toggle" else payload == "library"
                    if not self.library_open:
                        self._commit_lib_edit()
                elif action == "stop":
                    job = self._viewed_running_job()
                    if job is not None:
                        self._stop_pid = job["pid"]
                        self._stop_request = True
                elif action == "newjob":
                    self._new_job_request = True
                elif action == "watch":
                    job = self._viewed_running_job()
                    if job is not None and self.watching and self._watched_run == job["run"]:
                        self.watching = False
                        self._watched_run = None
                        self._watch_label = ""
                        self._watch_loaded = None
                    elif job is not None:
                        self.watching = True
                        self._watched_run = job["run"]
                        self._gen_user_moved = False
                        self._gen_follow_sel = True
                        self._watch_loaded = None
                        self._watch_poll_t = 0.0
                    else:
                        self.watching = False
                        self._watched_run = None
                        self._watch_label = ""
                elif action == "viewjob":
                    self.show_job(payload)
                elif action == "viewrun":
                    self.show_run(payload)
                elif action == "load":
                    self._load_library_id = payload
                elif action == "rename":
                    if payload == self._lib_edit_id:
                        return True
                    entries = load_library()
                    current = next((e for e in entries if e.get("id") == payload), None)
                    self._lib_edit_id = payload
                    self._lib_edit = "" if current is None else str(current.get("name", ""))
                self._hud_t = 0.0
                return True
        return False

    def type_lib(self, key):
        if self._lib_edit_id is None:
            return False
        kind, ch = self._key_kind(key)
        if kind == "esc":
            self._lib_edit_id = None
            self._lib_edit = None
            return True
        if kind == "enter":
            self._commit_lib_edit()
            return True
        if kind == "back":
            self._lib_edit = (self._lib_edit or "")[:-1]
            return True
        if kind == "char" and len(self._lib_edit or "") < 40:
            self._lib_edit = (self._lib_edit or "") + ch
        return True

    @staticmethod
    def _key_kind(key):
        if isinstance(key, int):
            if key == 27:
                return "esc", ""
            if key in (13, 10):
                return "enter", ""
            if key in (8, 127):
                return "back", ""
            if 32 <= key < 127:
                return "char", chr(key)
            return "other", ""
        raw = key.decode("latin-1", "ignore") if isinstance(key, (bytes, bytearray)) else str(key)
        if raw == "\x1b":
            return "esc", ""
        if raw in ("\r", "\n"):
            return "enter", ""
        if raw in ("\x08", "\x7f"):
            return "back", ""
        if len(raw) == 1 and raw.isprintable() and raw not in "\r\n\t":
            return "char", raw
        return "other", ""

    def _commit_lib_edit(self):
        if self._lib_edit_id is None:
            return
        new_name = (self._lib_edit or "").strip()
        if new_name:
            rename_library_entry(self._lib_edit_id, new_name)
        self._lib_edit_id = None
        self._lib_edit = None

    def click_range(self, x, y):
        for tx, ty, tw, th, n in self._range_tracks:
            if tx <= x <= tx + tw and ty <= y <= ty + th and n > 1 and self._gen_rows:
                frac = max(0.0, min(1.0, (x - tx) / max(1.0, float(tw))))
                hist_i = int(round(frac * (n - 1)))
                idx = self._hist_to_row[hist_i] if 0 <= hist_i < len(self._hist_to_row) else 0
                max_scroll = max(0, len(self._gen_rows) - 10)
                self._gen_scroll = max(0, min(max_scroll, idx - 5))
                self._gen_follow_sel = False
                self._hud_t = 0.0
                return True
        return False

    def toggle_pause(self):
        self.paused = not self.paused

    def request_step(self, direction):
        self.paused = True
        self._step = 1 if direction > 0 else -1

    def scrub_at(self, x):
        rect = self._scrub_rect
        if rect is None or not self._frames:
            return False
        sx, _sy, sw, _sh = rect
        frac = max(0.0, min(1.0, (x - sx) / max(1.0, float(sw))))
        self._scrub_to = int(round(frac * (len(self._frames) - 1)))
        self.paused = True
        return True

    def scrub_press(self, x, y):
        rect = self._scrub_rect
        if rect is None:
            return False
        sx, sy, sw, sh = rect
        if sx <= x <= sx + sw and sy - 8 <= y <= sy + sh + 8:
            return self.scrub_at(x)
        return False

    def click_transport(self, x, y):
        for hx, hy, hw, hh, action in self._transport_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                if action == "play":
                    self.toggle_pause()
                elif action == "back":
                    self.request_step(-1)
                elif action == "fwd":
                    self.request_step(1)
                elif action.startswith("spd"):
                    self.speed = float(action[3:])
                elif action == "toggle_a":
                    self._toggle_input_req = 0
                elif action == "toggle_b":
                    self._toggle_input_req = 1
                elif action == "randpos":
                    self._randomize_pos_req = True
                elif action == "restart":
                    self._restart = True
                self._hud_t = 0.0
                return True
        return False

    def _render_transport(self, bit_a: int, bit_b: int, pos_a, pos_b):
        panel = (0.05, 0.065, 0.095, 1.0)
        edge = (0.16, 0.22, 0.32, 1.0)
        panel_y = self.top_margin + self.render_size
        window_height = self.render_size + self.top_margin + self.bottom_margin
        self._draw_rect(self.left_margin, panel_y, self.render_size, max(0, window_height - panel_y), panel)
        self._draw_rect(self.left_margin, panel_y, self.render_size, 1, edge)

        track_x = self.left_margin + 20
        track_w = max(40, self.render_size - 40)
        track_y = self.top_margin + self.render_size + 16
        track_h = 8
        self._scrub_rect = (track_x, track_y, track_w, track_h)
        self._draw_rect(track_x, track_y, track_w, track_h, (0.12, 0.16, 0.22, 1.0))
        n = max(1, len(self._frames))
        frac = 0.0 if n <= 1 else max(0, min(n - 1, self.trace_pos)) / (n - 1)
        self._draw_rect(track_x, track_y, max(2, track_w * frac), track_h, (0.25, 0.72, 0.86, 1.0))
        knob_x = track_x + track_w * frac - 5
        self._draw_rect(knob_x, track_y - 4, 10, track_h + 8, (0.94, 0.96, 1.0, 1.0))

        bw, bh, gap = 108, 34, 10
        total = bw * 3 + gap * 2
        x = self.left_margin + max(0, (self.render_size - total) // 2)
        y = track_y + 20
        self._transport_hits = []
        for i, (label, action) in enumerate((
            ("< STEP", "back"),
            ("PLAY" if self.paused else "PAUSE", "play"),
            ("STEP >", "fwd"),
        )):
            bx = x + i * (bw + gap)
            if action == "play" and self.paused:
                fill, ink = (0.14, 0.32, 0.22, 1.0), (0.45, 0.95, 0.62, 1.0)
            else:
                fill, ink = (0.10, 0.14, 0.20, 1.0), (0.88, 0.93, 0.98, 1.0)
            self._draw_rect(bx, y, bw, bh, fill)
            self._draw_border(bx, y, bw, bh, (0.28, 0.40, 0.52, 1.0))
            self._text(bx + 22, y + 22, label, ink, max_chars=10)
            self._transport_hits.append((bx, y, bw, bh, action))

        speeds = ((1.0, "1x"), (0.5, "0.5x"), (0.25, "0.25x"))
        sw, sh = 72, 26
        sy = y + bh + 8
        sx = self.left_margin + max(0, (self.render_size - (sw * 3 + gap * 2)) // 2)
        for i, (rate, label) in enumerate(speeds):
            bx = sx + i * (sw + gap)
            on = abs(self.speed - rate) < 1e-6
            fill = (0.14, 0.28, 0.40, 1.0) if on else (0.10, 0.14, 0.20, 1.0)
            ink = (0.55, 0.88, 1.0, 1.0) if on else (0.70, 0.78, 0.88, 1.0)
            self._draw_rect(bx, sy, sw, sh, fill)
            self._draw_border(bx, sy, sw, sh, (0.28, 0.40, 0.52, 1.0))
            self._text(bx + 16, sy + 17, label, ink, max_chars=6)
            self._transport_hits.append((bx, sy, sw, sh, f"spd{rate}"))

        # Logical input A and B toggles (0 / 1) with current spatial coordinates
        iy = sy + sh + 14
        iw = (track_w - 10) // 2
        ih = 36
        for idx, (label, bit, pos, col, action) in enumerate((
            ("INPUT A", bit_a, pos_a, (0.20, 0.90, 0.98, 1.0), "toggle_a"),
            ("INPUT B", bit_b, pos_b, (0.98, 0.55, 0.18, 1.0), "toggle_b"),
        )):
            bx = track_x + idx * (iw + 10)
            fill = (col[0] * 0.22, col[1] * 0.22, col[2] * 0.22, 1.0) if bit else (0.09, 0.12, 0.17, 1.0)
            border = col if bit else (0.24, 0.32, 0.42, 1.0)
            self._draw_rect(bx, iy, iw, ih, fill)
            self._draw_border(bx, iy, iw, ih, border)
            state_str = "1 (PULSE)" if bit else "0 (OFF)"
            self._text(bx + 10, iy + 15, f"{label}: {state_str}", col if bit else (0.70, 0.76, 0.84, 1.0), max_chars=24)
            self._text(bx + 10, iy + 30, f"pos ({pos[0]}, {pos[1]})", (0.55, 0.65, 0.78, 1.0), max_chars=20)
            self._transport_hits.append((bx, iy, iw, ih, action))

        # Randomize positions + Restart episode buttons
        ry = iy + ih + 10
        rw = (track_w - 10) // 2
        rh = 32
        self._draw_rect(track_x, ry, rw, rh, (0.12, 0.20, 0.28, 1.0))
        self._draw_border(track_x, ry, rw, rh, (0.35, 0.68, 0.88, 1.0))
        self._text(track_x + 18, ry + 20, "RANDOMIZE POS [N]", (0.78, 0.92, 1.0, 1.0), max_chars=20)
        self._transport_hits.append((track_x, ry, rw, rh, "randpos"))

        rx2 = track_x + rw + 10
        self._draw_rect(rx2, ry, rw, rh, (0.22, 0.14, 0.16, 1.0))
        self._draw_border(rx2, ry, rw, rh, (0.55, 0.32, 0.36, 1.0))
        self._text(rx2 + 24, ry + 20, "RESTART EPISODE", (0.98, 0.78, 0.72, 1.0), max_chars=18)
        self._transport_hits.append((rx2, ry, rw, rh, "restart"))

        ly = ry + rh + 8
        self._draw_rect(track_x, ly, track_w, rh, (0.20, 0.16, 0.30, 1.0))
        self._draw_border(track_x, ly, track_w, rh, (0.62, 0.50, 0.90, 1.0))
        load_label = "LOAD RANDOM"
        self._text(track_x + max(8, (track_w - 8 * len(load_label)) // 2), ly + 20, load_label, (0.82, 0.74, 1.0, 1.0), max_chars=len(load_label))
        self._random_hit = (track_x, ly, track_w, rh)

    def lattice_cell(self, x, y):
        px = x - self.left_margin
        py = y - self.top_margin
        if px < 0 or py < 0 or px >= self.render_size or py >= self.render_size:
            return None
        scale = self.render_size / max(1, self.world_size)
        cx = min(self.world_size - 1, int(px // scale))
        cy = min(self.world_size - 1, self.world_size - 1 - int(py // scale))
        return (cy, cx)  # (y, x)

    def _reap_children(self):
        alive = []
        for job in self._train_jobs:
            proc = job["proc"]
            if proc.poll() is None:
                alive.append(job)
        self._train_jobs = alive
        self._train_proc = alive[-1]["proc"] if alive else None

    def _live_jobs(self, force=False):
        now = time.time()
        if not force and now - self._live_jobs_t < 1.0:
            return self._live_jobs_cache
        self._live_jobs_t = now
        self._reap_children()
        live = []
        jobs_dir = os.path.join("data", "jobs")
        if os.path.isdir(jobs_dir):
            for name in sorted(os.listdir(jobs_dir)):
                if not name.endswith(".json"):
                    continue
                path = os.path.abspath(os.path.join(jobs_dir, name))
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                if str(data.get("status", "")) not in ("starting", "running"):
                    continue
                pid = data.get("pid")
                if not _pid_alive(pid):
                    continue
                live.append({
                    "path": path,
                    "pid": int(pid),
                    "run": str(data.get("run") or "…"),
                    "gen": int(data.get("gen", 0)),
                    "total": int(data.get("total", 0)),
                    "source": str(data.get("source") or ""),
                    "mtime": os.path.getmtime(path),
                })
        live.sort(key=lambda j: j["mtime"], reverse=True)
        self._live_jobs_cache = live
        return live

    def _panel_for_run(self, run_id):
        jobs_dir = os.path.join("data", "jobs")
        if os.path.isdir(jobs_dir):
            for name in os.listdir(jobs_dir):
                if not name.endswith(".json"):
                    continue
                path = os.path.join(jobs_dir, name)
                panel = self._panel_from_job(path)
                if panel["run"] == run_id:
                    return panel
        rows = self._indexed_gens(run_id, [])
        best = max((r["fit"] for r in rows), default=0.0)
        return {
            "run": run_id, "status": "done",
            "gen": rows[-1]["gen"] if rows else 0,
            "total": rows[-1]["gen"] if rows else 0,
            "best": best, "deps": 0.0, "rmsd": 1.0 - best,
            "pmin": best, "pmax": best,
            "hist": [(r["gen"], r["fit"], 0.0, 1.0 - r["fit"], r["fit"], r["fit"]) for r in rows],
            "notes": f"xor {run_id}", "kind": "xor", "quad": [],
        }

    def _past_jobs(self):
        now = time.time()
        if now - self._past_jobs_t < 2.0:
            return self._past_jobs_cache
        self._past_jobs_t = now
        jobs = []
        jobs_dir = os.path.join("data", "jobs")
        if os.path.isdir(jobs_dir):
            for name in os.listdir(jobs_dir):
                if not name.endswith(".json"):
                    continue
                path = os.path.abspath(os.path.join(jobs_dir, name))
                panel = self._panel_from_job(path)
                if panel["status"] in ("starting", "running"):
                    continue
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = 0.0
                jobs.append({
                    "path": path, "run": panel["run"], "status": panel["status"],
                    "gen": panel["gen"], "total": panel["total"], "best": panel["best"],
                    "mtime": mtime,
                })
        jobs.sort(key=lambda j: j["mtime"], reverse=True)
        self._past_jobs_cache = jobs
        return jobs

    def _viewed_running_job(self):
        """The job on screen, and only if that job is still running."""
        panel = self._load_train_panel()
        run = str(panel.get("run") or "")
        if run in ("", "—", "…") or str(panel.get("status")) not in ("starting", "running"):
            return None
        for job in self._live_jobs():
            if job["run"] == run:
                return job
        return None

    def _drop_watch_unless_viewed(self):
        job = self._viewed_running_job()
        if self.watching and (job is None or job["run"] != self._watched_run):
            self.watching = False
            self._watched_run = None
            self._watch_label = ""
            self._watch_loaded = None

    def _watch_run(self):
        if not self.watching or not self._watched_run:
            return None
        job = self._viewed_running_job()
        if job is None or job["run"] != self._watched_run:
            self._drop_watch_unless_viewed()
            return None
        return self._watched_run

    def _render_library_list(self, x0, pw, window_height):
        pad = 14
        cw = pw - 2 * pad
        lbl = (0.48, 0.58, 0.72, 1.0)
        val = (0.92, 0.95, 1.0, 1.0)
        y = 76
        rows = []
        live = self._live_jobs()
        if live:
            rows.append(("head", "RUNNING"))
            for job in live:
                rows.append(("live", job))
        past = self._past_jobs()
        if past:
            rows.append(("head", "PAST JOBS"))
            for job in past:
                rows.append(("past", job))
        entries = load_library()
        if entries:
            rows.append(("head", "SAVED LIBRARY"))
            for entry in entries:
                rows.append(("lib", entry))
        right_edge = x0 + pad + cw - 8
        if not rows:
            self._text(x0 + pad, y + 20, "No runs or saved models yet.", lbl, max_chars=36, right=right_edge)
            return

        row_h = 26
        vis = max(4, (window_height - y - 20) // row_h)
        max_scroll = max(0, len(rows) - vis)
        self._lib_scroll = max(0, min(max_scroll, self._lib_scroll))
        for kind, item in rows[self._lib_scroll:self._lib_scroll + vis]:
            if kind == "head":
                self._text(x0 + pad + 4, y + 16, item, (0.55, 0.82, 0.95, 1.0), max_chars=24, right=right_edge)
            elif kind in ("live", "past"):
                self._draw_rect(x0 + pad, y, cw, row_h - 4, (0.08, 0.105, 0.155, 1.0))
                self._draw_border(x0 + pad, y, cw, row_h - 4, (0.16, 0.22, 0.32, 1.0))
                tag = f"{item['run']}  step {item['gen']}/{item['total']}"
                if kind == "past":
                    tag += f"  acc {item['best']:.3f}"
                self._text(x0 + pad + 8, y + 15, tag, val, max_chars=80, right=right_edge)
                self._lib_hits.append((x0 + pad, y, cw, row_h - 4, "viewjob", item["path"]))
            elif kind == "lib":
                self._draw_rect(x0 + pad, y, cw, row_h - 4, (0.08, 0.105, 0.155, 1.0))
                self._draw_border(x0 + pad, y, cw, row_h - 4, (0.16, 0.22, 0.32, 1.0))
                name = (self._lib_edit + "_") if self._lib_edit_id == item.get("id") else str(item.get("name", "model"))
                load_w = 54
                shown_id = item.get("checkpoint_id") or item.get("gene") or "—"
                self._text(x0 + pad + 8, y + 15, f"{name}  [{shown_id}]", val, max_chars=80, right=x0 + pad + cw - load_w - 12)
                self._draw_rect(x0 + pad + cw - load_w - 4, y + 2, load_w, row_h - 8, (0.14, 0.28, 0.22, 1.0))
                self._text(x0 + pad + cw - load_w + 6, y + 15, "LOAD", (0.45, 0.95, 0.62, 1.0), max_chars=6, right=x0 + pad + cw - 8)
                self._lib_hits.append((x0 + pad + cw - load_w - 4, y + 2, load_w, row_h - 8, "load", item["id"]))
                self._lib_hits.append((x0 + pad, y, cw - load_w - 8, row_h - 4, "rename", item["id"]))
            y += row_h

    def _render_xor_charts(self, x0, pad, cw, y, hist, quads, acc_s, loss_s, i0, i1, lbl):
        card = (0.08, 0.105, 0.155, 1.0)
        edge = (0.16, 0.22, 0.32, 1.0)
        fit_h = 120
        self._draw_rect(x0 + pad, y, cw, fit_h, card)
        self._draw_border(x0 + pad, y, cw, fit_h, edge)
        cyan, orange, gold, green = (0.20, 0.82, 0.95, 1.0), (0.98, 0.55, 0.25, 1.0), (0.70, 0.62, 0.30, 1.0), (0.30, 0.92, 0.60, 1.0)
        legend = (("ACCURACY", lbl, 10), ("acc", cyan, 4), ("XOR 1.0", green, 8), ("OR 0.75", orange, 8), ("silent 0.5", gold, 10))
        legend_w = sum(8 * n + 16 for _, _, n in legend)
        gap = 16 if legend_w <= cw - 16 else max(6, (cw - 16 - sum(8 * n for _, _, n in legend)) // max(1, len(legend) - 1))
        lx = x0 + pad + 8
        right_edge = x0 + pad + cw - 8
        for label, col, n in legend:
            self._text(lx, y + 16, label, col, max_chars=n, right=right_edge)
            lx += 8 * min(n, len(label)) + gap
        gx, gy, gw, gh = x0 + pad + 10, y + 24, cw - 20, fit_h - 40
        lo, hi = 0.4, 1.05
        n = max(2, len(acc_s))
        self._sparkline(gx, gy, gw, gh, [1.0] * n, lo, hi, (green[0], green[1], green[2], 0.55))
        self._sparkline(gx, gy, gw, gh, [0.75] * n, lo, hi, (orange[0], orange[1], orange[2], 0.60), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, [0.5] * n, lo, hi, (gold[0], gold[1], gold[2], 0.60), fill_bg=False)
        if acc_s:
            self._sparkline(gx, gy, gw, gh, acc_s, lo, hi, cyan, fill_bg=False)
            self._mark_hist_range(gx, gy, gw, gh, len(acc_s), i0, i1)

        y += fit_h + 10
        box_h = 92
        half = (cw - 8) // 2
        self._draw_rect(x0 + pad, y, half, box_h, card)
        self._draw_border(x0 + pad, y, half, box_h, edge)
        cols = {"00": (0.55, 0.60, 0.68, 1.0), "10": cyan, "01": green, "11": (0.98, 0.42, 0.40, 1.0)}
        self._text(x0 + pad + 8, y + 16, "EACH CASE", lbl, max_chars=10, right=x0 + pad + half - 8)
        name_x = x0 + pad + half - 8 - 4 * 28
        for k, name in enumerate(("00", "10", "01", "11")):
            self._text(name_x + k * 28, y + 16, name, cols[name], max_chars=3, right=x0 + pad + half - 4)
        dx, dy, dw, dh = x0 + pad + 8, y + 24, half - 16, box_h - 42
        self._draw_rect(dx, dy, dw, dh, (0.045, 0.06, 0.09, 1.0))
        for k, name in enumerate(("00", "10", "01", "11")):
            series = [q[k] for q in quads if q]
            if len(series) >= 2:
                self._sparkline(dx, dy, dw, dh, series, -0.03, 1.05, cols[name], fill_bg=False)
        self._mark_hist_range(dx, dy, dw, dh, max(1, len(hist)), i0, i1)

        rx = x0 + pad + half + 8
        self._draw_rect(rx, y, half, box_h, card)
        self._draw_border(rx, y, half, box_h, edge)
        self._text(rx + 8, y + 16, "BCE LOSS", lbl, max_chars=10, right=rx + half - 8)
        if loss_s:
            lx, ly, lw, lh = rx + 8, y + 24, half - 16, box_h - 42
            self._sparkline(lx, ly, lw, lh, loss_s, 0.0, max(0.05, max(loss_s) * 1.1), (0.30, 0.92, 0.60, 0.95))
            self._mark_hist_range(lx, ly, lw, lh, len(loss_s), i0, i1)

    def _render_train_panel(self, window_width, window_height):
        x0 = self.left_margin + self.render_size
        pw = min(self.right_margin, max(0, window_width - x0))
        if pw < 80:
            return
        pad = 14
        cw = pw - 2 * pad
        right_edge = x0 + pw - pad
        glEnable(GL_SCISSOR_TEST)
        glScissor(int(x0), 0, int(pw), int(window_height))
        panel = self._load_train_panel()
        lbl = (0.48, 0.58, 0.72, 1.0)
        val = (0.92, 0.95, 1.0, 1.0)
        self._draw_rect(x0, 0, pw, window_height, (0.05, 0.065, 0.095, 1.0))
        self._draw_rect(x0, 0, 1, window_height, (0.16, 0.22, 0.32, 1.0))
        self._lib_hits = []
        self._draw_rect(x0 + pad, 14, 3, 30, (0.45, 0.78, 0.45, 1.0))
        self._text(x0 + pad + 10, 27, "XOR TRAINING", val, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15, right=right_edge)
        status = str(panel["status"]).upper()
        status_col = (0.30, 0.92, 0.60, 1.0) if status == "DONE" else ((0.95, 0.45, 0.42, 1.0) if status == "STOPPED" else (0.45, 0.75, 0.95, 1.0))
        status_w = 8 * len(status)
        self._text(min(x0 + pw - pad - status_w, right_edge - status_w), 27, status, status_col, max_chars=10, right=right_edge)

        btn_w, btn_h = 104, 20
        btn_x, btn_y = x0 + pw - pad - btn_w, 46
        new_w = 84
        new_x = btn_x - 8 - new_w
        self._draw_rect(new_x, btn_y, new_w, btn_h, (0.12, 0.24, 0.20, 1.0))
        self._draw_border(new_x, btn_y, new_w, btn_h, (0.30, 0.68, 0.50, 1.0))
        self._text(new_x + 12, btn_y + 14, "NEW JOB", (0.58, 0.96, 0.76, 1.0), max_chars=10, right=new_x + new_w - 6)
        self._lib_hits.append((new_x, btn_y, new_w, btn_h, "newjob", None))

        viewed_job = self._viewed_running_job()
        if viewed_job is not None:
            stop_w = 64
            stop_x = new_x - 8 - stop_w
            self._draw_rect(stop_x, btn_y, stop_w, btn_h, (0.32, 0.12, 0.14, 1.0))
            self._draw_border(stop_x, btn_y, stop_w, btn_h, (0.90, 0.35, 0.38, 1.0))
            self._text(stop_x + 12, btn_y + 14, "STOP", (1.0, 0.62, 0.58, 1.0), max_chars=6, right=stop_x + stop_w - 6)
            self._lib_hits.append((stop_x, btn_y, stop_w, btn_h, "stop", None))

            watch_w = 88
            watch_x = stop_x - 8 - watch_w
            if self.watching:
                self._draw_rect(watch_x, btn_y, watch_w, btn_h, (0.14, 0.22, 0.32, 1.0))
                self._draw_border(watch_x, btn_y, watch_w, btn_h, (0.55, 0.82, 0.95, 1.0))
                self._text(watch_x + 12, btn_y + 14, "UNWATCH", (0.92, 0.96, 1.0, 1.0), max_chars=10, right=watch_x + watch_w - 6)
            else:
                self._draw_rect(watch_x, btn_y, watch_w, btn_h, (0.08, 0.105, 0.155, 1.0))
                self._draw_border(watch_x, btn_y, watch_w, btn_h, (0.28, 0.40, 0.52, 1.0))
                self._text(watch_x + 20, btn_y + 14, "WATCH", (0.70, 0.82, 0.94, 1.0), max_chars=10, right=watch_x + watch_w - 6)
            self._lib_hits.append((watch_x, btn_y, watch_w, btn_h, "watch", None))

        if self.library_open:
            self._draw_rect(btn_x, btn_y, btn_w, btn_h, (0.14, 0.22, 0.32, 1.0))
            self._draw_border(btn_x, btn_y, btn_w, btn_h, (0.55, 0.82, 0.95, 1.0))
            ink = (0.92, 0.96, 1.0, 1.0)
        else:
            self._draw_rect(btn_x, btn_y, btn_w, btn_h, (0.08, 0.105, 0.155, 1.0))
            self._draw_border(btn_x, btn_y, btn_w, btn_h, (0.28, 0.40, 0.52, 1.0))
            ink = (0.70, 0.82, 0.94, 1.0)
        self._text(btn_x + 16, btn_y + 14, "ALL RUNS", ink, max_chars=12, right=btn_x + btn_w - 6)
        self._lib_hits.append((btn_x, btn_y, btn_w, btn_h, "past", "toggle"))
        run_right = watch_x if viewed_job is not None else new_x
        self._text(x0 + pad + 10, 44, f"run {panel['run']}", lbl, max_chars=40, right=run_right - 8)

        if self.library_open:
            self._gen_hits = []
            self._range_tracks = []
            self._render_library_list(x0, pw, window_height)
            glDisable(GL_SCISSOR_TEST)
            return

        quads = panel.get("quad") or []
        quad_now = next((q for q in reversed(quads) if q), None)
        y = 76
        card_h = 104
        self._draw_rect(x0 + pad, y, cw, card_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, card_h, (0.16, 0.22, 0.32, 1.0))
        third = (cw - 20) // 3
        c1, c2, c3 = x0 + pad + 10, x0 + pad + 10 + third, x0 + pad + 10 + 2 * third
        self._text(c1, y + 16, "STEP", lbl, max_chars=10, right=c2 - 4)
        self._text(c1, y + 33, f"{panel['gen']}/{panel['total']}", val, max_chars=12, font=glut.GLUT_BITMAP_9_BY_15, right=c2 - 4)
        self._text(c2, y + 16, "ACCURACY", lbl, max_chars=10, right=c3 - 4)
        self._text(c2, y + 33, f"{panel['best']:.3f}", _xor_score_color(panel["best"]), max_chars=10, font=glut.GLUT_BITMAP_9_BY_15, right=c3 - 4)
        self._text(c3, y + 16, "LOSS", lbl, max_chars=10, right=right_edge)
        self._text(c3, y + 33, f"{panel['deps']:.3f}", val, max_chars=10, font=glut.GLUT_BITMAP_9_BY_15, right=right_edge)
        verdict, vcol = xor_verdict(quad_now)
        scale_hint = "0.50 silent  0.75 OR  1 XOR"
        hint_px = 8 * len(scale_hint)
        hint_x = right_edge - hint_px
        self._text(x0 + pad + 10, y + 52, verdict, vcol, max_chars=28, right=hint_x - 8)
        self._text(hint_x, y + 52, scale_hint, lbl, max_chars=len(scale_hint), right=right_edge)
        chip_w = (cw - 20 - 3 * 6) // 4
        for k, (name, want) in enumerate(XOR_CASES):
                cx = x0 + pad + 10 + k * (chip_w + 6)
                v = quad_now[k] if quad_now else None
                col = _xor_score_color(v) if v is not None else (0.40, 0.46, 0.56, 1.0)
                self._draw_rect(cx, y + 60, chip_w, 36, (col[0] * 0.22, col[1] * 0.22, col[2] * 0.22, 1.0))
                self._draw_border(cx, y + 60, chip_w, 36, (col[0] * 0.7, col[1] * 0.7, col[2] * 0.7, 1.0))
                self._text(cx + 6, y + 74, f"{name} {want}", lbl, max_chars=12, right=cx + chip_w - 4)
                self._text(cx + 6, y + 90, "—" if v is None else f"{v:.2f}", col, max_chars=8, font=glut.GLUT_BITMAP_9_BY_15, right=cx + chip_w - 4)

        hist = panel["hist"]
        best_s = [h[1] for h in hist]
        deps_s = [h[2] for h in hist]
        rows = self._indexed_gens(panel["run"], hist)
        self._gen_rows = rows
        if self.watching and rows and panel["run"] == self._watch_run():
            self._gen_sel = len(rows) - 1
            self._gen_follow_sel = True
        elif rows and self._gen_jump_end:
            self._gen_sel = len(rows) - 1
            self._gen_scroll = max(0, len(rows) - 10)
            self._gen_follow_sel = True
            self._gen_jump_end = False
        if rows:
            self._gen_sel = max(0, min(len(rows) - 1, self._gen_sel))
        gen_to_row = {row["gen"]: i for i, row in enumerate(rows)}
        self._hist_to_row = [gen_to_row.get(h[0], 0) for h in hist]
        table_top = 76 + card_h + 10 + 120 + 10 + 92 + 10
        vis = max(3, min(10, (window_height - table_top - 44) // 18))
        max_scroll = max(0, len(rows) - vis)
        if self._gen_follow_sel and rows:
            if self._gen_sel < self._gen_scroll:
                self._gen_scroll = self._gen_sel
            if self._gen_sel >= self._gen_scroll + vis:
                self._gen_scroll = self._gen_sel - vis + 1
        self._gen_scroll = max(0, min(max_scroll, int(self._gen_scroll)))
        shown = rows[self._gen_scroll:self._gen_scroll + vis]
        hist_index = {h[0]: i for i, h in enumerate(hist)}
        if shown and hist:
            i0 = hist_index.get(shown[0]["gen"], 0)
            i1 = hist_index.get(shown[-1]["gen"], len(hist) - 1)
        else:
            i0, i1 = 0, max(0, len(hist) - 1)
        self._range_tracks = []
        self._render_xor_charts(x0, pad, cw, 76 + card_h + 10, hist, quads, best_s, deps_s, i0, i1, lbl)

        y = table_top
        quad_by_gen = {h[0]: q for h, q in zip(hist, quads) if q}
        table_h = 36 + 18 * vis
        self._draw_rect(x0 + pad, y, cw, table_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, table_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 10, y + 16, "CHECKPOINTS", lbl, max_chars=14)
        self._gen_hits = []
        for i, row in enumerate(shown):
            idx = self._gen_scroll + i
            yy = y + 28 + i * 18
            self._gen_hits.append((x0 + pad + 4, yy - 12, cw - 22, 18, idx))
            if idx == self._gen_sel:
                self._draw_rect(x0 + pad + 4, yy - 12, cw - 22, 17, (0.14, 0.22, 0.32, 1.0))
            playing = row.get("path") and row["path"] == self._playing_path
            mark = (0.30, 0.92, 0.60, 1.0) if playing else val
            col_w = max(1, cw - 16)
            gen_x = x0 + pad + 8
            id_x = gen_x + int(col_w * 0.12)
            acc_x = gen_x + int(col_w * 0.36)
            loss_x = gen_x + int(col_w * 0.58)
            q_x = gen_x + int(col_w * 0.80)
            self._text(gen_x, yy, f"{row['gen']:>4}", mark, max_chars=5, right=id_x - 4)
            self._text(id_x, yy, row["id"], mark, max_chars=16, right=acc_x - 4)
            self._text(acc_x, yy, f"acc {row['fit']:.3f}", val, max_chars=10, right=loss_x - 4)
            self._text(loss_x, yy, f"loss {row['deps']:.3f}", lbl, max_chars=12, right=q_x - 4)
            gq = quad_by_gen.get(row["gen"])
            if gq:
                self._text(q_x, yy, f"11 {gq[3]:.2f}", _xor_score_color(gq[3]), max_chars=8, right=right_edge)

        y += table_h + 12
        if panel["notes"] and y + 20 <= window_height:
            self._text(x0 + pad, y + 12, panel["notes"], (0.42, 0.52, 0.66, 1.0), max_chars=80, right=right_edge)
        glDisable(GL_SCISSOR_TEST)

    def render_debug_info(self, simulation_data, logger=None):
        if not self.debug_text_enabled:
            return
        window_width = self.render_size + self.left_margin + self.right_margin
        window_height = self.render_size + self.top_margin + self.bottom_margin

        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_VIEWPORT_BIT | GL_LINE_BIT)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glViewport(0, 0, window_width, window_height)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, window_width, window_height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        pw = self.left_margin
        pad = 14
        cw = pw - 2 * pad
        self._draw_rect(0, 0, pw, window_height, (0.05, 0.065, 0.095, 1.0))
        self._draw_rect(pw - 1, 0, 1, window_height, (0.16, 0.22, 0.32, 1.0))

        # Header
        self._draw_rect(pad, 14, 3, 30, (0.18, 0.85, 0.95, 1.0))

        save_x = pw - pad - 58
        train_x = save_x - 8 - 64
        self._text(pad + 10, 27, "EXCITABLE CA V1.0", (0.92, 0.96, 1.0, 1.0), max_chars=22, font=glut.GLUT_BITMAP_9_BY_15, right=train_x - 8)
        self._text(pad + 10, 44, f"ID {self.ckpt_id}", (0.55, 0.95, 0.72, 1.0), max_chars=24, font=glut.GLUT_BITMAP_9_BY_15, right=train_x - 8)
        self._text(pad + 10, 60, self.model_label, (0.50, 0.64, 0.80, 1.0), max_chars=48, right=train_x - 8)

        training = bool(self._live_jobs())
        self._text(train_x, 40, "TRAINING" if training else "IDLE", (0.55, 0.82, 1.0, 1.0) if training else (0.48, 0.58, 0.72, 1.0), max_chars=10, right=pw - pad)
        self._draw_rect(train_x, 46, 64, 20, (0.24, 0.12, 0.36, 1.0))
        self._draw_border(train_x, 46, 64, 20, (0.68, 0.40, 0.95, 1.0))
        self._text(train_x + 10, 60, "TRAIN", (0.86, 0.68, 1.0, 1.0), max_chars=8)
        self._train_hit = (train_x, 46, 64, 20)
        self._draw_rect(save_x, 46, 56, 20, (0.12, 0.24, 0.20, 1.0))
        self._draw_border(save_x, 46, 56, 20, (0.30, 0.62, 0.48, 1.0))
        self._text(save_x + 10, 60, "SAVE", (0.55, 0.95, 0.72, 1.0), max_chars=6)
        self._save_hit = (save_x, 46, 56, 20)

        fps = logger.get_fps() if logger else 0.0
        out_y = float(simulation_data.get("output_y", 0.0)) if simulation_data else 0.0
        ep_y = float(simulation_data.get("episode_peak_y", 0.0)) if simulation_data else 0.0
        target = float(simulation_data.get("target", 0.0)) if simulation_data else 0.0
        bits = simulation_data.get("input_bits", (1, 0)) if simulation_data else (1, 0)
        positions = simulation_data.get("input_positions", ((0, 0), (0, 0))) if simulation_data else ((0, 0), (0, 0))
        tick = int(simulation_data.get("tick", 0)) if simulation_data else 0

        err_vals = [t[0] for t in self.trace]
        y_vals = [t[1] for t in self.trace]
        tgt_vals = [t[2] for t in self.trace]
        a_vals = [t[3] for t in self.trace]
        b_vals = [t[4] for t in self.trace]
        cursor = self.trace_pos

        y = 76
        card_h = 92
        self._draw_rect(pad, y, cw, card_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, card_h, (0.16, 0.22, 0.32, 1.0))
        col2 = pad + cw // 2 + 4
        lbl_col = (0.48, 0.58, 0.72, 1.0)
        val_col = (0.92, 0.95, 1.0, 1.0)
        pred_on = ep_y >= 0.5
        tgt_on = target >= 0.5
        out_col = (0.30, 0.92, 0.60, 1.0) if (pred_on == tgt_on) else (0.98, 0.82, 0.35, 1.0)

        self._text(pad + 10, y + 18, "Y AT P (NOW / PEAK)", lbl_col, max_chars=24)
        self._text(pad + 10, y + 36, f"{out_y:.2f} / {ep_y:.2f}", out_col, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15)
        card_right = pad + cw - 8
        self._text(col2, y + 18, "TARGET (A XOR B)", lbl_col, max_chars=20, right=card_right)
        self._text(col2, y + 36, f"{int(target)}  ({'FIRE' if tgt_on else 'SILENT'})", (0.98, 0.82, 0.35, 1.0), max_chars=16, font=glut.GLUT_BITMAP_9_BY_15, right=card_right)
        self._text(pad + 10, y + 60, "EP TICK", lbl_col, max_chars=14)
        self._text(pad + 10, y + 77, f"{tick} / {UNROLL_STEPS}", val_col, max_chars=16)
        self._text(col2, y + 60, "FPS / GRID", lbl_col, max_chars=14, right=card_right)
        self._text(col2, y + 77, f"{fps:.1f}  ({self.world_size}x{self.world_size})", val_col, max_chars=20, right=card_right)

        y += card_h + 10
        spark_h = 130
        self._draw_rect(pad, y, cw, spark_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, spark_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "EPISODE ERROR", lbl_col, max_chars=16)
        self._text(pad + cw - 92, y + 16, f"tick {cursor + 1}/{max(1, len(err_vals))}", (0.42, 0.52, 0.66, 1.0), max_chars=16, right=pad + cw - 8)
        self._sparkline(pad + 10, y + 24, cw - 20, spark_h - 32, err_vals, 0.0, 1.05, (0.98, 0.45, 0.40, 0.95), cursor=cursor)

        y += spark_h + 10
        fld_h = 210
        self._draw_rect(pad, y, cw, fld_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, fld_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 18, "CHANNEL PEAKS (A, B, Y)", lbl_col, max_chars=26)
        self._text(pad + 10, y + 36, f"A={bits[0]}", (0.20, 0.90, 0.98, 1.0), max_chars=6)
        self._text(pad + 70, y + 36, f"B={bits[1]}", (0.98, 0.55, 0.18, 1.0), max_chars=6)
        self._text(pad + 130, y + 36, f"Y={out_y:.2f}", (0.98, 0.30, 0.78, 1.0), max_chars=10)
        self._text(pad + 220, y + 36, f"T={int(target)}", (0.98, 0.82, 0.35, 1.0), max_chars=6)
        gx, gy, gw, gh = pad + 10, y + 46, cw - 20, fld_h - 56
        self._sparkline(gx, gy, gw, gh, tgt_vals, -0.05, 1.05, (0.98, 0.82, 0.35, 0.65), fill_bg=True)
        self._sparkline(gx, gy, gw, gh, a_vals, -0.05, 1.05, (0.20, 0.90, 0.98, 0.85), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, b_vals, -0.05, 1.05, (0.98, 0.55, 0.18, 0.85), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, y_vals, -0.05, 1.05, (0.98, 0.30, 0.78, 0.95), fill_bg=False, cursor=cursor)

        # Legend
        y += fld_h + 10
        leg_h = 84
        self._draw_rect(pad, y, cw, leg_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, leg_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "LAYERS", lbl_col, max_chars=12)
        legend_items = [
            ((0.20, 0.90, 0.98, 1.0), "Wave A/B [Q]", self.input_view_enabled),
            ((0.98, 0.30, 0.78, 1.0), "Output Y [W]", self.output_view_enabled),
            ((0.25, 0.92, 0.55, 1.0), "Hidden h [G]", self.hidden_view_enabled),
        ]
        for idx, (col, name, enabled) in enumerate(legend_items):
            col_i = idx // 3
            row_i = idx % 3
            rx = pad + 12 + col_i * (cw // 2)
            row_y = y + 24 + row_i * 18
            swatch = col if enabled else (0.28, 0.32, 0.38, 1.0)
            ink = (0.82, 0.87, 0.94, 1.0) if enabled else (0.36, 0.42, 0.50, 1.0)
            self._draw_rect(rx, row_y, 9, 9, swatch)
            self._text(rx + 14, row_y + 9, name, ink, max_chars=18, right=pad + cw - 6)

        self._render_train_panel(window_width, window_height)
        if self.watching and self._watch_label:
            lx = self.left_margin + 8
            ly = self.top_margin + 4
            self._draw_rect(lx, ly, 8 * len(self._watch_label) + 16, 18, (0.05, 0.065, 0.095, 0.82))
            self._text(lx + 8, ly + 13, self._watch_label, (0.92, 0.96, 1.0, 1.0), max_chars=32)

        tag = f"V1.0 WAVE A/B · {self.world_size}x{self.world_size} · h={HIDDEN_DIM}"
        lx = self.left_margin + 8
        ly = self.top_margin + 4 + (22 if self.watching and self._watch_label else 0)
        self._draw_rect(lx, ly, 8 * len(tag) + 16, 18, (0.05, 0.065, 0.095, 0.82))
        self._text(lx + 8, ly + 13, tag, (0.98, 0.78, 0.30, 1.0), max_chars=48)

        self._render_transport(bits[0], bits[1], positions[0], positions[1])

        y += leg_h + 12
        if y + 60 <= window_height:
            self._text(pad + 4, y + 12, "Q Wave A/B   W Output Y   G Hidden", (0.48, 0.56, 0.68, 1.0), max_chars=40)
            self._text(pad + 4, y + 28, "N RandPos   R Restart episode", (0.48, 0.56, 0.68, 1.0), max_chars=40)
            port_pos = simulation_data.get("port_position", (0, 0)) if simulation_data else (0, 0)
            self._text(pad + 4, y + 44, f"P ({port_pos[0]}, {port_pos[1]}) white   L=A  R=B", (0.48, 0.56, 0.68, 1.0), max_chars=40)

        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glPopAttrib()

    def render(self, simulation_data):
        """Render the 2D periodic lattice RGBA image from V1.0 states & modulation fields."""
        H = self.world_size
        image = torch.zeros((4, H, H), device=device, dtype=torch.float32)
        image[0] = 0.05
        image[1] = 0.065
        image[2] = 0.095
        image[3] = 1.0
        if not simulation_data:
            return image

        if self.hidden_view_enabled and "h" in simulation_data:
            h_norm = simulation_data["h"].pow(2).mean(dim=0).sqrt()
            strength = (0.65 * torch.tanh(h_norm)).clamp(0.0, 1.0)
            keep = 1.0 - strength
            image[0] = (image[0] * keep + 0.18 * strength).clamp(0.0, 1.0)
            image[1] = (image[1] * keep + 0.90 * strength).clamp(0.0, 1.0)
            image[2] = (image[2] * keep + 0.52 * strength).clamp(0.0, 1.0)

        if self.input_view_enabled and "u_in" in simulation_data:
            u_a = simulation_data["u_in"][0].clamp(0.0, 1.0)
            u_b = simulation_data["u_in"][1].clamp(0.0, 1.0)
            # Additive glow: A = cyan, B = orange
            image[0] = (image[0] + 0.18 * u_a + 0.95 * u_b).clamp(0.0, 1.0)
            image[1] = (image[1] + 0.88 * u_a + 0.52 * u_b).clamp(0.0, 1.0)
            image[2] = (image[2] + 0.96 * u_a + 0.14 * u_b).clamp(0.0, 1.0)

        if self.output_view_enabled and "u_out" in simulation_data:
            u_y = simulation_data["u_out"][0].clamp(0.0, 1.0)
            image[0] = (image[0] + 0.98 * u_y).clamp(0.0, 1.0)
            image[1] = (image[1] + 0.24 * u_y).clamp(0.0, 1.0)
            image[2] = (image[2] + 0.78 * u_y).clamp(0.0, 1.0)

        return image

    def _setup_opengl(self):
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    def update_texture(self, image_tensor):
        if not self.opengl_initialized or image_tensor is None:
            return
        rgba_np = (image_tensor.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.world_size, self.world_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba_np)

    def _cell_outline(self, cx, cy, half, rgb):
        glColor4f(rgb[0], rgb[1], rgb[2], 1.0)
        glLineWidth(2.0)
        glBegin(GL_LINE_LOOP)
        glVertex2f(cx - half, cy - half)
        glVertex2f(cx + half, cy - half)
        glVertex2f(cx + half, cy + half)
        glVertex2f(cx - half, cy + half)
        glEnd()

    def _render_markers(self, simulation_data):
        """Draw A (cyan), B (orange), and the static port P (white)."""
        if not simulation_data or "input_positions" not in simulation_data:
            return
        positions = list(simulation_data["input_positions"])
        colors = [(0.20, 0.92, 0.98), (0.98, 0.55, 0.18)]
        if "port_position" in simulation_data:
            positions.append(simulation_data["port_position"])
            colors.append((0.96, 0.96, 0.86))
        H = self.world_size
        half = 0.65 * (2.0 / float(H))
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for (py, px), col in zip(positions, colors):
            cx = (px + 0.5) / H * 2.0 - 1.0
            cy = (py + 0.5) / H * 2.0 - 1.0
            self._cell_outline(cx, cy, half, col)
        glLineWidth(1.0)
        glColor4f(1.0, 1.0, 1.0, 1.0)

    def render_opengl(self, simulation_data=None, logger=None):
        if not self.opengl_initialized:
            return
        glClear(GL_COLOR_BUFFER_BIT)
        window_height = self.render_size + self.top_margin + self.bottom_margin
        viewport_y = window_height - self.top_margin - self.render_size
        glViewport(self.left_margin, viewport_y, self.render_size, self.render_size)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(-1.0, -1.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(1.0, -1.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(1.0, 1.0)
        glTexCoord2f(0.0, 1.0); glVertex2f(-1.0, 1.0)
        glEnd()
        self._render_markers(simulation_data)
        self._draw_hud(simulation_data, logger)
        glutSwapBuffers()

    def _draw_hud(self, simulation_data, logger):
        now = time.time()
        stale = now - getattr(self, "_hud_t", 0.0) >= 0.1
        hud = getattr(self, "_hud_list", None)
        if hud is None or stale:
            if hud:
                glDeleteLists(hud, 1)
            hud = glGenLists(1)
            glNewList(hud, GL_COMPILE)
            self.render_debug_info(simulation_data, logger)
            glEndList()
            self._hud_list = hud
            self._hud_t = now
        glCallList(hud)


# ------------------------------------------------------ library & checkpoints


def _library_path():
    return os.path.join("data", "library", "index.json")


def infer_library_session(path, name):
    for text in (os.path.basename(path) if path else "", name or ""):
        m = re.search(r"cnn_field_([a-f0-9]+)_gen\d+", text)
        if m:
            return m.group(1)
    return None


def load_library():
    path = _library_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def write_library(entries):
    path = _library_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def _unique_library_name(entries, name):
    base = (name or "model").strip() or "model"
    taken = {e.get("name") for e in entries}
    if base not in taken:
        return base
    n = 2
    while f"{base} ({n})" in taken:
        n += 1
    return f"{base} ({n})"


def resolve_library_session(source_path, name, fallback=None):
    found = infer_library_session(source_path, name)
    return found or fallback


def save_model_to_library(model: LearnedCAExcitableSystem, source_path, name, session=None):
    os.makedirs(os.path.join("data", "library"), exist_ok=True)
    entry_id = uuid.uuid4().hex[:8]
    dest = os.path.abspath(os.path.join("data", "library", f"{entry_id}.pt"))
    if source_path and os.path.isfile(source_path) and source_path.endswith(".pt"):
        shutil.copy2(source_path, dest)
    else:
        torch.save(blob_from_model(model), dest)
    cid = checkpoint_id_of_file(dest)
    entries = load_library()
    entry = {
        "id": entry_id,
        "name": _unique_library_name(entries, name),
        "file": dest,
        "checkpoint_id": cid,
        "session": resolve_library_session(source_path, name, session),
    }
    entries.insert(0, entry)
    write_library(entries)
    return entry


def rename_library_entry(entry_id, name):
    entries = load_library()
    clean = (name or "").strip() or "model"
    for entry in entries:
        if entry.get("id") == entry_id:
            entry["name"] = clean
            break
    write_library(entries)


def randomize_net(net: LearnedCAExcitableSystem, seed: int) -> float:
    """Overwrite every trainable parameter with seeded Gaussian noise (viewing only)."""
    gen = torch.Generator().manual_seed(int(seed))
    scale = 10.0 ** (-1.3 + 0.8 * float(torch.rand(1, generator=gen)))
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype).to(p.device) * scale)
    return scale


def load_checkpoint(path: str) -> LearnedCAExcitableSystem:
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if not isinstance(blob, dict) or not blob.get("_learned_ca_excitable"):
        raise ValueError(f"{path} is not a V1.0 LearnedCAExcitableSystem checkpoint")
    return model_from_blob(blob, device=device)


def load_latest_checkpoint() -> LearnedCAExcitableSystem | None:
    files = glob.glob("data/cnn_field_*_gen*_*.pt")
    files.sort(key=os.path.getmtime, reverse=True)
    for path in files:
        try:
            model = load_checkpoint(path)
            print(f"Loaded V1.0 model: {path}")
            return model
        except Exception:
            continue
    print("No V1.0 checkpoints found in data/")
    return None


def _pid_alive(pid):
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


def write_job_status(update, path=None):
    path = path or os.environ.get("CARGO_JOB_STATUS")
    if not path:
        return
    update = dict(update)
    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    hist_row = update.pop("hist_row", None)
    data.update(update)
    if hist_row is not None:
        hist = list(data.get("hist") or [])
        hist.append(hist_row)
        data["hist"] = hist
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


# -------------------------------------------------------------- training jobs


def train_excitable_xor_job(
    seed_path=None,
    steps=None,
    episodes=TRAINING_EPISODES,
    grid_size=GRID_SIZE,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
    unroll_steps=UNROLL_STEPS,
    save_dir="data",
):
    seed_model = None
    if seed_path and os.path.isfile(seed_path):
        try:
            seed_model = load_checkpoint(seed_path)
            print(f"Warm-starting V1.0 XOR CA from {seed_path}")
        except Exception as e:
            print(f"Skipping incompatible seed {seed_path}: {e}")
    return train_xor_job(
        grid_size=int(grid_size),
        steps=steps,
        episodes=int(episodes),
        batch_size=int(batch_size),
        lr=float(lr),
        unroll_steps=int(unroll_steps),
        hidden_dim=int(HIDDEN_DIM),
        mlp_dim=int(MLP_DIM),
        eval_every=int(EVAL_EVERY),
        save_every=int(SAVE_EVERY),
        heldout_n=int(HELDOUT_N),
        seed_model=seed_model,
        status_writer=write_job_status,
        save_dir=save_dir,
        device=device,
    )


def _spawn_train_job(renderer: Renderer, seed_path=None):
    os.makedirs(os.path.join("data", "jobs"), exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    status_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.json"))
    log_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.log"))
    source_label = os.path.basename(seed_path) if (seed_path and os.path.isfile(seed_path)) else "fresh V1.0 CA"
    total_steps = max(1, int(TRAINING_EPISODES) // max(1, int(BATCH_SIZE)))
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({
            "run": "…",
            "status": "starting",
            "gen": 0,
            "total": total_steps,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [],
            "kind": "xor",
            "source": source_label,
            "notes": f"V1.0 XOR {GRID_SIZE}x{GRID_SIZE} h={HIDDEN_DIM}",
        }, f)
    env = os.environ.copy()
    env["CARGO_JOB_STATUS"] = status_path
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--train"]
    if seed_path and os.path.isfile(seed_path):
        cmd.extend(["--model", seed_path])
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    write_job_status({"pid": proc.pid}, path=status_path)
    renderer._job_status = status_path
    renderer._view_run = None
    renderer._train_panel_t = 0.0
    renderer._live_jobs_t = 0.0
    renderer._train_jobs.append({"proc": proc, "status": status_path})
    renderer._train_proc = proc
    print(f"Started V1.0 XOR training job {job_id} (pid {proc.pid}) -> {log_path}")


# ------------------------------------------------------------------------ main


def _fit_window(render_size, left, right, top, bottom):
    """Keep the lattice and pull the side columns in so the window fits the display.

    A window wider than the screen clips the training column on the right.
    The left column gives up width first; its header keeps the title clear of
    TRAIN. Any further shrink comes off the right column,
    whose text is clipped to the panel edge.
    """
    screen_w = int(glut.glutGet(glut.GLUT_SCREEN_WIDTH) or 0)
    screen_h = int(glut.glutGet(glut.GLUT_SCREEN_HEIGHT) or 0)
    inset_x, inset_y = 8, 40
    if screen_w > 0:
        overflow = render_size + left + right - (screen_w - 2 * inset_x)
        if overflow > 0:
            take = min(overflow, max(0, left - 464))
            left -= take
            overflow -= take
            take = min(overflow, max(0, right - 420))
            right -= take
    if screen_h > 0:
        overflow = render_size + top + bottom - (screen_h - inset_y - 24)
        if overflow > 0:
            bottom = max(140, bottom - overflow)
    return left, right, top, bottom, inset_x, inset_y


def main():
    parser = argparse.ArgumentParser(
        description="Learned Cellular Automata with Excitable-Media Interfaces (V1.0)"
    )
    parser.add_argument("--train", action="store_true", help="Train V1.0 XOR model (headless if --headless or CARGO_JOB_STATUS set)")
    parser.add_argument("--headless", action="store_true", help="Run training without opening the OpenGL viewer")
    parser.add_argument("--load", action="store_true", help="Load latest saved V1.0 checkpoint")
    parser.add_argument("--model", type=str, default=None, help="Path to a V1.0 checkpoint (.pt)")
    parser.add_argument("--steps", type=int, default=None, help="Override optimizer steps for --train")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES, help="Training episodes (default 100,000)")
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE, help="Lattice size (default 64)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default 16)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Adam learning rate (default 1e-3)")
    parser.add_argument("--unroll-steps", type=int, default=UNROLL_STEPS, help="BPTT unroll length (default 64)")
    args = parser.parse_args()

    if args.train and (args.headless or os.environ.get("CARGO_JOB_STATUS")):
        train_excitable_xor_job(
            seed_path=args.model,
            steps=args.steps,
            episodes=args.episodes,
            grid_size=args.grid_size,
            batch_size=args.batch_size,
            lr=args.lr,
            unroll_steps=args.unroll_steps,
        )
        return

    world_size = int(args.grid_size)
    glut.glutInit()
    glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB)
    left_margin = 520
    top_margin = 16
    bottom_margin = 250
    right_margin = 520
    scale = max(1, 512 // max(1, world_size))
    render_size = int(world_size * scale)
    left_margin, right_margin, top_margin, bottom_margin, inset_x, inset_y = _fit_window(
        render_size, left_margin, right_margin, top_margin, bottom_margin
    )
    window_width = render_size + left_margin + right_margin
    window_height = render_size + top_margin + bottom_margin
    glut.glutInitWindowPosition(inset_x, inset_y)
    glut.glutInitWindowSize(window_width, window_height)
    glut.glutCreateWindow(b"Learned CA with Excitable-Media Interfaces (V1.0)")

    glEnable(GL_TEXTURE_2D)
    glClearColor(OPENGL_CLEAR_COLOR_R, OPENGL_CLEAR_COLOR_G, OPENGL_CLEAR_COLOR_B, OPENGL_CLEAR_COLOR_A)
    glViewport(0, 0, window_width, window_height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    simulation = Simulation(world_size=world_size)
    model_label = "fresh V1.0 CA"
    ckpt_id = "—"
    if args.load or args.model:
        loaded = None
        if args.model:
            try:
                loaded = load_checkpoint(args.model)
                model_label = os.path.basename(args.model).replace(".pt", "")
                ckpt_id = checkpoint_id_of_file(args.model) or "—"
            except Exception as e:
                print(f"Couldn't load {args.model}: {e}")
        else:
            loaded = load_latest_checkpoint()
            if loaded is not None:
                model_label = "latest V1.0 checkpoint"
        if loaded is not None:
            simulation.manager.model = loaded

    renderer = Renderer(world_size)
    renderer.render_size = render_size
    renderer.left_margin = left_margin
    renderer.top_margin = top_margin
    renderer.bottom_margin = bottom_margin
    renderer.right_margin = right_margin
    renderer.model_label = model_label
    renderer.ckpt_id = ckpt_id
    if args.model and os.path.isfile(args.model):
        renderer._playing_path = os.path.abspath(args.model)
        renderer.session = infer_library_session(args.model, model_label)
    renderer._setup_opengl()
    renderer.opengl_initialized = True
    renderer.reset_trace(simulation)

    input_handler = InputHandler(renderer)
    input_handler.print_controls()

    current_simulation = simulation
    current_renderer = renderer
    last_sim_data = current_simulation.frame()
    current_renderer.last_image = current_renderer.render(last_sim_data)
    rendering_frequency = max(1, RENDERING_BASE_FPS // RENDERING_FPS)
    rendering_frame_counter = 0

    def display():
        if last_sim_data is not None:
            current_renderer.update_texture(current_renderer.last_image)
            current_renderer.render_opengl(last_sim_data, current_simulation.logger)

    def on_play(model: LearnedCAExcitableSystem):
        current_simulation.manager.model = model
        current_simulation.tick = 0
        current_renderer.reset_trace(current_simulation)

    def load_random_net():
        seed = random.randrange(1_000_000)
        net = LearnedCAExcitableSystem(
            input_names=XOR_INPUT_NAMES,
            output_names=XOR_OUTPUT_NAMES,
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            unroll_steps=UNROLL_STEPS,
            pulse_radius=PULSE_RADIUS,
        ).to(device)
        randomize_net(net, seed)
        net.eval()
        current_renderer._playing_path = None
        current_renderer.ckpt_id = f"rand {seed:06d}"
        current_renderer.model_label = f"random V1.0 CA  seed {seed:06d}"
        on_play(net)
        print(f"Loaded random V1.0 CA (seed {seed:06d})")

    def keyboard(key, x, y):
        if current_renderer.type_lib(key):
            glut.glutPostRedisplay()
            return
        if key == 27 or key == b"\x1b":
            glut.glutLeaveMainLoop()
        elif key == b"q":
            current_renderer.toggle_input_view()
        elif key == b"w":
            current_renderer.toggle_output_view()
        elif key == b"g":
            current_renderer.toggle_hidden_view()
        elif key == b"n":
            current_renderer._randomize_pos_req = True
        elif key == b"r":
            current_renderer._restart = True
        elif key in (b"\r", b"\n"):
            current_renderer.play_selected()
        current_renderer._hud_t = 0.0
        glut.glutPostRedisplay()

    def special(key, x, y):
        if key == glut.GLUT_KEY_UP:
            current_renderer.move_gen(-1)
        elif key == glut.GLUT_KEY_DOWN:
            current_renderer.move_gen(1)
        glut.glutPostRedisplay()

    def mouse(button, state, x, y):
        if button in (3, 4):
            if state == glut.GLUT_DOWN and x >= current_renderer.left_margin + current_renderer.render_size:
                if current_renderer.library_open:
                    current_renderer.scroll_library(-3 if button == 3 else 3)
                else:
                    current_renderer.scroll_gens(-3 if button == 3 else 3)
                glut.glutPostRedisplay()
            return
        if state == glut.GLUT_DOWN and button in (glut.GLUT_LEFT_BUTTON, glut.GLUT_RIGHT_BUTTON):
            cell = current_renderer.lattice_cell(x, y)
            if cell is not None:
                ch = 0 if button == glut.GLUT_LEFT_BUTTON else 1
                current_renderer._move_input_req = (ch, cell[0], cell[1])
                glut.glutPostRedisplay()
                return
        if button != glut.GLUT_LEFT_BUTTON:
            return
        if state == glut.GLUT_DOWN:
            if current_renderer.scrub_press(x, y):
                current_renderer._scrubbing = True
            else:
                (
                    current_renderer.click_library(x, y)
                    or current_renderer.click_range(x, y)
                    or current_renderer.click_transport(x, y)
                    or current_renderer.click_train(x, y)
                )
            glut.glutPostRedisplay()
        else:
            current_renderer._scrubbing = False

    def motion(x, y):
        if current_renderer._scrubbing and current_renderer.scrub_at(x):
            glut.glutPostRedisplay()

    def idle():
        nonlocal rendering_frame_counter, last_sim_data

        def show_frame(index):
            snap = current_renderer._frames[index]
            current_simulation.tick = int(snap["sim_tick"])
            current_simulation.manager.restore_state(snap)
            current_renderer.trace_pos = index
            return current_simulation.frame()

        def step_forward():
            r = current_renderer
            if r.trace_pos < len(r._frames) - 1:
                return show_frame(r.trace_pos + 1)
            data = current_simulation.update_simulation()
            snap = current_simulation.manager.snapshot_state()
            snap["sim_tick"] = int(current_simulation.tick)
            r._frames.append(snap)
            r.trace.append(r._sample_trace(data))
            if len(r._frames) > 200:
                del r._frames[0]
                del r.trace[0]
            r.trace_pos = len(r._frames) - 1
            return data

        scrub = current_renderer._scrub_to
        current_renderer._scrub_to = None
        step = current_renderer._step
        current_renderer._step = 0
        now = time.time()

        if scrub is not None and current_renderer._frames:
            idx = max(0, min(len(current_renderer._frames) - 1, int(scrub)))
            last_sim_data = show_frame(idx)
            rendering_frame_counter = rendering_frequency
            step = 0

        if current_renderer._move_input_req is not None:
            ch, cy, cx = current_renderer._move_input_req
            current_renderer._move_input_req = None
            current_simulation.manager.set_input_position(ch, cy, cx)
            current_simulation.manager.begin_episode(randomize_pos=False)
            current_simulation.tick = 0
            current_renderer.reset_trace(current_simulation)
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._toggle_input_req is not None:
            ch = current_renderer._toggle_input_req
            current_renderer._toggle_input_req = None
            current_simulation.manager.toggle_input(ch)
            current_simulation.manager.begin_episode(randomize_pos=False)
            current_simulation.tick = 0
            current_renderer.reset_trace(current_simulation)
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._randomize_pos_req:
            current_renderer._randomize_pos_req = False
            current_simulation.manager.begin_episode(randomize_pos=True)
            current_simulation.tick = 0
            current_renderer.reset_trace(current_simulation)
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._restart:
            current_renderer._restart = False
            current_simulation.manager.begin_episode(randomize_pos=False)
            current_simulation.tick = 0
            current_renderer.reset_trace(current_simulation)
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._random_request:
            current_renderer._random_request = False
            load_random_net()
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._train_request or current_renderer._new_job_request:
            warm = current_renderer._playing_path if current_renderer._train_request else None
            current_renderer._train_request = False
            current_renderer._new_job_request = False
            _spawn_train_job(current_renderer, seed_path=warm)

        if current_renderer._stop_request:
            current_renderer._stop_request = False
            pid = current_renderer._stop_pid
            current_renderer._stop_pid = None
            if pid:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except OSError:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            current_renderer.watching = False
            current_renderer._watched_run = None
            current_renderer._watch_label = ""
            current_renderer._watch_loaded = None
            current_renderer._live_jobs_t = 0.0
            current_renderer._train_panel_t = 0.0

        if current_renderer._save_request:
            current_renderer._save_request = False
            try:
                entry = save_model_to_library(
                    current_simulation.manager.model,
                    current_renderer._playing_path,
                    current_renderer.model_label,
                    current_renderer.session,
                )
                print(f"Saved library model: {entry['name']} ({entry.get('checkpoint_id') or '—'})")
            except Exception as e:
                print(f"Couldn't save model: {e}")

        if current_renderer._load_library_id:
            load_id = current_renderer._load_library_id
            current_renderer._load_library_id = None
            entry = next((e for e in load_library() if e.get("id") == load_id), None)
            if entry and os.path.isfile(entry.get("file", "")):
                try:
                    model = load_checkpoint(entry["file"])
                    current_renderer._playing_path = entry["file"]
                    current_renderer.session = entry.get("session")
                    current_renderer.ckpt_id = entry.get("checkpoint_id") or entry.get("gene") or "—"
                    current_renderer.model_label = entry.get("name") or "model"
                    on_play(model)
                    last_sim_data = current_simulation.frame()
                    rendering_frame_counter = rendering_frequency
                except Exception as e:
                    print(f"Couldn't load {entry.get('file')}: {e}")

        if current_renderer.watching and time.time() - current_renderer._watch_poll_t >= 1.0:
            current_renderer._watch_poll_t = time.time()
            panel = current_renderer._load_train_panel()
            run = current_renderer._watch_run()
            if run:
                current_renderer._gen_index_t = 0.0
                rows = current_renderer._indexed_gens(run, panel.get("hist") or [])
                if rows:
                    latest = rows[-1]
                    if latest.get("path") and latest["path"] != current_renderer._watch_loaded:
                        try:
                            model = load_checkpoint(latest["path"])
                            current_renderer._playing_path = latest["path"]
                            current_renderer._watch_loaded = latest["path"]
                            current_renderer.session = run
                            current_renderer.ckpt_id = latest.get("id") or "—"
                            current_renderer.model_label = f"step {latest['gen']}  {latest.get('id') or ''}".strip()
                            current_renderer._watch_label = f"Best step {latest['gen']}"
                            on_play(model)
                            last_sim_data = current_simulation.frame()
                            rendering_frame_counter = rendering_frequency
                        except Exception as e:
                            print(f"Couldn't watch {latest.get('path')}: {e}")

        due = now >= getattr(current_renderer, "_next_step_at", 0.0)
        if step < 0 and current_renderer.trace_pos > 0:
            last_sim_data = show_frame(current_renderer.trace_pos - 1)
            rendering_frame_counter = rendering_frequency
        elif step > 0 or (not current_renderer.paused and due):
            last_sim_data = step_forward()
            interval = 1.0 / max(1e-3, RENDERING_FPS * float(current_renderer.speed))
            current_renderer._next_step_at = now + interval
            if step > 0:
                rendering_frame_counter = rendering_frequency

        rendering_frame_counter += 1
        if rendering_frame_counter >= rendering_frequency and last_sim_data is not None:
            current_renderer.last_image = current_renderer.render(last_sim_data)
            glut.glutPostRedisplay()
            rendering_frame_counter = 0

    current_renderer.on_play = on_play
    glut.glutDisplayFunc(display)
    glut.glutKeyboardFunc(keyboard)
    glut.glutSpecialFunc(special)
    glut.glutMouseFunc(mouse)
    glut.glutMotionFunc(motion)
    glut.glutIdleFunc(idle)

    if args.train:
        _spawn_train_job(current_renderer, seed_path=args.model)

    try:
        glut.glutMainLoop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    finally:
        print("Simulation ended")


if __name__ == "__main__":
    main()
