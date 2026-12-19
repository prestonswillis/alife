"""Wave switch on a learned excitable medium — Interactive OpenGL Viewer & Trainer."""

from __future__ import annotations

import argparse
import bisect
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
    CA_RESIDUAL_SCALE,
    DEBUG_PRINT_INTERVAL,
    DEVICE_TYPE,
    EVAL_EVERY,
    GRID_SIZE,
    HELDOUT_N,
    HIDDEN_DIM,
    LAYOUT,
    LEARNING_RATE,
    LR_WARMUP_STEPS,
    CURRICULUM_FIXED_FRAC,
    DEFAULT_G,
    A_INIT_G,
    FN_WEIGHT,
    COVERAGE_COST,
    G_COST,
    G_COST_GAMMA,
    SHUNT_K,
    SHUNT_RADIUS,
    SHUNT_SIGMA,
    SHUNT_EXCLUDE_RADIUS,
    CENTER_K,
    SHUNT_SIGNAL,
    GROSSBERG_DT,
    MLP_DIM,
    OPENGL_CLEAR_COLOR_A,
    OPENGL_CLEAR_COLOR_B,
    OPENGL_CLEAR_COLOR_G,
    OPENGL_CLEAR_COLOR_R,
    PIXEL_SCALE_FACTOR,
    PULSE_RADIUS,
    RENDERING_BASE_FPS,
    RENDERING_FPS,
    ROUTE_STEPS,
    SURROGATE_BETA,
    SURROGATE_HEIGHT,
    SAVE_EVERY,
    TRAINING_STEPS,
    TRAIN_TASK,
    VIEWER_WORLD_SIZE,
    WARMUP_STEPS,
)
from excitable_ca import (
    LOGIC_TARGETS,
    SINK_TARGET,
    TASK,
    WaveguideRouter,
    checkpoint_id_of_file,
    fixed_sink,
    fixed_sites,
    fixed_inputs,
    task_targets,
    TASK_INPUTS,
    layout_solvable,
    sample_layouts,
    routing_blob_from_model,
    routing_model_from_blob,
    train_routing_job,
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

def route_cases(logic=TASK):
    """(case, expected) labels for the active-case chips (10 pass, 11 divert).

    00/01 are dropped from train and held-out; A = signal, B = control;
    "->P" output, "->S" sink.
    """
    if str(logic).lower() == "xor":  # A on; chips are the (B, C) cases, divert iff B xor C
        return tuple((f"BC{b}{c}", "->S" if b != c else "->P") for b in (0, 1) for c in (0, 1))
    fn = LOGIC_TARGETS.get(str(logic).lower(), LOGIC_TARGETS[TASK])
    out = []
    for name in ("10", "11"):
        a, b = (torch.tensor(float(c)) for c in name)
        to_p, to_s = float(fn(a, b)) > 0.5, float(SINK_TARGET(a, b)) > 0.5
        out.append((name, "->P" if to_p else ("->S" if to_s else "none")))
    return tuple(out)


def _job_logic(data):
    """Logic of a training job from its status file (older files: infer from notes)."""
    logic = str(data.get("logic") or "").lower()
    return logic if logic in TASK_INPUTS else TASK

# Matches waveguide router checkpoints: route_<run>_gen<step>_<acc>[_cov<cov>].pt
CHECKPOINT_NAME_PATTERN = re.compile(r"^route_([a-f0-9]+)_gen(\d+)_([-\d.]+)(?:_cov[-\d.]+)?\.pt$")



def hist_position(hist_gens, gen) -> float:
    """Fractional index of training step `gen` along the history (steps sorted ascending):
    exact matches land on their point, steps between two evaluations are interpolated, and
    steps outside the range are clamped to the ends."""
    n = len(hist_gens)
    if n == 0:
        return 0.0
    if gen <= hist_gens[0]:
        return 0.0
    if gen >= hist_gens[-1]:
        return float(n - 1)
    j = bisect.bisect_left(hist_gens, gen)
    if hist_gens[j] == gen:
        return float(j)
    g0, g1 = hist_gens[j - 1], hist_gens[j]
    return (j - 1) + (gen - g0) / float(max(1, g1 - g0))


def route_verdict(quad, coverage=None, logic=TASK):
    """One plain-language line for active-case accuracy (10, 11), with coverage if given."""
    if not quad:
        return "waiting for first step", (0.55, 0.62, 0.74, 1.0)
    if str(logic).lower() == "xor":
        scores = tuple(quad)[:4]
    else:
        # Accept legacy 4-tuples (q00,q10,q01,q11) by reading the active slots.
        scores = (quad[1], quad[3]) if len(quad) >= 4 else tuple(quad)[:2]
    good, warn, bad = (0.30, 0.92, 0.60, 1.0), (0.98, 0.82, 0.35, 1.0), (0.95, 0.45, 0.42, 1.0)
    n = max(1, len(scores))
    solved = sum(1 for v in scores if float(v) >= 0.99)
    if solved < n:
        return f"SWITCH {solved}/{n} cases solved", bad if solved < max(1, n - 1) else warn
    if coverage is None:
        return "SWITCH solved (A->P, B diverts to S)", good
    return f"SWITCH solved (cov {coverage:.2f})", good


# Readout glow colours (W overlay, HUD graph): P = output (magenta), S = sink (violet).
P_GLOW = (0.98, 0.30, 0.78, 1.0)
S_GLOW = (0.62, 0.48, 1.00, 1.0)

# Port markers on the grid and in the HUD legend: (outline colour, label).
PORT_LEGEND = (
    ((0.20, 0.92, 0.98, 1.0), "A signal"),
    ((0.98, 0.55, 0.18, 1.0), "B control"),
    ((0.96, 0.96, 0.86, 1.0), "P out"),
    ((0.72, 0.52, 1.0, 1.0), "S sink"),
)
# Second control input C (xor task): marker, wave overlay and toggle colour.
C_COLOR = (0.45, 0.95, 0.35, 1.0)

# Layer filters can paint several colours; HUD legend shows each meaning.
# (title, ((rgba, short_label), ...))
LAYER_COLOR_KEYS = (
    ("waves [Q]", (
        ((0.20, 0.90, 0.98, 1.0), "A"),
        ((0.98, 0.55, 0.18, 1.0), "B"),
        (C_COLOR, "C"),
    )),
    ("port glow [W]", (
        (P_GLOW, "P"),
        (S_GLOW, "S"),
    )),
    ("threshold [T]", (
        ((0.20, 0.45, 0.95, 1.0), "low"),
        ((0.92, 0.92, 0.95, 1.0), "mid"),
        ((0.95, 0.30, 0.35, 1.0), "high"),
    )),
    ("modulation [H]", (
        ((0.25, 0.55, 1.00, 1.0), "open"),
        ((1.00, 0.55, 0.15, 1.0), "close"),
    )),
    ("conducts [C]", (
        ((0.00, 0.00, 0.02, 1.0), "g 0"),
        ((0.73, 0.21, 0.33, 1.0), "mid"),
        ((0.99, 1.00, 0.64, 1.0), "g_max"),
        ((1.00, 1.00, 1.00, 1.0), "arrow"),
    )),
)

# (theta_min, default, theta_max) of the learned threshold, for the T overlay's fixed scale.
THETA_RANGE = (0.35, 0.50, 0.90)
G_MAX_VIEW = 0.78  # fallback top of the [C] heatmap when the frame doesn't carry the model's g_max

_HEAT_STOPS = torch.tensor([
    [0.00, 0.00, 0.02],
    [0.34, 0.06, 0.43],
    [0.73, 0.21, 0.33],
    [0.98, 0.55, 0.04],
    [0.99, 1.00, 0.64],
])


def heat_colormap(t: torch.Tensor) -> torch.Tensor:
    """(H, W) values in [0, 1] -> (3, H, W) colours on a black-purple-orange-yellow ramp."""
    stops = _HEAT_STOPS.to(t.device, t.dtype)
    x = t.clamp(0.0, 1.0) * (stops.shape[0] - 1)
    i = x.floor().long().clamp(max=stops.shape[0] - 2)
    f = (x - i.to(x.dtype)).unsqueeze(0)
    return stops[i].permute(2, 0, 1) * (1.0 - f) + stops[i + 1].permute(2, 0, 1) * f


def conduction_map(g: torch.Tensor, theta: torch.Tensor):
    """Where a wave can actually go, given the effective conductances and thresholds.

    g: (4, H, W) effective conductance from the (left, right, up, down) neighbour (gate applied).
    theta: (H, W) threshold. A cell at rest fires from one excited neighbour in direction d iff
    g[d] > theta; from two excited neighbours (a diagonal or wide front) iff g[a] + g[b] > theta.

    Returns (single (4, H, W) bool, pair_only (H, W) bool, flow_x (H, W), flow_y (H, W)):
    single[d] = one neighbour in direction d can fire the cell; pair_only = only two-neighbour
    input can; flow = sum of the travel directions a wave can enter the cell with (left
    neighbour -> moving right = +x, up neighbour -> moving down = +y).
    """
    single = g > theta.unsqueeze(0)
    pairs = torch.stack([g[a] + g[b] for a, b in ((0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3))])
    pair_only = (~single.any(dim=0)) & (pairs > theta.unsqueeze(0)).any(dim=0)
    s = single.to(g.dtype)
    flow_x = s[0] - s[1]
    flow_y = s[2] - s[3]
    return single, pair_only, flow_x, flow_y


def conduction_arrow_samples(fx, fy, *, stride: int | None = None, min_mag: float = 0.5):
    """Subsampled cells with a clear preferred travel direction, for [C] arrow overlays.

    fx/fy: (H, W) flow from conduction_map. Returns a list of (py, px, ux, uy) unit vectors.
    """
    if hasattr(fx, "detach"):
        fx = fx.detach().float().cpu().numpy()
        fy = fy.detach().float().cpu().numpy()
    H, W = int(fx.shape[0]), int(fx.shape[1])
    step = max(1, int(stride) if stride is not None else max(1, H // 32))
    out = []
    for py in range(step // 2, H, step):
        for px in range(step // 2, W, step):
            vx = float(fx[py, px])
            vy = float(fy[py, px])
            mag = (vx * vx + vy * vy) ** 0.5
            if mag < float(min_mag):
                continue
            out.append((py, px, vx / mag, vy / mag))
    return out


def _score_color(v):
    if v >= 0.99:
        return (0.30, 0.92, 0.60, 1.0)
    if v >= 0.5:
        return (0.98, 0.82, 0.35, 1.0)
    return (0.95, 0.45, 0.42, 1.0)


# ------------------------------------------------------------------ simulation


class ExcitableCASimulationManager:
    """Live single-episode manager for the wave switch."""

    def __init__(self, world_size: int = VIEWER_WORLD_SIZE, model: WaveguideRouter | None = None):
        self.world_size = int(world_size)
        self._model = model if model is not None else WaveguideRouter(
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            warmup_steps=WARMUP_STEPS,
            route_steps=ROUTE_STEPS,
            pulse_radius=PULSE_RADIUS,
            ca_residual_scale=CA_RESIDUAL_SCALE,
            default_g=DEFAULT_G,
            a_init_g=A_INIT_G,
            shunt_k=SHUNT_K,
            shunt_radius=SHUNT_RADIUS,
            shunt_sigma=SHUNT_SIGMA,
            shunt_exclude_radius=SHUNT_EXCLUDE_RADIUS,
            center_k=CENTER_K,
            shunt_signal=SHUNT_SIGNAL,
            grossberg_dt=GROSSBERG_DT,
            task=TRAIN_TASK,
        ).to(device)
        self._model.eval()

        self.input_bits = [1] + [0] * (self.n_inputs - 1)  # logical {0, 1} for (A, B[, C])
        self.use_fixed_layout()
        self._pulse_pending = [bool(b) for b in self.input_bits]
        self.state = self._new_episode_state()
        self.baseline = self._clone_state(self.state)
        self.tick = 0
        self.episode_peak_y = 0.0
        self.episode_peak_s = 0.0

    @staticmethod
    def _clone_state(state):
        return {k: v.detach().clone() for k, v in state.items()}

    def _ports(self):
        """(1, 2, 2) = [P, S] for the model."""
        return torch.tensor([[self.port_position, self.sink_position]], dtype=torch.long, device=device)

    def _new_episode_state(self):
        port = self._ports()
        inputs = torch.tensor([self.input_positions], dtype=torch.long, device=device)
        return self._model.init_state(1, self.world_size, device=device, port_positions=port, input_positions=inputs)

    @property
    def task(self) -> str:
        return getattr(self._model, "task", TASK)

    @property
    def n_inputs(self) -> int:
        return len(TASK_INPUTS[self.task])

    def use_fixed_layout(self):
        """Back to the default layout (fixed_inputs + fixed_sink)."""
        _, _, p_pos = fixed_sites(self.world_size)
        self.input_positions = list(fixed_inputs(self.world_size, self.task))
        self.port_position = p_pos
        self.sink_position = fixed_sink(self.world_size)

    def use_random_layout(self):
        """Draw a new random layout of the kind used in training (sample_layouts)."""
        pos, port = sample_layouts(1, self.world_size, route_steps=self._model.route_steps, task=self.task)
        self.input_positions = [tuple(int(v) for v in p) for p in pos[0]]
        self.port_position = tuple(int(v) for v in port[0, 0])
        self.sink_position = tuple(int(v) for v in port[0, 1])

    @property
    def model(self) -> WaveguideRouter:
        return self._model

    @model.setter
    def model(self, new_model: WaveguideRouter):
        old_task = self.task
        self._model = new_model.to(device)
        self._model.eval()
        if self.task != old_task:  # a different input set: fresh bits and the task's fixed layout
            self.input_bits = [1] + [0] * (self.n_inputs - 1)
            self.use_fixed_layout()
        self.begin_episode()

    def set_inputs(self, *bits: int):
        new_bits = [1 if int(b) else 0 for b in bits]
        if len(new_bits) != self.n_inputs:
            raise ValueError(f"{self.task} takes {self.n_inputs} input bits, got {len(new_bits)}")
        self._pulse_pending = list(self._pulse_pending) + [False] * (self.n_inputs - len(self._pulse_pending))
        for i in range(self.n_inputs):
            if new_bits[i] == 1 and self.input_bits[i] == 0:
                self._pulse_pending[i] = True
            elif new_bits[i] == 0:
                self._pulse_pending[i] = False
        self.input_bits = new_bits

    def toggle_input(self, idx: int):
        idx = int(idx)
        if 0 <= idx < self.n_inputs:
            bits = list(self.input_bits)
            bits[idx] = 0 if bits[idx] else 1
            self.set_inputs(*bits)

    def mod_delta(self) -> torch.Tensor:
        """(H, W) modulation caused by the A/B waves vs. the no-input baseline:
        current z minus baseline z (< 0 where the waves closed conductance, > 0 where they opened it)."""
        return self.state["mod"][0, 0] - self.baseline["mod"][0, 0]

    def port_peak(self, where=None) -> float:
        """Peak of A's wave in the 3x3 window at P (or at `where`, e.g. the sink S)."""
        y, x = self.port_position if where is None else where
        H = self.world_size
        field = self.state["u"][0, 0]
        peak = 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                peak = max(peak, float(field[(y + dy) % H, (x + dx) % H]))
        return peak

    def begin_episode(self):
        # Keeps the current layout (fixed by default; 'n' draws a random one, 'f' restores fixed).
        self.state = self._new_episode_state()
        # Same episode with no A/B input, stepped in lockstep: what the waves changed.
        self.baseline = self._clone_state(self.state)
        self._pulse_pending = [bool(b) for b in self.input_bits]
        self.tick = 0
        self.episode_peak_y = 0.0
        self.episode_peak_s = 0.0

    def _targets(self):
        return task_targets(self.task, torch.tensor([self.input_bits], dtype=torch.float32))[0]

    def target_sink(self) -> float:
        """Expected arrival at the sink S: A AND divert (B, or B XOR C)."""
        return float(self._targets()[1])

    def target_or(self) -> float:
        """Expected arrival at P: A (signal) AND NOT divert."""
        return float(self._targets()[0])

    def step(self):
        pulse = None
        base_pulse = None
        pos = torch.tensor([self.input_positions], dtype=torch.long, device=device)
        # Resistive medium: A/B are held sources every tick while their bits are on.
        # Port geometry comes from warmup a_base (no run-time P/S markers).
        bits = torch.tensor([[float(b) for b in self.input_bits]], dtype=torch.float32, device=device)
        if float(bits.sum()) > 0.0:
            pulse = self._model.encode_inputs(bits, pos, self.world_size, device)
        # Baseline episode never injects A/B (modulation = current field vs no-input).
        self._pulse_pending = [False] * self.n_inputs
        with torch.no_grad():
            self.state = self._model.step_state(self.state, pulse=pulse)
            self.baseline = self._model.step_state(self.baseline, pulse=base_pulse)
        self.tick += 1
        cur_y = self.port_peak()
        self.episode_peak_y = max(self.episode_peak_y, cur_y)
        self.episode_peak_s = max(self.episode_peak_s, self.port_peak(self.sink_position))
        return cur_y

    def snapshot_state(self):
        return {
            "state": {k: v.detach().clone() for k, v in self.state.items()},
            "baseline": {k: v.detach().clone() for k, v in self.baseline.items()},
            "input_bits": list(self.input_bits),
            "input_positions": [tuple(p) for p in self.input_positions],
            "port_position": tuple(self.port_position),
            "sink_position": tuple(self.sink_position),
            "pulse_pending": list(self._pulse_pending),
            "tick": int(self.tick),
            "episode_peak_y": float(self.episode_peak_y),
            "episode_peak_s": float(self.episode_peak_s),
        }

    def restore_state(self, snap):
        for k, v in snap["state"].items():
            self.state[k].copy_(v)
        for k, v in snap.get("baseline", {}).items():
            self.baseline[k].copy_(v)
        self.input_bits = list(snap["input_bits"])
        self.input_positions = [tuple(p) for p in snap["input_positions"]]
        self.port_position = tuple(snap.get("port_position", self.port_position))
        self.sink_position = tuple(snap.get("sink_position", self.sink_position))
        self._pulse_pending = list(snap["pulse_pending"])
        self.tick = int(snap["tick"])
        self.episode_peak_y = float(snap["episode_peak_y"])
        self.episode_peak_s = float(snap.get("episode_peak_s", 0.0))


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
        # Shared Grossberg channel: A and B both live on u[0]; no separate B/C media channels.
        u = self.manager.state["u"][0, 0]          # (H, W) shared potential
        h = self.manager.state["h"][0]             # zeros (no runtime CA); kept for HUD/API
        g = self.manager.state["g"][0, 0]          # (4, H, W) directional (L, R, U, D)
        theta = self.manager.state["theta"][0, 0]  # (H, W) local threshold

        peak_u = float(u.max().item())
        peak_y = self.manager.port_peak()
        peak_s = self.manager.port_peak(self.manager.sink_position)
        target = self.manager.target_or()
        target_s = self.manager.target_sink()
        # Episode error: the worse of the two outputs (P and S).
        err = max(abs(self.manager.episode_peak_y - target), abs(self.manager.episode_peak_s - target_s))
        return {
            "u": u,
            "u_b": torch.zeros_like(u),  # legacy key; activity is on shared u
            "h": h,
            "g": g,
            "g_max": float(getattr(self.manager.model, "g_max", G_MAX_VIEW)),
            "theta": theta,
            "input_bits": tuple(self.manager.input_bits),
            "input_positions": tuple(self.manager.input_positions),
            "port_position": tuple(self.manager.port_position),
            "sink_position": tuple(self.manager.sink_position),
            "peak_a": peak_u,
            "peak_b": 0.0,
            "output_y": peak_y,
            "output_s": peak_s,
            "episode_peak_y": float(self.manager.episode_peak_y),
            "episode_peak_s": float(self.manager.episode_peak_s),
            "target_s": self.manager.target_sink(),
            "target": target,
            "err": err,
            "tick": int(self.manager.tick),
            "logic": TASK,
            "mod_delta": self.manager.mod_delta(),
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
        self.theta_view_enabled = False      # T: per-cell threshold theta
        self.delta_view_enabled = False      # H: modulation caused by the waves (orange close, blue open)
        self.conduction_view_enabled = False # C: where a wave can actually go (g vs theta)

        self.last_image = None
        self.model_label = "fresh waveguide router"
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
        self._randomize_request = False  # RANDOMIZE button: new random layout + restart
        self._toggle_input_req = None
        self._next_step_at = 0.0
        self._range_tracks = []
        self._hist_gens = []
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

    def toggle_conduction_view(self):
        self.conduction_view_enabled = not self.conduction_view_enabled
        print(f"Conduction (g vs theta): {'ON' if self.conduction_view_enabled else 'OFF'}")

    def toggle_delta_view(self):
        self.delta_view_enabled = not self.delta_view_enabled
        print(f"Modulation vs no-input episode: {'ON' if self.delta_view_enabled else 'OFF'}")

    def toggle_theta_view(self):
        self.theta_view_enabled = not self.theta_view_enabled
        print(f"Threshold theta: {'ON' if self.theta_view_enabled else 'OFF'}")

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
        """Shade the part of a chart (n points across width w) that the checkpoint list shows.
        i0, i1 are fractional chart positions (0 .. n-1), so checkpoints that fall between two
        evaluation points are placed proportionally."""
        if n < 1:
            return
        if n == 1:
            a, b = x, x + w
        else:
            i0 = max(0.0, min(n - 1.0, float(i0)))
            i1 = max(i0, min(n - 1.0, float(i1)))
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
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return (
            float(data.get("err", 0.0)),
            float(data.get("output_y", 0.0)),
            float(data.get("target", 0.0)),
            float(data.get("peak_a", 0.0)),
            float(data.get("peak_b", 0.0)),
            float(data.get("output_s", 0.0)),
            float(data.get("target_s", 0.0)),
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
        if not (job and os.path.isfile(job)):
            live = self._live_jobs()
            if live:
                job = live[0]["path"]
                self._job_status = job
        if job and os.path.isfile(job):
            panel = self._panel_from_job(job)
            self._train_panel = panel
            return panel
        panel = {
            "run": "—", "status": "idle", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "Click TRAIN or NEW JOB to start waveguide routing",
            "kind": "route", "quad": [],
        }
        self._train_panel = panel
        return panel

    def _panel_from_job(self, path):
        panel = {
            "run": "—", "status": "starting", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "", "kind": "route", "quad": [],
        }
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return panel
        if not isinstance(data, dict):
            return panel
        for key in ("run", "status", "notes", "kind"):
            if data.get(key):
                panel[key] = str(data[key])
        panel["logic"] = _job_logic(data)
        if panel["status"] in ("starting", "running") and not _pid_alive(data.get("pid")):
            panel["status"] = "stopped"
        for key in ("gen", "total"):
            if key in data:
                panel[key] = int(data[key])
        for key in ("best", "deps", "rmsd", "train_loss", "pmin", "pmax"):
            if key in data:
                panel[key] = float(data[key])
        hist = []
        quad = []
        for row in data.get("hist") or []:
            if isinstance(row, (list, tuple)) and len(row) >= 6:
                # New: (step, cases, heldout_bce, cov, pmin, pmax, q10, q11, train_loss)
                # Legacy: (... q00, q10, q01, q11, train_loss) — UI keeps only (q10, q11).
                if panel["logic"] == "xor" and len(row) >= 11:  # (..., qx00, qx01, qx10, qx11, train_loss)
                    quad_vals = tuple(float(v) for v in row[6:10])
                    train_l = float(row[10])
                elif len(row) >= 11:
                    quad_vals = (float(row[7]), float(row[9]))
                    train_l = float(row[10])
                elif len(row) >= 9:
                    quad_vals = (float(row[6]), float(row[7]))
                    train_l = float(row[8])
                else:
                    quad_vals = None
                    train_l = float("nan")
                hist.append((
                    int(row[0]), float(row[1]), float(row[2]), float(row[3]),
                    float(row[4]), float(row[5]), train_l,
                ))
                quad.append(quad_vals)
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
                for name in os.listdir("data"):
                    m = CHECKPOINT_NAME_PATTERN.match(name)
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
            self.model_label = load_error_label(path, e)
            self._hud_t = 0.0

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
                # Clicked chart position -> training step (interpolated between evaluations) ->
                # the nearest saved checkpoint, centred in the list.
                gens = self._hist_gens
                pos = frac * (n - 1)
                if len(gens) >= 2:
                    j = min(len(gens) - 2, int(pos))
                    step = gens[j] + (pos - j) * (gens[j + 1] - gens[j])
                else:
                    step = gens[0] if gens else 0
                row_gens = [r["gen"] for r in self._gen_rows]
                k = bisect.bisect_left(row_gens, step)
                if k >= len(row_gens) or (k > 0 and step - row_gens[k - 1] <= row_gens[k] - step):
                    k = max(0, k - 1)
                vis = max(1, int(getattr(self, "_gen_vis", 10)))
                max_scroll = max(0, len(self._gen_rows) - vis)
                self._gen_scroll = max(0, min(max_scroll, k - vis // 2))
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
                elif action == "toggle_c":
                    self._toggle_input_req = 2
                elif action == "restart":
                    self._restart = True
                elif action == "randomize":
                    self._randomize_request = True
                self._hud_t = 0.0
                return True
        return False

    def _render_transport(self, bits, positions):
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

        # Logical input toggles (0 / 1) with current spatial coordinates: A, B and, for xor, C
        iy = sy + sh + 14
        buttons = (
            ("INPUT A", (0.20, 0.90, 0.98, 1.0), "toggle_a"),
            ("INPUT B", (0.98, 0.55, 0.18, 1.0), "toggle_b"),
            ("INPUT C", C_COLOR, "toggle_c"),
        )[:len(bits)]
        iw = (track_w - 10 * (len(buttons) - 1)) // len(buttons)
        ih = 36
        for idx, ((label, col, action), bit, pos) in enumerate(zip(buttons, bits, positions)):
            bx = track_x + idx * (iw + 10)
            fill = (col[0] * 0.22, col[1] * 0.22, col[2] * 0.22, 1.0) if bit else (0.09, 0.12, 0.17, 1.0)
            border = col if bit else (0.24, 0.32, 0.42, 1.0)
            self._draw_rect(bx, iy, iw, ih, fill)
            self._draw_border(bx, iy, iw, ih, border)
            state_str = ("1 (PULSE)" if bit else "0 (OFF)") if len(buttons) < 3 else ("1" if bit else "0")
            self._text(bx + 10, iy + 15, f"{label}: {state_str}", col if bit else (0.70, 0.76, 0.84, 1.0), max_chars=24,
                       right=bx + iw - 4)
            self._text(bx + 10, iy + 30, f"pos ({pos[0]}, {pos[1]})", (0.55, 0.65, 0.78, 1.0), max_chars=20)
            self._transport_hits.append((bx, iy, iw, ih, action))

        ry = iy + ih + 10
        rh = 32
        # RESTART EPISODE (same layout) and RANDOMIZE (new random layout, then restart) share a row.
        rand_w = max(90, track_w // 3)
        rest_w = track_w - rand_w - 10
        self._draw_rect(track_x, ry, rest_w, rh, (0.22, 0.14, 0.16, 1.0))
        self._draw_border(track_x, ry, rest_w, rh, (0.55, 0.32, 0.36, 1.0))
        self._text(track_x + max(8, (rest_w - 8 * 15) // 2), ry + 20, "RESTART EPISODE", (0.98, 0.78, 0.72, 1.0), max_chars=18, right=track_x + rest_w - 4)
        self._transport_hits.append((track_x, ry, rest_w, rh, "restart"))
        rx = track_x + rest_w + 10
        self._draw_rect(rx, ry, rand_w, rh, (0.12, 0.20, 0.16, 1.0))
        self._draw_border(rx, ry, rand_w, rh, (0.36, 0.62, 0.46, 1.0))
        self._text(rx + max(8, (rand_w - 8 * 9) // 2), ry + 20, "RANDOMIZE", (0.62, 0.95, 0.72, 1.0), max_chars=9, right=rx + rand_w - 4)
        self._transport_hits.append((rx, ry, rand_w, rh, "randomize"))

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
                if data.get("kind") != "route":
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
                if panel["run"] == run_id and panel.get("kind") == "route":
                    return panel
        rows = self._indexed_gens(run_id, [])
        best = max((r["fit"] for r in rows), default=0.0)
        return {
            "run": run_id, "status": "done",
            "gen": rows[-1]["gen"] if rows else 0,
            "total": rows[-1]["gen"] if rows else 0,
            "best": best, "deps": 0.0, "rmsd": 0.0,
            "pmin": best, "pmax": best,
            "hist": [(r["gen"], r["fit"], 0.0, 0.0, r["fit"], r["fit"]) for r in rows],
            "notes": f"route {run_id}", "kind": "route", "quad": [],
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
                if panel.get("kind") != "route":
                    continue
                if panel["status"] in ("starting", "running"):
                    continue
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = 0.0
                jobs.append({
                    "path": path, "run": panel["run"],
                    "status": panel["status"],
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
                tag = f"run {item['run']}  step {item['gen']}/{item['total']}"
                if kind == "past":
                    tag += f"  cases {item['best']:.3f}"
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

    def _render_route_charts(self, x0, pad, cw, y, hist, quads, acc_s, loss_s, cov_s, i0, i1, lbl, train_loss_s=None):
        card = (0.08, 0.105, 0.155, 1.0)
        edge = (0.16, 0.22, 0.32, 1.0)
        fit_h = 120
        self._draw_rect(x0 + pad, y, cw, fit_h, card)
        self._draw_border(x0 + pad, y, cw, fit_h, edge)
        cyan, orange, gold, green = (0.20, 0.82, 0.95, 1.0), (0.98, 0.55, 0.25, 1.0), (0.70, 0.62, 0.30, 1.0), (0.30, 0.92, 0.60, 1.0)
        legend = (("CASES / COV", lbl, 11), ("cases", cyan, 5), ("cov", orange, 4), ("100%", green, 4))
        legend_w = sum(8 * n + 16 for _, _, n in legend)
        gap = 16 if legend_w <= cw - 16 else max(6, (cw - 16 - sum(8 * n for _, _, n in legend)) // max(1, len(legend) - 1))
        lx = x0 + pad + 8
        right_edge = x0 + pad + cw - 8
        for label, col, n in legend:
            self._text(lx, y + 16, label, col, max_chars=n, right=right_edge)
            lx += 8 * min(n, len(label)) + gap
        gx, gy, gw, gh = x0 + pad + 10, y + 24, cw - 20, fit_h - 40
        lo, hi = 0.0, 1.05
        n = max(2, len(acc_s))
        self._sparkline(gx, gy, gw, gh, [1.0] * n, lo, hi, (green[0], green[1], green[2], 0.55))
        if cov_s:
            self._sparkline(gx, gy, gw, gh, cov_s, lo, hi, orange, fill_bg=False)
        if acc_s:
            self._sparkline(gx, gy, gw, gh, acc_s, lo, hi, cyan, fill_bg=False)
            self._mark_hist_range(gx, gy, gw, gh, len(acc_s), i0, i1)

        y += fit_h + 10
        box_h = 92
        half = (cw - 8) // 2
        self._draw_rect(x0 + pad, y, half, box_h, card)
        self._draw_border(x0 + pad, y, half, box_h, edge)
        case_names = ("10", "11")
        cols = {"10": cyan, "11": (0.98, 0.42, 0.40, 1.0)}
        self._text(x0 + pad + 8, y + 16, "EACH CASE", lbl, max_chars=10, right=x0 + pad + half - 8)
        name_x = x0 + pad + half - 8 - len(case_names) * 28
        for k, name in enumerate(case_names):
            self._text(name_x + k * 28, y + 16, name, cols[name], max_chars=3, right=x0 + pad + half - 4)
        dx, dy, dw, dh = x0 + pad + 8, y + 24, half - 16, box_h - 42
        self._draw_rect(dx, dy, dw, dh, (0.045, 0.06, 0.09, 1.0))
        for k, name in enumerate(case_names):
            # One value per history row (carry the last known value over rows without case data),
            # so this chart's x-axis lines up with the others and with the shaded window.
            series, last = [], None
            for q in quads:
                if q and k < len(q):
                    last = q[k]
                series.append(last if last is not None else 0.0)
            if len(series) >= 2:
                self._sparkline(dx, dy, dw, dh, series, -0.03, 1.05, cols[name], fill_bg=False)
        self._mark_hist_range(dx, dy, dw, dh, max(1, len(hist)), i0, i1)

        rx = x0 + pad + half + 8
        self._draw_rect(rx, y, half, box_h, card)
        self._draw_border(rx, y, half, box_h, edge)
        test_col = (0.30, 0.92, 0.60, 0.95)
        train_col = (0.95, 0.82, 0.35, 0.95)
        # Legend: held-out BCE (was the only series) + train class-balanced BCE.
        self._text(rx + 8, y + 16, "BCE", lbl, max_chars=4, right=rx + half - 8)
        leg_x = rx + 8 + 8 * 4 + 10
        self._draw_rect(leg_x, y + 9, 8, 8, test_col)
        self._text(leg_x + 12, y + 16, "test", test_col, max_chars=4, right=rx + half - 8)
        leg_x += 12 + 8 * 4 + 10
        self._draw_rect(leg_x, y + 9, 8, 8, train_col)
        self._text(leg_x + 12, y + 16, "train", train_col, max_chars=5, right=rx + half - 8)
        if loss_s or train_loss_s:
            lx, ly, lw, lh = rx + 8, y + 24, half - 16, box_h - 42
            finite = [v for v in (loss_s or []) + (train_loss_s or []) if v == v]
            ymax = max(0.05, max(finite) * 1.1) if finite else 1.0
            filled = False
            if loss_s:
                self._sparkline(lx, ly, lw, lh, loss_s, 0.0, ymax, test_col, fill_bg=True)
                filled = True
            if train_loss_s and any(v == v for v in train_loss_s):
                # Carry last known train loss over NaN gaps (older hist rows).
                series, last = [], None
                for v in train_loss_s:
                    if v == v:  # not NaN
                        last = v
                    series.append(last if last is not None else 0.0)
                if last is not None:
                    self._sparkline(lx, ly, lw, lh, series, 0.0, ymax, train_col, fill_bg=not filled)
            self._mark_hist_range(lx, ly, lw, lh, max(len(loss_s or []), len(train_loss_s or []), 1), i0, i1)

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
        self._text(x0 + pad + 10, 27, "ROUTE TRAINING", val, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15, right=right_edge)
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
        self._text(c2, y + 16, "CASES", lbl, max_chars=10, right=c3 - 4)
        self._text(c2, y + 33, f"{panel['best']:.3f}", _score_color(panel["best"]), max_chars=10, font=glut.GLUT_BITMAP_9_BY_15, right=c3 - 4)
        self._text(c3, y + 16, "COVER", lbl, max_chars=10, right=right_edge)
        self._text(c3, y + 33, f"{panel['deps']:.3f}", val, max_chars=10, font=glut.GLUT_BITMAP_9_BY_15, right=right_edge)
        panel_logic = panel.get("logic", TASK)
        verdict, vcol = route_verdict(quad_now, coverage=panel["deps"], logic=panel_logic)
        scale_hint = "held-out, sharp"
        hint_px = 8 * len(scale_hint)
        hint_x = right_edge - hint_px
        self._text(x0 + pad + 10, y + 52, verdict, vcol, max_chars=36, right=hint_x - 8)
        self._text(hint_x, y + 52, scale_hint, lbl, max_chars=len(scale_hint), right=right_edge)
        case_chips = route_cases(panel_logic)
        n_chips = max(1, len(case_chips))
        chip_w = (cw - 20 - (n_chips - 1) * 6) // n_chips
        for k, (name, want) in enumerate(case_chips):
                cx = x0 + pad + 10 + k * (chip_w + 6)
                v = quad_now[k] if quad_now and k < len(quad_now) else None
                col = _score_color(v) if v is not None else (0.40, 0.46, 0.56, 1.0)
                self._draw_rect(cx, y + 60, chip_w, 36, (col[0] * 0.22, col[1] * 0.22, col[2] * 0.22, 1.0))
                self._draw_border(cx, y + 60, chip_w, 36, (col[0] * 0.7, col[1] * 0.7, col[2] * 0.7, 1.0))
                self._text(cx + 6, y + 74, f"{name} {want}", lbl, max_chars=12, right=cx + chip_w - 4)
                self._text(cx + 6, y + 90, "—" if v is None else f"{v:.2f}", col, max_chars=8, font=glut.GLUT_BITMAP_9_BY_15, right=cx + chip_w - 4)

        hist = panel["hist"]
        best_s = [h[1] for h in hist]
        deps_s = [h[2] for h in hist]  # held-out unweighted BCE (test)
        cov_s = [h[3] for h in hist]
        train_loss_s = [h[6] if len(h) > 6 else float("nan") for h in hist]
        rows = self._indexed_gens(panel["run"], hist)
        self._gen_rows = rows
        # Stay on the newest checkpoint until the user scrolls or picks a row.
        pin_latest = rows and self._gen_follow_sel and (
            self._gen_jump_end
            or not self._gen_user_moved
            or (self.watching and panel["run"] == self._watch_run())
        )
        if pin_latest:
            self._gen_sel = len(rows) - 1
            self._gen_jump_end = False
        if rows:
            self._gen_sel = max(0, min(len(rows) - 1, self._gen_sel))
        self._hist_gens = [h[0] for h in hist]
        table_top = 76 + card_h + 10 + 120 + 10 + 92 + 10
        vis = max(3, min(10, (window_height - table_top - 44) // 18))
        self._gen_vis = vis
        max_scroll = max(0, len(rows) - vis)
        if self._gen_follow_sel and rows:
            if self._gen_sel < self._gen_scroll:
                self._gen_scroll = self._gen_sel
            if self._gen_sel >= self._gen_scroll + vis:
                self._gen_scroll = self._gen_sel - vis + 1
        self._gen_scroll = max(0, min(max_scroll, int(self._gen_scroll)))
        shown = rows[self._gen_scroll:self._gen_scroll + vis]
        if shown and hist:
            i0 = hist_position([h[0] for h in hist], shown[0]["gen"])
            i1 = hist_position([h[0] for h in hist], shown[-1]["gen"])
        else:
            i0, i1 = 0.0, float(max(0, len(hist) - 1))
        self._range_tracks = []
        self._render_route_charts(
            x0, pad, cw, 76 + card_h + 10, hist, quads, best_s, deps_s, cov_s, i0, i1, lbl,
            train_loss_s=train_loss_s,
        )

        y = table_top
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
            self._text(acc_x, yy, f"cases {row['fit']:.2f}", val, max_chars=11, right=loss_x - 4)
            self._text(loss_x, yy, f"cov {row['rmsd']:.3f}", lbl, max_chars=12, right=q_x - 4)
            self._text(q_x, yy, f"loss {row['deps']:.3f}", val, max_chars=12, right=right_edge)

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
        self._text(pad + 10, 27, "WAVEGUIDE ROUTER", (0.92, 0.96, 1.0, 1.0), max_chars=22, font=glut.GLUT_BITMAP_9_BY_15, right=train_x - 8)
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
        s_vals = [t[5] if len(t) > 5 else 0.0 for t in self.trace]
        tgt_s_vals = [t[6] if len(t) > 6 else 0.0 for t in self.trace]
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

        ep_s = float(simulation_data.get("episode_peak_s", 0.0)) if simulation_data else 0.0
        target_s = float(simulation_data.get("target_s", 0.0)) if simulation_data else 0.0
        ok_both = (pred_on == tgt_on) and ((ep_s >= 0.5) == (target_s >= 0.5))
        out_col = (0.30, 0.92, 0.60, 1.0) if ok_both else (0.98, 0.82, 0.35, 1.0)
        self._text(pad + 10, y + 18, "PEAK AT P / S", lbl_col, max_chars=24)
        self._text(pad + 10, y + 36, f"{ep_y:.2f} / {ep_s:.2f}", out_col, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15)
        card_right = pad + cw - 8
        self._text(col2, y + 18, "TARGET P / S", lbl_col, max_chars=20, right=card_right)
        self._text(col2, y + 36, f"{int(target)} / {int(target_s)}", (0.98, 0.82, 0.35, 1.0), max_chars=16, font=glut.GLUT_BITMAP_9_BY_15, right=card_right)
        self._text(pad + 10, y + 60, "EP TICK", lbl_col, max_chars=14)
        self._text(pad + 10, y + 77, f"{tick} / {ROUTE_STEPS}", val_col, max_chars=16)
        self._text(col2, y + 60, "FPS / GRID", lbl_col, max_chars=14, right=card_right)
        self._text(col2, y + 77, f"{fps:.1f}  ({self.world_size}x{self.world_size})", val_col, max_chars=20, right=card_right)

        y += card_h + 10
        spark_h = 130
        self._draw_rect(pad, y, cw, spark_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, spark_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "EPISODE ERROR (worse of P, S)", lbl_col, max_chars=30)
        self._text(pad + cw - 92, y + 16, f"tick {cursor + 1}/{max(1, len(err_vals))}", (0.42, 0.52, 0.66, 1.0), max_chars=16, right=pad + cw - 8)
        self._sparkline(pad + 10, y + 24, cw - 20, spark_h - 32, err_vals, 0.0, 1.05, (0.98, 0.45, 0.40, 0.95), cursor=cursor)

        y += spark_h + 10
        fld_h = 210
        self._draw_rect(pad, y, cw, fld_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, fld_h, (0.16, 0.22, 0.32, 1.0))
        out_s = float(simulation_data.get("output_s", 0.0)) if simulation_data else 0.0
        self._text(pad + 10, y + 18, "CHANNEL PEAKS (A, B; A's wave at P and S)", lbl_col, max_chars=44)
        self._text(pad + 10, y + 36, f"A={bits[0]}", (0.20, 0.90, 0.98, 1.0), max_chars=6)
        self._text(pad + 62, y + 36, f"B={bits[1]}", (0.98, 0.55, 0.18, 1.0), max_chars=6)
        self._text(pad + 114, y + 36, f"P={out_y:.2f}", P_GLOW, max_chars=7)
        self._text(pad + 186, y + 36, f"S={out_s:.2f}", S_GLOW, max_chars=7)
        self._text(pad + 258, y + 36, f"target P/S={int(target)}/{int(target_s)}", (0.98, 0.82, 0.35, 1.0), max_chars=16)
        gx, gy, gw, gh = pad + 10, y + 46, cw - 20, fld_h - 56
        # Targets: dim lines in each output's colour.
        self._sparkline(gx, gy, gw, gh, tgt_vals, -0.05, 1.05, (P_GLOW[0], P_GLOW[1], P_GLOW[2], 0.35), fill_bg=True)
        self._sparkline(gx, gy, gw, gh, tgt_s_vals, -0.05, 1.05, (S_GLOW[0], S_GLOW[1], S_GLOW[2], 0.35), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, a_vals, -0.05, 1.05, (0.20, 0.90, 0.98, 0.85), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, b_vals, -0.05, 1.05, (0.98, 0.55, 0.18, 0.85), fill_bg=False)
        self._sparkline(gx, gy, gw, gh, s_vals, -0.05, 1.05, S_GLOW, fill_bg=False)
        self._sparkline(gx, gy, gw, gh, y_vals, -0.05, 1.05, P_GLOW, fill_bg=False, cursor=cursor)

        # Legend: each filter lists every colour it can paint (filters are multi-colour).
        y += fld_h + 10
        leg_h = 196
        self._draw_rect(pad, y, cw, leg_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, leg_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "LAYERS (colour key)", lbl_col, max_chars=22)
        dim = (0.28, 0.32, 0.38, 1.0)
        ink_on = (0.82, 0.87, 0.94, 1.0)
        ink_off = (0.36, 0.42, 0.50, 1.0)
        mute_on = (0.62, 0.70, 0.80, 1.0)
        mute_off = (0.32, 0.38, 0.46, 1.0)
        enabled_by_title = {
            "waves [Q]": self.input_view_enabled,
            "port glow [W]": self.output_view_enabled,
            "threshold [T]": self.theta_view_enabled,
            "modulation [H]": self.delta_view_enabled,
            "conducts [C]": self.conduction_view_enabled,
        }
        legend_items = [
            (enabled_by_title[title], title, keys) for title, keys in LAYER_COLOR_KEYS
        ]

        def _swatch_row(rx, row_y, keys, enabled):
            x = rx
            for col, lab in keys:
                sw = col if enabled else dim
                self._draw_rect(x, row_y, 8, 8, sw)
                self._text(
                    x + 10, row_y + 8, lab,
                    mute_on if enabled else mute_off,
                    max_chars=6, right=pad + cw - 6,
                )
                x += 10 + 8 * len(lab) + 10

        for idx, (enabled, title, keys) in enumerate(legend_items):
            row_y = y + 28 + idx * 22
            ink = ink_on if enabled else ink_off
            self._text(pad + 10, row_y + 8, title, ink, max_chars=16, right=pad + 140)
            _swatch_row(pad + 142, row_y, keys, enabled)
        # Ports: same outline colours as the markers drawn on the grid.
        port_y = y + 148
        self._text(pad + 10, port_y, "PORTS", lbl_col, max_chars=6)
        px = pad + 62
        for col, name in PORT_LEGEND:
            self._draw_border(px, port_y - 9, 9, 9, col)
            self._text(px + 13, port_y, name, (0.82, 0.87, 0.94, 1.0), max_chars=12, right=pad + cw - 6)
            px += 13 + 8 * len(name) + 12
        # Current auto-scale ranges for the T and H overlays.
        range_lines = []
        if self.theta_view_enabled and getattr(self, "_theta_range_txt", ""):
            range_lines.append(self._theta_range_txt)
        if self.conduction_view_enabled and getattr(self, "_cond_range_txt", ""):
            range_lines.append(self._cond_range_txt)
        if self.delta_view_enabled and getattr(self, "_mod_range_txt", ""):
            range_lines.append(self._mod_range_txt)
        for k, line in enumerate(range_lines[:2]):
            self._text(pad + 12, y + 168 + 14 * k, line, (0.62, 0.70, 0.80, 1.0), max_chars=44, right=pad + cw - 6)

        self._render_train_panel(window_width, window_height)
        if self.watching and self._watch_label:
            lx = self.left_margin + 8
            ly = self.top_margin + 4
            self._draw_rect(lx, ly, 8 * len(self._watch_label) + 16, 18, (0.05, 0.065, 0.095, 0.82))
            self._text(lx + 8, ly + 13, self._watch_label, (0.92, 0.96, 1.0, 1.0), max_chars=32)

        tag = f"WAVE SWITCH · {self.world_size}x{self.world_size} · h={HIDDEN_DIM}"
        lx = self.left_margin + 8
        ly = self.top_margin + 4 + (22 if self.watching and self._watch_label else 0)
        self._draw_rect(lx, ly, 8 * len(tag) + 16, 18, (0.05, 0.065, 0.095, 0.82))
        self._text(lx + 8, ly + 13, tag, (0.98, 0.78, 0.30, 1.0), max_chars=48)

        self._render_transport(bits, positions)

        y += leg_h + 12
        if y + 60 <= window_height:
            self._text(pad + 4, y + 12, "Q Wave  W Port  C Conducts  T Threshold", (0.48, 0.56, 0.68, 1.0), max_chars=40)
            self._text(pad + 4, y + 28, "R Restart episode", (0.48, 0.56, 0.68, 1.0), max_chars=40)
            port_pos = simulation_data.get("port_position", (0, 0)) if simulation_data else (0, 0)
            self._text(pad + 4, y + 44, f"A,B left   P ({port_pos[0]}, {port_pos[1]}) right", (0.48, 0.56, 0.68, 1.0), max_chars=40)

        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glPopAttrib()

    def render(self, simulation_data):
        """Render the 2D periodic lattice RGBA image from WaveguideRouter state & guide field."""
        H = self.world_size
        image = torch.zeros((4, H, H), device=device, dtype=torch.float32)
        image[0] = 0.05
        image[1] = 0.065
        image[2] = 0.095
        image[3] = 1.0
        if not simulation_data:
            return image

        if self.theta_view_enabled and "theta" in simulation_data:
            # Threshold theta around the default 0.50: blue = lower (easier to fire), white = 0.50,
            # red = higher (harder to fire). Auto-scaled: full colour at the largest deviation from
            # 0.50 in this frame (at least 0.005), so small but meaningful shifts are visible.
            th = simulation_data["theta"].to(image.device)
            mid = THETA_RANGE[1]
            span = max(0.005, float((th - mid).abs().max()))
            below = ((mid - th) / span).clamp(0.0, 1.0)
            above = ((th - mid) / span).clamp(0.0, 1.0)
            self._theta_range_txt = f"T {float(th.min()):.3f}-{float(th.max()):.3f} (full at {mid:.2f}+/-{span:.3f})"
            r_c = 0.92 - 0.72 * below
            g_c = 0.92 - 0.55 * below - 0.62 * above
            b_c = 0.95 - 0.60 * above
            strength = torch.full_like(th, 0.80)
            keep = 1.0 - strength
            image[0] = (image[0] * keep + r_c * strength).clamp(0.0, 1.0)
            image[1] = (image[1] * keep + g_c * strength).clamp(0.0, 1.0)
            image[2] = (image[2] * keep + b_c * strength).clamp(0.0, 1.0)

        if self.conduction_view_enabled and "g" in simulation_data:
            # Strongest of the four directional conductances (mean washes out anisotropic wires).
            # Auto-scale to this frame's range so a mild random / early-train net still shows
            # structure; absolute g_max is only the legend ceiling. White arrows = preferred dir.
            gx = simulation_data["g"].to(image.device).max(dim=0).values
            g_max = float(simulation_data.get("g_max", G_MAX_VIEW))
            gmin = float(gx.min())
            gpeak = float(gx.max())
            span = max(0.02, gpeak - gmin)
            self._cond_range_txt = f"C max-dir g {gmin:.3f}-{gpeak:.3f} (full +/-{span:.3f}; g_max={g_max:.2f})"
            rgb = heat_colormap(((gx - gmin) / span).clamp(0.0, 1.0))
            strength = 0.85
            for c in range(3):
                image[c] = (image[c] * (1.0 - strength) + rgb[c] * strength).clamp(0.0, 1.0)

        if self.delta_view_enabled and "mod_delta" in simulation_data:
            # Modulation caused by the A/B waves (vs. the same episode with no input), as a shift of
            # the conductance logits: orange = closed, blue = opened. Auto-scaled: full colour at the
            # largest |dz| in this frame (at least 0.02); 0 everywhere on 00.
            dz = simulation_data["mod_delta"].to(image.device)
            span = max(0.02, float(dz.abs().max()))
            strength = (0.9 * dz.abs() / span).clamp(0.0, 1.0)
            self._mod_range_txt = f"H dz {float(dz.min()):+.2f}..{float(dz.max()):+.2f} (full at {span:.2f})"
            closing = (dz < 0).to(dz.dtype)
            r_c = closing * 1.00 + (1 - closing) * 0.25
            g_c = closing * 0.55 + (1 - closing) * 0.55
            b_c = closing * 0.15 + (1 - closing) * 1.00
            keep = 1.0 - strength
            image[0] = (image[0] * keep + r_c * strength).clamp(0.0, 1.0)
            image[1] = (image[1] * keep + g_c * strength).clamp(0.0, 1.0)
            image[2] = (image[2] * keep + b_c * strength).clamp(0.0, 1.0)

        if self.input_view_enabled and "u" in simulation_data:
            u = simulation_data["u"].clamp(0.0, 1.0)
            image[0] = (image[0] + 0.18 * u).clamp(0.0, 1.0)
            image[1] = (image[1] + 0.88 * u).clamp(0.0, 1.0)
            image[2] = (image[2] + 0.96 * u).clamp(0.0, 1.0)
        if self.input_view_enabled and "u_b" in simulation_data:
            # B's control wave (its own channel, never read at P) in orange.
            ub = simulation_data["u_b"].to(image.device).clamp(0.0, 1.0)
            image[0] = (image[0] + 0.98 * ub).clamp(0.0, 1.0)
            image[1] = (image[1] + 0.55 * ub).clamp(0.0, 1.0)
            image[2] = (image[2] + 0.18 * ub).clamp(0.0, 1.0)
        if self.input_view_enabled and "u_c" in simulation_data:
            uc = simulation_data["u_c"].to(image.device).clamp(0.0, 1.0)
            for ch in range(3):
                image[ch] = (image[ch] + C_COLOR[ch] * uc).clamp(0.0, 1.0)

        if self.output_view_enabled and "u" in simulation_data and "port_position" in simulation_data:
            # Highlight A's wave reaching the 3x3 readout windows: P in magenta, S in violet.
            u = simulation_data["u"].clamp(0.0, 1.0)
            ports = [(simulation_data["port_position"], P_GLOW)]
            if "sink_position" in simulation_data:
                ports.append((simulation_data["sink_position"], S_GLOW))
            for (py, px), col in ports:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = (py + dy) % H, (px + dx) % H
                        v = u[yy, xx]
                        for c in range(3):
                            image[c, yy, xx] = (image[c, yy, xx] * (1.0 - v) + col[c] * v).clamp(0.0, 1.0)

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
        """Draw A (cyan), B (orange), the output P (white) and the sink S (violet)."""
        if not simulation_data or "input_positions" not in simulation_data:
            return
        positions = list(simulation_data["input_positions"])
        colors = [PORT_LEGEND[0][0][:3], PORT_LEGEND[1][0][:3], C_COLOR[:3]][:len(positions)]
        if "port_position" in simulation_data:
            positions.append(simulation_data["port_position"])
            colors.append(PORT_LEGEND[2][0][:3])
        if "sink_position" in simulation_data:
            positions.append(simulation_data["sink_position"])
            colors.append(PORT_LEGEND[3][0][:3])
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

    def _render_conduction_arrows(self, simulation_data):
        """White arrows on the [C] heatmap: preferred travel direction from conduction_map."""
        if not self.conduction_view_enabled or not simulation_data:
            return
        if "g" not in simulation_data or "theta" not in simulation_data:
            return
        _, _, fx, fy = conduction_map(simulation_data["g"], simulation_data["theta"])
        H = int(self.world_size)
        samples = conduction_arrow_samples(fx, fy, stride=max(1, H // 32))
        if not samples:
            return
        cell = 2.0 / float(H)
        length = 0.70 * cell
        head = 0.32 * length
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(1.6)
        glColor4f(1.0, 1.0, 1.0, 0.90)
        glBegin(GL_LINES)
        for py, px, vx, vy in samples:
            cx = (px + 0.5) / H * 2.0 - 1.0
            cy = (py + 0.5) / H * 2.0 - 1.0
            tip_x = cx + vx * length * 0.5
            tip_y = cy + vy * length * 0.5
            tail_x = cx - vx * length * 0.5
            tail_y = cy - vy * length * 0.5
            hx, hy = -vy, vx
            glVertex2f(tail_x, tail_y)
            glVertex2f(tip_x, tip_y)
            glVertex2f(tip_x, tip_y)
            glVertex2f(tip_x - vx * head + hx * head * 0.55, tip_y - vy * head + hy * head * 0.55)
            glVertex2f(tip_x, tip_y)
            glVertex2f(tip_x - vx * head - hx * head * 0.55, tip_y - vy * head - hy * head * 0.55)
        glEnd()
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
        self._render_conduction_arrows(simulation_data)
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
        m = re.search(r"route_([a-f0-9]+)_gen\d+", text)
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


def save_model_to_library(model: WaveguideRouter, source_path, name, session=None):
    os.makedirs(os.path.join("data", "library"), exist_ok=True)
    entry_id = uuid.uuid4().hex[:8]
    dest = os.path.abspath(os.path.join("data", "library", f"{entry_id}.pt"))
    if source_path and os.path.isfile(source_path) and source_path.endswith(".pt"):
        shutil.copy2(source_path, dest)
    else:
        torch.save(routing_blob_from_model(model), dest)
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


def randomize_net(net: WaveguideRouter, seed: int) -> float:
    """Scramble the config g/theta heads for viewing (LOAD RANDOM).

    Leaves ``config_ca`` at its initialized weights so port/input beacons still write a
    spatial hidden field; only the 1x1 heads are redrawn. Head biases are restored to the
    isotropic floor so [C] shows beacon-shaped structure around a_init_g instead of a flat
    sheet (full-net Gaussian noise zeros the CA and collapses g to the bias).
    """
    gen = torch.Generator().manual_seed(int(seed))
    scale = 10.0 ** (-0.4 + 0.6 * float(torch.rand(1, generator=gen)))  # ~0.4 .. 1.6
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if not name.startswith(("cfg_g_head.", "cfg_theta_head.")):
                continue
            if name.endswith(".bias"):
                continue
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype).to(p.device) * scale)
        if hasattr(net, "set_a_init_g"):
            net.set_a_init_g(float(getattr(net, "a_init_g", A_INIT_G)), rebias_cfg=True)
        if hasattr(net, "cfg_theta_head"):
            tmin = float(getattr(net, "theta_min", 0.35))
            tmax = float(getattr(net, "theta_max", 0.90))
            t = float(getattr(net, "default_theta", 0.50))
            frac = min(max((t - tmin) / max(tmax - tmin, 1e-6), 1e-4), 1.0 - 1e-4)
            net.cfg_theta_head.bias.fill_(float(torch.logit(torch.tensor(frac))))
    return scale


def load_checkpoint(path: str) -> WaveguideRouter:
    """Load a WaveguideRouter checkpoint."""
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if not isinstance(blob, dict) or not blob.get("_waveguide_router"):
        raise ValueError(f"{path} is not a WaveguideRouter checkpoint")
    return routing_model_from_blob(blob, device=device)


def load_error_label(path, err) -> str:
    """Short on-screen reason a checkpoint could not be loaded."""
    name = os.path.basename(str(path or "")).replace(".pt", "") or "checkpoint"
    msg = str(err)
    if "architecture" in msg or "size mismatch" in msg or "Missing key" in msg or "Unexpected key" in msg:
        reason = "older model architecture"
    else:
        reason = msg.splitlines()[0][:40] if msg else type(err).__name__
    return f"can't load {name}: {reason}"


def load_latest_checkpoint() -> WaveguideRouter | None:
    files = glob.glob("data/route_*_gen*_*.pt")
    files.sort(key=os.path.getmtime, reverse=True)
    for path in files:
        try:
            model = load_checkpoint(path)
            print(f"Loaded model: {path}")
            return model
        except Exception:
            continue
    print("No WaveguideRouter checkpoints found in data/")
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


def _spawn_train_job(renderer: Renderer, seed_path=None, extra_args=None):
    os.makedirs(os.path.join("data", "jobs"), exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    status_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.json"))
    log_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.log"))
    source_label = os.path.basename(seed_path) if (seed_path and os.path.isfile(seed_path)) else "fresh waveguide router"
    total_steps = int(TRAINING_STEPS)
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({
            "run": "…",
            "status": "starting",
            "gen": 0,
            "total": total_steps,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [],
            "kind": "route",
            "source": source_label,
            "logic": TRAIN_TASK,
            "notes": f"wave switch {GRID_SIZE}x{GRID_SIZE} h={HIDDEN_DIM}",
        }, f)
    env = os.environ.copy()
    env["CARGO_JOB_STATUS"] = status_path
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--train"]
    if seed_path and os.path.isfile(seed_path):
        cmd.extend(["--model", seed_path])
    if extra_args:
        cmd.extend(list(extra_args))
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
    print(f"Started waveguide routing job {job_id} (pid {proc.pid}) -> {log_path}")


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
        description="Wave switch on a learned excitable medium"
    )
    parser.add_argument("--train", action="store_true", help="Train WaveguideRouter (headless if --headless or CARGO_JOB_STATUS set)")
    parser.add_argument(
        "--layout",
        choices=("curriculum", "random", "fixed", "jitter"),
        default=LAYOUT,
        help="Train layout: curriculum (fixed→random), fully random, fixed, or jittered fixed",
    )
    parser.add_argument("--surrogate-beta", type=float, default=SURROGATE_BETA,
                        help="Surrogate-gradient width (backward height/(1+beta|x|)^2); <= 0 for exact gradients")
    parser.add_argument("--surrogate-height", type=float, default=SURROGATE_HEIGHT, help="Surrogate-gradient peak (dampening)")
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS, help="Configuration (beacon) ticks")
    parser.add_argument("--route-steps", type=int, default=ROUTE_STEPS, help="Run length in ticks")
    parser.add_argument("--headless", action="store_true", help="Run training without opening the OpenGL viewer")
    parser.add_argument("--load", action="store_true", help="Load latest saved waveguide router checkpoint")
    parser.add_argument("--model", type=str, default=None, help="Path to a WaveguideRouter checkpoint (.pt)")
    parser.add_argument("--task", choices=("transistor", "xor"), default=TRAIN_TASK,
                        help=f"Task for --train (default {TRAIN_TASK})")
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS, help="Optimizer steps for --train")
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE, help="Lattice size (default 64)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default 16)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help=f"Adam learning rate (default {LEARNING_RATE:g})")
    parser.add_argument(
        "--coverage-cost",
        type=float,
        default=COVERAGE_COST,
        help="Weight of mean(coverage) in the loss (0 = off; default from config)",
    )
    parser.add_argument(
        "--g-cost",
        type=float,
        default=G_COST,
        help="Weight of the conductance cost mean((g/g_max)^gamma) (0 = off; default from config)",
    )
    parser.add_argument(
        "--g-cost-gamma",
        type=float,
        default=G_COST_GAMMA,
        help="Exponent of the conductance cost (default from config)",
    )
    parser.add_argument(
        "--shunt-k",
        type=float,
        default=SHUNT_K,
        help="Off-surround inhibitory amplitude (Grossberg OCOS; 0 = off; default from config)",
    )
    parser.add_argument(
        "--shunt-radius",
        type=int,
        default=SHUNT_RADIUS,
        help="Off-surround kernel radius (default from config)",
    )
    parser.add_argument(
        "--shunt-sigma",
        type=float,
        default=SHUNT_SIGMA,
        help="Off-surround Gaussian sigma (default from config)",
    )
    parser.add_argument(
        "--shunt-exclude-radius",
        type=int,
        default=SHUNT_EXCLUDE_RADIUS,
        help="Zero surround weights for Chebyshev dist <= this (on-center hole; default from config)",
    )
    parser.add_argument(
        "--center-k",
        type=float,
        default=CENTER_K,
        help="Recurrent on-center self-excitation conductance (default from config)",
    )
    parser.add_argument(
        "--shunt-signal",
        choices=("identity", "square"),
        default=SHUNT_SIGNAL,
        help="Grossberg signal f(u): identity or square (faster-than-linear)",
    )
    parser.add_argument(
        "--grossberg-dt",
        type=float,
        default=GROSSBERG_DT,
        help="Grossberg ODE integration duration per medium tick (default from config)",
    )
    parser.add_argument("--lr-warmup-steps", type=int, default=LR_WARMUP_STEPS,
                        help=f"Linear learning-rate ramp length (default {LR_WARMUP_STEPS}); 0 resumes at full lr")
    parser.add_argument(
        "--fresh-optimizer",
        action="store_true",
        help="Warm-start weights from --model but start Adam fresh (ignore checkpoint optimizer state)",
    )
    args = parser.parse_args()

    if args.train and (args.headless or os.environ.get("CARGO_JOB_STATUS")):
        train_routing_job(
            seed_path=args.model,
            grid_size=args.grid_size,
            steps=int(args.steps),
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_steps=args.warmup_steps,
            route_steps=args.route_steps,
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            ca_residual_scale=CA_RESIDUAL_SCALE,
            layout=args.layout,
            curriculum_fixed_frac=CURRICULUM_FIXED_FRAC,
            default_g=DEFAULT_G,
            a_init_g=A_INIT_G,
            fn_weight=FN_WEIGHT,
            coverage_cost=args.coverage_cost,
            g_cost=args.g_cost,
            g_cost_gamma=args.g_cost_gamma,
            shunt_k=args.shunt_k,
            shunt_radius=args.shunt_radius,
            shunt_sigma=args.shunt_sigma,
            shunt_exclude_radius=args.shunt_exclude_radius,
            center_k=args.center_k,
            shunt_signal=args.shunt_signal,
            grossberg_dt=args.grossberg_dt,
            surrogate_beta=(args.surrogate_beta if args.surrogate_beta > 0 else None),
            surrogate_height=args.surrogate_height,
            lr_warmup_steps=args.lr_warmup_steps,
            eval_every=EVAL_EVERY,
            save_every=SAVE_EVERY,
            heldout_n=HELDOUT_N,
            status_writer=write_job_status,
            save_dir="data",
            device=device,
            task=args.task,
            fresh_optimizer=bool(args.fresh_optimizer),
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
    glut.glutCreateWindow(b"Wave switch on a learned excitable medium")

    glEnable(GL_TEXTURE_2D)
    glClearColor(OPENGL_CLEAR_COLOR_R, OPENGL_CLEAR_COLOR_G, OPENGL_CLEAR_COLOR_B, OPENGL_CLEAR_COLOR_A)
    glViewport(0, 0, window_width, window_height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    simulation = Simulation(world_size=world_size)
    model_label = "fresh waveguide router"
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
                model_label = "latest waveguide checkpoint"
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

    def on_play(model: WaveguideRouter):
        current_simulation.manager.model = model
        current_simulation.tick = 0
        current_renderer.reset_trace(current_simulation)

    def load_random_net():
        seed = random.randrange(1_000_000)
        net = WaveguideRouter(
            hidden_dim=HIDDEN_DIM,
            mlp_dim=MLP_DIM,
            warmup_steps=WARMUP_STEPS,
            route_steps=ROUTE_STEPS,
            pulse_radius=PULSE_RADIUS,
            ca_residual_scale=CA_RESIDUAL_SCALE,
            default_g=DEFAULT_G,
            a_init_g=A_INIT_G,
            shunt_k=SHUNT_K,
            shunt_radius=SHUNT_RADIUS,
            shunt_sigma=SHUNT_SIGMA,
            shunt_exclude_radius=SHUNT_EXCLUDE_RADIUS,
            center_k=CENTER_K,
            shunt_signal=SHUNT_SIGNAL,
            grossberg_dt=GROSSBERG_DT,
            task=TRAIN_TASK,
        ).to(device)
        randomize_net(net, seed)
        net.eval()
        current_renderer._playing_path = None
        current_renderer.ckpt_id = f"rand {seed:06d}"
        current_renderer.model_label = f"random waveguide  seed {seed:06d}"
        on_play(net)
        print(f"Loaded random WaveguideRouter (seed {seed:06d})")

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
        elif key == b"t":
            current_renderer.toggle_theta_view()
        elif key == b"h":
            current_renderer.toggle_delta_view()
        elif key == b"c":
            current_renderer.toggle_conduction_view()
        elif key == b"r":
            current_renderer._restart = True
        elif key == b"n":
            current_simulation.manager.use_random_layout()
            current_renderer._restart = True
            print(f"Random layout: A={current_simulation.manager.input_positions[0]} "
                  f"B={current_simulation.manager.input_positions[1]} P={current_simulation.manager.port_position} S={current_simulation.manager.sink_position}")
        elif key == b"f":
            current_simulation.manager.use_fixed_layout()
            current_renderer._restart = True
            print("Fixed layout")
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

        if current_renderer._toggle_input_req is not None:
            ch = current_renderer._toggle_input_req
            current_renderer._toggle_input_req = None
            current_simulation.manager.toggle_input(ch)
            current_simulation.manager.begin_episode()
            current_simulation.tick = 0
            current_renderer.reset_trace(current_simulation)
            last_sim_data = current_simulation.frame()
            rendering_frame_counter = rendering_frequency

        if current_renderer._randomize_request:
            current_renderer._randomize_request = False
            current_simulation.manager.use_random_layout()
            current_renderer._restart = True
            print(f"Random layout: A={current_simulation.manager.input_positions[0]} "
                  f"B={current_simulation.manager.input_positions[1]} P={current_simulation.manager.port_position} S={current_simulation.manager.sink_position}")

        if current_renderer._restart:
            current_renderer._restart = False
            current_simulation.manager.begin_episode()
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
                    current_renderer.model_label = load_error_label(entry.get("file"), e)
                    current_renderer._hud_t = 0.0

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
                            # Don't retry the same file every second; wait for the next checkpoint.
                            current_renderer._watch_loaded = latest["path"]
                            current_renderer._watch_label = load_error_label(latest["path"], e)
                            current_renderer.model_label = current_renderer._watch_label
                            current_renderer._hud_t = 0.0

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
        # Forward CLI training knobs so the viewer-spawned child matches the parent command.
        spawn_args = [
            "--layout", args.layout,
            "--task", args.task,
            "--lr", str(args.lr),
            "--coverage-cost", str(args.coverage_cost),
            "--g-cost", str(args.g_cost),
            "--g-cost-gamma", str(args.g_cost_gamma),
            "--shunt-k", str(args.shunt_k),
            "--shunt-radius", str(args.shunt_radius),
            "--shunt-sigma", str(args.shunt_sigma),
            "--shunt-exclude-radius", str(args.shunt_exclude_radius),
            "--center-k", str(args.center_k),
            "--shunt-signal", str(args.shunt_signal),
            "--grossberg-dt", str(args.grossberg_dt),
            "--steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--grid-size", str(args.grid_size),
            "--warmup-steps", str(args.warmup_steps),
            "--route-steps", str(args.route_steps),
            "--lr-warmup-steps", str(args.lr_warmup_steps),
            "--surrogate-beta", str(args.surrogate_beta),
            "--surrogate-height", str(args.surrogate_height),
        ]
        if args.fresh_optimizer:
            spawn_args.append("--fresh-optimizer")
        _spawn_train_job(current_renderer, seed_path=args.model, extra_args=spawn_args)

    try:
        glut.glutMainLoop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    finally:
        print("Simulation ended")


if __name__ == "__main__":
    main()
